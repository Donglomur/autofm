"""WEIGHTS: look for circuits with math on the weights, without running the model.

An attention head is a fixed product of weight matrices: what it attends to is W_QK = W_Q^T W_K, what it moves is
W_OV = W_O W_V. Their structure can be read without any input:
  copying         sum Re(eig W_OV) / sum |eig W_OV|: near 1 the head writes back what it reads (copying), near -1 it
                  suppresses it
  content_match   tr(W_QK) / ||W_QK||_*: near 1 the head attends to positions whose content resembles its own
                  (same-item matching); near -1 to dissimilar content. For rotary models the same at relative offset
                  d (W_Q^T R(d) W_K) is reported too, with the offset where |content| peaks.
  positional      for models with LEARNED ABSOLUTE position tables only (rotary, ALiBi and relative models are
                  skipped: a stored but unused table means nothing), FIRST LAYER ONLY (the direct path from the
                  embeddings): the attention score by offset, both directions for bidirectional encoders, causal
                  offsets for decoders; the peak offset (e.g. -1 = previous position).
  composition     how strongly a later head's QK (K-composition) or input (V-composition) reads an earlier head's OV
                  output (Elhage et al., "A Mathematical Framework for Transformer Circuits"), relative to all pairs.
  vocabulary      which tokens a head's strongest directions read and write: READ through the input the head actually
                  sees (the token embedding for the first layer; the embedding plus the first MLP for later layers,
                  through the head's own pre-attention norm), WRITTEN through the OUTPUT side (the unembedding after
                  the final norm and any MLM transform; the input embedding only when the model is tied or has no
                  output head), as in MAPS (Elhelo & Geva, ACL 2025). The reply names the spaces used.
Reading norms: one variant for every signature (copying, content, positional, composition, fingerprints): fold="none"
(default) reads the raw W_Q, W_K, W_V; fold="gain" folds the reading layer's pre-attention norm gain into them
(TransformerLens' fold_ln). Measured on GPT-2 small: K-composition of the previous-token head 4.11 into the induction
heads 5.1, 5.5, 6.9, 7.2, 7.10 ranks 4, 10, 3, 28, 20 of 5,472 pairs with raw weights, but 47, 54, 45, 78, 71 with the
ln_1 gains folded (centring the writes changes nothing), so raw is the default and both are available.
QK-norm models (Qwen3, Gemma 3, OLMo 2, ...): the q/k norm gains are folded and the head is flagged qk_norm (its
logits are normalised per token, so W_QK gives their bilinear form up to a per-token scale).

Architecture is read, not guessed: attention stacks are keyed by tower and kind ("model.decoder.layers.#.encoder_attn",
"text_model.encoder.layers.#.self_attn"): a multi-tower or encoder-decoder model needs stack=...; fused QKV layouts
follow the model's own code (GPT-2 / MosaicBERT / MPT / Phi-3 [Q;K;V]; GPT-NeoX / BLOOM / Persimmon per head
(q,k,v); Falcon grouped or multi-query; CodeGen / ProGen2 mp blocks of [Q;V;K]); an unknown fused layout is refused.
Norms (LayerNorm / RMSNorm, Gemma's 1 + w) and the MLP activation (GELU exact or tanh, quick-GELU, SiLU, ReLU;
NT-v2's SiLU GLU) are resolved per architecture; mixture-of-experts layers use their router.

Memory: tensors are read lazily (safetensors or PyTorch .bin, single or sharded; legacy .bin read whole), layer by
layer: composition only ever holds the layers within max_gap. The float32 working set is estimated from the shapes
first and the call is refused above max_gb (default: half the available memory). Per-head factors stay at d_head
size (explain_head's SVD included).

What this cannot do (stated, measured elsewhere): context-dependent features and dense GELU/SwiGLU MLPs do not
decompose cleanly; architectures without attention (state-space, Hyena/convolutional) have no heads to read. A
weight-found candidate is a HYPOTHESIS about a circuit: confirm it on a handful of real inputs (run only that piece).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


# =========================================================================================== reading tensors
class Source:
    """Lazy access to a model's tensors (local folder or Hugging Face repo): safetensors (single or sharded) or
    PyTorch .bin (single or sharded; zip format memory-mapped, legacy format read whole), a few shards at a time."""

    MAX_BIN_SHARDS = 2

    def __init__(self, repo: str, revision: str | None = None):
        self.repo, self.revision = repo, revision
        self._map: dict[str, str] = {}
        self._open: dict[str, object] = {}
        self._bins: dict[str, dict] = {}
        self.kind = None
        p = Path(repo).expanduser()
        self.local = p if p.is_dir() else None
        if self.local is None and str(repo).startswith(("/", "~", ".")):
            raise FileNotFoundError(f"{repo}: not a model folder")
        idx = self._file("model.safetensors.index.json")
        if idx:
            self._map, self.kind = dict(json.loads(Path(idx).read_text())["weight_map"]), "safetensors"
        elif self._file("model.safetensors"):
            self._map = {k: "model.safetensors" for k in self._st("model.safetensors").keys()}
            self.kind = "safetensors"
        else:
            idx = self._file("pytorch_model.bin.index.json")
            if idx:
                self._map, self.kind = dict(json.loads(Path(idx).read_text())["weight_map"]), "bin"
            elif self._file("pytorch_model.bin"):
                self._map = {k: "pytorch_model.bin" for k in self._bin("pytorch_model.bin")}
                self.kind = "bin"
            elif self.local is not None and len(list(self.local.glob("*.safetensors"))) == 1:
                f = next(self.local.glob("*.safetensors")).name
                self._map, self.kind = {k: f for k in self._st(f).keys()}, "safetensors"
            else:
                raise FileNotFoundError(f"{repo}: no safetensors or pytorch_model.bin weights (single or sharded) "
                                        "found")
        cfg = self._file("config.json")
        self.config = json.loads(Path(cfg).read_text()) if cfg else {}
        self.model_type = _model_type(self.config)
        self.conv1d = self.model_type in CONV1D_TYPES

    def _file(self, name: str) -> str | None:
        if self.local is not None:
            f = self.local / name
            return str(f) if f.exists() else None
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(self.repo, name, revision=self.revision)
        except Exception:
            return None

    def _st(self, shard: str):
        if shard not in self._open:
            from safetensors import safe_open
            path = self._file(shard)
            if path is None:
                raise FileNotFoundError(f"{self.repo}: weight file {shard} unavailable")
            self._open[shard] = safe_open(path, "pt")
        return self._open[shard]

    def _bin(self, shard: str) -> dict:
        if shard not in self._bins:
            import torch
            path = self._file(shard)
            if path is None:
                raise FileNotFoundError(f"{self.repo}: weight file {shard} unavailable")
            try:
                sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            except RuntimeError as e:                       # legacy (pre-zipfile) checkpoints cannot be mmapped
                if "mmap" not in str(e) and "zipfile" not in str(e):
                    raise
                sd = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and isinstance(sd.get("state_dict"), dict):
                sd = sd["state_dict"]
            while len(self._bins) >= self.MAX_BIN_SHARDS:
                self._bins.pop(next(iter(self._bins)))
            self._bins[shard] = sd
        return self._bins[shard]

    def names(self) -> list[str]:
        return list(self._map)

    def has(self, name: str) -> bool:
        return name in self._map

    def get(self, name: str) -> np.ndarray:
        shard = self._map[name]
        t = self._st(shard).get_tensor(name) if self.kind == "safetensors" else self._bin(shard)[name]
        return t.float().numpy()

    def rows(self, name: str, a: int, b: int) -> np.ndarray:
        shard = self._map[name]
        if self.kind == "safetensors":
            return self._st(shard).get_slice(name)[a:b].float().numpy()
        return self._bin(shard)[name][a:b].float().numpy()

    def shape(self, name: str) -> tuple:
        shard = self._map[name]
        if self.kind == "safetensors":
            return tuple(self._st(shard).get_slice(name).get_shape())
        return tuple(self._bin(shard)[name].shape)


CONV1D_TYPES = {"gpt2", "imagegpt", "decision_transformer"}
PER_HEAD_QKV = {"gpt_neox", "gpt_neox_japanese", "bloom", "persimmon", "fuyu"}
GROUPED_QKV = {"internlm2"}
CODEGEN_QKV = {"codegen", "progen"}
T5_TYPES = {"t5", "mt5", "umt5", "longt5", "switch_transformers"}
ROPE_TYPES = {"llama", "mistral", "mixtral", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe", "gemma", "gemma2", "gemma3",
              "gemma3_text", "phi", "phi3", "gpt_neox", "gptj", "codegen", "progen", "falcon", "persimmon", "stablelm",
              "olmo", "olmo2", "internlm2", "starcoder2", "cohere", "deepseek_v2", "deepseek_v3", "granite",
              "nemotron", "glm", "chatglm", "esm"}
ALIBI_TYPES = {"bloom", "mpt"}
RMS_TYPES = T5_TYPES | {"llama", "mistral", "mixtral", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe", "gemma", "gemma2",
                        "gemma3", "gemma3_text", "phi3", "olmo2", "internlm2", "cohere", "deepseek_v2", "deepseek_v3",
                        "granite", "chatglm", "glm", "mamba2"}
KNOWN_TYPES = (CONV1D_TYPES | PER_HEAD_QKV | GROUPED_QKV | CODEGEN_QKV | T5_TYPES | ROPE_TYPES | ALIBI_TYPES | RMS_TYPES
               | {"bert", "roberta", "electra", "distilbert", "deberta", "deberta_v2", "vit", "deit", "dinov2", "clip",
                  "siglip", "whisper", "wav2vec2", "hubert", "wavlm", "gpt_bigcode", "esm", "mpt", "ast", "bart"})


def _model_type(cfg: dict) -> str:
    mt = cfg.get("model_type")
    if mt:
        return str(mt).lower()
    names = list(cfg.get("architectures") or [])
    names += [str(v).split(".")[-1] for v in (cfg.get("auto_map") or {}).values() if isinstance(v, str)]
    squash = {t.replace("_", "").replace("-", ""): t for t in KNOWN_TYPES}
    for n in names:
        base = re.sub(r"(For[A-Z]\w*|LMHeadModel|PreTrainedModel|Model)$", "", n).lower()
        if base in squash:
            return squash[base]
    for sub in ("text_config", "t5_config", "model_config"):
        if isinstance(cfg.get(sub), dict) and cfg[sub].get("model_type"):
            return str(cfg[sub]["model_type"]).lower()
    return ""


# =========================================================================================== architecture
ATTN_KEY = re.compile(r"attn|attention|mha|mixer", re.I)
SLOT_RE = [("qkv", re.compile(r"^(c_attn|wqkv|qkv|query_key_value|qkv_proj|w_pack|att_proj)$", re.I)),
           ("q", re.compile(r"^(q_proj|query|wq|q|q_lin)$", re.I)),
           ("k", re.compile(r"^(k_proj|key|wk|k|k_lin)$", re.I)),
           ("v", re.compile(r"^(v_proj|value|wv|v|v_lin)$", re.I)),
           ("o", re.compile(r"^(o_proj|out_proj|c_proj|wo|o|dense|out_lin|proj|out)$", re.I)),
           ("q_norm", re.compile(r"^(q_norm|q_layernorm|query_layernorm|q_ln|query_norm)$", re.I)),
           ("k_norm", re.compile(r"^(k_norm|k_layernorm|key_layernorm|k_ln|key_norm)$", re.I))]
CROSS_KEY = re.compile(r"encdec|cross|encoder_attn", re.I)


def _split(name: str):
    """'<prefix>.<L>.<rest>' at the FIRST numeric path segment -> (prefix, L, rest parts), else None."""
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p.isdigit():
            return ".".join(parts[:i]), int(p), parts[i + 1:]
    return None


def find_stacks(src: Source) -> dict:
    """Attention stacks keyed by tower and kind: {label: {"prefix", "root", "cross", "layers": {L: {slot: name}}}}."""
    stacks: dict[str, dict] = {}
    for n in src.names():
        if n.endswith("in_proj_weight"):
            sp = _split(n[: -len("in_proj_weight")].rstrip("."))
            if sp is None:
                continue
            prefix, L, mod = sp
            slot, ancestors = "qkv", mod
        elif n.endswith(".weight"):
            sp = _split(n[: -len(".weight")])
            if sp is None or not sp[2]:
                continue
            prefix, L, mod = sp
            leaf = mod[-1]
            slot = next((s for s, rx in SLOT_RE if rx.match(leaf)), None)
            if slot is None:
                continue
            ancestors = mod[:-1]
        else:
            continue
        j = next((i for i, a in enumerate(ancestors) if ATTN_KEY.search(a)), None)
        if j is None:
            continue
        root = ".".join(ancestors[: j + 1])
        label = f"{prefix}.#.{root}" if prefix else f"#.{root}"
        st = stacks.setdefault(label, {"label": label, "prefix": prefix, "root": root,
                                       "cross": bool(CROSS_KEY.search(root)), "layers": {}})
        st["layers"].setdefault(L, {}).setdefault(slot, n)
    out = {}
    for label, st in stacks.items():
        st["layers"] = {L: e for L, e in st["layers"].items() if "o" in e and ("qkv" in e or all(s in e for s in "qkv"))}
        if st["layers"]:
            out[label] = st
    return out


def _sub_configs(cfg: dict, label: str) -> list[dict]:
    """Config dicts to search, most specific first: the tower's own config, the top level, any other nested one."""
    lab = label.lower()
    first = []
    for tok, sub in (("text", "text_config"), ("vision", "vision_config"), ("visual", "vision_config"),
                     ("image", "vision_config"), ("audio", "audio_config"), ("speech", "audio_config"),
                     ("decoder", "decoder"), ("encoder", "encoder")):
        if tok in lab and isinstance(cfg.get(sub), dict):
            first.append(cfg[sub])
    rest = [v for k, v in cfg.items() if isinstance(v, dict) and v not in first and k != "auto_map"]
    return first + [cfg] + rest


class Arch:
    """One attention stack of a checkpoint, resolved: head counts, fused layout, norms, MLPs, embeddings."""

    def __init__(self, src: Source, stack: str | None = None):
        self.src = src
        stacks = find_stacks(src)
        if not stacks:
            raise ValueError("no attention heads found (attention-free architecture, or an unknown naming scheme)")
        if stack:
            hits = [l for l in stacks if l == stack] or [l for l in stacks if stack.lower() in l.lower()]
            if len(hits) != 1:
                raise ValueError(f"stack {stack!r} matches {len(hits)} of the attention stacks {sorted(stacks)}")
            self.st = stacks[hits[0]]
        elif len(stacks) == 1:
            self.st = next(iter(stacks.values()))
        else:
            raise ValueError(f"this model has several attention stacks: pass stack= one of {sorted(stacks)}")
        self.stacks = sorted(stacks)
        self.label, self.prefix, self.root, self.cross = (self.st["label"], self.st["prefix"], self.st["root"],
                                                          self.st["cross"])
        self.layers = sorted(self.st["layers"])
        self.cfgs = _sub_configs(src.config, self.label)
        self.mt = src.model_type
        side = "decoder" if "decoder" in self.label.lower() else "encoder" if "encoder" in self.label.lower() else None
        nh_keys = ([f"{side}_attention_heads"] if side else []) + ["num_attention_heads", "n_head", "num_heads",
                                                                   "n_heads", "attention_heads"]
        self.nh = int(self.cfg(*nh_keys, default=0) or 0)
        if not self.nh:
            raise ValueError("config lacks the head count (num_attention_heads / n_head / num_heads ...)")
        mq = self.cfg("multi_query", default=None)
        nkv = self.cfg("num_key_value_heads", "n_head_kv", "num_kv_heads", "n_kv_heads", "multi_query_group_num",
                       "kv_heads", default=None)
        if nkv is None and mq and self.mt in ("falcon", "gpt_bigcode"):
            nkv = 1
        if self.mt in ("falcon", "refinedweb", "refinedwebmodel") and not self.cfg("new_decoder_architecture",
                                                                                   default=False):
            nkv = 1 if self.cfg("multi_query", default=True) else self.nh    # Falcon ignores num_kv_heads here
        self.nkv = int(nkv or self.nh)
        e0 = self.st["layers"][self.layers[0]]
        d_cfg = int(self.cfg("hidden_size", "n_embd", "d_model", "embed_dim", "hidden_dim", "model_dim", "dim",
                             default=0) or 0)
        d_shape = self._infer_d(e0)
        self.d = d_shape if d_cfg != d_shape else d_cfg          # the weights decide when the config disagrees
        self.layout = self._layout(e0)
        self.dh = self._infer_dh(e0)
        self.rep = max(self.nh // max(self.nkv, 1), 1)
        self.qk_norm = "q_norm" in e0 or "k_norm" in e0
        self.post_ln = self._post_ln()
        self.rotary = self._rotary()
        self.pos_kind = self._pos_kind()
        archs = " ".join(str(a) for a in (src.config.get("architectures") or []))
        self.causal = (("decoder" in self.label.lower() and not self.cross)
                       or bool(self.cfg("is_decoder", default=False))
                       or (("CausalLM" in archs or "LMHeadModel" in archs)
                           and not self.cfg("is_encoder_decoder", default=False)))

    # ------------------------------------------------------------------ config and shapes
    def cfg(self, *keys, default=None):
        for c in self.cfgs:
            for k in keys:
                if k in c and c[k] not in (None, ""):
                    return c[k]
        return default

    def _lin(self, name: str) -> np.ndarray:
        """A projection's weight as (out, in)."""
        w = self.src.get(name)
        return w.T if self.src.conv1d else w

    def _lin_shape(self, name: str) -> tuple:
        s = self.src.shape(name)
        return (s[1], s[0]) if self.src.conv1d and len(s) == 2 else s

    def _infer_d(self, e0) -> int:
        return int(self._lin_shape(e0["o"])[0])

    def _layout(self, e0) -> str:
        if "qkv" not in e0:
            return "separate"
        leaf = e0["qkv"].split(".")[-2] if e0["qkv"].endswith(".weight") else "in_proj_weight"
        mt = self.mt
        if mt in ("falcon", "refinedweb", "refinedwebmodel"):
            if self.cfg("new_decoder_architecture", default=False):
                return "grouped"
            return "standard" if self.cfg("multi_query", default=True) else "per_head"
        if mt in PER_HEAD_QKV:
            return "per_head"
        if mt in GROUPED_QKV:
            return "grouped"
        if mt in CODEGEN_QKV:
            return "codegen"
        if leaf.lower() in ("c_attn", "wqkv", "w_pack", "att_proj", "in_proj_weight", "qkv") or \
                (leaf.lower() == "qkv_proj" and mt not in CODEGEN_QKV) or \
                (leaf.lower() == "query_key_value" and mt in ("chatglm", "glm")):
            return "standard"
        raise ValueError(f"fused QKV '{leaf}' of model_type {mt or 'unknown'!r} has no known layout; refusing to "
                         "guess (known: GPT-2/MosaicBERT/MPT/Phi-3 standard, GPT-NeoX/BLOOM per head, Falcon, "
                         "CodeGen/ProGen2, InternLM2)")

    def _mp_num(self) -> int:
        if self.mt == "codegen":
            return 4
        for f in ("modeling_progen.py", "modeling_codegen.py"):
            p = self.src._file(f)
            if p:
                m = re.search(r"mp_num\s*=\s*(\d+)", Path(p).read_text(errors="ignore"))
                if m:
                    return int(m.group(1))
        raise ValueError(f"cannot find mp_num for the {self.mt} fused QKV layout; refusing to guess")

    def _infer_dh(self, e0) -> int:
        if "qkv" in e0:
            out = self._lin_shape(e0["qkv"])
            out = out[0] if out[1] == self.d else out[1]
            per = (self.nh + 2 * self.nkv) if self.layout in ("standard", "grouped") else 3 * self.nh
            if self.layout == "per_head" and self.nkv != self.nh:
                raise ValueError("per-head interleaved QKV with grouped keys is not a known layout")
            if out % per:
                raise ValueError(f"fused QKV has {out} outputs, not a multiple of {per} heads")
            return out // per
        q = self._lin_shape(e0["q"])
        out = q[0] if q[1] == self.d else q[1]
        if out % self.nh:
            raise ValueError(f"query projection has {out} outputs for {self.nh} heads")
        return out // self.nh

    # ------------------------------------------------------------------ heads
    def heads(self, L: int, fold: str = "none") -> list[dict]:
        """Per head: Q (d_head x d), K, V (d_head x d), O (d x d_head) in the residual basis; with fold="gain" the
        layer's pre-attention norm gain is folded into Q, K, V. QK-norm gains are folded into Q and K."""
        e, nh, nkv, dh, d = self.st["layers"][L], self.nh, self.nkv, self.dh, self.d
        if "qkv" in e:
            W = self._lin(e["qkv"])
            if W.shape[1] != d and W.shape[0] == d:
                W = W.T
            if self.layout == "standard":
                q, k, v = np.split(W, [nh * dh, nh * dh + nkv * dh], axis=0)
                q, k, v = q.reshape(nh, dh, d), k.reshape(nkv, dh, d), v.reshape(nkv, dh, d)
            elif self.layout == "per_head":
                Wv = W.reshape(nh, 3, dh, d)
                q, k, v = Wv[:, 0], Wv[:, 1], Wv[:, 2]
            elif self.layout == "grouped":
                Wv = W.reshape(nkv, nh // nkv + 2, dh, d)
                q, k, v = Wv[:, :-2].reshape(nh, dh, d), Wv[:, -2], Wv[:, -1]
            else:                                              # codegen: mp blocks of [Q; V; K]
                mp = self._mp_num()
                Wv = W.reshape(mp, 3, nh // mp, dh, d)
                q, v, k = (Wv[:, i].reshape(nh, dh, d) for i in range(3))
        else:
            def part(name, n):
                w = self._lin(name)
                if w.shape[1] != d and w.shape[0] == d:
                    w = w.T
                return w.reshape(n, dh, d)
            q, k, v = part(e["q"], nh), part(e["k"], nkv), part(e["v"], nkv)
        O = self._lin(e["o"])
        if O.shape[0] != d and O.shape[1] == d:
            O = O.T
        gq, gk = self._qk_gains(e, "q_norm", nh), self._qk_gains(e, "k_norm", nkv)
        g = self.norm_gain(L, "attn") if fold == "gain" else None
        out = []
        for h in range(nh):
            kh = h // self.rep
            Q, K, V = q[h].copy(), k[kh].copy(), v[kh].copy()
            if gq is not None:
                Q = Q * gq[h][:, None]
            if gk is not None:
                K = K * gk[kh][:, None]
            if g is not None:
                Q, K, V = Q * g[None, :], K * g[None, :], V * g[None, :]
            hd = {"Q": Q, "K": K, "V": V, "O": O[:, h * dh:(h + 1) * dh]}
            if gq is not None or gk is not None:
                hd["q_gain"] = None if gq is None else gq[h]
                hd["k_gain"] = None if gk is None else gk[kh]
            out.append(hd)
        return out

    def _qk_gains(self, e: dict, slot: str, n: int):
        if slot not in e:
            return None
        g = self._gain(e[slot])
        if g.size == self.dh:
            return np.tile(g.reshape(1, -1), (n, 1))
        if g.size == n * self.dh:
            return g.reshape(n, self.dh)
        raise ValueError(f"{e[slot]} has {g.size} gains for {n} heads of {self.dh}")

    # ------------------------------------------------------------------ norms
    def _gain(self, name: str) -> np.ndarray:
        g = self.src.get(name).reshape(-1)
        return g + 1.0 if self.mt.startswith("gemma") else g

    def layer_prefix(self, L: int) -> str:
        return f"{self.prefix}.{L}." if self.prefix else f"{L}."

    def _find(self, L: int, rels: list[str]) -> str | None:
        base = self.layer_prefix(L)
        low = {n.lower(): n for n in self.src.names() if n.startswith(base)}
        for r in rels:
            n = low.get((base + r + ".weight").lower())
            if n:
                return n
        return None

    def _post_ln(self) -> bool:
        if self.mt in ("wav2vec2", "hubert", "wavlm", "data2vec-audio", "unispeech", "unispeech-sat", "sew"):
            return not bool(self.cfg("do_stable_layer_norm", default=False))
        L0 = self.layers[0]
        return self._norm_name(L0, "attn") is None and self._find(L0, [f"{self.root}.output.LayerNorm",
                                                                       "attention.output.LayerNorm"]) is not None

    def _norm_name(self, L: int, which: str) -> str | None:
        r = self.root
        parent = r.rsplit(".", 1)[0] if "." in r else None
        if which == "attn":
            if self.mt in ("wav2vec2", "hubert", "wavlm", "data2vec-audio", "unispeech", "unispeech-sat", "sew"):
                return self._find(L, ["layer_norm"]) if self.cfg("do_stable_layer_norm", default=False) else None
            rels = [f"{r}.layernorm", f"{r}.layer_norm", f"{r}.norm", f"{r}_layer_norm", f"{r}_layernorm", f"{r}_norm"]
            rels += [f"{parent}.layer_norm"] if parent else []
            rels += ["ln_1", "input_layernorm", "layer_norm1", "norm1", "norm_1", "layernorm_before", "attention_norm",
                     "ln_attn", "pre_attention_layernorm", "attn_norm", "ln1", "input_norm", "self_attn_layer_norm"]
            return self._find(L, rels)
        if which == "mlp":
            if self.post_ln:
                return self._find(L, [f"{r}.output.LayerNorm", "attention.output.LayerNorm", "layer_norm"])
            rels = ["ln_2", "pre_feedforward_layernorm", "post_attention_layernorm", "layer_norm2", "norm2", "norm_2",
                    "layernorm_after", "ffn_norm", "final_layer_norm", "ln_mlp", "LayerNorm"]
            ff = self._ff_sublayer(L)
            if ff:
                rels = [f"{ff}.layer_norm"] + rels
            return self._find(L, rels) or self._norm_name(L, "attn")        # parallel blocks share the input norm
        if which == "post_mlp":
            return self._find(L, ["output.LayerNorm", "mlp.layernorm", "final_layer_norm"])
        raise ValueError(which)

    def _ff_sublayer(self, L: int) -> str | None:
        base = self.layer_prefix(L)
        for n in self.src.names():
            if n.startswith(base) and re.search(r"\.(DenseReluDense|DenseGatedActDense)\.", n):
                return n[len(base):].split(".DenseReluDense")[0].split(".DenseGatedActDense")[0]
        return None

    def norm_gain(self, L: int, which: str):
        n = self._norm_name(L, which)
        return None if n is None else self._gain(n)

    def _norm_kind(self, name: str) -> str:
        if self.src.has(name[: -len("weight")] + "bias"):
            return "layer"
        if any("rms_norm_eps" in c for c in self.cfgs) or self.mt in RMS_TYPES:
            return "rms"
        return "layer"

    def apply_norm(self, name: str | None, X: np.ndarray) -> np.ndarray:
        """Apply the norm `name` (weights from the checkpoint) to rows X."""
        if name is None:
            return X
        eps = float(self.cfg("layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps", "norm_eps", default=1e-5))
        g = self._gain(name)
        if self._norm_kind(name) == "rms":
            return X / np.sqrt((X ** 2).mean(1, keepdims=True) + eps) * g
        b = name[: -len("weight")] + "bias"
        Xc = X - X.mean(1, keepdims=True)
        out = Xc / np.sqrt((Xc ** 2).mean(1, keepdims=True) + eps) * g
        return out + self.src.get(b) if self.src.has(b) else out

    def norm(self, L: int, which: str, X: np.ndarray) -> np.ndarray:
        return self.apply_norm(self._norm_name(L, which), X)

    # ------------------------------------------------------------------ positions
    def _rotary(self):
        pet = str(self.cfg("position_embedding_type", default="") or "").lower()
        rope = (pet == "rotary" or self.mt in ROPE_TYPES and pet not in ("absolute", "alibi")
                or self.cfg("rope_theta", "rotary_pct", "rotary_dim", "partial_rotary_factor", "rotary_emb_base",
                            default=None) is not None)
        if not rope or self.mt in ALIBI_TYPES or self.cfg("alibi", default=False) or \
                self.cfg("alibi_starting_size", default=None) is not None:
            return None
        if self.mt == "esm" and pet != "rotary":
            return None
        rd = self.cfg("rotary_dim", default=None)
        rd = int(rd) if rd else int(round(self.dh * float(self.cfg("rotary_pct", "partial_rotary_factor", default=1.0))))
        rd -= rd % 2
        base = float(self.cfg("rope_theta", "rotary_emb_base", "rotary_base", default=10000.0))
        layout = "interleaved" if self.mt in ("gptj", "codegen", "progen") else "half"
        return {"dim": rd, "base": base, "layout": layout} if rd > 0 else None

    def _pos_kind(self) -> str:
        pet = str(self.cfg("position_embedding_type", default="") or "").lower()
        if self.mt in ALIBI_TYPES or self.cfg("alibi", default=False) or \
                self.cfg("alibi_starting_size", default=None) is not None or pet == "alibi":
            return "alibi"
        if self.rotary is not None:
            return "rotary"
        if self.mt in T5_TYPES or pet in ("relative_key", "relative_key_query") or self.mt.startswith("deberta"):
            return "relative"
        return "absolute" if self.positions() is not None else "none"

    def _tower_ok(self, name: str) -> bool:
        lab = self.label.lower()
        nl = name.lower()
        for a, b in (("decoder", "encoder"), ("encoder", "decoder"), ("text", "vision"), ("vision", "text"),
                     ("text", "visual"), ("visual", "text")):
            if a in lab.split("#")[0] and b in nl and a not in nl:
                return False
        return True

    def positions(self):
        """The stack's learned absolute position table (n_pos x d), if any."""
        best = None
        for n in self.src.names():
            if re.search(r"(^|\.)(wpe|position_embeddings|embed_positions|pos_embed|position_embedding)(\.weight)?$",
                         n) and self._tower_ok(n):
                P = self.src.get(n)
                P = P.reshape(-1, P.shape[-1]) if P.ndim == 3 and P.shape[0] == 1 else P
                if P.ndim == 2 and P.shape[1] == self.d:
                    k = len(_common(n, self.prefix))
                    if best is None or k > best[0]:
                        best = (k, P)
        return None if best is None else best[1]

    # ------------------------------------------------------------------ embeddings and output side
    def _pick(self, pattern: str, want_rows: int | None = None):
        cands = []
        for n in self.src.names():
            if re.search(pattern, n, re.I) and "position" not in n.lower() and self._tower_ok(n):
                s = self.src.shape(n)
                if len(s) == 2 and s[1] == self.d and (want_rows is None or s[0] == want_rows):
                    cands.append((len(_common(n, self.prefix)), n))
        return max(cands)[1] if cands else None

    def embedding_name(self):
        return self._pick(r"(^|\.)(wte|word_embeddings|embed_tokens|tok_embeddings|token_embedding|embed_in|shared|"
                          r"embedding)\.weight$")

    def embedding(self):
        n = self.embedding_name()
        return (n, self.src.get(n)) if n else (None, None)

    def _embed_rows(self, E_rows: np.ndarray) -> np.ndarray:
        """Token embeddings as the first layer receives them, positions left out: + token type 0 and the embedding
        norm when the model has them."""
        tt = self._pick(r"token_type_embeddings\.weight$")
        X = E_rows + (self.src.rows(tt, 0, 1) if tt else 0.0)
        en = None
        for n in self.src.names():
            if re.search(r"(^|\.)(word_embeddings_layernorm|embeddings\.layernorm|embeddings\.layer_norm|emb_ln|"
                         r"embed_layer_norm|ln_embd|embedding_norm)\.weight$", n, re.I) and self._tower_ok(n):
                en = n
                break
        return self.apply_norm(en, X)

    def token_input(self, ids, L: int, E: np.ndarray | None = None) -> np.ndarray:
        """What layer L reads for each token id (before its own pre-attention norm), attention left out (the
        token-only path, as in MAPS): the embedding for the first layer; for later layers the embedding plus the
        first layer's MLP (post-LN models: the first layer's norms applied as the model does)."""
        if E is None:
            name = self.embedding_name()
            if name is None:
                raise ValueError(f"stack {self.label} has no token embedding: token naming needs one")
            E0 = np.stack([self.src.rows(name, int(i), int(i) + 1)[0] for i in ids]) if len(ids) < 4096 else \
                self.src.get(name)[np.asarray(ids)]
        else:
            E0 = E[np.asarray(ids)]
        X = self._embed_rows(E0)
        L0 = self.layers[0]
        if L == L0:
            return X
        if self.post_ln:
            a = self.norm(L0, "mlp", X)
            return self.norm(L0, "post_mlp", a + self.mlp_apply(L0, a))
        return X + self.mlp_apply(L0, self.norm(L0, "mlp", X))

    def head_input(self, X: np.ndarray, L: int) -> np.ndarray:
        """Rows X as a head of layer L reads them: through its pre-attention norm (pre-LN models)."""
        return X if self.post_ln else self.norm(L, "attn", X)

    def _final(self):
        """(final norm name or None, transform {dense, norm, act} or None, unembedding name or None, bias name)."""
        names = self.src.names()
        fin = None
        for pat in (r"(^|\.)(ln_f|final_layer_norm|final_layernorm|norm_f|emb_layer_norm_after)\.weight$",
                    r"(^|\.)(model\.norm|decoder\.layer_norm|encoder\.layer_norm|norm)\.weight$"):
            c = [n for n in names if re.search(pat, n) and _split(n) is None and self._tower_ok(n)]
            if c:
                fin = max(c, key=lambda n: len(_common(n, self.prefix)))
                break
        tf = None
        for dense, nrm in (("cls.predictions.transform.dense", "cls.predictions.transform.LayerNorm"),
                           ("lm_head.dense", "lm_head.layer_norm"),
                           ("generator_predictions.dense", "generator_predictions.LayerNorm")):
            if self.src.has(dense + ".weight"):
                tf = {"dense": dense, "norm": nrm + ".weight" if self.src.has(nrm + ".weight") else None}
                break
        U, bias = None, None
        for n in ("lm_head.weight", "lm_head.decoder.weight", "cls.predictions.decoder.weight", "embed_out.weight",
                  "output.weight", "proj_out.weight", "generator_lm_head.weight", "lm_head.linear.weight"):
            if self.src.has(n):
                U = n
                break
        for b in ("cls.predictions.bias", "cls.predictions.decoder.bias", "lm_head.bias", "lm_head.decoder.bias",
                  "generator_lm_head.bias"):
            if self.src.has(b):
                bias = b
                break
        return fin, tf, U, bias

    def output_side(self) -> dict:
        """The output path for written vectors, and which spaces it uses."""
        fin, tf, U, bias = self._final()
        E_name = self.embedding_name()
        tied = U is None
        desc = []
        if fin and not self.post_ln:
            desc.append(f"final norm {fin}")
        if tf:
            desc.append(f"MLM transform {tf['dense']} (+ activation, norm)")
        desc.append(f"unembedding {U}" if U else
                    (f"input embedding {E_name} (tied" + (" or no output head in this checkpoint)" if not tf else ")")))
        return {"final_norm": None if self.post_ln else fin, "transform": tf, "U": U or E_name, "bias": bias,
                "tied": tied, "describe": "; ".join(desc)}

    def unembed(self, X: np.ndarray, out: dict | None = None, U: np.ndarray | None = None) -> np.ndarray:
        """Logits over the vocabulary for written vectors X (n x d), through the model's output side."""
        o = out or self.output_side()
        if o["U"] is None:
            raise ValueError("no unembedding or token embedding to name directions")
        X = self.apply_norm(o["final_norm"], X)
        if o["transform"]:
            Wd = self.src.get(o["transform"]["dense"] + ".weight")
            bd = self.src.get(o["transform"]["dense"] + ".bias") if self.src.has(o["transform"]["dense"] + ".bias") else 0
            # ESM-family LM heads apply GELU whatever the MLP uses (NT-v2: SiLU GLU in the layers, GELU in the head)
            name = "gelu" if o["transform"]["dense"].startswith("lm_head.") and self.mt == "esm" else self.act_name()
            X = _act(name)(X @ Wd.T + bd)
            X = self.apply_norm(o["transform"]["norm"], X)
        Um = U if U is not None else self.src.get(o["U"])
        logits = X @ Um.T
        if o["bias"]:
            b = self.src.get(o["bias"])
            if b.shape[0] == logits.shape[1]:
                logits = logits + b
        return logits

    # ------------------------------------------------------------------ MLP
    def act_name(self) -> str:
        a = self.cfg("hidden_act", "activation_function", "hidden_activation", "feed_forward_proj", "activation",
                     default=None)
        if isinstance(a, str):
            a = a.lower()
            if a.startswith("gated-"):
                a = {"gated-gelu": "gelu_new", "gated-silu": "silu"}.get(a, a[len("gated-"):])
            return a
        ffn = self.cfg("ffn_config", default=None)
        if isinstance(ffn, dict) and isinstance(ffn.get("ffn_act_fn"), dict):
            return str(ffn["ffn_act_fn"].get("name", "gelu")).lower()
        if self.mt == "esm":                  # NT-v2's custom ESM uses a SiLU GLU and names no activation
            m = self.mlp(self.layers[0])
            return "silu" if m.get("fused_glu") else "gelu"
        return "gelu"

    def mlp(self, L: int, expert: int | None = None) -> dict:
        """The MLP of layer L: {up, gate, down (names), fused_glu, experts, router, shared}."""
        base = self.layer_prefix(L)
        slots, experts, router, shared = {}, {}, None, {}
        for n in self.src.names():
            if not n.startswith(base) or not n.endswith(".weight"):
                continue
            rel = n[len(base):-len(".weight")].split(".")
            if any(ATTN_KEY.search(a) for a in rel[:-1]):
                continue
            leaf, path = rel[-1].lower(), ".".join(rel).lower()
            ex = re.search(r"experts\.(\d+)\.", ".".join(rel) + ".")
            if leaf == "gate" and len(rel) >= 2 and not ex:
                router = n
                continue
            if leaf == "shared_expert_gate":
                shared["gate_scalar"] = n
                continue
            kind = ("gate" if leaf in ("gate_proj", "w1", "wi_0") else
                    "up" if leaf in ("up_proj", "c_fc", "fc1", "w3", "wi_1", "wi", "dense_h_to_4h", "gated_layers",
                                     "fc_in") or path.endswith("intermediate.dense") else
                    "down" if leaf in ("down_proj", "c_proj", "fc2", "w2", "wo", "dense_4h_to_h", "fc_out") or
                    path.endswith("output.dense") else None)
            if kind is None:
                continue
            if ex:
                experts.setdefault(int(ex.group(1)), {})[kind] = n
            elif "shared_expert" in path:
                shared[kind] = n
            else:
                slots.setdefault(kind, n)
        out = {**slots, "experts": experts, "router": router, "shared": shared if "down" in shared else None}
        if expert is not None:
            if expert not in experts:
                raise ValueError(f"layer {L} has experts {sorted(experts)}; no expert {expert}")
            out = {**experts[expert], "experts": experts, "router": router, "shared": None, "expert": expert}
        if "up" in out and "down" in out:
            n_down = self._lin_shape(out["down"])[1]
            out["fused_glu"] = "gate" not in out and self._lin_shape(out["up"])[0] == 2 * n_down
        return out

    def _ffn(self, m: dict, X: np.ndarray, act) -> np.ndarray:
        def lin(name):
            W = self._lin(name)
            b = name[: -len("weight")] + "bias"
            return W, (self.src.get(b) if self.src.has(b) else 0.0)
        Wu, bu = lin(m["up"])
        if Wu.shape[1] != self.d:
            Wu = Wu.T
        Wd, bd = lin(m["down"])
        if Wd.shape[0] != self.d:
            Wd = Wd.T
        h = X @ Wu.T + bu
        if "gate" in m:
            Wg, bg = lin(m["gate"])
            if Wg.shape[1] != self.d:
                Wg = Wg.T
            h = act(X @ Wg.T + bg) * h
        elif m.get("fused_glu"):
            n = Wd.shape[1]
            h = act(h[:, :n]) * h[:, n:]
        else:
            h = act(h)
        return h @ Wd.T + bd

    def mlp_apply(self, L: int, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """The layer's MLP on rows X (mixture-of-experts layers: routed with their router, top-k as configured)."""
        m = self.mlp(L)
        act = _act(self.act_name())
        out = np.zeros_like(X)
        for i in range(0, len(X), chunk):
            Xi = X[i:i + chunk]
            if m["experts"]:
                if m["router"] is None:
                    raise ValueError(f"layer {L} has experts but no router")
                R = self.src.get(m["router"])
                logits = Xi @ R.T
                p = np.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                k = int(self.cfg("num_experts_per_tok", "moe_top_k", "top_k", default=2))
                top = np.argsort(-p, 1)[:, :k]
                w = np.take_along_axis(p, top, 1)
                if self.mt == "mixtral" or self.cfg("norm_topk_prob", default=self.mt == "mixtral"):
                    w = w / w.sum(1, keepdims=True)
                y = np.zeros_like(Xi)
                for e in np.unique(top):
                    rows, slot = np.nonzero(top == e)
                    y[rows] += w[rows, slot][:, None] * self._ffn({**m["experts"][int(e)],
                                                                    "fused_glu": False}, Xi[rows], act)
                if m["shared"]:
                    ys = self._ffn({**m["shared"], "fused_glu": False}, Xi, act)
                    if m["shared"].get("gate_scalar"):
                        ys = ys * (1 / (1 + np.exp(-(Xi @ self.src.get(m["shared"]["gate_scalar"]).reshape(-1, 1)))))
                    y += ys
                out[i:i + chunk] = y
            else:
                if "up" not in m or "down" not in m:
                    raise ValueError(f"no MLP found in layer {L}")
                out[i:i + chunk] = self._ffn(m, Xi, act)
        return out

    # ------------------------------------------------------------------ memory
    def layer_bytes(self) -> int:
        """float32 bytes of one layer's per-head factors (Q, K, V, O)."""
        return 4 * self.d * self.dh * (2 * self.nh + 2 * self.nkv)

    def vocab_size(self) -> int:
        n = self.embedding_name()
        return int(self.src.shape(n)[0]) if n else 0


def _common(a: str, b: str) -> list[str]:
    out = []
    for x, y in zip(a.split("."), b.split(".")):
        if x != y:
            break
        out.append(x)
    return out


def _act(name: str):
    name = (name or "gelu").lower()
    if name in ("gelu", "gelu_python", "gelu_10"):
        from scipy.special import erf
        return lambda z: 0.5 * z * (1 + erf(z / np.sqrt(2.0)))
    if name in ("gelu_new", "gelu_fast", "gelu_pytorch_tanh", "gelu_accurate", "gelu_tanh"):
        return lambda z: 0.5 * z * (1 + np.tanh(0.7978845608028654 * (z + 0.044715 * z ** 3)))
    if name == "quick_gelu":
        return lambda z: z / (1 + np.exp(-1.702 * z))
    if name in ("silu", "swish", "swiglu"):
        return lambda z: z / (1 + np.exp(-z))
    if name == "relu":
        return lambda z: np.maximum(z, 0)
    if name == "relu2":
        return lambda z: np.maximum(z, 0) ** 2
    if name == "tanh":
        return np.tanh
    if name == "sigmoid":
        return lambda z: 1 / (1 + np.exp(-z))
    raise ValueError(f"unknown activation {name!r}")


def _budget(need_bytes: float, max_gb: float | None, what: str) -> dict:
    import psutil
    avail = psutil.virtual_memory().available / 2 ** 30
    budget = float(max_gb) if max_gb else 0.5 * avail
    need = need_bytes / 2 ** 30
    if need > budget:
        raise MemoryError(f"{what} needs about {need:.3g} GB of float32 working memory; the budget is {budget:.3g} GB "
                          f"({'max_gb' if max_gb else 'half the available memory'}): lower max_gap or raise max_gb")
    return {"estimated_gb": round(need, 4), "budget_gb": round(budget, 1)}


def heads(src: Source, stack: str | None = None, fold: str = "none") -> dict:
    """Per layer of one attention stack: per-head Q, K, V (d_head x d) and O (d x d_head) in the residual-stream
    basis (all layers at once: for small models; the tools stream layer by layer)."""
    a = Arch(src, stack)
    return {"layers": {L: a.heads(L, fold) for L in a.layers}, "d_model": a.d, "n_heads": a.nh, "n_kv_heads": a.nkv,
            "d_head": a.dh, "stack": a.label, "layout": a.layout, "qk_norm": a.qk_norm}


# =========================================================================================== signatures
def _rot(dh: int, rot: dict, delta: int) -> np.ndarray:
    """R(delta) of rotary position embeddings in the head's d_head basis, with delta = query position - key
    position: q^T R(delta) k is the rotated score."""
    R = np.eye(dh)
    r = rot["dim"]
    th = rot["base"] ** (-np.arange(0, r, 2) / r) * delta
    c, s = np.cos(th), np.sin(th)
    for i in range(r // 2):
        a, b = (i, i + r // 2) if rot["layout"] == "half" else (2 * i, 2 * i + 1)
        R[a, a], R[a, b], R[b, a], R[b, b] = c[i], s[i], -s[i], c[i]
    return R


def _content(Ra, Rb, A, B, R=None) -> float:
    M = Ra @ (R if R is not None else np.eye(Ra.shape[0])) @ Rb.T
    sv = np.linalg.svd(M, compute_uv=False)
    tr = np.trace((R if R is not None else np.eye(Ra.shape[0])) @ (B.T @ A))
    return float(tr / (sv.sum() + 1e-12))


OFFSETS = (-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32)


def _head_signature(arch: Arch, L: int, h: int, w: dict) -> dict:
    A, B = w["Q"].T, w["K"].T                              # W_QK = A B^T  (d x d, rank <= d_head)
    Ra, Rb = np.linalg.qr(A)[1], np.linalg.qr(B)[1]
    ev = np.linalg.eigvals(w["V"] @ w["O"])                # nonzero eigenvalues of W_OV = W_O W_V
    r = {"head": f"{L}.{h}", "layer": L, "index": h,
         "copying": round(float(ev.real.sum() / (np.abs(ev).sum() + 1e-12)), 3),
         "content_match": round(_content(Ra, Rb, A, B), 3)}
    if arch.qk_norm:
        r["qk_norm"] = True
    if arch.rotary:
        # offsets are key - query, as in _positional ("-1 = the previous token"); R(delta) takes query - key, so
        # it is applied at -o. A causal model sees only earlier keys (o < 0).
        offs = [o for o in OFFSETS if not (arch.causal and o > 0)]
        vals = {o: _content(Ra, Rb, A, B, _rot(arch.dh, arch.rotary, -o)) for o in offs}
        best = max(vals, key=lambda o: abs(vals[o]))
        r["content_match_best_offset"] = {"offset": best, "value": round(vals[best], 3)}
    return r


def _positional(arch: Arch, hs: list[dict], max_pos: int = 256) -> dict:
    """First-layer attention by position offset from the position table alone (centred and normalised as a
    LayerNorm would, read by the heads' W_Q / W_K in the same fold variant as every other signature)."""
    P = arch.positions()[:max_pos]
    Pc = P - P.mean(0, keepdims=True)
    Pc = Pc / (np.linalg.norm(Pc, axis=1, keepdims=True) + 1e-9) * np.sqrt(Pc.shape[1])
    K = min(8, len(P) - 1)
    offs = range(-K, 1) if arch.causal else range(-K, K + 1)
    out = {}
    for h, w in enumerate(hs):
        S = (Pc @ w["Q"].T) @ (Pc @ w["K"].T).T            # query position i, key position j
        mean = {o: float(np.mean(np.diagonal(S, offset=o))) for o in offs}
        best = max(mean, key=mean.get)
        vals = np.array(list(mean.values()))
        out[h] = {"peak_offset": best, "peak_z": round(float((mean[best] - vals.mean()) / (vals.std() + 1e-9)), 2)}
    return out


def _factors(hs: list[dict], rep: int) -> dict:
    """What composition needs of one layer, at d_head size."""
    nh = len(hs)
    kv = list(range(0, nh, rep))
    qr = lambda M: np.linalg.qr(M)[1]
    f = {"Ocat": np.concatenate([w["O"] for w in hs], 1),                    # d x nh*dh
         "Bt": np.concatenate([hs[i]["K"] for i in kv], 0),                 # n_kv*dh x d  (B^T per kv head)
         "Vcat": np.concatenate([hs[i]["V"] for i in kv], 0),               # n_kv*dh x d
         "Ra": np.stack([qr(w["Q"].T) for w in hs]),                        # nh x dh x dh
         "Rv": np.stack([qr(w["V"].T) for w in hs]),                        # V V^T = Rv^T Rv
         "kvmap": np.array([h // rep for h in range(nh)])}
    Rb = np.stack([qr(w["K"].T) for w in hs])
    Ro = np.stack([qr(w["O"]) for w in hs])
    f["qk_n"] = np.array([np.linalg.norm(f["Ra"][h] @ Rb[h].T) for h in range(nh)])
    f["ov_n"] = np.array([np.linalg.norm(Ro[h] @ f["Rv"][h].T) for h in range(nh)])
    f["v_n"] = np.array([np.linalg.norm(w["V"]) for w in hs])
    f["dh"] = hs[0]["Q"].shape[0]
    return f


def _compose(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray]:
    """K- and V-composition of every head of the later layer (b) with every head of the earlier layer (a):
    ||A2 B2^T O1 V1||_F / (||A2 B2^T|| ||O1 V1||) and ||V2 O1 V1|| / (||V2|| ||O1 V1||). Returns (nh_b, nh_a) each."""
    dh = a["dh"]
    nh_a = a["Ocat"].shape[1] // dh
    G = (b["Bt"] @ a["Ocat"]).reshape(-1, dh, nh_a, dh)[b["kvmap"]]          # nh_b x dh x nh_a x dh
    T = np.einsum("hij,hjkl->hikl", b["Ra"], G)
    T = np.einsum("hikl,kml->hikm", T, a["Rv"])
    kc = np.sqrt((T ** 2).sum((1, 3))) / (b["qk_n"][:, None] * a["ov_n"][None, :] + 1e-12)
    H = (b["Vcat"] @ a["Ocat"]).reshape(-1, dh, nh_a, dh)[b["kvmap"]]
    H = np.einsum("hikl,kml->hikm", H, a["Rv"])
    vc = np.sqrt((H ** 2).sum((1, 3))) / (b["v_n"][:, None] * a["ov_n"][None, :] + 1e-12)
    return kc, vc


def _scan(arch: Arch, max_gap: int | None, fold: str, want_comp: bool = True, want_sig: bool = True):
    """One pass over the layers (streamed): signatures, and composition within max_gap held in a sliding window."""
    from collections import deque
    sig, pairs = [], []
    window: deque = deque()
    gap = max_gap or len(arch.layers)
    pos = arch.pos_kind == "absolute"
    for L in arch.layers:
        hs = arch.heads(L, fold)
        if want_sig:
            p = _positional(arch, hs) if pos and L == arch.layers[0] else {}
            for h, w in enumerate(hs):
                r = _head_signature(arch, L, h, w)
                if h in p:
                    r["positional"] = p[h]
                sig.append(r)
        if want_comp:
            f = _factors(hs, arch.rep)
            while window and L - window[0][0] > gap:
                window.popleft()
            for L1, f1 in window:
                kc, vc = _compose(f1, f)
                pairs.append((L1, L, kc, vc))
            window.append((L, f))
        del hs
    return sig, pairs


def _comp_table(pairs, top: int) -> list[dict]:
    if not pairs:
        return []
    allk = np.concatenate([p[2].ravel() for p in pairs])
    allv = np.concatenate([p[3].ravel() for p in pairs])
    mk, sk, mv, sv = allk.mean(), allk.std() + 1e-12, allv.mean(), allv.std() + 1e-12
    rows = []
    for L1, L2, kc, vc in pairs:
        z = np.maximum((kc - mk) / sk, (vc - mv) / sv)
        idx = np.argsort(-z.ravel())[:top]
        for i in idx:
            h2, h1 = np.unravel_index(i, z.shape)
            rows.append({"from": f"{L1}.{h1}", "to": f"{L2}.{h2}", "k_composition": round(float(kc[h2, h1]), 4),
                         "v_composition": round(float(vc[h2, h1]), 4),
                         "k_composition_z": round(float((kc[h2, h1] - mk) / sk), 2),
                         "v_composition_z": round(float((vc[h2, h1] - mv) / sv), 2)})
    rows.sort(key=lambda o: -max(o["k_composition_z"], o["v_composition_z"]))
    return rows[:top]


def composition(H: dict, top: int = 25, max_gap: int | None = None) -> list[dict]:
    """K- and V-composition from a heads() dict (all layers in memory; the tools use the streamed scan)."""
    Ls = sorted(H["layers"])
    rep = max(H["n_heads"] // max(H.get("n_kv_heads", H["n_heads"]), 1), 1)
    fs = {L: _factors(H["layers"][L], rep) for L in Ls}
    pairs = [(L1, L2, *_compose(fs[L1], fs[L2])) for i, L1 in enumerate(Ls) for L2 in Ls[i + 1:]
             if not (max_gap and L2 - L1 > max_gap)]
    return _comp_table(pairs, top)


def analyze(repo: str, revision: str | None = None, top: int = 15, composition_top: int = 25,
            max_gap: int | None = 4, save_to: str | None = None, stack: str | None = None,
            max_gb: float | None = None, fold: str = "none") -> dict:
    """Weight-only survey of one attention stack: signatures, the most distinctive heads per signature, and the
    strongest head-to-head compositions. Layers are streamed; nothing is run."""
    src = Source(repo, revision)
    arch = Arch(src, stack)
    gap = max_gap or len(arch.layers)
    mem = _budget(arch.layer_bytes() * (min(gap, len(arch.layers)) + 2) + 4.0 * 3 * arch.d * arch.d,
                  max_gb, "this weight survey")
    sig, pairs = _scan(arch, max_gap, fold)
    rank = lambda key, rev=False: [r["head"] for r in sorted(sig, key=lambda r: (-r[key] if not rev else r[key]))[:top]]
    out = {"model": repo, "stack": arch.label, "stacks": arch.stacks, "n_layers": len(arch.layers),
           "n_heads": arch.nh, "n_kv_heads": arch.nkv, "d_model": arch.d, "d_head": arch.dh,
           "qkv_layout": arch.layout, "positions": arch.pos_kind, "rotary": arch.rotary, "qk_norm": arch.qk_norm,
           "causal": arch.causal, "fold": fold, "memory": mem,
           "most_copying": rank("copying"), "most_suppressing": rank("copying", True),
           "most_content_matching": rank("content_match"), "composition": _comp_table(pairs, composition_top),
           "signatures": sig}
    pos = [r for r in sig if "positional" in r]
    if pos:
        out["positional_note"] = ("learned absolute positions, first layer only (direct path from the position "
                                  "table); " + ("causal offsets" if arch.causal else "both directions"))
        out["previous_position_heads"] = [r["head"] for r in sorted(
            (r for r in pos if r["positional"]["peak_offset"] == -1), key=lambda r: -r["positional"]["peak_z"])[:top]]
    else:
        out["positional_note"] = (f"positions are {arch.pos_kind}: no learned absolute table this test could read "
                                  "(rotary, ALiBi and relative models are skipped)")
    if arch.rotary:
        out["rotary_note"] = ("content_match is at offset 0 (where rotary is the identity); content_match_best_offset "
                              "is the relative offset where it peaks")
    if arch.qk_norm:
        out["qk_norm_note"] = "QK-norm: gains folded; logits are normalised per token, W_QK gives their bilinear form"
    if save_to:                                   # the full per-head table goes to a file; the reply keeps the summary
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        Path(save_to).write_text(json.dumps(out, indent=1, default=float))
        named = set(out["most_copying"] + out["most_suppressing"] + out["most_content_matching"]
                    + out.get("previous_position_heads", []))
        out = {**out, "signatures": [r for r in sig if r["head"] in named], "full_table": save_to}
    return out


def signatures(src: Source, H: dict | None = None, stack: str | None = None, fold: str = "none") -> list[dict]:
    """Per-head signatures of one stack (compatibility: H is ignored; the stack is read from src)."""
    return _scan(Arch(src, stack), None, fold, want_comp=False)[0]


# =========================================================================================== vocabulary
def _vocab(src: Source) -> list[str] | None:
    f = src._file("tokenizer.json")
    if f:
        model = json.loads(Path(f).read_text()).get("model", {})
        v = model.get("vocab")
        if isinstance(v, dict):
            return [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])]
        if isinstance(v, list):                                  # unigram: [[piece, score], ...]
            return [p[0] if isinstance(p, (list, tuple)) else str(p) for p in v]
    f = src._file("vocab.txt")
    if f:
        return Path(f).read_text().splitlines()
    f = src._file("vocab.json")
    if f:
        v = json.loads(Path(f).read_text())
        return [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])]
    tok = _tokenizer(src)
    if tok is not None:
        try:
            return tok.convert_ids_to_tokens(list(range(len(tok))))
        except Exception:
            return None
    return None


def _tokenizer(src: Source):
    """The model's tokenizer WITHOUT remote code (a repo's custom tokenizer code is never run here)."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(src.local) if src.local else src.repo, revision=src.revision,
                                             trust_remote_code=False)
    except Exception:
        return None


def _token_ids(src: Source, items: list[str]) -> tuple[list[int | None], str]:
    """Map strings to single token ids (the item must be ONE token of the model's vocabulary)."""
    vocab = _vocab(src)
    index = {t: i for i, t in enumerate(vocab)} if vocab else {}
    tok = _tokenizer(src)
    out = []
    for it in items:
        tid = None
        for cand in (it, "Ġ" + it, "▁" + it):
            if cand in index:
                tid = index[cand]
                break
        if tid is None and tok is not None:
            for text in (it, " " + it):
                ids = tok(text, add_special_tokens=False)["input_ids"]
                if len(ids) == 1:
                    tid = ids[0]
                    break
        out.append(tid)
    return out, ("loaded without remote code" if tok is not None else "unavailable without remote code; vocabulary "
                 "file only")


def _token_names(vocab, idx):
    return [vocab[j] if vocab and j < len(vocab) else str(int(j)) for j in idx]


def _all_inputs(arch: Arch, L: int, chunk: int = 4096, norm: str = "attn") -> np.ndarray:
    """What layer L reads for EVERY token (through its pre-attention norm, or its pre-MLP norm with norm="mlp"; the
    token-only path: embedding, plus the first layer's MLP after the first layer), in chunks."""
    name = arch.embedding_name()
    V = arch.src.shape(name)[0]
    out = []
    for a in range(0, V, chunk):
        E = arch.src.rows(name, a, min(V, a + chunk))
        X = arch._embed_rows(E)
        if L != arch.layers[0]:
            L0 = arch.layers[0]
            if arch.post_ln:
                g = arch.norm(L0, "mlp", X)
                X = arch.norm(L0, "post_mlp", g + arch.mlp_apply(L0, g))
            else:
                X = X + arch.mlp_apply(L0, arch.norm(L0, "mlp", X))
        if not arch.post_ln or norm == "mlp":         # post-LN: the stream is normalised; its MLP reads LN_att(x)
            X = arch.norm(L, norm, X)
        out.append(X)
    return np.concatenate(out)


def explain_head(repo: str, head: str, k: int = 12, revision: str | None = None, stack: str | None = None,
                 max_gb: float | None = None) -> dict:
    """Which tokens a head's strongest OV directions read from and write toward (module docstring: the spaces)."""
    src = Source(repo, revision)
    arch = Arch(src, stack)
    if arch.cross:
        raise ValueError("token naming is defined for self-attention stacks (a cross-attention head reads the other "
                         "tower's states)")
    L, h = (int(x) for x in head.split("."))
    if L not in arch.st["layers"] or not 0 <= h < arch.nh:
        raise ValueError(f"no head {head} in stack {arch.label}")
    V = arch.vocab_size()
    if not V:
        return {"error": f"stack {arch.label} has no token embedding to name directions"}
    mem = _budget(4.0 * V * arch.d * 3 + 4.0 * 4096 * 4 * arch.d * 4, max_gb, "explain_head")
    w = arch.heads(L, fold="none")[h]
    vocab = _vocab(src)
    # W_OV = O V at d_head size: O = Qo Ro, V^T = Qv Rv  ->  W_OV = Qo (Ro Rv^T) Qv^T
    Qo, Ro = np.linalg.qr(w["O"])
    Qv, Rv = np.linalg.qr(w["V"].T)
    Us, s, Wt = np.linalg.svd(Ro @ Rv.T)
    U_out, V_in = Qo @ Us, Qv @ Wt.T
    X = _all_inputs(arch, L)                                         # V x d, as the head reads tokens
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    out_side = arch.output_side()
    scale = float(np.median(np.linalg.norm(X, axis=1)))
    res = {"head": head, "stack": arch.label, "spaces": {
        "reads": ("token embedding" if L == arch.layers[0] else "token embedding + the first layer's MLP (attention "
                  "left out)") + (", through the head's pre-attention norm" if not arch.post_ln else ""),
        "writes": out_side["describe"]}, "memory": mem, "directions": []}
    for i in range(min(3, len(s))):
        reads = Xn @ V_in[:, i]
        logits = arch.unembed((U_out[:, i] * scale)[None, :], out_side)[0]
        logits_neg = arch.unembed((-U_out[:, i] * scale)[None, :], out_side)[0]
        res["directions"].append({"strength": round(float(s[i]), 3),
                                  "reads": _token_names(vocab, np.argsort(-np.abs(reads))[:k]),
                                  "writes": _token_names(vocab, np.argsort(-logits)[:k]),
                                  "writes_negative": _token_names(vocab, np.argsort(-logits_neg)[:k])})
    return res


def _derangement(n: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def relation_heads(repo: str, pairs: list[list[str]], top: int = 10, k: int = 10, revision: str | None = None,
                   effective: bool = True, stack: str | None = None, null_sets: int = 200,
                   max_gb: float | None = None) -> dict:
    """Score every head on a FUNCTION given as example pairs [a, b] ("a maps to b"): through the head's OV circuit,
    from a as the head reads it (effective=True: embedding + first MLP for later layers, through the head's
    pre-attention norm) to the logits the written vector gives through the OUTPUT side (unembedding after the final
    norm), does b come out above a itself (b_over_a) and in the top k (top_k_hit)? key = b_over_a + 0.5 top_k_hit.
    Controls: per head, random derangements of the pairs (p_value); for the BEST head, the null distribution of the
    best key over `null_sets` derangements (a head below its 95th percentile is indistinguishable from random pairs);
    and the direct path without any head. The model is never run."""
    src = Source(repo, revision)
    arch = Arch(src, stack)
    if arch.cross:
        raise ValueError("relation_heads needs a self-attention stack")
    if not arch.vocab_size():
        return {"error": f"stack {arch.label} has no token embedding"}
    ids, tok_note = _token_ids(src, [x for p in pairs for x in p[:2]])
    good = [(ids[2 * i], ids[2 * i + 1]) for i in range(len(pairs)) if ids[2 * i] is not None and ids[2 * i + 1] is not None]
    if len(good) < 5:
        return {"error": f"only {len(good)} of {len(pairs)} pairs are single tokens of this model's vocabulary"}
    a = np.array([g[0] for g in good])
    b = np.array([g[1] for g in good])
    n = len(a)
    V = arch.vocab_size()
    mem = _budget(4.0 * (V * arch.d * 2 + n * V * 3) + arch.layer_bytes() * 2, max_gb, "relation_heads")
    out_side = arch.output_side()
    U = src.get(out_side["U"])
    rng = np.random.default_rng(0)
    null_sets = max(20, int(null_sets))
    perms = [_derangement(n, rng) for _ in range(null_sets)]
    vocab_b = np.unique(b)
    col = {int(t): j for j, t in enumerate(vocab_b)}
    bcol = np.array([col[int(t)] for t in b])

    def key_stats(logits):
        """logits (n x V) of the written vectors -> real key, per-pair ranks, and keys for each derangement."""
        self_l = logits[np.arange(n), a]
        sortd = np.sort(logits, 1)
        Lb = logits[:, vocab_b]                                    # n x |B|
        rank_b = V - np.stack([np.searchsorted(sortd[i], Lb[i], side="right") for i in range(n)])   # tokens above
        over = Lb > self_l[:, None]
        hit = rank_b < k
        idx = np.arange(n)
        real = (over[idx, bcol].mean(), hit[idx, bcol].mean(), rank_b[idx, bcol].mean())
        nulls = np.array([over[idx, bcol[p]].mean() + 0.5 * hit[idx, bcol[p]].mean() for p in perms])
        return real, nulls

    cache: dict = {}
    rows, null_max = [], np.full(null_sets, -np.inf)
    first = arch.layers[0]
    for L in arch.layers:
        if effective and L not in cache:
            cache.clear()
            cache[L] = arch.head_input(arch.token_input(a, L), L)
        Xin = cache[L] if effective else arch.head_input(arch.token_input(a, first), L)
        for h, w in enumerate(arch.heads(L, fold="none")):
            X = (Xin @ w["V"].T) @ w["O"].T                         # what the head writes when attending to a
            (over, hit, mrank), nulls = key_stats(arch.unembed(X, out_side, U))
            key = over + 0.5 * hit
            null_max = np.maximum(null_max, nulls)
            rows.append({"head": f"{L}.{h}", "key": round(float(key), 3), "b_over_a": round(float(over), 3),
                         "top_k_hit": round(float(hit), 3), "mean_rank": round(float(mrank), 1),
                         "null_key_mean": round(float(nulls.mean()), 3),
                         "p_value": round(float((1 + np.sum(nulls >= key)) / (1 + len(nulls))), 4)})
    (b_over, b_hit, _), b_null = key_stats(arch.unembed(arch.token_input(a, first), out_side, U))
    q95 = float(np.quantile(null_max, 0.95))
    rows.sort(key=lambda r: -r["key"])
    for r in rows:
        r["beats_best_of_random"] = bool(r["key"] > q95)
    best = rows[0]
    return {"pairs_used": n, "pairs_given": len(pairs), "k": k, "stack": arch.label, "tokenizer": tok_note,
            "spaces": {"reads": "embedding + first MLP for later layers, through each head's pre-attention norm"
                                if effective else "token embedding", "writes": out_side["describe"]},
            "direct_path": {"key": round(float(b_over + 0.5 * b_hit), 3), "b_over_a": round(float(b_over), 3),
                            "top_k_hit": round(float(b_hit), 3)},
            "null_best_head": {"sets": null_sets, "mean": round(float(null_max.mean()), 3), "q95": round(q95, 3),
                               "best_head_p": round(float((1 + np.sum(null_max >= best["key"])) / (1 + null_sets)), 4)},
            "heads": rows[:top], "memory": mem,
            "reading": "A head implements the relation when its key (b above a itself, plus b in the top k) beats "
                       "the BEST head's key on random pairings of the same tokens (null_best_head.q95; "
                       "beats_best_of_random) and the direct path without a head. A per-head p_value alone ignores "
                       "that the best of all heads was picked. Confirm by running only that head on real inputs."}


# =========================================================================================== MLP neurons
def mlp_neurons(repo: str, layer: int, top: int = 10, k: int = 8, revision: str | None = None,
                stack: str | None = None, expert: int | None = None, max_gb: float | None = None) -> dict:
    """Per neuron of one MLP layer, from weights: how its output direction relates to what it reads (cosine of input
    and output vectors: >0 amplifies what it detects, <0 suppresses it, ~0 writes something new), and which tokens its
    input and output directions align with. Gated MLPs (separate gate/up, or a fused GLU with the activated half
    first) report the gate (what the neuron detects) and the linear half; mixture-of-experts layers need expert=."""
    src = Source(repo, revision)
    arch = Arch(src, stack)
    L = int(layer)
    if L not in arch.st["layers"]:
        raise ValueError(f"no layer {L} in stack {arch.label}")
    m = arch.mlp(L)
    if m["experts"] and expert is None:
        return {"error": f"layer {L} is a mixture of {len(m['experts'])} experts routed by {m['router']}: pass "
                         f"expert=<0..{max(m['experts'])}>"}
    if expert is not None:
        m = arch.mlp(L, expert)
    if "up" not in m or "down" not in m:
        return {"error": f"no MLP found for layer {L} (found {sorted(k_ for k_ in m if m[k_])})"}

    def rows_of(name):                                  # rows = neurons, columns = residual dims
        W = arch._lin(name)
        return W if W.shape[1] == arch.d else W.T
    down = arch._lin(m["down"])
    down = down.T if down.shape[0] == arch.d else down    # neurons x d
    n = down.shape[0]
    up = rows_of(m["up"])
    gate, lin = None, None
    if "gate" in m:
        gate, lin = rows_of(m["gate"]), up
    elif up.shape[0] == 2 * n:                            # fused GLU: activated half first (MosaicBERT, NT-v2)
        gate, lin = up[:n], up[n:]
    reads = gate if gate is not None else up
    cos = lambda X, Y: (X * Y).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(Y, axis=1) + 1e-9)
    c = cos(reads, down)
    sv = np.linalg.svd(down, compute_uv=False)
    eff_rank = float((sv.sum() ** 2) / ((sv ** 2).sum() + 1e-12))
    strength = np.linalg.norm(down, axis=1) * np.linalg.norm(reads, axis=1)
    pick = np.argsort(-strength)[:top]
    out = {"layer": L, "stack": arch.label, "neurons": int(n), "gated": gate is not None,
           "activation": arch.act_name(), "output_effective_rank": round(eff_rank, 1),
           "input_output_cosine": {"amplify(>0.3)": int((c > 0.3).sum()), "suppress(<-0.3)": int((c < -0.3).sum()),
                                   "new(|c|<0.1)": int((np.abs(c) < 0.1).sum())}}
    if expert is not None:
        out["expert"] = int(expert)
    V = arch.vocab_size()
    vocab = _vocab(src) if V else None
    named = bool(V) and not arch.cross
    if named:
        out["memory"] = _budget(4.0 * V * arch.d * 3, max_gb, "mlp_neurons token naming")
        X = _all_inputs(arch, L, norm="mlp")
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        out_side = arch.output_side()
        Um = src.get(out_side["U"])
        scale = float(np.median(np.linalg.norm(X, axis=1)))
        writes = lambda vec: _token_names(vocab, np.argsort(-arch.unembed((vec / (np.linalg.norm(vec) + 1e-9) * scale)[None],
                                                                         out_side, Um)[0])[:k])
        out["spaces"] = {"reads": "token inputs as this layer's MLP reads them (embedding, + first MLP after the "
                                  "first layer, through the pre-MLP norm)", "writes": out_side["describe"]}
        if m.get("router") and expert is not None:
            r = src.get(m["router"])[expert]
            out["routed_tokens"] = _token_names(vocab, np.argsort(-(Xn @ r))[:k])
    out["strongest"] = []
    for i in pick:
        rec = {"neuron": int(i), "in_out_cos": round(float(c[i]), 3)}
        if lin is not None:
            rec["linear_half_out_cos"] = round(float(cos(lin[i:i + 1], down[i:i + 1])[0]), 3)
        if named:
            rec["reads"] = _token_names(vocab, np.argsort(-(Xn @ reads[i]))[:k])
            if lin is not None:
                rec["linear_half_reads"] = _token_names(vocab, np.argsort(-(Xn @ lin[i]))[:k])
            rec["writes"] = writes(down[i])
        out["strongest"].append(rec)
    return out


# =========================================================================================== cross-model fingerprints
def _fingerprint(w: dict, n_sv: int = 16) -> np.ndarray:
    A, B = w["Q"].T, w["K"].T
    Ra, Rb = np.linalg.qr(A)[1], np.linalg.qr(B)[1]
    qk = np.linalg.svd(Ra @ Rb.T, compute_uv=False)
    VO = w["V"] @ w["O"]
    ov = np.linalg.svd(VO, compute_uv=False)
    ev = np.linalg.eigvals(VO)

    def shape(s):
        s = np.sort(s)[::-1][:n_sv]
        s = s / (s.sum() + 1e-12)
        return np.pad(s, (0, n_sv - len(s)))
    phase = np.histogram(np.angle(ev), bins=8, range=(-np.pi, np.pi), weights=np.abs(ev))[0]
    phase = phase / (phase.sum() + 1e-12)
    copying = ev.real.sum() / (np.abs(ev).sum() + 1e-12)
    content = np.trace(B.T @ A) / (qk.sum() + 1e-12)
    return np.concatenate([shape(qk), shape(ov), phase, [copying, content]])


def fingerprints(repo: str, revision: str | None = None, stack: str | None = None, fold: str = "none") -> dict:
    arch = Arch(Source(repo, revision), stack)
    n_layers = max(arch.layers) + 1
    out = {}
    for L in arch.layers:                                   # streamed: one layer's heads at a time
        for h, w in enumerate(arch.heads(L, fold=fold)):
            out[f"{L}.{h}"] = np.concatenate([_fingerprint(w), [L / max(n_layers - 1, 1)]])
    return out


def match_heads(repo_a: str, head: str, repo_b: str, top: int = 10, use_depth: bool = False,
                stack_a: str | None = None, stack_b: str | None = None) -> dict:
    """The heads of model B whose basis-invariant fingerprint (QK and OV singular-value shapes, OV eigenvalue phases,
    copying, content matching; optionally relative depth) is closest to one head of model A -- across architectures
    and fields -- with a null: the best match every OTHER head of A finds in B. A match no better than what a typical
    head of A finds says nothing specific. EXPLORATORY: confirm a match by running both on inputs where the function
    varies."""
    fa = fingerprints(repo_a, stack=stack_a)
    same = repo_a == repo_b and (stack_a or None) == (stack_b or None)
    fb = fa if same else fingerprints(repo_b, stack=stack_b)
    if head not in fa:
        return {"error": f"{head} not in {repo_a}"}
    cut = None if use_depth else -1
    keys = list(fb)
    M = np.stack([fb[k_][:cut] for k_ in keys])
    mu, sd = M.mean(0), M.std(0) + 1e-9
    Ms = (M - mu) / sd
    Mn = Ms / (np.linalg.norm(Ms, axis=1, keepdims=True) + 1e-12)

    def sims(name, x):
        xs = (x[:cut] - mu) / sd
        s_ = Mn @ (xs / (np.linalg.norm(xs) + 1e-12))
        if same:                                            # within one model a head trivially matches itself
            s_[keys.index(name)] = -np.inf
        return s_
    sim = sims(head, fa[head])
    order = [i for i in np.argsort(-sim) if np.isfinite(sim[i])]
    others = np.array([sims(k_, v).max() for k_, v in fa.items() if k_ != head])
    best = sim[order[0]]
    pct = float((others < best).mean()) if len(others) else float("nan")
    fin = sim[np.isfinite(sim)]
    return {"query": f"{repo_a}:{head}", "in": repo_b, "same_model": same,
            "matches": [{"head": keys[i], "similarity": round(float(sim[i]), 3)} for i in order[:top]],
            "similarity_median_over_all_heads": round(float(np.median(fin)), 3),
            "null": {"best_match_of_other_heads_median": round(float(np.median(others)), 3) if len(others) else None,
                     "best_match_of_other_heads_q95": round(float(np.quantile(others, 0.95)), 3) if len(others) else None,
                     "percentile_of_this_best_match": round(pct, 3),
                     "specific": bool(len(others) and best > np.quantile(others, 0.95))},
            "note": "exploratory signature; a match is specific only above the q95 of the best matches every other "
                    "head of A finds; confirm by running"}


# =========================================================================================== circuit motifs
def motifs(repo: str, first: dict | None = None, second: dict | None = None, kind: str = "k", min_z: float = 3.0,
           max_gap: int | None = 4, top: int = 15, revision: str | None = None, stack: str | None = None,
           max_gb: float | None = None, fold: str = "none") -> dict:
    """Pairs (earlier head -> later head) that compose (kind "k": the later head's KEYS read the earlier head's
    output; "v": its VALUES do) with z above min_z, where each head meets a signature filter, e.g.
    first={}, second={"copying": 0.5, "content_match": 0.2} (minimum values). The documented "find the earlier copy"
    circuit is a K-composition into a copying head."""
    src = Source(repo, revision)
    arch = Arch(src, stack)
    gap = max_gap or len(arch.layers)
    mem = _budget(arch.layer_bytes() * (min(gap, len(arch.layers)) + 2) + 4.0 * 3 * arch.d * arch.d, max_gb, "motifs")
    sig_rows, pairs = _scan(arch, max_gap, fold)
    sig = {r["head"]: r for r in sig_rows}
    comp = _comp_table(pairs, top=10 ** 9)
    key = "k_composition_z" if kind == "k" else "v_composition_z"
    ok = lambda h, f: all(sig[h].get(m_, -1e9) >= v for m_, v in (f or {}).items())
    hits = [c for c in comp if c[key] >= min_z and ok(c["from"], first) and ok(c["to"], second)]
    hits.sort(key=lambda c: -c[key])
    return {"motif": {"first": first, "second": second, "composition": kind, "min_z": min_z}, "stack": arch.label,
            "fold": fold, "memory": mem,
            "matches": [{**c, "from_sig": {k_: sig[c["from"]][k_] for k_ in ("copying", "content_match")},
                         "to_sig": {k_: sig[c["to"]][k_] for k_ in ("copying", "content_match")}} for c in hits[:top]]}
