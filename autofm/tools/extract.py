"""EXTRACT: cut an exact piece of a pretrained donor into a fragment folder (runtime: autofm/tools/fragment_runtime.py).

  extract_part(handle, module, out_dir, ...)        a PREFIX: raw input -> `module` (the donor's own tokenizer or
                                                     processor, as recorded), optionally only some units.
  extract_span(handle, start, end, out_dir, ...)    a MID-MODEL piece: the stream entering `start` (in the donor's
                                                     residual space, e.g. a junction's output) -> `end`.
  extract_heads(handle, layer, heads, out_dir, ...) chosen attention HEADS of one layer, from the residual stream
                                                     entering the layer: their summed contribution (or, with
                                                     include_mlp, the whole layer running only those heads).

How a cut is made exact (no output replay, no input re-creation by hand):
  - the donor's own code runs the piece: the fragment rebuilds the donor's classes with every parameter on the meta
    device (no memory) in the donor's loaded dtype and attention implementation, with the config truncated to the cut
    where the layer count is a config field, and materializes only what the piece uses;
  - what it uses is MEASURED: the modules that execute (plus every member of an executed MoE/branch list, whether or
    not the probe inputs routed to it), and, for mid-model pieces, gradients of the piece's output with respect to
    every executed tensor: modules before `start` whose gradient is exactly zero (their output is replaced by the
    stream) are rebuilt as zeros instead of stored; for heads, the query/key/value/output tensors are kept only on the
    rows/columns the selected heads use (any fused layout: the support is read off the gradient);
  - PARITY: the fragment is rebuilt from the written folder and compared with the donor's own computation on real
    inputs (prefix: the raw probe inputs; mid-model: the donor's own hidden state entering `start`), position by
    position on valid tokens, in the donor's dtype; a FAKE control (the same fragment with its stored tensors re-drawn,
    as the judge's random fakes are) must miss by far more; a mid-model piece must give identical output for two
    different dummies (proof that everything it computes flows through `start`). A fragment that fails is not written.
  - PINNED: the donor's config, tokenizer/processor files and remote code are copied into the fragment (donor/), the
    revision is the resolved commit; nothing is read from the hub at judge time.
  - tensor_map: every stored tensor -> its donor checkpoint key and slice, each verified against the
    checkpoint at extraction. Recipe inputs live beside them under recipe keys and are listed in recipe_keys: WSP
    edits made on the handle (wsp.<i>.*, re-solved from the part's own weights in every arm) and an output projection
    (conn.mu / conn.P, from `directions`; derive it with connector_pls / connector_pca so every arm re-fits it).
"""
from __future__ import annotations

import inspect
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from . import fragment_runtime as fr
from . import see

LAYER_COUNT_KEYS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers", "encoder_layers", "num_encoder_layers")
_HIDDEN_NAMES = ("hidden_states", "hidden_state", "x", "hidden", "input", "inputs_embeds", "inputs")


# ---------------------------------------------------------------------------------------------- structure
def _named(model) -> dict:
    return dict(model.named_modules())


def main_stack(model) -> str:
    """The donor's repeated layer stack: among module lists of two or more members of ONE class (layers, not a
    pipeline of different modules), the one holding the most parameters (an MoE expert list sits inside one layer;
    a filter's Sequential mixes classes). Ties: the shallowest."""
    named = _named(model)
    best, score = None, None
    for name, mod in named.items():
        if not isinstance(mod, (torch.nn.ModuleList, torch.nn.Sequential)) or len(mod) < 2:
            continue
        kids = [c for c in mod._modules.values() if c is not None]
        if len({type(c) for c in kids}) != 1:
            continue
        n = sum(p.numel() for c in kids for p in c.parameters())
        if n == 0:
            continue
        key = (n, -name.count("."))
        if score is None or key > score:
            best, score = name, key
    if best is None:
        raise ValueError("no repeated layer stack (a module list of layers of one class) found in this model")
    return best


def stack_index(model, path: str) -> tuple[str, int] | None:
    """(stack, i) when `path` is the i-th layer of the main stack or inside it."""
    if not path:
        return None
    stack = main_stack(model)
    if path == stack or not path.startswith(stack + "."):
        return None
    head = path[len(stack) + 1:].split(".")[0]
    return (stack, int(head)) if head.isdigit() else None


def span_layers(model, start: str, end: str) -> tuple[int, int] | None:
    """Stack indices covered by start..end (start '' = from the first layer)."""
    try:
        s, e = stack_index(model, start), stack_index(model, end)
    except ValueError:
        return None
    if e is None:
        return None
    return (s[1] if s else 0, e[1])


_OUT_NAMES = {"o_proj", "out_proj", "c_proj", "wo", "o", "dense", "proj", "out"}
_QKV = re.compile(r"(^|\.)(q|k|v|q_proj|k_proj|v_proj|query|key|value|c_attn|qkv|wqkv|query_key_value|in_proj)$", re.I)


def _is_linear(mod) -> bool:
    return isinstance(mod, torch.nn.Linear) or (type(mod).__name__ == "Conv1D" and getattr(mod, "weight", None) is not None)


def _attention_ancestor(rel: str) -> bool:
    parts = rel.split(".")[:-1]
    return any(re.search(r"attn|attention|mixer", p, re.I) for p in parts)


def out_proj_candidates(model, layer_path: str) -> list[str]:
    named = _named(model)
    out = []
    for name, mod in named.items():
        if not name.startswith(layer_path + ".") or not _is_linear(mod):
            continue
        rel = name[len(layer_path) + 1:]
        last = rel.split(".")[-1]
        if _QKV.search(rel):
            continue
        if (last in _OUT_NAMES and _attention_ancestor(name)) or name.endswith("attention.output.dense"):
            out.append(name)
    self_attn = [n for n in out if "cross" not in n.lower() and "encdec" not in n.lower()]
    return self_attn or out


def head_count(model) -> int:
    cfg = getattr(model, "config", None)
    for key in ("num_attention_heads", "n_head", "num_heads", "encoder_attention_heads", "n_heads"):
        for c in (cfg, getattr(cfg, "text_config", None)):
            v = getattr(c, key, None) if c is not None else None
            if isinstance(v, int) and v > 0:
                return v
    raise ValueError("the config declares no attention head count: this model has no addressable heads")


def _proj_in_width(mod) -> int:
    if isinstance(mod, torch.nn.Linear):
        return int(mod.in_features)
    return int(mod.weight.shape[0])                     # Conv1D stores (in, out)


def head_shape(model, out_proj: str) -> tuple[int, int]:
    nh = head_count(model)
    width = _proj_in_width(_named(model)[out_proj])
    if width % nh:
        raise ValueError(f"{out_proj} reads {width} features, not a multiple of the {nh} heads")
    return nh, width // nh


def out_proj_of(model, layer_or_module: str, override: str = "") -> str:
    """The attention output projection inside a layer (or the given module): the linear map whose input is the
    concatenation of the heads' outputs. Found by name (an output-projection name under an attention module) and
    checked against the head count."""
    named = _named(model)
    if override:
        if override not in named or not _is_linear(named[override]):
            raise ValueError(f"out_proj {override!r} is not a linear module of this model")
        head_shape(model, override)
        return override
    if layer_or_module in named and is_out_proj(model, layer_or_module):
        return layer_or_module
    cands = out_proj_candidates(model, layer_or_module)
    good = []
    for c in cands:
        try:
            head_shape(model, c)
            good.append(c)
        except ValueError:
            continue
    if len(good) == 1:
        return good[0]
    if not good:
        raise ValueError(f"no attention output projection found under {layer_or_module!r}; pass out_proj= one of its "
                         f"linear modules (list_modules)")
    raise ValueError(f"several attention output projections under {layer_or_module!r}: {good}; pass out_proj=")


def is_out_proj(model, path: str) -> bool:
    mod = _named(model).get(path)
    if mod is None or not _is_linear(mod):
        return False
    rel = path.split(".")
    return (rel[-1] in _OUT_NAMES and any(re.search(r"attn|attention|mixer", p, re.I) for p in rel[:-1])) or \
        path.endswith("attention.output.dense")


def out_proj_weight(model, path: str) -> torch.Tensor:
    """(d_model, n_heads * d_head) float view of the output projection."""
    W, _, _ = fr.linear_view(_named(model)[path])
    return W.detach().float().cpu()


def attention_module_of(model, out_proj: str) -> str | None:
    """The attention module (its outputs carry the probabilities) holding this output projection: the deepest
    ancestor whose name says attention, or the layer itself."""
    parts = out_proj.split(".")
    for i in range(len(parts) - 1, 0, -1):
        if re.search(r"attn|attention", parts[i - 1], re.I):
            return ".".join(parts[:i])
    return ".".join(parts[:-1])


def _ancestors(path: str) -> list[str]:
    parts = path.split(".")
    return [".".join(parts[:i]) for i in range(len(parts) - 1, 0, -1)]


# ---------------------------------------------------------------------------------------------- entering a piece
def _signature(fn) -> dict:
    try:
        return dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return {}


def entry_candidates(model, start: str, dim: int, rec: dict | None = None) -> list[dict]:
    """Ways into the donor for a mid-model piece, most faithful first: its top-level forward with a dummy
    inputs_embeds, with dummy input_ids, or the nearest ancestor of `start` that takes a hidden state."""
    params = _signature(model.forward)
    extra = {"use_cache": False} if "use_cache" in params else {}
    base = {"mask_kw": "attention_mask" if "attention_mask" in params else None, "extra": extra,
            "accepts_output_attentions": "output_attentions" in params}
    out = []
    emb = None
    try:
        emb = model.get_input_embeddings()
    except Exception:
        emb = None
    edim = getattr(emb, "embedding_dim", None) or (emb.weight.shape[1] if getattr(emb, "weight", None) is not None
                                                   else None)
    if "inputs_embeds" in params and edim:
        out.append({**base, "kind": "inputs_embeds", "dim": int(edim)})
    if "input_ids" in params:
        tok = (rec or {}).get("tokenizer")
        pad = getattr(tok, "pad_token_id", None) if tok is not None else None
        vocab = getattr(emb, "num_embeddings", None) or getattr(getattr(model, "config", None), "vocab_size", 2)
        out.append({**base, "kind": "input_ids", "dummy_id": int(pad) if isinstance(pad, int) else 0,
                    "vocab": int(vocab or 2)})
    named = _named(model)
    for anc in _ancestors(start):
        mod = named.get(anc)
        if mod is None or isinstance(mod, (torch.nn.ModuleList, torch.nn.ModuleDict, torch.nn.Sequential)):
            continue
        p = _signature(mod.forward)
        names = list(p)
        if names and names[0] in _HIDDEN_NAMES:
            out.append({"kind": "module", "path": anc, "dim": int(dim),
                        "mask_kw": "attention_mask" if "attention_mask" in p else None, "extra": {},
                        "accepts_output_attentions": "output_attentions" in p})
    return out


def _discover(model, entry: dict, start: str, B: int, T: int, mask: torch.Tensor) -> dict:
    """Run the entry with a dummy and find where the hidden state enters `start` (argument, layout) and, when start is
    deep in the stack, how stack layers take and return it (so the layers before start can be passthroughs)."""
    named = _named(model)
    nnz = int(mask.sum())
    info: dict = {}
    st = stack_index(model, start)
    if st and st[1] > 0:
        first = named[f"{st[0]}.0"]
        h1 = first.register_forward_pre_hook(
            lambda m, a, k: info.__setitem__("stack_arg", fr.find_hidden(a, k, B, T, nnz)), with_kwargs=True)

        def fmt(m, a, o):
            info["stack_out"] = fr.output_format(o)
            raise fr.Stop()
        h2 = first.register_forward_hook(fmt)
        try:
            with torch.no_grad():
                entry_go = fr.entry_call(model, entry, B, T, mask)
                try:
                    entry_go()
                except fr.Stop:
                    pass
        finally:
            h1.remove()
            h2.remove()
        where, lay = info.get("stack_arg", (None, None))
        stub = where is not None and info.get("stack_out") is not None and lay is not None
        info["stack"] = {"path": st[0], "start_index": st[1], "stub": bool(stub), "arg": where,
                         "out_format": info.get("stack_out")}

    def at_start(m, a, k):
        info["start"] = fr.find_hidden(a, k, B, T, nnz)
        raise fr.Stop()
    spec = {"stack": info.get("stack")}
    swapped = []
    if spec["stack"] and spec["stack"]["stub"]:
        layers = named[st[0]]
        for i in range(st[1]):
            swapped.append((i, layers._modules[str(i)]))
            layers._modules[str(i)] = fr.Passthrough(spec["stack"]["out_format"], spec["stack"]["arg"])
    h = named[start].register_forward_pre_hook(at_start, with_kwargs=True)
    try:
        with torch.no_grad():
            try:
                fr.entry_call(model, entry, B, T, mask)()
            except fr.Stop:
                pass
    finally:
        h.remove()
        for i, m in swapped:
            named[st[0]]._modules[str(i)] = m
    where, lay = info.get("start", (None, None))
    if where is None:
        raise ValueError(f"no hidden state of shape ({B}, {T}, D) enters {start!r} through this entry")
    return {"start_arg": where, "start_layout": lay, "stack": info.get("stack")}


def _same(a: torch.Tensor, b: torch.Tensor, mask) -> bool:
    if a.shape != b.shape:
        return False
    a, b = a.detach().cpu(), b.detach().cpu()
    if mask is not None and a.dim() == 3 and mask.shape == a.shape[:2]:
        m = mask.cpu().bool()
        a, b = a[m], b[m]
    return bool(torch.equal(a, b))


def inject_plan(rec: dict, start: str, end: str, x: torch.Tensor, mask: torch.Tensor, ref: torch.Tensor | None = None,
                tol: float = 0.0, heads: dict | None = None, subtract_bias: str | None = None) -> dict:
    """How to run start..end from an injected stream: the first entry that reaches `start`, whose output does not
    depend on the dummy (the piece is closed) and, when a native reference is given, reproduces it (with the same
    head mask, and the output projection's bias removed when the reference removed it)."""
    model = rec["model"]
    bias = None
    if subtract_bias:
        _, b, _ = fr.linear_view(_named(model)[subtract_bias])
        bias = b.detach() if b is not None else None
    B, T = int(x.shape[0]), int(x.shape[1])
    errors = []
    tries = []
    for entry in entry_candidates(model, start, int(x.shape[-1]), rec):
        tries.append((entry, True))
        tries.append((entry, False))                 # layers before start run for real (they may pass state on)
    for entry, stub in tries:
        try:
            d = _discover(model, entry, start, B, T, mask)
            if not stub:
                if not (d.get("stack") or {}).get("stub"):
                    continue                          # nothing was stubbed: the first try covered it
                d["stack"] = {**d["stack"], "stub": False}
            spec = {"start": start, "end": end, "entry": entry, **d}
            with torch.no_grad():
                a = fr.run(model, spec, x=x, mask=mask, heads=heads)
                b = fr.run(model, spec, x=x, mask=mask, dummy="random", heads=heads)
            m = a["mask"]
            tag = entry["kind"] + ("" if stub else " (no passthrough)")
            if not _same(a["out"], b["out"], m):
                errors.append(f"{tag}: the output depends on the dummy (not closed)")
                continue
            if ref is not None:
                got = a["out"] - bias.to(a["out"].dtype) if bias is not None else a["out"]
                err = _max_err(got, ref, m)
                if not np.isfinite(err) or err > tol * (1 + float(ref.abs().max())):
                    errors.append(f"{tag}: differs from the donor's own computation by {err:.3g}")
                    continue
            spec["end_layout"] = a["layout"]
            if "position_ids" in _signature(model.forward) and entry["kind"] in ("inputs_embeds", "input_ids"):
                e2 = {**entry, "zero_position_ids": True}
                with torch.no_grad():
                    c = fr.run(model, {**spec, "entry": e2}, x=x, mask=mask, heads=heads)
                if _same(a["out"], c["out"], m):
                    spec["entry"] = e2                      # positions do not reach the piece: any stream length works
            return spec
        except Exception as e:
            errors.append(f"{entry.get('kind')}{'@' + entry['path'] if entry.get('path') else ''}"
                          f"{'' if stub else ' (no passthrough)'}: {type(e).__name__}: {str(e)[:200]}")
    raise ValueError(f"cannot enter {start!r} with a stream and reach {end!r}: " + " | ".join(errors) +
                     ". The piece must be closed: everything `end` computes must flow through `start`.")


def _max_err(a: torch.Tensor, b: torch.Tensor, mask) -> float:
    if a.shape != b.shape:
        return float("inf")
    d = (a.detach().float().cpu() - b.detach().float().cpu()).abs()
    mask = mask.cpu() if isinstance(mask, torch.Tensor) else mask
    if mask is not None and d.dim() == 3 and mask.shape == d.shape[:2]:
        d = d[mask.to(d.device)]
    return float(d.max()) if d.numel() else 0.0


# ---------------------------------------------------------------------------------------------- native reference
def native_reference(rec: dict, batch, start: str, end: str, heads: dict | None = None,
                     subtract_bias: str | None = None) -> dict:
    """The donor's own computation on a real batch: the executed modules in order, the hidden state entering `start`
    (as (B, T, D)) and `end`'s output (as positions), with head masks if given."""
    model = rec["model"]
    named = _named(model)
    order: list[str] = []
    hooks = [m.register_forward_pre_hook(lambda mod, a, n=n: order.append(n)) for n, m in named.items()]
    spec = {"start": start, "end": end}
    try:
        with torch.no_grad():
            r = fr.run(model, spec, batch=batch, capture=["in"] if start else [], heads=heads,
                       extra=see._call_extra(model))
    finally:
        for h in hooks:
            h.remove()
    out = r["out"]
    if subtract_bias:
        _, b, _ = fr.linear_view(named[subtract_bias])
        if b is not None:
            out = out - b.detach().to(out.dtype)
    return {"order": order, "in": r.get("in"), "out": out, "mask": r["mask"], "layout": r["layout"]}


# ---------------------------------------------------------------------------------------------- donor files
_DONOR_FILES = (".json", ".txt", ".model", ".tiktoken", ".spm", ".vocab", ".bpe", ".jinja", ".tsv")
_SKIP = ("model.safetensors.index.json", "pytorch_model.bin.index.json", "README.md")


def _ref(cls_or_obj) -> tuple[str | None, str]:
    """(local module ref for remote code, class name): 'bert_layers.BertModel' for a transformers_modules class."""
    cls = cls_or_obj if isinstance(cls_or_obj, type) else type(cls_or_obj)
    mod = cls.__module__
    if mod.startswith("transformers_modules"):
        return f"{mod.rsplit('.', 1)[-1]}.{cls.__name__}", cls.__name__
    return None, cls.__name__


def donor_spec(rec: dict, dest: Path) -> dict:
    """Copy the donor's config, preprocessing files and code into dest/donor; describe how to rebuild it."""
    src = Path(rec["local_dir"])
    files = dest / "donor"
    files.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in _DONOR_FILES and f.name not in _SKIP:
            shutil.copy(f.resolve(), files / f.name)
    model = rec["model"]
    model_ref, model_cls = _ref(_full_class(rec))
    config_ref, _ = _ref(getattr(model, "config", None) or object)
    code = [f for f in src.iterdir() if f.is_file() and f.suffix == ".py"]
    if model_ref or config_ref:
        (files / "code").mkdir(exist_ok=True)
        for f in code:
            shutil.copy(f.resolve(), files / "code" / f.name)
        (files / "code" / "__init__.py").write_text("")
    return {"repo": rec.get("repo"), "revision": rec.get("revision"), "source": rec.get("source"),
            "files": "donor", "model_class": model_cls, "model_ref": model_ref, "config_ref": config_ref,
            "dtype": rec.get("dtype") or fr.dtype_name(fr.model_dtype_device(model)[0]),
            "attn_implementation": rec.get("attn_implementation"), "submodule": rec.get("submodule"),
            "trust_remote_code": rec.get("trust_remote_code", False)}


def _full_class(rec: dict):
    """The class the handle was loaded as (for an encoder-decoder donor, the whole model's class)."""
    import transformers
    name = rec.get("model_class_name")
    mod = rec.get("model_module")
    if mod and mod.startswith("transformers_modules"):
        import sys
        return getattr(sys.modules[mod], name)
    return getattr(transformers, name) if name and hasattr(transformers, name) else type(rec["model"])


def prep_record(rec: dict, kind: str, sr: int, max_length: int | None) -> dict:
    obj = rec["tokenizer"] if kind == "text" else rec["processor"]
    p = see.prep_spec(rec, kind, sr, max_length)
    if obj is not None:
        ref, name = _ref(obj)
        p["class_ref" if ref else "class"] = ref or name
    p["pad"] = rec.get("pad")
    return p


# ---------------------------------------------------------------------------------------------- tensor selection
def _depth_lists(model, start: str, end: str) -> set[str]:
    out = set()
    for p in (start, end):
        st = stack_index(model, p) if p else None
        if st:
            out.add(st[0])
    try:
        out.add(main_stack(model))
    except ValueError:
        pass
    return out


def _structural(model, executed: set[str], depth: set[str]) -> set[str]:
    """Interchangeable alternatives the probe inputs happened not to use: in a module list/dict (other than the depth
    stack) whose members are all of ONE class and of which some ran and some did not (MoE experts the router did not
    pick), every member is part of the piece, with its subtree. Lists that are pipelines of different modules, or
    whose members all ran, are left to execution and gradients."""
    named = _named(model)
    out = set()
    lists = set()
    for name in executed:
        parent = name.rpartition(".")[0]
        while parent:
            if isinstance(named.get(parent), (torch.nn.ModuleList, torch.nn.ModuleDict)) and parent not in depth:
                lists.add(parent)
            parent = parent.rpartition(".")[0]
    for parent in lists:
        kids = {k: c for k, c in named[parent]._modules.items() if c is not None}
        ran = [k for k in kids if f"{parent}.{k}" in executed]
        if len({type(c) for c in kids.values()}) != 1 or not ran or len(ran) == len(kids):
            continue
        for child in kids:
            root = f"{parent}.{child}"
            out.update(n for n in named if n == root or n.startswith(root + "."))
    return out


def _support(g: torch.Tensor):
    """The gradient's nonzero support: 'zero', 'full', or (dim, [(start, stop), ...]) when it is exactly a union of
    full slices along one dimension; None when it is not separable."""
    nz = g != 0
    if not bool(nz.any()):
        return "zero"
    if bool(nz.all()):
        return "full"
    for d in range(g.dim()):
        other = tuple(i for i in range(g.dim()) if i != d)
        along = nz.any(dim=other) if other else nz
        shape = [1] * g.dim()
        shape[d] = -1
        if torch.equal(nz, along.view(shape).expand_as(nz)):
            idx = torch.nonzero(along).flatten().tolist()
            runs, a = [], idx[0]
            for i, j in zip(idx, idx[1:] + [None]):
                if j != i + 1:
                    runs.append((a, i + 1))
                    a = j
            return d, runs
    return None


def _grads(model, spec: dict, x: torch.Tensor, mask: torch.Tensor, names: set[str], heads=None) -> dict:
    """Gradient of a random projection of the piece's output with respect to the executed tensors, with a random
    stream entering start (gradients used only to LOOK at which weights the piece reads)."""
    params = {n: p for n, p in model.named_parameters() if n.rpartition(".")[0] in names}
    old = {n: p.requires_grad for n, p in params.items()}
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    g = torch.Generator().manual_seed(7)
    try:
        with torch.enable_grad():
            r = fr.run(model, spec, x=x, mask=mask, heads=heads)
            out = r["out"].float()
            R = torch.randn(out.shape, generator=g).to(out.device)
            if r["mask"] is not None and out.dim() == 3:
                R = R * r["mask"].to(out.device)[..., None]
            (out * R).sum().backward()
        return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in params.items()}
    finally:
        for n, p in params.items():
            p.grad = None
            p.requires_grad_(old[n])


def _skeleton(rec: dict, donor: dict, overrides: dict):
    import transformers
    model = rec["model"]
    cfg = model.config.__class__.from_dict(model.config.to_dict()) if hasattr(model.config, "to_dict") else \
        transformers.AutoConfig.from_pretrained(rec["local_dir"])
    for k, v in overrides.items():
        fr.set_config(cfg, k, v)
    sk = fr.construct(_full_class(rec), cfg, fr.DTYPES[donor["dtype"]], donor.get("attn_implementation"))
    return fr.submodule_of(sk, donor.get("submodule"))


def _config_overrides(rec: dict, end: str) -> dict:
    """Truncate the layer count to the cut, when the stack length is a config field (and per-layer lists with it)."""
    model = rec["model"]
    st = stack_index(model, end) if end else None
    if not st:
        return {}
    n = len(_named(model)[st[0]])
    cfg = model.config
    out = {}
    for c, pre in ((cfg, ""), (getattr(cfg, "text_config", None), "text_config.")):
        if c is None:
            continue
        for key in LAYER_COUNT_KEYS:
            if getattr(c, key, None) == n:
                out[pre + key] = st[1] + 1
        for key, val in vars(c).items():
            if isinstance(val, list) and len(val) == n and key not in LAYER_COUNT_KEYS:
                out[pre + key] = list(val[: st[1] + 1])
    return out


def select_tensors(rec: dict, executed: set[str], before_start: set[str], depth: set[str], grads: dict | None,
                   head_scope, force_zero: set[str], skeleton, full: bool,
                   prefix_mods: set[str] = frozenset()) -> tuple[dict, dict]:
    """{name: entry} to store (entry: {"slices": None | (dim, runs)}) and {name: entry} to zero-fill. Modules of a
    stored input prefix (prefix_mods) are kept whole: donor_input runs them."""
    model = rec["model"]
    named = _named(model)
    struct = _structural(model, executed, depth)
    names = rec.get("ckpt_names") or {}
    # tensors transformers initialized at load (not in the checkpoint) are not donor knowledge: rebuilt as zeros (the
    # parity check proves they do not reach the output; if they do, the full-storage attempt keeps them, flagged)
    newly = {n for n, _ in model.named_parameters()} - set(names) if names else set()
    scopes = [head_scope] if isinstance(head_scope, str) else list(head_scope or [])

    def in_scope(name: str) -> bool:                 # tensors that may be sliced to the kept heads / neurons
        return any(name.startswith(sc + ".") for sc in scopes)
    stored, zero = {}, {}
    sk_buffers = dict(skeleton.named_buffers()) if skeleton is not None else {}
    seen: set[int] = set()                      # a tensor shared by several modules (tied, aliased) is stored once
    for mname in sorted(executed | struct):
        mod = named.get(mname)
        if mod is None:
            continue
        for pname, t in mod._parameters.items():
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            name = f"{mname}.{pname}" if mname else pname
            if name in force_zero or (not full and newly and name in newly):
                zero[name] = {}
                continue
            if full or mname in struct or grads is None or mname in prefix_mods:
                stored[name] = {"slices": None}
                continue
            g = grads.get(name)
            sup = _support(g) if g is not None else "zero"
            if mname in before_start and sup == "zero":
                zero[name] = {}
            elif in_scope(name) and isinstance(sup, tuple):
                stored[name] = {"slices": sup}
            elif sup == "zero" and mname not in before_start and in_scope(name):
                zero[name] = {}
            else:
                stored[name] = {"slices": None}
        for bname, b in mod._buffers.items():
            if b is None or bname in mod._non_persistent_buffers_set or id(b) in seen:
                continue
            seen.add(id(b))
            name = f"{mname}.{bname}" if mname else bname
            init = sk_buffers.get(name)
            if init is None or init.shape != b.shape or not torch.equal(init.to(b.device, b.dtype), b):
                stored[name] = {"slices": None}
    return stored, zero


def _value(rec: dict, name: str) -> torch.Tensor:
    """The tensor to store: the donor's original (before any WSP edit made on the handle)."""
    if name in rec.get("originals", {}):
        return rec["originals"][name]
    t = dict(list(rec["model"].named_parameters()) + list(rec["model"].named_buffers()))[name]
    return t.detach()


def _pack(rec: dict, stored: dict, zero: dict) -> tuple[dict, dict, dict, dict]:
    """Stored tensors -> (safetensors dict, params spec, zero spec, tensor_map) with checkpoint keys."""
    names = rec.get("ckpt_names") or {}
    tensors, params, zspec, tmap = {}, {}, {}, {}
    model_t = dict(list(rec["model"].named_parameters()) + list(rec["model"].named_buffers()))
    for name, e in stored.items():
        v = _value(rec, name).cpu()
        dkey = names.get(name)
        if e["slices"] is None:
            key = name
            tensors[key] = v.clone().contiguous()
            tmap[key] = {"donor_key": dkey or name, "slice": None, "in_checkpoint": dkey is not None}
            params[name] = {"keys": [key], "shape": list(v.shape), "dtype": fr.dtype_name(v.dtype)}
        else:
            dim, runs = e["slices"]
            keys = []
            for a, b in runs:
                key = f"{name}@{dim}:{a}:{b}"
                tensors[key] = v.narrow(dim, a, b - a).clone().contiguous()
                tmap[key] = {"donor_key": dkey or name, "slice": [int(dim), int(a), int(b)],
                             "in_checkpoint": dkey is not None}
                keys.append(key)
            params[name] = {"keys": keys, "shape": list(v.shape), "dtype": fr.dtype_name(v.dtype)}
    for name in zero:
        t = model_t[name]
        zspec[name] = {"shape": list(t.shape), "dtype": fr.dtype_name(t.dtype)}
    return tensors, params, zspec, tmap


def verify_tensor_map(rec: dict, tensors: dict, tmap: dict) -> dict:
    """Check every stored tensor against the donor checkpoint: equal after casting the checkpoint
    tensor to the stored dtype, on the recorded slice."""
    if not rec.get("local_dir"):
        return {"checked": 0, "note": "no checkpoint folder"}
    try:
        ck = see.Checkpoint(Path(rec["local_dir"]))
    except Exception as e:
        return {"checked": 0, "note": f"checkpoint unreadable: {e}"}
    bad, missing, ok = [], [], 0
    for key, e in tmap.items():
        if not e.get("in_checkpoint"):
            missing.append(key)
            continue
        ref = ck.get(e["donor_key"])
        if e["slice"]:
            d, a, b = e["slice"]
            ref = ref.narrow(d, a, b - a)
        t = tensors[key]
        if ref.shape != t.shape or not torch.equal(ref.to(t.dtype), t):
            bad.append(key)
        else:
            ok += 1
        e["verified"] = key not in bad
    return {"checked": ok + len(bad), "verified": ok, "mismatched": bad[:20], "not_in_checkpoint": missing[:20],
            "all_verified": not bad and not missing}


# ---------------------------------------------------------------------------------------------- writing and parity
PART_TEMPLATE = '''"""Machine block around the fragment {name!r} ({mode}: {piece}).

Install: copy the fragment folder to parts/<block>/ (fragment.py, cut.json, donor/), fragment.safetensors to
parts/<block>.safetensors, and this file to parts/<block>.py. Blueprint entry: origin "borrowed" (or "edited" when
cut.json lists edits), the donor record printed by the extract tool, and recipe_keys for every recipe key.
Then solve: {solve_hint}
connector_null writes the piece's output into the stream's least-used directions (solve 'connector_null', args k).
"""
import importlib.util
from pathlib import Path

import torch

from autofm import junction
from autofm.solve import null_write

HERE = Path(__file__).resolve().parent / Path(__file__).stem
_spec = importlib.util.spec_from_file_location(f"autofm_fragment_{{abs(hash(str(HERE)))}}", HERE / "fragment.py")
_frag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_frag)


class Part(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.frag = _frag.Fragment(weights, folder=HERE)
        self.w = {{k: v for k, v in weights.items() if k.startswith(("junc.", "conn."))}}
{donor_input}
    def native(self, s, ctx):
        """The piece's own output for this batch, at the stream's positions when it has them."""
{native_body}

    def forward(self, s, ctx):
        if "conn.B" in self.w:                         # connector_null: write into the stream's least-used directions
            z = self.native(s, ctx)
            if z.dim() == 2 and s.dim() == 3:
                z = z[:, None, :].expand(-1, s.shape[1], -1)
            return null_write(self.w, s, z).to(s.dtype)
        if "conn.P" in self.w:                         # connector_pca / connector_pls: the piece's output replaces it
            z = (self.native(s, ctx) - self.w["conn.mu"].to(s.device)) @ self.w["conn.P"].to(s.device)
            if z.dim() == 2 and s.dim() == 3:
                z = z[:, None, :].expand(-1, s.shape[1], -1)
            return z.to(s.dtype)
        return s                                       # before a connector is solved: the stream passes through
'''

_NATIVE_MID = '''        x = junction.apply(self.w, "junc", s) if "junc.M" in self.w else s
        a, m = self.frag.native(x, {"mask": ctx.get("mask")})
        return a.float()'''

_NATIVE_PREFIX = '''        a, m = self.frag.native(ctx["raw"])
        a = a.float()
        if a.dim() == 3:                               # donor tokens are not stream positions: pool the valid ones
            mm = m.float().unsqueeze(-1) if m is not None else torch.ones_like(a[..., :1])
            a = (a * mm).sum(1) / mm.sum(1).clamp(min=1)
        return a'''

_DONOR_INPUT = '''
    def donor_input(self, s, ctx):
        """The donor's own hidden state entering the piece for these raw inputs (for paired junctions)."""
        return self.frag.donor_input(ctx["raw"])
'''


def _runtime_source() -> str:
    return Path(fr.__file__).read_text()


def _import_fragment(folder: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"autofm_fragcheck_{uuid.uuid4().hex[:8]}", folder / "fragment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake(tensors: dict, seed: int = 0) -> dict:
    """The judge's random fake: each stored tensor re-drawn from a normal with its own mean and spread."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, t in tensors.items():
        if t.is_floating_point() and t.numel() > 1:
            x = t.float()
            out[k] = (torch.randn(t.shape, generator=g) * x.std() + x.mean()).to(t.dtype)
        else:
            out[k] = t
    return out


def _tolerance(dtype: str) -> float:
    return 1e-4 if dtype in ("float32", "float64") else 2e-2


def _write(tmp: Path, spec: dict, tensors: dict, name: str) -> None:
    from safetensors.torch import save_file
    (tmp / "fragment.py").write_text(_runtime_source())
    (tmp / "cut.json").write_text(json.dumps(spec, indent=1, default=str))
    save_file(tensors, str(tmp / "fragment.safetensors"))
    mid = spec["mode"] != "prefix"
    solve_hint = ("junction (args method 'affine' or 'ortho' with donor_input, 'shared' or 'moments'), then "
                  "connector_null" if mid else "connector_null on the pooled piece output")
    piece = f"{spec['run'].get('start') or 'raw input'} -> {spec['run']['end']}"
    (tmp / "part_template.py").write_text(PART_TEMPLATE.format(
        name=name, mode=spec["mode"], piece=piece, solve_hint=solve_hint,
        native_body=_NATIVE_MID if mid else _NATIVE_PREFIX,
        donor_input=_DONOR_INPUT if spec.get("input_prefix") else ""))


def _check(tmp: Path, tensors: dict, spec: dict, feed, ref: torch.Tensor, mask) -> dict:
    """Rebuild the fragment from the folder; compare with the donor's own computation; and the fake control."""
    mod = _import_fragment(tmp)
    frag = mod.Fragment(dict(tensors), folder=tmp)
    with torch.no_grad():
        a, m = feed(frag)
    err = _max_err(a, ref, mask)
    scale = float(ref.float().abs().max()) if ref.numel() else 0.0
    fake = mod.Fragment(_fake(tensors), folder=tmp)
    with torch.no_grad():
        fa, _ = feed(fake)
    ferr = _max_err(fa, ref, mask)
    tol = _tolerance(spec["donor"]["dtype"]) * (1 + scale)
    return {"max_abs_error": err, "reference_max_abs": scale, "relative_error": err / (scale + 1e-12),
            "tolerance": tol, "fake_control_max_abs_error": ferr,
            "passed": bool(np.isfinite(err) and err <= tol and ferr > 10 * max(err, tol / 10)),
            "positions_compared": int(mask.sum()) if mask is not None else int(np.prod(ref.shape[:-1]))}


def _probe_batch(rec: dict, probe_inputs, max_length: int | None):
    """Real inputs for parity. Without probe_inputs: generic inputs for the donor's modality (random token strings
    of varying length for text, noise for audio, random images), never inputs of one domain."""
    if probe_inputs is not None:
        xs, kind, sr = see._resolve_inputs(probe_inputs)
        return list(xs[:8]), kind, sr, True
    g = np.random.default_rng(0)
    tok, proc = rec.get("tokenizer"), rec.get("processor")
    if tok is not None:
        vocab = getattr(tok, "vocab_size", None) or 1000
        special = set(getattr(tok, "all_special_ids", []) or [])
        xs = []
        for n in (48, 17, 33, 9, 40, 25):
            ids = [int(i) for i in g.integers(0, vocab, n * 2) if int(i) not in special][:n]
            xs.append(tok.decode(ids, skip_special_tokens=True))
        return xs, "text", 16000, False
    fe = getattr(proc, "feature_extractor", proc)
    sr = getattr(fe, "sampling_rate", None)
    if sr:
        return [g.normal(size=int(sr * s)).astype(np.float32) * 0.1 for s in (0.6, 1.0, 0.8)], "audio", int(sr), False
    size = getattr(proc, "size", None) or {"height": 224, "width": 224}
    h = size.get("height") or size.get("shortest_edge") or 224
    w = size.get("width") or size.get("shortest_edge") or 224
    return [g.random((3, h, w)).astype(np.float32) for _ in range(3)], "image", 16000, False


def _prepare_out(out_dir: str) -> tuple[Path, Path]:
    out = see._confine(out_dir, "write")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} exists and is not empty: fragments are never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp_{uuid.uuid4().hex[:6]}"
    tmp.mkdir()
    return out, tmp


def _finish(tmp: Path, out: Path) -> None:
    if out.exists():
        out.rmdir()
    tmp.rename(out)


def _edits(rec: dict, stored: dict) -> tuple[list, dict, list]:
    """The WSP edit program made on this handle, restricted to tensors the fragment stores, with its inputs under
    recipe keys wsp.<i>.<input> (re-solved from the part's own weights in every arm)."""
    ops, tensors, skipped = [], {}, []
    for op in rec.get("edits", []):
        target = op.get("module") or op.get("name", "").rpartition(".")[0]
        own = [n for n in stored if n == op.get("name") or n.startswith(target + ".")]
        if not own:
            skipped.append(op["op"] + ":" + str(target))
            continue
        i = len(ops)
        ops.append({k: v for k, v in op.items() if k != "inputs"})
        for k, v in op["inputs"].items():
            tensors[f"wsp.{i}.{k}"] = torch.as_tensor(v).contiguous()
    return ops, tensors, skipped


def _extract(handle: str, out_dir: str, *, mode: str, start: str, end: str, probe_inputs, max_length,
             units=None, directions: str = "", heads: dict | None = None, head_scope=None,
             force_zero=(), subtract_bias: str | None = None, revision: str | None = None,
             input_prefix: bool = False, piece: dict | None = None) -> dict:
    rec = see.MODELS[handle]
    if rec.get("kind") in ("machine", "state_dict") or not rec.get("local_dir"):
        raise ValueError("extraction works on donors loaded with load_model from a Hugging Face repo or snapshot "
                         "(a machine's parts are already files; copy them)")
    if revision and rec.get("revision") and revision != rec["revision"]:
        raise ValueError(f"the handle holds revision {rec['revision']}, not {revision}: load the revision you want")
    model = rec["model"]
    named = _named(model)
    for m in (start, end):
        if m and m not in named:
            raise KeyError(f"no module {m!r} (use list_modules)")
    out, tmp = _prepare_out(out_dir)
    try:
        xs, kind, sr, given = _probe_batch(rec, probe_inputs, max_length)
        batch = see.fr.to_model(see._batch(rec, xs, kind, sr, max_length), model)
        ref = native_reference(rec, batch, start, end, heads, subtract_bias)
        donor = donor_spec(rec, tmp)
        overrides = _config_overrides(rec, end)
        spec = {"runtime": fr.RUNTIME_VERSION, "mode": mode, "donor": donor, "config_overrides": overrides,
                "units": list(units) if units else None, "created": time.time(), "piece": piece or {}}
        mask = ref["mask"]
        if mode != "prefix" and mask is None and ref.get("in") is not None and ref["in"].dim() == 3:
            mask = torch.ones(ref["in"].shape[:2], dtype=torch.bool)    # no token mask: every position is valid
        prefix_mods: set[str] = set()
        if mode == "prefix":
            run = {"start": "", "end": end, "end_layout": ref["layout"], "extra": see._call_extra(model)}
            spec["prep"] = prep_record(rec, kind, sr, max_length)
            executed = set(ref["order"])
            before = set()
            grads = None
        else:
            x = ref["in"]
            if x is None:
                raise ValueError(f"no hidden state could be read entering {start!r}")
            run = inject_plan(rec, start, end, x, mask, ref["out"], _tolerance(donor["dtype"]), heads, subtract_bias)
            if heads:
                run["heads"] = heads
            order: list[str] = []
            hooks = [m.register_forward_pre_hook(lambda mod, a, n=n: order.append(n)) for n, m in named.items()]
            seen_start = {}

            def mark_start(mod, a):                     # observe only: a pre-hook's return value replaces the args
                seen_start.setdefault("i", len(order))
            hs = named[start].register_forward_pre_hook(mark_start)
            try:
                with torch.no_grad():
                    fr.run(model, run, x=x, mask=mask, heads=heads)
            finally:
                for h in hooks:
                    h.remove()
                hs.remove()
            executed = set(order)
            before = set(order[: seen_start.get("i", 0) - 1])
            before.discard(start)
            if input_prefix:
                prefix_mods = set(ref["order"][: ref["order"].index(start)] if start in ref["order"] else [])
                executed |= prefix_mods
                spec["prep"] = prep_record(rec, kind, sr, max_length)
                spec["input_prefix"] = True
            rnd = torch.randn(x.shape, generator=torch.Generator().manual_seed(3)) * \
                (float(x[mask].float().std()) if mask is not None else float(x.float().std()))
            grads = _grads(model, run, rnd.to(x.dtype), mask, executed, heads)
        spec["run"] = run
        depth = _depth_lists(model, start, end)
        skeleton = _skeleton(rec, donor, overrides)
        report_tries = []
        for full in (False, True):              # selective (measured) first; everything that ran as the fallback
            stored, zero = select_tensors(rec, executed, before, depth, None if full else grads, head_scope,
                                          set(force_zero), skeleton, full, prefix_mods)
            tensors, params, zspec, tmap = _pack(rec, stored, zero)
            ops, wsp_t, skipped = _edits(rec, stored)
            recipe = dict(wsp_t)
            if directions:
                D = np.load(see._confine(directions, "read"), allow_pickle=False)
                recipe["conn.P"] = torch.as_tensor(np.asarray(D, dtype=np.float32).T).contiguous()
                recipe["conn.mu"] = torch.zeros(recipe["conn.P"].shape[0])
            spec.update(params=params, zero=zspec, tensor_map=tmap, executed=sorted(executed | set(stored_mods(stored))),
                        edits=ops, recipe_keys=sorted(recipe))
            for f in list(tmp.glob("fragment*")) + list(tmp.glob("cut.json")):
                f.unlink()
            _write(tmp, spec, {**tensors, **recipe}, out.name)
            if mode == "prefix":
                feed = (lambda frag: frag.native(xs))
            else:
                feed = (lambda frag: frag.native(x, {"mask": mask}))
            want = ref["out"]
            if units:
                want = want[..., torch.as_tensor(units)]
            par = _check(tmp, {**tensors, **recipe}, spec, feed, want, ref["mask"] if want.dim() == 3 else None)
            par["gradient_selection"] = not full
            report_tries.append(par)
            if par["passed"]:
                break
        if not report_tries[-1]["passed"]:
            raise ValueError(f"parity failed: the rebuilt fragment differs from the donor's own computation: "
                             f"{report_tries}")
        if mode != "prefix":
            mod = _import_fragment(tmp)
            frag = mod.Fragment({**tensors, **recipe}, folder=tmp)
            with torch.no_grad():
                a1 = fr.run(frag.model, frag.spec["run"], x=x, mask=mask)["out"]
                a2 = fr.run(frag.model, frag.spec["run"], x=x, mask=mask, dummy="random")["out"]
            par["closed"] = _same(a1, a2, mask)
            if not par["closed"]:
                raise ValueError("the rebuilt piece depends on its dummy input: it is not closed")
        tcheck = verify_tensor_map(rec, tensors, tmap)
        spec["parity"] = {**par, "probe_inputs": "given" if given else f"generic {kind} inputs (no probe_inputs given)",
                          "attempts": report_tries}
        spec["tensor_check"] = tcheck
        persistent = [b for m in model.modules() for n, b in m._buffers.items()
                      if b is not None and n not in m._non_persistent_buffers_set]
        spec["sizes"] = {"weights_kept": int(sum(t.numel() for t in tensors.values())),
                         "weights_total": int(sum(p.numel() for p in model.parameters())
                                              + sum(b.numel() for b in {id(b): b for b in persistent}.values())),
                         "zero_filled": len(zspec)}
        (tmp / "cut.json").write_text(json.dumps(spec, indent=1, default=str))
        (tmp / "parity.json").write_text(json.dumps(spec["parity"], indent=1, default=str))
        _finish(tmp, out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    blue = {"origin": "edited" if ops else "borrowed",
            "donor": {"repo": donor["repo"], "revision": donor["revision"],
                      "tensor_map": {k: {"donor_key": v["donor_key"], "slice": v["slice"]} for k, v in tmap.items()}},
            "recipe_keys": spec["recipe_keys"]}
    (out / "blueprint_entry.json").write_text(json.dumps(blue, indent=1))
    res = {"fragment": str(out), "mode": mode, "start": start, "end": end, **spec["sizes"],
           "parity": {k: spec["parity"][k] for k in ("max_abs_error", "relative_error", "tolerance",
                                                    "fake_control_max_abs_error", "passed", "positions_compared",
                                                    "probe_inputs")},
           "tensor_check": {k: v for k, v in tcheck.items() if k != "mismatched" or v},
           "donor": {"repo": donor["repo"], "revision": donor["revision"], "dtype": donor["dtype"]},
           "blueprint_entry": str(out / "blueprint_entry.json"), "part_template": str(out / "part_template.py"),
           "recipe_keys": spec["recipe_keys"]}
    if mode != "prefix":
        res["entry"] = spec["run"]["entry"]["kind"]
        res["closed"] = spec["parity"].get("closed")
        res["stubbed_layers"] = int(spec["run"]["stack"]["start_index"]) if (spec["run"].get("stack") or {}).get(
            "stub") else 0
    if ops or skipped:
        res["edits"] = {"replayed": [o["op"] for o in ops], "outside_fragment": skipped,
                        "note": "edits are re-solved from the part's own weights whenever it is built (every arm)"}
    if directions:
        res["projection"] = ("directions stored as the recipe keys conn.mu / conn.P, the initial value of the block's "
                             "connector (part_template applies them); derive them with connector_pls or connector_pca "
                             "so every arm re-fits them on its own features")
    return res


def stored_mods(stored: dict) -> list[str]:
    return [n.rpartition(".")[0] for n in stored]


# ---------------------------------------------------------------------------------------------- the tools
def extract_part(handle: str, module: str, out_dir: str, units: list[int] | None = None, directions: str = "",
                 probe_inputs=None, max_length: int = 1000, revision: str | None = None) -> dict:
    """Cut model `handle` from its raw input to `module` into a fragment folder `out_dir` (inside the workspace): the
    donor's own preprocessing and computation, exactly, keeping only the weights that run (every expert of an
    executed MoE layer included), in the donor's dtype, with its config/tokenizer/code pinned in the folder. units:
    keep only these units. directions: a .npy (k x d) projection, stored as the recipe keys conn.mu / conn.P (derive
    them per arm with connector_pls / connector_pca). probe_inputs (stimuli id, list or .npy; representative raw
    inputs of the domain): parity is checked on them (generic inputs of the donor's modality when omitted). Fails,
    writing nothing, if the rebuilt fragment does not reproduce the donor."""
    return _extract(handle, out_dir, mode="prefix", start="", end=module, probe_inputs=probe_inputs,
                    max_length=max_length, units=units, directions=directions, revision=revision,
                    piece={"what": f"raw input -> {module}"})


def keep_masks(model, start: str, end: str, heads=None, neurons=None, out_proj: str = "") -> tuple[dict, list]:
    """Masks that keep only part of a span: heads ['L.h', ...] (every attention layer from start to end runs only its
    listed heads; a layer with none listed runs none) and neurons {down-projection module: [units]} (an MLP runs only
    those neurons: every other unit of the down projection's input is zeroed). Both are head masks at a linear map's
    input (a neuron is a 'head' of width 1). Returns (masks, scopes whose tensors may be sliced to what is kept)."""
    masks, scopes = {}, []
    if heads:
        span = span_layers(model, start, end)
        masks.update(see._resolve_head_names(model, heads, span, out_proj))
        for path in list(masks):
            st = stack_index(model, path)
            layer = f"{st[0]}.{st[1]}"
            scopes.append(layer + "." + path[len(layer) + 1:].split(".")[0])
    named = _named(model)
    for path, keep in (neurons or {}).items():
        if path not in named or not _is_linear(named[path]):
            raise ValueError(f"neurons are kept at a linear down projection's input; {path!r} is not a linear module")
        width = _proj_in_width(named[path])
        keep = sorted(set(int(u) for u in keep))
        if not keep or any(not 0 <= u < width for u in keep):
            raise ValueError(f"{path} reads {width} units; neurons must be indices in 0..{width - 1}")
        masks[path] = {"n_heads": width, "head_dim": 1, "keep": keep}
        scopes.append(path.rpartition(".")[0])
    return masks, scopes


def extract_span(handle: str, start: str, end: str, out_dir: str, probe_inputs=None, revision: str | None = None,
                 units: list[int] | None = None, max_length: int = 512, with_input_prefix: bool = False,
                 heads: list[str] | None = None, neurons: dict | None = None, out_proj: str = "") -> dict:
    """Cut a MID-MODEL piece: the donor's computation from the hidden state entering `start` to the output of `end`,
    into a fragment folder whose Fragment(weights).forward(stream (B, T, D), {"mask": (B, T)}) takes a stream in the
    donor's residual space at `start` (a junction's output). Masks, rotary/ALiBi/absolute positions and token packing
    are the donor's own (it is entered through its own forward with a dummy of the stream's shape). Only the layers
    from start to end are stored (earlier layers are passthroughs, embeddings rebuilt as zeros when nothing they
    compute reaches the piece). Parity on the donor's own hidden states for probe_inputs (generic modality inputs if
    omitted), fake-weight control, closure check. with_input_prefix also stores the donor's own layers up to `start`
    and exposes Fragment.donor_input(raw) (the donor's native input to the piece, for paired junctions).
    A CIRCUIT: heads=['4.11', '5.1', ...] keeps only those heads in every attention layer of the span (e.g. a
    weight_circuits / motifs chain with its residual path and MLPs); neurons={down-projection: [units]} keeps only
    those MLP neurons (e.g. from mlp_neurons). Only the kept heads' / neurons' rows and columns are stored."""
    if not start:
        raise ValueError("start is the module the stream enters; for a cut from the raw input use extract_part")
    model = see.MODELS[handle]["model"]
    masks, scopes = keep_masks(model, start, end, heads, neurons, out_proj)
    return _extract(handle, out_dir, mode="span", start=start, end=end, probe_inputs=probe_inputs,
                    max_length=max_length, units=units, revision=revision, input_prefix=with_input_prefix,
                    heads=masks or None, head_scope=scopes or None,
                    piece={"what": f"{start} -> {end}", **({"heads": list(heads)} if heads else {}),
                           **({"neurons": {k: list(v) for k, v in neurons.items()}} if neurons else {})})


def extract_heads(handle: str, layer: int, heads: list[int], out_dir: str, include_norm: bool = True,
                  include_mlp: bool = False, revision: str | None = None, probe_inputs=None, out_proj: str = "",
                  max_length: int = 512) -> dict:
    """Cut chosen attention HEADS of one layer (indices within the layer, e.g. from weight_circuits / relation_heads
    'L.h' names) into a fragment that reads the residual stream entering the layer (B, T, D) and returns the heads'
    summed contribution to the residual stream (their outputs through their columns of the output projection, no
    bias) -- or, with include_mlp, the whole layer's output running only those heads. include_norm applies the
    layer's own pre-attention norm (False: the heads read the stream directly). Only the selected heads' rows/columns
    of the query/key/value/output weights are stored (any fused layout), plus the norm; parity against the donor's
    own layer with every other head zeroed, on real hidden states, with a fake-weight control."""
    rec = see.MODELS[handle]
    model = rec["model"]
    stack = main_stack(model)
    layer_path = f"{stack}.{int(layer)}"
    if layer_path not in _named(model):
        raise ValueError(f"layer {layer} does not exist in {stack}")
    op = out_proj_of(model, layer_path, out_proj)
    nh, dh = head_shape(model, op)
    heads = sorted(set(int(h) for h in heads))
    if not heads or any(not 0 <= h < nh for h in heads):
        raise ValueError(f"heads must be indices in 0..{nh - 1}")
    if include_mlp and not include_norm:
        raise ValueError("include_mlp runs the whole layer, which applies its own norm: keep include_norm=True")
    attn_child = layer_path + "." + op[len(layer_path) + 1:].split(".")[0]
    start = layer_path if include_norm else attn_child
    end = layer_path if include_mlp else op
    hmap = {op: {"n_heads": nh, "head_dim": dh, "keep": heads}}
    bias = op if not include_mlp and getattr(_named(model)[op], "bias", None) is not None else None
    res = _extract(handle, out_dir, mode="heads", start=start, end=end, probe_inputs=probe_inputs,
                   max_length=max_length, heads=hmap, head_scope=attn_child, revision=revision,
                   force_zero={op + ".bias"} if bias else set(), subtract_bias=bias,
                   piece={"what": f"heads {heads} of layer {layer}", "layer": int(layer), "heads": heads,
                          "out_proj": op, "include_norm": include_norm, "include_mlp": include_mlp})
    res.update(layer=int(layer), heads=[f"{int(layer)}.{h}" for h in heads], out_proj=op, n_heads=nh, head_dim=dh,
               output="the heads' summed contribution to the residual stream (no output bias)" if not include_mlp
               else "the layer's output with only these heads active")
    return res
