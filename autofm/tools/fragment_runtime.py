"""FRAGMENT RUNTIME: an exact piece of a pretrained donor, rebuilt from only the tensors it uses.

This file is copied VERBATIM into every fragment folder as fragment.py, so a fragment stays bound to the code it was
checked with; the session instruments (SEE run_piece / head_probe / activation_patch, EXTRACT extract_part /
extract_span / extract_heads, WSP edits) import the same code as autofm.tools.fragment_runtime, so what the tools
measure is what a machine part runs. It needs only torch and transformers (no autofm imports, no network, no Hugging
Face cache): everything a fragment needs is in its own folder.

A fragment folder:
  fragment.py           this runtime (class Fragment)
  cut.json              the donor (repo, pinned revision, classes, dtype, attention implementation), the piece (start,
                        end, heads, units), how it is entered, which stored tensor is which donor tensor (tensor_map:
                        {key: {"donor_key", "slice": [dim, start, stop] | null}}), and the parity report
  fragment.safetensors  only the tensors the piece uses (sliced to the selected heads where the gradient support says
                        so), plus recipe inputs under recipe keys: wsp.<i>.* (closed-form WSP edits, re-solved from the
                        arm's own weights whenever the part is built) and, from `directions`, conn.mu / conn.P (the
                        initial value of the enclosing block's connector, re-derived per arm by its recipe)
  donor/                the donor's config, tokenizer/processor files and, for trust_remote_code donors, its code
                        (imported as a local package: no transformers module cache, no download)

Two ways in:
  prefix     Fragment(raw batch) -> the donor's own computation from its raw input up to `end`, preprocessed exactly as
             recorded (tokenizer pad token, padding side, truncation, processor arguments).
  mid-model  Fragment(stream (B, T, D), {"mask": (B, T)}) -> the donor's computation from `start` to `end`, with the
             stream entering `start` where the donor's own residual stream would. The donor is entered through its own
             forward with a dummy input of the stream's shape and mask, so attention masks, rotary / ALiBi / absolute
             positions and token packing are computed by the donor's own code, and the hidden state entering `start` is
             replaced by the stream. Stack layers before `start` are passthroughs; modules whose weights cannot change
             the output (shown at extraction by gradients, and by the output being identical for two different
             dummies) are rebuilt with zeros instead of being stored. A head mask keeps only the selected heads
             (others zeroed at the input of their attention's output projection).
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import sys
import threading
from pathlib import Path

import torch

RUNTIME_VERSION = "2026-12-09.3"
HERE = Path(__file__).resolve().parent
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "float64": torch.float64}
_LOCK = threading.RLock()


def dtype_name(dt) -> str:
    return str(dt).replace("torch.", "")


class Stop(Exception):
    """Raised by the end hook: the piece has produced its output; nothing after it runs."""


# ----------------------------------------------------------------------------------------------------- construction
_TLS = threading.local()
_PATCH = {"depth": 0, "original": None}


def _meta_register(module, name, param):
    _PATCH["original"](module, name, param)
    if getattr(_TLS, "meta", 0):
        p = module._parameters.get(name)
        if p is not None and p.device.type != "meta":
            module._parameters[name] = torch.nn.Parameter(p.to("meta"), requires_grad=p.requires_grad)


@contextlib.contextmanager
def params_on_meta():
    """Every nn.Parameter registered inside this block BY THIS THREAD is moved to the meta device (no memory, no
    data); other threads construct modules normally. Buffers and plain tensor attributes (rotary frequencies, ALiBi
    slopes, position ids) are created for real by the donor's own initialisation code, exactly as when it is loaded."""
    with _LOCK:
        if _PATCH["depth"] == 0:
            _PATCH["original"] = torch.nn.Module.register_parameter
            torch.nn.Module.register_parameter = _meta_register
        _PATCH["depth"] += 1
    _TLS.meta = getattr(_TLS, "meta", 0) + 1
    try:
        yield
    finally:
        _TLS.meta -= 1
        with _LOCK:
            _PATCH["depth"] -= 1
            if _PATCH["depth"] == 0:
                torch.nn.Module.register_parameter = _PATCH["original"]


@contextlib.contextmanager
def default_dtype(dtype):
    old = torch.get_default_dtype()
    if dtype is not None and dtype.is_floating_point:
        torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def set_config(cfg, key: str, value) -> None:
    """Set a (possibly nested 'text_config.num_hidden_layers') config attribute."""
    obj = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)


def local_package(code_dir: Path, tag: str):
    """Import a donor's remote code from its own folder as a package (relative imports work), without transformers'
    dynamic-module cache: nothing is written outside the fragment and nothing is downloaded."""
    name = f"autofm_donor_{tag}"
    if name in sys.modules:
        return sys.modules[name]
    init = code_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(code_dir)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_ref(pkg, ref: str):
    """'bert_layers.BertModel' inside a local package."""
    module, _, cls = ref.rpartition(".")
    return getattr(importlib.import_module(f"{pkg.__name__}.{module}"), cls)


def _tag(spec: dict, folder: Path) -> str:
    import hashlib
    return hashlib.sha1((str(folder.resolve()) + json.dumps(spec["donor"], sort_keys=True)).encode()).hexdigest()[:12]


def load_config(spec: dict, folder: Path):
    import transformers
    d = spec["donor"]
    files = folder / d.get("files", "donor")
    if d.get("config_ref"):
        pkg = local_package(files / "code", _tag(spec, folder))
        cls = resolve_ref(pkg, d["config_ref"])
        cfg = cls.from_dict(json.loads((files / "config.json").read_text()))
    else:
        cfg = transformers.AutoConfig.from_pretrained(str(files), local_files_only=True)
    for k, v in (spec.get("config_overrides") or {}).items():
        set_config(cfg, k, v)
    return cfg


def model_class(spec: dict, folder: Path):
    import transformers
    d = spec["donor"]
    if d.get("model_ref"):
        pkg = local_package(folder / d.get("files", "donor") / "code", _tag(spec, folder))
        return resolve_ref(pkg, d["model_ref"])
    return getattr(transformers, d["model_class"])


def construct(cls, cfg, dtype, attn_implementation=None):
    """The donor's own classes with every parameter on the meta device, in the donor's dtype."""
    with params_on_meta(), default_dtype(dtype):
        if hasattr(cls, "_from_config"):
            kw = {"dtype": dtype}
            if attn_implementation:
                kw["attn_implementation"] = attn_implementation
            try:
                model = cls._from_config(cfg, **kw)
            except TypeError:
                kw.pop("dtype")
                model = cls._from_config(cfg, torch_dtype=dtype, **kw)
        else:
            model = cls(cfg)
    return model.eval()


def submodule_of(model, name: str | None):
    if not name:
        return model
    getter = getattr(model, f"get_{name}", None)
    return getter() if callable(getter) else model.get_submodule(name)


def tensor_slots(model) -> dict[int, list[tuple]]:
    """Every registration of every tensor, grouped by tensor identity: tied or shared tensors (tied embeddings, a
    shared module registered under several names) are one group, so materializing one name materializes all."""
    groups: dict[int, list[tuple]] = {}
    for mname, mod in model.named_modules(remove_duplicate=False):
        for pname, p in list(mod._parameters.items()):
            if p is not None:
                groups.setdefault(id(p), []).append((mname, mod, pname, "param"))
        for bname, b in list(mod._buffers.items()):
            if b is not None:
                groups.setdefault(id(b), []).append((mname, mod, bname, "buffer"))
    return groups


def slot_index(model) -> dict[str, list[tuple]]:
    """{full tensor name: all registrations of that tensor}."""
    out = {}
    for regs in tensor_slots(model).values():
        for mname, _, pname, _ in regs:
            out[(mname + "." if mname else "") + pname] = regs
    return out


def _assign(regs, value: torch.Tensor) -> None:
    for _, mod, attr, kind in regs:
        if kind == "param":
            mod._parameters[attr] = torch.nn.Parameter(value, requires_grad=False)
        else:
            mod._buffers[attr] = value


def materialize(model, spec: dict, weights: dict) -> set[str]:
    """Install COPIES of the stored tensors (assembling sliced ones into zero-filled full tensors) and the zero-filled
    ones. Returns the names of the modules that hold real tensors."""
    slots = slot_index(model)
    done = set()
    for name, entry in (spec.get("params") or {}).items():
        if name not in slots:
            raise KeyError(f"fragment tensor {name!r} has no place in the rebuilt donor")
        dt = DTYPES[entry["dtype"]]
        keys = entry["keys"]
        tmap = spec["tensor_map"]
        if len(keys) == 1 and tmap[keys[0]]["slice"] is None:
            # a copy: edits replayed on this part (and in-place deltas a machine adds) must never write back into the
            # caller's weight dict, which is rebuilt from again (fake arms, re-derivation)
            value = weights[keys[0]].to(dt, copy=True)
        else:
            value = torch.zeros(entry["shape"], dtype=dt)
            for k in keys:
                dim, a, b = tmap[k]["slice"]
                ix = [slice(None)] * value.dim()
                ix[dim] = slice(a, b)
                value[tuple(ix)] = weights[k].to(dt)
        if list(value.shape) != list(entry["shape"]):
            raise ValueError(f"{name}: stored shape {list(value.shape)} != {entry['shape']}")
        _assign(slots[name], value)
        done.add(name)
    for name, entry in (spec.get("zero") or {}).items():
        if name in slots and name not in done:
            _assign(slots[name], torch.zeros(entry["shape"], dtype=DTYPES[entry["dtype"]]))
    return {n.rpartition(".")[0] for n in list(spec.get("params") or {}) + list(spec.get("zero") or {})}


class Passthrough(torch.nn.Module):
    """Stands in for a stack layer BEFORE the piece's start: hands its hidden-state input on unchanged, in the output
    structure the real layer returns (the piece's start replaces that hidden state anyway)."""

    def __init__(self, fmt, where):
        super().__init__()
        self.fmt, self.where = list(fmt), dict(where)

    def forward(self, *args, **kwargs):
        h = get_arg(args, kwargs, self.where)
        if self.fmt[0] == "tensor":
            return h
        out = [h] + [None] * (int(self.fmt[1]) - 1)
        return tuple(out) if self.fmt[0] == "tuple" else out


class Missing(torch.nn.Module):
    """A donor module this fragment does not hold: it did not run when the piece was cut (and is not a structural
    sibling, such as an MoE expert, of one that did)."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path

    def forward(self, *a, **k):
        raise RuntimeError(f"donor module {self.path!r} is not part of this fragment: it did not run on the probe "
                           "inputs when the piece was cut. Re-extract with probe inputs that exercise it.")


def _set_child(model, path: str, new) -> None:
    parent, _, child = path.rpartition(".")
    (model.get_submodule(parent) if parent else model)._modules[child] = new


def install_stubs(model, stack: dict | None) -> None:
    if not stack or not stack.get("stub"):
        return
    layers = model.get_submodule(stack["path"])
    for i in range(int(stack["start_index"])):
        layers._modules[str(i)] = Passthrough(stack["out_format"], stack["arg"])


def prune(model, executed: set[str], real: set[str]) -> None:
    """Remove every module that still has meta (dataless) tensors and is neither executed nor holding real tensors;
    zero-fill unused meta tensors of executed modules. After this the fragment holds only real tensors (it can move to
    any device) and a module it does not hold fails loudly if anything calls it."""
    keep = set()
    for n in executed | real:
        parts = n.split(".") if n else []
        for i in range(len(parts) + 1):
            keep.add(".".join(parts[:i]))
    for name, mod in sorted(model.named_modules(), key=lambda kv: (bool(kv[0]), kv[0].count("."))):
        if isinstance(mod, (Missing, Passthrough)):
            continue
        try:
            model.get_submodule(name)
        except AttributeError:
            continue                                    # inside an already removed subtree
        meta = [k for k, t in list(mod._parameters.items()) + list(mod._buffers.items())
                if t is not None and t.device.type == "meta"]
        subtree_meta = any(t.device.type == "meta" for t in list(mod.parameters()) + list(mod.buffers()))
        if name and name not in keep and subtree_meta and not any(k.startswith(name + ".") for k in real):
            _set_child(model, name, Missing(name))
            continue
        for k in meta:
            t = mod._parameters.get(k) if k in mod._parameters else mod._buffers.get(k)
            z = torch.zeros(t.shape, dtype=t.dtype)
            if k in mod._parameters:
                mod._parameters[k] = torch.nn.Parameter(z, requires_grad=False)
            else:
                mod._buffers[k] = z
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise RuntimeError(f"fragment build left dataless tensors: {left[:5]}")


# ------------------------------------------------------------------------------------------- closed-form WSP edits
def linear_view(mod):
    """(W as (out, in), bias, kind) for nn.Linear and transformers' Conv1D (which stores (in, out): y = x W + b)."""
    if isinstance(mod, torch.nn.Linear):
        return mod.weight, mod.bias, "linear"
    if type(mod).__name__ == "Conv1D" and getattr(mod, "weight", None) is not None and mod.weight.dim() == 2:
        return mod.weight.T, mod.bias, "conv1d"
    raise TypeError(f"{type(mod).__name__} is not a linear map (nn.Linear or transformers Conv1D)")


def edit_delta(W: torch.Tensor, b, K, V, P, method: str, lam: float) -> torch.Tensor:
    """Closed-form association edit: the change of W (out, in) that makes W' k ~= v for each key row of K, with the
    protected keys P either penalised (memit: delta = R K^T (K K^T + lam P P^T)^-1) or exactly preserved (alphaedit:
    delta restricted to the null space of P). Float64 throughout."""
    W = W.detach().double()
    K, V = K.double(), V.double()
    b = b.detach().double() if b is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    R = (V - (K @ W.T + b)).T
    d_in = W.shape[1]
    if method == "alphaedit" and P is not None:
        P = P.double()
        U, S, _ = torch.linalg.svd(P.T, full_matrices=True)
        rank = int((S > S.max() * 1e-6).sum())
        N = U[:, rank:]
        Kn = K @ N
        return R @ torch.linalg.solve(Kn.T @ Kn + lam * torch.eye(Kn.shape[1], dtype=torch.float64), Kn.T).T @ N.T
    if method not in ("alphaedit", "memit"):
        raise ValueError("method must be 'alphaedit' or 'memit'")
    C = (P.double().T @ P.double()) if P is not None else torch.zeros(d_in, d_in, dtype=torch.float64)
    return R @ torch.linalg.solve(K.T @ K + lam * C + 1e-6 * torch.eye(d_in, dtype=torch.float64), K.T).T


def fold_map(W: torch.Tensor, b, M, mx, my, side: str):
    """Fold y = (x - mx) M + my into the linear map W (out, in), b: side 'input' -> layer'(x) = layer(y(x));
    side 'output' -> layer'(x) = y(layer(x)). Returns (W2, b2) in float64."""
    W = W.detach().double()
    b = b.detach().double() if b is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    M, mx, my = M.double(), mx.double(), my.double()
    if side == "input":
        return W @ M.T, b + W @ (my - mx @ M)
    if side == "output":
        return M.T @ W, (b - mx) @ M + my
    raise ValueError("side must be 'input' or 'output'")


def index_of(rows, cols, ndim: int):
    """Outer (block) indexing: rows/cols each None, 'a:b' or an index list; both lists select the rows x cols block."""
    def one(s):
        if s in (None, "", ":"):
            return slice(None)
        if isinstance(s, (list, tuple)):
            return torch.as_tensor(list(s), dtype=torch.long)
        a, _, b = str(s).partition(":")
        return slice(int(a) if a else None, int(b) if b else None)
    r, c = one(rows), one(cols)
    if ndim < 2:
        return (r,)
    if isinstance(r, torch.Tensor) and isinstance(c, torch.Tensor):
        return (r[:, None], c[None, :])
    return (r, c)


def apply_edit(model, op: dict, inputs: dict) -> dict:
    """Apply one WSP edit to `model` from ITS OWN current weights (so a fake arm re-solves the edit on its fake
    weights) and the edit's recipe inputs. Returns residual diagnostics."""
    kind = op["op"]
    if kind == "edit_linear":
        mod = model.get_submodule(op["module"])
        W, b, lk = linear_view(mod)
        P = inputs.get("protect")
        delta = edit_delta(W, b, inputs["keys"], inputs["values"], P, op.get("method", "alphaedit"),
                           float(op.get("lam", 1e-2)))
        with torch.no_grad():
            if lk == "linear":
                mod.weight.add_(delta.to(mod.weight.dtype))
            else:
                mod.weight.add_(delta.T.to(mod.weight.dtype))
        W2, _, _ = linear_view(mod)
        bb = b.detach().double() if b is not None else 0.0
        res = {"residual_after": float((inputs["values"].double() - (inputs["keys"].double() @ W2.detach().double().T
                                                                       + bb)).norm()),
               "update_norm": float(delta.norm())}
        return res
    if kind == "fold":
        mod = model.get_submodule(op["module"])
        W, b, _ = linear_view(mod)
        W2, b2 = fold_map(W, b, inputs["W"], inputs["mu_x"], inputs["mu_y"], op["side"])
        new = torch.nn.Linear(W2.shape[1], W2.shape[0], bias=True, dtype=W.dtype, device=W.device)
        with torch.no_grad():
            new.weight.copy_(W2.to(W.dtype))
            new.bias.copy_(b2.to(W.dtype))
        new.requires_grad_(False)
        _set_child(model, op["module"], new)
        return {"new_shape": list(W2.shape)}
    if kind == "set_weights":
        p = dict(list(model.named_parameters()) + list(model.named_buffers()))[op["name"]]
        idx = index_of(op.get("rows"), op.get("cols"), p.dim())
        with torch.no_grad():
            before = p[idx].clone()
            v = inputs["values"].to(p.dtype)
            if tuple(v.shape) != tuple(before.shape):
                raise ValueError(f"values {list(v.shape)} do not match slice {list(before.shape)}")
            p[idx] = v if op.get("mode", "replace") == "replace" else before + v
            change = float((p[idx] - before).float().norm())
        return {"change_norm": change}
    raise ValueError(f"unknown edit {kind!r}")


def edit_inputs(weights: dict, i: int) -> dict:
    pre = f"wsp.{i}."
    return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}


def apply_edits(model, edits: list, weights: dict) -> list:
    return [apply_edit(model, op, edit_inputs(weights, i)) for i, op in enumerate(edits or [])]


# ------------------------------------------------------------------------------------------------ tensors and layout
def first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if getattr(out, "last_hidden_state", None) is not None:
        return out.last_hidden_state
    if getattr(out, "logits", None) is not None:
        return out.logits
    if isinstance(out, (tuple, list)):
        for o in out:
            t = first_tensor(o)
            if t is not None:
                return t
    if isinstance(out, dict):
        for o in out.values():
            t = first_tensor(o)
            if t is not None:
                return t
    return None


def replace_first_tensor(out, new):
    """The same output structure with its first tensor replaced (for patching a module's output)."""
    if isinstance(out, torch.Tensor):
        return new
    if isinstance(out, (tuple, list)):
        items, done = list(out), False
        for i, o in enumerate(items):
            if not done and first_tensor(o) is not None:
                items[i], done = replace_first_tensor(o, new), True
        return tuple(items) if isinstance(out, tuple) else items
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        out.last_hidden_state = new
        return out
    raise TypeError(f"cannot replace the tensor inside {type(out).__name__}")


def output_format(out) -> list | None:
    if isinstance(out, torch.Tensor):
        return ["tensor"]
    if type(out) is tuple:
        return ["tuple", len(out)]
    if type(out) is list:
        return ["list", len(out)]
    return None


def get_arg(args, kwargs, where: dict):
    if "pos" in where:
        return args[where["pos"]] if len(args) > where["pos"] else None
    return kwargs.get(where["key"])


def set_arg(args, kwargs, where: dict, value):
    if "pos" in where:
        a = list(args)
        a[where["pos"]] = value
        return tuple(a), kwargs
    k = dict(kwargs)
    k[where["key"]] = value
    return args, k


def detect_layout(t: torch.Tensor, B: int, T: int | None, nnz: int | None) -> str | None:
    """How a hidden-state tensor is laid out relative to a batch of B sequences of T positions (nnz valid)."""
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        return None
    if T is not None and t.dim() >= 3 and t.shape[0] == B and t.shape[1] == T:
        return "padded"
    if nnz is not None and t.dim() == 2 and t.shape[0] == nnz and nnz != B:
        return "packed"
    if T is not None and t.dim() == 3 and t.shape[0] == T and t.shape[1] == B and T != B:
        return "seq_first"
    if T is not None and t.dim() == 3 and t.shape[0] == B and t.shape[2] == T and t.shape[1] != T:
        return "channels_first"
    if t.dim() == 4 and t.shape[0] == B:
        return "spatial"
    if t.dim() == 3 and t.shape[0] == B:
        return "padded"                                  # positions of the module's own (B, N, D)
    if t.dim() == 2 and t.shape[0] == B:
        return "pooled"
    return None


def conv_channels_first(mod, t: torch.Tensor) -> bool:
    """A 1-D convolution's (B, channels, time) output: its units are the channels (dim 1)."""
    if not isinstance(t, torch.Tensor) or t.dim() != 3:
        return False
    oc = None
    for m in [mod, *reversed(list(mod.modules()))]:
        oc = getattr(m, "out_channels", None) or getattr(m, "out_conv_dim", None) or getattr(m, "num_features", None)
        if oc:
            break
    return bool(oc) and t.shape[1] == oc and t.shape[2] != oc


def to_positions(t: torch.Tensor, layout: str, mask: torch.Tensor | None, B: int) -> torch.Tensor:
    """Native layout -> (B, T, D) (or (B, D) when pooled). Packed rows go back to their valid positions."""
    if layout in ("padded", "pooled"):
        return t
    if layout == "seq_first":
        return t.transpose(0, 1)
    if layout == "packed":
        m = mask.bool().to(t.device)
        out = t.new_zeros((B, m.shape[1]) + tuple(t.shape[1:]))
        out[m] = t
        return out
    if layout == "channels_first":
        return t.transpose(1, 2)
    if layout == "spatial":
        return t.flatten(2).transpose(1, 2)
    raise ValueError(f"unknown layout {layout!r}")


def from_positions(x: torch.Tensor, layout: str, mask: torch.Tensor | None) -> torch.Tensor:
    """(B, T, D) stream -> what the start module receives in the donor's layout."""
    if layout == "padded":
        return x
    if layout == "seq_first":
        return x.transpose(0, 1)
    if layout == "packed":
        return x[mask.bool().to(x.device)]
    if layout == "channels_first":
        return x.transpose(1, 2)
    raise ValueError(f"cannot enter a piece whose input layout is {layout!r}")


def find_hidden(args, kwargs, B: int, T: int | None, nnz: int | None):
    """Where the hidden state is in a module call: args[0] / 'hidden_states' first, then any floating tensor in a
    recognisable layout."""
    cands = []
    if args:
        cands.append(({"pos": 0}, args[0]))
    for key in ("hidden_states", "hidden_state", "x", "inputs_embeds", "input"):
        if key in kwargs:
            cands.append(({"key": key}, kwargs[key]))
    cands += [({"pos": i}, a) for i, a in enumerate(args) if i] + [({"key": k}, v) for k, v in kwargs.items()]
    for where, v in cands:
        lay = detect_layout(v, B, T, nnz) if isinstance(v, torch.Tensor) else None
        if lay in ("padded", "packed", "seq_first", "channels_first"):
            return where, lay
    return None, None


# --------------------------------------------------------------------------------------------------- preprocessing
def ensure_pad(tokenizer) -> dict | None:
    """A text tokenizer without a pad token pads with a token the donor already has (eos, else unk, else bos, else id
    0): padded positions are masked out, so the id only has to exist in the donor's vocabulary. A NEW token is never
    added (its id would not exist in the donor's embedding). Returns what was set, or None if it already pads."""
    if tokenizer is None or not hasattr(tokenizer, "pad_token"):
        return None
    if getattr(tokenizer, "pad_token", None) is not None and getattr(tokenizer, "pad_token_id", None) is not None:
        return None
    for attr in ("eos_token", "unk_token", "bos_token"):
        tok = getattr(tokenizer, attr, None)
        if tok is not None and getattr(tokenizer, attr + "_id", None) is not None:
            tokenizer.pad_token = tok
            return {"pad_token": str(tok), "pad_token_id": int(tokenizer.pad_token_id), "from": attr}
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0)
    return {"pad_token": str(tokenizer.pad_token), "pad_token_id": int(tokenizer.pad_token_id), "from": "id 0"}


def preprocess(prep: dict, processor, xs, max_length: int | None = None):
    """Raw inputs -> the donor's input batch. prep: {"input_kind": text|image|audio|array, "padding_side",
    "truncation", "max_length", "kwargs"}. Text pads on the recorded side (right by default: valid tokens keep the
    positions they have unpadded, also for causal LMs) and always returns an attention mask."""
    kind = prep.get("input_kind", "text")
    if kind == "text":
        if processor is None:
            raise ValueError("this donor has no tokenizer")
        side = prep.get("padding_side", "right")
        old = getattr(processor, "padding_side", None)
        processor.padding_side = side
        try:
            ml = max_length or prep.get("max_length")
            trunc = bool(prep.get("truncation", True)) and ml is not None
            enc = processor(list(xs), return_tensors="pt", padding=True, truncation=trunc,
                            **({"max_length": int(ml)} if trunc else {}), return_attention_mask=True)
        finally:
            if old is not None:
                processor.padding_side = old
        return dict(enc)
    if processor is not None:
        import numpy as np
        kw = dict(prep.get("kwargs") or {})
        items = [np.asarray(x) if isinstance(x, (list, tuple)) else x for x in xs]
        return dict(processor(items, return_tensors="pt", **kw))
    return torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in xs])


def model_dtype_device(model):
    for t in model.parameters():
        if t.device.type != "meta":
            return t.dtype, t.device
    for t in model.buffers():
        if t.device.type != "meta" and t.is_floating_point():
            return t.dtype, t.device
    return torch.get_default_dtype(), torch.device("cpu")


def to_model(batch, model):
    """Move a batch to the model's device; floating inputs (pixels, audio) take the model's dtype."""
    dtype, device = model_dtype_device(model)

    def mv(v):
        if not isinstance(v, torch.Tensor):
            return v
        v = v.to(device)
        return v.to(dtype) if v.is_floating_point() and dtype in (torch.float16, torch.bfloat16) else v
    if isinstance(batch, dict):
        return {k: mv(v) for k, v in batch.items()}
    return mv(batch)


def accepted(fn, kwargs: dict) -> dict:
    """The keyword arguments a forward accepts (all of them when it takes **kwargs): a tokenizer's attention mask is
    not passed to a model whose forward has no such argument (it is still used to pool valid positions)."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def call(model, batch, extra: dict | None = None):
    extra = extra or {}
    if isinstance(batch, dict):
        return model(**accepted(model.forward, {**batch, **extra}))
    return model(batch, **accepted(model.forward, extra))


def batch_mask(batch):
    if isinstance(batch, dict):
        for k in ("attention_mask", "padding_mask"):
            if isinstance(batch.get(k), torch.Tensor) and batch[k].dim() == 2:
                return batch[k].bool()
    return None


# ------------------------------------------------------------------------------------------------------- running
def head_mask_hook(n_heads: int, head_dim: int, keep):
    """Forward pre-hook for an attention output projection: zero every head not in `keep` in its input
    (..., n_heads * head_dim). Kept heads pass bit-exactly."""
    keep = sorted(set(int(h) for h in keep))

    def fn(mod, args):
        z = args[0]
        if z.shape[-1] != n_heads * head_dim:
            raise ValueError(f"output projection input width {z.shape[-1]} != {n_heads} heads x {head_dim}")
        m = torch.zeros(n_heads, dtype=z.dtype, device=z.device)
        if keep:
            m[keep] = 1
        z = (z.reshape(*z.shape[:-1], n_heads, head_dim) * m[:, None]).reshape(z.shape)
        return (z,) + tuple(args[1:])
    return fn


@contextlib.contextmanager
def eager_attention(model, on: bool = True):
    """Attention probabilities exist only in the eager implementation: switch every config the model holds to eager
    for the duration (new-style models read it at call time; old-style SDPA classes fall back to eager when asked for
    output_attentions)."""
    if not on:
        yield
        return
    cfgs = {}
    for m in model.modules():
        c = getattr(m, "config", None)
        if c is not None and hasattr(c, "_attn_implementation"):
            cfgs[id(c)] = c
    old = {k: c._attn_implementation for k, c in cfgs.items()}
    for c in cfgs.values():
        try:
            c._attn_implementation = "eager"
        except Exception:
            pass
    try:
        yield
    finally:
        for k, c in cfgs.items():
            try:
                c._attn_implementation = old[k]
            except Exception:
                pass


def entry_call(model, entry: dict, B: int, T: int, mask: torch.Tensor, dummy: str = "zeros"):
    """The donor's own forward entered with a dummy input of the stream's shape and mask (its content never reaches
    the piece: the hidden state entering `start` is replaced)."""
    dtype, device = model_dtype_device(model)
    g = torch.Generator().manual_seed(1234)
    kw = dict(entry.get("extra") or {})
    if entry.get("mask_kw"):
        kw[entry["mask_kw"]] = mask.long().to(device)
    if entry.get("zero_position_ids"):
        kw["position_ids"] = torch.zeros(B, T, dtype=torch.long, device=device)
    kind = entry["kind"]
    if kind == "inputs_embeds":
        shape = (B, T, int(entry["dim"]))
        e = torch.zeros(shape, dtype=dtype) if dummy == "zeros" else torch.randn(shape, generator=g).to(dtype)
        kw["inputs_embeds"] = e.to(device)
        return lambda: model(**kw)
    if kind == "input_ids":
        if dummy == "zeros":
            ids = torch.full((B, T), int(entry.get("dummy_id", 0)), dtype=torch.long)
        else:
            ids = torch.randint(0, int(entry.get("vocab", 2)), (B, T), generator=g)
        kw["input_ids"] = ids.to(device)
        return lambda: model(**kw)
    if kind == "module":
        mod = model.get_submodule(entry["path"])
        shape = (B, T, int(entry["dim"]))
        h = torch.zeros(shape, dtype=dtype) if dummy == "zeros" else torch.randn(shape, generator=g).to(dtype)
        return lambda: mod(h.to(device), **kw)
    raise ValueError(f"unknown entry {kind!r}")


def is_attention_probs(t, B: int | None) -> bool:
    """A (B, H, Tq, Tk) tensor whose rows are probability distributions over keys (softmax output)."""
    if not isinstance(t, torch.Tensor) or t.dim() != 4 or not t.is_floating_point():
        return False
    if B is not None and t.shape[0] != B:
        return False
    with torch.no_grad():
        s = t[:1, :1].float().sum(-1)
        return bool(((s - 1).abs() < 1e-2).float().mean() > 0.5 and (t[:1, :1] >= 0).all())


def run(model, spec: dict, *, batch=None, x=None, mask=None, capture=(), heads: dict | None = None,
        dummy: str = "zeros", extra: dict | None = None, patch: dict | None = None, patch_pre: dict | None = None,
        stubs: bool = True) -> dict:
    """One pass of the donor, stopping after spec['end'].
    prefix (batch given): the donor runs natively on the preprocessed batch.
    mid-model (x given, (B, T, D)): the donor is entered through spec['entry'] with a dummy of x's shape and mask, and
    x replaces the hidden state entering spec['start']; stack layers before start are passthroughs while it runs.
    heads: {out_proj path: {"n_heads", "head_dim", "keep"}} keeps only those heads (default spec['heads']).
    capture: 'in' (the hidden state entering spec['start'], (B, T, D)), 'per_head' (each head's own output, before any
    head mask, at every output projection in `heads`: (B, T, H, d_head)), 'attn' (attention probabilities of every
    module that returns them, in eager attention). patch / patch_pre: {module: fn(output) -> output} /
    {module: fn(args) -> args}. Returns {"out": (B, T, D) or (B, D) in the donor's dtype, "mask": (B, T) bool or None,
    "layout", ...captures}."""
    named = dict(model.named_modules())
    want = set(capture or ())
    heads = heads if heads is not None else spec.get("heads")
    res, hooks, swapped = {}, [], []
    extra = dict(extra or {})
    if "attn" in want:
        extra["output_attentions"] = True
    if x is not None:
        B, T = int(x.shape[0]), int(x.shape[1])
        mask = torch.ones(B, T, dtype=torch.bool) if mask is None else mask.bool()
    else:
        first = next(iter(batch.values())) if isinstance(batch, dict) else batch
        B = int(first.shape[0])
        mask = batch_mask(batch)
        T = int(mask.shape[1]) if mask is not None else None
    nnz = int(mask.sum()) if mask is not None else None

    def end_hook(mod, args, out):
        res["end_raw"] = first_tensor(out)
        raise Stop()
    try:
        if x is not None:
            where, layout = spec["start_arg"], spec["start_layout"]

            def start_hook(mod, args, kwargs):
                native = get_arg(args, kwargs, where)
                new = from_positions(x.to(native.device, native.dtype), layout, mask.to(native.device))
                if tuple(new.shape) != tuple(native.shape):
                    raise ValueError(f"the stream {tuple(new.shape)} does not fit {spec['start']}'s input "
                                     f"{tuple(native.shape)} ({layout})")
                if "in" in want:
                    res["in"] = x.detach()
                return set_arg(args, kwargs, where, new)
            hooks.append(named[spec["start"]].register_forward_pre_hook(start_hook, with_kwargs=True))
            st = spec.get("stack")
            if stubs and st and st.get("stub"):
                layers = named[st["path"]]
                for i in range(int(st["start_index"])):
                    if not isinstance(layers._modules[str(i)], Passthrough):
                        swapped.append((i, layers._modules[str(i)]))
                        layers._modules[str(i)] = Passthrough(st["out_format"], st["arg"])
            entry = dict(spec["entry"])
            if "attn" in want and entry.get("accepts_output_attentions"):
                entry["extra"] = {**(entry.get("extra") or {}), "output_attentions": True}
            go = entry_call(model, entry, B, T, mask, dummy)
        else:
            if "in" in want and spec.get("start"):
                def start_cap(mod, args, kwargs):
                    w, lay = find_hidden(args, kwargs, B, T, nnz)
                    if w is not None and "in" not in res:
                        res["in"] = to_positions(get_arg(args, kwargs, w), lay, mask, B).detach()
                hooks.append(named[spec["start"]].register_forward_pre_hook(start_cap, with_kwargs=True))
            go = lambda: call(model, batch, extra)
        if "per_head" in want:
            res["per_head"] = {}
            for path, h in (heads or {}).items():
                def ph(mod, args, path=path, h=h):
                    z = args[0]
                    if path not in res["per_head"]:
                        res["per_head"][path] = z.reshape(*z.shape[:-1], h["n_heads"], h["head_dim"]).detach()
                hooks.append(named[path].register_forward_pre_hook(ph))
        for path, h in (heads or {}).items():
            if len(set(h["keep"])) < int(h["n_heads"]):
                hooks.append(named[path].register_forward_pre_hook(
                    head_mask_hook(h["n_heads"], h["head_dim"], h["keep"])))
        for path, fn in (patch_pre or {}).items():
            hooks.append(named[path].register_forward_pre_hook(lambda m, a, fn=fn: fn(a)))
        for path, fn in (patch or {}).items():
            hooks.append(named[path].register_forward_hook(lambda m, a, o, fn=fn: fn(o)))
        if "attn" in want:
            # probabilities from the piece only (after start begins), each recorded once, by the innermost module
            # that returns it (an enclosing layer often passes the same tensor on)
            res["attn"], seen = {}, set()
            active = {"on": not spec.get("start")}
            if spec.get("start"):
                hooks.append(named[spec["start"]].register_forward_pre_hook(
                    lambda m, a: active.__setitem__("on", True)))
            for name, mod in named.items():
                def at(mod, args, out, name=name):
                    if not active["on"] or not isinstance(out, tuple):
                        return
                    for o in out[1:]:
                        if is_attention_probs(o, B) and id(o) not in seen:
                            seen.add(id(o))
                            res["attn"][name] = o.detach()
                            break
                if name:
                    hooks.append(mod.register_forward_hook(at))
        hooks.append(named[spec["end"]].register_forward_hook(end_hook))
        with eager_attention(model, "attn" in want):
            try:
                go()
            except Stop:
                pass
    finally:
        for h in hooks:
            h.remove()
        if swapped:
            layers = named[spec["stack"]["path"]]
            for i, m in swapped:
                layers._modules[str(i)] = m
    if "end_raw" not in res or res["end_raw"] is None:
        raise RuntimeError(f"the piece's end {spec['end']!r} did not run (or returned no tensor)")
    raw = res.pop("end_raw")
    lay = spec.get("end_layout") or detect_layout(raw, B, T, nnz) or "padded"
    if not spec.get("end_layout") and lay == "padded" and conv_channels_first(named[spec["end"]], raw):
        lay = "channels_first"
    out = to_positions(raw, lay, mask, B)
    m = mask if (out.dim() == 3 and mask is not None and out.shape[1] == mask.shape[1]) else None
    res.update(out=out, mask=m, layout=lay)
    return res


# ------------------------------------------------------------------------------------------------------- the part
def load_preprocessor(spec: dict, folder: Path):
    prep = spec.get("prep") or {}
    files = folder / spec["donor"].get("files", "donor")
    cls_ref, cls_name = prep.get("class_ref"), prep.get("class")
    if not cls_name and not cls_ref:
        return None
    import transformers
    if cls_ref:
        pkg = local_package(files / "code", _tag(spec, folder))
        obj = resolve_ref(pkg, cls_ref).from_pretrained(str(files), local_files_only=True)
    else:
        obj = getattr(transformers, cls_name).from_pretrained(str(files), local_files_only=True)
    if prep.get("pad"):
        obj.pad_token = prep["pad"]["pad_token"]
    return obj


class Fragment(torch.nn.Module):
    """The donor's exact piece. Fragment(weights, folder=None): folder defaults to this file's folder (a fragment
    folder holds cut.json beside fragment.py). forward(x, ctx) -> (acts, mask):
      prefix:    x = raw batch (a list), or a tensor with the raw batch in ctx["raw"] (as a machine block receives it)
      mid-model: x = the stream (B, T, D) in the donor's residual space at `start`, ctx["mask"] (B, T) optional.
    acts are (B, T, k) per position (mask (B, T)) or (B, k) when the cut has no positions. Any projection of the
    piece's output into the machine's stream is the enclosing block's connector (recipe keys conn.*, re-derived in
    every arm), not part of the fragment."""

    def __init__(self, weights: dict, folder=None):
        super().__init__()
        self.folder = Path(folder) if folder is not None else HERE
        self.spec = json.loads((self.folder / "cut.json").read_text())
        spec = self.spec
        cfg = load_config(spec, self.folder)
        dt = DTYPES[spec["donor"]["dtype"]]
        model = construct(model_class(spec, self.folder), cfg, dt, spec["donor"].get("attn_implementation"))
        model = submodule_of(model, spec["donor"].get("submodule"))
        real = materialize(model, spec, weights)
        if spec["mode"] != "prefix" and not spec.get("input_prefix"):
            install_stubs(model, spec["run"].get("stack"))
        prune(model, set(spec.get("executed") or []), real)
        apply_edits(model, spec.get("edits"), weights)
        self.model = model
        self.pre = load_preprocessor(spec, self.folder) if (spec["mode"] == "prefix" or spec.get("input_prefix")) \
            else None

    def native(self, x, ctx=None):
        spec, ctx = self.spec, (ctx or {})
        if spec["mode"] == "prefix":
            raw = ctx.get("raw") if isinstance(x, torch.Tensor) else x
            if raw is None:
                raise ValueError("a prefix fragment reads the raw batch: pass it, or ctx['raw']")
            b = to_model(preprocess(spec["prep"], self.pre, raw), self.model)
            r = run(self.model, spec["run"], batch=b, extra=spec["run"].get("extra"))
        else:
            if not isinstance(x, torch.Tensor):
                raise TypeError("a mid-model fragment reads the stream (B, T, D) in the donor's residual space")
            mask = ctx.get("mask")
            if x.dim() == 2:
                x, mask = x[:, None, :], None
            r = run(self.model, spec["run"], x=x, mask=mask if mask is None or mask.shape[:2] == x.shape[:2] else None)
        a = r["out"]
        units = spec.get("units")
        if units:
            a = a[..., torch.as_tensor(units, device=a.device)]
        return a, r["mask"]

    def donor_input(self, raw):
        """The donor's own hidden state entering `start` for these raw inputs (B, T, D), with its mask: what a paired
        junction maps the stream onto. Only for fragments cut with their input prefix."""
        if not self.spec.get("input_prefix"):
            raise ValueError("this fragment was cut without its input prefix (extract_span with_input_prefix=True)")
        start = self.spec["run"]["start"]
        b = to_model(preprocess(self.spec["prep"], self.pre, raw), self.model)
        r = run(self.model, {"start": start, "end": start}, batch=b, capture=["in"],
                extra=(self.spec["run"].get("entry") or {}).get("extra"), stubs=False)
        return r["in"], r["mask"]

    def forward(self, x, ctx=None):
        return self.native(x, ctx)
