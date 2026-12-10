"""SEE: load any model, map its modules, and measure what its parts compute, down to single attention heads.

Models stay loaded in a session for the life of the tool server, referenced by a handle (unload_model frees one).
Probing uses forward hooks on named modules, so it works on any torch.nn.Module (Hugging Face or an autoFM machine),
not only transformers. Large arrays are saved to files in the workspace and returned as paths; replies stay compact.

Loading (load_model): a Hugging Face repo id is resolved to an exact commit (revision pinned, recorded) and loaded from
that snapshot; donors over 1B parameters load in their native 16-bit precision (local snapshots too); a donor whose
weights would exceed the memory budget loads LAZILY (its modules are built without data and each module's tensors are
read from the checkpoint the first time it runs, so probing or cutting the first layers of a huge donor costs only
those layers). Encoder-decoder donors load as their encoder. A text tokenizer without a pad token pads with a token
the donor already has (eos/unk/bos), on the right, always with an attention mask. Pickled modules are never loaded
(they can run code); state dicts load weights-only.

Measuring: probe (any module, pooled by mean/max/first/last or position-preserving with reduce='none'), tuning,
ablate, and the head-level instruments run_piece (run only start..end of a donor, natively or from an injected stream,
optionally keeping only chosen heads), head_probe (each head's own output and attention pattern) and activation_patch
(swap a module's or heads' activations from one input into another). decode_score is the one closed-form readout
protocol shared by SCREEN, LOCALIZE and the cut checks (groups and target transform honoured, nested selection).
"""
from __future__ import annotations

import gc
import json
import os
import re
import uuid
from pathlib import Path

import numpy as np
import torch

from . import fragment_runtime as fr

WS = Path(os.environ.get("AUTOFM_WS", os.getcwd())) / ".tools"
MODELS: dict[str, dict] = {}
STIMULI: dict[str, dict] = {}
# mcp_server._safe slices serialized replies here; keep inspection replies below its limit.
_RESPONSE_CHARS = 60_000
REDUCES = ("mean", "max", "first", "last", "none")
_NONE_LIMIT_BYTES = 2 * 2**30          # reduce='none' keeps every position: refuse arrays bigger than this


def _confine(path, mode: str = "read") -> Path:
    from autofm.paths import confine
    return confine(path, mode)


def _out_dir() -> Path:
    WS.mkdir(parents=True, exist_ok=True)
    return WS


def _out_name(name: str | None, default: str) -> str:
    """A file label for an output in the workspace's .tools folder: a single name, never a path."""
    if not name:
        return f"{default}_{uuid.uuid4().hex[:6]}"
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(name)) or ".." in str(name):
        raise ValueError("name must be a single file label (letters, digits, '_', '.', '-'), not a path")
    return str(name)


def _tensor_counts(m: torch.nn.Module, parameter_key: str = "parameters") -> dict:
    """Element counts of registered tensors, deduplicated by object within this subtree.

    Parameters include frozen ones. Buffers may include derived state, not just learned weights;
    these are neither serialized donor counts nor byte/storage sizes. Parameter registration takes
    precedence over buffer registration, and persistent over nonpersistent buffer aliases.
    Counts affected by uninitialized lazy tensors are None until their first forward.
    """
    parameters = {id(p): p for p in m.parameters()}
    buffers, persistent = {}, set()
    for mod in m.modules():
        for name, b in mod.named_buffers(recurse=False, remove_duplicate=False):
            if id(b) not in parameters:
                buffers[id(b)] = b
                if name not in mod._non_persistent_buffers_set:
                    persistent.add(id(b))

    def elements(tensors):
        n = 0
        for t in tensors:
            if torch.nn.parameter.is_lazy(t):
                return None
            n += t.numel()
        return n

    n_parameters = elements(parameters.values())
    n_persistent = elements(buffers[i] for i in persistent)
    n_nonpersistent = elements(b for i, b in buffers.items() if i not in persistent)
    counts = (n_parameters, n_persistent, n_nonpersistent)
    return {parameter_key: n_parameters,
            "trainable_parameters": elements(p for p in parameters.values() if p.requires_grad),
            "persistent_buffers": n_persistent, "nonpersistent_buffers": n_nonpersistent,
            "tensor_values": None if None in counts else sum(counts)}


def _response_length(value) -> int:
    return len(json.dumps(value, default=str))


def _check_response(value, hint: str):
    if _response_length(value) > _RESPONSE_CHARS:
        raise ValueError(f"SEE response exceeds the MCP {_RESPONSE_CHARS}-character limit; {hint}")


class _RawText:
    """Tokenizer stand-in for autoFM machines: they take raw strings and encode them themselves."""

    def __call__(self, xs, **_):
        return {"raw": list(xs)}


# ---------------------------------------------------------------- loading and structure
def _check_auto_architecture(model, loader: str, trust_remote_code: bool):
    """Reject unknown custom architectures masquerading as a standard backbone.

    Known task heads may still load as their ordinary backbone. This is not a
    complete weight/topology audit; explicit class selection is also left alone.
    For auto_map-only configs, check dispatch eligibility, not remote class
    identity: resolving an export again can execute code and alter the model.
    """
    import transformers

    cfg = getattr(model, "config", None)
    declared = getattr(cfg, "architectures", None) or []
    if not declared:
        from types import GetSetDescriptorType, MemberDescriptorType

        # Inspect ordinary JSON metadata without calling checkpoint properties or
        # overridden mapping/string methods. Exotic metadata needs explicit loading.
        if type(type(cfg)) is not type:
            raise ValueError("cannot inspect auto_map on a custom config metaclass; select model_class explicitly")
        classes = type(cfg).__mro__
        if any(type(cls) is not type for cls in classes):
            raise ValueError("cannot inspect auto_map on custom config base metaclasses; select model_class explicitly")
        missing = object()
        auto_map, dictionary = missing, missing
        for cls in classes:
            namespace = vars(cls)
            if any(type(key) is not str for key in namespace):
                raise ValueError("config class metadata must have plain string keys; select model_class explicitly")
            class_map = namespace.get("auto_map")
            if class_map is not None and type(class_map) is not dict:
                raise ValueError("auto_map must be plain metadata, not a class descriptor; select model_class explicitly")
            if auto_map is missing and "auto_map" in namespace:
                auto_map = class_map
            if dictionary is missing and "__dict__" in namespace:
                dictionary = namespace["__dict__"]
                if (type(dictionary) is not GetSetDescriptorType
                        and type(dictionary) is not MemberDescriptorType):
                    raise ValueError("config __dict__ must be ordinary storage; select model_class explicitly")
                if (type(dictionary.__name__) is not str or dictionary.__name__ != "__dict__"
                        or dictionary.__objclass__ is not cls):
                    raise ValueError("config __dict__ must describe its own storage; select model_class explicitly")
        if dictionary is not missing:
            # Use the builtin storage descriptor directly, avoiding custom config
            # __getattribute__. Even dict.get can invoke an exotic key's __eq__,
            # so validate the entire instance namespace before looking up a name.
            attributes = dictionary.__get__(cfg, type(cfg))
            if type(attributes) is not dict or any(type(key) is not str for key in attributes):
                raise ValueError("config instance metadata must be a plain dictionary with string keys; "
                                 "select model_class explicitly")
            auto_map = attributes.get("auto_map", auto_map)
        if auto_map is missing or auto_map is None:
            auto_map = {}
        if type(auto_map) is not dict or any(type(key) is not str for key in auto_map):
            raise ValueError("auto_map must be a plain dictionary with string keys; select model_class explicitly")
        mappings = {key: value for key, value in auto_map.items() if key.startswith("AutoModel")}
        if any(type(value) is not str for value in mappings.values()):
            raise ValueError("auto_map model references must be plain strings; select model_class explicitly")
        if mappings and (not trust_remote_code or loader not in mappings):
            # Do not inspect or format the returned class name: even __name__ can
            # be a str subclass whose __format__ mutates this or another model.
            raise ValueError(
                f"{loader} succeeded without trusted mapped dispatch, but checkpoint auto_map declares {mappings}: "
                "unsupported architecture substitution. "
                "Load the native implementation with trust_remote_code=True and its dependencies, "
                "or select model_class explicitly only if deliberately loading a different backbone.")
        # Transformers dispatches a trusted mapped loader to the checkpoint code.
        # Trust that factory's result, including aliases and generation wrappers;
        # do not re-import exports or reconstruct/inspect a compatibility class.
        return
    actual = type(model).__name__
    if actual in declared:
        return
    custom = (getattr(cfg, "auto_map", None) or {}).get(loader)
    if trust_remote_code and isinstance(custom, str) and custom.rsplit(".", 1)[-1] == actual:
        return
    for name in declared:
        cls = getattr(transformers, name, None)
        if (isinstance(cls, type) and issubclass(cls, transformers.PreTrainedModel)
                and getattr(cls, "config_class", None) is type(cfg)
                and getattr(cls, "base_model_prefix", None) == getattr(model, "base_model_prefix", None)):
            return
    raise ValueError(
        f"{loader} returned {actual}, but checkpoint declares {declared}: unsupported architecture substitution. "
        "Load the native implementation and serialize its torch module, or select model_class explicitly "
        "only if deliberately loading a different backbone.")


def _raise_load_failure(source: str, errors: list[dict], first_error: Exception):
    # Keep the first cause first: SCREEN shows only the first 300 characters.
    message = "could not load model; " + "; ".join(
        f"{entry['class']}: {entry['error']}" for entry in errors) + f"; source: {source}"
    # _safe adds a traceback tail of at most 1500 characters. Non-BMP code points
    # need two JSON surrogate escapes each; reserve that worst-case size.
    envelope = {"error": f"RuntimeError: {message}", "where": "\U0010ffff" * 1500}
    if _response_length(envelope) > _RESPONSE_CHARS:
        try:
            path = _out_dir() / f"load_failures_{uuid.uuid4().hex}.json"
            path.write_text(json.dumps({"source": source, "attempts": errors}, indent=2))
            detail = f"Full loader failures: {path}"
        except OSError as e:
            detail = f"Could not save full loader failures: {type(e).__name__}: {str(e)[:300]}"
        # Reuse SCREEN's preview length rather than inventing a diagnostic limit.
        first = f"{errors[0]['class']}: {errors[0]['error']}"
        message = f"could not load model; {first[:300]} [truncated]. {detail}"
    raise RuntimeError(message) from first_error


def _hdf5_signature_offset(path: Path) -> int | None:
    """Best-effort format hint, not validation or a reason to reject a Torch file."""
    # HDF5 File Format Specification, II.A: signature at 0, 512, 1024, 2048, ...
    # https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t2.html
    signature = b"\x89HDF\r\n\x1a\n"
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            offset = 0
            while offset + len(signature) <= size:
                stream.seek(offset)
                if stream.read(len(signature)) == signature:
                    return offset
                offset = 512 if offset == 0 else offset * 2
    except OSError:
        pass  # A secondary diagnostic must not replace the original load error.
    return None


# ---------------------------------------------------------------- checkpoints and revisions
_ST_DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
              "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
              "BOOL": torch.bool}


class Checkpoint:
    """A donor checkpoint's tensors by name, read lazily: safetensors through their headers (a tensor is read only
    when asked for), PyTorch .bin files through a weights-only, memory-mapped load (no code runs)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.files: dict[str, Path] = {}
        self._open: dict[Path, object] = {}
        f = self.folder
        if (f / "model.safetensors.index.json").exists():
            wm = json.loads((f / "model.safetensors.index.json").read_text())["weight_map"]
            self.files = {k: f / v for k, v in wm.items()}
        elif (f / "model.safetensors").exists():          # the file transformers loads (not a variant beside it)
            from safetensors import safe_open
            with safe_open(str(f / "model.safetensors"), "pt") as h:
                self.files = {k: f / "model.safetensors" for k in h.keys()}
        elif list(f.glob("*.safetensors")):
            from safetensors import safe_open
            for st in sorted(f.glob("*.safetensors")):
                with safe_open(str(st), "pt") as h:
                    for k in h.keys():
                        self.files.setdefault(k, st)
        elif (f / "pytorch_model.bin.index.json").exists():
            wm = json.loads((f / "pytorch_model.bin.index.json").read_text())["weight_map"]
            self.files = {k: f / v for k, v in wm.items()}
        else:
            for b in sorted(list(f.glob("pytorch_model*.bin")) or list(f.glob("*.bin"))):
                for k in self._bin(b):
                    self.files.setdefault(k, b)
        if not self.files:
            raise FileNotFoundError(f"{folder}: no safetensors or PyTorch .bin weights")

    def _bin(self, path: Path) -> dict:
        if path not in self._open:
            self._open[path] = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
        return self._open[path]

    def keys(self) -> list[str]:
        return list(self.files)

    def info(self, key: str) -> tuple[list[int], torch.dtype]:
        p = self.files[key]
        if p.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(p), "pt") as h:
                sl = h.get_slice(key)
                return list(sl.get_shape()), _ST_DTYPES.get(sl.get_dtype(), torch.float32)
        t = self._bin(p)[key]
        return list(t.shape), t.dtype

    def get(self, key: str) -> torch.Tensor:
        p = self.files[key]
        if p.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(p), "pt") as h:
                return h.get_tensor(key)
        return self._bin(p)[key].clone()

    def n_params(self) -> int:
        n = 0
        for k in self.files:
            shape, dt = self.info(k)
            if dt.is_floating_point:
                n += int(np.prod(shape)) if shape else 1
        return n

    def float_dtype(self) -> torch.dtype:
        counts = {}
        for k in list(self.files)[:64]:
            shape, dt = self.info(k)
            if dt.is_floating_point:
                counts[dt] = counts.get(dt, 0) + (int(np.prod(shape)) if shape else 1)
        return max(counts, key=counts.get) if counts else torch.float32


def checkpoint_names(model, ckpt_keys, prefixes=()) -> dict[str, str]:
    """{model tensor name: checkpoint key}: exact names, with or without the model's base prefix (and any submodule
    prefix), legacy LayerNorm gamma/beta names, and through tied aliases (a tensor registered under several names maps
    if any of its names does)."""
    keys = set(ckpt_keys)
    groups = fr.tensor_slots(model)
    out = {}
    for regs in groups.values():
        names = [(m + "." if m else "") + a for m, _, a, _ in regs]
        found = None
        for n in names:
            cands = [n]
            for p in prefixes:
                if p:
                    cands.append(f"{p}.{n}")
                    if n.startswith(p + "."):
                        cands.append(n[len(p) + 1:])
            more = [c[:-len(".weight")] + ".gamma" for c in cands if c.endswith(".weight")]
            more += [c[:-len(".bias")] + ".beta" for c in cands if c.endswith(".bias")]
            # torch's weight-norm parametrization stores (g, v) as original0/original1; checkpoints as weight_g/_v
            for c in cands:
                for i, legacy in (("0", "_g"), ("1", "_v")):
                    tail = f".parametrizations.weight.original{i}"
                    if c.endswith(tail):
                        more.append(c[:-len(tail)] + ".weight" + legacy)
            found = next((c for c in cands + more if c in keys), None)
            if found:
                break
        if found:
            for n in names:
                out[n] = found
    return out


def _cache_identity(folder: Path) -> tuple[str | None, str | None]:
    """(repo, commit) of a Hugging Face cache snapshot folder .../models--org--name/snapshots/<sha>."""
    parts = Path(folder).parts
    for i, p in enumerate(parts):
        if p.startswith("models--") and i + 2 < len(parts) and parts[i + 1] == "snapshots":
            return p[len("models--"):].replace("--", "/"), parts[i + 2]
    return None, None


_SMALL = (".json", ".py", ".txt", ".model", ".tiktoken", ".spm", ".vocab", ".bpe", ".jinja", ".tsv")


def _wanted(files: list[str]) -> list[str]:
    """The files a donor needs: config, tokenizer/processor and code at the repo root, and ONE weight set -- the one
    transformers loads (sharded safetensors by their index, model.safetensors, else the PyTorch .bin files)."""
    root = [f for f in files if "/" not in f]
    keep = [f for f in root if f.endswith(_SMALL) and not f.startswith((".", "README"))]
    if "model.safetensors.index.json" in root:
        weights = [f for f in root if f.startswith("model-") and f.endswith(".safetensors")]
    elif "model.safetensors" in root:
        weights = ["model.safetensors"]
    elif "pytorch_model.bin.index.json" in root:
        weights = [f for f in root if f.startswith("pytorch_model-") and f.endswith(".bin")]
    elif "pytorch_model.bin" in root:
        weights = ["pytorch_model.bin"]
    else:
        weights = [f for f in root if f.endswith(".safetensors")] or \
            [f for f in root if f.endswith((".bin", ".pt", ".pth", ".ckpt"))]
    return sorted(set(keep + weights))


def resolve(repo: str, revision: str | None = None) -> tuple[Path, str]:
    """A hub repo at a revision -> (local snapshot folder, exact commit sha). Online: the commit is resolved and only
    the needed files are fetched. Offline (or the hub unreachable): the cached snapshot of that revision."""
    from huggingface_hub import HfApi, snapshot_download
    online_error = None
    if os.environ.get("HF_HUB_OFFLINE", "0") not in ("1", "true", "True"):
        try:
            info = HfApi().model_info(repo, revision=revision)
            folder = snapshot_download(repo, revision=info.sha, allow_patterns=_wanted([s.rfilename for s in info.siblings]))
            return Path(folder), info.sha
        except Exception as e:                       # unreachable hub, gated repo, unknown revision
            online_error = e
    try:
        folder = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except Exception as e:
        raise RuntimeError(f"cannot resolve {repo}@{revision or 'main'}: "
                           f"{type(online_error or e).__name__}: {str(online_error or e)[:300]}") from e
    return folder, folder.name


def _memory_budget_gb() -> float:
    from .survey import memory_budget_gb
    return memory_budget_gb()


def _lazy(rec: dict, ckpt: Checkpoint, names: dict[str, str], budget_gb: float) -> None:
    """Materialize-on-demand: before a module first runs, its tensors are read from the checkpoint (all registrations
    of a shared tensor at once). A tensor that is not in the checkpoint (transformers would initialize it randomly)
    becomes zeros and is listed; the loaded bytes are capped by the memory budget."""
    model = rec["model"]
    slots = fr.slot_index(model)
    owner = {}
    for mname, mod in model.named_modules(remove_duplicate=False):
        for a in list(mod._parameters) + list(mod._buffers):
            owner[(id(mod), a)] = (mname + "." if mname else "") + a
    state = rec["lazy_state"] = {"bytes": 0, "newly_initialized": []}      # shared with the handle's record
    dt = rec["_dtype"]

    def hook(mod, args):
        for a, t in list(mod._parameters.items()) + list(mod._buffers.items()):
            if t is None or t.device.type != "meta":
                continue
            name = owner.get((id(mod), a))
            key = names.get(name)
            if key is None:
                value = torch.zeros(t.shape, dtype=t.dtype)
                state["newly_initialized"].append(name)
            else:
                value = ckpt.get(key)
                value = value.to(dt if value.is_floating_point() else value.dtype)
            state["bytes"] += value.numel() * value.element_size()
            if state["bytes"] > budget_gb * 2**30:
                raise MemoryError(f"lazy donor exceeded the memory budget ({budget_gb:.2f} GB) while loading {name}; "
                                  "unload_model and cut fewer layers (extract_part / extract_span keep only the "
                                  "layers a piece runs)")
            fr._assign(slots[name], value)
    for mod in model.modules():
        mod.register_forward_pre_hook(hook)


def load_model(source: str, trust_remote_code: bool = False, model_class: str = "auto", revision: str | None = None,
               device: str = "cpu", lazy: bool | None = None, dtype: str = "auto") -> dict:
    """Load a model by Hugging Face repo id (at `revision`, resolved to an exact commit and recorded) or local path (a
    snapshot directory, an autoFM machine folder holding blueprint.json -- its parts are modules named parts.<name> --
    or a weights-only checkpoint file). model_class: 'auto', or a transformers class such as 'AutoModelForMaskedLM'.
    dtype: 'auto' (native 16-bit above 1B parameters, else float32) or float32/bfloat16/float16. lazy: None decides
    by memory (a donor that does not fit the budget loads lazily: modules are read from the checkpoint the first time
    they run), True/False forces it. device: cpu (default), mps or cuda. Encoder-decoder donors load as their encoder.
    Returns a handle and a summary (revision, dtype, pad token, preprocessing availability)."""
    rec = {"source": source, "tokenizer": None, "processor": None, "trust_remote_code": bool(trust_remote_code),
           "model_class": model_class, "repo": None, "revision": None, "local_dir": None, "device": "cpu",
           "lazy": False, "submodule": None, "pad": None, "edits": [], "originals": {}}
    p = Path(str(source)).expanduser()
    local = p.exists()
    if local:
        p = _confine(p, "read")
    if local and p.is_dir() and (p / "blueprint.json").exists():          # an autoFM machine: probe its own parts
        from autofm.machine import Machine
        rec.update(model=Machine(p), kind="machine", tokenizer=_RawText(), local_dir=str(p))
    elif local and p.is_file():
        rec.update(_load_weights_file(p))
    else:
        rec.update(_load_hf(p if local else None, source, trust_remote_code, model_class, revision, device, lazy,
                            dtype))
    h = f"m_{uuid.uuid4().hex[:6]}"
    MODELS[h] = rec
    try:
        report = {"handle": h, **summary(h)}
        _check_response(report, "inspect a smaller model or resolve the reported preprocessing configuration")
        return report
    except Exception:
        MODELS.pop(h, None)
        raise


def _load_weights_file(p: Path) -> dict:
    """A checkpoint file: weights only. Pickled modules are refused (unpickling runs arbitrary code)."""
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return {"model": None, "state_dict": load_file(str(p)), "kind": "state_dict"}
    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        offset = _hdf5_signature_offset(p)
        if offset is not None:
            _raise_load_failure(str(p), [
                {"class": "torch.load", "error": f"{type(e).__name__}: {e}"},
                {"class": "format hint", "error": f"HDF5 signature at byte {offset}; if this is an "
                 "HDF5/Keras checkpoint, native loading is unsupported. Use a native or parity-verified "
                 "converted torch.nn.Module. Signature bytes alone do not validate the format."},
            ], e)
        raise ValueError(f"{p.name} is not a weights-only checkpoint ({type(e).__name__}: {str(e)[:200]}). Pickled "
                         "modules are not loaded by the tool server (unpickling can run code): save a state dict "
                         "(safetensors) and load the donor architecture (a Hugging Face folder or a machine folder)"
                         ) from e
    if isinstance(obj, dict):
        sd = obj.get("state_dict", obj.get("model", obj)) if all(isinstance(k, str) for k in obj) else obj
        # A flat state dict may itself have a tensor named "model" or "state_dict".
        if isinstance(sd, torch.Tensor):
            sd = obj
        return {"model": None, "state_dict": {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)},
                "kind": "state_dict"}
    raise TypeError(f"unsupported checkpoint content: {type(obj).__name__}")


def _load_hf(folder: Path | None, source: str, trust_remote_code: bool, model_class: str, revision, device, lazy,
             dtype) -> dict:
    import transformers
    if folder is None:
        folder, sha = resolve(source, revision or None)
        repo = source
    else:
        repo, sha = _cache_identity(folder)
        if revision and sha and revision != sha:
            raise ValueError(f"{source} is the snapshot {sha}, not the requested revision {revision}")
    out = {"repo": repo, "revision": sha, "local_dir": str(folder)}
    ckpt = Checkpoint(folder)
    n_par = ckpt.n_params()
    if dtype == "auto":
        torch_dtype = ckpt.float_dtype() if (n_par > 1e9 and ckpt.float_dtype() in (torch.float16, torch.bfloat16)) \
            else (torch.bfloat16 if n_par > 1e9 else torch.float32)
    else:
        torch_dtype = fr.DTYPES[dtype]
    est_gb = n_par * torch.empty(0, dtype=torch_dtype).element_size() / 2**30
    budget = _memory_budget_gb()
    if lazy is None:
        lazy = est_gb > budget
    elif not lazy and est_gb > budget:
        raise MemoryError(f"{source}: about {est_gb:.2f} GB of weights; {budget:.2f} GB is available for a donor now. "
                          "Load it with lazy=True (modules load as they run) or cut only the layers you need.")
    names = [model_class] if model_class != "auto" else ["AutoModel", "AutoModelForMaskedLM", "AutoModelForCausalLM",
                                                        "AutoModelForAudioClassification",
                                                        "AutoModelForImageClassification"]
    errors, first_error, model = [], None, None
    for n in names:
        try:
            cls = getattr(transformers, n)
            if lazy:
                cfg = transformers.AutoConfig.from_pretrained(str(folder), trust_remote_code=trust_remote_code,
                                                              local_files_only=True)
                with fr.params_on_meta(), fr.default_dtype(torch_dtype):
                    model = cls.from_config(cfg, trust_remote_code=trust_remote_code, dtype=torch_dtype).eval()
            else:
                model = cls.from_pretrained(str(folder), trust_remote_code=trust_remote_code, dtype=torch_dtype,
                                            local_files_only=True).eval()
        except Exception as e:
            if first_error is None:
                first_error = e
            errors.append({"class": n, "error": f"{type(e).__name__}: {e}"})
            continue
        if model_class == "auto":
            try:
                _check_auto_architecture(model, n, trust_remote_code)
            except Exception as e:
                errors.append({"class": n, "error": f"{type(e).__name__}: {e}"})
                del model
                # A successful but unsupported architecture must not trigger
                # further generic attempts that can discard more components.
                _raise_load_failure(source, errors, first_error if first_error is not None else e)
        out["kind"] = n
        break
    if model is None:
        _raise_load_failure(source, errors, first_error)
    out["model_class_name"] = type(model).__name__
    out["model_module"] = type(model).__module__
    full = model
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False) and callable(
            getattr(model, "get_encoder", None)):
        model = model.get_encoder()                   # an encoder-decoder donor is probed as its encoder
        out["submodule"] = "encoder"
    out["_dtype"] = torch_dtype
    out["model"] = model
    out["dtype"] = fr.dtype_name(torch_dtype)
    out["attn_implementation"] = getattr(getattr(full, "config", None), "_attn_implementation", None)
    prefixes = [getattr(full, "base_model_prefix", "") or ""] + ([out["submodule"]] if out.get("submodule") else [])
    out["ckpt_names"] = checkpoint_names(full, ckpt.keys(), prefixes)
    if out.get("submodule"):
        sub = out["submodule"] + "."
        out["ckpt_names"] = {k[len(sub):]: v for k, v in out["ckpt_names"].items() if k.startswith(sub)}
    del full
    if lazy:
        out.update(lazy=True)
        _lazy(out, ckpt, out["ckpt_names"], budget)
    elif device and device != "cpu":
        model.to(device)
        out["device"] = str(device)
    for attr, cls in (("tokenizer", "AutoTokenizer"), ("processor", "AutoProcessor")):
        try:
            out[attr] = getattr(transformers, cls).from_pretrained(str(folder), trust_remote_code=trust_remote_code,
                                                                   local_files_only=True)
        except Exception as e:
            out.setdefault("preprocessing_errors", {})[attr] = f"{type(e).__name__}: {e}"
    if out.get("tokenizer") is not None and getattr(out["tokenizer"], "pad_token", "x") is None:
        out["pad"] = fr.ensure_pad(out["tokenizer"])
    if out.get("processor") is not None and getattr(out["processor"], "tokenizer", None) is not None:
        fr.ensure_pad(out["processor"].tokenizer)
    out["n_params"] = n_par
    return out


def unload_model(handle: str) -> dict:
    """Free a loaded model (and its memory)."""
    rec = MODELS.pop(handle, None)
    if rec is None:
        raise KeyError(f"no handle {handle!r}")
    rec.clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return {"unloaded": handle, "handles": sorted(MODELS)}


def summary(handle: str) -> dict:
    rec = MODELS[handle]
    if rec.get("model") is None:
        sd = rec["state_dict"]
        return {"kind": "state_dict (tensors only; wrap in a module to run it)", "tensors": len(sd),
                "parameters": int(sum(t.numel() for t in sd.values())),
                "first_tensors": [f"{k} {list(v.shape)}" for k, v in list(sd.items())[:30]]}
    m = rec["model"]
    cfg = getattr(m, "config", None)
    children = list(m.named_children())
    report = {"kind": rec["kind"], "class": type(m).__name__, **_tensor_counts(m),
              "model_type": getattr(cfg, "model_type", None),
              "tokenizer": rec["tokenizer"] is not None,
              "processor": type(rec["processor"]).__name__ if rec["processor"] is not None else None,
              "preprocessing_errors": rec.get("preprocessing_errors", {}),
              "repo": rec.get("repo"), "revision": rec.get("revision"), "dtype": rec.get("dtype"),
              "device": rec.get("device"), "lazy": rec.get("lazy", False),
              "children": [], "children_total": len(children), "children_omitted": len(children),
              "children_note": "Preview limited by MCP response size; use list_modules with pattern/max_depth/limit."}
    if rec.get("submodule"):
        report["submodule"] = f"{rec['submodule']} of {rec.get('model_class_name')} (encoder-decoder donor)"
    if rec.get("pad"):
        report["pad_token"] = {**rec["pad"], "note": "the tokenizer had no pad token; padding (right side, masked) "
                                                     "uses this existing token"}
    if rec.get("lazy"):
        st = rec.get("lazy_state") or {}
        report["lazy_note"] = ("weights load from the checkpoint the first time each module runs (memory = what has "
                               "run; probes stop after the deepest probed module); tools that copy the whole model "
                               "need a fully loaded donor")
        report["lazy_loaded_gb"] = round(st.get("bytes", 0) / 2**30, 3)
    if cfg is not None:
        report["checkpoint_architectures"] = getattr(cfg, "architectures", None)
    size = _response_length({"handle": handle, **report})
    for n, c in children:
        row = {"name": n, "type": type(c).__name__, **_tensor_counts(c, "params")}
        extra = _response_length(row) + (2 if report["children"] else 0)
        if size + extra > _RESPONSE_CHARS:
            break
        report["children"].append(row)
        size += extra
    report["children_omitted"] -= len(report["children"])
    if not report["children_omitted"]:
        for key in ("children_total", "children_omitted", "children_note"):
            report.pop(key)
    return report


def list_modules(handle: str, pattern: str | None = None, max_depth: int | None = None, limit: int = 200) -> list[dict]:
    """Named modules with registered tensor element counts and weight shape; filter by regex and/or depth.
    params includes frozen Parameters; buffer counts can include derived state, not only learned weights."""
    m = MODELS[handle]["model"]
    out = []
    for name, mod in m.named_modules():
        if not name or (pattern and not re.search(pattern, name)) or (max_depth and name.count(".") + 1 > max_depth):
            continue
        w = getattr(mod, "weight", None)
        out.append({"name": name, "type": type(mod).__name__, **_tensor_counts(mod, "params"),
                    "weight": list(w.shape) if isinstance(w, torch.Tensor) and not torch.nn.parameter.is_lazy(w) else None})
        if len(out) >= limit:
            break
    _check_response(out, "narrow pattern, max_depth or limit in list_modules")
    return out


# ---------------------------------------------------------------- stimuli
def make_stimuli(kind: str, n_per_value: int = 8, values: list | None = None, length: int = 200,
                 alphabet: str = "", sample_rate: int = 16000, seconds: float = 1.0, size: int = 224,
                 motif: str = "", items: list | None = None, seed: int = 0, groups: list | None = None,
                 target_transform: str = "auto") -> dict:
    """Build a family of stimuli that sweeps one parameter, for tuning measurements.
    kind:
      'periodic_sequence' : random sequences over `alphabet` with `motif` repeated every p symbols; values = periods
      'motif_spacing'     : two copies of `motif` separated by d symbols in a random background; values = distances
      'random_sequence'   : random sequences (values ignored; one group)
      'sine'              : pure tones; values = frequencies in Hz (audio arrays at sample_rate)
      'grating'           : float32 CHW images in [0,1]; values = spatial frequencies (cycles per image), random orientation
      'custom'            : `items` = list of inputs, `values` = matching parameter values
    alphabet / motif: the symbols your domain's raw input uses and the pattern to plant (required for the
      sequence kinds; there is no default, the harness knows no domain)
    groups: one source id per input (e.g. which sequence family a variant came from): every readout on this stimulus
    (screen, localize, localize_subspace, decode_score) then holds out whole groups. target_transform: 'auto' (log when
    every value is positive and they span more than 20x), 'identity' or 'log', fixed before any validation.
    Returns a stimuli id to pass to probe/tuning."""
    if target_transform not in ("auto", "identity", "log"):
        raise ValueError("target_transform must be 'auto', 'identity' or 'log'")
    rng = np.random.default_rng(seed)
    inputs, params = [], []
    if kind == "custom":
        inputs, params = list(items or []), list(values or range(len(items or [])))
        if len(params) != len(inputs):
            raise ValueError(f"{len(params)} values for {len(inputs)} items")
        in_kind = "text" if inputs and isinstance(inputs[0], str) else "array"
    elif kind in ("periodic_sequence", "motif_spacing", "random_sequence"):
        if not alphabet:
            raise ValueError(f"{kind} needs alphabet: the symbols your domain's raw input is written in")
        if kind != "random_sequence" and not motif:
            raise ValueError(f"{kind} needs motif: the pattern to plant in the sequences")
        in_kind = "text"
        for v in (values or [0]) if kind != "random_sequence" else [0]:
            for _ in range(n_per_value):
                s = list(rng.choice(list(alphabet), size=length))
                if kind == "periodic_sequence" and v:
                    for i in range(0, length - len(motif), int(v)):
                        s[i:i + len(motif)] = motif
                elif kind == "motif_spacing":
                    start = int(rng.integers(0, max(1, length - 2 * len(motif) - int(v))))
                    s[start:start + len(motif)] = motif
                    j = start + len(motif) + int(v)
                    s[j:j + len(motif)] = motif
                inputs.append("".join(s)[:length])
                params.append(v)
    elif kind == "sine":
        in_kind = "audio"
        t = np.arange(int(sample_rate * seconds)) / sample_rate
        for f in values or [110, 220, 440, 880]:
            for _ in range(n_per_value):
                inputs.append((0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))).astype(np.float32))
                params.append(f)
    elif kind == "grating":
        in_kind = "image"
        yy, xx = np.mgrid[0:size, 0:size] / size
        for f in values or [2, 4, 8, 16]:
            for _ in range(n_per_value):
                th = rng.uniform(0, np.pi)
                img = 0.5 + 0.5 * np.sin(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)))
                inputs.append(np.stack([img] * 3).astype(np.float32))
                params.append(f)
    else:
        raise ValueError(f"unknown stimulus kind {kind!r}")
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(inputs):
            raise ValueError(f"groups must give one source id per input: {len(groups)} for {len(inputs)} inputs")
        if any(not isinstance(g, (str, int, float, np.integer, np.floating)) for g in groups):
            raise ValueError("source group ids must be strings or numbers")
    sid = f"s_{uuid.uuid4().hex[:6]}"
    STIMULI[sid] = {"inputs": inputs, "params": params, "kind": kind, "input_kind": in_kind,
                    "sample_rate": sample_rate, "target_transform": target_transform}
    if groups is not None:
        STIMULI[sid]["groups"] = groups
    return {"stimuli": sid, "n": len(inputs), "values": sorted(set(map(float, params))) if params else [],
            "input_kind": in_kind, "groups": len(set(map(str, groups))) if groups is not None else None,
            "target_transform": target_transform}


# ---------------------------------------------------------------- running and hooks
def _resolve_inputs(inputs):
    """inputs: a stimuli id, a list of strings (or arrays), or a path to a .npy/.npz array file in the workspace."""
    if isinstance(inputs, str) and inputs in STIMULI:
        s = STIMULI[inputs]
        return s["inputs"], s["input_kind"], s.get("sample_rate", 16000)
    if isinstance(inputs, (str, Path)) and str(inputs).endswith((".npy", ".npz")):
        path = _confine(inputs, "read")
        a = np.load(path, allow_pickle=False)
        a = a[a.files[0]] if hasattr(a, "files") else a
        return list(a), "array", 16000
    if isinstance(inputs, list):
        return inputs, ("text" if inputs and isinstance(inputs[0], str) else "array"), 16000
    raise ValueError("inputs must be a stimuli id, a list of strings, or a .npy/.npz path")


def prep_spec(rec: dict, kind: str, sr: int, max_length: int | None) -> dict:
    """How raw inputs of this kind become the donor's batch (the same record a fragment preprocesses with)."""
    if kind == "text":
        return {"input_kind": "text", "padding_side": "right", "truncation": max_length is not None,
                "max_length": max_length}
    kw = {}
    if kind == "audio":
        kw = {"sampling_rate": int(sr), "padding": True}
    elif kind == "image":
        # Generated images already use [0,1] pixels. Skip the processor's byte-to-unit rescale, retaining its
        # resize/crop/normalization. Custom arrays ('array') have caller-defined units and keep the configuration.
        kw = {"do_rescale": False}
    return {"input_kind": kind, "kwargs": kw}


def _batch(rec, xs, kind, sr, max_length):
    tok, proc = rec["tokenizer"], rec["processor"]
    if isinstance(tok, _RawText):
        return {"raw": list(xs)}
    if kind == "text":
        if tok is None:
            error = rec.get("preprocessing_errors", {}).get("tokenizer")
            raise ValueError("this model has no tokenizer" + (f"; AutoTokenizer failed to load: {error}" if error else ""))
        return fr.preprocess(prep_spec(rec, kind, sr, max_length), tok, xs, max_length)
    if proc is not None:
        try:
            return fr.preprocess(prep_spec(rec, kind, sr, max_length), proc, xs)
        except Exception as e:
            raise ValueError(f"{type(proc).__name__} failed to preprocess {kind} inputs: {type(e).__name__}: {e}") from e
    error = rec.get("preprocessing_errors", {}).get("processor")
    if error:
        raise ValueError(f"AutoProcessor failed to load: {error}; cannot preprocess {kind} inputs. "
                         "Load a working processor, or use a serialized module with explicitly preprocessed arrays.")
    return torch.as_tensor(np.stack([np.asarray(x, dtype=np.float32) for x in xs]))


def _call(model, batch):
    if isinstance(batch, dict) and set(batch) == {"raw"}:
        return model(batch["raw"])
    return fr.call(model, fr.to_model(batch, model), _call_extra(model))


def _call_extra(model) -> dict:
    """use_cache=False where the forward takes it (no key/value cache is built while measuring)."""
    import inspect
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return {}
    return {"use_cache": False} if "use_cache" in params else {}


def _first_tensor(out):
    return fr.first_tensor(out)


def position_mask(mask: torch.Tensor, positions) -> torch.Tensor:
    """Restrict a (B, T) validity mask to chosen positions, counted among each input's VALID positions:
    a list of indices (negative from the end: [0] the first token, [-1] the last) or a relative window 'r0.4:0.6'
    (the middle fifth of each input, whatever its length). None keeps every valid position."""
    if positions is None:
        return mask
    out = torch.zeros_like(mask)
    rel = None
    if isinstance(positions, str):
        m = re.fullmatch(r"r\s*([0-9.]+)\s*:\s*([0-9.]+)", positions.strip())
        if not m or not 0 <= float(m.group(1)) < float(m.group(2)) <= 1:
            raise ValueError("positions is a list of token indices or a relative window 'rA:B' with 0 <= A < B <= 1")
        rel = (float(m.group(1)), float(m.group(2)))
    elif not all(isinstance(p, (int, np.integer)) for p in positions):
        raise ValueError("positions is a list of token indices or a relative window 'rA:B'")
    for b in range(mask.shape[0]):
        idx = torch.nonzero(mask[b]).flatten()
        k = len(idx)
        if not k:
            continue
        if rel:
            lo = int(np.floor(rel[0] * k))
            hi = max(lo + 1, int(np.ceil(rel[1] * k)))
            sel = idx[lo:hi]
        else:
            sel = idx[[int(p) for p in positions if -k <= int(p) < k]]
        out[b, sel] = True
    return out


def _reduce(t: torch.Tensor, mask: torch.Tensor | None, how: str) -> torch.Tensor:
    """Collapse positions: t is (B, units) (no positions) or (B, T, units). how: mean | max | first | last over the
    valid positions (mask), or none (keep (B, T, units)). Unknown values are refused, never silently averaged."""
    if how not in REDUCES:
        raise ValueError(f"reduce must be one of {REDUCES}; got {how!r}")
    t = t.detach().float()
    if t.dim() == 4:                         # conv feature maps (B, C, H, W): units are channels
        t = t.flatten(2).transpose(1, 2)
    if t.dim() == 2:
        return t
    if t.dim() != 3:
        return t.reshape(t.shape[0], -1)
    if how == "none":
        return t
    m = mask.to(t.device).bool() if (mask is not None and mask.shape[:2] == t.shape[:2]) else \
        torch.ones(t.shape[:2], dtype=torch.bool, device=t.device)
    if how == "max":
        out = t.masked_fill(~m[..., None], float("-inf")).amax(1)
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    if how in ("first", "last"):
        pos = torch.arange(t.shape[1], device=t.device).expand_as(m)
        idx = torch.where(m, pos, torch.full_like(pos, t.shape[1] if how == "first" else -1))
        idx = (idx.amin(1) if how == "first" else idx.amax(1)).clamp(0, t.shape[1] - 1)
        return t[torch.arange(t.shape[0], device=t.device), idx]
    mf = m.unsqueeze(-1).float()
    return (t * mf).sum(1) / mf.sum(1).clamp(min=1)


def _channels_first(mod, name: str, t: torch.Tensor) -> bool:
    """1-D convolution outputs are (batch, channels, time): the units are channels."""
    if t.dim() != 3:
        return False
    oc = (getattr(mod, "out_channels", None) or getattr(mod, "out_conv_dim", None) or getattr(mod, "num_channels", None)
          or getattr(mod, "num_features", None))
    if oc is None:                         # a wrapper (e.g. a conv block): use its last conv/norm child's channels
        for child in reversed(list(mod.modules())):
            oc = getattr(child, "out_channels", None) or getattr(child, "num_features", None)
            if oc is not None:
                break
    if oc is not None:
        return t.shape[1] == oc and t.shape[2] != oc
    return "conv" in name.lower() and t.shape[1] < t.shape[2]


def _positions(t: torch.Tensor, mod, name: str, n: int, mask: torch.Tensor | None) -> torch.Tensor:
    """A module output -> (n, T, units) or (n, units): packed token rows (unpadded layers that drop padding) are
    scattered back to their positions with the batch mask, sequence-first outputs are transposed, conv maps put
    channels last."""
    T = mask.shape[1] if mask is not None else None
    nnz = int(mask.sum()) if mask is not None else None
    if t.dim() >= 1 and t.shape[0] != n:
        lay = fr.detect_layout(t, n, T, nnz)
        if lay in ("packed", "seq_first"):
            return fr.to_positions(t, lay, mask, n)
        raise ValueError(f"output shape {tuple(t.shape)} does not have {n} input rows")
    if _channels_first(mod, name, t):
        return t.transpose(1, 2)
    return t


def _silencer(target, module: str, units, mode: str = "zero"):
    """A forward hook that silences `units` (or 'all') of a module's output by zeroing or mean-replacing them."""
    sel = None if units == "all" else torch.as_tensor(units, dtype=torch.long)

    def edit(_m, _i, out):
        t = _first_tensor(out)
        if t is None:
            return out
        unit_dim = 1 if (t.dim() == 4 or _channels_first(target, module, t)) else t.dim() - 1
        fill = t.mean(dim=tuple(d for d in range(t.dim()) if d != unit_dim), keepdim=True).expand_as(t) \
            if mode == "mean" else torch.zeros_like(t)
        if sel is None:
            new = fill.clone()
        else:
            new = t.clone()
            ix = [slice(None)] * t.dim()
            ix[unit_dim] = sel.to(t.device)
            new[tuple(ix)] = fill[tuple(ix)]
        return fr.replace_first_tensor(out, new)
    return edit


def _projector(target, module: str, directions):
    """A forward hook that removes a subspace (rows of `directions`, in the unit space) from a module's output."""
    V = torch.as_tensor(np.asarray(directions), dtype=torch.float32)
    Q, _ = torch.linalg.qr(V.T)                      # orthonormal basis (units x k)

    def edit(_m, _i, out):
        t = _first_tensor(out)
        if t is None:
            return out
        cf = t.dim() == 4 or _channels_first(target, module, t)
        x = t.movedim(1, -1) if cf else t
        q = Q.to(x.device, x.dtype)
        x = x - (x @ q) @ q.T
        new = x.movedim(-1, 1) if cf else x
        return fr.replace_first_tensor(out, new)
    return edit


def _pad_stack(chunks: list[np.ndarray], masks: list[np.ndarray]):
    """Concatenate per-batch (b, T_i, u) arrays into (n, T_max, u) plus the (n, T_max) validity mask."""
    T = max(c.shape[1] for c in chunks)
    out = np.zeros((sum(len(c) for c in chunks), T) + chunks[0].shape[2:], dtype=np.float32)
    mk = np.zeros((len(out), T), dtype=bool)
    i = 0
    for c, m in zip(chunks, masks):
        out[i:i + len(c), :c.shape[1]] = c
        mk[i:i + len(c), :c.shape[1]] = m
        i += len(c)
    return out, mk


def probe(handle: str, inputs, modules: list[str], reduce: str = "mean", batch_size: int = 16,
          max_length: int = 512, save_name: str | None = None, silence: dict | None = None,
          units: list[int] | None = None, positions=None) -> dict:
    """Run inputs through the model and record the activations of each named module. reduce: 'mean', 'max', 'first'
    or 'last' over the VALID positions (the tokenizer's attention mask, or a machine's own ctx['mask']), giving one row
    per input and one column per unit; or 'none', keeping every position: (n, T, units) plus the (n, T) validity mask
    saved as '<module>__mask'. Unknown reduce values are refused. units: keep only these units (saves memory with
    'none'). positions: measure only at chosen positions among each input's valid ones -- token indices ([0], [-1])
    or a relative window 'rA:B' (e.g. 'r0.45:0.55', the middle of every input); the reduce applies within them and
    with 'none' the saved mask marks them. Packed token outputs (unpadded layers) are scattered back to their positions. Saves the arrays to an
    .npz file and returns its path with per-module shapes and the highest-variance units. Each boundary must execute
    exactly once per batch and keep the input rows (or the packed valid tokens); wrap shared/recurrent modules in an
    explicit selecting or combining boundary before probing them."""
    if reduce not in REDUCES:
        raise ValueError(f"reduce must be one of {REDUCES}; got {reduce!r}")
    rec = MODELS[handle]
    model = rec["model"]
    xs, kind, sr = _resolve_inputs(inputs)
    modules = list(dict.fromkeys(modules))
    if not modules or not len(xs):
        raise ValueError("probe requires nonempty inputs and modules")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    named = dict(model.named_modules())
    missing = [m for m in modules if m not in named]
    if missing:
        raise KeyError(f"no such modules: {missing[:5]} (use list_modules)")
    sel = torch.as_tensor(units, dtype=torch.long) if units else None
    store = {m: [] for m in modules}
    mstore = {m: [] for m in modules}
    cur = {"mask": None, "captures": {}}
    machine = rec.get("kind") == "machine"

    lazy = bool(rec.get("lazy"))

    def hook(name):
        def fn(mod, args, kwargs, out):
            capture = cur["captures"][name]
            capture["calls"] += 1
            if capture["calls"] != 1:
                return
            # Do not raise into model.forward: a model can catch hook exceptions
            # and retry, leaving an apparently valid first capture behind.
            try:
                t = _first_tensor(out)
                if t is None:
                    raise ValueError("output contains no tensor")
                if t.dim() == 0:
                    raise ValueError("output is a scalar")
                mask = cur["mask"]
                if machine:                                  # the machine's own mask, as it was when this part ran
                    ctx = kwargs.get("ctx") if isinstance(kwargs.get("ctx"), dict) else None
                    mk = ctx.get("mask") if ctx else None
                    mask = mk.detach().bool().cpu() if isinstance(mk, torch.Tensor) else None
                t = _positions(t.detach(), mod, name, cur["n"], mask.to(t.device) if mask is not None else None)
                if sel is not None:
                    t = t.index_select(-1, sel.to(t.device)) if t.dim() != 4 else t.index_select(1, sel.to(t.device))
                if positions is not None and t.dim() == 3:
                    base = mask if (mask is not None and mask.shape[:2] == t.shape[:2]) else \
                        torch.ones(t.shape[:2], dtype=torch.bool)
                    mask = position_mask(base.cpu().bool(), positions)
                v = _reduce(t, mask, reduce).cpu()
                capture["value"] = v
                capture["mask"] = (mask.cpu() if (mask is not None and v.dim() == 3 and mask.shape[1] == v.shape[1])
                                   else torch.ones(v.shape[:2], dtype=torch.bool) if v.dim() == 3 else None)
            except Exception as e:
                capture["error"] = f"{type(e).__name__}: {e}"
            if lazy and all(c["calls"] for c in cur["captures"].values()):
                # a lazy donor loads modules as they run: nothing after the deepest probed module is loaded
                raise fr.Stop()
        return fn

    hs = []
    if silence and silence.get("directions") is not None:   # {"module", "directions": (k x units) array}: project out
        hs.append(named[silence["module"]].register_forward_hook(
            _projector(named[silence["module"]], silence["module"], silence["directions"])))
    elif silence:                                 # {"module": name, "units": [...] | "all", "mode": "zero"|"mean"}
        hs.append(named[silence["module"]].register_forward_hook(
            _silencer(named[silence["module"]], silence["module"], silence["units"], silence.get("mode", "zero"))))
    hs += [named[m].register_forward_hook(hook(m), with_kwargs=True) for m in modules]
    total = 0
    try:
        with torch.no_grad():
            for i in range(0, len(xs), batch_size):
                b = _batch(rec, xs[i:i + batch_size], kind, sr, max_length)
                cur["mask"] = fr.batch_mask(b) if isinstance(b, dict) else None
                cur["n"] = min(batch_size, len(xs) - i)
                cur["captures"] = {m: {"calls": 0} for m in modules}
                try:
                    _call(model, b)
                except fr.Stop:
                    pass
                for m, capture in cur["captures"].items():
                    error = capture.get("error")
                    if capture["calls"] != 1:
                        error = (f"executed {capture['calls']} times; expected exactly once. "
                                 "Probe an explicit selecting or combining boundary")
                    if error:
                        raise ValueError(f"probe module {m!r}, batch [{i}:{i + cur['n']}]: {error}")
                for m, capture in cur["captures"].items():
                    store[m].append(capture["value"])
                    mstore[m].append(capture["mask"])
                    if reduce == "none":
                        total += capture["value"].numel() * 4
                        if total > _NONE_LIMIT_BYTES:
                            raise MemoryError(f"reduce='none' would keep more than {_NONE_LIMIT_BYTES / 2**30:.0f} GB "
                                              "of positions; probe fewer inputs or pass units")
    finally:
        for h in hs:
            h.remove()
    arrays, masks = {}, {}
    for m, v in store.items():
        if reduce == "none" and v and v[0].dim() == 3:
            arrays[m], masks[m] = _pad_stack([a.numpy() for a in v], [k.numpy() for k in mstore[m]])
        else:
            arrays[m] = torch.cat(v).numpy()
    path = _out_dir() / f"{_out_name(save_name, 'probe')}.npz"
    payload = {m.replace(".", "__"): a for m, a in arrays.items()}
    payload.update({m.replace(".", "__") + "__mask": k for m, k in masks.items()})
    np.savez_compressed(path, **payload)
    rep = {"file": str(path), "n_inputs": len(xs), "reduce": reduce, "modules": {}}
    for m, a in arrays.items():
        flat = a[masks[m]] if m in masks else a.reshape(len(a), -1) if a.ndim > 2 else a
        var = flat.var(0)
        top = np.argsort(-var)[:10]
        rep["modules"][m] = {"shape": list(a.shape), "mean_abs": float(np.abs(flat).mean()),
                             "top_variance_units": [[int(u), round(float(var[u]), 5)] for u in top]}
        if m in masks:
            rep["modules"][m]["mask_key"] = m.replace(".", "__") + "__mask"
    return rep


def tuning(handle: str, stimuli: str, module: str, top_k: int = 20, reduce: str = "mean", positions=None) -> dict:
    """What does each unit of `module` respond to along the stimulus parameter? Returns the most selective units
    with their preferred value and eta^2 (share of the unit's variance across trials explained by the parameter,
    0..1), plus each unit's correlation with the parameter. positions: only at chosen positions (see probe). Full
    tuning curves are saved to a file."""
    if stimuli not in STIMULI:
        raise KeyError("unknown stimuli id; call make_stimuli first")
    if reduce == "none":
        raise ValueError("tuning compares one row per input: use reduce mean, max, first or last")
    params = np.asarray(STIMULI[stimuli]["params"], dtype=float)
    rep = probe(handle, stimuli, [module], reduce=reduce, positions=positions)
    a = np.load(rep["file"])[module.replace(".", "__")]
    vals = np.unique(params)
    curves = np.stack([a[params == v].mean(0) for v in vals])            # values x units
    grand = a.mean(0)
    between = sum((params == v).sum() * (curves[i] - grand) ** 2 for i, v in enumerate(vals))
    total = ((a - grand) ** 2).sum(0) + 1e-12
    sel = between / total            # eta^2: share of the unit's trial-to-trial variance explained by the parameter
    pref = vals[curves.argmax(0)]
    corr = np.array([np.corrcoef(params, a[:, u])[0, 1] if a[:, u].std() > 0 else 0.0 for u in range(a.shape[1])])
    order = np.argsort(-sel)[:top_k]
    path = _out_dir() / f"tuning_{uuid.uuid4().hex[:6]}.npz"
    np.savez_compressed(path, values=vals, curves=curves, selectivity=sel, preferred=pref, correlation=corr)
    return {"file": str(path), "module": module, "values": vals.tolist(), "units": a.shape[1],
            "most_selective": [{"unit": int(u), "preferred": float(pref[u]), "eta2": round(float(sel[u]), 3),
                                "corr_with_param": round(float(corr[u]), 3)} for u in order],
            "fraction_tuned": round(float(np.mean(sel > 0.5)), 3),
            "note": "eta2 = fraction of the unit's variance across trials explained by the parameter (0..1)"}


def ablate(handle: str, module: str, units: list[int] | str, inputs, mode: str = "zero", batch_size: int = 16,
           max_length: int = 512) -> dict:
    """Causal test: silence `units` of `module` (or 'all') by zeroing or replacing with their mean, and measure how
    much the model's final output changes on `inputs`. Returns relative change, and KL divergence when the output
    is logits over classes/tokens."""
    if mode not in ("zero", "mean"):
        raise ValueError("mode must be 'zero' or 'mean'")
    rec = MODELS[handle]
    model = rec["model"]
    xs, kind, sr = _resolve_inputs(inputs)
    target = dict(model.named_modules())[module]
    base, abl, logits = [], [], False
    with torch.no_grad():
        for i in range(0, len(xs), batch_size):
            b = _batch(rec, xs[i:i + batch_size], kind, sr, max_length)
            o = _call(model, b)
            logits = _is_logits(o)
            base.append(_first_tensor(o).float().cpu())
            h = target.register_forward_hook(_silencer(target, module, units, mode))
            try:
                abl.append(_first_tensor(_call(model, b)).float().cpu())
            finally:
                h.remove()
    rel = float(np.mean([(a - b).abs().mean().item() / (b.abs().mean().item() + 1e-8) for a, b in zip(abl, base)]))
    out = {"module": module, "units": units if units == "all" else len(units), "mode": mode,
           "relative_output_change": round(rel, 5)}
    if logits and base[0].shape[-1] > 1:                # only a classifier / LM head's output is a distribution
        kl = [torch.nn.functional.kl_div(a.log_softmax(-1), b.log_softmax(-1), log_target=True, reduction="batchmean").item()
              for a, b in zip(abl, base)]
        out["kl"] = round(float(np.mean(kl)), 5)
    return out


def _is_logits(out) -> bool:
    """True when a model's output carries logits (a classifier or LM head), so a softmax KL means something."""
    return hasattr(out, "logits") or (isinstance(out, dict) and "logits" in out)


# ---------------------------------------------------------------- the one readout protocol
ALPHAS = np.logspace(-2, 4, 13)


def target_scale(y: np.ndarray, transform: str = "auto") -> tuple[np.ndarray, str]:
    """Apply a target transform: 'identity', 'log', or 'auto' = log iff every value is positive and they span more
    than 20x (one rule for every readout)."""
    y = np.asarray(y, dtype=float)
    if transform not in ("auto", "identity", "log"):
        raise ValueError("target_transform must be 'auto', 'identity' or 'log'")
    if transform == "auto":
        transform = "log" if (np.all(y > 0) and y.max() / max(y.min(), 1e-12) > 20) else "identity"
    if transform == "log":
        if np.any(y <= 0):
            raise ValueError("a log target transform needs positive values")
        return np.log(y), "log"
    return y, "identity"


def _ridge_paths(Xtr, Ytr, Xte, alphas):
    """Ridge predictions on Xte for every alpha at once (SVD of the standardized training rows)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    UtY = U.T @ (Ytr - ym)
    BV = B @ Vt.T
    return [BV @ ((s / (s ** 2 + a))[:, None] * UtY) + ym for a in alphas]


def _fold_splits(n: int, groups, n_splits: int, seed: int):
    from sklearn.model_selection import GroupKFold, KFold
    if groups is not None:
        g = np.asarray([str(x) for x in groups])
        k = min(n_splits, len(np.unique(g)))
        if k < 2:
            raise ValueError("grouped folds need at least two distinct groups")
        return list(GroupKFold(k).split(np.zeros(n), groups=g)), "group"
    return list(KFold(min(n_splits, n), shuffle=True, random_state=seed).split(np.zeros(n))), "row"


def ridge_predict(Xtr, ytr, Xte, groups_tr=None, alphas=None, seed: int = 0) -> tuple[np.ndarray, float]:
    """Closed-form ridge predictions for Xte (regression targets, 1-D or 2-D), its strength chosen by an inner
    3-fold split of the training rows that holds out whole groups when groups_tr is given (R^2 on held-out rows).
    Standardization is refit inside every split. Returns (predictions, chosen alpha)."""
    alphas = np.asarray(alphas if alphas is not None else ALPHAS, dtype=float)
    Xtr, Xte = np.asarray(Xtr, dtype=np.float64), np.asarray(Xte, dtype=np.float64)
    Y = np.asarray(ytr, dtype=np.float64)
    Y = Y[:, None] if Y.ndim == 1 else Y
    inner, _ = _fold_splits(len(Xtr), groups_tr, 3, seed + 1)
    sc = np.zeros(len(alphas))
    for itr, ite in inner:
        t = Y[ite]
        ss = ((t - t.mean(0)) ** 2).sum()
        for i, P in enumerate(_ridge_paths(Xtr[itr], Y[itr], Xtr[ite], alphas)):
            sc[i] += 1 - ((t - P) ** 2).sum() / ss if ss > 0 else 0.0
    a = float(alphas[int(np.argmax(sc))])
    P = _ridge_paths(Xtr, Y, Xte, [a])[0]
    return (P[:, 0] if np.asarray(ytr).ndim == 1 else P), a


def decode_score(x, y, kind: str = "regression", groups=None, target_transform: str = "auto", n_splits: int = 5,
                 seed: int = 0, alphas=None, metric=None) -> dict:
    """How well y can be read out of x by closed-form ridge, held out. Outer folds hold out whole GROUPS when groups
    are given (GroupKFold), else rows (shuffled KFold, seeded). The ridge strength is chosen INSIDE each outer
    training split by an inner split that also holds out groups; standardization is refit on every training split.
    Regression: R^2 of the transformed target (target_transform: auto | identity | log, see target_scale).
    Classification: accuracy of one-vs-rest ridge scores, or metric(y_true, y_pred). Returns {"score" (mean over outer
    folds), "fold_scores", "oof_score" (pooled out-of-fold), "predictions", "protocol"}."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        x = x.reshape(len(x), -1)
    alphas = np.asarray(alphas if alphas is not None else ALPHAS, dtype=float)
    if kind == "classification":
        yv = np.asarray(y)
        classes, yi = np.unique(yv, return_inverse=True)
        Y = np.eye(len(classes))[yi]
        transform = "none"
        def score(t, p):
            return float(metric(t, p)) if metric else float(np.mean(t == p))
        to_label = lambda P: P.argmax(1)
        truth = yi
    else:
        yv, transform = target_scale(np.asarray(y, dtype=float), target_transform)
        Y = yv[:, None]
        def score(t, p):
            if metric:
                return float(metric(t, p))
            ss = ((t - t.mean()) ** 2).sum()
            if ss <= 0:
                raise ValueError("R^2 needs varying targets in every held-out fold")
            return float(1 - ((t - p) ** 2).sum() / ss)
        to_label = lambda P: P[:, 0]
        truth = yv
    if len(x) != len(Y):
        raise ValueError(f"{len(x)} rows for {len(Y)} targets")
    splits, unit = _fold_splits(len(x), groups, n_splits, seed)
    gl = np.asarray([str(v) for v in groups]) if groups is not None else None
    pred = np.zeros(len(x)) if kind != "classification" else np.zeros(len(x), dtype=int)
    folds, chosen = [], []
    for tr, te in splits:
        inner, _ = _fold_splits(len(tr), gl[tr] if gl is not None else None, 3, seed + 1)
        inner_scores = np.zeros(len(alphas))
        for itr, ite in inner:
            P = _ridge_paths(x[tr][itr], Y[tr][itr], x[tr][ite], alphas)
            inner_scores += [score(truth[tr][ite], to_label(p)) if kind == "classification" or
                             np.ptp(truth[tr][ite]) > 0 else 0.0 for p in P]
        a = alphas[int(np.argmax(inner_scores))]
        chosen.append(float(a))
        p = to_label(_ridge_paths(x[tr], Y[tr], x[te], [a])[0])
        pred[te] = p
        folds.append(score(truth[te], p))
    return {"score": float(np.mean(folds)), "fold_scores": [round(f, 5) for f in folds],
            "oof_score": score(truth, pred), "predictions": pred,
            "protocol": {"outer_folds": len(splits), "held_out_unit": unit, "inner_selection": "grouped" if gl is not None
                         else "row", "alpha_grid": [float(a) for a in alphas], "alphas_chosen": chosen,
                         "target_transform": transform, "standardize": "refit on every training split",
                         "metric": (getattr(metric, "__name__", "custom") if metric else
                                    "accuracy" if kind == "classification" else "r2")}}


# ---------------------------------------------------------------- pieces and heads
def _resolve_head_names(model, heads, span: tuple[int, int] | None = None, out_proj: str = "") -> dict:
    """['L.h', ...] -> {out_proj path: {"n_heads", "head_dim", "keep"}}; every attention layer inside the span keeps
    only its listed heads (none listed: all zeroed)."""
    from . import extract
    stack = extract.main_stack(model)
    wanted: dict[int, list[int]] = {}
    for hname in heads:
        L, _, h = str(hname).partition(".")
        if not (L.isdigit() and h.isdigit()):
            raise ValueError(f"heads are named 'layer.index' (e.g. '9.1'); got {hname!r}")
        wanted.setdefault(int(L), []).append(int(h))
    layers = sorted(set(wanted) | (set(range(span[0], span[1] + 1)) if span else set()))
    out = {}
    for L in layers:
        path = extract.out_proj_of(model, f"{stack}.{L}", out_proj if out_proj and len(layers) == 1 else "")
        nh, dh = extract.head_shape(model, path)
        bad = [h for h in wanted.get(L, []) if not 0 <= h < nh]
        if bad:
            raise ValueError(f"layer {L} has {nh} heads; no head {bad}")
        out[path] = {"n_heads": nh, "head_dim": dh, "keep": sorted(set(wanted.get(L, [])))}
    return out


def _load_stream(path: str):
    p = _confine(path, "read")
    z = np.load(p, allow_pickle=False)
    if hasattr(z, "files"):
        key = next((k for k in ("x", "stream", "inject") if k in z.files), z.files[0])
        x = z[key]
        mask = z["mask"] if "mask" in z.files else None
    else:
        x, mask = z, None
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    if x.dim() == 2:
        x = x[:, None, :]
    if x.dim() != 3:
        raise ValueError(f"an injected stream must be (n, T, D); got {tuple(x.shape)}")
    m = torch.as_tensor(np.asarray(mask)).bool() if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool)
    if tuple(m.shape) != tuple(x.shape[:2]):
        raise ValueError(f"mask {tuple(m.shape)} does not match the stream {tuple(x.shape[:2])}")
    return x, m


def run_piece(handle: str, start: str, end: str, inputs=None, inject: str = "", heads: list[str] | None = None,
              capture: list[str] = ("out",), batch_size: int = 16, max_length: int = 512, save_name: str | None = None,
              out_proj: str = "", neurons: dict | None = None) -> dict:
    """Run ONLY a piece of a donor: from module `start` to module `end`.
    - inject '' : the donor runs natively on `inputs` (stimuli id, list or .npy) up to `end` (start scopes heads/'in').
    - inject = .npy (n, T, D) or .npz ('x' or the first array, optional 'mask' (n, T)): that stream enters `start` in
      the donor's residual space (e.g. a junction's output); the donor is entered through its own forward with a dummy
      of the same shape and mask, so masks and rotary/ALiBi/absolute positions are its own; stack layers before start
      are skipped. The piece must be closed (everything `end` computes flows through `start`): checked, refused if not.
    heads: ['L.h', ...] keeps only those heads in every attention layer from start to end (others zeroed at the input
    of their output projection; a layer with none listed runs no heads). capture: any of 'out' (end's output per
    position), 'in' (the stream entering start), 'per_head' (each head's own output z (n, T, H, d_head) at the output
    projections of the span's layers), 'attn' (attention probabilities, eager attention). neurons: {down-projection
    module: [units]} runs only those MLP neurons (others zeroed at the down projection's input). Saves arrays (with
    masks) to an .npz; returns their shapes and summaries."""
    from . import extract
    rec = MODELS[handle]
    model = rec["model"]
    if rec.get("kind") in ("machine", "state_dict"):
        raise ValueError("run_piece runs a donor model (Hugging Face); for a machine, probe its parts")
    capture = list(dict.fromkeys(capture or ["out"]))
    bad = [c for c in capture if c not in ("out", "in", "per_head", "attn")]
    if bad:
        raise ValueError(f"capture must be among out, in, per_head, attn; got {bad}")
    named = dict(model.named_modules())
    for m in (start, end):
        if m and m not in named:
            raise KeyError(f"no module {m!r} (use list_modules)")
    span = extract.span_layers(model, start, end)
    hmap = _resolve_head_names(model, heads, span, out_proj) if heads else None
    if neurons:                                       # MLP neurons kept at the down projection's input
        hmap = {**(hmap or {}), **extract.keep_masks(model, start, end, None, neurons)[0]}
    if "per_head" in capture and hmap is None:
        hmap = {p: {**v, "keep": list(range(v["n_heads"]))}
                for p, v in _resolve_head_names(model, [], span or (0, -1), out_proj).items()}
    chunks: dict[str, list] = {}
    if inject:
        if not start:
            raise ValueError("an injected stream enters at `start`: name the module")
        x, mask = _load_stream(inject)
        spec = extract.inject_plan(rec, start, end, x[:min(len(x), 2)], mask[:min(len(x), 2)])
        for i in range(0, len(x), batch_size):
            with torch.no_grad():
                r = fr.run(model, spec, x=x[i:i + batch_size], mask=mask[i:i + batch_size], capture=capture,
                           heads=hmap)
            _collect(chunks, r, capture)
        mode = "inject"
    else:
        if inputs is None:
            raise ValueError("give inputs (or inject a stream)")
        xs, kind, sr = _resolve_inputs(inputs)
        spec = {"start": start, "end": end}
        for i in range(0, len(xs), batch_size):
            b = fr.to_model(_batch(rec, xs[i:i + batch_size], kind, sr, max_length), model)
            with torch.no_grad():
                r = fr.run(model, spec, batch=b, capture=capture, heads=hmap, extra=_call_extra(model))
            _collect(chunks, r, capture)
        mode = "native"
    payload, shapes = _assemble(chunks)
    path = _out_dir() / f"{_out_name(save_name, 'piece')}.npz"
    np.savez_compressed(path, **payload)
    rep = {"file": str(path), "mode": mode, "start": start, "end": end, "arrays": shapes,
           "kept": {p: v["keep"] for p, v in (hmap or {}).items()} if (heads or neurons) else None}
    if mode == "inject":
        rep["entry"] = spec["entry"]["kind"]
        rep["stubbed_layers"] = int(spec["stack"]["start_index"]) if spec.get("stack", {}).get("stub") else 0
    if "out" in payload:
        o, m = payload["out"], payload.get("out__mask")
        flat = o[m] if m is not None else o
        rep["out_mean_abs"] = float(np.abs(flat).mean())
    if "attn" in capture and not any(k.startswith("attn__") for k in payload):
        rep["attn_note"] = "no module returned attention probabilities (this attention implementation does not expose them)"
    return rep


def _collect(chunks: dict, r: dict, capture) -> None:
    m = r.get("mask")
    if "out" in capture:
        chunks.setdefault("out", []).append((r["out"].float().cpu().numpy(), None if m is None else m.cpu().numpy()))
    if "in" in capture and r.get("in") is not None:
        chunks.setdefault("in", []).append((r["in"].float().cpu().numpy(), None if m is None else m.cpu().numpy()))
    for path, z in (r.get("per_head") or {}).items():
        chunks.setdefault("per_head__" + path, []).append((z.float().cpu().numpy(), None if m is None else m.cpu().numpy()))
    for path, a in (r.get("attn") or {}).items():
        chunks.setdefault("attn__" + path, []).append((a.float().cpu().numpy(), None))


def _assemble(chunks: dict):
    payload, shapes = {}, {}
    for key, parts in chunks.items():
        arrs = [a for a, _ in parts]
        k = key.replace(".", "__")
        if key.startswith("attn__"):
            T = max(a.shape[-1] for a in arrs)
            Tq = max(a.shape[-2] for a in arrs)
            out = np.zeros((sum(len(a) for a in arrs), arrs[0].shape[1], Tq, T), dtype=np.float32)
            i = 0
            for a in arrs:
                out[i:i + len(a), :, :a.shape[2], :a.shape[3]] = a
                i += len(a)
            payload[k] = out
        elif arrs[0].ndim >= 3:
            masks = [m if m is not None else np.ones(a.shape[:2], dtype=bool) for a, m in parts]
            T = max(a.shape[1] for a in arrs)
            out = np.zeros((sum(len(a) for a in arrs), T) + arrs[0].shape[2:], dtype=np.float32)
            mk = np.zeros((len(out), T), dtype=bool)
            i = 0
            for a, m in zip(arrs, masks):
                out[i:i + len(a), :a.shape[1]] = a
                mk[i:i + len(a), :a.shape[1]] = m
                i += len(a)
            payload[k], payload[k + "__mask"] = out, mk
        else:
            payload[k] = np.concatenate(arrs)
        shapes[k] = list(payload[k].shape)
    return payload, shapes


def _attention_stats(A: np.ndarray, mask: np.ndarray, ids: np.ndarray | None) -> dict:
    """What one head's attention does, from its probabilities A (n, Tq, Tk) over valid queries/keys: mean entropy,
    the mass at each relative offset -8..+8 (key - query), on the first token, on earlier occurrences of the same
    token (content match) and on the token AFTER an earlier occurrence of the current token (induction)."""
    n, Tq, Tk = A.shape
    offs = {o: [] for o in range(-8, 9)}
    ent, first, same, induct = [], [], [], []
    for b in range(n):
        L = int(mask[b].sum()) if mask is not None else Tk
        a = A[b, :L, :L]
        p = np.clip(a, 1e-12, 1)
        ent.append(float(-(p * np.log(p)).sum(-1).mean()))
        first.append(float(a[:, 0].mean()))
        for o in offs:
            d = np.diagonal(a, offset=o)
            if len(d):
                offs[o].append(float(d.mean()))
        if ids is not None:
            t = ids[b, :L]
            eq = (t[:, None] == t[None, :]) & (np.arange(L)[None, :] < np.arange(L)[:, None])
            same.append(float((a * eq).sum(-1).mean()))
            nxt = np.zeros_like(eq)
            nxt[:, 1:] = eq[:, :-1]
            induct.append(float((a * nxt).sum(-1).mean()))
    prof = {str(o): round(float(np.mean(v)), 4) for o, v in offs.items() if v}
    peak = max(prof, key=prof.get) if prof else None
    out = {"entropy": round(float(np.mean(ent)), 4), "first_token": round(float(np.mean(first)), 4),
           "offset_profile": prof, "peak_offset": int(peak) if peak is not None else None}
    if ids is not None:
        out.update(same_token_earlier=round(float(np.mean(same)), 4), induction=round(float(np.mean(induct)), 4))
    return out


def head_probe(handle: str, layer: int, heads: list[int] | None, stimuli: str, batch_size: int = 16,
               max_length: int = 512, out_proj: str = "", reduce: str = "mean") -> dict:
    """Each head of one attention layer, on a stimulus family: its own output z_h (read at the input of the layer's
    attention output projection, so it works for GPT-2/Llama-style fused outputs too) and its attention pattern.
    Per head: how well the stimulus parameter can be decoded from the head's pooled output (decode_score, with the
    stimulus's groups and target transform), eta^2 of its output norm, the norm of its contribution to the residual
    stream, and its attention profile (entropy, mass by relative offset, first token, same token earlier, induction).
    Saves z (n, T, heads, d_head), attention (n, heads, T, T), the mask and token ids to an .npz."""
    from . import extract
    rec = MODELS[handle]
    model = rec["model"]
    if stimuli not in STIMULI:
        raise KeyError("unknown stimuli id; call make_stimuli first")
    stack = extract.main_stack(model)
    path = extract.out_proj_of(model, f"{stack}.{int(layer)}", out_proj)
    nh, dh = extract.head_shape(model, path)
    sel = list(range(nh)) if not heads else [int(h) for h in heads]
    if any(not 0 <= h < nh for h in sel):
        raise ValueError(f"layer {layer} has {nh} heads")
    st = STIMULI[stimuli]
    xs, kind, sr = st["inputs"], st["input_kind"], st.get("sample_rate", 16000)
    hm = {path: {"n_heads": nh, "head_dim": dh, "keep": list(range(nh))}}
    attn_mod = extract.attention_module_of(model, path)
    Z, A, M, IDS = [], [], [], []
    for i in range(0, len(xs), batch_size):
        b = fr.to_model(_batch(rec, xs[i:i + batch_size], kind, sr, max_length), model)
        with torch.no_grad():
            r = fr.run(model, {"start": "", "end": attn_mod or path}, batch=b, capture=["per_head", "attn"], heads=hm,
                       extra=_call_extra(model))
        z = r["per_head"][path][:, :, sel].float().cpu().numpy()
        m = r["mask"].cpu().numpy() if r.get("mask") is not None else np.ones(z.shape[:2], dtype=bool)
        Z.append(z)
        M.append(m)
        att = next((v for k, v in r.get("attn", {}).items() if k == attn_mod or k.startswith(attn_mod + ".")), None)
        A.append(att[:, sel].float().cpu().numpy() if att is not None else None)
        IDS.append(b["input_ids"].cpu().numpy() if isinstance(b, dict) and "input_ids" in b else None)
    z, mask = _pad_stack([a.reshape(len(a), a.shape[1], -1) for a in Z], M)
    z = z.reshape(len(z), z.shape[1], len(sel), dh)
    have_attn = all(a is not None for a in A)
    payload = {"z": z, "mask": mask}
    if have_attn:
        T = z.shape[1]
        att = np.zeros((len(z), len(sel), T, T), dtype=np.float32)
        i = 0
        for a in A:
            att[i:i + len(a), :, :a.shape[2], :a.shape[3]] = a
            i += len(a)
        payload["attention"] = att
    ids = None
    if all(x is not None for x in IDS):
        T = z.shape[1]
        ids = np.full((len(z), T), -1, dtype=np.int64)
        i = 0
        for x in IDS:
            ids[i:i + len(x), :x.shape[1]] = x
            i += len(x)
        payload["input_ids"] = ids
    y = np.asarray(st["params"], dtype=float)
    groups = st.get("groups")
    W = extract.out_proj_weight(model, path)                      # (d_model, n_heads * d_head)
    rows = []
    for j, h in enumerate(sel):
        zt = torch.as_tensor(z[:, :, j])
        pooled = _reduce(zt, torch.as_tensor(mask), reduce).numpy()
        contrib = zt @ W[:, h * dh:(h + 1) * dh].T
        cn = contrib.norm(dim=-1).numpy()
        norm = (cn * mask).sum(1) / np.maximum(mask.sum(1), 1)
        row = {"head": f"{int(layer)}.{h}", "out_norm_mean": round(float(norm.mean()), 4)}
        vals = np.unique(y)
        if len(vals) > 1:
            grand = norm.mean()
            between = sum((y == v).sum() * (norm[y == v].mean() - grand) ** 2 for v in vals)
            row["eta2_out_norm"] = round(float(between / (((norm - grand) ** 2).sum() + 1e-12)), 4)
            try:
                row["decodability_r2"] = round(decode_score(pooled, y, "regression", groups,
                                                            st.get("target_transform", "auto"))["score"], 4)
            except ValueError as e:
                row["decodability_r2"] = f"n/a: {e}"
        if have_attn:
            row["attention"] = _attention_stats(payload["attention"][:, j], mask, ids)
        rows.append(row)
    path_out = _out_dir() / f"heads_{uuid.uuid4().hex[:6]}.npz"
    np.savez_compressed(path_out, **payload)
    rep = {"file": str(path_out), "layer": int(layer), "out_proj": path, "n_heads": nh, "head_dim": dh,
           "heads": rows, "reduce": reduce}
    if not have_attn:
        rep["attention_note"] = "this attention implementation does not return probabilities; z is still per head"
    return rep


def _site_layout(new: torch.Tensor, layout: str, mask, like: torch.Tensor) -> torch.Tensor:
    """Patched (B, T, D) positions -> the site's own layout (the inverse of fragment_runtime.to_positions)."""
    if layout == "pooled":
        return new[:, 0]
    if layout == "spatial":
        return new.transpose(1, 2).reshape(like.shape)
    return fr.from_positions(new, layout, mask)


def activation_patch(handle: str, module: str, source_inputs, target_inputs, heads: list[int] | None = None,
                     batch_size: int = 8, max_length: int = 512, out_proj: str = "") -> dict:
    """Causal tracing: run SOURCE and TARGET inputs (paired one to one), then run each target again with `module`'s
    output (or, with heads, only those heads' outputs at the input of the attention output projection inside
    `module`) replaced by the source's, position by position on the positions both inputs have. Reports, at the
    model's final output: how far the patch moves the target toward the source (recovery = 1 - |patched - source| /
    |target - source|, per pair; 1 = the patched site carries the whole difference), the relative change of the target
    output, KL for logits, and the effect by relative position; plus how different the site itself was between source
    and target."""
    from . import extract
    rec = MODELS[handle]
    model = rec["model"]
    xs_s, kind_s, sr_s = _resolve_inputs(source_inputs)
    xs_t, kind_t, sr_t = _resolve_inputs(target_inputs)
    if len(xs_s) != len(xs_t):
        raise ValueError(f"source and target are paired one to one: {len(xs_s)} vs {len(xs_t)} inputs")
    named = dict(model.named_modules())
    if module not in named:
        raise KeyError(f"no module {module!r}")
    site, nh, dh = module, None, None
    if heads:
        site = extract.out_proj_of(model, module, out_proj) if not extract.is_out_proj(model, module) else module
        nh, dh = extract.head_shape(model, site)
        if any(not 0 <= int(h) < nh for h in heads):
            raise ValueError(f"{site} has {nh} heads")
    extra = _call_extra(model)
    rec_rows, rel_rows, kl_rows, site_diff, prof = [], [], [], [], np.zeros(10)
    prof_n = np.zeros(10)
    positions = 0
    for i in range(0, len(xs_t), batch_size):
        bs = fr.to_model(_batch(rec, xs_s[i:i + batch_size], kind_s, sr_s, max_length), model)
        bt = fr.to_model(_batch(rec, xs_t[i:i + batch_size], kind_t, sr_t, max_length), model)
        ms, mt = fr.batch_mask(bs), fr.batch_mask(bt)
        grab = {}

        def keep_out(m, a, o, key):
            grab[key] = fr.first_tensor(o).detach()

        def keep_in(m, a, key):
            grab[key] = a[0].detach()
        with torch.no_grad():
            h = (named[site].register_forward_pre_hook(lambda m, a: keep_in(m, a, "s")) if heads else
                 named[site].register_forward_hook(lambda m, a, o: keep_out(m, a, o, "s")))
            try:
                out_s = fr.first_tensor(fr.call(model, bs, extra)).float()
            finally:
                h.remove()
            h = (named[site].register_forward_pre_hook(lambda m, a: keep_in(m, a, "t")) if heads else
                 named[site].register_forward_hook(lambda m, a, o: keep_out(m, a, o, "t")))
            try:
                raw_t = fr.call(model, bt, extra)
                patch_logits = _is_logits(raw_t)
                out_t = fr.first_tensor(raw_t).float()
            finally:
                h.remove()
            src, tgt = grab["s"], grab["t"]
            B = len(xs_t[i:i + batch_size])
            Ts = ms.shape[1] if ms is not None else None
            Tt = mt.shape[1] if mt is not None else None
            lay_s = fr.detect_layout(src, B, Ts, int(ms.sum()) if ms is not None else None)
            lay_t = fr.detect_layout(tgt, B, Tt, int(mt.sum()) if mt is not None else None)
            S = fr.to_positions(src, lay_s, ms, B)
            Tg = fr.to_positions(tgt, lay_t, mt, B)
            if S.dim() == 2:                              # pooled site: one "position"
                S, Tg = S[:, None], Tg[:, None]
            n_pos = min(S.shape[1], Tg.shape[1])
            both = torch.ones(B, n_pos, dtype=torch.bool, device=S.device)
            if ms is not None:
                both &= ms[:, :n_pos].to(S.device)
            if mt is not None:
                both &= mt[:, :n_pos].to(S.device)
            new = Tg.clone()
            if heads:
                keep = torch.zeros(nh, dtype=torch.bool, device=S.device)
                keep[[int(h) for h in heads]] = True
                cols = keep.repeat_interleave(dh)
                blk = new[:, :n_pos]
                blk[..., cols] = torch.where(both[..., None], S[:, :n_pos][..., cols], blk[..., cols])
            else:
                new[:, :n_pos] = torch.where(both[..., None], S[:, :n_pos].to(new.dtype), new[:, :n_pos])
            positions += int(both.sum())
            d = (S[:, :n_pos] - Tg[:, :n_pos]).float().norm(dim=-1)
            site_diff.append(float((d * both).sum() / both.sum().clamp(min=1)))
            back = _site_layout(new, lay_t, mt, tgt)
            h = (named[site].register_forward_pre_hook(lambda m, a: (back.to(a[0].dtype),) + tuple(a[1:])) if heads
                 else named[site].register_forward_hook(lambda m, a, o: fr.replace_first_tensor(o, back.to(
                     fr.first_tensor(o).dtype))))
            try:
                out_p = fr.first_tensor(fr.call(model, bt, extra)).float()
            finally:
                h.remove()
        L = min(out_s.shape[1], out_t.shape[1]) if out_t.dim() == 3 else None
        for b in range(B):
            if L is not None:
                vb = torch.ones(L, dtype=torch.bool, device=out_t.device)
                if ms is not None and ms.shape[1] >= L:
                    vb &= ms[b, :L].to(out_t.device)
                if mt is not None and mt.shape[1] >= L:
                    vb &= mt[b, :L].to(out_t.device)
                os_, ot, op = out_s[b, :L][vb], out_t[b, :L][vb], out_p[b, :L][vb]
                full_t = out_t[b][mt[b].to(out_t.device)] if mt is not None and mt.shape[1] == out_t.shape[1] else out_t[b]
                full_p = out_p[b][mt[b].to(out_t.device)] if mt is not None and mt.shape[1] == out_t.shape[1] else out_p[b]
                eff = (out_p[b] - out_t[b]).norm(dim=-1)
                valid = mt[b].to(out_t.device) if mt is not None and mt.shape[1] == out_t.shape[1] else \
                    torch.ones(out_t.shape[1], dtype=torch.bool, device=out_t.device)
                pos = torch.nonzero(valid).flatten()
                if len(pos):
                    bins = (torch.arange(len(pos)) * 10 // len(pos)).numpy()
                    e = eff[pos].cpu().numpy()
                    np.add.at(prof, bins, e)
                    np.add.at(prof_n, bins, 1)
            else:
                os_, ot, op = out_s[b:b + 1], out_t[b:b + 1], out_p[b:b + 1]
                full_t, full_p = ot, op
            base = float((ot - os_).norm())
            if base > 1e-12:
                rec_rows.append(1 - float((op - os_).norm()) / base)
            rel_rows.append(float((full_p - full_t).norm()) / (float(full_t.norm()) + 1e-12))
            if patch_logits and full_t.shape[-1] > 1:
                kl_rows.append(float(torch.nn.functional.kl_div(full_p.log_softmax(-1), full_t.log_softmax(-1),
                                                                log_target=True, reduction="batchmean")))
    return {"module": module, "site": site, "heads": [int(h) for h in heads] if heads else None,
            "pairs": len(xs_t), "positions_patched": positions,
            "recovery_mean": round(float(np.mean(rec_rows)), 4) if rec_rows else None,
            "recovery_per_pair": [round(r, 4) for r in rec_rows[:50]],
            "relative_output_change": round(float(np.mean(rel_rows)), 5),
            "kl": round(float(np.mean(kl_rows)), 5) if kl_rows else None,
            "effect_by_relative_position": [round(float(v), 5) for v in prof / np.maximum(prof_n, 1)],
            "site_source_target_distance": round(float(np.mean(site_diff)), 5),
            "note": "recovery is measured on the positions both outputs have; 1 = the site carries the whole "
                    "source-target difference at the output, 0 = none"}
