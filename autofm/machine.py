"""The machine (format 2): one model built from parts, by reasoning, without training.

A machine is a folder:
    blueprint.json   {"format": 2, "stream_width": W, "reader": "<part>", "blocks": ["<part>", ...], "head": "<part>",
                      "parts": {"<name>": {"origin": "borrowed|edited|written", "in_domain": true|false|null,
                                           "role": "...", "donor": {...}|null, "version": n, "history": [...],
                                           "derive": {"solver": "...", "args": {...}} (optional),
                                           "recipe_keys": [...] (optional: the keys its recipes write),
                                           "calibration": [...] (optional: integer calibration ids, below)}}}
    parts/<name>.py           class Part(torch.nn.Module): __init__(self, weights: dict[str, Tensor]); forward(...)
    parts/<name>.safetensors  the part's weights (optional); parts/<name>.* and parts/<name>/ hold its other files

The computation is a single SHARED STREAM of fixed width W:
    reader(raw, ctx)        -> stream: (batch, length, W) or (batch, W)       raw examples in, the stream out
    block(stream, ctx)      -> stream of the SAME width W (it may pool length away once, never add width)
    head(stream, ctx)       -> the prediction for ctx["task"]: (batch,) or (batch, C) or (batch, H)
Every block reads the stream and writes it back: a borrowed part enters through connectors written with WSP (into its
native input space, and from its output back into the stream). Width never grows, so a part cannot be bolted on
beside the others: it helps only by changing what flows to the parts after it and to the head. The head is part of
the machine and is written by the scientist (closed form, WSP, reasoning); the judge fits nothing.

ctx: {"raw": raw batch, "device", "mask": (batch, length) validity mask set by the reader, "task": task name or None,
"kind": "classification" | "regression" | None}. With task=None the machine returns the final stream (for probing).
Weights reach a part only through its constructor, so the judge can swap any part's weights for fakes.

DERIVED parts: a part whose weights (or some of them) are computed in closed form from the machine upstream of it
(a head solved per task, a connector's projection) declares the recipe in its blueprint entry ("derive"). The judge
re-derives such parts in EVERY arm from training rows: with real knowledge upstream, and with fakes upstream. So a
fake arm gets the same recipe re-run on the fake features, not a head tuned to the real ones, and the stored weights
are only a cache of what the recipe gives.

KNOWLEDGE, per tensor: a part's tensors are either RECIPE outputs (recipe_keys: re-derived in every arm, so their
stored values are caches and carry nothing a fake could replace), CALIBRATION ids, or KNOWLEDGE (everything else:
donor tensors, which the judge checks against the declared donor checkpoint and replaces with fakes).

CALIBRATION: a part whose junction needs samples of its donor's own input distribution (the "moments" junction:
donor_samples()) may store label-free integer ids for it (e.g. the donor's tokens of the donor's own kind of text) and
list their keys under "calibration". They must be integer tensors (ids, never fitted values), the part must declare a
junction recipe, and the head may not hold any. They are the same in every arm and never faked; donor_samples() turns
them into samples through the part's DONOR tensors, so a fake arm's samples come from its fake donor. new_tensors compares
tensor VALUES of knowledge tensors against another machine (the champion being beaten), matching renamed or moved
tensors by their hash, so re-saving, renaming or adding a recipe output to an inherited part creates no new knowledge.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import os
import stat
import struct
from pathlib import Path

import numpy as np
import torch

BLUEPRINT = "blueprint.json"
# tensors written by recipes carry these key prefixes (harness solvers); a part may also record the exact keys its
# recipes wrote in its blueprint entry ("recipe_keys", written by the solve tool)
RECIPE_PREFIXES = ("conn.", "junc.", "edit.", "W__", "b__")
# blueprint fields that change how the judge builds or judges a part (free text, versions and history do not)
IDENTITY_FIELDS = ("origin", "donor", "derive", "lane", "recipe_keys", "calibration", "in_domain")
_CHUNK = 64 << 20


PART_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,99}")


def blueprint(d: Path) -> dict:
    """The machine's blueprint. Part names must be plain identifiers: a name is joined into file paths
    (parts/<name>.py, .safetensors), so '/abs/x' or '../x' would load code and weights from outside the machine."""
    bp = json.loads((Path(d) / BLUEPRINT).read_text())
    names = list((bp.get("parts") or {}).keys()) + [bp.get("reader"), bp.get("head"), *(bp.get("blocks") or [])]
    bad = [n for n in names if n is not None and not (isinstance(n, str) and PART_NAME.fullmatch(n))]
    if bad:
        raise ValueError(f"part names must be identifiers (letters, digits, underscore): {bad[:5]}")
    return bp


# ------------------------------------------------------------------ tensors without loading them whole
_ST_DTYPE = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.float64: "F64",
             torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8",
             torch.bool: "BOOL"}
FLOAT_DTYPES = ("F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2")
INT_DTYPES = ("I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL")


def st_header(path: Path) -> tuple[dict, int]:
    """The header of a safetensors file ({key: {"dtype", "shape", "data_offsets"}}) and where its data starts,
    read without loading any tensor. Raises ValueError on a malformed file."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        n = struct.unpack("<Q", raw)[0]
        if n > 512 << 20:
            raise ValueError(f"{path}: safetensors header of {n} bytes")
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    size = Path(path).stat().st_size
    for k, v in hdr.items():
        a, b = v.get("data_offsets", (0, -1))
        if not (0 <= a <= b and 8 + n + b <= size):
            raise ValueError(f"{path}: tensor {k!r} lies outside the file")
    return hdr, 8 + n


def _digest(dtype: str, shape, chunks) -> str:
    h = hashlib.sha256(f"{dtype}|{list(shape)}|".encode())
    for c in chunks:
        h.update(c)
    return h.hexdigest()


_HASH_CACHE: dict = {}


def tensor_hashes(path: Path) -> dict[str, dict]:
    """{key: {"dtype", "shape", "sha"}} for every tensor of a safetensors file, hashed in 64 MB reads (memory stays
    flat whatever the file size). Cached per (path, size, mtime) for the process."""
    path = Path(path)
    st = path.stat()
    ck = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if ck in _HASH_CACHE:
        return _HASH_CACHE[ck]
    hdr, start = st_header(path)
    out = {}
    with open(path, "rb") as f:
        for k, v in hdr.items():
            a, b = v["data_offsets"]

            def chunks(a=a, b=b):
                f.seek(start + a)
                left = b - a
                while left > 0:
                    c = f.read(min(_CHUNK, left))
                    if not c:
                        raise ValueError(f"{path}: truncated tensor {k!r}")
                    left -= len(c)
                    yield c
            out[k] = {"dtype": v["dtype"], "shape": list(v["shape"]), "sha": _digest(v["dtype"], v["shape"], chunks())}
    if len(_HASH_CACHE) > 4096:
        _HASH_CACHE.clear()
    _HASH_CACHE[ck] = out
    return out


def tensor_hash(t: torch.Tensor) -> str:
    """The same hash as tensor_hashes() gives for this tensor stored in a safetensors file."""
    t = t.detach().cpu().contiguous()
    code = _ST_DTYPE.get(t.dtype, str(t.dtype))
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return _digest(code, list(t.shape), [raw])


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(_CHUNK), b""):
            h.update(c)
    return h.hexdigest()


def links(d: Path) -> list[str]:
    """Anything in a machine folder that is not a plain file or folder of its own: symlinks (followed by copies, so
    a link can smuggle a file from anywhere), hard links (a second name for someone else's file), special files, and
    paths whose real location leaves the folder. A machine with any of these is not judged."""
    d = Path(d)
    root = os.path.realpath(d)
    bad = []
    if os.path.islink(d):
        return [f"{d} is a symlink"]
    for cur, dirs, files in os.walk(d, followlinks=False):
        for n in dirs + files:
            p = Path(cur) / n
            st = os.lstat(p)
            rel = os.path.relpath(p, d)
            if stat.S_ISLNK(st.st_mode):
                bad.append(f"{rel} is a symlink (to {os.readlink(p)})")
            elif stat.S_ISREG(st.st_mode):
                if st.st_nlink > 1:
                    bad.append(f"{rel} is a hard link ({st.st_nlink} names)")
            elif not stat.S_ISDIR(st.st_mode):
                bad.append(f"{rel} is not a regular file or folder")
            real = os.path.realpath(p)
            if not (real == root or real.startswith(root + os.sep)):
                bad.append(f"{rel} resolves outside the machine folder")
    return bad


def order(bp: dict) -> list[str]:
    """Execution order: reader, blocks in sequence, head. Raises if the blueprint is not a format-2 machine."""
    if bp.get("format") != 2:
        raise ValueError("not a format-2 machine (reader -> fixed-width stream blocks -> head)")
    seq = [bp["reader"], *bp.get("blocks", []), bp["head"]]
    missing = [n for n in seq if n not in bp["parts"]]
    if missing:
        raise ValueError(f"blueprint names parts it does not define: {missing}")
    if len(set(seq)) != len(seq):
        raise ValueError("a part appears twice in reader/blocks/head")
    if int(bp.get("stream_width", 0)) <= 0:
        raise ValueError("stream_width must be a positive integer")
    return seq


def load_weights(d: Path, name: str) -> dict:
    f = Path(d) / "parts" / f"{name}.safetensors"
    if not f.exists():
        return {}
    from safetensors.torch import load_file
    return load_file(str(f))


def recipes(spec: dict) -> list[dict]:
    """A part's recipes, in the order they run: "derive" is one {"solver", "args"} or a list of them (e.g. an input
    junction, then an output connector)."""
    d = spec.get("derive")
    out = d if isinstance(d, list) else [d] if d else []
    return [r for r in out if isinstance(r, dict) and r.get("solver")]


class RecipeKeys(set):
    """A set of recipe-output keys. Built from the recipe prefixes (when the part's stored keys are not given), its
    membership test matches any key with a recipe prefix: `"W__task" in recipe_keys(spec)`."""

    def __init__(self, items=(), prefixes: tuple = ()):
        super().__init__(items)
        self.prefixes = tuple(prefixes)

    def __contains__(self, k) -> bool:
        return set.__contains__(self, k) or (bool(self.prefixes) and str(k).startswith(self.prefixes))


def recipe_keys(spec: dict, keys=None) -> set[str]:
    """The tensor keys of a part that are RECIPE outputs (re-derived in every arm; their stored values are caches):
    spec["recipe_keys"] when the blueprint records them (the solve tool writes the union of the keys its recipes
    wrote), else the keys with a recipe prefix (conn., junc., edit., W__, b__): those of `keys` (the part's stored
    tensor keys) when given, else a set whose membership test matches the prefixes. A part that declares no recipe
    has no recipe outputs: all its tensors are knowledge."""
    if not recipes(spec):
        return RecipeKeys()
    declared = spec.get("recipe_keys")
    if isinstance(declared, (list, tuple, set)):
        return RecipeKeys(str(k) for k in declared)
    if keys is None:
        return RecipeKeys(prefixes=RECIPE_PREFIXES)
    return RecipeKeys(k for k in keys if str(k).startswith(RECIPE_PREFIXES))


def calibration_keys(spec: dict, keys=None) -> set[str]:
    """The tensor keys a part declares as calibration ids (see the module docstring), among `keys` if given."""
    declared = spec.get("calibration")
    if not isinstance(declared, (list, tuple, set)):
        return set()
    out = {str(k) for k in declared}
    return out & set(keys) if keys is not None else out


def stored_tensors(d: Path, name: str) -> dict[str, dict]:
    """{key: {"dtype", "shape", "sha"}} of parts/<name>.safetensors ({} if the part stores no weights)."""
    f = Path(d) / "parts" / f"{name}.safetensors"
    return tensor_hashes(f) if f.exists() else {}


def knowledge_tensors(d: Path, name: str, spec: dict | None = None) -> dict[str, dict]:
    """A part's KNOWLEDGE tensors: every stored tensor that is not a recipe output or a calibration id."""
    spec = spec if spec is not None else blueprint(d)["parts"].get(name, {})
    st = stored_tensors(d, name)
    skip = recipe_keys(spec, st) | calibration_keys(spec, st)
    return {k: v for k, v in st.items() if k not in skip}


def part_files(d: Path, name: str) -> list[Path]:
    """Every file belonging to a part: parts/<name>.* and anything under parts/<name>/."""
    base = Path(d) / "parts"
    files = [f for f in base.glob(f"{name}.*") if f.is_file()]
    if (base / name).is_dir():
        files += [f for f in (base / name).rglob("*") if f.is_file()]
    return sorted(files)


def part_hash(d: Path, name: str, spec: dict | None = None) -> str:
    """Identity of a part: its code, its weights, every other file it owns, and the blueprint fields that change how
    it is built or judged (origin, donor, recipes, lane, recipe keys, in_domain), not its version label or prose.
    Files are hashed in 64 MB reads (weight files are never read whole)."""
    d, h = Path(d), hashlib.sha256()
    if spec is None:
        try:
            spec = blueprint(d)["parts"].get(name, {})
        except (OSError, ValueError):
            spec = {}
    h.update(json.dumps({k: spec.get(k) for k in IDENTITY_FIELDS}, sort_keys=True, default=str).encode())
    for f in part_files(d, name):
        if "__pycache__" in f.parts:
            continue
        h.update(str(f.relative_to(d / "parts")).encode() + b"\0" + file_sha(f).encode())
    return h.hexdigest()


def diff(new: Path, old: Path | None) -> dict:
    """What a move changed: parts added, removed, changed (code, weights, other files or judging fields of the
    blueprint), and whether the order of the blocks (or which part is the reader or head) changed."""
    nb = blueprint(new)
    if old is None or not (Path(old) / BLUEPRINT).exists():
        return {"added": sorted(nb["parts"]), "removed": [], "changed": [], "order_changed": True}
    ob = blueprint(old)
    added = sorted(set(nb["parts"]) - set(ob["parts"]))
    removed = sorted(set(ob["parts"]) - set(nb["parts"]))
    changed = sorted(n for n in set(nb["parts"]) & set(ob["parts"])
                     if part_hash(new, n, nb["parts"][n]) != part_hash(old, n, ob["parts"][n]))
    seq = lambda b: [b.get("reader"), *b.get("blocks", []), b.get("head")]
    return {"added": added, "removed": removed, "changed": changed,
            "order_changed": seq(nb) != seq(ob) or nb.get("stream_width") != ob.get("stream_width")}


def knowledge_index(d: Path | None) -> set[str]:
    """Hashes of every knowledge tensor of a machine (any part, any key)."""
    if d is None or not (Path(d) / BLUEPRINT).exists():
        return set()
    bp = blueprint(d)["parts"]
    return {v["sha"] for n, s in bp.items() for v in knowledge_tensors(d, n, s).values()}


def new_tensors(new: Path, old: Path | None) -> dict[str, list[str]]:
    """{part: [keys]} of the knowledge tensors of `new` whose VALUES appear nowhere among the knowledge tensors of
    `old` (the champion being beaten). A tensor renamed, moved to another part or re-saved unchanged is matched by its
    hash and is not new; recipe outputs are never new (every arm re-derives them)."""
    seen = knowledge_index(old)
    out = {}
    for n, s in blueprint(new)["parts"].items():
        keys = sorted(k for k, v in knowledge_tensors(new, n, s).items() if v["sha"] not in seen)
        if keys:
            out[n] = keys
    return out


import threading
# Building parts imports their libraries (transformers loads its classes lazily); two threads importing at once can
# fail with "cannot import name ...".
_BUILD_LOCK = threading.RLock()


class Machine(torch.nn.Module):
    def __init__(self, d: Path, weights: dict[str, dict] | None = None):
        """weights: optional {part name: weight dict} overriding the stored weights (how the judge installs fakes)."""
        with _BUILD_LOCK:
            self._init(d, weights)

    def _init(self, d: Path, weights: dict[str, dict] | None = None):
        super().__init__()
        self.dir = Path(d).resolve()
        self.bp = blueprint(self.dir)
        self.seq = order(self.bp)
        self.width = int(self.bp["stream_width"])
        self.parts = torch.nn.ModuleDict()
        self._classes, self._weights = {}, {}
        self.produced: dict[str, set] = {}      # {part: keys its recipes wrote in this process} (see rebuild)
        for name in self.seq:
            spec = importlib.util.spec_from_file_location(f"autofm_part_{name}_{abs(hash(self.dir))}",
                                                          self.dir / "parts" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            w = (weights or {}).get(name)
            w = w if w is not None else load_weights(self.dir, name)
            self._classes[name], self._weights[name] = mod.Part, dict(w)
            self.parts[name] = self._make(name, dict(w))
        self.device = torch.device("cpu")
        self.eval()

    def _make(self, name: str, w: dict) -> torch.nn.Module:
        """Instantiate a part from its weights. Keys "edit.<module>.<param>" are closed-form DELTAS (a recipe's
        output): the part is built from its own weights, then each delta is added to that submodule parameter, so the
        stored weights stay the donor's and every arm re-solves the edit from them."""
        edits = {k: v for k, v in w.items() if k.startswith("edit.")}
        part = self._classes[name]({k: v for k, v in w.items() if not k.startswith("edit.")})
        with torch.no_grad():
            for k, delta in edits.items():
                mod_path, param = k[len("edit."):].rsplit(".", 1)
                target = getattr(part.get_submodule(mod_path), param)
                if tuple(target.shape) != tuple(delta.shape):
                    raise ValueError(f"edit {k}: delta {tuple(delta.shape)} vs parameter {tuple(target.shape)}")
                target.add_(delta.to(target.dtype))
        return part

    def lane(self, name: str):
        """A block may work on a LANE of the stream: channels [a, b). It reads s[..., a:b] and writes them back; the
        other channels pass through. Lets a wider stream hold several parts without older blocks knowing."""
        ln = self.bp["parts"][name].get("lane")
        return (int(ln[0]), int(ln[1])) if ln else None

    def _block(self, name: str, s: torch.Tensor, ctx: dict) -> torch.Tensor:
        ln = self.lane(name)
        if ln is None:
            return self.parts[name](s, ctx=ctx)
        a, b = ln
        out = self.parts[name](s[..., a:b], ctx=ctx)
        if out.shape[:-1] != s.shape[:-1] or out.shape[-1] != b - a:
            raise ValueError(f"lane block {name!r} must return the same shape as its lane {tuple(s[..., a:b].shape)}; "
                             f"got {tuple(out.shape)}")
        return torch.cat([s[..., :a], out.to(s.dtype), s[..., b:]], dim=-1)

    def derived(self) -> list[str]:
        """Parts whose weights are re-derived from a recipe, in execution order."""
        return [n for n in self.seq if recipes(self.bp["parts"][n])]

    def rebuild(self, name: str, weights: dict) -> None:
        """Re-create one part with new weights (its other weights kept), on the machine's device. The keys are recorded
        in self.produced[name]: what the part's recipes wrote in this process."""
        w = {**self._weights[name], **{k: v.detach().cpu() if isinstance(v, torch.Tensor) else torch.as_tensor(v)
                                       for k, v in weights.items()}}
        self._weights[name] = w
        self.produced.setdefault(name, set()).update(weights)
        self.parts[name] = self._make(name, w).to(self.device).eval()

    def drop(self, name: str, keys) -> None:
        """Re-create one part without some of its stored weights (stale recipe caches no recipe re-produced)."""
        keys = set(keys)
        if keys & set(self._weights[name]):
            self._weights[name] = {k: v for k, v in self._weights[name].items() if k not in keys}
            self.parts[name] = self._make(name, self._weights[name]).to(self.device).eval()

    @torch.no_grad()
    def stream_at(self, raw: list, name: str):
        """The stream as it ENTERS part `name` (a block or the head), plus the ctx of that pass."""
        ctx = {"raw": list(raw), "device": self.device, "mask": None, "task": None, "kind": None}
        s = self.parts[self.bp["reader"]](list(raw), ctx=ctx)
        for b in self.bp.get("blocks", []):
            if b == name:
                ln = self.lane(b)
                return (s if ln is None else s[..., ln[0]:ln[1]]), ctx
            s = self._block(b, s, ctx)
        return s, ctx

    def to_device(self, device: str) -> "Machine":
        self.device = torch.device(device)
        return self.to(self.device)

    def _check(self, name: str, s, prev=None) -> None:
        if not isinstance(s, torch.Tensor) or s.dim() not in (2, 3) or s.shape[-1] != self.width:
            raise ValueError(f"part {name!r} must produce the stream (batch, length, {self.width}) or (batch, "
                             f"{self.width}); got {tuple(s.shape) if isinstance(s, torch.Tensor) else type(s).__name__}")
        if prev is not None and (s.shape[0] != prev.shape[0] or s.dim() > prev.dim()):
            raise ValueError(f"block {name!r} changed the batch or added a dimension to the stream")

    def forward(self, raw: list, task: str | None = None, kind: str | None = None):
        ctx = {"raw": list(raw), "device": self.device, "mask": None, "task": task, "kind": kind}
        s = self.parts[self.bp["reader"]](list(raw), ctx=ctx)
        self._check(self.bp["reader"], s)
        for name in self.bp.get("blocks", []):
            s2 = self._block(name, s, ctx)
            self._check(name, s2, s)
            s = s2
        if task is None:
            return s, ctx["mask"]
        return self.parts[self.bp["head"]](s, ctx=ctx)


def _size(x) -> int:
    try:
        return len(x)
    except TypeError:
        return 0


@torch.no_grad()
def predict(machine: Machine, raws: list, task: str, kind: str | None = None, batch: int = 64) -> np.ndarray:
    """The machine's own predictions for one task, in the order of `raws`."""
    order_ = np.argsort([_size(x) for x in raws], kind="stable")      # similar-size batches: less padding
    chunks = []
    for i in range(0, len(raws), batch):
        idx = order_[i:i + batch]
        out = machine([raws[j] for j in idx], task=task, kind=kind)
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out)
        chunks.append((idx, out.detach().float().cpu().numpy()))
    shape = chunks[0][1].shape[1:]
    res = np.zeros((len(raws), *shape), dtype=np.float32)
    for idx, o in chunks:
        res[idx] = o
    return res


@torch.no_grad()
def stream(machine: Machine, raws: list, batch: int = 64) -> np.ndarray:
    """The final stream, mean-pooled over valid positions: for probing and closed-form head construction."""
    order_ = np.argsort([_size(x) for x in raws], kind="stable")
    chunks = []
    for i in range(0, len(raws), batch):
        idx = order_[i:i + batch]
        s, mask = machine([raws[j] for j in idx])
        s = s.float()
        if s.dim() == 3:
            if mask is not None and mask.shape[1] == s.shape[1]:
                m = mask.unsqueeze(-1).float()
                s = (s * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                s = s.mean(1)
        chunks.append((idx, s.cpu().numpy()))
    res = np.zeros((len(raws), chunks[0][1].shape[1]), dtype=np.float32)
    for idx, e in chunks:
        res[idx] = e
    return res


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def validate(d: Path, probe: list, task: str | None = None, kind: str | None = None) -> str | None:
    """None if the machine is well formed and runs on a few inputs (and predicts for `task`); else what is wrong."""
    try:
        bp = blueprint(d)
        order(bp)
        for n in bp["parts"]:
            if not (Path(d) / "parts" / f"{n}.py").exists():
                return f"part {n!r} has no parts/{n}.py"
        m = Machine(d)
        stream(m, probe, batch=len(probe))
        if task is not None:
            p = predict(m, probe, task, kind, batch=len(probe))
            if not np.all(np.isfinite(p)):
                return f"the machine produced non-finite predictions for {task}"
        return None
    except Exception as ex:
        return f"{type(ex).__name__}: {str(ex)[:400]}"


def describe(d: Path) -> str:
    """The blueprint as text: reader -> blocks -> head, with each part's origin, size and role."""
    bp = blueprint(d)
    lines = [f"raw input -> {bp['reader']} -> stream (width {bp.get('stream_width')}) -> "
             f"{' -> '.join(bp.get('blocks', [])) or '(no blocks)'} -> {bp['head']} -> prediction per task"]
    total = 0
    for n in order(bp):
        s = bp["parts"][n]
        nparams = sum(t.numel() for t in load_weights(d, n).values())
        total += nparams
        donor = s.get("donor") or {}
        lines.append(f"  {n} v{s.get('version', 1)} [{s.get('origin', '?')}"
                     + (f", in_domain={s.get('in_domain')}" if s.get("origin") in ("borrowed", "edited") else "")
                     + f"] | {nparams:,} weights | {str(s.get('role', ''))[:140]}"
                     + (f" | from {donor.get('repo')} {donor.get('component', '')}"[:200] if donor else ""))
    lines.append(f"  total weights: {total:,}")
    return "\n".join(lines)
