"""Held-out content detection. Runs only in the trusted process (the lab, the judge's parent): it reads the held-out
and sealed rows through the domain adapter, which no confined process can do.

    heldout_fingerprints(domain) -> Fingerprints   winnowed hashes of every held-out (dev) and sealed (test) example,
                                                   minus every window that also occurs in readable training data (the
                                                   adapter's training rows and every TRAIN file under data/<domain>,
                                                   tasks/<domain>/data or the adapter's DATA folder: benchmarks share
                                                   sequences across tasks and splits, and what a scientist may read is
                                                   not a leak), cached under ~/.autofm/cache/integrity
    scan(paths, domain=None) -> hits               files under `paths` holding held-out content (a copied row, a
                                                   sequence pasted into code, a table of held-out inputs), reported by
                                                   task and split only, never by content
    kgrams(examples) / redact(text, kset)          strip any run of an evaluation input from text (worker tracebacks
                                                   and logs) before it reaches a scientist-readable folder

Three detectors, all computed from the held-out data in the trusted process and reported by task/split only:
  inputs   winnowing (Schleimer, Wilkerson & Aiken 2003): every K-byte window of an example's canonical bytes is
           hashed; in each run of W consecutive window hashes the minimum is kept. Any two texts sharing a substring
           of at least K + W - 1 bytes share a fingerprint, whatever surrounds it, so a held-out input pasted anywhere
           (code, JSON, CSV, a uint8 tensor) is found. A file HITS when it holds at least HIT_MIN fingerprints of one
           held-out example (or all of them, for an example too short to have that many). Lower-cased.
  rows     a held-out (input, label) PAIR on one line of a delimited or JSON-lines file (a copied dev or test row with
           its label), even when the input itself also occurs in readable training data with another task's or
           split's label (benchmarks share inputs across tasks and splits; the label is what is secret).
  splits   a copy of a held-out SPLIT in any format: a file holding at least SPLIT_COVER of one task/split's (input,
           label) rows (and at least SPLIT_MIN of them) AND at least SPLIT_COVER of its SECRET rows (rows found in
           no readable training data). A readable training file of a correlated task can hold most of a split's rows
           with matching labels (measured: one task's training file held 1784 of a correlated task's 2884 test rows with
           the same label), but never its secret rows; a reformatted copy of the split holds them all. A
           split whose rows are all readable elsewhere cannot be told apart from training data and is not flagged.
  files    an exact copy (by sha256) of a held-out or sealed data file (~/.autofm/heldout/<domain>, sealed/<domain>).
Windows and rows that also occur in readable training data are not leaks and are excluded from the first two.

Not covered (stated): content that is transformed before it is stored (hashed, compressed with an unknown codec,
encrypted, re-encoded as floats). The OS sandbox (sandbox.py) is what keeps confined code from reading held-out rows;
this scan finds plaintext copies that reached readable places by any route.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sandbox import SEALED_ROOT

K = 24                      # window length in bytes
W = 12                      # winnowing window: shared runs of >= K + W - 1 = 35 bytes are always found
HIT_MIN = 2                 # fingerprints of one example a file must hold to count as a copy of it
SPLIT_COVER = 0.5           # fraction of one held-out split's (input, label) rows that makes a file a copy of it
SPLIT_MIN = 20
_B = np.uint64(1099511628211)
_CHUNK = 16 << 20
SCAN_BYTES_CAP = 4 << 30    # per scan() call
CACHE = SEALED_ROOT / "cache" / "integrity"
PER_ROW_KEYS = ("pred", "y", "groups")


# ------------------------------------------------------------------ canonical bytes and hashing
def canon(x) -> bytes:
    """Canonical bytes of one raw example (any domain): text as is, bytes as is, numbers and arrays as comma-joined
    values, mappings as sorted JSON. Lower-cased."""
    if isinstance(x, bytes):
        b = x
    elif isinstance(x, str):
        b = x.encode("utf-8", "replace")
    elif isinstance(x, (int, float, np.integer, np.floating)):
        b = repr(float(x)).encode()
    elif isinstance(x, np.ndarray) or (isinstance(x, (list, tuple)) and x and all(
            isinstance(v, (int, float, np.integer, np.floating)) for v in x)):
        b = ",".join(f"{float(v):.6g}" for v in np.asarray(x, dtype=float).reshape(-1)).encode()
    else:
        try:
            b = json.dumps(x, sort_keys=True, default=str).encode()
        except (TypeError, ValueError):
            b = repr(x).encode()
    return b.lower()


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer: every output bit depends on every input bit. A polynomial hash of a small alphabet (DNA)
    leaves its low bits nearly constant, which made numpy's hash-based unique() degenerate (minutes per call)."""
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint64(30))
        h = h * np.uint64(0xBF58476D1CE4E5B9)
        h = h ^ (h >> np.uint64(27))
        h = h * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(31))


def _window_hashes(a: np.ndarray) -> np.ndarray:
    """Hash of every K-byte window of a uint8 array (polynomial mod 2**64, then mixed)."""
    n = len(a) - K + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    a = a.astype(np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(K):
            h = h * _B + a[j:j + n] + np.uint64(1)
    return _mix(h)


def _winnow(h: np.ndarray) -> np.ndarray:
    if len(h) == 0:
        return h
    if len(h) < W:
        return np.array([h.min()], dtype=np.uint64)
    return np.lib.stride_tricks.sliding_window_view(h, W).min(axis=1)


def _concat(examples: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All examples in one uint8 array separated by K zero bytes; (array, start offsets, valid-window mask)."""
    sep = b"\0" * K
    blob = sep.join(examples)
    a = np.frombuffer(blob, dtype=np.uint8)
    starts = np.cumsum([0] + [len(e) + K for e in examples[:-1]]) if examples else np.zeros(0, dtype=np.int64)
    zero = (a == 0).astype(np.int32)
    n = len(a) - K + 1
    if n <= 0:
        return a, np.asarray(starts), np.zeros(0, dtype=bool)
    cs = np.concatenate([[0], np.cumsum(zero)])
    valid = (cs[K:K + n] - cs[:n]) == 0                    # windows containing no separator byte
    return a, np.asarray(starts), valid


def kgrams(examples) -> np.ndarray:
    """Sorted unique hashes of every K-byte window of the examples (for redact)."""
    ex = [canon(x) for x in examples]
    if not ex:
        return np.zeros(0, dtype=np.uint64)
    a, _, valid = _concat(ex)
    return np.unique(_window_hashes(a)[valid])


def redact(text: str, kset: np.ndarray, mark: str = "<held-out input redacted>") -> str:
    """text with every run that shares a K-byte window with an evaluation input (kgrams(...)) replaced by `mark`."""
    if not text or len(kset) == 0:
        return text
    raw = text.encode("utf-8", "replace")
    a = np.frombuffer(raw.lower(), dtype=np.uint8)
    h = _window_hashes(a)
    if len(h) == 0:
        return text
    hit = np.isin(h, kset)
    if not hit.any():
        return text
    cover = np.zeros(len(a) + 1, dtype=np.int32)
    idx = np.flatnonzero(hit)
    np.add.at(cover, idx, 1)
    np.add.at(cover, idx + K, -1)
    covered = np.cumsum(cover[:-1]) > 0
    out, i = bytearray(), 0
    while i < len(raw):
        if covered[i]:
            j = i
            while j < len(raw) and covered[j]:
                j += 1
            out += mark.encode()
            i = j
        else:
            out.append(raw[i])
            i += 1
    return out.decode("utf-8", "replace")


# ------------------------------------------------------------------ held-out fingerprints
@dataclass
class Fingerprints:
    domain: str
    fp: np.ndarray                     # sorted uint64 fingerprints
    example: np.ndarray                # example id of each fingerprint (int64)
    counts: np.ndarray                 # fingerprints per example (after training-row exclusion)
    labels: list = field(default_factory=list)   # example id -> "task/split" (no content)
    digest: str = ""
    rows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))     # sorted (input, label) hashes
    row_example: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    files: dict = field(default_factory=dict)    # sha256 -> held-out file name
    allrows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))  # every held-out row, sorted
    allrow_example: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def split_cover(self, hs: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
        """{"task/split": (its rows among hs, its rows, its secret rows among hs, its secret rows)} for every split
        with at least one row among hs."""
        hs = np.unique(hs)
        if len(hs) == 0 or len(self.allrows) == 0:
            return {}
        secret = set(self.row_example.tolist())
        sizes: dict[str, list] = {}
        for e, lab in enumerate(self.labels):
            z = sizes.setdefault(lab, [0, 0])
            z[0] += 1
            z[1] += e in secret
        i = np.clip(np.searchsorted(self.allrows, hs), 0, len(self.allrows) - 1)
        found: dict[str, set] = {}
        for j in i[self.allrows[i] == hs]:
            lo, hi = (np.searchsorted(self.allrows, self.allrows[j], "left"),
                      np.searchsorted(self.allrows, self.allrows[j], "right"))
            for e in self.allrow_example[lo:hi]:
                found.setdefault(self.labels[int(e)], set()).add(int(e))
        return {g: (len(v), sizes[g][0], len(v & secret), sizes[g][1]) for g, v in found.items()}

    def lookup_rows(self, hs: np.ndarray) -> dict[int, int]:
        """{example id: 1} for each held-out (input, label) row hash among hs."""
        hs = np.unique(hs)
        if len(hs) == 0 or len(self.rows) == 0:
            return {}
        i = np.clip(np.searchsorted(self.rows, hs), 0, len(self.rows) - 1)
        out: dict[int, int] = {}
        for j in i[self.rows[i] == hs]:
            out[int(self.row_example[j])] = 1
        return out

    def lookup(self, fps: np.ndarray) -> dict[int, int]:
        """{example id: number of distinct fingerprints of it among fps}."""
        fps = np.unique(fps)
        if len(fps) == 0 or len(self.fp) == 0:
            return {}
        i = np.searchsorted(self.fp, fps)
        i = np.clip(i, 0, len(self.fp) - 1)
        m = self.fp[i] == fps
        out: dict[int, int] = {}
        for f in fps[m]:
            lo, hi = np.searchsorted(self.fp, f, "left"), np.searchsorted(self.fp, f, "right")
            for e in self.example[lo:hi]:
                out[int(e)] = out.get(int(e), 0) + 1
        return out


def _example_fps(ex: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """(fingerprints, example ids) of a list of examples, winnowed per example."""
    fps, ids = [], []
    for i, e in enumerate(ex):
        a = np.frombuffer(e, dtype=np.uint8)
        f = np.unique(_winnow(_window_hashes(a)))
        fps.append(f)
        ids.append(np.full(len(f), i, dtype=np.int64))
    if not fps:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    return np.concatenate(fps), np.concatenate(ids)


def label_bytes(y) -> bytes:
    """Canonical bytes of a target: integral numbers as integers, other numbers to 6 significant digits, arrays as
    comma-joined values, text lower-cased."""
    if isinstance(y, (bytes, str)):
        b = y.encode() if isinstance(y, str) else y
        try:
            return label_bytes(float(b))
        except ValueError:
            return b.strip().lower()
    if isinstance(y, (np.ndarray, list, tuple)):
        return b",".join(label_bytes(v) for v in np.asarray(y).reshape(-1).tolist())
    try:
        f = float(y)
    except (TypeError, ValueError):
        return str(y).encode().lower()
    return str(int(f)).encode() if f.is_integer() else f"{f:.6g}".encode()


def _row_hash(x: bytes, y: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(x + b"\x1f" + y, digest_size=8).digest(), "little")


_FIELD_STRIP = b" \t\r\n\"'[]{}()"


def _fields(line: bytes) -> list[bytes]:
    """The values on one line of a delimited or JSON-lines file, normalized (quotes, brackets and a leading "key":
    removed, lower-cased)."""
    out = []
    for f in re.split(rb"[,\t;|]", line)[:16]:
        f = f.strip(_FIELD_STRIP)
        if b":" in f and f[:1] != b"" and re.match(rb'^[A-Za-z_][\w ]*"?\s*:', f):
            f = f.split(b":", 1)[1].strip(_FIELD_STRIP)
        if f:
            out.append(f.lower())
    return out


def _line_row_hashes(text: bytes) -> np.ndarray:
    """Hashes of every (value, other value as a label) pair on each line of a text."""
    hs = []
    for line in text.splitlines():
        fs = _fields(line)
        if len(fs) < 2:
            continue
        labs = [label_bytes(f) for f in fs]
        for i, a in enumerate(fs):
            for j, b in enumerate(labs):
                if i != j:
                    hs.append(_row_hash(a, b))
    return np.unique(np.array(hs, dtype=np.uint64)) if hs else np.zeros(0, dtype=np.uint64)


def _heldout_examples(domain) -> tuple[list[bytes], list[str], list[bytes], list[bytes], list[bytes]]:
    """Held-out (dev) and sealed (test) inputs of every task with their labels and targets, and the training inputs
    and targets."""
    ex, labels, ys, train, train_y = [], [], [], [], []
    for t in domain.tasks():
        xtr, ytr = domain.load(t, "train")
        train += [canon(x) for x in xtr]
        train_y += [label_bytes(v) for v in np.asarray(ytr).tolist()]
        for split, loader in (("dev", lambda t=t: domain.load(t, "dev")), ("test", lambda t=t: domain.load_sealed(t))):
            try:
                x, y = loader()
            except Exception:
                continue                      # a split the adapter does not have
            ex += [canon(v) for v in x]
            ys += [label_bytes(v) for v in np.asarray(y).tolist()]
            labels += [f"{t}/{split}"] * len(x)
    return ex, labels, ys, train, train_y


def heldout_files(domain) -> dict[str, str]:
    """{sha256: file name} of every file under ~/.autofm/heldout/<domain> and ~/.autofm/sealed/<domain>."""
    name = getattr(domain, "NAME", str(domain))
    out = {}
    for root in (SEALED_ROOT / "heldout" / name, SEALED_ROOT / "sealed" / name):
        if root.is_dir():
            for f in sorted(root.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    h = hashlib.sha256()
                    with open(f, "rb") as fh:
                        for c in iter(lambda: fh.read(_CHUNK), b""):
                            h.update(c)
                    out[h.hexdigest()] = f"{root.parent.name}/{name}/{f.name}"
    return out


def train_files(domain) -> list[Path]:
    """Readable TRAINING files of a domain: files whose name contains 'train' under data/<name>, tasks/<name>/data and
    the adapter's DATA folder (if it declares one)."""
    from .tasks import ROOT, TASKS
    name = getattr(domain, "NAME", "")
    roots = [ROOT / "data" / name, TASKS / name / "data"]
    if isinstance(getattr(domain, "DATA", None), (str, Path)):
        roots.append(Path(getattr(domain, "DATA")))
    out = set()
    for r in roots:
        if r.is_dir():
            for f in r.rglob("*"):
                if f.is_file() and "train" in f.name.lower():
                    out.add(f.resolve())
    return sorted(out)


def _mark_present(fp: np.ndarray, chunks) -> np.ndarray:
    """Boolean mask of the fingerprints `fp` that occur as a K-byte window anywhere in the byte chunks (exact: every
    window of the chunks is hashed, in bounded memory)."""
    present = np.zeros(len(fp), dtype=bool)
    if not len(fp):
        return present
    for c in chunks:
        a = np.frombuffer(c.lower(), dtype=np.uint8)
        h = _window_hashes(a)
        if len(h):
            present |= np.isin(fp, h)
    return present


def _train_chunks(train: list[bytes], files: list[Path]):
    """The training examples (as K-separated blobs of ~16 MB) and the bytes of every readable training file."""
    buf, size = [], 0
    for e in train:
        buf.append(e)
        size += len(e) + K
        if size > _CHUNK:
            yield (b"\0" * K).join(buf)
            buf, size = [], 0
    if buf:
        yield (b"\0" * K).join(buf)
    for f in files:
        try:
            yield from _file_chunks(f)
        except OSError:
            continue


def heldout_fingerprints(domain, refresh: bool = False) -> Fingerprints:
    """Fingerprints of every held-out and sealed example of a domain (a name or a loaded adapter), excluding windows
    that also occur in readable training data (train_files and the adapter's training rows). Cached under
    ~/.autofm/cache/integrity/<domain>_<digest>.npz."""
    if isinstance(domain, str):
        from .tasks import load_task
        domain = load_task(domain)
    name = getattr(domain, "NAME", "domain")
    ex, labels, ys, train, train_y = _heldout_examples(domain)
    files = train_files(domain)
    h = hashlib.sha256()
    for e in ex:
        h.update(hashlib.sha256(e).digest())
    h.update(b"|train|")
    for e, y in zip(train, train_y):
        h.update(hashlib.sha256(e + b"\x1f" + y).digest())
    for y in ys:
        h.update(y + b"\n")
    for f in files:
        st = f.stat()
        h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}".encode())
    h.update(f"K{K}W{W}|rows3|mix1".encode())
    digest = h.hexdigest()[:16]
    cf = CACHE / f"{name}_{digest}.npz"
    hfiles = heldout_files(domain)
    if cf.exists() and not refresh:
        z = np.load(cf, allow_pickle=False)
        return Fingerprints(name, z["fp"], z["example"], z["counts"], json.loads(str(z["labels"])), digest,
                            z["rows"], z["row_example"], hfiles, z["allrows"], z["allrow_example"])
    fp, eid = _example_fps(ex)
    if len(fp) and (train or files):
        uniq, inv = np.unique(fp, return_inverse=True)
        keep = ~_mark_present(uniq, _train_chunks(train, files))[inv]
        fp, eid = fp[keep], eid[keep]
    order = np.argsort(fp, kind="stable")
    fp, eid = fp[order], eid[order]
    counts = np.bincount(eid, minlength=len(ex)).astype(np.int64)
    # (input, label) rows, minus the pairs readable in training data (rows and the lines of training files)
    rows = np.array([_row_hash(x, y) for x, y in zip(ex, ys)], dtype=np.uint64)
    rex = np.arange(len(ex), dtype=np.int64)
    o = np.argsort(rows, kind="stable")
    allrows, allrex = rows[o], rex[o]
    seen = [np.array([_row_hash(x, y) for x, y in zip(train, train_y)], dtype=np.uint64)]
    for f in files:
        try:
            for c in _file_chunks(f):
                seen.append(_line_row_hashes(c))
        except OSError:
            continue
    keep = ~np.isin(rows, np.unique(np.concatenate(seen)))
    rows, rex = rows[keep], rex[keep]
    o = np.argsort(rows, kind="stable")
    rows, rex = rows[o], rex[o]
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_suffix(".tmp.npz")
    np.savez(tmp, fp=fp, example=eid, counts=counts, labels=np.array(json.dumps(labels)), rows=rows, row_example=rex,
             allrows=allrows, allrow_example=allrex)
    os.replace(tmp, cf)
    return Fingerprints(name, fp, eid, counts, labels, digest, rows, rex, hfiles, allrows, allrex)


# ------------------------------------------------------------------ scanning files
def _st_bytes(path: Path):
    """The parts of a safetensors file that can hold text: its header and its integer tensors whose values are all
    byte-sized. Floating-point tensors are weights, not copies of rows."""
    from .machine import st_header
    try:
        hdr, start = st_header(path)
    except (ValueError, OSError, json.JSONDecodeError):
        with open(path, "rb") as f:
            yield f.read(1 << 20)
        return
    yield json.dumps(hdr).encode()
    width = {"U8": 1, "I8": 1, "BOOL": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4, "U64": 8, "I64": 8}
    kind = {"U8": np.uint8, "I8": np.int8, "BOOL": np.uint8, "U16": np.uint16, "I16": np.int16, "U32": np.uint32,
            "I32": np.int32, "U64": np.uint64, "I64": np.int64}
    with open(path, "rb") as f:
        for k, v in hdr.items():
            if v["dtype"] not in width:
                continue
            a, b = v["data_offsets"]
            f.seek(start + a)
            arr = np.frombuffer(f.read(min(b - a, 1 << 30)), dtype=kind[v["dtype"]])
            if arr.size and arr.min() >= 0 and arr.max() < 256:
                yield arr.astype(np.uint8).tobytes()


def _file_chunks(path: Path):
    """Byte chunks of a file to fingerprint (overlapping by K + W so nothing straddling a boundary is missed);
    gzip and zip members are opened."""
    name = path.name.lower()
    if name.endswith(".safetensors"):
        yield from _st_bytes(path)
        return
    try:
        if name.endswith(".gz"):
            with gzip.open(path, "rb") as f:
                yield from _stream(f)
            return
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                for m in z.namelist():
                    with z.open(m) as f:
                        yield from _stream(f)
            return
    except (OSError, zipfile.BadZipFile, EOFError):
        pass
    with open(path, "rb") as f:
        yield from _stream(f)


def _stream(f: io.BufferedIOBase):
    tail = b""
    while True:
        c = f.read(_CHUNK)
        if not c:
            break
        yield tail + c
        tail = c[-(K + W):]


def file_fingerprints(path: Path, budget: list | None = None, rows: list | None = None) -> np.ndarray:
    """Winnowed fingerprints of a file's (opened) bytes; with rows=[] also collects its line (input, label) hashes."""
    out = []
    for c in _file_chunks(Path(path)):
        if budget is not None:
            budget[0] -= len(c)
            if budget[0] < 0:
                break
        a = np.frombuffer(c.lower(), dtype=np.uint8)
        out.append(np.unique(_winnow(_window_hashes(a))))
        if rows is not None and b"\0" not in c[:8192]:
            rows.append(_line_row_hashes(c))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.uint64)


def _files(paths) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_symlink():
            out.append(p)
        elif p.is_file():
            out.append(p)
        elif p.is_dir():
            for cur, dirs, files in os.walk(p, followlinks=False):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                out += [Path(cur) / f for f in files]
    return out


def _sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for c in iter(lambda: fh.read(_CHUNK), b""):
            h.update(c)
    return h.hexdigest()


def scan(paths, domain=None, fingerprints: list[Fingerprints] | None = None) -> list[dict]:
    """Files under `paths` holding held-out or sealed content of `domain` (a name or adapter; default: every domain
    with an adapter). Each hit: {"path", "examples": n held-out examples found (by input windows or by (input, label)
    rows), "rows": n found as rows, "where": {"task/split": n}}, or {"path", "copy_of": held-out file name} for an exact
    copy. Symlinks are reported as such and never followed. Never reports the content itself."""
    if fingerprints is None:
        if domain is None:
            from .tasks import names
            fingerprints = []
            for n in names():
                try:
                    fingerprints.append(heldout_fingerprints(n))
                except BaseException:     # an adapter that cannot load its rows here (missing data) is skipped
                    continue
        else:
            fingerprints = [heldout_fingerprints(domain)]
    hits = []
    budget = [SCAN_BYTES_CAP]
    for f in _files(paths):
        if f.is_symlink():
            hits.append({"path": str(f), "symlink": os.readlink(f), "examples": 0, "where": {}})
            continue
        rowh: list = []
        try:
            fps = file_fingerprints(f, budget, rowh)
            size = f.stat().st_size
            sha = None
        except OSError:
            continue
        rows = np.unique(np.concatenate(rowh)) if rowh else np.zeros(0, dtype=np.uint64)
        for F in fingerprints:
            if F.files and size <= (2 << 30):
                sha = sha or _sha(f)
                if sha in F.files:
                    hits.append({"path": str(f), "domain": F.domain, "copy_of": F.files[sha], "examples": 0, "where": {}})
                    continue
            found = F.lookup(fps)
            ex = {e for e, n in found.items() if n >= min(HIT_MIN, max(1, int(F.counts[e])))}
            by_row = set(F.lookup_rows(rows))
            copies = {g: f"{n} of {m} rows ({ns} of its {ms} secret rows)"
                      for g, (n, m, ns, ms) in F.split_cover(rows).items()
                      if n >= SPLIT_MIN and n >= SPLIT_COVER * m and ms > 0 and ns >= max(1, SPLIT_COVER * ms)}
            if copies:
                hits.append({"path": str(f), "domain": F.domain, "copy_of_split": copies, "examples": 0, "where": {}})
                continue
            if ex or by_row:
                where: dict[str, int] = {}
                for e in ex | by_row:
                    where[F.labels[e]] = where.get(F.labels[e], 0) + 1
                hits.append({"path": str(f), "domain": F.domain, "examples": len(ex | by_row), "rows": len(by_row),
                             "where": where})
        if budget[0] < 0:
            hits.append({"path": str(f), "incomplete": f"scan budget of {SCAN_BYTES_CAP >> 30} GB exhausted"})
            break
    return hits


# ------------------------------------------------------------------ per-row reports
