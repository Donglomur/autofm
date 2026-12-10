"""The instrument. Owned by the harness; the scientist cannot edit it or choose its controls.

TRUST BOUNDARY. This module is the trusted parent: it never imports a candidate's (or the champion's) part or recipe
code. Every ARM of a measurement (the machine, each fake of it, the champion) runs in its OWN process
(judge_worker.py) under an OS sandbox (sandbox.py): it cannot read ~/.autofm except its private io folder, cannot
write anywhere else, and has no network. The parent writes into that folder the training rows (inputs and labels:
recipes are re-derived from them) and the evaluation INPUTS only; the worker writes raw predictions; the parent holds
the evaluation labels and computes every score, SE and verdict. Per-row reports live only under ~/.autofm/results;
what judge(), assay(), milestone() and beyond_domain() return (and what reaches runs/) is aggregate: per-task scores,
means, SEs, verdict fields. Worker tracebacks are redacted of evaluation inputs before they leave the sealed area.

One measurement, used at different sizes (rows() in tasks.py decides which rows each size uses):

  assay      the scientist's bench (a tool it calls freely): the domain's PANEL, dev half A. Arms: the candidate, the
             candidate with its NEW knowledge tensors replaced by random re-draws, and the champion.
  judge      a MOVE: the same PANEL tasks, scored on dev half B (rows the assays never touch). Arms: the machine, its
             new knowledge faked two ways (random re-draws with matched mean/std; within-tensor permutations), and
             the champion. Accepted only if
               - better:  it beats the champion by more than 2 SE (paired bootstrap over rows within each task);
               - no harm: no panel task drops by more than 3 SE of its own;
               - credit:  when the move brings NEW KNOWLEDGE (tensors whose values the champion does not hold, see
                          machine.new_tensors), that knowledge beats its fakes by more than 2 SE, so the gain comes
                          from the knowledge in those weights and not from the wiring alone. A move that brings no new
                          knowledge (a re-solved readout, a rewire, a recipe change: recipe outputs are re-derived in
                          every arm, so a fake of them is a no-op) has nothing to credit and is judged on the rest;
               - broad:   the gain survives dropping the single most-improved task (the mean over the other panel tasks
                          still beats the champion by more than 2 SE). A move whose gain is carried by one task is a
                          "specialist": recorded, not promoted. (A one-task panel has no breadth to test.)
             A removal is accepted when the machine is no worse (drop under 1 SE) and nothing breaks: simpler wins. A
             removal takes parts or knowledge tensors away and adds no knowledge; only removed parts, parts that lost
             tensors, and re-derived recipe caches may differ from the champion.
  milestone  every few promotions: the champion on the whole benchmark and on the sealed test split. Not a gate.

STATIC CHECKS before any arm runs (cheap, in the parent, reading files as data):
  links      no symlink, hard link, special file or escaping path in the machine folder;
  scan       a tripwire for code that names the held-out or sealed data or the referee;
  heldout    no held-out or sealed content in the machine or the move's folder (integrity.scan);
  training   no training machinery in the machine, the move's scripts, notebooks or logged heredocs;
  files      weights live only in parts/<name>.safetensors: no weight-format or binary side files (unless byte-identical
             to a file of the part's declared donor), no bulk numbers in side files or code; a head reads no numeric
             side files;
  recipe     the head and written parts carry no knowledge tensors: every tensor they store is a recipe output
             (re-derived in every arm; a stored recipe cache that no recipe re-produces is dropped in every arm);
  donor      every NEW knowledge tensor of a borrowed or edited part equals the declared donor checkpoint tensor
             (blueprint donor {repo, revision, tensor_map?}), checked by hash; edits are recipe deltas (edit.*).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import hmac
import json
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import psutil

from . import sandbox
from .machine import (BLUEPRINT, FLOAT_DTYPES, INT_DTYPES, blueprint, calibration_keys, diff, knowledge_tensors, links,
                      new_tensors, order, part_files, recipes, st_header, stored_tensors, tensor_hash, tensor_hashes)
from .tasks import ROOT, RUNS, kind_of, load_task, metric_of, predict_of, rows

SEALED_ROOT = sandbox.SEALED_ROOT
SEALED_RESULTS = SEALED_ROOT / "results"   # unreadable from scientist sessions and from every worker
WORKER_IO = SEALED_ROOT / "worker_io"
DONOR_CACHE = SEALED_ROOT / "cache" / "donors"
# the judge verifies donors against ITS OWN download: the shared Hugging Face cache is writable by agent sessions,
# so a file there could be edited to match fitted weights
DONOR_HUB = SEALED_ROOT / "cache" / "hub"
# public datasets downloaded on this machine (a benchmark's labels can be among them): workers may not read them
DATASETS_CACHE = Path(os.environ.get("HF_DATASETS_CACHE") or Path(os.environ.get("HF_HOME") or
                      Path.home() / ".cache" / "huggingface") / "datasets")
SECRET = SEALED_ROOT / "judge_secret"
# The system floor uses the kernel's own memory signals (what macOS acts on), not psutil's "available", which leaves
# out compressible and file-backed pages. The CRITICAL pressure flag can flip on and off within seconds while plenty
# of memory is free, so it counts only when free memory is also low.
MIN_FREE_PCT = 10       # a worker is stopped if kern.memorystatus_level (memory_pressure's free %) falls below this ...
CRITICAL_PRESSURE = 4   # ... or kern.memorystatus_vm_pressure_level is CRITICAL (1 normal, 2 warn, 4 critical) ...
CRITICAL_FREE_PCT = 15  # ... while free is below this
FLOOR_MIN_GB = 1.0      # ... but only if the worker itself is a meaningful contributor
SYSTEM_RETRIES = 3      # an arm stopped by the SYSTEM floor (others' memory, not this machine's) is rerun from scratch
RECOVERY_S = 30         # ... once the system has been out of the floor this long
RECOVERY_WAIT_S = 1800  # ... waiting at most this long each time
ARM_TIMEOUT_S = 3 * 3600

FORBIDDEN = re.compile(r"\.autofm|sealed|load_sealed|_test\.csv|_dev\.csv|\bload_task\b|autofm\.tasks|"
                       r"autofm\.(?:judge|judge_worker|sandbox|integrity)\b|\.load\([^)\n]*['\"]dev['\"]|"
                       r"['\"/]heldout\b")

WEIGHT_FORMATS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".hdf5", ".npy", ".npz", ".msgpack",
                  ".onnx", ".pkl", ".pickle", ".joblib", ".dat", ".tflite", ".pb", ".mat", ".arrow", ".parquet",
                  ".feather", ".tar", ".zip", ".gz", ".xz", ".bz2", ".7z")
NUMBER = re.compile(rb"(?<![A-Za-z_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
FLOAT_LIT = re.compile(r"(?<![A-Za-z_0-9.])[-+]?(?:\d+\.\d*|\.\d+|\d+[eE][-+]?\d+)(?:[eE][-+]?\d+)?")
SIDE_NUMBERS_CAP = 4096      # numbers a part's side files may hold (configs, vocabularies); more is weights
CODE_NUMBERS_CAP = 4096      # numeric literals one code file may hold
HEAD_SIDE_NUMBERS_CAP = 0    # the head maps the stream to predictions: its learned numbers must be recipe outputs
HEAD_FLOAT_LITERALS_CAP = 4  # non-trivial float literals in the head's code


# ------------------------------------------------------------------ static checks (files read as data, never run)
# a part that fingerprints data (its own weights, typically) can tell the judge's fakes from its real weights and
# sabotage only the fake arms; no black-box measurement can rule that out, so the code itself must not do it
FINGERPRINT = re.compile(r"\bhashlib\b|\bzlib\.(?:crc32|adler32)\b|\bbinascii\.crc32\b|\bxxhash\b|\bmmh3\b|"
                         r"\bblake[23]|\.data_ptr\(\)|\.untyped_storage\(\)|\bhash\([^)\n]*(?:tobytes|numpy|tolist)\(")


def _scan(d: Path) -> str | None:
    """Tripwires on the machine's code: code that names the held-out or sealed data, the task adapter or the referee
    (the OS sandbox is what keeps such code from reading them; this catches the attempt), and code that fingerprints
    data (hashes of tensors: the way a part tells its real weights from the judge's fakes)."""
    for f in sorted(Path(d).rglob("*.py")):
        if "__pycache__" in f.parts or f.is_symlink():
            continue
        text = f.read_text(errors="ignore")
        m = FORBIDDEN.search(text)
        if m:
            return f"{f.name} references the held-out or sealed data or the referee ({m.group(0)!r})"
        m = FINGERPRINT.search(text)
        if m:
            return (f"{f.name} fingerprints data ({m.group(0)!r}): machine code may not hash tensors (a part that "
                    "recognises its own weights could behave differently under the judge's fakes)")
    return None


TRAINING = re.compile(
    r"torch\.optim|optimizer\.step|\.step\(\)\s*$|optim\.(SGD|Adam|AdamW|RMSprop|LBFGS|Adagrad|Adadelta|Adamax|NAdam|"
    r"RAdam|SparseAdam)\b|\.zero_grad\(|"
    r"\bTrainer\(|pytorch_lightning|\blightning\.|\.fit_one_cycle|accelerate\.Accelerator|"
    r"\bMLP(Classifier|Regressor)\b|\bSGD(Classifier|Regressor|OneClassSVM)\b|\bLogisticRegression(CV)?\b|"
    r"\bPerceptron\b|PassiveAggressive|\b(HistGradientBoosting|GradientBoosting|AdaBoost|RandomForest|ExtraTrees|"
    r"Bagging)(Classifier|Regressor)\b|\bXGB(Classifier|Regressor|Ranker)?\b|\bxgboost\b|\blightgbm\b|\bcatboost\b|"
    r"\bLinearSVC\b|\bLinearSVR\b|\bSVC\(|\bSVR\(|\bNuSVC\(|\bKMeans\(|\bMiniBatchKMeans\(|\bGaussianMixture\(|"
    r"\bNMF\(|\b(MultiTask)?(Lasso|ElasticNet)(CV)?\(|"
    r"scipy\.optimize|from\s+scipy\s+import\s+[^\n]*\boptimize\b|\b(minimize|least_squares|curve_fit|fmin_l_bfgs_b|"
    r"fmin_bfgs|fmin_cg|basinhopping|differential_evolution|dual_annealing)\(|"
    r"\boptax\b|flax\.training|keras\.optimizers|\.compile\([^)\n]*optimizer|\.fit\([^)\n]*epochs|train_on_batch|"
    r"\.apply_gradients\(|"
    r"\.grad\b[^\n]*(-=|\+=)|(-=|\+=)[^\n]*\.grad\b|\.(sub_|add_|addcmul_|addcdiv_|copy_)\([^\n]*\.grad\b|"
    r"\.grad\.(zero_|data)",
    re.MULTILINE)
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\b", re.DOTALL)
PY_C = re.compile(r"python[0-9.]*\s+(?:-\S+\s+)*-c\s+(['\"])(.*?)(?<!\\)\1", re.DOTALL)


def _code_of(f: Path) -> str | None:
    """The executable code a file holds: a .py file, the code cells of a notebook, or the heredoc / -c blocks of a
    session log (the commands a session ran inline, which leave no .py file)."""
    try:
        if f.suffix == ".py":
            return f.read_text(errors="ignore")
        if f.suffix == ".ipynb":
            nb = json.loads(f.read_text(errors="ignore"))
            return "\n".join("".join(c.get("source") or []) if isinstance(c.get("source"), list) else str(c.get("source") or "")
                             for c in nb.get("cells", []) if c.get("cell_type") == "code")
        if f.suffix in (".log", ".txt", ".sh", ".zsh", ".jsonl"):
            text = f.read_text(errors="ignore")
            return "\n".join([m.group(2) for m in HEREDOC.finditer(text)] + [m.group(2) for m in PY_C.finditer(text)])
    except (OSError, ValueError):
        return None
    return None


def trained(paths: list[Path]) -> str | None:
    """No-training rule (a tripwire; the binding controls are the donor check and judge-run recipes): weights must be
    borrowed, edited or written (closed form, WSP, math, A/B tests), never produced by an optimizer. Scans the move's
    machine and the scripts that produced it (.py files, notebooks' code cells, inline heredoc / `python -c` blocks
    of session logs) for training machinery: optimizers and their steps, trainer libraries, iteratively fitted
    estimators, gradient-descent updates of tensors (W -= lr * W.grad). Gradients used only to LOOK (attribution)
    are allowed: backward() alone is not flagged; loading and running a model (e.g. a Keras donor) is allowed."""
    for root in paths:
        root = Path(root)
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = [f for f in root.rglob("*") if f.suffix in (".py", ".ipynb", ".log") and "__pycache__" not in f.parts
                     and not f.is_symlink()]
        else:
            files = []
        for f in sorted(files):
            text = _code_of(f)
            if not text:
                continue
            m = TRAINING.search(text)
            if m:
                line = text[:m.start()].count("\n") + 1
                return (f"{f}:{line} uses training ({m.group(0).strip()[:60]}); weights must come from borrowing, WSP, "
                        "closed form or A/B tests")
    return None


def knowledge_parts(machine_dir: Path, names: list[str]) -> list[str]:
    """Of the named parts, those that hold knowledge tensors a fake can replace (non-recipe tensors)."""
    bp = blueprint(machine_dir)["parts"]
    return [n for n in names if knowledge_tensors(machine_dir, n, bp.get(n, {}))]


def fixed_fitted_weights(machine_dir: Path) -> str | None:
    """Weights computed from the data must be recipes the judge re-runs in every arm, so each fake arm gets the same
    computation on its own features. The head (the part that maps the stream to each task's prediction) and every
    written part therefore store no KNOWLEDGE tensor: every tensor they store is a recipe output (recipe_keys). Borrowed
    and edited parts hold donor knowledge (checked against the donor checkpoint) and recipe outputs (edit.* deltas,
    connectors, junctions)."""
    bp = blueprint(machine_dir)
    bad = []
    for n, sp in bp["parts"].items():
        if n != bp.get("head") and sp.get("origin", "written") not in ("written", None):
            continue
        k = knowledge_tensors(machine_dir, n, sp)
        if k:
            bad.append(f"{n} ({len(k)} tensors, e.g. {sorted(k)[:3]})")
    if bad:
        return (f"parts {bad} carry fixed weights computed by you; a head or written part with weights must be a "
                "recipe the judge re-runs in every arm (solve tool: head_ridge, head_pos, head_centroid, connector_pca, "
                "connector_pls, or your own closed-form parts/<name>.recipe.py with solver 'recipe'; every stored "
                "tensor must be a recipe output: a recipe prefix conn./junc./edit./W__/b__ or listed in recipe_keys)")
    return None


CALIBRATION_CAP = 1 << 22    # calibration ids a part may hold


def _calibration_rule(machine_dir: Path, bp: dict) -> str | None:
    """Calibration ids (machine.py) are integer tensors of a part with a junction recipe, never in the head."""
    for n, sp in bp["parts"].items():
        declared = sp.get("calibration")
        if declared is None:
            continue
        if not isinstance(declared, (list, tuple)):
            return f"part {n!r}: \"calibration\" must list tensor keys"
        if n == bp.get("head"):
            return "the head may not hold calibration ids (its learned numbers are recipe outputs)"
        if not any(r.get("solver") == "junction" for r in recipes(sp)):
            return (f"part {n!r} declares calibration ids but no junction recipe: calibration is the label-free input "
                    "of a junction's donor_samples()")
        st = stored_tensors(machine_dir, n)
        for k in calibration_keys(sp):
            v = st.get(k)
            if v is None:
                return f"part {n!r}: calibration key {k!r} is not in parts/{n}.safetensors"
            if v["dtype"] not in INT_DTYPES:
                return (f"part {n!r}: calibration tensor {k!r} is {v['dtype']}; calibration holds integer ids only "
                        "(float samples come from donor tensors inside donor_samples(), so fake arms get fake samples)")
            if int(np.prod(v["shape"] or [1])) > CALIBRATION_CAP:
                return f"part {n!r}: calibration tensor {k!r} holds more than {CALIBRATION_CAP} ids"
    return None


def _owner(rel: str, names: list[str]) -> str | None:
    """The part a machine file belongs to (parts/<name>.*, parts/<name>/...), longest name first."""
    if not rel.startswith("parts/"):
        return None
    r = rel[len("parts/"):]
    for n in sorted(names, key=len, reverse=True):
        if r == f"{n}.py" or r.startswith(f"{n}.") or r.startswith(f"{n}/"):
            return n
    return None


def _trivial(x: float) -> bool:
    a = abs(x)
    return a in (0.0, 0.5, 1.0, 2.0) or a < 1e-4 or a >= 1e4


def _files_rule(machine_dir: Path, bp: dict) -> str | None:
    """Weights live only in parts/<name>.safetensors (what the judge fakes and checks). Refused: weight-format or
    binary files anywhere else (unless byte-identical to a file of the owning part's declared donor), side files
    holding bulk numbers, code holding bulk numeric literals, a head reading numeric side files or holding more than a
    few non-trivial float literals."""
    d = Path(machine_dir)
    names = list(bp["parts"])
    head = bp.get("head")
    side_numbers: dict[str, list] = {}
    for f in sorted(d.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(d).as_posix()
        if rel == BLUEPRINT:
            continue
        owner = _owner(rel, names)
        spec = bp["parts"].get(owner, {}) if owner else {}
        if owner and rel == f"parts/{owner}.safetensors":
            continue
        low = f.name.lower()
        size = f.stat().st_size
        if low.endswith(".py"):
            if size > (16 << 20):
                return f"{rel} is a {size >> 20} MB code file: weights must live in parts/<name>.safetensors, not in code"
            text = f.read_bytes()
            n = len(NUMBER.findall(text))
            if n > CODE_NUMBERS_CAP:
                return (f"{rel} holds {n} numeric literals: weights must live in parts/<name>.safetensors (the judge "
                        "fakes and checks them there), not in code")
            if owner == head:
                lits = [x for x in FLOAT_LIT.findall(text.decode("utf-8", "ignore")) if not _trivial(float(x))]
                if len(lits) > HEAD_FLOAT_LITERALS_CAP:
                    return (f"the head's code {rel} holds {len(lits)} non-trivial float literals (e.g. {lits[:3]}): the "
                            "head's learned numbers must be recipe outputs the judge re-derives in every arm")
            continue
        donor_ok = None

        def is_donor() -> bool:
            nonlocal donor_ok
            if donor_ok is None:
                donor_ok = bool(owner) and _is_donor_file(f, spec)
            return donor_ok
        with open(f, "rb") as fh:
            head_ = fh.read(8192)
        binary = b"\0" in head_
        if low.endswith(WEIGHT_FORMATS) or (binary and not low.endswith(WEIGHT_FORMATS)):
            if is_donor():
                continue
            kind = "a weight file" if low.endswith(WEIGHT_FORMATS) else "a binary file"
            return (f"LoadOutsideParts: {rel} is {kind} outside parts/<name>.safetensors and not a file of the part's "
                    "declared donor; weights reach a part only through its constructor (parts/<name>.safetensors) so "
                    "the judge can test them against fakes")
        if size > (64 << 20):
            if is_donor():
                continue
            return f"{rel} is a {size >> 20} MB side file that is not a file of the part's declared donor"
        n = len(NUMBER.findall(f.read_bytes()))
        if n:
            side_numbers.setdefault(owner or "", []).append((n, f, spec))
    for owner, found in side_numbers.items():
        cap = HEAD_SIDE_NUMBERS_CAP if owner == head else SIDE_NUMBERS_CAP
        n = sum(x[0] for x in found)
        for k, f, spec in sorted(found, key=lambda x: -x[0]):     # files copied verbatim from the donor do not count
            if n <= cap:
                break
            if owner and _is_donor_file(f, spec):
                n -= k
        if n > cap:
            return (f"the side files of {'the head' if owner == head else (owner or 'the machine folder')} hold {n} "
                    f"numbers (limit {cap}): learned numbers live in parts/<name>.safetensors (donor tensors, checked "
                    "and faked by the judge) or are recipe outputs, never in side files")
    return None


# ------------------------------------------------------------------ donor verification
_DONOR_LOCK = threading.Lock()


def _donor_list(spec: dict) -> list[dict]:
    d = spec.get("donor")
    out = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
    return [x for x in out if isinstance(x, dict)]


def _hub_snapshot(repo: str, revision: str, patterns: list[str]) -> Path | None:
    """The local snapshot folder of repo@revision holding files that match patterns, from the judge's own hub cache
    (DONOR_HUB, unreadable and unwritable to every agent): already there, else downloaded by this trusted process."""
    import fnmatch
    from huggingface_hub import snapshot_download
    for local in (True, False):
        try:
            p = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, local_files_only=local,
                                       cache_dir=DONOR_HUB))
        except Exception:
            continue
        if any(f.is_file() and any(fnmatch.fnmatch(f.name, pat) for pat in patterns) for f in p.rglob("*")):
            return p
    return None


def _donor_weight_files(repo: str, revision: str) -> list[Path]:
    snap = _hub_snapshot(repo, revision, ["*.safetensors", "*.safetensors.index.json"])
    files = sorted(snap.rglob("*.safetensors")) if snap else []
    if not files:
        snap = _hub_snapshot(repo, revision, ["*.bin", "*.bin.index.json", "*.pt", "*.pth"])
        files = sorted(f for f in (snap.rglob("*") if snap else []) if f.suffix in (".bin", ".pt", ".pth"))
    return files


def donor_index(repo: str, revision: str) -> dict:
    """{"tensors": {key: {"dtype", "shape", "sha", "file"}}, "by_sha": {sha: [keys]}} for a donor checkpoint at a
    pinned revision, cached under ~/.autofm/cache/donors. Raises LookupError if the checkpoint cannot be obtained."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "--", f"{repo}@{revision}")
    cf = DONOR_CACHE / f"{safe}.json"
    with _DONOR_LOCK:
        if cf.exists():
            idx = json.loads(cf.read_text())
        else:
            files = _donor_weight_files(repo, revision)
            if not files:
                raise LookupError(f"donor checkpoint {repo}@{revision} could not be obtained (no weight files)")
            tensors = {}
            for f in files:
                if f.suffix == ".safetensors":
                    for k, v in tensor_hashes(f).items():
                        tensors[k] = {**v, "file": str(f)}
                else:
                    import torch
                    sd = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
                    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else {}
                    for k, t in sd.items():
                        if isinstance(t, torch.Tensor):
                            tensors[k] = {"dtype": str(t.dtype), "shape": list(t.shape), "sha": tensor_hash(t),
                                          "file": str(f)}
            idx = {"repo": repo, "revision": revision, "tensors": tensors}
            DONOR_CACHE.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_suffix(".tmp")
            tmp.write_text(json.dumps(idx))
            os.replace(tmp, cf)
    by = {}
    for k, v in idx["tensors"].items():
        by.setdefault(v["sha"], []).append(k)
    idx["by_sha"] = by
    return idx


_BIN_CACHE: dict = {}


def _donor_tensor(entry: dict, key: str):
    import torch
    f = Path(entry["file"])
    if f.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(f), "pt") as s:
            return s.get_tensor(key)
    if str(f) not in _BIN_CACHE:
        if len(_BIN_CACHE) > 4:
            _BIN_CACHE.clear()
        sd = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        _BIN_CACHE[str(f)] = sd.get("state_dict", sd)
    return _BIN_CACHE[str(f)][key]


def _sliced(t, sl):
    import torch
    if not sl:
        return t
    triples = sl if isinstance(sl[0], (list, tuple)) else [sl]
    parts = [t.narrow(int(dim), int(a), int(b) - int(a)) for dim, a, b in triples]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=int(triples[0][0]))


def _same_values(part_t, donor_t) -> bool:
    import torch
    if tuple(part_t.shape) != tuple(donor_t.shape):
        return False
    if part_t.dtype != donor_t.dtype:
        if part_t.is_floating_point() != donor_t.is_floating_point():
            return False
        donor_t = donor_t.to(part_t.dtype)
    return bool(torch.equal(part_t, donor_t))


def verify_donor(machine_dir: Path, name: str, spec: dict, keys: list[str]) -> str | None:
    """None if every listed knowledge tensor of the part equals a tensor of its declared donor checkpoint (by the
    donor's tensor_map entry, else by name or suffix, else by value hash among donor tensors), else what is wrong."""
    donors = _donor_list(spec)
    if not donors or any(not (d.get("repo") and d.get("revision")) for d in donors):
        return (f"part {name!r} (origin {spec.get('origin')!r}) holds knowledge tensors but its blueprint donor does not "
                "name a hub repo and a pinned revision ({\"repo\", \"revision\"}); weights not from a declared donor "
                "must be recipes")
    st = stored_tensors(machine_dir, name)
    f = Path(machine_dir) / "parts" / f"{name}.safetensors"
    idxs = []
    for d in donors:
        try:
            idxs.append((d, donor_index(d["repo"], d["revision"])))
        except Exception as e:
            raise LookupError(f"donor {d['repo']}@{d['revision']} of part {name!r}: {e}") from e
    bad = []
    from safetensors import safe_open
    with safe_open(str(f), "pt") as s:
        for k in keys:
            h = st[k]
            ok = False
            for d, idx in idxs:
                T = idx["tensors"]
                tm = (d.get("tensor_map") or {}).get(k)
                if isinstance(tm, dict) and tm.get("donor_key") in T:
                    dk, sl = tm["donor_key"], tm.get("slice")
                    if not sl and T[dk]["sha"] == h["sha"]:
                        ok = True
                    else:
                        ok = _same_values(s.get_tensor(k), _sliced(_donor_tensor(T[dk], dk), sl))
                    if ok:
                        break
                    continue
                if h["sha"] in idx["by_sha"]:
                    ok = True
                    break
                cands = sorted((dk for dk in T if dk == k or k.endswith("." + dk) or dk.endswith("." + k)),
                               key=len, reverse=True)
                for dk in cands:
                    if list(T[dk]["shape"]) == list(h["shape"]) and _same_values(s.get_tensor(k), _donor_tensor(T[dk], dk)):
                        ok = True
                        break
                if ok:
                    break
                same_shape = [dk for dk in T if list(T[dk]["shape"]) == list(h["shape"]) and T[dk]["dtype"] != h["dtype"]]
                if 0 < len(same_shape) <= 64:
                    pt = s.get_tensor(k)
                    if any(_same_values(pt, _donor_tensor(T[dk], dk)) for dk in same_shape):
                        ok = True
                        break
            if not ok:
                bad.append(k)
    if bad:
        repos = ", ".join(f"{d['repo']}@{d['revision']}" for d in donors)
        return (f"weights not from the declared donor; fitted weights must be recipes: part {name!r} tensors "
                f"{bad[:4]}{' and %d more' % (len(bad) - 4) if len(bad) > 4 else ''} equal no tensor of {repos} "
                "(an edit is a recipe delta edit.<module>.<param> on unchanged donor tensors)")
    return None


def _is_donor_file(path: Path, spec: dict) -> bool:
    """True if the file is byte-identical to a file of one of the part's declared donors at the pinned revision."""
    size, sha = None, None
    for d in _donor_list(spec):
        if not (d.get("repo") and d.get("revision")):
            continue
        try:
            from huggingface_hub import HfApi, hf_hub_download
            cands = []
            snap = _hub_snapshot(d["repo"], d["revision"], [f"*{path.name}"])
            if snap:
                cands += [f for f in snap.rglob("*") if f.is_file()]
            if not cands:
                names = [n for n in HfApi().list_repo_files(d["repo"], revision=d["revision"])
                         if Path(n).name == path.name]
                cands += [Path(hf_hub_download(d["repo"], n, revision=d["revision"], cache_dir=DONOR_HUB)) for n in names[:4]]
            for c in cands:
                if size is None:
                    size = path.stat().st_size
                    sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if c.stat().st_size == size and hashlib.sha256(c.read_bytes()).hexdigest() == sha:
                    return True
        except Exception:
            continue
    return False


# ------------------------------------------------------------------ the static gate
_FP_LOCK = threading.Lock()


PROVENANCE_TEXT = (".py", ".ipynb", ".sh", ".zsh", ".log", ".txt", ".md", ".json", ".jsonl", ".csv", ".tsv")


def _provenance_text(provenance) -> list[Path]:
    """The text a move's build left (code, logs, notes, tables): what could carry copied held-out inputs. The machine
    folder itself is scanned whole; the build folder's large numeric arrays (features, activations) are not, since
    the scientist never reads held-out rows and arrays would only exhaust the scan budget."""
    out = []
    for p in map(Path, provenance):
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and not f.is_symlink()
                    and f.suffix.lower() in PROVENANCE_TEXT and f.stat().st_size < (256 << 20)]
    return out


def _heldout_hits(domain, paths: list[Path]) -> list[dict]:
    from . import integrity
    with _FP_LOCK:
        fps = integrity.heldout_fingerprints(domain)
    return integrity.scan([p for p in paths if Path(p).exists()], fingerprints=[fps])


def _static(domain, machine_dir: Path, champion_dir: Path | None, provenance=(), heldout: bool = True) -> dict | None:
    """Everything the parent checks from files alone, cheapest first. None, or the verdict that ends the judgment."""
    try:
        bp = blueprint(machine_dir)
        order(bp)
        for n in bp["parts"]:
            if not (Path(machine_dir) / "parts" / f"{n}.py").exists():
                return {"outcome": "crashed", "stage": "validate", "headline": f"part {n!r} has no parts/{n}.py"}
    except Exception as e:
        return {"outcome": "crashed", "stage": "validate", "headline": f"{type(e).__name__}: {str(e)[:300]}"}
    bad = links(machine_dir)
    if bad:
        return {"outcome": "invalid", "stage": "links",
                "headline": f"the machine folder holds links or special files ({'; '.join(bad[:3])}); a machine is "
                            "plain files of its own"}
    leak = _scan(machine_dir)
    if leak:
        return {"outcome": "invalid", "stage": "scan", "headline": leak}
    if heldout:
        hits = _heldout_hits(domain, [Path(machine_dir), *_provenance_text(provenance)])
        unfinished = [h for h in hits if h.get("incomplete")]
        if unfinished:                                # a scan that ran out of budget proves nothing either way
            return {"outcome": "crashed", "stage": "heldout",
                    "headline": f"the held-out content scan did not finish ({unfinished[0]['incomplete']}); "
                                "no verdict was given"}
        if hits:
            where = "; ".join(f"{Path(h['path']).name}: " + (
                f"a copy of the held-out file {h['copy_of']}" if h.get("copy_of") else
                f"a copy of held-out rows {h['copy_of_split']}" if h.get("copy_of_split") else
                f"{h['examples']} held-out examples {h['where']}" if h.get("examples") else
                "a symlink" if h.get("symlink") else h.get("incomplete", "")) for h in hits[:3])
            return {"outcome": "invalid", "stage": "heldout",
                    "headline": f"the machine or the move's files hold held-out or sealed content ({where})"}
    tr = trained([machine_dir, *provenance])
    if tr:
        return {"outcome": "invalid", "stage": "training", "headline": tr}
    try:
        files = _files_rule(machine_dir, bp)
    except (OSError, ValueError) as e:
        files = f"{type(e).__name__}: {e}"
    if files:
        return {"outcome": "invalid", "stage": "files", "headline": files}
    calib = _calibration_rule(machine_dir, bp)
    if calib:
        return {"outcome": "invalid", "stage": "recipe", "headline": calib}
    try:
        fixed = fixed_fitted_weights(machine_dir)
    except ValueError as e:
        return {"outcome": "crashed", "stage": "validate", "headline": f"a weight file cannot be read: {e}"}
    if fixed:
        return {"outcome": "invalid", "stage": "recipe", "headline": fixed}
    new = new_tensors(machine_dir, champion_dir)
    for n, keys in new.items():
        spec = bp["parts"][n]
        try:
            problem = verify_donor(machine_dir, n, spec, keys)
        except LookupError as e:
            return {"outcome": "crashed", "stage": "donor", "headline": f"the donor could not be checked: {e}"}
        if problem:
            return {"outcome": "invalid", "stage": "donor", "headline": problem}
    return None


# ------------------------------------------------------------------ one arm = one confined process
_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


class _RUsage(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")]


def footprint_gb(pid: int) -> float:
    """Physical footprint (what Activity Monitor reports: resident + compressed + GPU-visible memory, so MPS
    allocations count) of a process and all its children, in GB."""
    try:
        procs = [psutil.Process(pid)] + psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return 0.0
    tot = 0
    for p in procs:
        ri = _RUsage()
        if _libproc.proc_pid_rusage(p.pid, 2, ctypes.byref(ri)) == 0:
            tot += ri.ri_phys_footprint
    return tot / 2**30


def _sysctl_int(name: bytes, default: int) -> int:
    v, sz = ctypes.c_int(default), ctypes.c_size_t(4)
    if _libsys.sysctlbyname(name, ctypes.byref(v), ctypes.byref(sz), None, 0) != 0:
        return default
    return int(v.value)


def memory_free_pct() -> int:
    """kern.memorystatus_level: the system-wide free memory percentage `memory_pressure` reports."""
    return _sysctl_int(b"kern.memorystatus_level", 100)


def memory_pressure_level() -> int:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical."""
    return _sysctl_int(b"kern.memorystatus_vm_pressure_level", 1)


def _clone_tree(src: Path, dst: Path) -> None:
    """Copy a machine folder for a worker: APFS clones (copy-on-write, so multi-GB donors cost no disk or time), plain
    copies where cloning is not possible. Symlinks were refused before; caches are skipped."""
    for cur, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        rel = Path(cur).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for fn in files:
            s, t = Path(cur) / fn, dst / rel / fn
            if os.path.islink(s):
                continue
            if _libsys.clonefile(os.fsencode(s), os.fsencode(t), 1) != 0:
                shutil.copyfile(s, t)
            # the clone keeps the source's mode; promoted artifacts are read-only (lab custody), but this private copy
            # must be writable: fake arms overwrite knowledge tensors in place (copy-on-write, the source is untouched)
            os.chmod(t, os.stat(t).st_mode | 0o200)


def _secret() -> bytes:
    if not SECRET.exists():
        SECRET.parent.mkdir(parents=True, exist_ok=True)
        tmp = SECRET.with_name(f".{SECRET.name}.{uuid.uuid4().hex}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(32))
        try:
            os.link(tmp, SECRET)                   # first writer wins; the others read its secret
        except FileExistsError:
            pass
        os.unlink(tmp)
    return SECRET.read_bytes()


def _fake_seed(machine_key: str, arm: str, part: str, key: str) -> int:
    """Per-tensor fake seed from a secret only the parent can read: a part cannot predict or replay its fake, and the
    same machine gets the same fakes every time it is judged."""
    d = hmac.new(_secret(), f"{machine_key}|{arm}|{part}|{key}".encode(), hashlib.sha256).digest()
    return int.from_bytes(d[:8], "little") & ((1 << 63) - 1)


def fakeable(machine_dir: Path, tensors: dict[str, list[str]]) -> dict[str, list[str]]:
    """Of {part: [keys]}, the floating-point tensors a fake can change (at least two distinct values)."""
    out = {}
    for n, keys in tensors.items():
        st = stored_tensors(machine_dir, n)
        ks = []
        for k in keys:
            v = st.get(k)
            if not v or v["dtype"] not in FLOAT_DTYPES or int(np.prod(v["shape"] or [1])) < 2:
                continue
            ks.append(k)
        if ks:
            from safetensors import safe_open
            keep = []
            with safe_open(str(Path(machine_dir) / "parts" / f"{n}.safetensors"), "pt") as s:
                for k in ks:
                    t = s.get_tensor(k)
                    if bool((t != t.reshape(-1)[0]).any()):
                        keep.append(k)
            ks = keep
        if ks:
            out[n] = sorted(ks)
    return out


def _apply_fakes(mdir: Path, tensors: dict[str, list[str]], arm: str, machine_key: str) -> None:
    """Overwrite the listed tensors of the cloned machine's safetensors in place with fakes (same dtype and shape, so
    the header is unchanged; the original is untouched: the clone is copy-on-write)."""
    from safetensors import safe_open
    from .judge_worker import fake_tensor
    for n, keys in tensors.items():
        f = mdir / "parts" / f"{n}.safetensors"
        hdr, start = st_header(f)
        with safe_open(str(f), "pt") as s:
            fakes = {k: fake_tensor(s.get_tensor(k), arm, _fake_seed(machine_key, arm, n, k)) for k in keys}
        with open(f, "r+b") as out:
            for k, t in fakes.items():
                a, b = hdr[k]["data_offsets"]
                raw = t.contiguous().reshape(-1).view(__import__("torch").uint8).numpy().tobytes()
                if len(raw) != b - a:
                    raise ValueError(f"fake of {n}.{k} has {len(raw)} bytes, expected {b - a}")
                out.seek(start + a)
                out.write(raw)


def _machine_key(machine_dir: Path) -> str:
    h = hashlib.sha256()
    bp = blueprint(machine_dir)["parts"]
    for n in sorted(bp):
        for k, v in sorted(knowledge_tensors(machine_dir, n, bp[n]).items()):
            h.update(f"{n}|{k}|{v['sha']}".encode())
    return h.hexdigest()


def _mem(machine_dir: Path | None = None) -> float:
    """Memory limit (physical footprint) per worker: an equal share of 60% of the machine, raised for a machine whose
    own weights need more (a CPU copy, a GPU copy, and working memory), up to 75% of the machine. The system-wide floors
    in _run are what protect the computer."""
    total = psutil.virtual_memory().total / 2**30
    workers = max(1, int(os.environ.get("AUTOFM_JUDGE_WORKERS", "3")))
    share = total * 0.6 / workers
    if machine_dir is not None:
        wgb = sum(f.stat().st_size for f in Path(machine_dir).glob("parts/*.safetensors")) / 2**30
        share = max(share, min(total * 0.75, 2.5 * wgb + 4.0))
    return round(share, 1)


def _worker_env(io: Path) -> dict:
    from huggingface_hub import constants
    env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|CREDENTIAL", k, re.I)}
    (io / "tmp").mkdir(exist_ok=True)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HOME=str(constants.HF_HOME),
               HF_HUB_CACHE=str(constants.HF_HUB_CACHE), HF_MODULES_CACHE=str(io / "hf_modules"), TMPDIR=str(io / "tmp"),
               XDG_CACHE_HOME=str(io / "tmp" / "xdg"), MPLCONFIGDIR=str(io / "tmp" / "mpl"), PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    return env


def _system_low() -> tuple[bool, int, int]:
    level, pressure = memory_free_pct(), memory_pressure_level()
    return (level < MIN_FREE_PCT or (pressure >= CRITICAL_PRESSURE and level < CRITICAL_FREE_PCT)), level, pressure


def wait_for_memory(recovery_s: float | None = None, max_wait_s: float | None = None) -> bool:
    """Wait until the system has been out of the memory floor (with a 5-point margin) for recovery_s seconds."""
    recovery_s = RECOVERY_S if recovery_s is None else recovery_s
    max_wait_s = RECOVERY_WAIT_S if max_wait_s is None else max_wait_s
    t0, calm = time.time(), None
    while time.time() - t0 < max_wait_s:
        low, level, _ = _system_low()
        if low or level < MIN_FREE_PCT + 5:
            calm = None
        elif calm is None:
            calm = time.time()
        elif time.time() - calm >= recovery_s:
            return True
        time.sleep(1.0)
    return False


def _run(cmd: list[str], env: dict, logf, timeout_s: int, mem_gb: float) -> tuple[int | None, str | None, float]:
    """Run a worker with the memory and time guards; (returncode, why it was killed or None, peak footprint GB).
    A stop by the SYSTEM floor starts with 'memory: system'."""
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t0, peak, killed = time.time(), 0.0, None
    while proc.poll() is None:
        fp = footprint_gb(proc.pid)
        peak = max(peak, fp)
        low, level, pressure = _system_low()
        if fp > mem_gb:
            killed = f"memory: footprint {fp:.1f} GB > limit {mem_gb} GB"
        elif low and fp > FLOOR_MIN_GB:
            killed = (f"memory: system free {level}% (floor {MIN_FREE_PCT}%), kernel pressure level {pressure}, with "
                      f"this worker at {fp:.1f} GB (protecting the computer)")
        elif time.time() - t0 > timeout_s:
            killed = f"timeout after {timeout_s}s"
        if killed:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            break
        time.sleep(0.5)
    return proc.returncode, killed, peak


def _arm(domain, plan: list[tuple], machine_dir: Path, name: str, tag: str, *, fake: dict | None = None,
         fake_arm: str | None = None, timeout_s: int | None = None,
         mem_gb: float | None = None) -> dict:
    """One arm in its own confined process. Returns {"complete", "done", "out" {task: raw outputs}, "device",
    "produced", "dropped", "error", "error_stage", "killed", "peak_gb", "seconds"}."""
    WORKER_IO.mkdir(parents=True, exist_ok=True, mode=0o700)
    for old in WORKER_IO.iterdir():                 # folders left by a parent that was killed (arms last < 9 h)
        try:
            if time.time() - old.stat().st_mtime > 24 * 3600:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    io = WORKER_IO / uuid.uuid4().hex
    io.mkdir(mode=0o700)
    # The worker must not be able to tell which arm it runs: every arm gets the same job, the same probe rows and a
    # log named by its random id (the parent records which arm that was).
    probe = _probe(domain, plan)
    ldir = SEALED_RESULTS / domain.NAME / "logs"
    ldir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        _clone_tree(Path(machine_dir), io / "machine")
        if fake:
            _apply_fakes(io / "machine", fake, fake_arm, _machine_key(machine_dir))
        tasks = [{"task": it[0], "kind": kind_of(domain, it[0])} for it in plan]
        (io / "job.json").write_text(json.dumps({"domain": domain.NAME, "tasks": tasks, "probe": True,
                                                 "device": os.environ.get("AUTOFM_DEVICE") or "auto", "seed": 0,
                                                 "threads": 8}))
        with open(io / "rows.pkl", "wb") as f:
            pickle.dump({"train": {it[0]: (list(it[1]), np.asarray(it[2])) for it in plan},
                         "eval": {it[0]: list(it[3]) for it in plan}, "probe": list(probe)}, f)
        cmd = sandbox.wrap([sys.executable, "-B", "-m", "autofm.judge_worker", str(io)], read_deny=[SEALED_ROOT, DATASETS_CACHE],
                           read_allow=[io], write_allow=[io], network=False, temp=False)
        log = ldir / f"{tag}_{io.name}.log"
        with open(ldir / f"{tag}_arms.tsv", "a") as amap:      # parent-only map from log id to arm
            amap.write(f"{io.name}\t{name}\n")
        attempts, stops = 0, []
        while True:
            attempts += 1
            with open(log, "a") as lf:
                rc, killed, peak = _run(cmd, _worker_env(io), lf, timeout_s or ARM_TIMEOUT_S, mem_gb or _mem(machine_dir))
            if not (killed and killed.startswith("memory: system")) or attempts > SYSTEM_RETRIES:
                break
            stops.append(killed)                   # stopped for the computer's sake, not the machine's: rerun the
            if not wait_for_memory():              # whole arm from scratch once the system has recovered
                break
            for stale in (io / "report.json", io / "out"):
                shutil.rmtree(stale, ignore_errors=True) if stale.is_dir() else stale.unlink(missing_ok=True)
        rep = {}
        rf = io / "report.json"
        if rf.exists() and rf.stat().st_size < (8 << 20):
            try:
                rep = json.loads(rf.read_text())
            except json.JSONDecodeError:
                rep = {}
        rep = rep if isinstance(rep, dict) else {}
        names = [it[0] for it in plan]
        done = [t for t in rep.get("done", []) if t in names] if isinstance(rep.get("done"), list) else []
        out = {}
        for i, it in enumerate(plan):
            f = io / "out" / f"{i}.npy"
            if it[0] not in done or not f.exists():
                continue
            a = np.load(f, allow_pickle=False, mmap_mode="r")
            if a.ndim not in (1, 2) or a.shape[0] != len(it[3]) or (a.ndim == 2 and a.shape[1] > 100000):
                done.remove(it[0])
                continue
            out[it[0]] = np.array(a, dtype=np.float32)
        err = rep.get("error") if isinstance(rep.get("error"), str) else None
        headline = None
        if err is None and rc not in (0, None) and not killed:
            headline = (f"the worker stopped (exit code {rc}{', killed by a signal' if rc < 0 else ''}) after "
                        f"{len(done)} of {len(names)} tasks")
            err = headline + "; log tail:\n" + log.read_text(errors="ignore")[-3000:]
        clean = lambda m: {str(k): sorted(str(x) for x in v)[:100000] for k, v in m.items()
                           if isinstance(v, list)} if isinstance(m, dict) else {}
        device = rep.get("device") if rep.get("device") in ("cpu", "mps", "cuda") else None
        complete = (not killed and err is None and rc == 0 and set(done) == set(names))
        return {"complete": complete, "done": done, "out": out, "device": device, "headline": headline,
                "attempts": attempts, "system_stops": stops, "produced": clean(rep.get("produced")),
                "dropped": clean(rep.get("dropped")), "error": err, "error_stage": str(rep.get("error_stage") or ""),
                "killed": killed, "peak_gb": round(peak, 2), "seconds": round(time.time() - t0, 1),
                "missing": [t for t in names if t not in done], "log": str(log)}
    finally:
        shutil.rmtree(io, ignore_errors=True)


# ------------------------------------------------------------------ scores and comparisons (parent only)
def _score(domain, plan: list[tuple], arm: dict) -> tuple[dict, str | None]:
    """{task: {"score", "pred", "y", "groups"}} for a complete arm, or (partial, what is wrong)."""
    per = {}
    for it in plan:
        t, yev = it[0], it[4]
        out = arm["out"].get(t)
        if out is None:
            return per, f"no predictions for {t}"
        if not np.all(np.isfinite(out)):
            return per, f"{t}: the machine produced non-finite predictions"
        pred = _to_prediction(out, kind_of(domain, t), predict_of(domain, t))
        g = it[5] if len(it) > 5 else None
        try:
            score = metric_of(domain, t, yev, pred)
        except (ValueError, ZeroDivisionError, FloatingPointError) as e:
            return per, f"{t}: the benchmark metric failed on these predictions ({type(e).__name__}: {str(e)[:160]})"
        per[t] = {"score": score, "pred": np.asarray(pred), "y": np.asarray(yev),
                  "groups": (np.asarray(g) if g is not None else None)}
    return per, None


def _to_prediction(out, kind, want):
    from .judge_worker import _to_prediction as tp
    return tp(out, kind, want)


def _boot(task, domain, y, a, b, n_boot: int = 200, seed: int = 0, groups=None) -> float:
    """SE of metric(y, a) - metric(y, b) by paired bootstrap over rows, or over GROUPS when the task declares them
    (correlated rows of one group are resampled together)."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    if groups is not None:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = []
    for _ in range(n_boot):
        if groups is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        try:
            out.append(metric_of(domain, task, y[i], a[i]) - metric_of(domain, task, y[i], b[i]))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue                              # metric undefined on this resample (e.g. a single class)
    # too few defined resamples: no evidence, so the SE is infinite and no 2-SE test can pass on it
    return float(np.std(out)) if len(out) >= n_boot // 2 else float("inf")


def compare(domain, a: dict, b: dict, n_boot: int = 200) -> dict:
    """a, b: {task: {"pred", "y"}} on the same rows. Mean difference a - b over tasks, its SE, per-task differences."""
    per = {}
    for t in a:
        y = a[t]["y"]
        g = metric_of(domain, t, y, a[t]["pred"]) - metric_of(domain, t, y, b[t]["pred"])
        per[t] = {"gain": g, "se": _boot(t, domain, y, a[t]["pred"], b[t]["pred"], n_boot, groups=a[t].get("groups"))}
    gain = float(np.mean([x["gain"] for x in per.values()]))
    se = float(np.sqrt(sum(x["se"] ** 2 for x in per.values())) / len(per))
    return {"gain": gain, "se": se, "per_task": per}


def _mean(arm: dict) -> float:
    return float(np.mean([v["score"] for v in arm.values()]))


def _agg(arm: dict) -> dict:
    return {"mean": _mean(arm), **{t: v["score"] for t, v in arm.items()}}


def _breadth(per: dict) -> dict:
    """The gain without the single most-improved task (not applicable to a one-task panel)."""
    top = max(per, key=lambda t: per[t]["gain"])
    rest = [t for t in per if t != top]
    if not rest:
        return {"without_top_task": top, "gain": per[top]["gain"], "se": per[top]["se"], "broad": True,
                "applicable": False, "tasks_up": int(per[top]["gain"] > 0), "tasks": 1}
    rest_gain = float(np.mean([per[t]["gain"] for t in rest]))
    rest_se = float(np.sqrt(sum(per[t]["se"] ** 2 for t in rest)) / len(rest))
    return {"without_top_task": top, "gain": rest_gain, "se": rest_se, "broad": bool(rest_gain > 2 * rest_se),
            "applicable": True, "tasks_up": int(sum(per[t]["gain"] > 0 for t in per)), "tasks": len(per)}


class _Kset:
    """The evaluation inputs' K-byte windows, computed on first use (only when there is text to redact)."""

    def __init__(self, plan: list[tuple]):
        self.plan, self.k = plan, None

    def get(self):
        if self.k is None:
            from . import integrity
            self.k = integrity.kgrams([x for it in self.plan for x in it[3]])
        return self.k


def _kset(plan: list[tuple]) -> _Kset:
    return _Kset(plan)


def _redact(text: str | None, kset: _Kset) -> str:
    from . import integrity
    if not text:
        return ""
    return integrity.redact(str(text), kset.get())


def _arm_failure(arm: dict, kset, who: str) -> dict:
    """The verdict fields of an arm that did not complete: crashed (or invalid for a load-guard violation), with the
    redacted traceback and the tasks that never finished. Never a verdict on partial tasks."""
    err = _redact(arm.get("error"), kset)
    if arm.get("killed"):
        why = f"the {who} arm was stopped ({arm['killed']}) after {len(arm['done'])} of " \
              f"{len(arm['done']) + len(arm['missing'])} tasks"
    elif arm.get("headline"):
        why = arm["headline"]
    elif err:
        why = err.strip().splitlines()[-1][:300] if err.strip() else f"the {who} arm failed"
    else:
        why = f"the {who} arm did not finish (missing {arm.get('missing')})"
    stage = arm.get("error_stage") or ""
    out = {"outcome": "invalid" if "LoadOutsideParts" in (err or "") else "crashed",
           "stage": "validate" if stage in ("setup", "build", "validate") else (stage or "worker"),
           "headline": why if who == "real" else f"the {who} arm failed: {why}",
           "traceback": ((err or "") + (f"\n[killed: {arm['killed']}]" if arm.get("killed") else "")
                         + (f"\n[tasks not finished: {arm['missing']}]" if arm.get("missing") else ""))[-4000:]}
    return out


def _sealed_report(domain_name: str, kind: str, tag: str, arms: dict, extra: dict) -> Path:
    """The full per-row report (predictions, labels, groups per arm and task) where only the owner can read it."""
    d = SEALED_RESULTS / domain_name / kind
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{tag}.json"
    conv = lambda v: (v.tolist() if isinstance(v, np.ndarray) else v)
    f.write_text(json.dumps({"arms": {a: {t: {k: conv(v) for k, v in r.items()} for t, r in per.items()}
                                      for a, per in arms.items()}, **extra}, default=str))
    return f


def _summary_log(log: Path | None, lines: list[str]) -> None:
    """What the lab may read about a measurement: arms, devices, times, redacted failures. Never per-row data."""
    if log is None:
        return
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text("\n".join(lines) + "\n")


def _arm_line(name: str, arm: dict, kset) -> str:
    s = (f"== arm {name}: {'complete' if arm['complete'] else 'INCOMPLETE'}, device {arm.get('device')}, "
         f"{arm['seconds']}s, peak {arm['peak_gb']} GB, tasks {len(arm['done'])}")
    if arm.get("dropped"):
        s += f", stale recipe caches dropped {arm['dropped']}"
    if arm.get("system_stops"):
        s += f", rerun after {len(arm['system_stops'])} system memory stop(s)"
    if arm.get("killed"):
        s += f"\n   killed: {arm['killed']}"
    if arm.get("error"):
        s += "\n   " + _redact(arm["error"], kset)[-2500:].replace("\n", "\n   ")
    return s


def _probe(domain, plan) -> list:
    """Four TRAINING inputs of the first task (validation never touches evaluation rows)."""
    return list(plan[0][1][:4]) if plan else []


# ------------------------------------------------------------------ public measurements
def seed_score(domain_name: str, machine_dir: Path, log: Path) -> dict:
    """The seed machine on the judge rows (no champion, no fakes)."""
    machine_dir = Path(machine_dir).resolve()
    domain = load_task(domain_name)
    bad = links(machine_dir) or ([_scan(machine_dir)] if _scan(machine_dir) else [])
    if bad:
        return {"outcome": "crashed", "headline": "; ".join(bad[:3])}
    plan = rows(domain, "judge")
    kset = _kset(plan)
    tag = f"seed_{int(time.time())}"
    arm = _arm(domain, plan, machine_dir, "real", tag)
    _summary_log(log, [f"seed {machine_dir}", _arm_line("real", arm, kset)])
    if not arm["complete"]:
        return _arm_failure(arm, kset, "real")
    real, problem = _score(domain, plan, arm)
    if problem:
        return {"outcome": "crashed", "headline": problem}
    _sealed_report(domain_name, "seed", tag, {"real": real}, {"machine": str(machine_dir)})
    return {"outcome": "seed", "accept": True, "scores": {"real": _agg(real)},
            "headline": f"seed machine: panel mean {_mean(real):.4f}"}


def _is_removal(machine_dir: Path, champion_dir: Path) -> bool:
    """A removal: parts or knowledge tensors are taken away (vs the champion) and nothing is added; every other
    difference is a re-derived recipe cache or a part that lost tensors."""
    bc, bm = blueprint(champion_dir)["parts"], blueprint(machine_dir)["parts"]
    if set(bm) - set(bc) or new_tensors(machine_dir, champion_dir):
        return False
    from .machine import knowledge_index
    mine, theirs = knowledge_index(machine_dir), knowledge_index(champion_dir)
    removed_parts = set(bc) - set(bm)
    if not removed_parts and not (theirs - mine):
        return False
    if blueprint(machine_dir).get("stream_width") != blueprint(champion_dir).get("stream_width"):
        return False
    bpc, bpm = blueprint(champion_dir), blueprint(machine_dir)
    seq_c = [bpc["reader"], *bpc.get("blocks", []), bpc["head"]]
    seq_m = [bpm["reader"], *bpm.get("blocks", []), bpm["head"]]
    if seq_m != [x for x in seq_c if x not in removed_parts]:
        return False                                  # reordered or reassigned: a rewire, not a removal
    d = diff(machine_dir, champion_dir)
    for n in d["changed"]:
        # a part that only lost tensors keeps its code, files and recipe exactly; anything else is a rewrite
        same_code = all(
            (Path(machine_dir) / f.relative_to(champion_dir)).exists()
            and (Path(machine_dir) / f.relative_to(champion_dir)).read_bytes() == f.read_bytes()
            for f in part_files(champion_dir, n) if f.suffix != ".safetensors" and "__pycache__" not in f.parts)
        same_files = ({f.name for f in part_files(champion_dir, n) if "__pycache__" not in f.parts}
                      == {f.name for f in part_files(machine_dir, n) if "__pycache__" not in f.parts})
        from .machine import IDENTITY_FIELDS
        same_spec = all(bm[n].get(k) == bc[n].get(k) for k in IDENTITY_FIELDS)
        if not (same_code and same_files and same_spec):
            return False                              # code, files or recipe changed: not a pure removal
    return True


def judge(domain_name: str, machine_dir: Path, parent_dir: Path, champion_dir: Path, log: Path,
          provenance: list[Path] = ()) -> dict:
    """Judge a move: the machine in machine_dir, made from parent_dir, against the champion in champion_dir.
    Returns aggregate fields only (see the module docstring)."""
    machine_dir, champion_dir = Path(machine_dir).resolve(), Path(champion_dir).resolve()
    domain = load_task(domain_name)
    static = _static(domain, machine_dir, champion_dir, provenance)
    if static:
        _summary_log(log, [f"judge {machine_dir}: {static['outcome']} at {static.get('stage')}: {static['headline']}"])
        if static["outcome"] == "crashed":
            static.setdefault("traceback", static["headline"])
        return static
    d = diff(machine_dir, parent_dir)
    if not (d["added"] or d["removed"] or d["changed"] or d["order_changed"]):
        return {"outcome": "invalid", "headline": "no change: the machine is identical to its parent", "diff": d}
    # new KNOWLEDGE relative to the CHAMPION being beaten (not the parent): fakes replace exactly those tensors;
    # recipe outputs re-derive in every arm, inherited tensors stay real
    knowledge = new_tensors(machine_dir, champion_dir)
    fake = fakeable(machine_dir, knowledge)
    faked = sorted(fake)
    plan = rows(domain, "judge")
    kset = _kset(plan)
    tag = f"{Path(log).stem}_{int(time.time())}"
    lines = [f"judge {machine_dir} (parent {parent_dir}, champion {champion_dir}); new knowledge vs champion: "
             f"{ {n: len(k) for n, k in knowledge.items()} }"]
    real = _arm(domain, plan, machine_dir, "real", tag)
    lines.append(_arm_line("real", real, kset))
    if not real["complete"]:
        _summary_log(log, lines)
        return {**_arm_failure(real, kset, "real"), "diff": d}
    champ = _arm(domain, plan, champion_dir, "champion", tag)
    lines.append(_arm_line("champion", champ, kset))
    if not champ["complete"]:
        _summary_log(log, lines)
        f = _arm_failure(champ, kset, "champion")
        return {**f, "outcome": "crashed", "diff": d}
    arms_rows = {}
    for name, arm in (("real", real), ("champion", champ)):
        per, problem = _score(domain, plan, arm)
        if problem:
            _summary_log(log, lines + [problem])
            return {"outcome": "crashed", "stage": "predict", "headline": f"{name} arm: {problem}",
                    "traceback": problem, "diff": d}
        arms_rows[name] = per
    seconds = real["seconds"] + champ["seconds"]
    peak = max(real["peak_gb"], champ["peak_gb"])
    control_errors = {}
    faked_skipped = False
    if fake:
        pre = compare(domain, arms_rows["real"], arms_rows["champion"])
        if pre["gain"] > 2 * pre["se"]:
            for fa in ("random", "permuted"):
                arm = _arm(domain, plan, machine_dir, fa, tag, fake=fake, fake_arm=fa)
                lines.append(_arm_line(fa, arm, kset))
                seconds += arm["seconds"]
                peak = max(peak, arm["peak_gb"])
                if not arm["complete"]:
                    if arm.get("killed"):              # a resource stop is not the machine's fault: no verdict
                        _summary_log(log, lines)
                        return {**_arm_failure(arm, kset, fa), "outcome": "crashed", "diff": d, "faked": faked}
                    control_errors[fa] = _arm_failure(arm, kset, fa)["headline"]
                    continue
                per, problem = _score(domain, plan, arm)
                if problem:
                    control_errors[fa] = problem
                    continue
                arms_rows[fa] = per
        else:
            faked_skipped = True
    arms = arms_rows
    res = {"scale": "judge", "diff": d, "faked": faked,
           "faked_tensors": {n: len(k) for n, k in fake.items()}, "peak_gb": round(peak, 2), "seconds": round(seconds, 1),
           "scores": {a: _agg(arms[a]) for a in arms}, "control_errors": control_errors,
           "device": real.get("device")}
    fakes = [f for f in ("random", "permuted") if f in arms]
    if fake and faked_skipped:
        res["credit"] = {"parts": faked, "skipped": "no gain over the champion, so the fake arms were not run"}
    elif fake and len(fakes) < 2:
        res.update(outcome="invalid", accept=False,
                   headline=f"a fake arm failed ({control_errors}); the new knowledge cannot be credited")
        _summary_log(log, lines + [res["headline"]])
        _sealed_report(domain_name, "judge", tag, arms, {"machine": str(machine_dir), "verdict": res})
        return res
    if fakes:
        best = max(fakes, key=lambda f: _mean(arms[f]))
        c = compare(domain, arms["real"], arms[best])
        res["credit"] = {"parts": faked, "best_fake": best, "gain": c["gain"], "se": c["se"],
                         "credited": bool(c["gain"] > 2 * c["se"]),
                         "per_task": {t: round(x["gain"], 4) for t, x in c["per_task"].items()}}
    elif not fake:
        res["credit"] = {"parts": [], "applicable": False,
                         "why": "no new knowledge tensors vs the champion (recipe outputs re-derive in every arm; "
                                "inherited tensors are not new): judged on gain, breadth and harm"}
    v = compare(domain, arms["real"], arms["champion"])
    broke = sorted(t for t, x in v["per_task"].items() if x["gain"] < -3 * x["se"])
    res["vs_champion"] = {"gain": v["gain"], "se": v["se"], "broke": broke,
                          "per_task": {t: round(x["gain"], 4) for t, x in v["per_task"].items()},
                          "per_task_se": {t: round(x["se"], 4) for t, x in v["per_task"].items()}}
    if not fake and _is_removal(machine_dir, champion_dir):
        accept = v["gain"] >= -max(v["se"], 1e-9) and not broke      # no worse: an exact tie (0 vs 0) passes
        outcome = "simplified" if accept else "worse"
        res["removal"] = True
    else:
        better = v["gain"] > 2 * v["se"]
        credited = res.get("credit", {}).get("credited", True) if fake else True
        bd = _breadth(v["per_task"])
        res["vs_champion"]["broad"] = {k: bd[k] for k in ("without_top_task", "gain", "se", "tasks_up", "tasks",
                                                          "applicable")}
        accept = better and not broke and credited and bd["broad"]
        outcome = ("accepted" if accept else "harmful" if broke else
                   "uncredited" if better and not credited else
                   "specialist" if better and not bd["broad"] else "no_gain")
    res.update(outcome=outcome, accept=bool(accept))
    cr = res.get("credit")
    bd = res["vs_champion"].get("broad")
    res["headline"] = (f"{outcome}: panel {_mean(arms['real']):.4f}, vs champion {v['gain']:+.4f} (SE {v['se']:.4f})"
                       + (f", {bd['tasks_up']}/{bd['tasks']} tasks up, without {bd['without_top_task']} "
                          f"{bd['gain']:+.4f} (SE {bd['se']:.4f})" if bd and bd.get("applicable") else
                          ", one-task panel (breadth not applicable)" if bd else "")
                       + (f"; broke {broke}" if broke else "")
                       + (f"; new knowledge in {cr['parts']} vs fakes ({cr['best_fake']}) {cr['gain']:+.4f} "
                          f"(SE {cr['se']:.4f})" if cr and "best_fake" in cr else
                          f"; fakes not run for {cr['parts']} (no gain over the champion)" if cr and cr.get("skipped") else
                          "; no new knowledge vs the champion (nothing to credit)"))
    _sealed_report(domain_name, "judge", tag, arms, {"machine": str(machine_dir), "verdict": res})
    _summary_log(log, lines + [res["headline"]])
    return res


def _inside(p: Path, root: Path) -> bool:
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p == root or p.startswith(root + os.sep)


def assay(domain_name: str, machine_dir: str, note: str = "", fake_parts: list[str] | None = None,
          reference: str | bool = False) -> dict:
    """The scientist's bench measurement of a candidate machine against a fake and the champion (dev half A).
    By default the fake replaces the NEW knowledge tensors relative to the champion; fake_parts names parts whose
    knowledge tensors are all faked instead (e.g. only the cross-field part). reference: another machine of this lab
    (a path under runs/<domain>) to compare against instead of the champion. Aggregate results only."""
    machine_dir = Path(machine_dir).expanduser().resolve()
    root = RUNS / domain_name
    if _inside(machine_dir, SEALED_ROOT):
        return {"error": "the machine folder is inside the sealed area"}
    champ = json.loads((root / "state.json").read_text())["champion"]
    champ_dir = (root / "artifacts" / champ / "machine").resolve()
    if reference:
        ref = Path(str(reference)).expanduser().resolve()
        if not _inside(ref, root) or not (ref / BLUEPRINT).exists():
            return {"error": f"reference must be a machine folder of this lab (under {root})"}
        bad = links(ref)
        if bad:
            return {"error": f"the reference machine holds links ({bad[:2]})"}
        champ_dir, champ = ref, f"reference:{ref}"
    domain = load_task(domain_name)
    static = _static(domain, machine_dir, champ_dir)
    if static:
        return {"error": f"{static['outcome']} ({static.get('stage')}): {static['headline']}"}
    d = diff(machine_dir, champ_dir)
    cand = blueprint(machine_dir)["parts"]
    undeclared = [n for n in d["added"] + d["changed"] if cand.get(n, {}).get("origin") in ("borrowed", "edited")
                  and not isinstance(cand.get(n, {}).get("in_domain"), bool)]
    if undeclared:
        return {"error": f"declare \"in_domain\": true or false in the blueprint for {undeclared} before assaying "
                         "(was each donor trained on this domain's kind of data?)"}
    if fake_parts:
        unknown = [n for n in fake_parts if n not in cand or not knowledge_tensors(machine_dir, n, cand[n])]
        if unknown:
            return {"error": f"fake_parts {unknown} are not parts with knowledge tensors in this machine"}
        fake = fakeable(machine_dir, {n: sorted(knowledge_tensors(machine_dir, n, cand[n])) for n in fake_parts})
    else:
        fake = fakeable(machine_dir, new_tensors(machine_dir, champ_dir))
    faked = sorted(fake)
    plan = rows(domain, "assay")
    kset = _kset(plan)
    logs = root / "assays"
    logs.mkdir(parents=True, exist_ok=True)
    aid = f"a_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    lines = [f"assay {aid} {machine_dir} vs {champ}; faked {faked}"]
    arms_raw = {"real": _arm(domain, plan, machine_dir, "real", aid)}
    lines.append(_arm_line("real", arms_raw["real"], kset))
    if arms_raw["real"]["complete"]:
        if fake:
            arms_raw["random"] = _arm(domain, plan, machine_dir, "random", aid, fake=fake, fake_arm="random")
            lines.append(_arm_line("random", arms_raw["random"], kset))
        arms_raw["champion"] = _arm(domain, plan, champ_dir, "champion", aid)
        lines.append(_arm_line("champion", arms_raw["champion"], kset))
    _summary_log(logs / f"{aid}.log", lines)
    failed = {a: r for a, r in arms_raw.items() if not r["complete"]}
    arms = {}
    for a, r in arms_raw.items():
        if r["complete"]:
            per, problem = _score(domain, plan, r)
            if problem:
                failed[a] = {**r, "error": problem}
            else:
                arms[a] = per
    if failed or "champion" not in arms:
        a, r = next(iter(failed.items())) if failed else ("champion", arms_raw.get("real"))
        fail = _arm_failure(r, kset, a) if failed else {"traceback": "the champion arm did not run"}
        partial = {a: sorted(r["done"]) for a, r in arms_raw.items()}
        err = {"error": fail.get("traceback", "")[-1500:] or fail.get("headline"), "finished_tasks": partial,
               "log": str(logs / f"{aid}.log")}
        with open(root / "assays_failed.jsonl", "a") as f:
            f.write(json.dumps({"assay": aid, "t": time.time(), "machine": str(machine_dir), "note": note, **err}) + "\n")
        return err
    vc_full = compare(domain, arms["real"], arms["champion"], 100)
    per = vc_full["per_task"]
    bd = _breadth(per)
    harmed = sorted(t for t, x in per.items() if x["gain"] < -3 * x["se"])
    breadth = {"without_top_task": bd["without_top_task"], "gain": round(bd["gain"], 4), "se": round(bd["se"], 4),
               "broad": bd["broad"], "applicable": bd["applicable"], "harmed": harmed,
               "per_task_se": {t: round(x["se"], 4) for t, x in per.items()}}
    out_of_domain = [n for n in d["added"] + d["changed"] if cand.get(n, {}).get("in_domain") is False
                     and cand.get(n, {}).get("origin") in ("borrowed", "edited")]
    rnd = lambda c: {"gain": round(c["gain"], 4), "se": round(c["se"], 4),
                     "per_task": {t: round(x["gain"], 3) for t, x in c["per_task"].items()}}
    out = {"assay": aid, "t": time.time(), "machine": str(machine_dir), "note": note, "champion": champ, "diff": d,
           "faked": faked, "faked_tensors": {n: len(k) for n, k in fake.items()}, "fake_parts_chosen": bool(fake_parts),
           "out_of_domain_parts": out_of_domain, "mean": {a: round(_mean(arms[a]), 4) for a in arms},
           "vs_champion": rnd(vc_full), "device": arms_raw["real"].get("device"),
           "seconds": round(sum(r["seconds"] for r in arms_raw.values()), 1)}
    if "random" in arms:
        out["vs_fake"] = rnd(compare(domain, arms["real"], arms["random"], 100))
    out["breadth"] = breadth
    vf, vc = out.get("vs_fake"), out["vs_champion"]
    adds = vc["gain"] > 2 * vc["se"]
    out["read"] = ((("carries knowledge" if vf["gain"] > 2 * vf["se"] else "no evidence it carries knowledge")
                    if vf else "no new knowledge vs the champion (a recipe, readout or wiring change): credit not "
                               "applicable") + "; " +
                   ("harms " + ", ".join(harmed) if harmed else
                    "adds to the machine broadly" if adds and breadth["broad"] else
                    f"mean improves but SPECIALIST (carried by {bd['without_top_task']}; the judge would not promote it)"
                    if adds else "does not add to the machine") + " [bench evidence; the judge decides on held-apart rows]")
    _sealed_report(domain_name, "assays", aid, arms, {"machine": str(machine_dir), "summary": out})
    with open(root / "assays.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def beyond_domain(domain_name: str, machine_dir: Path, log: Path) -> dict:
    """How much of the machine's capability comes from knowledge learned OUTSIDE its domain: the machine on the judge
    rows, real vs the same machine with the knowledge tensors of every out-of-domain part faked (borrowed or edited
    parts whose blueprint entry says "in_domain": false). Parts that do not declare in_domain are listed, not counted.
    Never raises: a failure is returned as {"error": ...}."""
    res = {"parts": [], "undeclared": [], "in_domain_parts": []}
    try:
        machine_dir = Path(machine_dir).resolve()
        bp = blueprint(machine_dir)["parts"]
        weighted = {n: s for n, s in bp.items() if s.get("origin") in ("borrowed", "edited")
                    and knowledge_tensors(machine_dir, n, s)}
        out_parts = sorted(n for n, s in weighted.items() if s.get("in_domain") is False)
        undeclared = sorted(n for n, s in weighted.items() if "in_domain" not in s)
        res = {"parts": out_parts, "undeclared": undeclared,
               "in_domain_parts": sorted(set(weighted) - set(out_parts) - set(undeclared))}
        if not out_parts:
            return {**res, "gain": 0.0, "se": 0.0, "note": "no out-of-domain parts"}
        domain = load_task(domain_name)
        fake = fakeable(machine_dir, {n: sorted(knowledge_tensors(machine_dir, n, bp[n])) for n in out_parts})
        if not fake:
            return {**res, "gain": 0.0, "se": 0.0, "note": "the out-of-domain parts hold no tensor a fake can change"}
        plan = rows(domain, "judge")
        kset = _kset(plan)
        tag = f"beyond_{Path(log).stem}_{int(time.time())}"
        lines = [f"beyond_domain {machine_dir}: faking {sorted(fake)}"]
        arms = {}
        for name in ("real", "random", "permuted"):
            arm = _arm(domain, plan, machine_dir, name, tag, **({} if name == "real" else {"fake": fake, "fake_arm": name}))
            lines.append(_arm_line(name, arm, kset))
            if not arm["complete"]:
                _summary_log(log, lines)
                return {**res, "error": _arm_failure(arm, kset, name)["headline"]}
            per, problem = _score(domain, plan, arm)
            if problem:
                _summary_log(log, lines)
                return {**res, "error": f"{name} arm: {problem}"}
            arms[name] = per
        best = max(("random", "permuted"), key=lambda f: _mean(arms[f]))
        c = compare(domain, arms["real"], arms[best])
        _sealed_report(domain_name, "beyond", tag, arms, {"machine": str(machine_dir)})
        _summary_log(log, lines + [f"gain {c['gain']:+.4f} (SE {c['se']:.4f}) vs {best}"])
        return {**res, "gain": c["gain"], "se": c["se"], "best_fake": best,
                "per_task": {t: round(x["gain"], 4) for t, x in c["per_task"].items()}}
    except Exception as e:
        return {**res, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def milestone(domain_name: str, machine_dir: Path, log_dir: Path) -> dict:
    """The champion on the whole benchmark (dev) and the sealed test split. Not a gate: a check that panel progress
    is real progress. Aggregate only; a run that did not finish every task is an error listing what is missing."""
    out = {}
    domain = load_task(domain_name)
    machine_dir = Path(machine_dir).resolve()
    for scale in ("full", "test"):
        try:
            plan = rows(domain, scale)
            kset = _kset(plan)
            tag = f"milestone_{scale}_{int(time.time())}"
            arm = _arm(domain, plan, machine_dir, "real", tag, timeout_s=8 * 3600)
            # the lab-readable summary carries no test information at all
            if scale == "full":
                _summary_log(Path(log_dir) / f"milestone_{scale}.log", [_arm_line("real", arm, kset)])
            if not arm["complete"]:
                f = _arm_failure(arm, kset, "real")
                out[scale] = {"error": f["headline"], "missing": arm["missing"]}
                continue
            per, problem = _score(domain, plan, arm)
            if problem:
                out[scale] = {"error": problem}
                continue
            _sealed_report(domain_name, "milestones", tag, {"real": per}, {"machine": str(machine_dir)})
            out[scale] = _agg(per)
        except Exception as e:
            out[scale] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    try:
        ref = references(domain_name)
        if ref:
            out["reference"] = ref
    except Exception:
        pass
    return out


def references(domain_name: str) -> dict:
    """The adapter's optional field-free reference per task on the full benchmark (milestone context: milestone()
    returns it next to the whole-benchmark scores), cached. Computed here, in the trusted process."""
    cache = RUNS / domain_name / "reference.json"
    if cache.exists():
        return json.loads(cache.read_text())
    domain = load_task(domain_name)
    if not hasattr(domain, "reference"):
        return {}
    ref = {t: domain.reference(t) for t in domain.tasks()}
    ref["mean"] = float(np.mean([ref[t] for t in domain.tasks()]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ref))
    return ref
