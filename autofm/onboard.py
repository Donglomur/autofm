"""Onboarding: point autoFM at any benchmark. The scientist writes the domain; the harness seals and verifies it.

The scientist (the same one that runs the lab) works in tasks/<domain>/: it finds and downloads the benchmark, puts
TRAINING rows in data/, every DEV split ONLY in heldout_staging/ and every TEST split ONLY in sealed_staging/, writes
the adapter task.py (ADAPTER_CONTRACT below), chooses the PANEL, and writes a format-2 seed machine in seed/: a reader
that only READS raw input into a fixed-width stream (no borrowed or learned knowledge), no blocks, and a seed head
(the harness writes it: `python -m autofm.onboard seed-head`, a closed-form ridge head the judge re-derives in every
arm, or a constant). The harness then moves the staged dev files to ~/.autofm/heldout/<domain>/ and the test files to
~/.autofm/sealed/<domain>/ (outside the repo and every sandbox) and runs verify() on its side: the adapter loads and
names its benchmark (BENCHMARK_NAMES), splits are sane, dev rows are read from the held-out folder and nowhere in the
domain folder, the metric behaves, the panel is valid, and the seed machine predicts every task (run sandboxed). If
verification fails, the scientist gets one session to fix what the checks report.

Domains onboarded before format 2 (a reader-only seed, dev files in the domain folder) are brought up to date by
migrate(): the reader is kept byte for byte inside a format-2 reader that pads its output into a stream with headroom,
a ridge seed head is added, and dev-only files are moved to the held-out folder (a symlink stays at the old path, so
the adapter still loads them while every sandboxed reader is refused). Dev rows that share a file with training rows
cannot be moved by file: migrate() reports them and the adapter must split them.

Stated limit: the scientist necessarily sees the dev and test files while downloading them. The harness seals them
before any lab starts, and labs never see them again.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import scientist
from .tasks import ROOT, SEALED, TASKS, kind_of, load_task, metric_of

from .sandbox import SEALED_ROOT as AUTOFM_HOME  # noqa: E402  (the one definition)
SEALED_ROOT = SEALED                              # ~/.autofm/sealed/<domain>: test splits
HELDOUT_ROOT = AUTOFM_HOME / "heldout"            # ~/.autofm/heldout/<domain>: dev splits (the judge's rows)
STAGING = {"SEALED": "sealed_staging", "HELDOUT": "heldout_staging"}
MIN_WIDTH = 256                                   # a seed stream with headroom for the parts a lab brings in

ADAPTER_CONTRACT = """   Module-level names the harness reads:
   DESCRIPTION: str            what the benchmark measures, where the data came from, and every deviation from the
                               official protocol (row caps, a carved dev split)
   BENCHMARK_NAMES: list[str]  REQUIRED. Every name the benchmark and the datasets it is built from go by: full
                               names, abbreviations, aliases, source dataset names. A donor model whose card mentions
                               one may have been trained on these labels; the lab's source search flags it.
   HELDOUT = Path.home() / ".autofm" / "heldout" / "{domain}"   where load(task, "dev") reads dev rows
   SEALED = Path.home() / ".autofm" / "sealed" / "{domain}"     where load_sealed(task) reads test rows
                               Read these two globals when loading (not at import): before sealing, verify points
                               them at heldout_staging/ and sealed_staging/.
   tasks() -> list[str]        the task names (one or many)
   load(task, split) -> (X, y) split "train" (from data/) or "dev" (from HELDOUT only); X = list of RAW examples
                               (strings, arrays, lists: no features), y = targets
   load_sealed(task) -> (X, y) the test split, from SEALED only
   metric(task, y_true, y_pred) -> float   higher is better
   KIND: str | dict[task, str] "classification" or "regression": what the machine's head outputs (classification:
                               class scores (n, C) or labels; regression: (n,) or (n, H))
   PANEL: {{"tasks": [...], "train": int, "dev": int}}   the fixed panel every move is decided on
   VISIBLE: str                what the scientist may read for its own exploration: the TRAINING files only
   groups(task, split) -> array (optional)   a group id per row (e.g. the series a window came from): a group's rows
                               stay in one dev half and are resampled together, so correlated rows do not shrink
                               the uncertainty
   PREDICT: dict[task, "label" | "proba"] (optional)   hard labels (default) or class probabilities for metric()
   Keep load() fast (cache parsed files). Choose PANEL to cover the benchmark's families with as few tasks as needed.
   Size it for statistical resolution first: the judge scores on HALF of the panel's dev rows, and needs several
   hundred rows per task (aim for 500+ judge rows) to resolve gains of a few points. Judging runs on this Mac's GPU,
   which your sandbox cannot see, so CPU timings you measure are pessimistic; a ~50M-parameter model embeds a few
   thousand examples in about a minute. If the benchmark is large, cap rows per task in load() with a fixed seed and
   say so in DESCRIPTION."""

MACHINE_CONTRACT = """   A machine is a folder: blueprint.json, and parts/<name>.py (class Part(torch.nn.Module) with
   __init__(self, weights: dict[str, Tensor]) and forward(x, ctx)), parts/<name>.safetensors (weights, optional),
   parts/<name>.* and parts/<name>/ (its other files). The computation is one shared stream of fixed width W:
       reader.forward(raw_batch, ctx) -> stream (batch, length, W) or (batch, W); it sets ctx["mask"] (batch, length)
                                         when there are positions
       block.forward(stream, ctx)     -> a stream of the same width (the lab adds blocks; the seed has none)
       head.forward(stream, ctx)      -> the prediction for ctx["task"] (ctx["kind"] is its KIND)
   ctx holds "raw", "device", "mask", "task", "kind". Weights reach a part only through its constructor.
   The seed:
   - seed/blueprint.json: {{"format": 2, "stream_width": W, "reader": "reader", "blocks": [], "head": "head",
     "parts": {{"reader": {{"origin": "written", "in_domain": null, "donor": null, "version": 1, "history": [],
     "role": "what it reads, channel by channel"}}}}}} (the head entry is added by the command below).
   - seed/parts/reader.py: only READS: identity encodings (one-hot symbols, raw values, coordinates) in the first
     channels of the stream, zeros in the rest; no pretrained or learned weights, no hand-made features. Choose W with
     HEADROOM ({min_width} or more): blocks never widen the stream, and every part the lab brings in must fit in it.
   - the head: run `{python} -m autofm.onboard seed-head --domain {domain}`. It writes seed/parts/head.py, the
     harness's closed-form ridge head (a recipe from training rows that the judge re-derives in every arm, so it is
     not knowledge), and records it in the blueprint. `--constant` writes a head that predicts a constant instead
     (classification and single-output regression only).
   - nothing borrowed, nothing trained."""

ONBOARD_ASK = """# ONBOARD a new domain for autoFM

autoFM assembles a foundation model (a "machine": a reader that turns raw examples into a fixed-width stream, blocks
taken from the world's pretrained models and edited to fit, and a head that predicts every task) without training,
and an independent judge measures it on rows the lab never sees. You are onboarding a benchmark so a lab can start.

Domain name: {domain}
Brief from the human: {brief}

Your working folder is {ws}. Do all of this there:
1. Find the benchmark (papers, official repos, dataset hubs) and download it. TRAINING rows go in `data/`. Prefer the
   official splits. If the benchmark has no dev split, carve one out of train (never out of test) and say how.
2. Put every DEV split ONLY in `heldout_staging/` and every TEST split ONLY in `sealed_staging/`: nowhere else, and
   never inside a file that also holds training rows (split such files). The harness moves them to {heldout} and
   {sealed}, outside every lab's reach, before any lab starts: the judge decides every move on dev rows the lab's
   scientist never sees, and the test split is read only at milestones.
3. Write `task.py`, the adapter:
{contract}
4. Write the seed machine in `seed/` (format 2):
{machine}
5. Run `{python} -m autofm verify --domain {domain}` and fix anything it reports, until it passes. Before sealing it
   reads dev and test rows from the staging folders.
6. Write `onboard.json`: {{"benchmark": "...", "source": "url(s) and versions", "tasks": n, "kinds": {{...}},
   "panel_rationale": "...", "deviations": "anything not as officially specified, or null"}}.
"""


# ------------------------------------------------------------------ where things live
def heldout_dir(domain: str) -> Path:
    return HELDOUT_ROOT / domain


def sealed_dir(domain: str) -> Path:
    return SEALED_ROOT / domain


def _staging(domain: str, key: str) -> Path:
    return TASKS / domain / STAGING[key]


def _has_files(d: Path) -> bool:
    try:
        return d.is_dir() and any(p.is_file() for p in d.rglob("*"))
    except PermissionError:
        return False


def harness_side() -> bool:
    """True in the harness's own process (it can read ~/.autofm); False inside an agent sandbox, where ~/.autofm is
    denied and the dev and sealed checks are left to the harness."""
    if not AUTOFM_HOME.exists():
        return True
    try:
        os.listdir(AUTOFM_HOME)
        return True
    except PermissionError:
        return False


def _move_tree(src: Path, dst: Path) -> list[str]:
    """Move every file under src to dst (same relative paths), owner-only permissions."""
    moved = []
    if not src.exists():
        return moved
    dst.mkdir(parents=True, exist_ok=True)
    dst.chmod(0o700)
    for f in sorted(p for p in src.rglob("*") if p.is_file() or p.is_symlink()):
        rel = f.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        shutil.move(str(f), target)
        target.chmod(0o600)
        moved.append(str(rel))
    for d in sorted((p for p in src.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        try:
            d.rmdir()
        except OSError:
            pass
    return moved


def _seal(domain: str) -> dict:
    """Move the staged test files to ~/.autofm/sealed/<domain> and the staged dev files to ~/.autofm/heldout/<domain>."""
    return {"sealed": _move_tree(_staging(domain, "SEALED"), sealed_dir(domain)),
            "heldout": _move_tree(_staging(domain, "HELDOUT"), heldout_dir(domain))}


# ------------------------------------------------------------------ running domain code at arm's length
def _run_child(argv: list[str], write_allow: list[Path] = (), timeout: int = 1800) -> subprocess.CompletedProcess:
    """Run a harness command on the domain's code (the seed machine, the onboarder's reader) in a child process.
    On the harness side the child is sandboxed (~/.autofm unreadable, writes only to write_allow and a private temp
    folder, no network); inside an agent sandbox it already is."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1"}
    cmd = [sys.executable, "-B", *argv]
    with tempfile.TemporaryDirectory(prefix="autofm_onboard_") as tmp:
        if harness_side():
            from . import sandbox
            if not sandbox.available():
                return subprocess.CompletedProcess(cmd, 99, "", "the OS sandbox is unavailable: refusing to run "
                                                                "the domain's machine code unsandboxed")
            env.update(TMPDIR=tmp, HF_MODULES_CACHE=str(Path(tmp) / "hf_modules"))
            cmd = sandbox.wrap(cmd, read_deny=[AUTOFM_HOME], write_allow=[*write_allow, Path(tmp)], network=False)
        try:
            return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout} s")


_OPEN_PROBE = r"""
import json, os, sys
from pathlib import Path
domain, task, split, roots = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
from autofm.tasks import load_task
dom = load_task(domain)
for k, v in roots.items():
    if v and hasattr(dom, k):
        setattr(dom, k, Path(v))
skip = tuple(sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix) if p}))
seen = []
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if not p.startswith(skip) and not p.endswith((".py", ".pyc", ".so", ".dylib", ".pth")):
            seen.append(p)
sys.addaudithook(hook)
dom.load(task, split)
print("OPENED " + json.dumps(sorted(set(seen))))
"""


def _opened(domain: str, task: str, split: str, roots: dict) -> list[str] | str:
    """The data files the adapter opens to load one split of one task, in a fresh process (no cache), as real paths;
    or what went wrong."""
    r = subprocess.run([sys.executable, "-B", "-c", _OPEN_PROBE, domain, task, split,
                        json.dumps({k: str(v) for k, v in roots.items() if v})],
                       cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
                       capture_output=True, text=True, timeout=1800)
    line = next((l for l in r.stdout.splitlines() if l.startswith("OPENED ")), None)
    if r.returncode or line is None:
        return (r.stdout + r.stderr)[-600:] or f"exit {r.returncode}"
    return json.loads(line[len("OPENED "):])


def _inside(p: str, d: Path) -> bool:
    d = os.path.realpath(d)
    return p == d or p.startswith(d.rstrip("/") + "/")


SPLIT_TOKENS = {"dev", "valid", "validation", "test", "testing", "heldout", "holdout"}
NOT_DATA = (".py", ".md", ".json", ".txt", ".log", ".yaml", ".yml", ".toml", ".cfg")


def _split_named_files(domain: str) -> list[str]:
    """Data files in the domain folder whose names say dev/test and that are really there (not a symlink into the
    sealed or held-out folders)."""
    out = []
    root = TASKS / domain
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if rel.parts[0] in (*STAGING.values(), "seed", "__pycache__") or not (p.is_file() or p.is_symlink()):
            continue
        if p.name.endswith(NOT_DATA):
            continue
        tokens = set(re.split(r"[^a-z0-9]+", p.name.lower()))
        if tokens & SPLIT_TOKENS:
            real = os.path.realpath(p)
            if not (_inside(real, heldout_dir(domain)) or _inside(real, sealed_dir(domain))):
                out.append(str(rel))
    return sorted(out)


# ------------------------------------------------------------------ verify
def _patch_roots(dom, roots: dict) -> None:
    for k, v in roots.items():
        if v is not None and hasattr(dom, k):
            setattr(dom, k, Path(v))


def _seed_static(seed: Path) -> str | None:
    """Format-2 seed without running it: blueprint shape, part code present, a head, and no weights other than a
    recipe's output (a seed carries no knowledge)."""
    from .machine import BLUEPRINT, order
    try:
        bp = json.loads((seed / BLUEPRINT).read_text())
        order(bp)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    if bp.get("blocks"):
        return f"a seed has no blocks; this one has {bp['blocks']}"
    for n, spec in bp["parts"].items():
        if not (seed / "parts" / f"{n}.py").exists():
            return f"part {n!r} has no parts/{n}.py"
        f = seed / "parts" / f"{n}.safetensors"
        if f.exists():
            from safetensors import safe_open
            with safe_open(str(f), "pt") as st:
                keys = list(st.keys())
            recipe = spec.get("derive")
            allowed = set(spec.get("recipe_keys") or [])
            stray = [k for k in keys if not (recipe and (k in allowed or k.startswith(("W__", "b__", "conn.", "junc.", "edit."))))]
            if stray:
                return f"part {n!r} carries weights that are not a recipe's output: {stray[:5]}"
    for root, _, files in os.walk(seed):
        for name in files:
            if os.path.islink(os.path.join(root, name)):
                return f"the seed holds a symlink: {os.path.join(root, name)}"
    return None


def verify(domain: str, harness: bool | None = None, roots: dict | None = None) -> dict:
    """The harness's checks on a domain. Returns {"ok", "checks", "warnings", "mode"}.

    mode "harness": run by the harness after sealing (or before, from the staging folders): every check.
    mode "staged":  run inside the onboarding sandbox before sealing: dev and test rows come from the staging folders.
    mode "sandbox": run inside an agent sandbox after sealing: the dev and test checks are left to the harness.
    roots: {"SEALED": dir, "HELDOUT": dir} overrides where the adapter reads test and dev rows (default: the sealed
    and held-out folders when they hold files, else the staging folders)."""
    checks = []

    def check(name, ok, detail="", warn=False):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400], **({"warning": True} if warn else {})})
        return ok

    harness = harness_side() if harness is None else harness
    if roots is None:
        roots = {}
        for key, final in (("SEALED", sealed_dir(domain)), ("HELDOUT", heldout_dir(domain))):
            if harness and _has_files(final):
                roots[key] = final
            elif _has_files(_staging(domain, key)):
                roots[key] = _staging(domain, key)
            else:
                roots[key] = final if harness else None
    staged = any(v is not None and Path(v) == _staging(domain, k) for k, v in roots.items())
    mode = "harness" if harness else ("staged" if staged else "sandbox")
    try:
        dom = load_task(domain)
    except BaseException as e:
        check("adapter loads", False, f"{type(e).__name__}: {e}")
        return {"ok": False, "checks": checks, "mode": mode}
    check("adapter loads", True)
    _patch_roots(dom, roots)
    bn = getattr(dom, "BENCHMARK_NAMES", None)
    named = isinstance(bn, (list, tuple)) and bn and all(isinstance(x, str) and x.strip() for x in bn)
    check("BENCHMARK_NAMES lists the benchmark's names and aliases", named,
          bn if named else "missing: the lab's source search cannot flag donors trained on this benchmark's labels")
    if named and {x.strip().lower() for x in bn} <= {domain.lower()}:
        check("BENCHMARK_NAMES has more than the domain's own name", False,
              "add the benchmark's full name, abbreviations and source datasets", warn=True)
    for k in ("HELDOUT", "SEALED"):
        check(f"adapter defines {k} (where it reads {'dev' if k == 'HELDOUT' else 'test'} rows)", hasattr(dom, k),
              "" if hasattr(dom, k) else f"define {k} = Path.home() / '.autofm' / '{k.lower()}' / '{domain}' (verify "
              "points it at the staging folder before sealing)", warn=True)
    names = list(dom.tasks())
    check("has tasks", len(names) > 0, names[:10])
    panel = getattr(dom, "PANEL", {}) or {}
    check("panel tasks exist", set(panel.get("tasks", [])) <= set(names) and panel.get("tasks"), panel)
    dev_ok = roots.get("HELDOUT") is not None
    sealed_ok = roots.get("SEALED") is not None
    if not dev_ok or not sealed_ok:
        check("dev and test splits are checked by the harness after sealing", True,
              "this sandbox cannot read the sealed and held-out folders", warn=True)
    sealed_missing = []
    for t in names:
        try:
            xtr, ytr = dom.load(t, "train")
        except Exception as e:
            check(f"{t}: train loads", False, f"{type(e).__name__}: {e}")
            continue
        ytr = np.asarray(ytr)
        kind = kind_of(dom, t)
        check(f"{t}: train non-empty and aligned", len(xtr) == len(ytr) > 0, f"train {len(ytr)}")
        if kind == "classification":
            check(f"{t}: at least 2 classes in train", len(set(ytr.tolist())) >= 2, len(set(ytr.tolist())))
        else:
            check(f"{t}: finite train targets", np.all(np.isfinite(ytr.astype(float))))
        if dev_ok:
            try:
                xdv, ydv = dom.load(t, "dev")
            except Exception as e:
                check(f"{t}: dev loads", False, f"{type(e).__name__}: {e}")
                xdv = None
            if xdv is not None:
                ydv = np.asarray(ydv)
                check(f"{t}: dev non-empty and aligned", len(xdv) == len(ydv) > 0, f"dev {len(ydv)}")
                if kind == "classification":
                    check(f"{t}: at least 2 classes in dev", len(set(ydv.tolist())) >= 2, len(set(ydv.tolist())))
                else:
                    check(f"{t}: finite dev targets", np.all(np.isfinite(ydv.astype(float))))
                try:
                    perfect = metric_of(dom, t, ydv, ydv)
                    if kind == "classification":
                        vals, counts = np.unique(ydv, return_counts=True)
                        const = np.full(len(ydv), vals[np.argmax(counts)])
                    else:
                        const = np.broadcast_to(np.mean(ytr.astype(float), axis=0), ydv.shape).copy()
                    trivial = metric_of(dom, t, ydv, const)
                    check(f"{t}: metric prefers truth over a constant", perfect > trivial,
                          f"truth {perfect:.3f} vs constant {trivial:.3f}")
                except Exception as e:
                    check(f"{t}: metric", False, f"{type(e).__name__}: {e}")
                try:
                    sx = {repr(x) for x in xtr}
                    overlap = float(np.mean([repr(x) in sx for x in xdv])) if len(xdv) else 0.0
                    check(f"{t}: dev rows not copied from train", overlap < 0.05, f"{overlap:.1%} of dev appear in "
                          "train (a property of the benchmark's own splits if they are official; reported, not "
                          "blocking)", warn=True)
                except Exception:
                    pass
        if sealed_ok:
            try:
                xte, yte = dom.load_sealed(t)
                check(f"{t}: sealed test loads", len(xte) == len(yte) > 0, len(yte))
            except Exception:
                sealed_missing.append(t)
    if sealed_missing:
        check("sealed test splits", False, f"missing for {sealed_missing[:8]}")
    leaks = _split_named_files(domain)
    check("no dev or test files left in the domain folder (outside the staging folders)", not leaks, leaks[:5])
    if harness and dev_ok:
        held = Path(roots["HELDOUT"])
        for t in names:
            dev_files, train_files = _opened(domain, t, "dev", roots), _opened(domain, t, "train", roots)
            if isinstance(dev_files, str) or isinstance(train_files, str):
                check(f"{t}: where dev rows are read from", False, dev_files if isinstance(dev_files, str) else train_files)
                continue
            from_held = [f for f in dev_files if _inside(f, held)]
            local = [f for f in dev_files if f not in train_files and not _inside(f, held)
                     and (_inside(f, TASKS / domain) or _inside(f, ROOT / "data"))]
            check(f"{t}: dev rows are read from the held-out folder only", from_held and not local,
                  f"from the held-out folder: {[Path(f).name for f in from_held][:4]}; elsewhere: {local[:4]}"
                  + ("" if from_held else f"; dev is read from {dev_files[:4]}"))
        vis = str(getattr(dom, "VISIBLE", "") or "")
        held_names = [p.name for p in held.rglob("*") if p.is_file()] if held.exists() else []
        patterns = set(held_names) | {n.replace(t, "<task>") for n in held_names for t in names if t in n}
        mentioned = sorted(p for p in patterns if p in vis)
        check("VISIBLE does not point the scientist at held-out files", not mentioned, mentioned[:5], warn=True)
        try:
            from .tasks import rows
            for item in rows(dom, "judge"):
                check(f"{item[0]}: enough judge rows to resolve moves", len(item[4]) >= 300,
                      f"{len(item[4])} judge rows (dev half B after the panel cap)"
                      + (f", {len(set(item[5].tolist()))} groups" if item[5] is not None else "") + "; aim for 500+",
                      warn=True)
        except Exception as e:
            check("panel rows", False, f"{type(e).__name__}: {e}")
    seed = TASKS / domain / "seed"
    problem = _seed_static(seed) if seed.exists() else "no seed machine in seed/"
    if problem is None:
        r = _run_child(["-m", "autofm", "check", "--domain", domain, "--machine", str(seed)])
        problem = None if r.returncode == 0 else (r.stdout + r.stderr)[-600:]
    check("seed machine (format 2) predicts every task, on CPU and the judge's device", problem is None, problem or "")
    ok = all(c["ok"] for c in checks if not c.get("warning"))
    return {"ok": ok, "mode": mode, "checks": checks,
            "warnings": [c for c in checks if c.get("warning") and not c["ok"]]}


# ------------------------------------------------------------------ the seed head
CONSTANT_HEAD = '''import torch


class Part(torch.nn.Module):
    """Seed head (harness template): knows nothing. Class 0 for every classification task, 0.0 for regression."""

    def __init__(self, weights):
        super().__init__()

    def forward(self, stream, ctx):
        b = stream.shape[0]
        if ctx.get("kind") == "regression":
            return torch.zeros(b, device=stream.device)
        return torch.zeros(b, 1, device=stream.device)
'''


def _seed_head_inside(domain: str, kind: str, seed: Path) -> dict:
    """(runs where the domain's code may run) Write the seed head and, for the ridge head, its recipe's weights from
    TRAINING rows (each task capped as the judge caps PANEL['train'])."""
    from safetensors.torch import save_file
    from .machine import BLUEPRINT, Machine
    from .solve import HEAD_TEMPLATE, derive
    dom = load_task(domain)
    bp = json.loads((seed / BLUEPRINT).read_text())
    if bp.get("format") != 2 or not bp.get("reader"):
        raise SystemExit("seed/blueprint.json must be format 2 with a reader before the head is added")
    names = list(dom.tasks())
    cap = (getattr(dom, "PANEL", {}) or {}).get("train")
    rows_ = []
    for t in names:
        x, y = dom.load(t, "train")
        # the judge's training rows: a fixed seed-0 permutation capped at PANEL["train"], in source order
        idx = np.random.default_rng(0).permutation(len(y))
        idx = np.sort(idx[:cap] if cap else idx)
        rows_.append((t, kind_of(dom, t), [x[i] for i in idx], np.asarray(y)[idx]))
    multi = [t for t, k, _, y in rows_ if k == "regression" and np.asarray(y).ndim > 1 and np.asarray(y).shape[1] > 1]
    if kind == "constant" and multi:
        raise SystemExit(f"a constant head cannot know the output width of multi-output tasks {multi[:5]}: use the "
                         "ridge head")
    parts = seed / "parts"
    head = bp.get("head") or "head"
    (parts / f"{head}.safetensors").unlink(missing_ok=True)
    spec = {"origin": "written", "in_domain": None, "donor": None, "version": 1, "history": []}
    if kind == "constant":
        (parts / f"{head}.py").write_text(CONSTANT_HEAD)
        spec["role"] = "seed head: no knowledge; a constant prediction for every task"
    else:
        (parts / f"{head}.py").write_text(HEAD_TEMPLATE)
        spec.update(role="seed head: closed-form ridge readout of the pooled stream per task (a recipe the judge "
                         "re-derives in every arm from training rows)", derive={"solver": "head_ridge", "args": {}})
    bp["head"] = head
    bp["parts"][head] = spec
    (seed / BLUEPRINT).write_text(json.dumps(bp, indent=1))
    out = {"head": head, "kind": kind, "tasks": len(names)}
    if kind != "constant":
        m = Machine(seed)
        derive(m, rows_)
        w = {k: v.detach().cpu().contiguous() for k, v in m._weights[head].items()}
        save_file(w, str(parts / f"{head}.safetensors"))
        out["weights"] = {k: list(v.shape) for k, v in w.items()}
    return out


def seed_head(domain: str, kind: str = "ridge", seed: Path | None = None) -> dict:
    """Give a format-2 seed its head: the harness's closed-form ridge head (default) or a constant one."""
    if kind not in ("ridge", "constant"):
        raise ValueError("kind is 'ridge' or 'constant'")
    seed = Path(seed or TASKS / domain / "seed").resolve()
    if not harness_side():                       # already inside an agent sandbox: run here
        return _seed_head_inside(domain, kind, seed)
    r = _run_child(["-m", "autofm.onboard", "seed-head", "--domain", domain, "--kind", kind, "--seed", str(seed),
                    "--here"], write_allow=[seed])
    line = next((l for l in r.stdout.splitlines() if l.startswith("{")), None)
    if r.returncode or line is None:
        raise RuntimeError(f"seed-head failed: {(r.stdout + r.stderr)[-800:]}")
    return json.loads(line)


# ------------------------------------------------------------------ bringing older domains up to date
WRAPPED_READER = '''"""Format-2 seed reader (harness migration): the domain's original reader, kept byte for byte in reader/native.py,
writes its channels first; the rest of the {width}-wide stream is zeros (headroom for the parts a lab brings in)."""
import importlib.util
from pathlib import Path

import torch

WIDTH = {width}
_spec = importlib.util.spec_from_file_location(f"{{__name__}}_native", Path(__file__).with_suffix("") / "native.py")
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)


class Part(torch.nn.Module):
    """Reads raw examples with the original reader ({native} channels) into a stream of width {width}."""

    def __init__(self, weights):
        super().__init__()
        self.native = _native.Part(weights)

    def forward(self, raw, ctx):
        x = self.native(raw, ctx)
        if x.shape[-1] > WIDTH:
            raise ValueError(f"the reader wrote {{x.shape[-1]}} channels into a {{WIDTH}}-wide stream")
        return torch.nn.functional.pad(x, (0, WIDTH - x.shape[-1]))
'''

_WIDTH_PROBE = r"""
import json, sys
import numpy as np
import torch
from pathlib import Path
import importlib.util
domain, reader = sys.argv[1], sys.argv[2]
from autofm.tasks import load_task
dom = load_task(domain)
spec = importlib.util.spec_from_file_location("seed_reader_probe", reader)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
part = mod.Part({})
widths, dims = set(), set()
for t in list(dom.tasks()):
    x, _ = dom.load(t, "train")
    ctx = {"raw": list(x[:4]), "device": torch.device("cpu"), "mask": None, "task": None, "kind": None}
    with torch.no_grad():
        s = part(list(x[:4]), ctx)
    widths.add(int(s.shape[-1]))
    dims.add(int(s.dim()))
print("WIDTH " + json.dumps({"widths": sorted(widths), "dims": sorted(dims)}))
"""


def migrate_seed(domain: str, width: int | None = None) -> dict:
    """A reader-only (format-1) seed becomes a format-2 seed: the original reader is kept byte for byte in
    parts/reader/native.py inside a reader that pads its output into a stream of `width` channels (default: at least
    MIN_WIDTH and twice the reader's own), and a ridge seed head is added."""
    seed = TASKS / domain / "seed"
    bp = json.loads((seed / "blueprint.json").read_text())
    if bp.get("format") == 2:
        return {"domain": domain, "seed": "already format 2"}
    parts = bp.get("parts", {})
    reader = bp.get("output")
    if len(parts) != 1 or reader not in parts or parts[reader].get("inputs") not in (["input"], None):
        raise ValueError(f"{domain}: only a single-reader seed can be migrated automatically; this one has "
                         f"{sorted(parts)} with output {reader!r}")
    src = seed / "parts" / f"{reader}.py"
    r = _run_child(["-c", _WIDTH_PROBE, domain, str(src)])
    line = next((l for l in r.stdout.splitlines() if l.startswith("WIDTH ")), None)
    if r.returncode or line is None:
        raise RuntimeError(f"{domain}: running the reader failed: {(r.stdout + r.stderr)[-800:]}")
    probe = json.loads(line[len("WIDTH "):])
    if len(probe["widths"]) != 1 or not set(probe["dims"]) <= {2, 3}:
        raise ValueError(f"{domain}: the reader's output is not one fixed-width stream: {probe}")
    native = probe["widths"][0]
    w = int(width or max(MIN_WIDTH, 1 << (2 * native - 1).bit_length()))
    if w < native:
        raise ValueError(f"{domain}: width {w} is narrower than the reader's {native} channels")
    if (seed / "parts" / reader / "native.py").exists():
        raise ValueError(f"{domain}: parts/{reader}/native.py already exists")
    (seed / "parts" / reader).mkdir(exist_ok=True)          # the part keeps its name; its old code moves inside it
    shutil.move(str(src), seed / "parts" / reader / "native.py")
    (seed / "parts" / f"{reader}.py").write_text(WRAPPED_READER.format(width=w, native=native))
    spec = {k: v for k, v in parts[reader].items() if k not in ("inputs",)}
    spec["role"] = (str(spec.get("role", "")) + f" (format 2: its {native} channels first in a {w}-wide stream)").strip()
    head = "head" if reader != "head" else "seed_head"
    new_bp = {"format": 2, "stream_width": w, "reader": reader, "blocks": [], "head": head,
              "parts": {reader: spec}}
    (seed / "blueprint.json").write_text(json.dumps(new_bp, indent=1))
    made = seed_head(domain, "ridge")
    return {"domain": domain, "seed": "migrated to format 2", "native_width": native, "stream_width": w, "head": made}


def seal_dev(domain: str) -> dict:
    """Move dev-only files out of the domain folder into ~/.autofm/heldout/<domain> (a symlink stays at the old path, so
    the adapter still loads them while sandboxed readers are refused). Files that also feed training rows are left in
    place and reported: their dev rows must be split out by the adapter. Harness side only."""
    if not harness_side():
        raise SystemExit("seal_dev runs on the harness side only")
    dom = load_task(domain)
    roots = {"SEALED": sealed_dir(domain), "HELDOUT": heldout_dir(domain)}
    moved, shared, problems = [], set(), []
    held = heldout_dir(domain)
    for t in dom.tasks():
        dev_files, train_files = _opened(domain, t, "dev", roots), _opened(domain, t, "train", roots)
        if isinstance(dev_files, str) or isinstance(train_files, str):
            problems.append(f"{t}: {dev_files if isinstance(dev_files, str) else train_files}")
            continue
        for f in dev_files:
            if _inside(f, held) or _inside(f, sealed_dir(domain)):
                continue
            if not (_inside(f, TASKS / domain) or _inside(f, ROOT / "data")):
                continue
            if f in train_files:
                shared.add(f)
                continue
            base = TASKS / domain if _inside(f, TASKS / domain) else ROOT / "data"
            rel = Path(f).relative_to(os.path.realpath(base))
            dst = held / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            held.chmod(0o700)
            link = Path(f)                                    # the file's real place: the symlink goes there
            parent = link.parent
            pmode = parent.stat().st_mode & 0o7777            # data folders may be read-only: restore after
            if not os.access(parent, os.W_OK):
                parent.chmod(pmode | 0o200)
            try:
                shutil.move(f, dst)
                dst.chmod(0o600)
                link.symlink_to(dst)
            finally:
                parent.chmod(pmode)
            moved.append(str(rel))
    return {"domain": domain, "moved_to_heldout": sorted(set(moved)), "shared_with_train": sorted(shared),
            "problems": problems,
            **({"adapter_must_split": f"dev rows of {domain} live in files that also feed training rows: "
                                      f"{sorted(shared)[:5]}; split the dev rows into {held}"} if shared else {})}


def migrate(domain: str) -> dict:
    """Bring a domain onboarded before format 2 up to date: format-2 seed, dev files sealed, then verify."""
    out = {"seed": migrate_seed(domain), "dev": seal_dev(domain)}
    out["verify"] = verify(domain, harness=True)
    return out


# ------------------------------------------------------------------ the onboarding session
def onboard(domain: str, brief: str, allow_network: bool = True) -> dict:
    ws = TASKS / domain
    ws.mkdir(parents=True, exist_ok=True)
    for key in STAGING:
        _staging(domain, key).mkdir(exist_ok=True)
    log = ws / "onboard.log"
    fmt = dict(domain=domain, python=sys.executable, min_width=MIN_WIDTH)
    prompt = ONBOARD_ASK.format(domain=domain, brief=brief, ws=ws, sealed=sealed_dir(domain),
                                heldout=heldout_dir(domain), contract=ADAPTER_CONTRACT.format(**fmt),
                                machine=MACHINE_CONTRACT.format(**fmt), python=sys.executable)
    t0 = time.time()
    scientist.ask(prompt, ws, log, allow_network, timeout_s=4 * 3600)
    moved = _seal(domain)
    rep = verify(domain, harness=True)
    if not rep["ok"]:
        failed = [c for c in rep["checks"] if not c["ok"] and not c.get("warning")]
        scientist.ask(prompt + "\n# FIX\nThe harness sealed the dev and test files and ran verify on its side. These "
                      "checks failed:\n" + json.dumps(failed, indent=1) + "\nFix them. The sealed and held-out folders "
                      "are outside your reach now; if a split must change, put the corrected files in the staging "
                      "folders again and the harness will seal them.", ws, log, allow_network, timeout_s=2 * 3600)
        again = _seal(domain)
        moved = {k: moved[k] + again[k] for k in moved}
        rep = verify(domain, harness=True)
    rep.update(sealed=moved, minutes=round((time.time() - t0) / 60, 1))
    (ws / "verify.json").write_text(json.dumps(rep, indent=1))
    return rep


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m autofm.onboard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed-head", help="write the seed machine's head (ridge recipe, or constant)")
    s.add_argument("--domain", required=True)
    s.add_argument("--kind", choices=("ridge", "constant"), default="ridge")
    s.add_argument("--constant", action="store_true", help="same as --kind constant")
    s.add_argument("--seed")
    s.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    v = sub.add_parser("verify", help="the harness's checks on a domain")
    v.add_argument("--domain", required=True)
    m = sub.add_parser("migrate", help="bring a domain onboarded before format 2 up to date (harness side)")
    m.add_argument("--domain", required=True)
    sd = sub.add_parser("seal-dev", help="move a domain's dev-only files to the held-out folder (harness side)")
    sd.add_argument("--domain", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "seed-head":
        kind = "constant" if a.constant else a.kind
        seed = Path(a.seed) if a.seed else None
        out = _seed_head_inside(a.domain, kind, (seed or TASKS / a.domain / "seed").resolve()) if a.here \
            else seed_head(a.domain, kind, seed)
        print(json.dumps(out))
    elif a.cmd == "verify":
        rep = verify(a.domain)
        print(json.dumps(rep, indent=1))
        if not rep["ok"]:
            raise SystemExit(1)
    elif a.cmd == "migrate":
        print(json.dumps(migrate(a.domain), indent=1, default=str))
    elif a.cmd == "seal-dev":
        print(json.dumps(seal_dev(a.domain), indent=1))


if __name__ == "__main__":
    main()
