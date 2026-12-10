"""The extract loop's instruments, owned by the harness: verify a cut, register a proven part in the library.

verify_cut()     Does this cut of a model (a module, optionally only some of its units) encode what the scientist
                 claims, beyond the same model with the CUT's weights faked? The claim is a target per input: a
                 stimulus family's swept parameter (make_stimuli), a list of values/labels aligned with the inputs, or a
                 task's labels on its TRAINING rows (inputs="task:<name>[:n]", target="task:<name>").
                 Controls, as the judge's: two fake arms -- random re-draws with each tensor's mean and spread, and
                 within-tensor permutations -- over several seeds; the margin is over the BEST fake arm.
                 fake_scope decides what is faked: "module" (default: only the cut's own parameters, so everything
                 upstream stays real and the cut receives genuine inputs), "model" (every parameter: what a prefix cut
                 carries in total), or a list of module names (a span). Only learned tensors are faked: parameters
                 and the running statistics of normalization layers; fixed buffers (rotary frequencies, masks,
                 position ids) are kept. The faked tensors are reported.
                 Measure: closed-form ridge decoding, out of fold (5 folds x 4 repeats; whole groups held out when
                 groups are given), the ridge strength chosen by an INNER cross-validation on the training folds
                 (grouped as well). Score: the domain's metric for task targets, else MCC for classes and R^2 for
                 values (both 0 at chance). Uncertainty: paired bootstrap over rows (or whole groups).
                 Passed = the margin over the best fake exceeds 2 SE AND the real score exceeds chance by 2 SE.
                 At least 150 inputs. Every verification is logged by the harness and cannot be edited.
register_part()  Put a proven part in THIS lab's library: its files (copied from the session's workspace only; no
                 symlinks, no hard links), what it computes, where and at what grain it was cut, whether its donor is
                 in-domain, and the verification(s) that prove it. Each cited verification must exist, must be OF this
                 cut (its model is the declared donor, or one of the files being registered; its module equals or lies
                 inside the cut's module(s); the cut's units are among the verified units) and may prove only one
                 part. At least one must have passed; the card records "passed k of n".
Labs do not share libraries: each lab's library is its own record of verified cuts (runs/<domain>/library).
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from . import paths
from .tasks import RUNS, load_task, names as _domain_names
from .tools import see

GRAINS = ("neurons", "community", "subspace", "circuit", "layer", "block", "prefix", "other")
MIN_ROWS = 150
ARMS = ("random", "permuted")


def _domain() -> str:
    """The session's lab domain; tools that log or register need one (engineer/auditor sessions have none)."""
    d = os.environ.get("AUTOFM_DOMAIN", "")
    if d not in _domain_names():
        raise ValueError(f"no lab domain in this session (AUTOFM_DOMAIN={d!r}; known: {_domain_names()}): the library "
                         "belongs to a lab")
    return d


def _lib(domain: str) -> Path:
    if domain not in _domain_names():
        raise ValueError(f"unknown domain {domain!r}")
    d = RUNS / domain / "library"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------------------------- the fake arms
def _learned_tensors(model: torch.nn.Module, scope) -> list[tuple[str, torch.Tensor]]:
    """(name, tensor) of the learned floating tensors in scope: parameters, plus running statistics of torch's
    normalization layers (BatchNorm/InstanceNorm). Fixed buffers are never faked."""
    named = dict(model.named_modules())
    if scope in ("model", None):
        roots = [""]
    elif isinstance(scope, str):
        roots = [scope]
    else:
        roots = list(scope)
    missing = [r for r in roots if r and r not in named]
    if missing:
        raise ValueError(f"fake_scope names modules this model does not have: {missing[:5]} (list_modules)")
    out, seen = [], set()
    for r in roots:
        mod = named[r] if r else model
        pre = f"{r}." if r else ""
        for n, p in mod.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and id(p) not in seen:
                seen.add(id(p))
                out.append((pre + n, p))
        for mn, m in mod.named_modules():
            if isinstance(m, torch.nn.modules.batchnorm._NormBase) and m.track_running_stats:
                for bn in ("running_mean", "running_var"):
                    b = getattr(m, bn, None)
                    if isinstance(b, torch.Tensor) and b.is_floating_point() and id(b) not in seen:
                        seen.add(id(b))
                        out.append((pre + (f"{mn}." if mn else "") + bn, b))
    return out


def _fake_value(t: torch.Tensor, arm: str, g: torch.Generator) -> torch.Tensor:
    x = t.detach().float().cpu()
    if arm == "random":
        sd = x.std() if x.numel() > 1 else torch.tensor(0.0)
        y = torch.randn(x.shape, generator=g) * sd + x.mean()
    elif arm == "permuted":
        flat = x.reshape(-1)
        y = flat[torch.randperm(flat.numel(), generator=g)].reshape(x.shape)
    else:
        raise ValueError(arm)
    return y.to(t.device, t.dtype)


@contextlib.contextmanager
def _faked(tensors: list[tuple[str, torch.Tensor]], arm: str, seed: int):
    """Replace the tensors' values in place with an arm's fakes; restore them afterwards (even on error)."""
    g = torch.Generator().manual_seed(seed)
    saved = []
    try:
        with torch.no_grad():
            for _, t in tensors:
                saved.append((t, t.detach().clone()))
                t.copy_(_fake_value(t, arm, g))
        yield
    finally:
        with torch.no_grad():
            for t, orig in saved:
                t.copy_(orig)


# ------------------------------------------------------------------------------------- closed-form decoding (CV)
def _mcc(y: np.ndarray, p: np.ndarray) -> float:
    """Matthews correlation for any number of classes (Gorodkin's R_K; equals sklearn's), 0 at chance."""
    y, p = np.asarray(y), np.asarray(p)
    k = int(max(y.max(initial=0), p.max(initial=0))) + 1
    C = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    t, q, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    den = np.sqrt((s * s - (q * q).sum()) * (s * s - (t * t).sum()))
    return float((c * s - (q * t).sum()) / den) if den > 0 else 0.0


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean(0)) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else 0.0


class _Score:
    """metric(y, prediction scores) -> float, with its name and its chance level."""

    def __init__(self, kind: str, domain=None, task: str | None = None):
        self.kind, self.domain, self.task = kind, domain, task
        if domain is not None:
            from .tasks import predict_of
            self.name, self.want = f"{getattr(domain, 'NAME', 'domain')} metric ({task})", predict_of(domain, task)
        else:
            self.name, self.want = ("mcc" if kind == "classification" else "r2"), "label"

    def __call__(self, y, P) -> float:
        if self.kind == "classification":
            if self.domain is None:
                return _mcc(y, P.argmax(1))
            if self.want == "proba":
                z = np.exp(P - P.max(1, keepdims=True))
                pr = z / z.sum(1, keepdims=True)
                pred = pr[:, 1] if pr.shape[1] == 2 else pr
            else:
                pred = P.argmax(1)
            return float(self.domain.metric(self.task, np.asarray(y), pred))
        pred = P[:, 0] if P.shape[1] == 1 else P
        if self.domain is None:
            return _r2(y, pred)
        return float(self.domain.metric(self.task, np.asarray(y), pred))


def _onehot(y: np.ndarray, kind: str) -> np.ndarray:
    if kind == "classification":
        return np.eye(int(y.max()) + 1)[y.astype(int)]
    return np.asarray(y, float).reshape(len(y), -1)


LAMS = np.logspace(-5, 2, 15)          # ridge strengths relative to the mean squared singular value


def _ridge_preds(Xtr, Ytr, Xte, lams=LAMS) -> list[np.ndarray]:
    """Ridge predictions on Xte for every strength (closed form, one decomposition), features standardized on Xtr.
    Wide data (more features than rows) uses the dual (kernel) form: the same predictions, far cheaper."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    Yc = Ytr - ym
    if A.shape[1] > A.shape[0]:
        ev, Q = np.linalg.eigh(A @ A.T)
        ev = np.clip(ev, 0.0, None)
        pos = ev[ev > 1e-10 * max(float(ev.max()), 1e-30)]
        scale = float(pos.mean()) if len(pos) else 1.0
        Z, R = (B @ A.T) @ Q, Q.T @ Yc
        return [(Z / (ev + lam * scale)) @ R + ym for lam in lams]
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s > 1e-10 * (s[0] if len(s) else 1.0)
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    Z, UY = B @ Vt.T, U.T @ Yc
    scale = float(np.mean(s ** 2)) if len(s) else 1.0
    return [(Z * (s / (s ** 2 + lam * scale))) @ UY + ym for lam in lams]


def _folds(n: int, k: int, groups, y, kind: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    if groups is not None:
        ug = rng.permutation(np.unique(groups))
        k = min(k, len(ug))
        fold_of = {g: i % k for i, g in enumerate(ug)}
        f = np.array([fold_of[g] for g in groups])
    elif kind == "classification":
        f = np.empty(n, int)
        for c in np.unique(y):                                 # stratified
            idx = rng.permutation(np.flatnonzero(y == c))
            f[idx] = np.arange(len(idx)) % k
        f = (f + rng.integers(0, k)) % k
    else:
        f = rng.permutation(n) % k
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k) if np.any(f == i) and np.any(f != i)]


def _oof(X: np.ndarray, y: np.ndarray, kind: str, score: _Score, groups=None, k: int = 5, repeats: int = 4,
         inner_k: int = 3) -> np.ndarray:
    """Out-of-fold prediction scores (repeats, n, C): for each outer fold the ridge strength is chosen by an inner
    CV on the training folds only (grouped when groups are given), then refitted on all training folds."""
    Y = _onehot(y, kind)
    out = np.zeros((repeats, len(y), Y.shape[1]))
    for r in range(repeats):
        for tr, te in _folds(len(y), k, groups, y, kind, seed=r):
            gtr = groups[tr] if groups is not None else None
            inner = _folds(len(tr), inner_k, gtr, y[tr], kind, seed=1000 + r)
            if inner:
                acc = np.zeros(len(LAMS))
                for itr, ite in inner:
                    preds = _ridge_preds(X[tr][itr], Y[tr][itr], X[tr][ite])
                    acc += [score(y[tr][ite], P) for P in preds]
                best = int(np.argmax(acc))
            else:
                best = len(LAMS) // 2
            out[r, te] = _ridge_preds(X[tr], Y[tr], X[te], [LAMS[best]])[0]
    return out


def _boot_index(n: int, groups, rng):
    if groups is None:
        return lambda: rng.integers(0, n, n)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    return lambda: np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])


def _paired(y, real: np.ndarray, fakes: list[np.ndarray], score: _Score, groups=None, n_boot: int = 400, seed: int = 0):
    """real: (R, n, C) predictions; fakes: list of (R, n, C) (one per seed of the best fake arm). Returns the real and
    fake scores, the paired bootstrap SE of real - fake, and the bootstrap SE of the real score."""
    S = lambda P, i: float(np.mean([score(y[i], p[i]) for p in P]))
    every = np.arange(len(y))
    real_s = S(real, every)
    fake_s = float(np.mean([S(F, every) for F in fakes]))
    draw = _boot_index(len(y), groups, np.random.default_rng(seed))
    diffs, reals = [], []
    for _ in range(n_boot):
        i = draw()
        r = S(real, i)
        reals.append(r)
        diffs.append(r - float(np.mean([S(F, i) for F in fakes])))
    return real_s, fake_s, float(np.std(diffs)), float(np.std(reals))


# ------------------------------------------------------------------------------------------------ the measure
def _task_rows(spec: str) -> tuple[str, list, np.ndarray]:
    """'task:<name>[:n]' -> (task, the first n TRAINING inputs of the task, their labels); never dev or test."""
    from .rows import train_rows
    m = re.fullmatch(r"task:([^:]+)(?::(\d+))?", spec.strip())
    if not m:
        raise ValueError("task inputs look like 'task:<name>' or 'task:<name>:<n>'")
    t, n = m.group(1), int(m.group(2) or 600)
    _, _, x, y = train_rows(load_task(_domain()), [t])[0]
    idx = np.sort(np.random.default_rng(0).permutation(len(x))[:n])     # a random subset, not the file's first rows
    return t, [x[i] for i in idx], np.asarray(y)[idx]


def _target(target, inputs, n: int):
    """(y, kind, stimulus record or None)."""
    if isinstance(target, str) and target in see.STIMULI:
        st = see.STIMULI[target]
        return np.asarray(st["params"], dtype=float), "regression", st
    if isinstance(target, str) and isinstance(inputs, str) and target == inputs and inputs in see.STIMULI:
        st = see.STIMULI[inputs]
        return np.asarray(st["params"], dtype=float), "regression", st
    if isinstance(target, (list, tuple, np.ndarray)):
        y = np.asarray(target)
        if y.dtype.kind in "US" or y.dtype == object:
            _, y = np.unique(y.astype(str), return_inverse=True)
            return y.astype(int), "classification", None
        discrete = y.dtype.kind in "iub" or (np.all(np.equal(np.mod(y, 1), 0)) and len(np.unique(y)) <= 20)
        if discrete:
            return np.unique(y, return_inverse=True)[1].astype(int), "classification", None
        return y.astype(float), "regression", None
    raise ValueError("target must be a stimuli id, 'task:<name>' (with task inputs), or a list aligned with inputs")


def verify_cut(handle: str, module: str, inputs, target, units: list[int] | None = None, groups=None,
               claim: str = "", fake_scope="module", seeds: int = 3, target_transform: str = "auto") -> dict:
    """Verify that `module` of model `handle` (optionally only `units`) encodes `target` for `inputs`, beyond the same
    model with the weights in `fake_scope` faked (module docstring). groups: a list aligned with the inputs, or
    "values" to hold out whole stimulus values. target_transform (for numeric targets): "auto" (the stimulus family's
    declared transform if any, else log when all values are positive and span > 20x), "log" or "none"."""
    if handle not in see.MODELS:
        raise ValueError(f"no loaded model {handle!r} (load_model first)")
    rec = see.MODELS[handle]
    model = rec.get("model")
    if model is None:
        raise ValueError(f"{handle} holds only a state dict; verify_cut needs a runnable model")
    domain = _domain()
    task = None
    if isinstance(inputs, str) and inputs.startswith("task:"):
        task, xs, ylab = _task_rows(inputs)
        if not (isinstance(target, str) and target == f"task:{task}"):
            raise ValueError(f"with task inputs, target must be 'task:{task}' (the labels of those training rows)")
        dom = load_task(domain)
        from .tasks import kind_of
        kind = kind_of(dom, task)
        y, st = (ylab.astype(int) if kind == "classification" else ylab.astype(float)), None
        score = _Score(kind, dom, task)
        probe_inputs = xs
    else:
        xs, _, _ = see._resolve_inputs(inputs)
        y, kind, st = _target(target, inputs, len(xs))
        score = _Score(kind)
        probe_inputs = inputs
    if len(y) != len(xs):
        raise ValueError(f"{len(y)} targets for {len(xs)} inputs")
    if len(y) < MIN_ROWS:
        raise ValueError(f"verify_cut needs at least {MIN_ROWS} inputs for a usable uncertainty; got {len(y)}")
    transform = "none"
    if kind == "regression":
        declared = (st or {}).get("target_transform")
        transform = (declared or target_transform or "auto").lower()
        if transform == "auto":
            transform = "log" if np.all(y > 0) and y.max() / max(y.min(), 1e-12) > 20 else "none"
        if transform == "log":
            if not np.all(y > 0):
                raise ValueError("target_transform 'log' needs positive targets")
            y = np.log(y)
        elif transform != "none":
            raise ValueError("target_transform must be auto, log or none")
    if isinstance(groups, str) and groups == "values":
        g = np.asarray(st["params"]) if st is not None else None
        if g is None:
            raise ValueError("groups='values' needs a stimuli target")
    elif groups is None and st is not None and st.get("groups") is not None:
        g = np.asarray(st["groups"])
    else:
        g = np.asarray(groups) if groups is not None else None
    if g is not None and len(g) != len(y):
        raise ValueError(f"{len(g)} groups for {len(y)} inputs")
    if g is not None and len(np.unique(g)) < 3:
        raise ValueError("grouped verification needs at least 3 groups")

    key = module.replace(".", "__")

    def acts():
        a = np.load(see.probe(handle, probe_inputs, [module])["file"])[key]
        a = a[:, units] if units else a
        return a.reshape(len(a), -1).astype(np.float64)

    tensors = _learned_tensors(model, module if fake_scope == "module" else fake_scope)
    if not tensors:
        raise ValueError(f"nothing to fake in scope {fake_scope!r} (no learned tensors): choose a scope with weights")
    seeds = max(1, int(seeds))
    real = _oof(acts(), y, kind, score, g)
    by_arm = {}
    for arm in ARMS:
        preds = []
        for s in range(seeds):
            with _faked(tensors, arm, seed=s):
                preds.append(_oof(acts(), y, kind, score, g))
        by_arm[arm] = preds
    arm_score = {a: float(np.mean([np.mean([score(y, p) for p in P]) for P in by_arm[a]])) for a in ARMS}
    best = max(ARMS, key=lambda a: arm_score[a])
    rmean, fmean, se, se_real = _paired(y, real, by_arm[best], score, g,
                                        n_boot=200 if score.domain is not None else 400)
    chance = 0.0
    if score.domain is not None:                       # the domain metric's own chance: shuffled predictions
        rng = np.random.default_rng(0)
        chance = float(np.mean([score(y[rng.permutation(len(y))], real[0]) for _ in range(50)]))
    margin = rmean - fmean
    passed = bool(margin > 2 * se and rmean - chance > 2 * se_real)
    vid = f"v_{int(time.time())}_{uuid.uuid4().hex[:4]}"
    numel = int(sum(t.numel() for _, t in tensors))
    out = {"verification": vid, "t": time.time(), "domain": domain, "model": rec.get("source"),
           "revision": rec.get("revision"), "module": module, "units": units, "n_inputs": len(xs), "kind": kind,
           "claim": claim, "target": (f"task:{task}" if task else "stimuli" if st is not None else "values"),
           "metric": score.name, "chance": round(chance, 4), "target_transform": transform,
           "real": round(rmean, 4), "fake": round(fmean, 4), "best_fake_arm": best,
           "fake_by_arm": {a: round(v, 4) for a, v in arm_score.items()}, "margin": round(margin, 4),
           "se": round(se, 4), "real_se": round(se_real, 4), "passed": passed, "grouped": g is not None,
           "fake_scope": fake_scope if isinstance(fake_scope, str) else list(fake_scope),
           "faked": {"tensors": len(tensors), "numel": numel, "examples": [n for n, _ in tensors[:6]]},
           "seeds": seeds,
           "method": ("closed-form ridge decoding, 5-fold x 4 repeats out of fold, strength chosen by inner CV on the "
                      "training folds (grouped when groups are given); fakes: random and permuted, best arm, "
                      f"{seeds} seeds each; paired bootstrap over rows/groups; passed = margin > 2 SE and real "
                      "above chance by 2 SE")}
    with open(_lib(domain) / "verifications.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    return out


# ------------------------------------------------------------------------------------------------ registration
def _verifications(domain: str) -> dict:
    f = RUNS / domain / "library" / "verifications.jsonl"
    return {r["verification"]: r for r in map(json.loads, f.read_text().splitlines()) if r} if f.exists() else {}


def _used_verifications(domain: str) -> dict[str, str]:
    """verification id -> the library part it already proves."""
    used = {}
    lib = RUNS / domain / "library"
    for card in lib.glob("*/card.json"):
        try:
            c = json.loads(card.read_text())
        except Exception:
            continue
        for p in c.get("verifications", []):
            vid = p.get("verification") if isinstance(p, dict) else p
            if vid:
                used.setdefault(vid, c.get("name", card.parent.name))
    return used


def _repo_of_snapshot(p: str) -> str | None:
    """'.../models--org--name/snapshots/<rev>/...' -> 'org/name'."""
    m = re.search(r"models--([^/]+?)--([^/]+)/snapshots/", str(p))
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _binds(proof: dict, donor: dict, cut: dict, files: list[Path]) -> str | None:
    """None if the verification is OF this part's cut, else why not."""
    src = str(proof.get("model") or "")
    repo = str((donor or {}).get("repo") or "")
    rev = (donor or {}).get("revision")
    src_real = os.path.realpath(os.path.expanduser(src)) if src and (src.startswith(("/", "~", ".")) or os.path.exists(src)) else None
    of_files = bool(src_real) and any(src_real == str(f) or src_real.startswith(str(f) + os.sep) for f in files)
    of_donor = bool(repo) and (src == repo or (src_real and _repo_of_snapshot(src_real) == repo)
                               or (_repo_of_snapshot(src) == repo))
    if not (of_files or of_donor):
        return (f"its model {src!r} is neither the declared donor {repo!r} nor one of the files being registered")
    if of_donor and rev and proof.get("revision") and str(proof["revision"]) != str(rev):
        return f"it verified revision {proof['revision']}, the donor declares {rev}"
    if not of_files:
        roots = [m for m in [cut.get("module"), *(cut.get("span") or []), *(cut.get("modules") or [])]
                 if isinstance(m, str) and m]
        if not roots:
            return "the cut names no module (give cut.module, or cut.span / cut.modules)"
        mod = str(proof.get("module") or "")
        if not any(mod == r or mod.startswith(r + ".") for r in roots):
            return f"it verified module {mod!r}, which is not the cut {roots} or inside it"
        cu, vu = cut.get("units"), proof.get("units")
        if cu and vu and not set(map(int, cu)) <= set(map(int, vu)):
            return "the cut's units are not among the verified units"
    return None


def register_part(name: str, files: list[str], computes: str, donor: dict, cut: dict, grain: str, in_domain: bool,
                  verifications: list[str], notes: str = "") -> dict:
    """Register a proven part in this lab's library (module docstring). donor: {repo, revision}. cut: {module (or
    span / modules), units | directions, how}."""
    domain = _domain()
    name = "".join(ch for ch in str(name) if ch.isalnum() or ch in "_-")
    if not name:
        raise ValueError("give the part a name (letters, digits, _ -)")
    if grain not in GRAINS:
        raise ValueError(f"grain must be one of {GRAINS}")
    if not isinstance(cut, dict) or not isinstance(donor, dict):
        raise ValueError("donor and cut must be objects: donor {repo, revision}, cut {module, units/directions, how}")
    if not files:
        raise ValueError("give the part's files")
    ws = paths.workspace()
    if ws is None:
        raise ValueError("register_part copies files from a session workspace; AUTOFM_WS is not set")
    srcs = []
    for f in files:
        p = paths.confine_tree(f, "read", allow_symlinks=False)         # workspace, model caches, code: never sealed
        if not (p == ws or ws in p.parents):
            raise PermissionError(f"{f}: only files in your workspace ({ws}) can be registered")
        if not p.exists():
            raise ValueError(f"file not found: {f}")
        srcs.append(p)
    known = _verifications(domain)
    unknown = [v for v in verifications if v not in known]
    if unknown:
        raise ValueError(f"unknown verification ids {unknown}: cite ids that verify_cut returned in this lab")
    used = _used_verifications(domain)
    reused = {v: used[v] for v in verifications if v in used}
    if reused:
        raise ValueError(f"verifications already prove other library parts: {reused}; a verification proves one part")
    proofs = [known[v] for v in verifications]
    unbound = {p["verification"]: why for p in proofs if (why := _binds(p, donor, cut, srcs))}
    if unbound:
        raise ValueError(f"verifications that are not of this cut: {unbound}")
    passed = [p for p in proofs if p.get("passed")]
    if not passed:
        raise ValueError(f"none of the {len(proofs)} cited verifications of this cut passed")
    dst = _lib(domain) / name
    if dst.exists():
        raise ValueError(f"library part {name!r} exists; choose a new name (parts are never overwritten)")
    dst.mkdir(parents=True)
    try:
        for p in srcs:
            if p.is_dir():
                shutil.copytree(p, dst / p.name, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(p, dst / p.name, follow_symlinks=False)
        bad = [str(q) for q in dst.rglob("*") if q.is_symlink()]
        if bad:
            raise PermissionError(f"symlinks appeared while copying: {bad[:3]}")
    except BaseException:
        shutil.rmtree(dst, ignore_errors=True)
        raise
    tally = f"{len(passed)} of {len(proofs)}"
    card = {"name": name, "domain": domain, "t": time.time(), "computes": computes, "donor": donor, "cut": cut,
            "grain": grain, "in_domain": bool(in_domain), "verifications": proofs, "passed": tally,
            "files": sorted(p.name for p in dst.iterdir()), "notes": notes}
    (dst / "card.json").write_text(json.dumps(card, indent=1))
    with open(_lib(domain) / "library.jsonl", "a") as f:
        f.write(json.dumps({k: card[k] for k in ("name", "domain", "t", "computes", "grain", "in_domain")}
                           | {"best_margin": max(p["margin"] for p in passed), "passed": tally}) + "\n")
    return {"registered": name, "path": str(dst), "passed": tally}


def library_cards(domain: str) -> list[dict]:
    """The lab's own registered parts (newest last): its working record of verified cuts, so merge sessions know what
    extract sessions found. Labs do not share libraries: each lab finds its parts by experiment, from the world's
    models, for its own hypotheses."""
    out = []
    f = RUNS / domain / "library" / "library.jsonl"
    if f.exists():
        out += [json.loads(l) | {"path": str(RUNS / domain / "library" / json.loads(l)["name"])}
                for l in f.read_text().splitlines() if l.strip()]
    return sorted(out, key=lambda r: r.get("t", 0))
