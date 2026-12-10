"""DIAGNOSE: why does the machine fail? The need comes from the machine, not from the score.

On TRAINING rows only (rows.train_rows: never dev or test), cross-validated, scored with the benchmark's own metric:
  1. READOUT BY STAGE: how well each task can be read out of the stream after the reader and after every block, both
     averaged over positions and position-aware (mean, max and segment means), with closed-form ridge probes (the
     ridge strength chosen by an inner CV on the training folds; whole groups held out when the domain has groups).
  2. COMBINATION: a nonlinear closed-form probe at the best stage -- the best stage's features PLUS random Fourier
     features of its top principal directions -- so it contains the best linear readout and can only add to it.
  3. CEILING: what the same rows allow, measured, never assumed: the adapter's reference(task) recomputed by TRAIN
     cross-validation on the same rows and folds (its "dev" is the held-out fold of the training rows), and, for each
     donor you name (donors=[{"repo", "module", "revision"}]), a probe of that donor's native features at that
     module on the same rows ("readable in donor X at module m: score"). A candidate is a ceiling only if it reads
     the task better than the machine's best readout (one the machine matches or exceeds bounds nothing). With no
     ceiling, tasks below the median best readout of the diagnosed tasks are weak.
  4. ERROR GROUPS: inputs grouped by the machine's own earliest representation (k-means after the reader), each
     group's error rate and a few raw examples; and, with properties_file (a .py in your workspace defining
     properties(inputs) -> {name: [value per input]}), error rates of each property's low and high quartile.
Every difference is decided with a PAIRED bootstrap over the same rows (or groups): it counts when it exceeds 2 SE
and the practical floor `margin`. The labels (gap):
  lost               the stream holds it, the head does not read it (best readout - head-like readout > 2 SE):
                     adapt the readout, write-back or width; no new part
  unused             only a nonlinear combination reads it (nonlinear - best linear > 2 SE): add a computation
                     that combines
  needs_information  the head reads what the stream holds and the task is WEAK (its best readout lies below the
                     ceiling by > 2 SE, or below the median when no ceiling exists): the machine lacks knowledge --
                     borrow it via the reasoning chain (function -> pressure argument -> localize -> carry over)
  served             the head reads what the stream holds and the task is strong
A task that is lost or unused AND weak also lists "needs_information" under "also".
The numbers, SEs and ceilings are all reported: read them, not only the label.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from ..machine import Machine, recipes

N_BOOT = 200
DIAG_LAMS = np.logspace(-4, 2, 8)


@torch.no_grad()
def _stages(machine: Machine, raws: list, batch: int = 32) -> dict:
    """Stream after the reader and after each block: {stage: (pooled mean (n, W), position features (n, (S+2)W))}."""
    from ..solve import HEAD_POS_TEMPLATE
    import types
    mod = types.ModuleType("diag_pos")
    exec(HEAD_POS_TEMPLATE.format(segs=8), mod.__dict__)
    names = [machine.bp["reader"], *machine.bp.get("blocks", [])]
    acc = {n: ([], []) for n in names}
    order = np.argsort([len(x) if hasattr(x, "__len__") else 0 for x in raws], kind="stable")
    for i in range(0, len(raws), batch):
        idx = order[i:i + batch]
        chunk = [raws[j] for j in idx]
        ctx = {"raw": chunk, "device": machine.device, "mask": None, "task": None, "kind": None}
        snap = lambda: (ctx["mask"].clone() if isinstance(ctx.get("mask"), torch.Tensor) else ctx.get("mask"))
        s = machine.parts[names[0]](chunk, ctx=ctx)
        outs = {names[0]: (s, snap())}             # each stage keeps the mask that applied when it ran
        for b in names[1:]:
            s = machine._block(b, s, ctx)
            outs[b] = (s, snap())
        for n, (st, m) in outs.items():
            pos = mod.pos_features(st, m).float().cpu().numpy()
            w = st.shape[-1]
            acc[n][0].append((idx, pos[:, :w]))
            acc[n][1].append((idx, pos))
    res = {}
    for n, (mean_l, pos_l) in acc.items():
        def gather(lst):
            d = lst[0][1].shape[1]
            out = np.zeros((len(raws), d))
            for idx, f in lst:
                out[idx] = f
            return out
        res[n] = (gather(mean_l), gather(pos_l))
    return res


def _pca(X, dims: int = 64):
    """Top principal directions, label-free (fitted on all rows; no target enters)."""
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:dims].T
    return Z / (Z.std(0) + 1e-9)


def _rff(Z, features: int = 1024, seed: int = 0):
    rng = np.random.default_rng(seed)
    gamma = 1.0 / Z.shape[1]
    Wr = rng.normal(0, np.sqrt(2 * gamma), (Z.shape[1], features))
    br = rng.uniform(0, 2 * np.pi, features)
    return np.sqrt(2.0 / features) * np.cos(Z @ Wr + br) * np.sqrt(Z.shape[1])


def _kmeans(X, k: int = 4, iters: int = 30, seed: int = 0):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    rng = np.random.default_rng(seed)
    C = Z[rng.choice(len(Z), k, replace=False)]
    for _ in range(iters):
        lab = ((Z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([Z[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return lab


def _example(x, n: int = 80):
    return (x[:n] + ("..." if len(x) > n else "")) if isinstance(x, str) else str(x)[:n]


class _Probe:
    """Out-of-fold predictions of one readout on the task's rows, its score, and paired comparisons."""

    def __init__(self, name: str, P: np.ndarray, y, score, draws):
        self.name, self.P, self.y, self.score, self.draws = name, P, y, score, draws
        self.value = float(score(y, P))
        self.boot = np.array([score(y[i], P[i]) for i in draws])

    def vs(self, other: "_Probe") -> tuple[float, float]:
        """(self - other, paired bootstrap SE over the same resampled rows)."""
        return self.value - other.value, float(np.std(self.boot - other.boot))


def _oof(X, y, kind, score, groups, folds) -> np.ndarray:
    """Out-of-fold ridge prediction scores (n, C) on the given outer folds; strength by inner CV on training folds."""
    from ..library import _folds, _onehot, _ridge_preds
    Y = _onehot(y, kind)
    out = np.zeros((len(y), Y.shape[1]))
    for tr, te in folds:
        inner = _folds(len(tr), 3, groups[tr] if groups is not None else None, y[tr], kind, seed=1000)
        if inner:
            acc = np.zeros(len(DIAG_LAMS))
            for itr, ite in inner:
                acc += [score(y[tr][ite], P) for P in _ridge_preds(X[tr][itr], Y[tr][itr], X[tr][ite], DIAG_LAMS)]
            lam = DIAG_LAMS[int(np.argmax(acc))]
        else:
            lam = DIAG_LAMS[len(DIAG_LAMS) // 2]
        out[te] = _ridge_preds(X[tr], Y[tr], X[te], [lam])[0]
    return out


def _reference_oof(dom, task: str, x: list, y: np.ndarray, folds, kind: str):
    """The adapter's reference(task) recomputed by TRAIN cross-validation on exactly these rows and folds: while it
    runs, load(task, "train") returns the fold's training rows and load(task, "dev") its held-out training rows;
    load_sealed is refused and any Python open under ~/.autofm raises. The predictions it scores are captured from
    its metric() calls, so the comparison with the machine is paired row by row. Returns (oof predictions or None,
    per-fold scores)."""
    from .. import paths
    orig_load, orig_metric, orig_sealed = dom.load, dom.metric, getattr(dom, "load_sealed", None)
    fold_scores, oof, aligned = [], np.zeros(len(y), dtype=object), True
    try:
        for tr, te in folds:
            calls = []

            def load(t, split, tr=tr, te=te):
                if t != task:
                    raise PermissionError(f"diagnosing {task}: the reference may only load {task}")
                if split == "train":
                    return [x[i] for i in tr], y[tr].copy()
                if split == "dev":
                    return [x[i] for i in te], y[te].copy()
                raise PermissionError(f"split {split!r} is not available while diagnosing")

            def metric(t, yt, yp, calls=calls):
                v = orig_metric(t, yt, yp)
                calls.append((float(v), np.asarray(yt), np.asarray(yp)))
                return v

            def sealed(*a, **k):
                raise PermissionError("the sealed split is not available while diagnosing")
            dom.load, dom.metric = load, metric
            if orig_sealed is not None:
                dom.load_sealed = sealed
            with paths.sealed_reads_denied():
                ref = float(dom.reference(task))
            fold_scores.append(ref)
            hits = [c for c in calls if len(c[1]) == len(te) and np.array_equal(c[1], y[te]) and abs(c[0] - ref) < 1e-9]
            if hits:
                for j, i in enumerate(te):
                    oof[i] = hits[0][2][j]
            else:
                aligned = False
    finally:
        dom.load, dom.metric = orig_load, orig_metric
        if orig_sealed is not None:
            dom.load_sealed = orig_sealed
    if not aligned:
        return None, fold_scores
    pred = np.stack([np.asarray(v) for v in oof]) if np.ndim(oof[0]) else np.asarray(oof.tolist())
    return pred, fold_scores


def _donor_features(donors: list[dict], task_inputs: dict, log) -> list[dict]:
    """Load each donor once (pinned revision when given), probe its module on every task's rows, unload."""
    from . import see
    out = []
    for dn in donors:
        rec = {"repo": dn["repo"], "module": dn["module"], "revision": dn.get("revision"), "features": {}}
        out.append(rec)
        h = None
        try:
            src = dn["repo"]
            if dn.get("revision") and not os.path.isdir(src):
                from huggingface_hub import snapshot_download
                try:
                    src = snapshot_download(src, revision=dn["revision"], local_files_only=True)
                except Exception:
                    src = snapshot_download(src, revision=dn["revision"],
                                            ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite",
                                                             "*.mlmodel", "flax_model*", "tf_model*", "*.gguf"])
            h = see.load_model(src, bool(dn.get("trust_remote_code", False)), dn.get("model_class", "auto"))["handle"]
            key = dn["module"].replace(".", "__")
            for t, xs in task_inputs.items():
                f = see.probe(h, list(xs), [dn["module"]], reduce=dn.get("reduce", "mean"),
                              max_length=int(dn.get("max_length", 1024)))["file"]
                a = np.load(f)[key]
                rec["features"][t] = a.reshape(len(a), -1).astype(np.float64)
                os.unlink(f)
        except BaseException as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            log(f"donor {dn.get('repo')} failed: {rec['error']}")
        finally:
            if h is not None:
                see.MODELS.pop(h, None)
                import gc
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    return out


def _run(domain_name: str, machine_dir: str, tasks: list[str], rows: int, margin: float,
         properties_file: str | None, donors: list[dict] | None, log=print) -> dict:
    from ..library import _Score, _boot_index, _folds
    from ..machine import best_device
    from ..rows import train_rows
    from ..solve import _ridge, _targets, derive
    from ..tasks import load_task, metric_of
    dom = load_task(domain_name)
    m = Machine(Path(machine_dir))
    try:
        m.to_device(best_device())
    except Exception:
        m.to_device("cpu")
    upstream = [n for n in m.derived() if n != m.bp["head"]]
    if upstream:                                     # recipes the stream depends on are fitted as the judge would
        derive(m, train_rows(dom), metric=lambda t, yt, yp: metric_of(dom, t, yt, yp), only=upstream)
    head_spec = recipes(m.bp["parts"][m.bp["head"]])
    head_reads = "position" if any(r["solver"] == "head_pos" for r in head_spec) else "mean"
    props = None
    if properties_file:                              # the scientist's own named properties (domain knowledge is theirs)
        import importlib.util
        spec = importlib.util.spec_from_file_location("diag_props", properties_file)
        pm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pm)
        props = pm.properties
    data = {}
    for t, kind, x, y, g in train_rows(dom, tasks, groups=True):
        i = np.sort(np.random.default_rng(1).permutation(len(x))[:rows])
        data[t] = (kind, [x[j] for j in i], np.asarray(y)[i], None if g is None else np.asarray(g)[i])
    dfeat = _donor_features(donors, {t: v[1] for t, v in data.items()}, log) if donors else []
    has_ref = hasattr(dom, "reference")
    report = {"machine": str(machine_dir), "rows_per_task": rows, "head_reads": head_reads, "margin": margin,
              "statistics": f"paired bootstrap over rows (or groups), {N_BOOT} resamples; a difference counts when it "
                            f"exceeds 2 SE and the floor {margin}",
              "donors": [{k: v for k, v in d.items() if k != "features"} for d in dfeat], "tasks": {}}
    for t, (kind, x, y, g) in data.items():
        score = _Score(kind, dom, t)
        folds = _folds(len(y), 5, g, y, kind, seed=0)
        draw = _boot_index(len(y), g, np.random.default_rng(7))
        draws = [draw() for _ in range(N_BOOT)]
        st = _stages(m, x)
        names = list(st)
        probes = {}
        for n in names:
            for v, Xv in (("mean", st[n][0]), ("position", st[n][1])):
                probes[(n, v)] = _Probe(f"{n}/{v}", _oof(Xv, y, kind, score, g, folds), y, score, draws)
        table = {n: {v: round(probes[(n, v)].value, 4) for v in ("mean", "position")} for n in names}
        last = names[-1]
        head_like = probes[(last, "position" if head_reads == "position" else "mean")]
        best = max(probes.values(), key=lambda p: p.value)
        best_stage, best_view = best.name.rsplit("/", 1)
        Xb = st[best_stage][1 if best_view == "position" else 0]
        Xnl = np.concatenate([Xb, _rff(_pca(Xb))], 1)
        nonlin = _Probe("nonlinear", _oof(Xnl, y, kind, score, g, folds), y, score, draws)
        reader = max(table[names[0]].values())
        lost_d, lost_se = best.vs(head_like)
        nl_d, nl_se = nonlin.vs(best)
        # ceiling candidates, each paired with the machine's best readout on the same rows
        ceilings = []
        if has_ref:
            try:
                pred, fs = _reference_oof(dom, t, x, y, folds, kind)
                if pred is not None:
                    pr = _Probe("reference", pred, y, lambda yy, pp: float(dom.metric(t, yy, pp)), draws)
                    d_, se_ = pr.vs(best)
                    ceilings.append({"source": "reference (adapter, train CV on these rows)", "score": round(pr.value, 4),
                                     "minus_best": round(d_, 4), "se": round(se_, 4)})
                else:
                    ref = float(np.mean(fs))
                    se_ = float(np.sqrt(np.var(fs) / max(len(fs) - 1, 1) + np.var(best.boot)))
                    ceilings.append({"source": "reference (adapter, train CV; fold-level SE)", "score": round(ref, 4),
                                     "minus_best": round(ref - best.value, 4), "se": round(se_, 4)})
            except BaseException as e:
                ceilings.append({"source": "reference", "error": f"{type(e).__name__}: {str(e)[:200]}"})
        for dn in dfeat:
            F = dn["features"].get(t)
            if F is None:
                continue
            pd_ = _Probe(f"donor {dn['repo']} at {dn['module']}", _oof(F, y, kind, score, g, folds), y, score, draws)
            d_, se_ = pd_.vs(best)
            ceilings.append({"source": f"readable in donor {dn['repo']} at module {dn['module']}",
                             "score": round(pd_.value, 4), "minus_best": round(d_, 4), "se": round(se_, 4)})
        # a candidate is a CEILING only if it reads the task better than the machine's own best readout; one the
        # machine already matches or exceeds bounds nothing (a knowledge-free reference at the machine's level says
        # the machine adds nothing there, not that the task is strong)
        for c in ceilings:
            if "score" in c:
                c["status"] = "above the machine" if c["score"] > best.value else "exceeded by the machine"
        above = [c for c in ceilings if c.get("status") == "above the machine"]
        top = max(above, key=lambda c: c["score"]) if above else None
        entry = {"readout_by_stage": table, "head_reads": round(head_like.value, 4),
                 "best": {"stage": best_stage, "view": best_view, "score": round(best.value, 4)},
                 "best_minus_head": {"diff": round(lost_d, 4), "se": round(lost_se, 4)},
                 "nonlinear": {"score": round(nonlin.value, 4), "minus_best": round(nl_d, 4), "se": round(nl_se, 4)},
                 "nonlinear_on_top64": round(nonlin.value, 4), "linear_on_top64": round(best.value, 4),
                 "reader_floor": round(reader, 4), "ceilings": ceilings,
                 "ceiling": top, "lost": bool(lost_d > max(2 * lost_se, margin)),
                 "unused": bool(nl_d > max(2 * nl_se, margin))}
        entry["weak"] = bool(top["minus_best"] > max(2 * top["se"], margin)) if top is not None else None
        # where the head-like readout fails: by the machine's own grouping and by named properties
        Xh = st[last][1 if head_reads == "position" else 0]
        Y = _targets(y, kind)
        idx = np.random.default_rng(0).permutation(len(Xh))
        half = len(idx) // 2
        W, b = _ridge(Xh[idx[:half]], Y[idx[:half]], 10.0)
        te = idx[half:]
        P = Xh[te] @ W + b
        wrong = (P.argmax(1) != Y[te].argmax(1)) if kind == "classification" else np.abs(P[:, 0] - Y[te][:, 0])
        slices = {}
        groups_ = _kmeans(st[names[0]][0][te])
        for gi in range(groups_.max() + 1):
            sel = groups_ == gi
            if sel.sum() >= 5:
                slices[f"group_{gi}"] = {"size": int(sel.sum()), "error": round(float(np.mean(wrong[sel])), 3),
                                         "examples": [_example(x[te[j]]) for j in np.flatnonzero(sel)[:3]]}
        if props:
            vals = props([x[j] for j in te])
            for k, v in vals.items():
                v = np.asarray(v, dtype=float)
                q = np.quantile(v, [0.25, 0.75])
                lo, hi = v <= q[0], v >= q[1]
                if lo.sum() > 5 and hi.sum() > 5:
                    slices[k] = {"low_quartile_error": round(float(np.mean(wrong[lo])), 3),
                                 "high_quartile_error": round(float(np.mean(wrong[hi])), 3)}
        entry["error_slices"] = slices
        report["tasks"][t] = entry
        log(f"{t}: best {best.value:.3f} ({best.name}), head-like {head_like.value:.3f}, nonlinear {nonlin.value:.3f}"
            + (f", ceiling {top['score']:.3f} ({top['source']})" if top else ""))
    # weak without a ceiling: below the median best readout of the diagnosed tasks
    med = float(np.median([e["best"]["score"] for e in report["tasks"].values()])) if report["tasks"] else 0.0
    for t, e in report["tasks"].items():
        if e["weak"] is None:
            e["weak"] = bool(e["best"]["score"] < med)
            why = ("no ceiling: the machine already reads it as well as every candidate" if e["ceilings"]
                   else "no ceiling candidate")
            e["weak_by"] = (f"{why}; {'below' if e['weak'] else 'at or above'} the median best readout {med:.4f} of "
                            "the diagnosed tasks")
        else:
            c = e["ceiling"]
            e["weak_by"] = (f"ceiling {c['score']} ({c['source']}) is {c['minus_best']:+.4f} (SE {c['se']}) above the "
                            f"best readout: {'more' if e['weak'] else 'not more'} than 2 SE and {margin}")
        gap = "lost" if e["lost"] else "unused" if e["unused"] else "needs_information" if e["weak"] else "served"
        e["gap"] = gap
        e["also"] = ["needs_information"] if gap in ("lost", "unused") and e["weak"] else []
    report["summary"] = {g: [t for t, e in report["tasks"].items() if e["gap"] == g]
                         for g in ("lost", "unused", "needs_information", "served")}
    report["summary"]["weak"] = [t for t, e in report["tasks"].items() if e["weak"]]
    report["reading"] = ("lost: the stream holds it, the head does not read it -- adapt (readout, write-back, width). "
                         "unused: only a nonlinear combination reads it -- add a computation that combines. "
                         "needs_information: the head reads what the stream holds and the task is weak (below its "
                         "ceiling: the adapter's reference on the same training rows, or a donor's readout) -- the "
                         "machine lacks knowledge: reason the chain (function -> pressure argument -> localize -> "
                         "carry over) for a part. served: strong, and the head reads what the stream holds. "
                         "Recurring gaps across tasks are foundation-model needs. Decided at 2 paired-bootstrap SE and "
                         f"at least {margin} on the benchmark's metric, {rows} training rows, 5-fold CV.")
    return report


def diagnose(domain_name: str, machine_dir: str, tasks: list[str] | None = None, rows: int = 800,
             margin: float = 0.03, properties_file: str | None = None, donors: list[dict] | None = None,
             timeout_s: int = 3 * 3600) -> dict:
    """Diagnose a machine (module docstring). It runs in a separate process that may not read ~/.autofm, write
    outside its own temporary folder or start programs (machine parts, recipes, the properties file and donors are
    code). machine_dir: a machine in the workspace, a lab artifact or a library part; properties_file: a .py in the
    workspace; donors: [{"repo": hub id or a folder, "module": name, "revision": optional, "trust_remote_code",
    "model_class", "max_length", "reduce"}]."""
    import subprocess
    import tempfile
    from .. import paths
    from ..rows import task_list
    from ..tasks import ROOT, RUNS, load_task
    dom = load_task(domain_name)
    names = task_list(dom, tasks)
    rows = max(50, int(rows))
    extra = [RUNS / domain_name / "artifacts", RUNS / domain_name / "library"]
    md = paths.confine_tree(machine_dir, "read", extra_allowed=extra)
    if not (md / "blueprint.json").is_file():
        raise ValueError(f"{machine_dir} is not a machine folder")
    pf = None
    if properties_file:
        pf = paths.confine(properties_file, "read")
        ws = paths.workspace()
        if ws is None or ws not in pf.parents or pf.suffix != ".py" or not pf.is_file():
            raise PermissionError("properties_file must be a .py file in your workspace")
    clean = []
    for dn in donors or []:
        if not isinstance(dn, dict) or not dn.get("repo") or not dn.get("module"):
            raise ValueError("each donor is {'repo': ..., 'module': ..., 'revision': optional}")
        repo = str(dn["repo"])
        if repo.startswith(("/", "~", ".")) or os.path.exists(os.path.expanduser(repo)):
            repo = str(paths.confine_tree(repo, "read", extra_allowed=extra))
        clean.append({**dn, "repo": repo})
    with tempfile.TemporaryDirectory(prefix="autofm_diagnose_") as tmp:
        tmp = Path(tmp)
        (tmp / "job.json").write_text(json.dumps({"domain": domain_name, "machine": str(md), "tasks": names,
                                                  "rows": rows, "margin": float(margin),
                                                  "properties_file": str(pf) if pf else None, "donors": clean}))
        env = {**os.environ, "PYTHONPATH": str(ROOT), "AUTOFM_WS": str(tmp)}
        with open(tmp / "log.txt", "w") as log:
            try:
                rc = subprocess.run([sys.executable, "-B", "-m", "autofm.tools.diagnose", "--job", str(tmp)],
                                    cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout_s).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        out = json.loads((tmp / "report.json").read_text()) if (tmp / "report.json").exists() else None
        if not out or "error" in out and "tasks" not in out:
            tail = (tmp / "log.txt").read_text(errors="ignore")[-2500:]
            raise RuntimeError(f"diagnose failed ({(out or {}).get('error') or rc})\n--- log tail ---\n{tail}")
    out["machine"] = str(machine_dir)
    return out


def _job(jobdir: str) -> None:
    import traceback
    from .. import paths
    jd = Path(jobdir)
    paths.guard([jd])
    try:
        job = json.loads((jd / "job.json").read_text())
        rep = _run(job["domain"], job["machine"], job["tasks"], job["rows"], job["margin"], job["properties_file"],
                   job["donors"], log=lambda s: print(s, flush=True))
    except BaseException as e:
        rep = {"error": f"{type(e).__name__}: {str(e)[:1500]}", "traceback": traceback.format_exc()[-4000:]}
    (jd / "report.json").write_text(json.dumps(rep, default=str))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--job":
        _job(sys.argv[2])
    else:
        raise SystemExit("usage: python -m autofm.tools.diagnose --job <folder>")
