"""Closed-form solvers for DERIVED parts: weights computed from the machine upstream, never trained.

A part declares its recipe in the blueprint: "derive": {"solver": <name>, "args": {...}} (or a list of them, run in
order). The judge re-runs every recipe in every arm (real and fake) from TRAINING rows only, so a fake arm gets the
same recipe applied to the fake features. The scientist runs the same recipe with the `solve` tool to fill the part's
weights while building. Stored derived weights are only a CACHE of what the recipe gives on the panel's training rows:
the judge re-derives them in every arm (milestones re-derive them for every task), so caches for extra tasks are
never needed.

derive(machine, task_rows, metric) -> {part: {"solvers": [names], "keys": [weight keys the recipes wrote]}}
solve_part(...) records each derived part's "recipe_keys" (the union of the keys its recipes write) in the blueprint:
the judge fakes only the OTHER tensors (knowledge) and re-derives these in every arm. Keys a part's recipes no
longer produce are dropped from its weights (a stale edit delta or connector would otherwise stay as a fixed,
label-fitted weight). It runs on TRAINING rows only (rows.train_rows: the judge's own training subset), on a copy of
the machine in a separate, guarded process, and writes the machine folder only when the solved copy runs.

Solvers (all closed form: linear algebra, no iteration, no optimizer):
  head_ridge      per task, ridge regression from the pooled stream entering the head to the task's targets (one-hot
                  classes or values); the ridge strength is chosen per task on an inner 20% split of the training rows
                  among a few values (an A/B choice, closed form each). Keys W__<task>, b__<task>.
  head_centroid   per classification task, class centroids of the standardized stream: score = x.mu_c - |mu_c|^2/2;
                  regression tasks of the same domain get head_ridge (each task by its own kind).
  connector_pca   a block's native features (block.native(stream, ctx)) -> top-k principal directions. Keys conn.mu,
                  conn.P (d x k).
  connector_pls   the k directions of the block's native features that covary most with the tasks' targets
                  (SVD of the cross-covariance, stacked over tasks). Keys conn.mu, conn.P.
  connector_null  write a block's output into the stream WITHOUT overwriting what it carries: the k lowest-variance
                  directions of the stream entering the block (conn.B, W x k) are replaced by the top k principal
                  directions of the block's native output (conn.mu, conn.P, D x k). Apply:
                  out = s - (s @ B) B^T + ((native - mu) @ P * conn.scale) B^T  (null-space write, as in
                  AlphaEdit's null-space editing, here for a connector). Everything is measured per TOKEN (valid
                  positions), as null_write applies it: each written direction gets the per-token spread of a typical
                  USED stream direction (sqrt of the median non-zero eigenvalue of the stream entering the block, so
                  zero-padded channels do not shrink it), or args target_std. Reports conn.q_written_std,
                  conn.q_stream_std and their ratio conn.q_ratio. args k, target_std.
  junction        an input junction for a block holding a borrowed piece (autofm/junction.py): args method
                  "ortho" | "affine" (paired with block.donor_input), "shared" (paired by a hypothesis: the block's
                  anchors() render one variable in both fields; args fit "affine" | "ortho"; reports
                  <prefix>.q_heldout_r2 and .q_shuffled_r2) or "moments" (unpaired, block.donor_samples()),
                  prefix (default "junc"), max_rows. Keys <prefix>.mu, .sd, .M, .mu_t, .sd_t.
  head_pos        position-preserving head: per task, ridge from [mean, max, and the means of SEG equal segments of
                  the valid positions] of the stream entering the head (keeps WHERE things are, which a mean erases).
                  Use with use_head_template (writes HEAD_POS_TEMPLATE). args segs (default 8), lams. Ridge switches
                  to its dual form when features outnumber rows.
  edit            closed-form edit INSIDE a borrowed layer, from task data: for the nn.Linear at args module (dotted
                  path inside the part), the k output directions U that covary most with the tasks' targets (PLS:
                  SVD of the stacked cross-covariance of its pooled outputs with the targets) are amplified:
                  delta W = a U U^T W, delta b = a U U^T b, with a chosen among args alphas (default 0, .5, 1, 2, 4)
                  by an A/B on DISJOINT training rows (U from one half, a scored on the other, with the benchmark's
                  metric; closed-form ridge on the stream right AFTER the edited part, so no downstream part's cached
                  weights enter the choice). Stored as edit.<module>.weight / .bias deltas; the machine adds them when
                  it builds the part. Several edits of one part are keyed by their module and run in order, each on
                  the donor weights plus the edits before it (derive drops every edit delta before re-solving).
  recipe          the scientist's OWN closed-form recipe: parts/<name>.recipe.py defines
                  solve(data, args) -> {key: array}, where data = {task: {"X": (n, d) pooled stream entering the part
                  (or block.native() output with args {"native": true}), "y": targets, "kind": ...}}. Same rule as every
                  solver: closed form, A/B choices allowed, no optimizer. The judge runs it in every arm.

Why recipes and not fixed weights: a weight computed from the training data must be re-computed from what each fake arm
has; fixed weights in a fake arm are scrambled instead, which makes any fake lose and inflates credit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .machine import Machine, _size, recipes

HEAD_TEMPLATE = '''import torch


class Part(torch.nn.Module):
    """Derived linear head (harness template): for ctx["task"], scores = pooled stream @ W__task + b__task. Its weights
    are solved in closed form by the recipe in the blueprint and re-derived by the judge in every arm."""

    def __init__(self, weights):
        super().__init__()
        self.w = {k: v.float() for k, v in weights.items()}

    def forward(self, s, ctx):
        s = s.float()
        if s.dim() == 3:
            m = ctx.get("mask")
            if m is not None and m.shape[1] == s.shape[1]:
                m = m.unsqueeze(-1).float()
                s = (s * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                s = s.mean(1)
        t = ctx["task"]
        W, b = self.w["W__" + t].to(s.device), self.w["b__" + t].to(s.device)
        out = s @ W + b
        return out[:, 0] if ctx.get("kind") == "regression" and out.shape[1] == 1 else out
'''


HEAD_POS_TEMPLATE = '''import torch

SEGS = {segs}


def pos_features(s, mask):
    s = s.float()
    if s.dim() == 2:
        return torch.cat([s] * (SEGS + 2), dim=1)
    B, L, W = s.shape
    m = mask.float() if (mask is not None and mask.shape[1] == L) else torch.ones(B, L, device=s.device)
    n = m.sum(1).clamp(min=1)
    mean = (s * m.unsqueeze(-1)).sum(1) / n.unsqueeze(-1)
    mx = s.masked_fill(m.unsqueeze(-1) == 0, float("-inf")).max(1).values
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    pos = (m.cumsum(1) - 1) / n.unsqueeze(-1)              # relative position of each valid token in [0, 1)
    seg = (pos * SEGS).floor().clamp(0, SEGS - 1).long()
    feats = [mean, mx]
    for j in range(SEGS):
        mj = m * (seg == j).float()
        feats.append((s * mj.unsqueeze(-1)).sum(1) / mj.sum(1).clamp(min=1).unsqueeze(-1))
    return torch.cat(feats, dim=1)


class Part(torch.nn.Module):
    """Derived position-preserving head (harness template): per task, scores = [mean, max, segment means] of the
    stream @ W__task + b__task. Solved in closed form by head_pos, re-derived by the judge in every arm."""

    def __init__(self, weights):
        super().__init__()
        self.w = {{k: v.float() for k, v in weights.items()}}

    def forward(self, s, ctx):
        f = pos_features(s, ctx.get("mask"))
        t = ctx["task"]
        out = f @ self.w["W__" + t].to(f.device) + self.w["b__" + t].to(f.device)
        return out[:, 0] if ctx.get("kind") == "regression" and out.shape[1] == 1 else out
'''


def _pool(s: torch.Tensor, mask) -> torch.Tensor:
    s = s.float()
    if s.dim() == 3:
        if mask is not None and mask.shape[1] == s.shape[1]:
            m = mask.unsqueeze(-1).float()
            return (s * m).sum(1) / m.sum(1).clamp(min=1)
        return s.mean(1)
    return s


@torch.no_grad()
def _features(machine: Machine, raws: list, name: str, native: bool, batch: int = 64) -> np.ndarray:
    """Pooled stream entering part `name`, or (native=True) the pooled output of block.native()."""
    order_ = np.argsort([_size(x) for x in raws], kind="stable")
    chunks = []
    for i in range(0, len(raws), batch):
        idx = order_[i:i + batch]
        s, ctx = machine.stream_at([raws[j] for j in idx], name)
        if native:
            out = machine.parts[name].native(s, ctx=ctx)
            f = _pool(out, ctx.get("mask") if out.dim() == 3 and ctx.get("mask") is not None and
                      ctx["mask"].shape[1] == out.shape[1] else None)
        else:
            f = _pool(s, ctx.get("mask"))
        chunks.append((idx, f.detach().cpu().numpy().astype(np.float64)))
    res = np.zeros((len(raws), chunks[0][1].shape[1]))
    for idx, f in chunks:
        res[idx] = f
    return res


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    mu, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu, Y - ym
    scale = max((Xc ** 2).sum() / X.shape[1], 1e-12)
    if X.shape[1] > X.shape[0]:                  # dual form: n x n system when features outnumber rows
        K = Xc @ Xc.T
        A = np.linalg.solve(K + lam * scale * np.eye(len(X)), Yc)
        W = Xc.T @ A
    else:
        W = np.linalg.solve(Xc.T @ Xc + lam * scale * np.eye(X.shape[1]), Xc.T @ Yc)
    return W, ym - mu @ W


def _targets(y: np.ndarray, kind: str) -> np.ndarray:
    y = np.asarray(y)
    if kind == "classification":
        return np.eye(int(y.max()) + 1)[y.astype(int)]
    return y.reshape(len(y), -1).astype(float)


def head_ridge(machine, name, task_rows, args) -> dict:
    lams = args.get("lams", [0.001, 0.01, 0.1, 1.0, 10.0])
    out = {}
    for t, kind, x, y in task_rows:
        X = _features(machine, x, name, native=False)
        Y = _targets(y, kind)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(X))
        val, fit = idx[: len(X) // 5], idx[len(X) // 5:]
        best = None
        for lam in lams:                            # A/B among closed-form solutions, on an inner split of TRAIN
            W, b = _ridge(X[fit], Y[fit], lam)
            P = X[val] @ W + b
            _SCORE["task"] = t
            score = _ab_score(P, Y[val], kind)
            if best is None or score > best[0]:
                best = (score, lam)
        W, b = _ridge(X, Y, best[1])
        out[f"W__{t}"], out[f"b__{t}"] = torch.tensor(W, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return out


@torch.no_grad()
def _pos_features(machine, raws, name, segs, batch: int = 64) -> np.ndarray:
    import types
    code = HEAD_POS_TEMPLATE.format(segs=segs)
    mod = types.ModuleType("head_pos_tmp")
    exec(code, mod.__dict__)
    order_ = np.argsort([_size(x) for x in raws], kind="stable")
    res = None
    for i in range(0, len(raws), batch):
        idx = order_[i:i + batch]
        s, ctx = machine.stream_at([raws[j] for j in idx], name)
        f = mod.pos_features(s, ctx.get("mask")).cpu().numpy().astype(np.float64)
        if res is None:
            res = np.zeros((len(raws), f.shape[1]))
        res[idx] = f
    return res


_SCORE = {"fn": None, "task": None}     # set by derive(): the benchmark's own metric, so A/B choices match the judge


def _ab_score(P, Yv, kind):
    fn, t = _SCORE["fn"], _SCORE["task"]
    if fn is not None and t is not None:
        if kind == "classification":
            return float(fn(t, Yv.argmax(1), P.argmax(1)))
        return float(fn(t, Yv[:, 0] if Yv.shape[1] == 1 else Yv, P[:, 0] if P.shape[1] == 1 else P))
    return (float(np.mean(P.argmax(1) == Yv.argmax(1))) if kind == "classification"
            else -float(np.mean((P - Yv) ** 2)))


def _ridge_ab(X, Y, kind, lams):
    idx = np.random.default_rng(0).permutation(len(X))
    val, fit = idx[: len(X) // 5], idx[len(X) // 5:]
    best = None
    for lam in lams:
        W, b = _ridge(X[fit], Y[fit], lam)
        P = X[val] @ W + b
        score = _ab_score(P, Y[val], kind)
        if best is None or score > best[0]:
            best = (score, lam)
    return best


def head_pos(machine, name, task_rows, args) -> dict:
    """Per task, how much position to keep is itself an A/B choice: mean only, mean + max, or mean + max + segment
    means (features beyond the chosen set get zero weight), each with its ridge strength."""
    segs, lams = int(args.get("segs", 8)), args.get("lams", [0.01, 0.1, 1.0, 10.0, 100.0])
    out = {}
    for t, kind, x, y in task_rows:
        _SCORE["task"] = t
        X = _pos_features(machine, x, name, segs)
        Y = _targets(y, kind)
        w = X.shape[1] // (segs + 2)
        best = None
        for used in (w, 2 * w, X.shape[1]):              # mean | mean+max | everything
            score, lam = _ridge_ab(X[:, :used], Y, kind, lams)
            if best is None or score > best[0]:
                best = (score, lam, used)
        _, lam, used = best
        Wu, b = _ridge(X[:, :used], Y, lam)
        W = np.zeros((X.shape[1], Y.shape[1]))
        W[:used] = Wu
        out[f"W__{t}"], out[f"b__{t}"] = torch.tensor(W, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return out


@torch.no_grad()
def _after(machine: Machine, raws: list, name: str, batch: int = 64) -> np.ndarray:
    """The pooled FULL stream right after part `name` (the reader or a block), lanes included."""
    order_ = np.argsort([_size(x) for x in raws], kind="stable")
    res = None
    for i in range(0, len(raws), batch):
        idx = order_[i:i + batch]
        chunk = [raws[j] for j in idx]
        ctx = {"raw": list(chunk), "device": machine.device, "mask": None, "task": None, "kind": None}
        s = machine.parts[machine.bp["reader"]](list(chunk), ctx=ctx)
        if name != machine.bp["reader"]:
            for b in machine.bp.get("blocks", []):
                s = machine._block(b, s, ctx)
                if b == name:
                    break
        f = _pool(s, ctx.get("mask")).detach().cpu().numpy().astype(np.float64)
        if res is None:
            res = np.zeros((len(raws), f.shape[1]))
        res[idx] = f
    return res


@torch.no_grad()
def edit(machine, name, task_rows, args) -> dict:
    if name == machine.bp["head"]:
        raise ValueError("edit applies inside the reader or a block (a borrowed or edited part), not the head")
    path, k = args["module"], int(args.get("k", 8))
    alphas = [float(a) for a in args.get("alphas", [0.0, 0.5, 1.0, 2.0, 4.0])]
    wkey, bkey = f"edit.{path}.weight", f"edit.{path}.bias"
    base = {kk: v for kk, v in machine._weights[name].items() if kk not in (wkey, bkey)}
    machine._weights[name] = base
    machine.parts[name] = machine._make(name, base).to(machine.device).eval()
    lin = machine.parts[name].get_submodule(path)
    if not isinstance(lin, torch.nn.Linear):
        raise ValueError(f"edit needs an nn.Linear at {path!r}; got {type(lin).__name__}")
    rng = np.random.default_rng(0)
    rows, held = [], []              # directions from `rows`, strength chosen on the disjoint `held` rows
    for t, kind, x, y in task_rows:
        n = int(args.get("rows", 600))
        i = rng.permutation(len(x))[: 2 * n]
        a, b = i[: len(i) // 2], i[len(i) // 2:]
        rows.append((t, kind, [x[j] for j in a], np.asarray(y)[a]))
        held.append((t, kind, [x[j] for j in b], np.asarray(y)[b]))
    # PLS directions of the layer's pooled output vs each task's targets, stacked
    blocks = []
    for t, kind, x, y in rows:
        cap = []
        h = lin.register_forward_hook(lambda m, inp, out: cap.append(out.detach()))
        try:
            for i in range(0, len(x), 32):
                cap.clear()
                s, ctx = machine.stream_at(x[i:i + 32], name)
                machine.parts[name](s, ctx=ctx)
                o = cap[-1].float()
                o = o.mean(1) if o.dim() == 3 else o
                blocks.append((t, o.cpu().numpy()))
        finally:
            h.remove()
    cross = []
    for t, kind, x, y in rows:
        O = np.concatenate([o for tt, o in blocks if tt == t]).astype(np.float64)
        Yt = _targets(y, kind)
        cross.append((O - O.mean(0)).T @ (Yt - Yt.mean(0)) / len(O))
    U = np.linalg.svd(np.concatenate(cross, 1), full_matrices=False)[0][:, :k]
    Ut = torch.tensor(U, dtype=torch.float32)
    W0 = lin.weight.detach().float().cpu()
    b0 = lin.bias.detach().float().cpu() if lin.bias is not None else None
    best = None
    for a in alphas:                                  # inner A/B among closed-form edits
        d = {wkey: a * (Ut @ (Ut.T @ W0))}
        if b0 is not None:
            d[bkey] = a * (Ut @ (Ut.T @ b0))
        machine.parts[name] = machine._make(name, {**base, **d}).to(machine.device).eval()
        scores = []
        for t, kind, x, y in held:
            _SCORE["task"] = t
            scores.append(_ridge_ab(_after(machine, x, name), _targets(y, kind), kind, [0.01, 0.1, 1.0, 10.0])[0])
        score = float(np.mean(scores))
        if best is None or score > best[0]:
            best = (score, a, d)
    machine.parts[name] = machine._make(name, base).to(machine.device).eval()
    print(f"edit {name}.{path}: alpha {best[1]} chosen by inner A/B (score {best[0]:.4f}; "
          f"alpha 0 = no edit)", flush=True)
    return best[2]


def head_centroid(machine, name, task_rows, args) -> dict:
    """Class centroids for classification tasks; ridge (head_ridge) for the domain's regression tasks."""
    reg = [r for r in task_rows if r[1] != "classification"]
    out = head_ridge(machine, name, reg, args) if reg else {}
    for t, kind, x, y in task_rows:
        if kind != "classification":
            continue
        X = _features(machine, x, name, native=False)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        C = np.stack([Z[np.asarray(y) == c].mean(0) if np.any(np.asarray(y) == c) else np.zeros(Z.shape[1])
                      for c in range(int(np.max(y)) + 1)], 1)
        W = C / sd[:, None]
        b = -0.5 * (C ** 2).sum(0) - (mu / sd) @ C
        out[f"W__{t}"], out[f"b__{t}"] = torch.tensor(W, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return out


def _native_all(machine, name, task_rows, cap: int = 4000):
    xs = [r for _, _, x, _ in task_rows for r in x]
    if len(xs) > cap:
        xs = [xs[i] for i in np.random.default_rng(0).choice(len(xs), cap, replace=False)]
    return _features(machine, xs, name, native=True)


def connector_pca(machine, name, task_rows, args) -> dict:
    k = int(args["k"])
    X = _native_all(machine, name, task_rows)
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return {"conn.mu": torch.tensor(mu, dtype=torch.float32), "conn.P": torch.tensor(Vt[:k].T, dtype=torch.float32)}


def connector_null(machine, name, task_rows, args) -> dict:
    from . import junction as J
    k = int(args["k"])
    raws = [r for _, _, x, _ in task_rows for r in x]
    raws = [raws[i] for i in np.random.default_rng(0).choice(len(raws), min(len(raws), 1500), replace=False)]
    S = J.stream_vectors(machine, name, raws)                  # token-level stream entering the block (its lane)
    vals, vecs = np.linalg.eigh(np.cov(S - S.mean(0), rowvar=False))
    B = vecs[:, np.argsort(vals)[:k]]                           # least-used stream directions
    used = vals[vals > 1e-8 * max(float(vals.max()), 1e-30)]
    stream_sd = float(np.sqrt(np.median(used))) if len(used) else 1.0
    target = float(args.get("target_std") or stream_sd)
    Xn = J.native_vectors(machine, name, raws)                 # token-level native output, as null_write sees it
    mu = Xn.mean(0)
    _, sv, Vt = np.linalg.svd(Xn - mu, full_matrices=False)
    P = Vt[:k].T
    sd = sv[:k] / np.sqrt(len(Xn))                             # per-token spread of each written direction
    scale = target / (sd + 1e-12)
    written = float(np.median((((Xn - mu) @ P) * scale).std(0)))
    return {"conn.B": torch.tensor(B, dtype=torch.float32), "conn.mu": torch.tensor(mu, dtype=torch.float32),
            "conn.P": torch.tensor(P, dtype=torch.float32), "conn.scale": torch.tensor(scale, dtype=torch.float32),
            "conn.q_written_std": torch.tensor([written]), "conn.q_stream_std": torch.tensor([stream_sd]),
            "conn.q_ratio": torch.tensor([written / max(stream_sd, 1e-12)])}


def null_write(weights: dict, s: torch.Tensor, native: torch.Tensor) -> torch.Tensor:
    """Apply a connector_null recipe inside a block's forward."""
    g = lambda k: weights[k].to(s.device, torch.float32)
    B = g("conn.B")
    z = ((native.float() - g("conn.mu")) @ g("conn.P")) * g("conn.scale")
    return s.float() - (s.float() @ B) @ B.T + z @ B.T


def connector_pls(machine, name, task_rows, args) -> dict:
    k = int(args["k"])
    blocks, mus = [], []
    for t, kind, x, y in task_rows:
        X = _features(machine, x, name, native=True)
        Y = _targets(y, kind)
        mus.append(X.mean(0))
        blocks.append((X - X.mean(0)).T @ (Y - Y.mean(0)) / len(X))
    U, _, _ = np.linalg.svd(np.concatenate(blocks, 1), full_matrices=False)
    return {"conn.mu": torch.tensor(np.mean(mus, 0), dtype=torch.float32),
            "conn.P": torch.tensor(U[:, :k], dtype=torch.float32)}


def recipe(machine, name, task_rows, args) -> dict:
    import importlib.util
    path = machine.dir / "parts" / f"{name}.recipe.py"
    if not path.exists():
        raise ValueError(f"solver 'recipe' needs {path.name} in parts/ defining solve(data, args)")
    spec = importlib.util.spec_from_file_location(f"recipe_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    native = bool(args.get("native"))
    data = {t: {"X": _features(machine, x, name, native=native), "y": np.asarray(y), "kind": kind}
            for t, kind, x, y in task_rows}
    out = mod.solve(data, args)
    return {k: (v.detach().float().cpu() if isinstance(v, torch.Tensor) else torch.tensor(np.asarray(v), dtype=torch.float32))
            for k, v in out.items()}


def junction(machine, name, task_rows, args) -> dict:
    from . import junction as J
    method, prefix = args.get("method", "ortho"), args.get("prefix", "junc")
    raws = [r for _, _, x, _ in task_rows for r in x]
    rng = np.random.default_rng(0)
    raws = [raws[i] for i in rng.choice(len(raws), min(len(raws), int(args.get("max_seqs", 1500))), replace=False)]
    cap = int(args.get("max_rows", 20000))
    if method in ("ortho", "affine"):
        X, Y = J.pairs(machine, name, raws, max_rows=cap)
        fit = J.fit_ortho(X, Y) if method == "ortho" else J.fit_affine(X, Y, float(args.get("lam", 1e-2)))
    elif method == "shared":
        X, Y, rows = J.shared_pairs(machine, name)
        f = J.fit_ortho if args.get("fit", "affine") == "ortho" else (lambda a, b: J.fit_affine(a, b, float(args.get("lam", 1e-2))))
        fit = f(X, Y)
        q = J.anchor_quality(X, Y, rows, f)
        fit.update({"q_heldout_r2": [q["heldout_r2"]], "q_shuffled_r2": [q["shuffled_r2"]]})
    elif method == "moments":
        X = J.stream_vectors(machine, name, raws, max_rows=cap)
        Ysamp = machine.parts[name].donor_samples()
        Ysamp = Ysamp.detach().float().cpu().numpy() if isinstance(Ysamp, torch.Tensor) else np.asarray(Ysamp, float)
        fit = J.fit_moments(X, Ysamp.astype(np.float64), args.get("k"))
    else:
        raise ValueError(f"junction method must be ortho, affine, shared or moments; got {method!r}")
    return {f"{prefix}.{k}": torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in fit.items()}


SOLVERS = {"recipe": recipe, "junction": junction, "connector_null": connector_null, "head_pos": head_pos, "edit": edit, "head_ridge": head_ridge, "head_centroid": head_centroid, "connector_pca": connector_pca,
           "connector_pls": connector_pls}


def derive(machine: Machine, task_rows: list[tuple], metric=None, only: list[str] | None = None) -> dict:
    """Re-derive every derived part of `machine` (or only those in `only`) in execution order from task_rows
    [(task, kind, x_train, y_train)]. Returns {part: {"solvers": [names], "keys": [weight keys its recipes wrote]}}.
    Upstream parts are already in place (real or fake), so each recipe sees what the arm has. A part's edit deltas
    are dropped before its recipes run, so every edit is solved on the donor weights plus the edits declared before
    it (never on a cached delta)."""
    done = {}
    _SCORE["fn"], _SCORE["task"] = metric, None      # metric(task, y_true, y_pred): the benchmark's own score
    for name in machine.derived():
        if only is not None and name not in only:
            continue
        if any(k.startswith("edit.") for k in machine._weights[name]):
            base = {k: v for k, v in machine._weights[name].items() if not k.startswith("edit.")}
            machine._weights[name] = base
            machine.parts[name] = machine._make(name, base).to(machine.device).eval()
        keys = set()
        rec = done.setdefault(name, {"solvers": [], "keys": []})
        for spec in recipes(machine.bp["parts"][name]):
            solver = SOLVERS.get(spec["solver"])
            if solver is None:
                raise ValueError(f"unknown solver {spec['solver']!r} for part {name!r}; known: {sorted(SOLVERS)}")
            out = solver(machine, name, task_rows, spec.get("args", {}))
            machine.rebuild(name, out)
            keys |= set(out)
            rec["solvers"].append(spec["solver"])
        rec["keys"] = sorted(keys)
    return done


# ------------------------------------------------------------------------------- recipe identity and stale outputs
def _family(r: dict) -> tuple:
    """A recipe's identity within a part: a new recipe with the same identity REPLACES the old one. Head solvers are
    one family, connector solvers one family (they write the same conn.* keys), junctions are told apart by their
    prefix, edits by the module they edit; a part has one custom recipe file."""
    sv, a = r["solver"], (r.get("args") or {})
    if sv.startswith("head_"):
        return ("head",)
    if sv.startswith("connector_"):
        return ("connector",)
    if sv == "junction":
        return ("junction", a.get("prefix", "junc"))
    if sv == "edit":
        return ("edit", a.get("module"))
    return (sv,)


def _output_like(r: dict):
    """The exact weight keys a recipe family writes (to recognise a stale output of it), or None if unknown."""
    import re as _re
    fam = _family(r)
    if fam[0] == "head":
        return _re.compile(r"^[Wb]__.+$")
    if fam[0] == "connector":
        return _re.compile(r"^conn\.(mu|P|B|scale|q_[A-Za-z0-9_]+)$")
    if fam[0] == "junction":
        return _re.compile("^" + _re.escape(str(fam[1])) + r"\.(mu|sd|M|mu_t|sd_t|q_[A-Za-z0-9_]+)$")
    if fam[0] == "edit":
        return _re.compile(r"^edit\..+\.(weight|bias)$")
    return None


def keep_after_derive(spec: dict, weights: dict, produced: set) -> tuple[dict, list]:
    """A derived part's weights after re-derivation: every key its recipes produced now, plus its non-recipe
    (knowledge) keys; keys its recipes used to produce (recorded recipe_keys, edit deltas, outputs of its recipe
    families) and no longer do are dropped. Returns (kept weights, dropped keys)."""
    old = set(spec.get("recipe_keys") or [])
    pats = [p for p in (_output_like(r) for r in recipes(spec)) if p is not None]
    kept, dropped = {}, []
    for k, v in weights.items():
        stale = k not in produced and (k in old or k.startswith("edit.") or any(p.match(k) for p in pats))
        (dropped.append(k) if stale else kept.__setitem__(k, v))
    return kept, sorted(dropped)


# --------------------------------------------------------------------------------------- the solve tool (parent)
def _atomic_copy(src: Path, dst: Path) -> None:
    import os
    import shutil
    import uuid
    if dst.is_symlink():
        raise PermissionError(f"{dst} became a symlink while solving; nothing was written")
    tmp = dst.parent / f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp"
    shutil.copy2(src, tmp, follow_symlinks=False)
    os.replace(tmp, dst)


def solve_part(domain_name: str, machine_dir: str, part: str, solver: str, args: dict | None = None,
               use_head_template: bool = False, tasks: list[str] | None = None, timeout_s: int = 3 * 3600) -> dict:
    """Tool: compute a part's weights with a closed-form recipe on TRAINING rows (the panel's, or `tasks`; "all" for
    every task), record the recipe ("derive") and the keys it writes ("recipe_keys") in the blueprint, so the judge
    re-derives it in every arm. Earlier derived parts are re-derived first, in order. use_head_template writes the
    harness's linear head code (for head_ridge / head_centroid; head_pos has its own). A connector solver needs the
    block to define native(stream, ctx).
    Only a machine folder inside the session's workspace (no symlinks, no hard links). The work happens on a COPY, in a
    separate process that may not read ~/.autofm, write outside its own folder or start programs; the folder is
    written only when the solved copy runs (a few training rows per task, finite predictions)."""
    import json
    import shutil
    import subprocess
    import sys
    import tempfile
    from . import paths
    from .machine import BLUEPRINT, blueprint
    from .rows import task_list
    from .tasks import ROOT, load_task
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {sorted(SOLVERS)}")
    dom = load_task(domain_name)
    names = task_list(dom, tasks)
    d = paths.confine_tree(machine_dir, "write", allow_symlinks=False)
    if not (d / BLUEPRINT).is_file():
        raise ValueError(f"{machine_dir} is not a machine folder (no {BLUEPRINT})")
    bp = blueprint(d)
    if part not in bp.get("parts", {}):
        raise ValueError(f"no part {part!r} in the blueprint")
    with tempfile.TemporaryDirectory(prefix="autofm_solve_") as tmp:
        tmp = Path(tmp)
        work = tmp / "machine"
        shutil.copytree(d, work, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".*"))
        wrote_template = False
        if use_head_template:
            tmpl = (HEAD_POS_TEMPLATE.format(segs=int((args or {}).get("segs", 8))) if solver == "head_pos"
                    else HEAD_TEMPLATE)
            (work / "parts" / f"{part}.py").write_text(tmpl)
            wrote_template = True
        # a part may hold several recipes, run in order: a recipe of the same family (and prefix / module) is
        # replaced, else appended
        new = {"solver": solver, "args": args or {}}
        cur = recipes(bp["parts"][part])
        cur = ([new if _family(r) == _family(new) else r for r in cur] if any(_family(r) == _family(new) for r in cur)
               else cur + [new])
        wbp = blueprint(work)
        wbp["parts"][part]["derive"] = cur[0] if len(cur) == 1 else cur
        wbp["parts"][part]["origin"] = wbp["parts"][part].get("origin") or "written"
        (work / BLUEPRINT).write_text(json.dumps(wbp, indent=1))
        (tmp / "job.json").write_text(json.dumps({"domain": domain_name, "machine": str(work), "part": part,
                                                  "tasks": names}))
        env = {**__import__("os").environ, "PYTHONPATH": str(ROOT), "AUTOFM_WS": str(tmp)}
        with open(tmp / "log.txt", "w") as log:
            try:
                rc = subprocess.run([sys.executable, "-B", "-m", "autofm.solve", "--job", str(tmp)], cwd=str(ROOT),
                                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        res = json.loads((tmp / "result.json").read_text()) if (tmp / "result.json").exists() else None
        if not res or not res.get("ok"):
            tail = (tmp / "log.txt").read_text(errors="ignore")[-2500:]
            why = (res or {}).get("error") or f"the solver process ended ({rc}) without a result"
            raise RuntimeError(f"solve failed; the machine folder was NOT changed. {why}\n--- log tail ---\n{tail}")
        # write back only now, and only into the same folder, re-checked
        if paths.confine_tree(machine_dir, "write", allow_symlinks=False) != d:
            raise PermissionError("the machine folder moved while solving; nothing was written")
        files = [BLUEPRINT] + ([f"parts/{part}.py"] if wrote_template else [])
        files += [f"parts/{n}.safetensors" for n in res["derived"] if (work / "parts" / f"{n}.safetensors").exists()]
        for rel in files:
            _atomic_copy(work / rel, d / rel)
    return {"derived": res["derived"], "part": part, "solver": solver, "tasks": names,
            "rows_per_task": res.get("rows_per_task"), "device": res.get("device"),
            **({"quality": res["quality"]} if res.get("quality") else {}),
            "recipe_keys": res["derived"].get(part, {}).get("keys", []), "dropped_keys": res.get("dropped", {}),
            "weights": res.get("weights", {}), "checked": res.get("checked"),
            "note": "stored derived weights are a cache: the judge re-derives every recipe in every arm on its own "
                    "training rows, so solving the panel tasks is enough"}


# ------------------------------------------------------------------------------------- the solve job (child process)
def _job(jobdir: str) -> None:
    import json
    import traceback
    from safetensors.torch import save_file
    from . import paths
    jd = Path(jobdir)
    paths.guard([jd])                     # no ~/.autofm, writes only here (and caches/temp), no other programs
    out = {"ok": False}
    try:
        from .machine import BLUEPRINT, best_device, blueprint, load_weights, predict
        from .rows import train_rows
        from .tasks import load_task, metric_of
        job = json.loads((jd / "job.json").read_text())
        dom = load_task(job["domain"])
        task_rows = train_rows(dom, job["tasks"])
        work = Path(job["machine"])
        m = Machine(work)
        stored = {n: set(load_weights(work, n)) for n in m.derived()}
        device = best_device()
        try:
            m.to_device(device)
        except Exception:
            device = "cpu"
            m.to_device("cpu")
        done = derive(m, task_rows, metric=lambda t, yt, yp: metric_of(dom, t, yt, yp))
        bp = blueprint(work)
        dropped = {}
        for name, info in done.items():
            spec = bp["parts"][name]
            kept, _ = keep_after_derive(spec, m._weights[name], set(info["keys"]))
            gone = sorted(stored.get(name, set()) - set(kept))
            if gone:
                dropped[name] = gone
            spec["recipe_keys"] = info["keys"]
            save_file({k: v.detach().cpu().contiguous() for k, v in kept.items()},
                      str(work / "parts" / f"{name}.safetensors"))
        (work / BLUEPRINT).write_text(json.dumps(bp, indent=1))
        # the solved copy must run as the judge will load it: from its stored weights, every solved task
        check = Machine(work)
        try:
            check.to_device(device)
        except Exception:
            check.to_device("cpu")
        for t, kind, x, _ in task_rows:
            p = predict(check, list(x[:4]), t, kind, batch=4)
            if not np.all(np.isfinite(p)):
                raise ValueError(f"the solved machine produced non-finite predictions for {t}")
        part = job["part"]
        w = load_weights(work, part)
        out = {"ok": True, "derived": done, "dropped": dropped, "device": device,
               "rows_per_task": {t: len(x) for t, _, x, _ in task_rows},
               "quality": {k: round(float(v.reshape(-1)[0]), 4) for k, v in w.items() if ".q_" in k},
               "weights": {k: list(v.shape) for k, v in w.items()},
               "checked": f"runs and predicts every solved task ({len(task_rows)}) on {device}"}
    except BaseException as e:            # report every failure (SystemExit from an adapter included)
        out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:1500]}", "traceback": traceback.format_exc()[-4000:]}
    (jd / "result.json").write_text(json.dumps(out))


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 3 and _sys.argv[1] == "--job":
        _job(_sys.argv[2])
    else:
        raise SystemExit("usage: python -m autofm.solve --job <folder>")
