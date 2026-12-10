"""JUNCTIONS: closed-form maps that let a borrowed piece read the machine's stream as if it were its own model's input.

A piece cut from the middle of a donor (a layer, an attention head, a set of units) expects activations in that
donor's internal space. The machine's stream is a different space. A junction maps one into the other, per position,
with no training:

  ortho    PAIRED. Run the donor natively on the same training inputs to get its real activations at the piece's
           input; pair them position by position with the stream. Standardize both (statistics from the pairs),
           zero-pad to equal width, orthogonal Procrustes by SVD, de-standardize (Maiorca et al., NeurIPS 2023,
           "Latent Space Translation via Semantic Alignment": spaces of models of the same data mostly differ by an
           angle-preserving map).
  affine   PAIRED. Ridge least squares from the stream to the donor's activations (closed form).
  shared   PAIRED BY A HYPOTHESIS, for a donor from another field. The block renders the SAME abstract variable in
           both fields (e.g. "a unit repeats at distance d": a DNA motif repeated d bases apart, and a word repeated d
           words apart) and returns the paired renderings from anchors(). The junction is fitted on those anchors
           (ortho or affine), either per rendering (pooled) or at the positions where the variable lives (positions:
           relative positions in [0, 1] on each side). Fit quality on held-out anchors and a shuffled-anchor
           control is reported, so a hypothesis whose two renderings do not line up is visible before any judging.
  moments  UNPAIRED (a donor from another field has no input in common with this machine). Map the stream's
           distribution onto the donor's own input distribution: whiten along the stream's principal axes, colour
           along the donor's, axes matched by rank of variance, signs fixed by skewness. The piece then receives
           inputs with its native statistics; whether its computation helps is what the judge measures.

Every junction is a recipe (solver "junction" in autofm/solve.py), so the judge re-fits it in every arm from training
rows: a fake arm's junction maps onto the fake donor's space with the same procedure.

A block that uses a junction defines, besides forward():
  donor_input(s, ctx) -> (acts (B, L', D), mask (B, L') or None)   for paired methods: the donor's own activations at
                                                                    the piece's input for ctx["raw"]
  donor_samples() -> (N, D) array                                   for moments: the donor's input activations on its
                                                                    own kind of data (stored with the part)
  anchors() -> {"stream_raws": [...], "donor_inputs": obj,          for shared: renderings of one variable in both
                "stream_pos": [[r, ...], ...] | None,               fields, row-aligned; optional relative positions
                "donor_pos": [[r, ...], ...] | None}                (same count per row on both sides)
  donor_activations(donor_inputs) -> (acts (N, L', D), mask)        for shared: the donor's native activations at the
                                                                    piece's input on its renderings
and applies it in forward with   z = autofm.junction.apply(self.w, "junc", s)   (prefix = the recipe's "prefix").
"""
from __future__ import annotations

import numpy as np
import torch


def apply(weights: dict, prefix: str, s: torch.Tensor) -> torch.Tensor:
    """Map stream s (B, L, W) or (B, W) into the donor space: ((s - mu) / sd) @ M * sd_t + mu_t."""
    g = lambda k: weights[f"{prefix}.{k}"].to(s.device, torch.float32)
    z = (s.float() - g("mu")) / g("sd")
    return (z @ g("M")) * g("sd_t") + g("mu_t")


def _standard(X):
    mu, sd = X.mean(0), X.std(0)
    return mu, np.where(sd > 1e-8, sd, 1.0)


def fit_ortho(X: np.ndarray, Y: np.ndarray) -> dict:
    mx, sx = _standard(X)
    my, sy = _standard(Y)
    Xs, Ys = (X - mx) / sx, (Y - my) / sy
    d = max(X.shape[1], Y.shape[1])
    Xp = np.zeros((len(X), d)); Xp[:, :X.shape[1]] = Xs
    Yp = np.zeros((len(Y), d)); Yp[:, :Y.shape[1]] = Ys
    U, _, Vt = np.linalg.svd(Xp.T @ Yp)
    R = U @ Vt                                            # d x d orthogonal: Xp @ R ~ Yp
    return {"mu": mx, "sd": sx, "M": R[:X.shape[1], :Y.shape[1]], "mu_t": my, "sd_t": sy}


def fit_affine(X: np.ndarray, Y: np.ndarray, lam: float = 1e-2) -> dict:
    mx, sx = _standard(X)
    Xs = (X - mx) / sx
    my = Y.mean(0)
    M = np.linalg.solve(Xs.T @ Xs + lam * len(Xs) * np.eye(Xs.shape[1]), Xs.T @ (Y - my))
    return {"mu": mx, "sd": sx, "M": M, "mu_t": my, "sd_t": np.ones(Y.shape[1])}


def _axes(X: np.ndarray):
    mu = X.mean(0)
    Xc = X - mu
    vals, vecs = np.linalg.eigh(Xc.T @ Xc / len(X))
    order = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[order], 1e-10, None), vecs[:, order]
    proj = Xc @ vecs
    skew = (proj ** 3).mean(0)
    vecs = vecs * np.where(skew < 0, -1.0, 1.0)            # sign of each axis fixed by its skewness
    return mu, vals, vecs


def fit_moments(X: np.ndarray, Y: np.ndarray, k: int | None = None) -> dict:
    """X: stream vectors, Y: the donor's own input vectors (unpaired). Rank-matched principal axes."""
    mx, lx, Vx = _axes(X)
    my, ly, Vy = _axes(Y)
    k = int(min(k or 10 ** 9, X.shape[1], Y.shape[1], (lx > 1e-8 * lx[0]).sum(), (ly > 1e-8 * ly[0]).sum()))
    M = Vx[:, :k] @ np.diag(np.sqrt(ly[:k] / lx[:k])) @ Vy[:, :k].T
    return {"mu": mx, "sd": np.ones(X.shape[1]), "M": M, "mu_t": my, "sd_t": np.ones(Y.shape[1])}


def _resample(a: np.ndarray, n: int) -> np.ndarray:
    """(L', D) -> (n, D) by linear interpolation along positions (relative position kept)."""
    if len(a) == n:
        return a
    src = np.linspace(0, 1, len(a))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, a[:, j]) for j in range(a.shape[1])], 1)


@torch.no_grad()
def pairs(machine, name: str, raws: list, batch: int = 32, max_rows: int = 20000, seed: int = 0):
    """Position-paired (stream, donor input) vectors for the block `name` on raws: each sequence's valid donor
    positions are resampled to its valid stream positions."""
    block = machine.parts[name]
    X, Y = [], []
    for i in range(0, len(raws), batch):
        s, ctx = machine.stream_at(list(raws[i:i + batch]), name)
        a, am = block.donor_input(s, ctx)
        s = s.float().cpu().numpy()
        a = a.float().cpu().numpy()
        sm = ctx.get("mask")
        for b in range(len(s)):
            sb = s[b] if s.ndim == 3 else s[b][None]
            if s.ndim == 3 and sm is not None and sm.shape[1] == s.shape[1]:
                sb = sb[sm[b].cpu().numpy().astype(bool)]
            ab = a[b] if a.ndim == 3 else a[b][None]
            if am is not None and a.ndim == 3:
                ab = ab[am[b].cpu().numpy().astype(bool)]
            if len(sb) == 0 or len(ab) == 0:
                continue
            X.append(sb)
            Y.append(_resample(ab, len(sb)))
    X, Y = np.concatenate(X).astype(np.float64), np.concatenate(Y).astype(np.float64)
    if len(X) > max_rows:
        k = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, Y = X[k], Y[k]
    return X, Y


def _at(seq: np.ndarray, valid: np.ndarray | None, rel: list[float]) -> np.ndarray:
    v = seq[valid] if valid is not None else seq
    idx = np.clip(np.rint(np.asarray(rel) * (len(v) - 1)).astype(int), 0, len(v) - 1)
    return v[idx]


@torch.no_grad()
def shared_pairs(machine, name: str, batch: int = 32):
    """Anchor pairs (X stream side, Y donor side, row ids) from the block's anchors(): pooled per rendering, or at the
    given relative positions."""
    block = machine.parts[name]
    a = block.anchors()
    raws, sp, dp = list(a["stream_raws"]), a.get("stream_pos"), a.get("donor_pos")
    acts, amask = block.donor_activations(a["donor_inputs"])
    acts = acts.float().cpu().numpy()
    amask = amask.cpu().numpy().astype(bool) if amask is not None else None
    X, Y, rows = [], [], []
    for i in range(0, len(raws), batch):
        s, ctx = machine.stream_at(raws[i:i + batch], name)
        sm = ctx.get("mask")
        s = s.float().cpu().numpy()
        for b in range(len(s)):
            r = i + b
            sv = s[b] if s.ndim == 3 else s[b][None]
            svalid = sm[b].cpu().numpy().astype(bool) if (s.ndim == 3 and sm is not None and sm.shape[1] == s.shape[1]) else None
            av = acts[r] if acts.ndim == 3 else acts[r][None]
            avalid = amask[r] if (amask is not None and acts.ndim == 3) else None
            if sp is None:
                X.append((sv[svalid] if svalid is not None else sv).mean(0)[None])
                Y.append((av[avalid] if avalid is not None else av).mean(0)[None])
                rows.append([r])
            else:
                if len(sp[r]) != len(dp[r]):
                    raise ValueError(f"anchor row {r}: {len(sp[r])} stream positions vs {len(dp[r])} donor positions")
                X.append(_at(sv, svalid, sp[r]))
                Y.append(_at(av, avalid, dp[r]))
                rows.append([r] * len(sp[r]))
    return (np.concatenate(X).astype(np.float64), np.concatenate(Y).astype(np.float64),
            np.concatenate([np.asarray(x) for x in rows]))


def anchor_quality(X, Y, rows, fit, seed: int = 0) -> dict:
    """Held-out fit of the junction on anchor ROWS it was not fitted on, against the same fit on shuffled rows."""
    rng = np.random.default_rng(seed)
    ur = rng.permutation(np.unique(rows))
    te = np.isin(rows, ur[: max(1, len(ur) // 4)])
    def r2(w, Xa, Ya):
        P = ((Xa - w["mu"]) / w["sd"]) @ w["M"] * w["sd_t"] + w["mu_t"]
        return float(1 - ((Ya - P) ** 2).sum() / (((Ya - Ya.mean(0)) ** 2).sum() + 1e-12))
    real = r2(fit(X[~te], Y[~te]), X[te], Y[te])
    tr_rows = np.unique(rows[~te])
    perm = dict(zip(tr_rows, rng.permutation(tr_rows)))
    # shuffled control: each training anchor's donor side taken from a different rendering
    Ys = np.concatenate([Y[rows == perm[r]][: (rows == r).sum()] for r in tr_rows])
    Xs = np.concatenate([X[rows == r][: len(Y[rows == perm[r]])] for r in tr_rows])
    shuf = r2(fit(Xs, Ys), X[te], Y[te])
    return {"heldout_r2": round(real, 4), "shuffled_r2": round(shuf, 4), "anchor_rows": int(len(np.unique(rows))),
            "anchor_vectors": int(len(X))}


def _valid_rows(a: np.ndarray, mask, b: int) -> np.ndarray:
    """Row b of a (B, L, D) or (B, D) array as (positions, D), keeping only valid positions when the mask matches."""
    ab = a[b] if a.ndim == 3 else a[b][None]
    if a.ndim == 3 and mask is not None and mask.shape[1] == a.shape[1]:
        ab = ab[mask[b].cpu().numpy().astype(bool)]
    return ab


@torch.no_grad()
def stream_vectors(machine, name: str, raws: list, batch: int = 32, max_rows: int = 20000, seed: int = 0):
    """Token-level stream vectors entering block `name` (its lane, if it has one), valid positions only."""
    X = []
    for i in range(0, len(raws), batch):
        s, ctx = machine.stream_at(list(raws[i:i + batch]), name)
        sm = ctx.get("mask")
        s = s.float().cpu().numpy()
        X += [_valid_rows(s, sm, b) for b in range(len(s))]
    X = np.concatenate(X).astype(np.float64)
    if len(X) > max_rows:
        X = X[np.random.default_rng(seed).choice(len(X), max_rows, replace=False)]
    return X


@torch.no_grad()
def native_vectors(machine, name: str, raws: list, batch: int = 32, max_rows: int = 20000, seed: int = 0):
    """Token-level outputs of block `name`'s native(stream, ctx) (the borrowed piece in its own space), valid positions
    only: the per-position vectors a connector writes back, which pooled outputs misrepresent (a pooled spread is
    far smaller than the per-token spread)."""
    block = machine.parts[name]
    X = []
    for i in range(0, len(raws), batch):
        s, ctx = machine.stream_at(list(raws[i:i + batch]), name)
        out = block.native(s, ctx=ctx)
        o = out.float().cpu().numpy()
        X += [_valid_rows(o, ctx.get("mask"), b) for b in range(len(o))]
    X = np.concatenate(X).astype(np.float64)
    if len(X) > max_rows:
        X = X[np.random.default_rng(seed).choice(len(X), max_rows, replace=False)]
    return X
