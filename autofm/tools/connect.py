"""CONNECT: maps between representation spaces, so a part from one model can read from or write to another.

fit_interface() fits a closed-form map from activations X (source) to Y (target) on paired examples and judges it on
held-out pairs AGAINST CONTROLS: the same method fitted on shuffled pairs, and the training-mean baseline. A map is
only credible if it beats its shuffled control on held-out data; representational similarity alone proves nothing.

Methods:
  procrustes  Y ~ s * R X with R semi-orthogonal (orthogonal Procrustes, any widths) and one global scale
              (Schoenemann 1966: centre both, R = (U V^T)^T from the SVD of Yc^T Xc, s = ||Yc||_F / ||Xc R||_F)
  ridge       Y ~ X W + b, closed form with penalty alpha
  relative    represent each space by cosine similarity to shared anchor examples, then ridge between them
  relative_native  relative, followed by a training-only ridge decoder into native target states
Ridge and Procrustes maps are saved as matrices (y = (x - mu_x) @ W + mu_y) so WSP can fold them into adjacent weights
(with a sample of the source states the map was fitted on, so the fold is checked against apply_interface).
paired_activations pairs two models' responses to one variable rendered in both fields: one masked-mean row per input,
or (positions='relative') position by position at shared relative positions, one group per input pair, so the group
holdout and the group-level shuffled control of fit_interface keep whole sequences together.
Relative maps operate on anchor cosines; relative_native learns an approximate native reconstruction.
Both relative methods still require nonlinear source-cosine preprocessing at application time.
Optional group splits and within-stratum controls can be supplied through a versioned pair manifest;
see fit_interface's docstring.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import see


_PAIR_FORMAT = "autofm.interface_pairs.v1"
_PAIR_HELP = {"format": _PAIR_FORMAT, "source": "pairs.npz::X", "target": "pairs.npz::Y",
              "groups": "pairs.npz::groups", "strata": "pairs.npz::strata"}


def _arr(spec):
    if not isinstance(spec, (str, Path)):
        return np.asarray(spec)
    filename, sep, key = str(spec).partition("::")
    z = np.load(see._confine(filename, "read"), allow_pickle=False)
    if isinstance(z, np.lib.npyio.NpzFile):
        with z:
            if not sep:
                if len(z.files) != 1:
                    raise ValueError(f"{filename} has several arrays; pass 'file.npz::key'")
                key = z.files[0]
            return z[key]
    if sep:
        raise ValueError("::key requires an npz file")
    return z


def _validate_name(name):
    if not isinstance(name, str) or (name and not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name)):
        raise ValueError("name must be a single filename label (letters, digits, underscore, dot or hyphen), not a path")


@contextmanager
def _output(name, default):
    # mkdir is exclusive: neither an existing input nor an earlier output (including
    # symlinks) can be overwritten. A name is only a prefix, never an output path.
    _validate_name(name)
    folder = Path(tempfile.mkdtemp(prefix=(name or default) + "_", dir=see._out_dir().resolve()))
    try:
        yield folder
    except BaseException:
        shutil.rmtree(folder)
        raise


def _pairs(source, target, metadata):
    if isinstance(source, (str, Path)) and str(source).endswith(".json"):
        if target is not None and not (isinstance(target, str) and target == ""):
            raise ValueError("a pair manifest supplies both source and target; pass target='' ")
        path = see._confine(source, "read")
        manifest = json.loads(path.read_text())
        fields = {"format", "source", "target", *metadata}
        if (not isinstance(manifest, dict) or manifest.get("format") != _PAIR_FORMAT
                or set(manifest) - fields or not {"source", "target"} <= manifest.keys()):
            raise ValueError(f"expected {_PAIR_FORMAT} with source, target and optional {sorted(metadata)}")
        def resolve(value):
            if isinstance(value, str):
                filename, sep, key = value.partition("::")
                return str(path.parent / filename) + (sep + key if sep else "")
            return value
        source, target = resolve(manifest["source"]), resolve(manifest["target"])
        for key in metadata:
            if key in manifest:
                if metadata[key] is not None:
                    raise ValueError(f"{key} supplied both as an argument and in the manifest")
                metadata[key] = resolve(manifest[key])
    return _arr(source), _arr(target), metadata


def _labels(value, n, name):
    if value is None:
        return None
    a = _arr(value)
    if a.ndim != 1 or len(a) != n or a.dtype.kind not in "biufUS":
        raise ValueError(f"{name} requires one numeric or string label per paired row")
    if a.dtype.kind in "biuf" and not np.isfinite(a).all():
        raise ValueError(f"{name} labels must be finite")
    return a.astype(str) if a.dtype.kind == "S" else a


def _indices(value, n, name):
    a = _arr(value)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer row indices")
    if len(a) < 2 or len(np.unique(a)) != len(a) or np.any(a < 0) or np.any(a >= n):
        raise ValueError(f"{name} needs at least two distinct in-range indices")
    return a.astype(np.int64)


def _split(n, groups, train, test, holdout, rng):
    if (train is None) != (test is None):
        raise ValueError("supply both train_indices and test_indices")
    if train is not None:
        tr, te = _indices(train, n, "train_indices"), _indices(test, n, "test_indices")
        if np.intersect1d(tr, te).size:
            raise ValueError("train and test indices overlap")
        if groups is not None:
            if np.intersect1d(groups[tr], groups[te]).size:
                raise ValueError("a group occurs in both train and test")
            for idx in (tr, te):
                if np.isin(groups, groups[idx]).sum() != len(idx):
                    raise ValueError("include all rows of each selected group; unused whole groups are allowed")
        return tr, te, "explicit"
    # Keep the original row split for existing nondegenerate workloads.
    n_te = min(n - 2, max(4, int(n * holdout)))
    if groups is None:
        idx = rng.permutation(n)
        return idx[n_te:], idx[:n_te], "row"
    _, codes, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(counts))
    totals = np.cumsum(counts[order])[:-1]
    valid = np.flatnonzero((totals >= 2) & (totals <= n - 2))
    if not len(valid):
        # Singleton / large-group / singleton order can hide a feasible split.
        order = order[np.argsort(-counts[order], kind="stable")]
        totals = np.cumsum(counts[order])[:-1]
        valid = np.flatnonzero((totals >= 2) & (totals <= n - 2))
    if not len(valid):
        raise ValueError("group split needs at least two rows on each side without splitting a group")
    # Either side of a prefix is a valid holdout; choose the closest row count.
    choices = [(abs(int(totals[i]) - n_te), i, False) for i in valid]
    choices += [(abs(n - int(totals[i]) - n_te), i, True) for i in valid]
    _, cut, invert = min(choices)
    held = np.isin(codes, order[:cut + 1])
    if invert:
        held = ~held
    return np.flatnonzero(~held), np.flatnonzero(held), "group"


def _group_shuffle(tr: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    """A shuffled-pair control at the level of whole groups: every training group's rows take, in order, the rows of a
    DIFFERENT training group of the same size (a cyclic shift over a random order of equal-size groups), so the
    structure within a sequence is kept and only which sequence is paired with which is broken. Rows of a group with
    no other group of its size are shuffled among themselves."""
    g = np.asarray(groups)[tr]
    order = list(dict.fromkeys(g.tolist()))
    pos = {u: np.flatnonzero(g == u) for u in order}
    out = tr.copy()
    by_size: dict[int, list] = {}
    for u in order:
        by_size.setdefault(len(pos[u]), []).append(u)
    lone = []
    for size, us in by_size.items():
        if len(us) < 2:
            lone += [i for u in us for i in pos[u]]
            continue
        perm = [us[i] for i in rng.permutation(len(us))]
        for u, v in zip(perm, perm[1:] + perm[:1]):
            out[pos[u]] = tr[pos[v]]
    if lone:
        lone = np.asarray(lone)
        out[lone] = tr[lone][rng.permutation(len(lone))]
    return out


def _score(Y, P):
    # R2 has no interpretation with one example or constant held-out targets.
    if len(Y) < 2 or not np.any(Y != Y[0]):
        return None
    # Scaling both sums by the same target deviation cancels in R2 and avoids
    # distorting small-variance strata with the pooled metric's epsilon.
    centered = Y - Y.mean(0)
    scale = np.max(np.abs(centered))
    if scale == 0:
        return None
    return float(1 - np.square((Y - P) / scale).sum() / np.square(centered / scale).sum())


def _label_json(label):
    if isinstance(label, (np.integer, np.bool_)):
        return int(label) if not isinstance(label, np.bool_) else bool(label)
    if isinstance(label, np.floating):
        # Preserve distinct extended-precision labels in the JSON diagnostics.
        return str(label) if label.dtype.itemsize > np.dtype(float).itemsize else float(label)
    return str(label)


def _fit(method, X, Y, alpha, anchors):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    if method == "procrustes":
        U, _, Vt = np.linalg.svd(Yc.T @ Xc, full_matrices=False)       # (dy x k)(k x dx)
        R = (U @ Vt).T                                                # dx x dy, semi-orthogonal
        s = np.linalg.norm(Yc) / (np.linalg.norm(Xc @ R) + 1e-12)
        W = s * R
    elif method == "ridge":
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(Xc.shape[1]), Xc.T @ Yc)
    else:
        raise ValueError(method)
    return W, mx, my


def _r2(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / (((Y - Y.mean(0)) ** 2).sum() + 1e-12))


def _cos(Y, P):
    num = (Y * P).sum(1)
    return float(np.mean(num / (np.linalg.norm(Y, axis=1) * np.linalg.norm(P, axis=1) + 1e-12)))


def _coordinates(states, anchors):
    # Match fitting precision before norms or epsilon addition: float16 zero
    # anchors otherwise divide by zero, and large float16 norms overflow.
    def norm(values):
        values = np.asarray(values, dtype=np.float64)
        return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-12)
    return norm(states) @ norm(anchors).T


def _apply_map(states, W, mu_x, mu_y, anchors=None):
    x = np.asarray(states, dtype=np.float64)
    if anchors is not None:
        x = _coordinates(x, anchors)
    return (x - mu_x) @ W + mu_y


def apply_interface(interface, x, mask=None, *, control="paired"):
    """Apply a saved CONNECT map to native states shaped (..., source_width).

    ``interface`` is the returned NPZ path or an already loaded array mapping.
    A boolean mask matching all leading axes excludes padding before arithmetic;
    excluded outputs are zero. All arithmetic and outputs are float64. No token
    resampling is performed: every input position keeps its position. ``relative``
    returns target anchor cosines; ``relative_native`` returns native target width.
    Controls: paired, shuffled, within_stratum (the last requires a fitted stratum
    control). For repeated batches, load the arrays into a dict once to avoid
    repeated NPZ decoding.
    """
    if isinstance(interface, (str, Path)):
        with np.load(interface, allow_pickle=False) as arrays:
            return apply_interface(arrays, x, mask, control=control)
    prefixes = {"paired": "", "shuffled": "shuffled_", "within_stratum": "within_stratum_"}
    if control not in prefixes:
        raise ValueError("control must be paired, shuffled or within_stratum")
    prefix = prefixes[control]
    keys = [prefix + key for key in ("W", "mu_x", "mu_y")]
    if any(key not in interface for key in ["method", *keys]):
        raise ValueError(f"interface lacks the {control} map")
    method = str(np.asarray(interface["method"]).item())
    if method not in {"ridge", "procrustes", "relative", "relative_native"}:
        raise ValueError("unrecognized interface method")
    W, mx, my = (np.asarray(interface[key], dtype=np.float64) for key in keys)
    if (W.ndim != 2 or min(W.shape) == 0 or mx.shape != (W.shape[0],)
            or my.shape != (W.shape[1],) or not all(np.isfinite(v).all() for v in (W, mx, my))):
        raise ValueError("invalid interface coefficients")
    anchors = None
    if method in {"relative", "relative_native"}:
        if "anchors" not in interface:
            raise ValueError("relative interface lacks source anchors")
        anchors = np.asarray(interface["anchors"], dtype=np.float64)
        if (anchors.ndim != 2 or anchors.shape[0] != W.shape[0] or anchors.shape[1] == 0
                or not np.isfinite(anchors).all()):
            raise ValueError("invalid source anchors")
    x = np.asarray(x)
    width = W.shape[0] if anchors is None else anchors.shape[1]
    if x.ndim < 1 or x.shape[-1] != width or x.dtype.kind not in "biuf":
        raise ValueError(f"x must contain real native states shaped (..., {width})")
    valid = np.ones(x.shape[:-1], dtype=bool) if mask is None else np.asarray(mask)
    if valid.dtype.kind != "b" or valid.shape != x.shape[:-1]:
        raise ValueError("mask must be boolean and match all leading state axes")
    selected = x[valid]
    if not np.isfinite(selected).all():
        raise ValueError("unmasked states must be finite")
    y = np.zeros((*x.shape[:-1], W.shape[1]), dtype=np.float64)
    y[valid] = _apply_map(selected, W, mx, my, anchors)
    if not np.isfinite(y).all():
        raise ValueError("interface application produced nonfinite states")
    return y


def _resample(a: np.ndarray, n: int) -> np.ndarray:
    """(L, D) valid positions -> (n, D) at n evenly spaced relative positions (linear interpolation)."""
    if len(a) == 1:
        return np.repeat(a, n, 0)
    src = np.linspace(0.0, 1.0, len(a))
    dst = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(dst, src, a[:, j]) for j in range(a.shape[1])], 1)


def _positional(handle: str, module: str, stimuli: str, n_positions: int) -> np.ndarray:
    """Per input: its valid positions at `module`, resampled to n_positions relative positions: (n, P, units)."""
    rep = see.probe(handle, stimuli, [module], reduce="none")
    with np.load(rep["file"]) as z:
        acts, mask = z[module.replace(".", "__")], z.get(module.replace(".", "__") + "__mask")
    if acts.ndim != 3:
        raise ValueError(f"{module} has no positions (its output is {acts.shape}); use positions='pooled'")
    if mask is None:
        mask = np.ones(acts.shape[:2], dtype=bool)
    return np.stack([_resample(acts[i][mask[i]], n_positions) for i in range(len(acts))])


def paired_activations(handle_a: str, module_a: str, stimuli_a: str, handle_b: str, module_b: str, stimuli_b: str,
                       per_value: str = "mean", name: str = "", positions: str = "pooled",
                       n_positions: int = 16) -> dict:
    """Cross-field correspondence through a shared abstract variable. Render the same variable in two fields (e.g.
    a period as a DNA repeat in stimuli_a and as a tone in stimuli_b, built with make_stimuli using matching
    `values`), probe each model, and pair the rows by parameter value: per_value='mean' pairs the per-value mean
    responses, 'trial' pairs trials in order within each value.
    positions='pooled' pairs one (masked-mean) row per input; positions='relative' keeps WHERE things are: each
    input's valid positions are resampled to n_positions relative positions and paired position by position (the two
    models may tokenize differently; relative position is what they share), every row of one input pair carrying the
    same group id, so fit_interface holds out whole sequences and shuffles whole sequences in its control.
    Returns a file whose 'X' and 'Y' arrays feed fit_interface (source='file::X', target='file::Y') and a pair
    manifest (source='<pairs.json>', target='') that adds the groups. At least four paired rows are required for two
    fit and two held-out examples. Fit on some values and test on others to claim transfer."""
    _validate_name(name)
    if per_value not in {"mean", "trial"}:
        raise ValueError("per_value must be mean or trial")
    if positions not in {"pooled", "relative"}:
        raise ValueError("positions must be 'pooled' or 'relative'")
    pa = np.asarray(see.STIMULI[stimuli_a]["params"], dtype=float)
    pb = np.asarray(see.STIMULI[stimuli_b]["params"], dtype=float)
    if positions == "pooled":
        A = _arr(see.probe(handle_a, stimuli_a, [module_a])["file"] + "::" + module_a.replace(".", "__"))[:, None]
        B = _arr(see.probe(handle_b, stimuli_b, [module_b])["file"] + "::" + module_b.replace(".", "__"))[:, None]
    else:
        if not isinstance(n_positions, (int, np.integer)) or n_positions < 2:
            raise ValueError("n_positions must be an integer >= 2")
        A = _positional(handle_a, module_a, stimuli_a, int(n_positions))
        B = _positional(handle_b, module_b, stimuli_b, int(n_positions))
    shared = sorted(set(pa.tolist()) & set(pb.tolist()))
    if len(shared) < 3:
        raise ValueError(f"need >= 3 shared parameter values; got {shared}")
    P = A.shape[1]
    X, Y, vals, grp, pos = [], [], [], [], []
    for v in shared:
        xa, xb = A[pa == v], B[pb == v]
        if per_value == "mean":
            X.append(xa.mean(0)); Y.append(xb.mean(0))
            vals += [v] * P; grp += [f"value:{v}"] * P
        else:
            n = min(len(xa), len(xb))
            for i in range(n):
                X.append(xa[i]); Y.append(xb[i])
                vals += [v] * P; grp += [f"value:{v}/pair:{i}"] * P
        pos += list(np.linspace(0.0, 1.0, P)) * (1 if per_value == "mean" else min(len(xa), len(xb)))
    X, Y = np.concatenate(X), np.concatenate(Y)
    if len(X) < 4:
        raise ValueError("need at least four paired rows for fit and holdout; supply more shared values or trials")
    with _output(name, "pairs") as folder:
        path, manifest = folder / "pairs.npz", folder / "pairs.json"
        np.savez_compressed(path, X=X, Y=Y, values=np.asarray(vals), groups=np.asarray(grp),
                            positions=np.asarray(pos if positions == "relative" else [0.0] * len(X)))
        manifest.write_text(json.dumps({"format": _PAIR_FORMAT, "source": "pairs.npz::X",
                                       "target": "pairs.npz::Y",
                                       "groups": "pairs.npz::values" if positions == "pooled" else "pairs.npz::groups"},
                                      indent=2))
    return {"file": str(path), "pairs": len(X), "shared_values": shared, "dims": [A.shape[-1], B.shape[-1]],
            "use": f"fit_interface(source='{path}::X', target='{path}::Y')",
            "pair_manifest": str(manifest),
            "grouped_use": f"fit_interface(source='{manifest}', target='') holds out complete "
                           + ("parameter values" if positions == "pooled" else "sequences (input pairs)"),
            "position_scope": ("masked-mean rows, one per input (positions='relative' keeps positions)"
                               if positions == "pooled" else
                               f"{P} relative positions per input pair, aligned by relative position")}


def fit_interface(source, target, method: str = "procrustes", alpha: float = 1.0, holdout: float = 0.25,
                  n_anchors: int = 64, seed: int = 0, name: str = "", *, groups=None, strata=None,
                  train_indices=None, test_indices=None) -> dict:
    """Fit paired 2-D states. Optional groups keep whole identities in one split; strata add
    within-stratum row shuffles and per-stratum metrics, alongside the global controls.
    Explicit train/test indices must select complete, disjoint groups; other groups can be unused.

    Through MCP's existing string arguments use source='/path/pairs.json', target=''. JSON:
    {"format":"autofm.interface_pairs.v1", "source":"pairs.npz::X", "target":"pairs.npz::Y",
     "groups":"pairs.npz::groups", "strata":"pairs.npz::strata"}.
    groups, strata, train_indices, test_indices are optional arrays or file::key references;
    relative paths resolve beside the manifest. No metadata is inferred from ordinary NPZ files.
    Token rows must be aligned by the caller (paired_activations(positions='relative') does it). Groups protect
    evaluation AND the control: with groups, the shuffled-pair control pairs whole groups with other whole groups of
    the same size (sequence-level), keeping within-sequence structure. Relative outputs remain
    anchor-cosine coordinates. Opt-in method='relative_native' adds a training-only
    ridge decoder from target anchor cosines to native states (same alpha), folds it
    into each exported map, and scores the full chain in native target space. This
    is approximate reconstruction, not an inverse: cosines discard target norm.
    All fits use training rows only. apply_interface applies saved maps tokenwise
    with an optional padding mask; it does not align or resample token positions.
    Outputs use fresh directories, even when name is reused; existing files are never replaced.
    """
    _validate_name(name)
    X, Y, meta = _pairs(source, target, dict(groups=groups, strata=strata,
                                          train_indices=train_indices, test_indices=test_indices))
    if X.ndim != 2 or Y.ndim != 2 or min(X.shape) == 0 or min(Y.shape) == 0:
        raise ValueError("source and target must be nonempty 2-D arrays of paired states")
    if len(X) != len(Y):
        raise ValueError(f"unpaired: {len(X)} source rows vs {len(Y)} target rows")
    if len(X) < 4:
        raise ValueError("need at least four pairs, with two rows for both fit and holdout")
    if X.dtype.kind not in "biuf" or Y.dtype.kind not in "biuf":
        raise ValueError("source and target must be real numeric states")
    raw_source = X if method in {"relative", "relative_native"} else None
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("source and target must be finite")
    if method not in {"ridge", "procrustes", "relative", "relative_native"}:
        raise ValueError("method must be ridge, procrustes, relative or relative_native")
    if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(holdout) or not 0 < holdout < 1:
        raise ValueError("alpha must be finite and nonnegative; holdout must lie strictly between 0 and 1")
    if not isinstance(n_anchors, (int, np.integer)) or n_anchors < 1:
        raise ValueError("n_anchors must be a positive integer")
    groups, strata = (_labels(meta[key], len(X), key) for key in ("groups", "strata"))
    rng = np.random.default_rng(seed)
    tr, te, policy = _split(len(X), groups, meta["train_indices"], meta["test_indices"], holdout, rng)
    native_dims = [X.shape[1], Y.shape[1]]
    anchors = None
    saved = {"train_indices": tr, "test_indices": te,
             # source states the map was fitted on (a sample): WSP fold checks its folded layer against them
             "verify_states": (raw_source if raw_source is not None else X)[tr[:256]].astype(np.float64)}
    if groups is not None:
        saved["groups"] = groups
    if strata is not None:
        saved["strata"] = strata
    decoder = None
    if method in {"relative", "relative_native"}:
        anchors = tr[:min(n_anchors, len(tr))]
        saved.update(anchors=raw_source[anchors], target_anchors=Y[anchors], anchor_indices=anchors)
        del raw_source
        X = _coordinates(X, X[anchors])
        Yt = _coordinates(Y, Y[anchors])
        if method == "relative_native":
            decoder = _fit("ridge", Yt[tr], Y[tr], alpha, None)
            saved.update(decoder_W=decoder[0], decoder_mu_x=decoder[1], decoder_mu_y=decoder[2])
    else:
        saved["anchors"] = np.zeros(0)
        Yt = Y
    fit_method = "ridge" if anchors is not None else method
    Xtr, Xte = X[tr], X[te]
    def fit_map(target, prefix=""):
        W, mx, my = _fit(fit_method, Xtr, target, alpha, None)
        if decoder is not None:
            # Preserve both stages for audit, but apply one composed map at
            # runtime. Every control uses this same TRAIN-only target decoder.
            saved.update({prefix + "relative_W": W, prefix + "relative_mu_x": mx,
                          prefix + "relative_mu_y": my})
            D, dx, dy = decoder
            W, my = W @ D, (my - dx) @ D + dy
        return W, mx, my
    score_target = Y if decoder is not None else Yt
    Ytr, Yte = score_target[tr], score_target[te]
    W, mx, my = fit_map(Yt[tr])
    pred = _apply_map(Xte, W, mx, my)
    shuf, control_unit = (_group_shuffle(tr, groups, rng), "whole group (sequence / value): each training group's "
                          "rows paired with another group's rows of the same size, in order") \
        if groups is not None else (rng.permutation(tr), "paired row (not a whole-sequence shuffle)")
    Ws, mxs, mys = fit_map(Yt[shuf], "shuffled_")
    pred_s = _apply_map(Xte, Ws, mxs, mys)
    baseline = np.broadcast_to(Ytr.mean(0), pred.shape)
    res = {"method": method, "n_train": len(tr), "n_test": len(te), "dims": [X.shape[1], score_target.shape[1]],
           "heldout_r2": round(_r2(Yte, pred), 4),
           "heldout_cos": round(_cos(Yte - baseline, pred - baseline), 4),
           "shuffled_r2": round(_r2(Yte, pred_s), 4), "mean_only_r2": round(_r2(Yte, baseline), 4)}
    # Preserve the existing heuristic and rounded global-control semantics.
    res["credible"] = bool(res["heldout_r2"] > 0.05 and res["heldout_r2"] > max(res["shuffled_r2"], res["mean_only_r2"]) + 0.05)
    res.update(split_policy=policy, native_dims=native_dims, alpha=float(alpha), holdout=float(holdout),
               seed=int(seed) if isinstance(seed, np.integer) else seed, n_anchors=int(n_anchors),
               control_unit=control_unit,
               score_space="anchor cosines" if method == "relative" else "native target states")
    if decoder is not None:
        res["reconstruction"] = {
            "decoder": "ridge from target anchor cosines to native target states, fitted on training rows only",
            "alpha": float(alpha), "n_train": len(tr),
            "scope": "approximate reconstruction; cosine coordinates discard norm and may lose directions. "
                     "Native heldout scores measure the full composed map, not downstream cut utility"}
    saved.update(W=W, mu_x=mx, mu_y=my, method=method, shuffled_indices=shuf,
                 shuffled_W=Ws, shuffled_mu_x=mxs, shuffled_mu_y=mys)
    if strata is not None:
        # A separate RNG keeps the global shuffle independent of the within-owner shuffle.
        srng = np.random.default_rng(seed)
        within = tr.copy()
        labels, fit_labels, held_labels = np.unique(strata), strata[tr], strata[te]
        for label in labels:
            pos = np.flatnonzero(fit_labels == label)
            within[pos] = srng.permutation(tr[pos])
        Wc, mxc, myc = fit_map(Yt[within], "within_stratum_")
        pred_c = _apply_map(Xte, Wc, mxc, myc)
        saved.update(within_stratum_shuffled_indices=within, within_stratum_W=Wc,
                     within_stratum_mu_x=mxc, within_stratum_mu_y=myc)
        means = np.zeros_like(pred)
        supported = np.zeros(len(te), dtype=bool)
        per_stratum = []
        available = True
        for label in labels:
            fit, held = fit_labels == label, held_labels == label
            moved = int(np.sum(within[fit] != tr[fit]))
            if fit.any():
                means[held] = Ytr[fit].mean(0)
                supported[held] = True
            target = Yte[held]
            metrics = {"stratum": _label_json(label), "n_train": int(fit.sum()), "n_test": int(held.sum()),
                       "n_shuffled_train_rows": moved, "heldout_r2": _score(target, pred[held]),
                       "shuffled_r2": _score(target, pred_s[held]),
                       "within_stratum_shuffled_r2": _score(target, pred_c[held]),
                       "stratum_mean_r2": _score(target, means[held]) if fit.any() else None}
            per_stratum.append(metrics)
            if held.any() and (moved == 0 or metrics["stratum_mean_r2"] is None):
                available = False
        real_score = _score(Yte, pred)
        conditional = _score(Yte, pred_c)
        mean_score = _score(Yte, means) if supported.all() else None
        available = available and all(v is not None for v in (real_score, conditional, mean_score))
        res.update(within_stratum_shuffled_r2=conditional, stratum_mean_r2=mean_score,
                   n_test_with_training_stratum=int(supported.sum()), per_stratum=per_stratum,
                   conditional_control_available=available,
                   conditional_credible=bool(real_score > .05 and real_score > max(conditional, mean_score) + .05)
                   if available else None,
                   conditional_scope="aggregate row diagnostic against within-stratum shuffle and stratum means, "
                   "using a 0.05 R2 margin; not a per-stratum or downstream gate. "
                   "Null if held strata lack varying targets or moved training pairs")
    res["apply"] = "y = (x - mu_x) @ W + mu_y" + ("  (x, y in relative coordinates to the saved anchors)" if method == "relative" else "")
    res["application"] = "apply_interface(file, native_states, mask=None, control='paired'); " \
                         "float64 output, preserves positions; controls: paired, shuffled, within_stratum"
    if anchors is not None:
        res["relative_native_help"] = "fit_interface(source, target, method='relative_native') fits and scores " \
                                      "a TRAIN-only decoder into native target states; plain relative stays in anchor space"
    res["pair_manifest_help"] = {"source": "path/to/pairs.json", "target": "", "contents": _PAIR_HELP,
                                 "optional": ["groups", "strata", "train_indices", "test_indices"]}
    if not all(np.isfinite(v).all() for v in (W, mx, my, Ws, pred, pred_s)):
        raise ValueError("fit produced nonfinite values; no interface saved")
    with _output(name, "interface") as folder:
        res.update(file=str(folder / "interface.npz"), report_file=str(folder / "report.json"))
        application = "from autofm.tools.connect import apply_interface\n" \
                      f"y = apply_interface({res['file']!r}, x"
        res["apply_native_states"] = application + ")"
        res["apply_masked_native_states"] = application + ", mask=mask)"
        if anchors is not None:
            res["apply"] = res["apply_native_states"]
        # Serialize before saving so failure cannot leave a partly usable result.
        report = json.dumps(res, indent=2, allow_nan=False)
        np.savez_compressed(res["file"], **saved)
        Path(res["report_file"]).write_text(report)
    # MCP has a response-size limit; keep complete diagnostics in the saved report.
    if len(json.dumps(res)) > see._RESPONSE_CHARS:
        res["per_stratum"] = {"count": len(res["per_stratum"]), "report_file": res["report_file"]}
    return res
