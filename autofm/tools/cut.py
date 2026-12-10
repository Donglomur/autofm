"""CUT: find the units behind a computation and extract exactly them as a part that runs on its own.

Neurons:      localize() screens units (contrast effect size or tuning eta^2), then CONFIRMS the top set causally:
              silencing them must change the output more than silencing size-matched random units.
Communities:  communities() proposes groups from co-activation (spectral clustering on |correlation|), then TESTS each:
              joint ablation vs size-matched random groups, and stability across random halves of the data that hold
              the same stimulus values (stratified, several splits).
Extraction:   extract() cuts a standalone part: a Linear / Conv / transformers Conv1D layer sliced to units (saved as
              safetensors plus a JSON spec, rebuilt with load_part), any other module or a start..end segment of a
              Hugging Face donor through EXTRACT's exact fragments (mask-, tuple- and position-aware), or a part of an
              autoFM machine replayed with the machine's own ctx. Parity against the donor on real inputs. Nothing is
              pickled.
Readouts (localize with a readout, localize_subspace) use see.decode_score's protocol: whole source groups held out
when the stimulus carries groups, its target transform, ridge strength chosen inside each training split.
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch

from . import fragment_runtime as fr
from . import see


def _acts(handle: str, inputs, module: str, reduce: str = "mean", positions=None) -> np.ndarray:
    rep = see.probe(handle, inputs, [module], reduce=reduce, positions=positions)
    return np.load(rep["file"])[module.replace(".", "__")]


def _random_groups(n_units: int, size: int, k: int, exclude, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(n_units), np.asarray(list(exclude), dtype=int))
    size = min(size, len(pool))
    return [sorted(rng.choice(pool, size=size, replace=False).tolist()) for _ in range(k)]


def _decodability(handle: str, stimuli: str, readout: str, silence: dict | None, seed: int = 0) -> float:
    """Held-out R^2 of decoding the stimulus parameter from `readout` activations (see.decode_score: the stimulus's
    groups held out whole, its target transform, ridge strength chosen inside each training split)."""
    if not isinstance(stimuli, str) or stimuli not in see.STIMULI:
        raise ValueError("readout confirmation requires a registered stimuli id with parameter labels")
    st = see.STIMULI[stimuli]
    y = np.asarray(st["params"], dtype=float)
    if y.ndim != 1 or len(y) != len(st["inputs"]) or not np.isfinite(y).all():
        raise ValueError("readout confirmation requires one finite parameter label per input")
    if len(y) < 10:
        raise ValueError("readout confirmation requires at least two rows per R^2 test fold (10 inputs for 5 folds)")
    rep = see.probe(handle, stimuli, [readout], silence=silence)
    x = np.load(rep["file"])[readout.replace(".", "__")]
    res = see.decode_score(x, y, "regression", st.get("groups"), st.get("target_transform", "auto"), seed=seed)
    if not np.isfinite(res["score"]):
        raise ValueError("readout confirmation produced non-finite R^2 fold scores")
    return float(res["score"])


def _readout_confirmation(base: float, selected: float, random_mean: float, random_sd: float) -> dict:
    """Separate an ablation contrast from evidence that it removes decodable information.

    R^2 = 0 is the mean-predictor reference, not an empirically chosen threshold.
    Positive R^2 is necessary here, but does not establish independent validation.
    The two-standard-deviation random-control comparison is the existing CUT heuristic.
    """
    finite = bool(np.isfinite([base, selected, random_mean, random_sd]).all())
    above_mean = bool(np.isfinite(base) and base > 0)
    positive_drop = bool(np.isfinite(selected) and selected > 0)
    exceeds_random = bool(finite and selected > random_mean + 2 * random_sd)
    if not finite:
        reason = "non_finite_measurement"
    elif not above_mean:
        reason = "baseline_not_above_mean_predictor"
    elif not positive_drop:
        reason = "selected_ablation_did_not_reduce_decodability"
    elif not exceeds_random:
        reason = "selected_ablation_not_distinct_from_random"
    else:
        reason = "positive_baseline_and_drop_exceeding_random_controls"
    return {"baseline_r2": float(base), "baseline_above_mean": above_mean,
            "selected_drop_positive": positive_drop, "ablation_exceeds_random": exceeds_random,
            "confirmed": bool(above_mean and positive_drop and exceeds_random), "confirmation_reason": reason,
            "validation_note": "see.decode_score: groups held out when the stimulus carries them; the unit selection "
                               "itself is not independently confirmed."}


def localize(handle: str, module: str, inputs, contrast_inputs=None, top_k: int = 32, n_random: int = 5,
             reduce: str = "mean", confirm_inputs=None, readout: str = "", positions=None) -> dict:
    """Which units of `module` carry the computation?
    - With contrast_inputs (same length as inputs: e.g. sequences with vs without a motif): score = Cohen's d of the
      unit's activation between the two sets.
    - Without: inputs must be a stimuli id from make_stimuli; score = eta^2 against the swept parameter.
    Then the top_k units are silenced together and compared with n_random size-matched random groups on
    confirm_inputs (default: inputs). With readout, confirmation inputs must be a stimuli id with parameter labels;
    confirmation also requires baseline R^2 > 0 and a positive selected drop. Returns units, scores and diagnostics.
    The readout decoder holds out whole source groups when the stimulus carries groups (make_stimuli groups=).
    positions: score the units only at chosen positions among each input's valid ones (see.probe)."""
    if n_random < 1:
        raise ValueError("n_random must be positive for causal confirmation")
    probe_in = confirm_inputs if confirm_inputs is not None else inputs
    if readout and (not isinstance(probe_in, str) or probe_in not in see.STIMULI):
        raise ValueError("readout confirmation requires a registered stimuli id with parameter labels")
    if contrast_inputs is not None:
        a, b = _acts(handle, inputs, module, reduce, positions), _acts(handle, contrast_inputs, module, reduce,
                                                                       positions)
        pooled = np.sqrt((a.var(0) + b.var(0)) / 2) + 1e-8
        score = (a.mean(0) - b.mean(0)) / pooled
        order = np.argsort(-np.abs(score))[:top_k]
        kind = "cohens_d"
    else:
        t = see.tuning(handle, inputs, module, top_k=top_k, reduce=reduce, positions=positions)
        z = np.load(t["file"])
        score = z["selectivity"]
        order = np.argsort(-score)[:top_k]
        kind = "eta2"
        a = None
    n_units = len(score)
    units = [int(u) for u in order]
    groups = _random_groups(n_units, len(units), n_random, units)
    if readout:
        # the computation-specific test: how much can the parameter still be decoded downstream once these units
        # are silenced, compared with silencing random groups of the same size?
        base = _decodability(handle, probe_in, readout, None)
        sel = base - _decodability(handle, probe_in, readout, {"module": module, "units": units})
        rand = [base - _decodability(handle, probe_in, readout, {"module": module, "units": g}) for g in groups]
        measure = f"drop in decodability of the parameter at {readout} (baseline R^2 {base:.3f})"
    else:
        sel = see.ablate(handle, module, units, probe_in)["relative_output_change"]
        rand = [see.ablate(handle, module, g, probe_in)["relative_output_change"] for g in groups]
        measure = "relative change of the model output"
    r_mean, r_sd = float(np.mean(rand)), float(np.std(rand) + 1e-8)
    causal = {"measure": measure, "selected": round(float(sel), 5), "random_mean": round(r_mean, 5),
              "random_sd": round(r_sd, 5), "z": round((sel - r_mean) / r_sd, 2),
              "confirmed": bool(sel > r_mean + 2 * r_sd)}
    if readout:
        causal.update(_readout_confirmation(base, sel, r_mean, r_sd))
        causal["confirmation_stimuli"] = probe_in
    return {"module": module, "score": kind, "units": [{"unit": u, kind: round(float(score[u]), 4)} for u in units],
            "causal": causal}


def communities(handle: str, module: str, inputs, units: list[int] | None = None, n_communities: int = 0,
                max_units: int = 384, n_random: int = 3, reduce: str = "mean", seed: int = 0, n_splits: int = 5) -> dict:
    """Propose neuron communities in `module` from co-activation over `inputs` (spectral clustering on |corr|,
    k chosen by eigengap if n_communities=0), then test each: joint ablation vs size-matched random groups, and
    split-half stability: the mean adjusted Rand index between clusterings of two random halves of the inputs, drawn
    within each stimulus value, over n_splits seeded splits (ARI per split reported). Communities that fail the causal
    test are reported as such."""
    from sklearn.cluster import SpectralClustering
    from sklearn.metrics import adjusted_rand_score

    a = _acts(handle, inputs, module, reduce)
    n_units = a.shape[1]
    if units is None:
        units = np.argsort(-a.var(0))[:min(max_units, n_units)].tolist()
    units = [int(u) for u in units]
    x = a[:, units]
    x = x[:, x.std(0) > 1e-8]
    keep = [u for u, s in zip(units, a[:, units].std(0)) if s > 1e-8]

    def affinity(m):
        c = np.nan_to_num(np.corrcoef(m.T))
        return np.abs(c)

    aff = affinity(x)
    if not n_communities:
        lap = np.diag(aff.sum(1)) - aff
        d = np.sqrt(aff.sum(1)) + 1e-8
        ev = np.sort(np.linalg.eigvalsh(lap / d[:, None] / d[None, :]))[:13]
        n_communities = int(np.argmax(np.diff(ev[1:])) + 2) if len(ev) > 3 else 2
    sc = SpectralClustering(n_clusters=n_communities, affinity="precomputed", random_state=seed)
    labels = sc.fit_predict(aff)
    # stability: two halves of the inputs drawn at random WITHIN each stimulus value (stimuli are generated grouped
    # by value, so ordered halves would compare different conditions), several seeded splits, mean ARI
    xs_, _, _ = see._resolve_inputs(inputs)
    strata = np.asarray(see.STIMULI[inputs]["params"], dtype=object) if (isinstance(inputs, str) and
                                                                           inputs in see.STIMULI) else \
        np.zeros(x.shape[0], dtype=object)
    rng = np.random.default_rng(seed)
    aris = []
    if x.shape[0] >= 16:
        for _ in range(n_splits):
            first = np.zeros(x.shape[0], dtype=bool)
            for v in set(strata.tolist()):
                idx = rng.permutation(np.flatnonzero(strata == v))
                first[idx[: len(idx) // 2]] = True
            if first.sum() < 8 or (~first).sum() < 8:
                continue
            l1 = SpectralClustering(n_clusters=n_communities, affinity="precomputed",
                                    random_state=seed).fit_predict(affinity(x[first]))
            l2 = SpectralClustering(n_clusters=n_communities, affinity="precomputed",
                                    random_state=seed).fit_predict(affinity(x[~first]))
            aris.append(float(adjusted_rand_score(l1, l2)))
    stability = float(np.mean(aris)) if aris else None
    out = []
    for c in range(n_communities):
        members = [keep[i] for i in np.where(labels == c)[0]]
        if not members:
            continue
        idx = np.where(labels == c)[0]
        within = float(aff[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()) if len(idx) > 1 else 1.0
        eff = see.ablate(handle, module, members, inputs)["relative_output_change"]
        rand = [see.ablate(handle, module, g, inputs)["relative_output_change"]
                for g in _random_groups(n_units, len(members), n_random, members, seed + c)]
        r_mean, r_sd = float(np.mean(rand)), float(np.std(rand) + 1e-8)
        out.append({"community": c, "size": len(members), "members": members[:64], "within_abs_corr": round(within, 3),
                    "ablation_change": eff, "random_mean": round(r_mean, 5), "z": round((eff - r_mean) / r_sd, 2),
                    "causally_distinct": bool(eff > r_mean + 2 * r_sd)})
    path = see._out_dir() / f"communities_{uuid.uuid4().hex[:6]}.npz"
    np.savez_compressed(path, units=np.asarray(keep), labels=labels)
    return {"module": module, "n_communities": n_communities, "split_half_stability_ari": stability,
            "split_half_aris": [round(a, 4) for a in aris], "split_half_scheme": "random halves within each stimulus "
            "value" if isinstance(inputs, str) and inputs in see.STIMULI else "random halves",
            "file": str(path), "communities": sorted(out, key=lambda r: -r["z"])}


def localize_subspace(handle: str, module: str, stimuli: str, readout: str, k: int = 4, n_random: int = 5,
                      seed: int = 0, groups: list | None = None, target_transform: str = "auto") -> dict:
    """Test PLS subspace removal with five outer folds. Probe train/test inputs separately, fit directions and
    each intervention's decoder on training rows only, then score held-out rows. Supply source IDs in `groups`
    (Python API) or registered stimulus `groups` metadata (make_stimuli groups=) to keep related rows together, in
    the outer folds and in the decoders' inner choice of ridge strength. Without IDs only rows are held out.
    `target_transform` (or stimulus metadata) fixes 'identity'/'log' before validation; 'auto' is the shared rule of
    see.target_scale (log iff all labels are positive and span more than 20x).
    Requires a fixed eval-mode donor without persistent forward-state changes. Batch-dependent inference stays
    within each partition. The endpoint is refitted-decoder decodability, not a frozen decoder's sensitivity.
    Saves fold evidence separately from the all-data direction refit for CONNECT/WSP: that export is NOT itself
    independently confirmed. The positive-baseline/drop and two-SD random-control heuristic are unchanged."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold

    for name, value in (("k", k), ("n_random", n_random)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer for subspace confirmation")
    k, n_random = int(k), int(n_random)
    if not isinstance(stimuli, str) or stimuli not in see.STIMULI:
        raise ValueError("subspace confirmation requires a registered stimuli id with parameter labels")
    stimulus = see.STIMULI[stimuli]
    xs = stimulus["inputs"]
    y = np.asarray(stimulus["params"], dtype=float)
    if y.ndim != 1 or len(y) != len(xs) or not np.isfinite(y).all():
        raise ValueError("subspace confirmation requires one finite parameter label per input")
    if isinstance(target_transform, str) and target_transform == "auto":
        target_transform = stimulus.get("target_transform", "auto")
    if not isinstance(target_transform, str) or target_transform not in ("auto", "identity", "log"):
        raise ValueError("target_transform must be 'auto', 'identity' or 'log'")
    scale_from_labels = target_transform == "auto"
    y, transform = see.target_scale(y, target_transform)          # one rule for every readout
    # Retain CUT's existing five-fold protocol and R^2 eligibility checks.
    n_splits = 5
    if len(y) < 2 * n_splits:
        raise ValueError("subspace confirmation requires at least two rows per R^2 test fold (10 inputs for 5 folds)")
    if groups is None:
        groups = stimulus.get("groups")
    group_ids = None
    if groups is not None:
        values = np.asarray(groups, dtype=object)
        if values.ndim != 1 or len(values) != len(y):
            raise ValueError("groups must contain one source ID per input")
        codes, encoded = {}, []
        for value in values:
            if isinstance(value, str):
                key = ("str", value)
            elif isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                key = ("number", value)
            else:
                raise ValueError("source group IDs must be strings or finite numbers")
            encoded.append(codes.setdefault(key, len(codes)))
        if len(codes) < n_splits:
            raise ValueError("subspace confirmation requires at least five distinct source groups")
        group_ids = np.asarray(encoded)
        splits = list(GroupKFold(n_splits).split(y, groups=group_ids))
    else:
        splits = list(KFold(n_splits, shuffle=True, random_state=seed).split(y))
    if any(len(test) < 2 or np.ptp(y[train]) == 0 or np.ptp(y[test]) == 0 for train, test in splits):
        raise ValueError("subspace confirmation requires varying labels and at least two rows in every test fold")
    if any(k > len(train) - 1 for train, _ in splits):
        raise ValueError("k exceeds the centered training-row rank bound")
    if any(m.training for m in see.MODELS[handle]["model"].modules()):
        raise ValueError("subspace confirmation requires an eval-mode donor")

    probe_files = []

    def probe_rows(rows, modules, directions=None):
        # SEE accepts registered IDs, not input dictionaries. Preserve image/audio
        # preprocessing and sample rate while isolating inference itself by fold.
        sid = f"subspace_{uuid.uuid4().hex}"
        see.STIMULI[sid] = {**stimulus, "inputs": [xs[i] for i in rows],
                            "params": [stimulus["params"][i] for i in rows]}
        if group_ids is not None:
            see.STIMULI[sid]["groups"] = group_ids[rows].tolist()
        try:
            silence = None if directions is None else {"module": module, "directions": directions}
            rep = see.probe(handle, sid, modules, silence=silence)
            probe_files.append(rep["file"])
            with np.load(rep["file"]) as data:
                arrays = {m: data[m.replace(".", "__")] for m in modules}
            for m, a in arrays.items():
                if a.ndim != 2 or a.shape[0] != len(rows) or not a.shape[1] or not np.isfinite(a).all():
                    raise ValueError(f"subspace confirmation needs one finite activation row per input at {m!r}")
            return arrays
        finally:
            see.STIMULI.pop(sid, None)

    def fit_directions(a, labels):
        if k > a.shape[1]:
            raise ValueError("k exceeds the number of module units")
        # Preserve the existing PLS definition and conversion to raw-space rows.
        mu, sd = a.mean(0), a.std(0) + 1e-8
        pls = PLSRegression(n_components=k).fit((a - mu) / sd, labels)
        directions = pls.x_rotations_.T / sd
        if not np.isfinite(directions).all() or np.linalg.matrix_rank(directions) != k:
            raise ValueError("PLS did not identify k finite independent directions; reduce k or revise stimuli")
        return directions

    def decode(train_x, test_x, train, test):
        predictions, _ = see.ridge_predict(train_x, y[train], test_x,
                                           group_ids[train] if group_ids is not None else None, seed=seed)
        score = float(r2_score(y[test], predictions, force_finite=False))
        if not np.isfinite(score):
            raise ValueError("subspace confirmation produced non-finite held-out R^2")
        return score, predictions

    rng = np.random.default_rng(seed)
    fold_ids = np.empty(len(y), dtype=int)
    directions, random_directions = [], None
    scores = np.empty((2 + n_random, n_splits))
    predictions = np.empty((2 + n_random, len(y)))
    for fold, (train, test) in enumerate(splits):
        fold_ids[test] = fold
        training = probe_rows(train, list(dict.fromkeys([module, readout])))
        V = fit_directions(training[module], y[train])
        directions.append(V)
        if random_directions is None:
            # Identical seeded controls across folds; no labels enter these draws.
            random_directions = rng.normal(size=(n_random, *V.shape))
        scores[0, fold], predictions[0, test] = decode(
            training[readout], probe_rows(test, [readout])[readout], train, test)
        for arm, intervention in enumerate([V, *random_directions], 1):
            train_x = probe_rows(train, [readout], intervention)[readout]
            test_x = probe_rows(test, [readout], intervention)[readout]
            scores[arm, fold], predictions[arm, test] = decode(train_x, test_x, train, test)

    base = float(scores[0].mean())
    sel = base - float(scores[1].mean())
    rand = base - scores[2:].mean(axis=1)
    r_mean, r_sd = float(np.mean(rand)), float(np.std(rand) + 1e-8)
    # Refit only after validation; no exported/full-corpus fit enters a fold.
    V = fit_directions(probe_rows(np.arange(len(y)), [module])[module], y)
    path = see._out_dir() / f"subspace_{uuid.uuid4().hex[:6]}.npy"
    np.save(path, V)
    validation_path = path.with_name(path.stem + "_validation.npz")
    np.savez_compressed(validation_path, fold_ids=fold_ids, directions=np.stack(directions), y=y,
                        group_ids=group_ids if group_ids is not None else np.empty(0, dtype=int),
                        random_directions=random_directions, baseline_r2=scores[0], selected_r2=scores[1],
                        random_r2=scores[2:], baseline_predictions=predictions[0], selected_predictions=predictions[1],
                        random_predictions=predictions[2:], probe_files=np.asarray(probe_files),
                        target_transform=np.asarray(transform))
    note = ("Outer group-disjoint folds" if group_ids is not None else "Outer row folds; source groups not supplied")
    note += ("; separate train/test inference; training-only PLS and refitted decoders. "
             "Assumes a fixed donor without persistent forward-state changes. "
             "Random-control contrast is a heuristic, not a significance test.")
    if scale_from_labels:
        note += " The automatic target scale uses all labels; predeclare identity/log for independent scale choice."
    return {"module": module, "k": k, "file": str(path), "baseline_r2": round(base, 4),
            "file_fit_scope": "all supplied rows; refit for reuse, not independently confirmed",
            "file_independently_confirmed": False, "validation_file": str(validation_path),
            "causal": {"selected_drop": round(float(sel), 5), "random_mean": round(r_mean, 5), "random_sd": round(r_sd, 5),
                       "z": round((sel - r_mean) / r_sd, 2), "confirmation_stimuli": stimuli,
                       **_readout_confirmation(base, sel, r_mean, r_sd),
                       "direction_fit_scope": "outer training rows only", "source_group_disjoint": group_ids is not None,
                       "target_transform": transform, "target_scale_predeclared": not scale_from_labels,
                       "validation_note": note}}


# ---------------------------------------------------------------- extraction
def _layer_type(layer) -> str | None:
    if isinstance(layer, torch.nn.Linear):
        return "Linear"
    if isinstance(layer, torch.nn.Conv1d):
        return "Conv1d"
    if isinstance(layer, torch.nn.Conv2d):
        return "Conv2d"
    if type(layer).__name__ == "Conv1D" and getattr(layer, "weight", None) is not None and layer.weight.dim() == 2:
        return "Conv1D"                       # transformers' Conv1D (GPT-2): weight stored (in, out), y = x W + b
    return None


def _slice_layer(layer: torch.nn.Module, units: list[int] | None) -> tuple[dict, dict]:
    """(tensors, spec) of a Linear / Conv1d / Conv2d / Conv1D layer keeping only output `units` (all if None)."""
    kind = _layer_type(layer)
    if kind is None:
        raise TypeError(f"unit slicing supports Linear, Conv1d/2d and transformers Conv1D, not {type(layer).__name__}")
    W = layer.weight.detach().cpu()
    b = layer.bias.detach().cpu() if getattr(layer, "bias", None) is not None else None
    idx = torch.as_tensor(units, dtype=torch.long) if units else None
    if kind in ("Conv1d", "Conv2d") and layer.groups != 1 and idx is not None:
        raise ValueError("grouped convolutions cannot be unit-sliced safely")
    if kind == "Conv1D":
        W2 = W[:, idx] if idx is not None else W                    # units are columns
    else:
        W2 = W[idx] if idx is not None else W                       # units are output rows / channels
    tensors = {"weight": W2.clone().contiguous()}
    if b is not None:
        tensors["bias"] = (b[idx] if idx is not None else b).clone().contiguous()
    spec = {"type": kind, "units": list(units) if units else None, "bias": b is not None,
            "dtype": str(W.dtype).replace("torch.", "")}
    if kind in ("Conv1d", "Conv2d"):
        spec.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in
                     (("stride", layer.stride), ("padding", layer.padding), ("dilation", layer.dilation),
                      ("padding_mode", layer.padding_mode), ("groups", layer.groups))})
    return tensors, spec


def load_part(path: str) -> torch.nn.Module:
    """Rebuild a part saved by extract() from its .json spec and .safetensors weights (no pickle)."""
    from safetensors.torch import load_file
    p = Path(see._confine(path, "read"))
    stem = p.with_suffix("")
    spec = json.loads(stem.with_suffix(".json").read_text())
    w = load_file(str(stem.with_suffix(".safetensors")))
    return build_layer(spec, w)


def build_layer(spec: dict, w: dict) -> torch.nn.Module:
    W = w["weight"]
    kind = spec["type"]
    if kind == "Conv1D":
        from transformers.pytorch_utils import Conv1D
        m = Conv1D(W.shape[1], W.shape[0])
    elif kind == "Linear":
        m = torch.nn.Linear(W.shape[1], W.shape[0], bias=spec["bias"])
    else:
        cls = torch.nn.Conv1d if kind == "Conv1d" else torch.nn.Conv2d
        g = int(spec.get("groups", 1))
        m = cls(W.shape[1] * g, W.shape[0], tuple(W.shape[2:]), groups=g, stride=tuple(spec["stride"]),
                padding=spec["padding"] if isinstance(spec["padding"], str) else tuple(spec["padding"]),
                dilation=tuple(spec["dilation"]), padding_mode=spec["padding_mode"], bias=spec["bias"])
    with torch.no_grad():
        m.weight = torch.nn.Parameter(W.clone(), requires_grad=False)
        if spec["bias"]:
            m.bias = torch.nn.Parameter(w["bias"].clone(), requires_grad=False)
        elif kind == "Conv1D":
            m.bias = torch.nn.Parameter(torch.zeros(W.shape[1], dtype=W.dtype), requires_grad=False)
    return m.eval()


def _unit_dim(layer, out: torch.Tensor) -> int:
    """Where a layer's units are in its output: channels (dim 1) for convolutions, else the last dimension."""
    return 1 if _layer_type(layer) in ("Conv1d", "Conv2d") else out.dim() - 1


def _extract_layer(rec: dict, module: str, units, inputs, name: str) -> dict:
    model = rec["model"]
    layer = dict(model.named_modules())[module]
    tensors, spec = _slice_layer(layer, units)
    part = build_layer(spec, tensors)
    report = {"part_params": int(sum(t.numel() for t in tensors.values())), "entry": module, "exit": module,
              "units": len(units) if units else "all", "type": spec["type"]}
    if inputs is not None:
        xs, kind, sr = see._resolve_inputs(inputs)
        cap = {}

        def capture(mod, args, out) -> None:
            # observation only (returns None): the donor's arguments and outputs are untouched
            if "in" not in cap:
                cap["in"], cap["out"] = args[0].detach(), fr.first_tensor(out).detach()
        h = layer.register_forward_hook(capture)
        try:
            with torch.no_grad():
                b = see._batch(rec, xs[:8], kind, sr, 512)
                try:
                    see._call(model, b)
                except fr.Stop:
                    pass
        finally:
            h.remove()
        with torch.no_grad():
            got = part.to(cap["in"].device)(cap["in"])
        want = cap["out"]
        if units:
            want = want.index_select(_unit_dim(layer, want), torch.as_tensor(units, device=want.device))
        report["parity_max_abs_error"] = float((got - want).abs().max()) if got.shape == want.shape else \
            f"shape mismatch {list(got.shape)} vs {list(want.shape)}"
        report["boundary_input_shape"] = list(cap["in"].shape)
    from safetensors.torch import save_file
    label = see._out_name(name, "part")
    st, js = see._out_dir() / f"{label}.safetensors", see._out_dir() / f"{label}.json"
    if name and (st.exists() or js.exists()):
        raise FileExistsError(f"a part named {label!r} already exists in the workspace; choose another name")
    save_file(tensors, str(st))
    js.write_text(json.dumps(spec, indent=1))
    report.update(file=str(st), spec=str(js), load_with=f"autofm.tools.cut.load_part({str(js)!r})")
    return report


def _extract_machine(rec: dict, module: str, start_module: str, inputs, name: str) -> dict:
    """A machine part (or a run of consecutive blocks) replayed with the machine's own ctx (mask, raw batch), and
    copied out (code, weights, files) with the parity report."""
    machine = rec["model"]
    bp = machine.bp
    seq = [bp["reader"], *bp.get("blocks", [])]
    end = module[len("parts."):] if module.startswith("parts.") else module
    first = (start_module[len("parts."):] if start_module.startswith("parts.") else start_module) or end
    if end not in seq or first not in seq or seq.index(first) > seq.index(end):
        raise ValueError(f"machine parts run in the order {seq}: name parts.<reader or block>, start before end")
    chain = seq[seq.index(first): seq.index(end) + 1]
    report = {"parts": chain}
    if inputs is not None:
        xs, kind, sr = see._resolve_inputs(inputs)
        cap = {}

        def pre(mod, args, kwargs):
            if "in" not in cap:
                cap["in"], cap["ctx"] = args[0], dict(kwargs.get("ctx") or {})

        def post(mod, args, kwargs, out):
            if "out" not in cap:
                cap["out"], cap["mask"] = out.detach(), (kwargs.get("ctx") or {}).get("mask")
        hs = [machine.parts[first].register_forward_pre_hook(pre, with_kwargs=True),
              machine.parts[end].register_forward_hook(post, with_kwargs=True)]
        try:
            with torch.no_grad():
                machine(list(xs[:8]))
        finally:
            for h in hs:
                h.remove()
        with torch.no_grad():
            ctx = dict(cap["ctx"])
            s = cap["in"]
            for n in chain:
                s = machine.parts[n](s, ctx=ctx) if machine.lane(n) is None else machine._block(n, s, ctx)
        m = cap.get("mask")
        d = (s.float() - cap["out"].float()).abs()
        if m is not None and d.dim() == 3 and m.shape == d.shape[:2]:
            d = d[m.bool()]
        report["parity_max_abs_error"] = float(d.max()) if d.numel() else 0.0
    out = see._out_dir() / see._out_name(name, "machine_part")
    out.mkdir(parents=True, exist_ok=False)
    from autofm.machine import part_files
    for n in chain:
        for f in part_files(machine.dir, n):
            rel = f.relative_to(machine.dir / "parts")
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, out / rel)
    (out / "extract.json").write_text(json.dumps({**report, "machine": str(machine.dir)}, indent=1))
    report["folder"] = str(out)
    return report


def extract(handle: str, module: str, units: list[int] | None = None, start_module: str = "", inputs=None,
            name: str = "") -> dict:
    """Cut a standalone part out of a loaded model, checking parity on `inputs` (stimuli id, list or .npy):
    - a Linear / Conv1d / Conv2d / transformers Conv1D layer, sliced to `units` if given: saved as safetensors plus a
      JSON spec under the workspace (load_part rebuilds it; nothing is pickled);
    - any other module, or start_module..module, of a Hugging Face donor: an exact fragment (extract_span's: the
      donor's own masks, positions and tuple outputs; units selected at the end), in a folder under the workspace;
    - parts of an autoFM machine (parts.<name>, or a run of consecutive blocks): replayed with the machine's own ctx
      and copied out with the parity report.
    name: a file label (no path)."""
    rec = see.MODELS[handle]
    model = rec["model"]
    see._out_name(name, "part")                       # validate the label before any work
    named = dict(model.named_modules())
    for m in (module, start_module):
        if m and m not in named:
            raise KeyError(f"no module {m!r} (use list_modules)")
    if rec.get("kind") == "machine":
        if module.count(".") == 1 and (not start_module or start_module.count(".") == 1):
            if units:
                raise ValueError("units of a machine part: extract one of its layers (parts.<name>.<layer>)")
            return _extract_machine(rec, module, start_module, inputs, name)
        if start_module:
            raise ValueError("a segment of a machine is a run of whole parts (parts.<name>)")
        return _extract_layer(rec, module, units, inputs, name)
    if not start_module and _layer_type(named[module]) is not None:
        return _extract_layer(rec, module, units, inputs, name)
    from . import extract as _ex
    out = see._out_dir() / see._out_name(name, "fragment")
    return _ex.extract_span(handle, start_module or module, module, str(out), probe_inputs=inputs, units=units)
