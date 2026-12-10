"""SURVEY and SCREEN: choose donors by systematic search and measurement, not by what the scientist remembers.

survey()  searches the model hubs for a computation in EVERY modality (audio, vision, video, text, time series,
          biology, tabular, graphs, reinforcement learning), with several phrasings, and returns candidates per
          modality with size and architecture, including models no one in this domain would think of. Modalities
          where no phrasing matches still return their most-used backbones, flagged as generic.
screen()  measures cheaply which candidates (and which of their layers) actually encode a computation: it renders a
          stimulus family that sweeps one parameter (make_stimuli: a period as a DNA repeat, a tone, a grating, ...),
          probes evenly spaced blocks, and reports the cross-validated decodability (R^2) of the parameter at each
          block, next to the same architecture with random weights (for transformers models). Random networks
          decode a lot, so only the margin over the random copy is evidence of learned knowledge.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import fragment_runtime as fr
from . import see

MODALITIES = {
    "audio": {"pipeline_tags": ["audio-classification", "automatic-speech-recognition", "audio-to-audio"]},
    "vision": {"pipeline_tags": ["image-classification", "image-feature-extraction", "image-segmentation",
                                 "object-detection", "depth-estimation", "image-to-image"]},
    "video": {"pipeline_tags": ["video-classification"]},
    "text": {"pipeline_tags": ["fill-mask", "text-generation", "text-classification", "token-classification"]},
    "time-series": {"pipeline_tags": ["time-series-forecasting"]},
    "biology": {"filter": "biology"},
    "tabular": {"pipeline_tags": ["tabular-classification", "tabular-regression"]},
    "graphs": {"pipeline_tags": ["graph-ml"]},
    "reinforcement": {"pipeline_tags": ["reinforcement-learning"]},
}


def _params(repo: str) -> int | None:
    try:
        from huggingface_hub import get_safetensors_metadata
        meta = get_safetensors_metadata(repo)
        return int(sum(meta.parameter_count.values()))
    except Exception:
        return None


def weight_gb(n_params: int | None) -> float | None:
    """Memory a model's weights take when loaded: native 16-bit precision above 1B parameters (see.load_model loads
    them so), 32-bit below."""
    if n_params is None:
        return None
    return n_params * (2 if n_params > 1e9 else 4) / 2**30


def memory_budget_gb() -> float:
    """What a donor may take now: 40% of the machine's memory, and never more than what is available minus 4 GB."""
    import psutil
    vm = psutil.virtual_memory()
    return max(0.0, min(vm.total * 0.4, vm.available - 4 * 2**30) / 2**30)


FORMAT_REUPLOAD = re.compile(r"(gguf|litert|coreml|onnx|mlx|tflite|openvino|int8|int4|awq|gptq|exl2|quant)", re.I)


def survey(computation: str, phrasings: list[str], modalities: list[str] | None = None, per_modality: int = 5,
           min_downloads: int = 100) -> dict:
    """Search every modality for models that may hold `computation`. phrasings: several short hub queries (the
    computation, the signal it acts on, tasks that would need it). Returns by_modality: {modality: [candidates]}; each candidate
    has id, task tag, downloads, parameter count (when published), which phrasings matched, and `generic` when it is a
    modality backbone returned because no phrasing matched. `search_status` reports completeness per modality;
    `search_failures` identifies failed queries (query=None means the generic fallback), including errors and the
    number of results received before failure. Partial results remain candidates, not an exhaustive search.
    Verbose failures are saved in `search_failures_file` instead of exceeding the tool reply limit.
    Hubs match words in repository NAMES only, so results are leads, not evidence: format re-uploads and repos under
    min_downloads are dropped; confirm with screen()."""
    from huggingface_hub import HfApi
    api = HfApi()
    out = {}
    search_status, failures = {}, []
    for mod in dict.fromkeys(modalities or MODALITIES):
        spec = MODALITIES.get(mod, {})
        found: dict[str, dict] = {}
        attempted = completed = received = 0
        tags = spec.get("pipeline_tags", [None])
        for tag in tags:
            for q in [p for p in phrasings if p.strip()] + [None]:
                kw = {"sort": "downloads", "limit": 8 if q else 3}
                if q:
                    kw["search"] = q
                if tag:
                    kw["pipeline_tag"] = tag
                if spec.get("filter"):
                    kw["filter"] = spec["filter"]
                attempted += 1
                models = []
                try:
                    # list_models is lazy: a later page can fail after useful results arrived.
                    for m in api.list_models(**kw, expand=["downloads", "pipeline_tag", "tags", "lastModified"]):
                        models.append(m)
                except Exception as e:
                    failures.append({"modality": mod, "query": q, "pipeline_tag": tag,
                                     "filter": spec.get("filter"), "returned": len(models),
                                     "error": f"{type(e).__name__}: {e}"})
                else:
                    completed += 1
                received += len(models)
                for m in models:
                    if FORMAT_REUPLOAD.search(m.id) or (getattr(m, "downloads", 0) or 0) < min_downloads:
                        continue
                    r = found.setdefault(m.id, {"id": m.id, "task": getattr(m, "pipeline_tag", None),
                                                "downloads": getattr(m, "downloads", 0) or 0,
                                                "last_modified": str(getattr(m, "last_modified", "") or "")[:10],
                                                "matched": [], "generic": True})
                    if q:
                        r["matched"].append(q)
                        r["generic"] = False
        ranked = sorted(found.values(), key=lambda r: (r["generic"], -len(set(r["matched"])), -r["downloads"]))
        picks = [r for r in ranked if not r["generic"]][:per_modality] or ranked[:min(3, per_modality)]
        for r in picks:
            r["matched"] = sorted(set(r["matched"]))
            r["params"] = _params(r["id"])
        out[mod] = picks
        search_status[mod] = {
            "status": "complete" if completed == attempted else "partial" if completed or received else "failed",
            "attempted": attempted, "completed": completed, "failed": attempted - completed}
    response = {"computation": computation, "phrasings": phrasings, "by_modality": out,
                "search_status": search_status, "search_failures": failures}
    # Preserve full diagnostics without letting MCP slice the response into invalid JSON.
    if failures and see._response_length(response) > see._RESPONSE_CHARS:
        import json
        import uuid
        path = see._out_dir() / f"survey_failures_{uuid.uuid4().hex}.json"
        path.write_text(json.dumps(failures, indent=2))
        del response["search_failures"]
        response["search_failures_file"] = str(path)
    see._check_response(response, "survey fewer modalities or phrasings, or lower per_modality")
    return response


def _blocks(model, max_blocks: int) -> list[str]:
    """Evenly spaced machine parts in execution order, or a donor's repeated layers."""
    from collections import OrderedDict
    from torch import nn
    from torch.nn.modules import module as torch_module
    from autofm.machine import Machine

    if isinstance(model, Machine):
        # Machine.forward calls these boundaries directly; its ModuleDict is never called, and a part's nested layer
        # lists need not be on the executed path. Probed without a task, a machine runs its reader and blocks and
        # returns the stream: the head never runs, so it is not a block to probe.
        names = [f"parts.{name}" for name in [model.bp["reader"], *model.bp.get("blocks", [])]]
    else:
        groups: dict[str, list[str]] = {}
        enumerated = list(model.named_modules())
        for name, _ in enumerated:
            m = re.match(r"^(.*)\.(\d+)$", name)
            if m:
                groups.setdefault(m.group(1), []).append(name)
        if not groups:
            # Flat root chains have no dotted numeric group. Only stock dispatch
            # makes registration order an execution order: even a stock method
            # stored on the instance can be bound to an entirely different chain.
            # Global or child hooks can also alter the root between probe batches;
            # preserve the existing prefix selection whenever any are installed.
            plain_chain = (type(model) is nn.Sequential
                           and type(model._modules) in (dict, OrderedDict)
                           and not any(method in vars(model) for method in
                                       ("forward", "_call_impl", "_wrapped_call_impl", "named_modules", "__iter__"))
                           and not torch_module._global_forward_pre_hooks
                           and not torch_module._global_forward_hooks
                           and not model._forward_pre_hooks and not model._forward_hooks
                           and getattr(model, "_compiled_call_impl", None) is None)
            children = list(model._modules.items()) if plain_chain else []
            if not children or any(child is None or child._modules
                                   or child._forward_pre_hooks or child._forward_hooks for _, child in children) \
                    or len({id(child) for _, child in children}) != len(children) \
                    or [(name, id(child)) for name, child in enumerated] != \
                    [("", id(model))] + [(name, id(child)) for name, child in children]:
                return [n for n, _ in list(model.named_modules())[1:max_blocks + 1]]
            names = [name for name, _ in children]
        else:
            prefix = max(groups, key=lambda k: (len(groups[k]), -k.count(".")))
            names = sorted(groups[prefix], key=lambda n: int(n.rsplit(".", 1)[1]))
    idx = np.unique(np.linspace(0, len(names) - 1, min(max_blocks, len(names))).round().astype(int))
    return [names[i] for i in idx]


def _r2(x: np.ndarray, y: np.ndarray, groups=None, target_transform: str = "auto") -> float:
    """Decodability of the stimulus parameter: see.decode_score, the readout every SEE/CUT measurement shares."""
    return see.decode_score(x, y, "regression", groups, target_transform)["score"]


def _validation_protocol(y: np.ndarray, groups=None, target_transform: str = "auto") -> dict:
    """Describe the scoring protocol, without implying any candidate completed it."""
    _, transform = see.target_scale(y, target_transform)
    grouped = groups is not None
    return {
        "scope": "group_held_out_cross_validation" if grouped else "row_wise_cross_validation", "n_rows": len(y),
        "target_transform": transform, "target_transform_requested": target_transform,
        "outer_cv": {"class": "GroupKFold" if grouped else "KFold", "n_splits": 5,
                     "shuffle": not grouped, "random_state": None if grouped else 0,
                     "groups": len(set(map(str, groups))) if grouped else None},
        "score": {"metric": "r2", "aggregation": "unweighted_mean_of_outer_fold_scores"},
        "readout": {"scaler": "StandardScaler", "scaler_fit_scope": "every training split (outer and inner)",
                    "regressor": "ridge (closed form, SVD)", "alphas": np.logspace(-2, 4, 13).tolist(),
                    "inner_cv": "3-fold, grouped" if grouped else "3-fold, rows", "alpha_selection_scoring": "r2"},
        "source_group_holdout": grouped, "independent_selection_confirmation": False,
        "note": ("Whole source groups are held out in every outer and inner split. " if grouped else
                 "Rows are split independently (no groups were registered on the stimulus with make_stimuli): "
                 "variants of one source can occur in both training and validation. ")
                + "The same protocol scores the native model and its random-weight control. Winning blocks and donors "
                  "are chosen on these scores, with no independent selection confirmation."
    }


def _enclosing_blocks(model, blocks: list[str], max_blocks: int) -> list[str]:
    """Nearest enclosing indexed siblings, strictly above every selected boundary."""
    if not blocks:
        return []
    ancestor = blocks[0].split(".")[:-1]
    named = dict(model.named_modules())
    while ancestor:
        member = ".".join(ancestor)
        index = ancestor.pop()
        if not index.isdecimal() or not all(b.startswith(member + ".") for b in blocks):
            continue
        parent = ".".join(ancestor)
        names = [name for name in named
                 if name.rpartition(".")[0] == parent and name.rpartition(".")[2].isdecimal()]
        if not names:
            continue
        names.sort(key=lambda name: int(name.rpartition(".")[2]))
        idx = np.unique(np.linspace(0, len(names) - 1, min(max_blocks, len(names))).round().astype(int))
        return [names[i] for i in idx]
    return []


def _probe_blocks(handle: str, stimuli: str, blocks: list[str], max_blocks: int, report: dict, batch_size: int = 16):
    """Keep a working selection; only PROBE boundary failures justify moving outward."""
    while True:
        try:
            result = see.probe(handle, stimuli, blocks, batch_size=batch_size)
        except ValueError as error:
            # PROBE validates these after the model returns. Do not reinterpret
            # model, preprocessing, pooling, scoring or control failures as a
            # reason to choose a different representation.
            origin = error.__traceback__
            while origin.tb_next is not None:
                origin = origin.tb_next
            boundary_error = origin.tb_frame.f_code is getattr(see.probe, "__code__", None) and any(re.fullmatch(
                rf"probe module {re.escape(repr(b))}, batch \[\d+:\d+\]: "
                r"(?:executed \d+ times; expected exactly once\. Probe an explicit selecting or combining boundary"
                r"|ValueError: output contains no tensor"
                r"|ValueError: output shape \([^\n]*\) does not have \d+ input rows)", str(error))
                for b in blocks)
            # PROBE raises only its first capture failure, and a call-count
            # failure can mask that same capture's inspection/reduction error.
            # Read its completed diagnostics, not the outputs again: another
            # observer could change stateful outputs or introduce arm asymmetry.
            non_boundary_errors = [
                f"{name!r}: {capture['error']}"
                for name, capture in origin.tb_frame.f_locals["cur"]["captures"].items()
                if capture.get("error") and not re.fullmatch(
                    r"ValueError: (?:output contains no tensor"
                    r"|output shape \([^\n]*\) does not have \d+ input rows)", capture["error"])
            ] if boundary_error else []
            del origin  # Do not retain the failed probe's captures during the next attempt.
            if non_boundary_errors:
                raise ValueError(f"{error}; non-boundary probe failures: "
                                 + "; ".join(non_boundary_errors)) from error
            if not boundary_error:
                raise
            report.setdefault("block_selection_attempts", []).append({"blocks": blocks, "error": str(error)})
            enclosing = _enclosing_blocks(see.MODELS[handle]["model"], blocks, max_blocks)
            if not enclosing:
                raise
            blocks = enclosing
        else:
            if "block_selection_attempts" in report:
                report["block_selection_attempts"].append({"blocks": blocks, "status": "selected"})
            return blocks, result


class _UntruncatedTokenizer:
    """A SCREEN-owned preprocessor; keep the actual encoding intact, even with sampling. Other attributes (padding
    side, pad token) are the wrapped tokenizer's."""

    _OWN = ("tokenizer", "report", "length_field")

    def __init__(self, tokenizer, report: dict, length_field: str):
        object.__setattr__(self, "tokenizer", tokenizer)
        object.__setattr__(self, "report", report)
        object.__setattr__(self, "length_field", length_field)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "tokenizer"), name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.tokenizer, name, value)

    def __call__(self, *args, **kwargs):
        kwargs.pop("max_length", None)
        kwargs["truncation"] = False
        encoded = self.tokenizer(*args, **kwargs)
        length = max((len(ids) for ids in encoded["input_ids"]), default=0)
        self.report[self.length_field] = max(self.report.get(self.length_field, 0), length)
        return encoded


class _ArrayImageProcessor:
    """Restore numeric image arrays lost in JSON transport, one probe batch at a time."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, images, **kwargs):
        images = [np.asarray(x) if isinstance(x, (list, tuple)) else x for x in images]
        return self.processor(images, **kwargs)


def _split_revision(repo: str, revisions: dict | None) -> tuple[str, str | None]:
    """'org/name@<revision>' or revisions={'org/name': '<revision>'} -> (repo, revision)."""
    if "@" in repo and not Path(repo).expanduser().exists():
        r, _, rev = repo.partition("@")
        return r, rev or None
    return repo, (revisions or {}).get(repo)


def screen(repos: list[str], stimuli: str, max_gb: float | None = None, max_blocks: int = 8,
           random_control: bool = True, trust_remote_code: bool = False, revisions: dict | None = None,
           batch_size: int = 16) -> dict:
    """Which candidates, and which of their layers, encode the parameter swept by `stimuli`? Each repo is loaded (at
    its pinned revision: 'org/name@<revision>' or revisions={repo: revision}; the resolved commit is reported), probed
    at evenly spaced blocks, and unloaded. Returns per repo: R^2 per block, the best block, and (for transformers
    models) the same for a random-weight copy and the margin. Use ranked_full_precision and each result's
    full_precision scores and winning blocks for comparisons. With random_control=True, ranking uses only completed,
    finite comparisons (best_margin); best_margin_block identifies the layer used for ranking.
    The ranked list and top-level per-result scores are rounded to three decimals for display.
    activation_files identifies each successful native/random probe archive, including when later scoring fails.
    Score maps and margins are published only after finite-value validation, keeping failure reports valid JSON.
    Scoring is see.decode_score, the readout shared with LOCALIZE and the cut checks: whole source groups are held
    out (outer folds and the inner choice of ridge strength) when the stimulus carries groups (make_stimuli groups=),
    and its target_transform is applied; validation_protocol reports exactly what was done.
    Memory: the donor is budgeted in the precision it loads in; the random-weight control is built in the donor's own
    dtype AFTER the donor is unloaded, so the two never coexist.
    Failure messages retain all loader attempts and diagnostic-file links supplied by SEE.
    Reports exceeding the tool reply limit are saved whole and returned as a file receipt.
    Candidates without a usable control remain in results and unranked with a reason. Set random_control=False
    explicitly to rank raw best_r2, for example when supplying separate standalone control specimens.
    Machines are probed at parts.<name> boundaries in execution order (reader and blocks: probed without a task, a
    machine never runs its head); automatic controls remain unsupported.
    If PROBE rejects a native boundary's call count, tensor availability or input-row count, retry the nearest
    enclosing indexed sibling group. block_selection_attempts records these failures and the selected group.
    Any captured inspection or pooling failure prevents retry, even when another boundary error is reported first.
    Working inner boundaries stay selected. Controls use the selected native blocks without further selection.
    Tokenized text is encoded without truncation in both arms. max_length and random_max_length report the
    largest emitted token lengths, including special tokens; sampling tokenizers can differ between arms.
    Model capacity errors are reported rather than avoided by shortening stimuli.
    Custom numeric image lists are converted to arrays for image processors in both arms; pixel values,
    layout and processor settings are preserved. The stored stimuli are not changed.
    Within each representation, best_block identifies its best native R^2. Use stimuli whose input kind matches the
    candidate (text/DNA strings for sequence models, sine for audio, grating for vision); mismatches are reported.
    Make the stimuli hard enough: a parameter that random networks already decode perfectly (pure tone frequency,
    for example) cannot reveal learned knowledge; the margin over the random copy is the only evidence."""
    import torch
    stimulus = see.STIMULI[stimuli]
    y = np.asarray(stimulus["params"], dtype=float)
    groups = stimulus.get("groups")
    transform = stimulus.get("target_transform", "auto")
    results = {}
    for entry in repos:
        repo, revision = _split_revision(entry, revisions)
        rec = {"random_control": {"status": "not_run" if random_control else "not_requested"}}
        h = rand_h = None
        loaded = model = rand = tokenizer = None
        try:
            n = _params(repo) if not Path(repo).expanduser().exists() else None
            gb, budget = weight_gb(n), (max_gb if max_gb is not None else memory_budget_gb())
            if gb is not None and gb > budget:
                rec["skipped"] = (f"{n / 1e6:.0f}M parameters need about {gb:.1f} GB loaded; {budget:.1f} GB is "
                                  "available for a donor now (load it lazily and cut only the layers you need with "
                                  "extract_span / extract_part)")
                if random_control:
                    rec["random_control"]["reason"] = rec["skipped"]
                results[entry] = rec
                continue
            info = see.load_model(repo, trust_remote_code=trust_remote_code, revision=revision, lazy=False)
            h = info["handle"]
            rec["revision"] = info.get("revision")
            loaded = see.MODELS[h]
            model = loaded["model"]
            blocks = _blocks(model, max_blocks)
            tokenizer = loaded.get("tokenizer")
            full_text = (stimulus["input_kind"] == "text" and loaded.get("kind") != "machine"
                         and tokenizer is not None)
            if full_text:
                # Only this newly loaded handle is adapted. A separate counting pass
                # cannot bound a subsequent encoding from a stochastic tokenizer.
                loaded["tokenizer"] = _UntruncatedTokenizer(tokenizer, rec, "max_length")
            if stimulus["input_kind"] == "array" and loaded.get("processor") is not None:
                from transformers.image_processing_utils import BaseImageProcessor
                if isinstance(loaded["processor"], BaseImageProcessor):
                    # Adapt only this SCREEN-owned handle. Multimodal processors
                    # may take text first; their positional input is not an image contract.
                    loaded["processor"] = _ArrayImageProcessor(loaded["processor"])
            blocks, native_probe = _probe_blocks(h, stimuli, blocks, max_blocks, rec, batch_size)
            rec["activation_files"] = {"native": native_probe["file"]}
            with np.load(rec["activation_files"]["native"]) as acts:
                scores = {b: _r2(acts[b.replace(".", "__")], y, groups, transform) for b in blocks}
            # Do not publish NaN/Infinity even when the candidate is unranked:
            # they would make both inline and saved failure reports invalid JSON.
            if not scores or not all(np.isfinite(v) for v in scores.values()):
                raise ValueError("native screen did not produce finite R^2 scores for every block")
            precise = rec["full_precision"] = {"blocks": scores}
            rec["blocks"] = {b: round(v, 3) for b, v in scores.items()}
            precise["best_block"] = max(scores, key=scores.get)
            precise["best_r2"] = scores[precise["best_block"]]
            # Display summaries are rounded; every comparison below uses the unrounded scores in full_precision.
            rec["best_block"] = max(rec["blocks"], key=rec["blocks"].get)
            rec["best_r2"] = rec["blocks"][rec["best_block"]]
            if random_control:
                if not hasattr(model, "config"):
                    rec["random_control"] = {
                        "status": "unsupported",
                        "reason": "model has no config for automatic random-weight construction; "
                                  "use random_control=False for raw scores with separate control specimens"}
                else:
                    rec["random_control"] = {"status": "failed"}
                    cls, config = type(model), model.config
                    dtype = next(model.parameters()).dtype
                    control_rec = {k: v for k, v in loaded.items() if k != "model"}
                    # the donor goes before the control is built: the two never take memory together
                    see.MODELS.pop(h, None)
                    loaded = model = None
                    import gc
                    gc.collect()
                    torch.manual_seed(0)
                    with fr.default_dtype(dtype):
                        rand = cls(config).eval()
                    rec["random_control"]["dtype"] = str(next(rand.parameters()).dtype).replace("torch.", "")
                    rand_h = h + "_rand"
                    see.MODELS[rand_h] = {**control_rec, "model": rand}
                    if full_text:
                        see.MODELS[rand_h]["tokenizer"] = _UntruncatedTokenizer(tokenizer, rec, "random_max_length")
                    rec["activation_files"]["random"] = see.probe(rand_h, stimuli, blocks,
                                                                  batch_size=batch_size)["file"]
                    with np.load(rec["activation_files"]["random"]) as racts:
                        random_scores = {b: _r2(racts[b.replace(".", "__")], y, groups, transform) for b in blocks}
                    if not all(np.isfinite(v) for v in random_scores.values()):
                        raise ValueError("random control did not produce finite R^2 scores for every block")
                    precise["random_blocks"] = random_scores
                    rec["random_blocks"] = {b: round(v, 3) for b, v in random_scores.items()}
                    margins = {b: scores[b] - random_scores[b] for b in blocks}
                    if not all(np.isfinite(v) for v in margins.values()):
                        raise ValueError("native-minus-random margins are not finite")
                    precise["margins"] = margins
                    precise["margin_at_best"] = precise["margins"][precise["best_block"]]
                    precise["best_margin_block"] = max(precise["margins"], key=precise["margins"].get)
                    precise["best_margin"] = precise["margins"][precise["best_margin_block"]]
                    margins = {b: round(rec["blocks"][b] - rec["random_blocks"][b], 3) for b in blocks}
                    if not all(np.isfinite(v) for v in margins.values()):
                        raise ValueError("native-minus-random margins are not finite")
                    rec["margin_at_best"] = margins[rec["best_block"]]
                    rec["best_margin_block"] = max(margins, key=margins.get)
                    rec["best_margin"] = margins[rec["best_margin_block"]]
                    rec["random_control"]["status"] = "complete"
        except Exception as e:
            # Clipping can hide a later loader cause or SEE's full-diagnostic link.
            # The report-size check below preserves long errors in a saved report.
            rec["error"] = f"{type(e).__name__}: {str(e)}"
            if random_control:
                rec["random_control"]["reason"] = rec["error"]
        finally:
            for k in (h, rand_h):
                if k is not None:
                    see.MODELS.pop(k, None)
            # Registry removal alone leaves these locals holding the completed
            # donor and control while the next candidate is loaded.
            loaded = model = rand = tokenizer = None
        results[entry] = rec
    metric = "best_margin" if random_control else "best_r2"
    eligible = [r for r, rec in results.items() if metric in rec and "error" not in rec
                and (not random_control or rec["random_control"]["status"] == "complete")]
    # Start from repository order so exact numerical ties remain stable in both lists.
    ranked = sorted(eligible, key=lambda r: -results[r][metric])
    ranked_full_precision = sorted(eligible, key=lambda r: -results[r]["full_precision"][metric])
    unranked = {r: rec.get("error") or rec.get("skipped") or rec["random_control"].get("reason")
                for r, rec in results.items() if r not in ranked}
    response = {"stimuli": stimuli, "validation_protocol": _validation_protocol(y, groups, transform),
                "ranking_metric": metric, "ranking_field": "ranked_full_precision",
                "ranking_note": "Use ranked_full_precision and results[repo].full_precision for comparisons. "
                                "ranked and top-level per-result scores are rounded to three decimals for display. "
                                "Numerical ordering does not establish statistical significance.",
                "ranked_full_precision": ranked_full_precision, "ranked": ranked, "unranked": unranked,
                "results": results}
    if see._response_length(response) > see._RESPONSE_CHARS:
        import json
        import uuid
        path = see._out_dir() / f"screen_{uuid.uuid4().hex}.json"
        path.write_text(json.dumps(response, indent=2))
        response = {"file": str(path), "stimuli": stimuli, "ranking_metric": metric,
                    "ranking_field": "ranked_full_precision", "note": "Full SCREEN report saved. "
                    + ("Whole source groups held out. " if groups is not None else "Row-wise CV (no groups). ")
                    + "Read file for validation protocol, full-precision scores, rankings, activation paths and any "
                      "failures."}
    see._check_response(response, "screen fewer repositories or blocks")
    return response
