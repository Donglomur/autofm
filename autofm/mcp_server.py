"""autoFM tool server: the scientist's instruments, exposed to Codex over MCP (stdio).

Launched by the loop for each scientist session (inside the read-deny sandbox); models loaded with load_model stay in
memory for that session.

Paths: every path argument goes through autofm.paths.confine. Tools WRITE only inside the session's workspace
($AUTOFM_WS) and READ only the workspace, the model caches, the repo's code, the domain's TRAIN files and, read-only,
this lab's artifacts and library (runs/<domain>/artifacts, runs/<domain>/library). Nothing under ~/.autofm, ever.
Output names (extract, save_model, fit_interface) are bare names, never paths. FIND tools take hub ids only.
Code a tool must run (machine parts, recipes, property files) runs in a separate guarded process (solve, diagnose).
Replies: errors of any kind (SystemExit included) come back as {"error": ...}; a reply longer than the transport
limit is saved under <workspace>/.tools/replies/ and a receipt with its file is returned instead of cut JSON.
The assay is brokered: this server writes a request the running LAB's broker serves (the judge's labels never enter
this process); domain tools need a lab session (AUTOFM_DOMAIN naming an onboarded domain).
"""
from __future__ import annotations

import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import library as _library
from . import paths
from . import solve as _solve
from .tools import weights as _weights
from .tools import connect, cut, extract as _extract, find, see, survey as _survey, wsp

LIMIT = 60000

server = MCPServer(name="autofm", instructions=(
    "Instruments for model surgery. FIND searches the world's models and inspects them before download (hub ids). "
    "SEE loads any model, maps its modules, and measures what parts compute (probe, tuning, ablation), down to single "
    "attention heads (head_probe, run_piece, activation_patch). CUT localizes the neurons and neuron communities "
    "behind a computation (each confirmed causally against random groups) and extracts exactly them as a standalone "
    "part with a parity check; extract_heads / extract_span cut heads or a mid-model span. CONNECT fits closed-form "
    "maps between representation spaces, judged against shuffled-pair controls. WSP reads, writes and edits weights "
    "directly. Paths: tools write only in your workspace and read the workspace, model caches, the repo's code, the "
    "domain's TRAIN files and this lab's artifacts and library; never ~/.autofm. Large arrays and over-long replies "
    "are written to files under the workspace's .tools/ folder; replies stay compact."))


# ------------------------------------------------------------------------------------------------- helpers
def _receipt(name: str, out, text: str) -> str:
    """Save an over-long reply in the workspace and return a compact receipt that points to it."""
    root = paths.workspace() or Path.cwd()
    d = root / ".tools" / "replies"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{re.sub(r'[^A-Za-z0-9_]', '_', name)}_{uuid.uuid4().hex[:8]}.json"
    f.write_text(text)
    shape = ({k: (f"{type(v).__name__}[{len(v)}]" if hasattr(v, "__len__") and not isinstance(v, str)
                  else type(v).__name__) for k, v in list(out.items())[:50]} if isinstance(out, dict)
             else f"{type(out).__name__}[{len(out)}]" if hasattr(out, "__len__") else type(out).__name__)
    return json.dumps({"reply_too_long": True, "chars": len(text), "file": str(f),
                       "read_it": "the full reply is in this file (JSON)", "shape": shape, "head": text[:20000]})


def _safe(fn, *a, **k) -> str:
    """Run a tool and serialize its reply. Every failure, SystemExit from a domain adapter included, becomes
    {"error"} (the server must survive it); only a KeyboardInterrupt propagates."""
    try:
        out = fn(*a, **k)
        text = json.dumps(out, default=str)
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}", "where": traceback.format_exc()[-1500:]})
    if len(text) <= LIMIT:
        return text
    try:
        return _receipt(getattr(fn, "__qualname__", "reply").split(".")[0], out, text)
    except BaseException as e:
        return json.dumps({"error": f"reply of {len(text)} chars could not be saved: {type(e).__name__}: {e}"})


def _domain() -> str:
    """The session's lab domain. Engineer and auditor sessions have none: domain tools then fail with a clear
    error instead of killing the server."""
    from .tasks import names
    d = os.environ.get("AUTOFM_DOMAIN", "")
    known = names()
    if d not in known:
        raise ValueError(f"this tool needs a lab session: AUTOFM_DOMAIN={d!r} names no onboarded domain {known}")
    return d


def _lab_reads() -> list[Path]:
    """Read-only lab places a tool may read besides the workspace: this lab's artifacts and library."""
    from .tasks import RUNS, names
    d = os.environ.get("AUTOFM_DOMAIN", "")
    return [RUNS / d / "artifacts", RUNS / d / "library"] if d in names() else []


_PATH_SUFFIX = (".npy", ".npz", ".json", ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".py", ".csv", ".txt",
                ".tsv", ".parquet", ".pkl", ".pickle", ".h5", ".jsonl")


def _exists_local(s: str) -> bool:
    """Whether s names an existing file or folder: absolute, or relative to the workspace (as confine reads it)."""
    p = Path(os.path.expanduser(s))
    if p.is_absolute():
        return p.exists()
    ws = paths.workspace()
    return bool(ws is not None and (ws / p).exists())


def _looks_like_path(s: str) -> bool:
    return s.startswith(("/", "~", ".")) or s.lower().endswith(_PATH_SUFFIX) or (bool(s) and _exists_local(s))


def _read(p) -> str:
    return str(paths.confine(p, "read", _lab_reads()))


def _write(p) -> str:
    return str(paths.confine(p, "write"))


def _inputs(v):
    """A stimuli id, 'task:<name>[:n]', a list of raw inputs, or a file path (confined)."""
    if isinstance(v, str) and not v.startswith("task:") and _looks_like_path(v):
        return _read(v)
    return v


def _array_spec(spec):
    """'file.npz::key' / 'file.npy' / a pair manifest 'pairs.json' (each file it names is confined too)."""
    if spec is None or (isinstance(spec, str) and spec == ""):
        return spec
    if not isinstance(spec, str):
        return spec
    filename, sep, key = spec.partition("::")
    real = _read(filename)
    if real.endswith(".json"):
        man = json.loads(Path(real).read_text())
        if isinstance(man, dict):
            for field in ("source", "target", "groups", "strata", "train_indices", "test_indices"):
                v = man.get(field)
                if isinstance(v, str):
                    f = v.partition("::")[0]
                    _read(f if os.path.isabs(f) else str(Path(real).parent / f))
    return real + (sep + key if sep else "")


def _repo(r: str) -> str:
    """A model source: a local folder/file (confined, whole tree checked) or a hub id."""
    s = str(r or "")
    if _looks_like_path(s):
        return str(paths.confine_tree(s, "read", _lab_reads()))
    return find.hub_id(s)


# ------------------------------------------------------------------------------------------------- FIND
@server.tool()
def search_models(query: str, pipeline_tag: str = "", library: str = "", limit: int = 20) -> str:
    """FIND. Search public model hubs (Hugging Face) by free text, optionally filtered by task tag (e.g.
    'audio-classification', 'image-classification', 'feature-extraction', 'fill-mask') or library. Hubs index tasks
    and keywords, not internal computations: search several phrasings, then confirm with SEE tools."""
    return _safe(find.search_models, query, pipeline_tag or None, library or None, limit)


@server.tool()
def model_card(repo_id: str, max_chars: int = 6000, revision: str = "") -> str:
    """FIND. Read a HUB model's card ('org/name'): training data, objective, architecture notes, license, intended
    inputs. Hub ids only (fetched from the hub); local files are never read."""
    return _safe(find.model_card, repo_id, max_chars, revision or None)


@server.tool()
def model_structure(repo_id: str, revision: str = "", depth: int = 3) -> str:
    """FIND. A hub model's architecture WITHOUT downloading weights: config, parameter count, tensors grouped by
    module path (repeated layers collapsed as '#'), and repo files with sizes."""
    return _safe(find.model_structure, repo_id, revision or None, depth)


@server.tool()
def download_model(repo_id: str, revision: str = "", allow_patterns: list[str] | None = None, max_gb: float = 20.0) -> str:
    """FIND. Download a hub model snapshot to the local cache (refuses above max_gb). Returns the local path and the
    exact revision, which you should record as provenance."""
    return _safe(find.download_model, repo_id, revision or None, allow_patterns, max_gb)


# ------------------------------------------------------------------------------------------------- SEE
@server.tool()
def load_model(source: str, trust_remote_code: bool = False, model_class: str = "auto") -> str:
    """SEE. Load a model (hub id, or a folder / .pt/.pth/.ckpt file in your workspace, the model cache, or this lab's
    artifacts and library, e.g. a machine folder) into this session. Returns a handle, its class, parameter count,
    tokenizer/processor availability and top-level children."""
    return _safe(lambda: see.load_model(_repo(source), trust_remote_code, model_class))


@server.tool()
def list_modules(handle: str, pattern: str = "", max_depth: int = 0, limit: int = 200) -> str:
    """SEE. Named modules of a loaded model with type, parameter count and weight shape. Filter by regex and/or
    nesting depth (0 = any)."""
    return _safe(see.list_modules, handle, pattern or None, max_depth or None, limit)


@server.tool()
def make_stimuli(kind: str, values: list[float] | None = None, n_per_value: int = 8, length: int = 200,
                 alphabet: str = "", motif: str = "", sample_rate: int = 16000, seconds: float = 1.0,
                 size: int = 224, items: list | None = None, seed: int = 0) -> str:
    """SEE. Build a stimulus family that sweeps one parameter: 'periodic_sequence' (values=periods),
    'motif_spacing' (values=distances), 'random_sequence', 'sine' (values=Hz), 'grating' (values=cycles/image),
    or 'custom' (items + values). Sequence kinds need `alphabet` (your domain's symbols) and, for periodic/spacing,
    `motif`. Returns a stimuli id for probe/tuning/ablate."""
    return _safe(see.make_stimuli, kind, n_per_value, values, length, alphabet, sample_rate, seconds, size, motif,
                 items, seed)


@server.tool()
def probe(handle: str, inputs: str | list, modules: list[str], reduce: str = "mean", batch_size: int = 16,
          max_length: int = 512) -> str:
    """SEE. Record activations of named modules for inputs (a stimuli id, a list of strings, or a .npy/.npz path in
    your workspace), reduced over positions/time. Saves arrays to a file; returns shapes and highest-variance units."""
    return _safe(lambda: see.probe(handle, _inputs(inputs), modules, reduce, batch_size, max_length))


@server.tool()
def tuning(handle: str, stimuli: str, module: str, top_k: int = 20, reduce: str = "mean") -> str:
    """SEE. Which units of a module are tuned to the stimulus parameter, their preferred values and selectivity.
    The first tool to reach for when asking 'does this part compute X?'."""
    return _safe(see.tuning, handle, stimuli, module, top_k, reduce)


@server.tool()
def ablate(handle: str, module: str, units: list[int] | str, inputs: str | list, mode: str = "zero") -> str:
    """SEE. Causal test: silence units of a module ('all' or a list of unit indices) by zeroing or mean-replacing,
    and measure how much the model's output changes on the inputs."""
    return _safe(lambda: see.ablate(handle, module, units, _inputs(inputs), mode))


@server.tool()
def head_probe(handle: str, layer: int, heads: list[int] | None = None, stimuli: str = "") -> str:
    """SEE, head level. Each attention head's own output (its z before the output projection) and its attention
    pattern at `layer` on a stimulus family, per head: how well the stimulus parameter reads out of each head, and
    where it attends. heads: the heads to measure (default all)."""
    def run():
        a = (handle, int(layer), heads, _inputs(stimuli))       # paths are confined before the tool is looked up
        return see.head_probe(*a)
    return _safe(run)


@server.tool()
def run_piece(handle: str, start: str, end: str, inputs: str | list, inject: str = "", heads: list[str] | None = None,
              capture: list[str] | None = None) -> str:
    """SEE, run ONLY a piece of a loaded donor: from module `start` through module `end`, on inputs (the donor runs
    natively up to `start`), or on a stream you inject (inject: a .npy file of hidden states in the donor's residual
    space, e.g. a junction's output: mid-model mode). heads: restrict attention to these heads ("layer.index");
    capture: what to return ('out', 'attn', 'per_head', 'per_position'; default ['out']), saved to files. The way to
    confirm a weight-found head or circuit on a handful of real inputs."""
    def run():
        a = (handle, start, end, _inputs(inputs), _read(inject) if inject else "", heads,
             list(capture) if capture else ["out"])
        return see.run_piece(*a)
    return _safe(run)


@server.tool()
def activation_patch(handle: str, module: str, source_inputs: str | list, target_inputs: str | list,
                     heads: list[int] | None = None) -> str:
    """SEE, causal. Patch the output of `module` (or only the given heads of an attention module) from runs on
    source_inputs into runs on target_inputs, and measure how the model's output moves toward the source's: which
    piece carries the difference between two inputs."""
    def run():
        a = (handle, module, _inputs(source_inputs), _inputs(target_inputs), heads)
        return see.activation_patch(*a)
    return _safe(run)


# ------------------------------------------------------------------------------------------------- CUT
@server.tool()
def localize(handle: str, module: str, inputs: str | list, contrast_inputs: str | list | None = None, top_k: int = 32,
             confirm_inputs: str | list | None = None, readout: str = "") -> str:
    """CUT/neurons. Which units of a module carry a computation? With contrast_inputs (e.g. sequences with vs without
    a motif): Cohen's d per unit. Without: inputs must be a stimuli id and the score is eta^2 against its parameter.
    The top units are then silenced together and compared with size-matched random groups: 'confirmed' only if
    they matter more than chance. Give `readout` (a downstream module) to measure what matters: how much the
    stimulus parameter can still be decoded there once the units are silenced."""
    return _safe(lambda: cut.localize(handle, module, _inputs(inputs), _inputs(contrast_inputs), top_k, 5, "mean",
                                      _inputs(confirm_inputs), readout))


@server.tool()
def communities(handle: str, module: str, inputs: str | list, units: list[int] | None = None,
                n_communities: int = 0) -> str:
    """CUT/communities. Groups of neurons that work together in a module: proposed by co-activation (spectral
    clustering), then each tested by joint ablation vs size-matched random groups, with split-half stability."""
    return _safe(lambda: cut.communities(handle, module, _inputs(inputs), units, n_communities))


@server.tool()
def extract(handle: str, module: str, units: list[int] | None = None, start_module: str = "",
            inputs: str | list | None = None, name: str = "") -> str:
    """CUT/extract. Cut a standalone part: one layer sliced to `units`, or the contiguous segment start_module..module
    ending in that slice. With inputs, verifies the part reproduces the donor (parity error). name: a bare file name
    (no folders). Returns a file in your workspace's .tools/; to put it in a machine, save its tensors to
    parts/<name>.safetensors and write parts/<name>.py that rebuilds the module from them."""
    return _safe(lambda: cut.extract(handle, module, units, start_module, _inputs(inputs),
                                     paths.safe_name(name, "extract name")))


@server.tool()
def localize_subspace(handle: str, module: str, stimuli: str, readout: str, k: int = 4) -> str:
    """CUT/subspace. Functional modules need not follow neuron axes: find the k-dimensional subspace of a module that
    carries the stimulus parameter, remove it by projection, and compare the downstream decodability drop with
    removing random subspaces. Saves the directions (k x units) for CONNECT/WSP."""
    return _safe(cut.localize_subspace, handle, module, stimuli, readout, k)


@server.tool()
def extract_part(handle: str, module: str, out_dir: str, units: list[int] | None = None, directions: str = "",
                 probe_inputs: str | list | None = None, max_length: int = 1000) -> str:
    """EXTRACT (exact). Cut a Hugging Face model at `module` into a fragment folder `out_dir` in your workspace: the
    donor runs natively and stops at the cut (so outputs are exactly the donor's), keeping only the weights actually
    used. units: keep these units; directions: .npy (k x d) to project onto. probe_inputs: verify parity against the
    donor. The fragment's Fragment(weights).forward(raw_batch) -> (activations, mask); wrap it in a merge block with
    connectors."""
    return _safe(lambda: _extract.extract_part(handle, module, _write(out_dir), units,
                                               _read(directions) if directions else "", _inputs(probe_inputs),
                                               max_length))


@server.tool()
def extract_heads(handle: str, layer: int, heads: list[int], out_dir: str, include_norm: bool = True,
                  include_mlp: bool = False, revision: str = "") -> str:
    """EXTRACT, head level. Cut only the given attention heads of `layer` (their W_Q/W_K/W_V rows, biases and the
    matching W_O columns; with include_norm the pre-attention norm; with include_mlp the layer's MLP) into a fragment
    folder `out_dir` in your workspace. The fragment reads raw input through the donor's prefix (prefix mode) or a
    stream in the donor's residual space (mid-model mode: forward(s, ctx)); its folder holds a parity report against
    the donor's own computation and the tensor_map that proves every weight comes from the donor (revision pinned)."""
    def run():
        a = (handle, int(layer), list(heads), _write(out_dir), include_norm, include_mlp, revision or None)
        return _extract.extract_heads(*a)
    return _safe(run)


@server.tool()
def extract_span(handle: str, start: str, end: str, out_dir: str, probe_inputs: str | list | None = None,
                 revision: str = "") -> str:
    """EXTRACT, mid-model. Cut the contiguous span of modules start..end of a donor into a fragment folder `out_dir` in
    your workspace, with the call signature the span needs (masks, positions, rotary or ALiBi state). It takes raw
    input through the donor's prefix or a stream in the donor's residual space (mid-model mode); probe_inputs checks
    parity against the donor; the folder records the tensor_map that proves every weight comes from the donor."""
    def run():
        a = (handle, start, end, _write(out_dir), _inputs(probe_inputs), revision or None)
        return _extract.extract_span(*a)
    return _safe(run)


# ------------------------------------------------------------------------------------------------- CONNECT / WSP
@server.tool()
def fit_interface(source: str, target: str, method: str = "procrustes", alpha: float = 1.0, name: str = "") -> str:
    """CONNECT. Fit a map from source activations to target activations (paired rows), e.g. probe files
    'path.npz::module__name'. method: 'procrustes' (rotation + scale, any widths), 'ridge', 'relative'
    (anchor-similarity coordinates), or 'relative_native' (relative coordinates plus a ridge decoder back to native
    target states; an approximate reconstruction, not foldable into weights). Grouped holdouts (whole identities kept
    on one side) through a pair manifest: source='<pairs.json>', target='' -- paired_activations writes one, with
    optional groups and strata arrays. Judged on held-out pairs vs a shuffled-pair control: trust it only if credible."""
    return _safe(lambda: connect.fit_interface(_array_spec(source), _array_spec(target), method, alpha, 0.25, 64, 0,
                                               paths.safe_name(name, "interface name")))


@server.tool()
def paired_activations(handle_a: str, module_a: str, stimuli_a: str, handle_b: str, module_b: str, stimuli_b: str,
                       per_value: str = "mean") -> str:
    """CONNECT/cross-field. Pair two models' responses through a shared abstract variable rendered in each field
    (make_stimuli with matching values), ready for fit_interface (it also writes a pair manifest with the values as
    groups). The principled way to connect parts across fields."""
    return _safe(connect.paired_activations, handle_a, module_a, stimuli_a, handle_b, module_b, stimuli_b, per_value)


@server.tool()
def get_weights(handle: str, name: str, rows: str | list | None = None, cols: str | list | None = None,
                save: bool = False) -> str:
    """WSP/read. Read a weight tensor or slice ('a:b' or index lists): shape, statistics, optionally a .npy file."""
    return _safe(wsp.get_weights, handle, name, rows, cols, save)


@server.tool()
def set_weights(handle: str, name: str, values: str, rows: str | list | None = None, cols: str | list | None = None,
                mode: str = "replace") -> str:
    """WSP/write. Write a .npy array (in your workspace) into a weight slice (replace or add). Every write is
    journaled."""
    return _safe(lambda: wsp.set_weights(handle, name, _read(values), rows, cols, mode))


@server.tool()
def edit_linear(handle: str, module: str, keys: str, values: str, protect: str = "", method: str = "alphaedit",
                lam: float = 0.01) -> str:
    """WSP/edit. Make a Linear layer map key vectors to value vectors (.npy files) in closed form (MEMIT-style),
    optionally keeping the outputs for protected inputs exactly unchanged (AlphaEdit null-space). Reports residuals."""
    return _safe(lambda: wsp.edit_linear(handle, module, _read(keys), _read(values), _read(protect) if protect else "",
                                         method, lam))


@server.tool()
def fold(handle: str, module: str, interface: str, side: str = "input") -> str:
    """WSP/fold. Bake a fitted connector (an interface .npz from fit_interface) into a neighbouring Linear layer
    exactly, so the part reads the source space directly (side='input') or writes into the target space
    (side='output'). Verifies equivalence."""
    return _safe(lambda: wsp.fold(handle, module, _read(interface), side))


@server.tool()
def save_model(handle: str, name: str = "") -> str:
    """WSP. Save the edited model or part to a file in your workspace's .tools/ (name: a bare file name), with the
    journal of weight edits, to turn into a machine part (safetensors + Part code)."""
    return _safe(lambda: wsp.save_model(handle, paths.safe_name(name, "save name")))


# ------------------------------------------------------------------------------------------------- ASSAY (brokered)
def _assay(machine_dir: str, note: str, fake_parts, reference: str, poll_s: float = 2.0,
           timeout_s: float = 3 * 3600, stale_s: float = 60.0) -> dict:
    from .tasks import RUNS
    domain = _domain()
    ws = paths.workspace()
    if ws is None:
        raise ValueError("assay needs a session workspace (AUTOFM_WS)")
    md = paths.confine_tree(machine_dir, "read", allow_symlinks=False)
    if not (md == ws or ws in md.parents) or not (md / "blueprint.json").is_file():
        raise ValueError(f"assay takes a machine folder inside your workspace ({ws})")
    ref = str(paths.confine_tree(reference, "read", _lab_reads())) if reference else ""
    broker = RUNS / domain / "broker"
    hb = broker / "heartbeat"

    def age() -> float:
        return time.time() - hb.stat().st_mtime if hb.exists() else float("inf")
    if age() > stale_s:
        return {"error": "assay needs the running lab: its broker serves assays (no heartbeat in the last "
                         f"{int(stale_s)} s at {hb})"}
    rid = f"q_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    req = {"id": rid, "machine_dir": str(md), "note": str(note)[:2000], "fake_parts": list(fake_parts or []) or None,
           "reference": ref, "t": time.time()}
    (broker / "requests").mkdir(parents=True, exist_ok=True)
    (broker / "results").mkdir(parents=True, exist_ok=True)
    tmp = broker / "requests" / f".{rid}.json.tmp"
    tmp.write_text(json.dumps(req))
    os.replace(tmp, broker / "requests" / f"{rid}.json")
    res = broker / "results" / f"{rid}.json"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if res.exists():
            try:
                return json.loads(res.read_text())
            except json.JSONDecodeError:            # being written: read it at the next poll
                pass
        if age() > stale_s:
            return {"error": f"the lab stopped serving assays (heartbeat {age():.0f} s old) while request {rid} "
                             "waited; rerun it when the lab is running", "request": rid}
        time.sleep(poll_s)
    return {"error": f"no result for assay request {rid} after {timeout_s / 3600:.1f} h", "request": rid}


@server.tool()
def assay(machine_dir: str, note: str = "", fake_parts: list[str] | None = None, reference: str = "") -> str:
    """DISSECT. The fast assay (minutes), served by the running lab: a candidate machine folder in your workspace on
    a few tasks from each family against (a) the same machine with its new or changed KNOWLEDGE tensors replaced by
    random fakes (recipe outputs are re-derived in every arm) and (b) the current champion, on the bench rows you
    never see. Answers: does this part carry knowledge (vs_fake), and does it add to the machine (vs_champion)? A
    move that changes only recipe outputs (e.g. a re-solved head) carries no new knowledge: it is decided on gain,
    breadth and harm. Build the candidate as a copy of the champion with your part added/inserted/replaced, or as a
    machine whose output is the part alone. Every assay is logged by the harness. Evidence for a move, not a verdict:
    only the judge promotes. fake_parts names exactly which parts to fake (e.g. only a cross-field part). Every
    borrowed or edited part you add or change must declare "in_domain": true/false in the blueprint first.
    reference: compare against this machine folder instead of the champion. Replies hold aggregate scores only. Up
    to 3 hours; it needs the lab running (its broker)."""
    return _safe(_assay, machine_dir, note, fake_parts, reference)


# ------------------------------------------------------------------------------------------------- DIAGNOSE / FALSIFY
@server.tool()
def diagnose(machine_dir: str, tasks: list[str] | None = None, rows: int = 800, margin: float = 0.03,
             properties_file: str = "", donors: list[dict] | None = None) -> str:
    """DIAGNOSE why a machine fails, before deciding what it needs, on TRAINING rows only (cross-validated, the
    benchmark's metric, paired bootstrap SEs): how well each task reads out after the reader and every block (mean
    and position-aware), whether only a nonlinear combination reads it, the task's CEILING (the adapter's reference
    recomputed on the same training rows, and each donor you name: donors=[{"repo", "module", "revision"}] -> "readable
    in donor X at module m"), and where errors concentrate (the machine's own input groups; with properties_file, a
    .py in your workspace defining properties(inputs) -> {name: [value per input]}, by named properties). Each task's
    gap: lost (the stream has it, the head does not read it: adapt), unused (only a nonlinear combination reads it:
    combine), needs_information (the head reads what the stream holds and the task is WEAK -- below its ceiling, or
    below the median when nothing bounds it: borrow new knowledge via the reasoning chain), served (strong). A
    difference counts at 2 SE and at least `margin`. The champion's diagnosis is already in your view."""
    from .tools import diagnose as _diag
    return _safe(lambda: _diag.diagnose(_domain(), machine_dir, tasks, rows, margin, properties_file or None, donors))


@server.tool()
def record_test(hypothesis_id: str, implication: str, p_support: float, p_against: float | None = None,
                script: str = "", n_rows: int = 0) -> str:
    """FALSIFY a hypothesis through one of its implications. Write a script (in your workspace) that tests the
    implication on TRAINING rows and computes a p-value for the predicted direction (p_support) and, where
    meaningful, for the opposite direction (p_against); then record it here with the script's path. p-values become
    e-values that multiply across tests (valid at any stopping time): support evidence >= 10 means supported at level
    0.1, refuting evidence >= 10 means the opposite holds -- refute the hypothesis. Design each test so it could come
    out against you. Returns the hypothesis's standing; the board in your view shows every hypothesis's."""
    from . import falsify as _falsify

    def run():
        ws = paths.workspace()
        sp = paths.confine(script, "read") if script else None
        if sp is None or ws is None or ws not in sp.parents:
            raise ValueError("give the path of the script in your workspace that computed the p-values")
        return _falsify.record_test(_domain(), hypothesis_id, implication, p_support, p_against, str(sp), n_rows, str(ws))
    return _safe(run)


# ------------------------------------------------------------------------------------------------- LOCALIZE BY MATH
@server.tool()
def weight_circuits(repo: str, top: int = 15, max_gap: int = 4, revision: str = "", stack: str = "",
                    max_gb: float = 0.0, fold: str = "none") -> str:
    """LOCALIZE BY MATH, without running the model: read a transformer's attention weights (only the matrices are
    read, layer by layer, within a memory budget max_gb; default half the free memory) and compute each head's
    signature -- copying (writes back what it reads), content matching (attends to similar content; for rotary models
    also at its best relative offset), first-layer positional preference (learned absolute positions only; both
    directions for encoders), QK-norm flagged -- and how heads compose (a later head's keys or values reading an
    earlier head's output: multi-step circuits). fold: "none" (default; raw weights: on GPT-2 small the documented
    previous-token -> induction circuit ranks 3-28 of 5,472 pairs) or "gain" (the pre-attention norm gains folded in;
    there the same circuit ranks 45-78). Interleaved fused QKV layouts (GPT-NeoX,
    BLOOM, Falcon, CodeGen) are read per architecture. stack: which attention stack of a multi-tower or
    encoder-decoder model (the reply lists them). Weight-found candidates are hypotheses: confirm on a handful of real
    inputs with run_piece. The full per-head table is saved in your workspace."""
    def run():
        src = _repo(repo)
        ws = paths.workspace() or Path.cwd()
        save = str(ws / ".tools" / "weights" / (re.sub(r"[^A-Za-z0-9_.-]", "_", repo + (f"_{stack}" if stack else ""))
                                                 + ".json"))
        return _weights.analyze(src, revision or None, top, 25, max_gap, save, stack=stack or None,
                                max_gb=max_gb or None, fold=fold)
    return _safe(run)


@server.tool()
def explain_head(repo: str, head: str, k: int = 12, revision: str = "", stack: str = "") -> str:
    """Name what one attention head ("layer.index") reads and writes: its strongest OV directions, read through the
    input side the head actually sees (the embedding for layer 0; the embedding plus the first MLP for later layers,
    through the head's own pre-attention norm) and written through the OUTPUT side (the unembedding with its final
    norm and transform when the model has one; the reply says which spaces were used). The model is never run; its
    tokenizer is read without remote code."""
    return _safe(lambda: _weights.explain_head(_repo(repo), head, k, revision or None, stack=stack or None))


@server.tool()
def relation_heads(repo: str, pairs: list[list[str]], top: int = 10, k: int = 10, revision: str = "", stack: str = "",
                   null_sets: int = 200) -> str:
    """TEST A FUNCTION ON THE WEIGHTS: give example pairs [a, b] of what the function does ("a maps to b": a word and
    its successor, a DNA word and its reverse complement, ...), each a single token of the model's vocabulary. Every
    head is scored on whether its OV circuit maps a onto b (b above a itself, b in the top k), reading a as the head
    sees it and scoring through the output side (unembedding). Controls: a per-head permutation p-value (random
    derangements of the pairs) and the null distribution of the BEST head's score over `null_sets` random pairings of
    the same tokens: heads below the null's 95th percentile are flagged indistinguishable from random pairs. Checked on
    GPT-2 small: the successor head 9.1 ranks first. The model is never run; confirm the top heads with run_piece."""
    return _safe(lambda: _weights.relation_heads(_repo(repo), pairs, top, k, revision or None, stack=stack or None,
                                                 null_sets=null_sets))


@server.tool()
def mlp_neurons(repo: str, layer: int, top: int = 10, revision: str = "", stack: str = "", expert: int = -1) -> str:
    """Read one MLP layer's neurons from its weights: whether each amplifies what it detects, suppresses it, or writes
    something new (input/output cosine), the layer's output rank, and which tokens the strongest neurons read and
    write. Gated MLPs (separate or fused gate/up halves) report the gate and the linear half; mixture-of-experts layers
    need expert=<index> and report the router's view of that expert. Nothing is run."""
    return _safe(lambda: _weights.mlp_neurons(_repo(repo), layer, top, 8, revision or None, stack=stack or None,
                                              expert=None if expert < 0 else expert))


@server.tool()
def motifs(repo: str, first: dict | None = None, second: dict | None = None, kind: str = "k", min_z: float = 3.0,
           max_gap: int = 4, top: int = 15, stack: str = "", fold: str = "none") -> str:
    """FIND MULTI-HEAD CIRCUITS by math: pairs (earlier head -> later head) that compose (kind "k": the later head's
    keys read the earlier head's output; "v": its values do) where each head meets a signature filter (minimum
    copying / content_match). E.g. second={"copying": 0.3} finds "find the earlier copy" circuits; checked on GPT-2
    small (raw weights: recovers 4.11 -> 6.9, 5.1, 5.5, 7.10). fold as in weight_circuits. Nothing is run."""
    return _safe(lambda: _weights.motifs(_repo(repo), first, second, kind, min_z, max_gap, top, stack=stack or None,
                                         fold=fold))


@server.tool()
def match_heads(repo_a: str, head: str, repo_b: str, top: int = 10, stack_a: str = "", stack_b: str = "") -> str:
    """CROSS-MODEL, CROSS-FIELD: the heads of model B whose basis-invariant fingerprint (spectra of their attention
    and output circuits, eigenvalue phases, copying, content matching) is closest to one head of model A, with a null:
    how the best match compares with the best matches of every other head of A (a match no better than a random head
    finds is flagged). EXPLORATORY: a match is a candidate circuit to confirm by running."""
    return _safe(lambda: _weights.match_heads(_repo(repo_a), head, _repo(repo_b), top, stack_a=stack_a or None,
                                              stack_b=stack_b or None))


# ------------------------------------------------------------------------------------------------- SOURCES
@server.tool()
def find_sources(need: str, phrasings: list[str] | None = None, max_candidates: int = 15, donor_kind: str = "") -> str:
    """FIND, from the reasoning chain. need: the capability the machine lacks (context). donor_kind: the KIND OF MODEL
    your training-pressure argument says must compute the function (e.g. "speech model trained to separate
    overlapping speakers"): when given, the literature and the hubs are searched for that kind of model and relevance
    is judged by its words, not the need's (cross-field search). phrasings: 2-5 other ways a paper or model card would
    say it. Searches the literature (OpenAlex, arXiv), then Hugging Face (names and full card text) and GitHub; returns
    candidate model FAMILIES ranked by evidence they were built for it (never by downloads), with the papers behind
    them. Contamination: candidates whose names, descriptions or cards mention THIS benchmark (its names and task
    names) are flagged; a candidate whose card or README could not be read is flagged 'contamination unchecked' --
    neither may be used until its training data is shown disjoint. Per-source errors and counts are reported."""
    def run():
        from .tasks import load_task
        from .tools.sources import find_sources as _fs
        d = _domain()
        dom = load_task(d)
        names = list(dict.fromkeys([*(getattr(dom, "BENCHMARK_NAMES", None) or []), d, *list(dom.tasks())]))
        return _fs(need, phrasings, names, max_candidates, donor_kind=donor_kind or None)
    return _safe(run)


@server.tool()
def survey(computation: str, phrasings: list[str], modalities: list[str] | None = None, per_modality: int = 5) -> str:
    """FIND, broad and weak. Lists models per modality whose NAMES match the phrasings; when nothing matches (the
    usual case for a capability) it returns each modality's most-downloaded backbones, flagged generic: that is a
    popularity list, not evidence. Prefer `find_sources`, which starts from the literature."""
    return _safe(_survey.survey, computation, phrasings, modalities, per_modality)


@server.tool()
def screen(repos: list[str], stimuli: str, max_gb: float | None = None, max_blocks: int = 8,
           random_control: bool = True, trust_remote_code: bool = False) -> str:
    """SEE, many models at once. For each candidate (hub ids, or folders in your workspace / the model cache): load,
    probe evenly spaced blocks on a stimulus family from make_stimuli, report cross-validated decodability (R^2) of
    the swept parameter per block, and the same for a random-weight copy (margin = evidence of learned knowledge).
    Unloads each model. Use it to shortlist donors and depths by measurement before any careful surgery."""
    return _safe(lambda: _survey.screen([_repo(r) for r in repos], stimuli, max_gb, max_blocks, random_control,
                                        trust_remote_code))


# ------------------------------------------------------------------------------------------------- HARNESS / LIBRARY
@server.tool()
def report_harness_issue(title: str, evidence: str, where: str = "", severity: str = "medium") -> str:
    """HARNESS. Report a flaw in YOUR instruments or process (a tool that misleads, a control that over-reaches, a
    missing capability, a judge behaviour that looks wrong), with evidence another reader can check (file paths,
    assay ids, numbers). A separate harness engineer reads these and fixes the harness; you keep doing science.
    where: the tool, file or phase involved. severity: low | medium | high."""
    def run():
        from .tasks import RUNS
        rec = {"id": f"i_{uuid.uuid4().hex[:6]}", "t": time.time(), "domain": os.environ.get("AUTOFM_DOMAIN", ""),
               "title": str(title)[:300], "evidence": str(evidence)[:20000], "where": str(where)[:300],
               "severity": severity if severity in ("low", "medium", "high") else "medium", "status": "open"}
        with open(RUNS / "harness_issues.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return {"filed": rec["id"]}
    return _safe(run)


@server.tool()
def verify_cut(handle: str, module: str, inputs: str | list, target: str | list, units: list[int] | None = None,
               groups: list | str | None = None, claim: str = "", fake_scope: str | list = "module", seeds: int = 3,
               target_transform: str = "auto") -> str:
    """EXTRACT. Verify a cut: does `module` of loaded model `handle` (optionally only `units`) encode `target` for
    `inputs` beyond the same model with the CUT's weights faked? fake_scope: "module" (default: only the module's own
    learned tensors are faked, everything upstream stays real -- the cut alone is tested), "model" (every weight:
    what a prefix carries), or a list of module names (a span). target: a stimuli id (its swept parameter), a list of
    values/labels aligned with inputs, or with inputs="task:<name>[:n]" (that task's TRAINING rows) target
    "task:<name>" (scored with the benchmark's metric). Controls as the judge's: random and permuted fakes over `seeds`
    seeds, margin over the best. Closed-form ridge decoding out of fold, the strength chosen by an inner CV (whole
    groups held out with `groups`, or groups="values"); MCC for classes, R^2 for values; passed = margin > 2 SE and
    real above chance by 2 SE. Logged by the harness; returns a verification id."""
    return _safe(lambda: _library.verify_cut(handle, module, _inputs(inputs), target, units, groups, claim, fake_scope,
                                             seeds, target_transform))


@server.tool()
def register_part(name: str, files: list[str], computes: str, donor: dict, cut: dict, grain: str, in_domain: bool,
                  verifications: list[str], notes: str = "") -> str:
    """EXTRACT. Add a proven part to THIS lab's library (labs do not share libraries): its files (from your workspace
    only; no symlinks or hard links; e.g. the extract tool's output and any connector/config files), what it computes,
    donor {repo, revision}, cut {module (or span / modules), units/directions, how}, grain
    (neurons|community|subspace|circuit|layer|block|prefix|other), in_domain, and the verification ids that prove it.
    Each cited verification must be OF this cut (its model is the donor or the registered files, its module is the
    cut or inside it, the cut's units are among those verified) and proves one part only; at least one must have
    passed. The card records "passed k of n"."""
    return _safe(_library.register_part, name, files, computes, donor, cut, grain, in_domain, verifications, notes)


@server.tool()
def library() -> str:
    """MERGE. This lab's part library: its registered, verified parts, with what each computes, its grain, whether it
    is in-domain, its best verified margin, how many of its verifications passed and its folder."""
    return _safe(lambda: _library.library_cards(_domain()))


@server.tool()
def solve(machine_dir: str, part: str, solver: str, args: dict | None = None, use_head_template: bool = False,
          tasks: list[str] | None = None) -> str:
    """MERGE (WSP, closed form). Compute a part's weights with a closed-form recipe on TRAINING rows only (the judge's
    own training subset of the panel tasks; tasks=[...] or ["all"] to choose) and record the recipe and the keys it
    writes in the blueprint, so the judge re-derives it in every arm (fakes get the same recipe on fake features).
    Stored derived weights are a CACHE: the judge re-derives them in every arm, so caches for extra tasks are never
    needed. Only a machine folder in your workspace; the work happens on a copy in a guarded process and the folder
    is written only if the solved machine runs. solver: head_ridge (per-task ridge from the stream entering the head;
    args lams), head_pos (a head that keeps position: mean, max and segment means; args segs; use_head_template=True),
    head_centroid (class centroids; ridge for regression tasks), edit (closed-form edit inside a borrowed nn.Linear:
    amplify the output directions that covary with the tasks; args module = dotted path inside the part, k, alphas;
    the strength is chosen by inner A/B on the stream right after the part; several edits of one part are kept, one
    per module), connector_pca (args k: top-k directions of the block's native(stream, ctx) output), connector_pls
    (args k: directions of native features that covary most with the task targets), connector_null (args k,
    target_std: write the piece's top output directions into the stream's least-used directions at the per-token
    spread of a used stream direction; reports the written/stream ratio), junction (map the stream into a borrowed
    piece's NATIVE input space so a piece cut from the middle of a model, or from another field, can read it; args
    method: "ortho" or "affine" pairs the stream with block.donor_input(s, ctx) on the same training inputs, "shared"
    pairs by YOUR HYPOTHESIS for a donor from another field: block.anchors() renders one variable in both fields (args
    fit "affine"|"ortho"; the result reports junction_quality: held-out R^2 vs shuffled anchors -- if they are close,
    the renderings do not line up and the hypothesis as rendered cannot work), "moments" matches the stream's
    distribution to block.donor_samples() when nothing is shared; prefix default "junc"; apply in forward with
    autofm.junction.apply(self.w, prefix, s); see autofm/junction.py), recipe (your own closed-form
    parts/<part>.recipe.py defining solve(data, args) -> {key: array}; data = {task: {"X": pooled stream entering the
    part, or native() output with args {"native": true}, "y", "kind"}}). use_head_template=True writes the harness's
    linear head code (keys W__<task>, b__<task>). A part may hold several recipes, run in the order you add them (e.g.
    junction, then connector_pca on the piece's output). The head and every written part with weights MUST be solved
    this way: the judge refuses fixed weights there."""
    return _safe(lambda: _solve.solve_part(_domain(), machine_dir, part, solver, args, use_head_template, tasks))


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
