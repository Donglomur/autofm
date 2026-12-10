"""WSP (weight-space programming): read, write and edit weights directly, as code -- and as RECIPES.

get_weights / set_weights   read or overwrite any tensor slice (rows/cols: 'a:b' or index lists; two lists select the
                            rows x cols block, for reading and writing alike)
edit_linear                 write associations into a linear map (nn.Linear or transformers' Conv1D) in closed form:
                            make W map keys K to values V (MEMIT-style least squares with a covariance penalty on
                            protected keys, or AlphaEdit-style projection into the null space of protected keys so
                            their outputs do not change at all)
fold                        bake an AFFINE connector (fit_interface ridge or procrustes) into a neighbouring linear map
                            exactly (W' = W M on the input side, or M W on the output side); relative / relative_native
                            maps are not affine (they read anchor cosines) and are refused; the result is checked
                            against apply_interface followed by the original layer on the interface's own states
save_model                  write the session's edit program: the edits, their inputs, and the original tensors
load_edits                  replay a saved edit program on a (fresh) handle of the same donor

Edits are RECIPES, not baked weights. Every edit is recorded on the handle as an operation plus its inputs (keys,
values, protected keys, the interface map, written values), and the original tensors are kept. The EXTRACT tools
(extract_part / extract_span / extract_heads) on an edited handle store the donor's ORIGINAL tensors (verifiable
against the donor checkpoint) and the edit program under recipe keys wsp.<i>.<input>; the fragment re-solves each
edit in closed form from its OWN weights whenever the part is built. So a fake arm (fake donor weights) gets the same
edit solved on its fake weights -- the edit's associations hold in every arm and the credit test measures the donor's
knowledge, not the value of the fitting (measured inflation when fitted weights are faked as they are: +0.357 vs
+0.207, solve.py). The arithmetic is the fragment runtime's own (autofm/tools/fragment_runtime.py), so the session
and the judged part compute the same edit. All operations report residuals, so a write that did not take is visible.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from . import fragment_runtime as fr
from . import see

JOURNAL: list[dict] = []


def _module(handle, name):
    return dict(see.MODELS[handle]["model"].named_modules())[name]


def _param(handle, name):
    m = see.MODELS[handle]["model"]
    for n, p in list(m.named_parameters()) + list(m.named_buffers()):
        if n == name:
            return p
    raise KeyError(f"no parameter or buffer {name!r} (list_modules shows weights by module)")


def _array(path: str) -> torch.Tensor:
    """A .npy (or 'file.npz::key') array from the workspace, as float64."""
    filename, sep, key = str(path).partition("::")
    z = np.load(see._confine(filename, "read"), allow_pickle=False)
    if hasattr(z, "files"):
        with z:
            a = z[key] if sep else z[z.files[0]]
    else:
        a = z
    return torch.as_tensor(np.asarray(a, dtype=np.float64))


def _keep_original(rec: dict, names: list[str]) -> None:
    """The donor's own tensor, before the first edit touches it (extraction stores these; edits replay on top)."""
    params = dict(list(rec["model"].named_parameters()) + list(rec["model"].named_buffers()))
    for n in names:
        if n in params and n not in rec["originals"]:
            rec["originals"][n] = params[n].detach().cpu().clone()


def _record(handle: str, op: dict, inputs: dict, report: dict) -> None:
    rec = see.MODELS[handle]
    rec.setdefault("edits", []).append({**op, "inputs": {k: v.detach().cpu().clone() for k, v in inputs.items()}})
    JOURNAL.append({"handle": handle, **op, **{k: v for k, v in report.items() if isinstance(v, (int, float))}})


def get_weights(handle: str, name: str, rows=None, cols=None, save: bool = False) -> dict:
    """Read a tensor (e.g. 'encoder.layer.3.attention.output.dense.weight') or a slice of it. rows/cols: 'a:b' or
    an index list (two lists select the rows x cols block). Returns shape and statistics, and with save=True a .npy
    path holding the values."""
    t = _param(handle, name).detach()
    v = t[fr.index_of(rows, cols, t.dim())] if t.dim() >= 1 else t
    v = v.float().cpu()
    out = {"name": name, "shape": list(t.shape), "slice_shape": list(v.shape), "dtype": str(t.dtype),
           "mean": float(v.mean()), "std": float(v.std()) if v.numel() > 1 else 0.0,
           "abs_max": float(v.abs().max()), "fro_norm": float(v.norm())}
    if save:
        import uuid
        path = see._out_dir() / f"w_{uuid.uuid4().hex[:6]}.npy"
        np.save(path, v.numpy())
        out["file"] = str(path)
    return out


def set_weights(handle: str, name: str, values: str, rows=None, cols=None, mode: str = "replace") -> dict:
    """Write values (a .npy path in the workspace) into a tensor slice -- the same block get_weights reads (two index
    lists select the rows x cols block): mode 'replace' or 'add'. Recorded as a recipe input: an extracted part
    writes the same values onto its own weights in every arm (written values are yours, never faked)."""
    if mode not in ("replace", "add"):
        raise ValueError("mode must be 'replace' or 'add'")
    rec = see.MODELS[handle]
    p = _param(handle, name)
    vals = _array(values)
    idx = fr.index_of(rows, cols, p.dim())
    if tuple(vals.shape) != tuple(p[idx].shape):
        raise ValueError(f"values {list(vals.shape)} do not match slice {list(p[idx].shape)}")
    _keep_original(rec, [name])
    op = {"op": "set_weights", "name": name, "rows": rows, "cols": cols, "mode": mode}
    before = float(p[idx].detach().float().norm())
    res = fr.apply_edit(rec["model"], op, {"values": vals})
    _record(handle, op, {"values": vals}, res)
    return {"name": name, "slice_shape": list(vals.shape), "change_norm": res["change_norm"],
            "relative_change": res["change_norm"] / (before + 1e-12), "edits_on_handle": len(rec["edits"])}


def edit_linear(handle: str, module: str, keys: str, values: str, protect: str = "", method: str = "alphaedit",
                lam: float = 1e-2) -> dict:
    """Make linear layer `module` (nn.Linear, or transformers' Conv1D as in GPT-2) map each key row k (input space)
    to its value row v (output space): W' k ~= v. keys: .npy (n x d_in); values: .npy (n x d_out); protect: optional
    .npy (m x d_in) of inputs whose outputs must not change. method 'memit': delta = R K^T (lam*C + K K^T)^-1 with
    C = P^T P from protected keys; 'alphaedit': delta restricted to the null space of the protected keys (their
    outputs are exactly preserved). Recorded as a recipe: an extracted part re-solves the edit from its own weights.
    Reports the residual on the edited keys and the change on protected keys."""
    rec = see.MODELS[handle]
    lin = _module(handle, module)
    W, b, kind = fr.linear_view(lin)
    K, V = _array(keys), _array(values)
    P = _array(protect) if protect else None
    if K.ndim != 2 or K.shape[1] != W.shape[1]:
        raise ValueError(f"keys must be (n, {W.shape[1]}); got {list(K.shape)}")
    if V.ndim != 2 or V.shape != (K.shape[0], W.shape[0]):
        raise ValueError(f"values must be ({K.shape[0]}, {W.shape[0]}); got {list(V.shape)}")
    if P is not None and (P.ndim != 2 or P.shape[1] != W.shape[1]):
        raise ValueError(f"protect must be (m, {W.shape[1]}); got {list(P.shape)}")
    W0 = W.detach().double().clone()
    bb = b.detach().double() if b is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    before = float((V - (K @ W0.T + bb)).norm())
    _keep_original(rec, [f"{module}.weight", f"{module}.bias"])
    op = {"op": "edit_linear", "module": module, "method": method, "lam": float(lam)}
    inputs = {"keys": K, "values": V, **({"protect": P} if P is not None else {})}
    res = fr.apply_edit(rec["model"], op, inputs)
    W2, _, _ = fr.linear_view(lin)
    out = {"module": module, "layer": kind, "method": method, "edits": int(K.shape[0]),
           "residual_before": before, "residual_after": res["residual_after"], "update_norm": res["update_norm"],
           "relative_update": res["update_norm"] / (float(W0.norm()) + 1e-12),
           "recipe": "re-solved from the part's own weights whenever an extracted part is built"}
    if P is not None:
        out["protected_output_change"] = float(((P @ W2.detach().double().T) - (P @ W0.T)).norm())
    _record(handle, op, inputs, out)
    return out


def fold(handle: str, module: str, interface: str, side: str = "input") -> dict:
    """Bake an AFFINE connector into linear layer `module` (nn.Linear or Conv1D) exactly. interface: a fit_interface
    .npz with method ridge or procrustes (y = (x - mu_x) W + mu_y); relative and relative_native maps work on anchor
    cosines (nonlinear) and are refused. side='input': the layer will accept x (source space) directly instead of y.
    side='output': the layer's outputs are mapped through the connector. Verified against apply_interface followed by
    (or preceded by) the original layer, on the interface's own training states when saved (else random states).
    Recorded as a recipe input (the map is applied to the part's own weights in every arm). Note: a map fitted to
    this layer's OUTPUTS (side='output') is fixed to the real layer; to have every arm re-fit its own map, use solve's
    junction / connector recipes instead."""
    if side not in ("input", "output"):
        raise ValueError("side must be 'input' or 'output'")
    rec = see.MODELS[handle]
    lin = _module(handle, module)
    W, b, kind = fr.linear_view(lin)
    path = see._confine(interface, "read")
    with np.load(path, allow_pickle=False) as z:
        method = str(np.asarray(z["method"]).item()) if "method" in z.files else "ridge"
        if method not in ("ridge", "procrustes"):
            raise ValueError(f"fold needs an affine map (ridge or procrustes); this interface is {method!r}, which "
                             "applies anchor cosines (nonlinear) first. Apply it with apply_interface, or refit with "
                             "method='ridge'/'procrustes'.")
        M = torch.as_tensor(np.asarray(z["W"], dtype=np.float64))
        mx = torch.as_tensor(np.asarray(z["mu_x"], dtype=np.float64))
        my = torch.as_tensor(np.asarray(z["mu_y"], dtype=np.float64))
        states = np.asarray(z["verify_states"], dtype=np.float64) if "verify_states" in z.files else None
        arrays = {k: z[k] for k in z.files}
    if side == "input" and M.shape[1] != W.shape[1]:
        raise ValueError(f"the map writes {M.shape[1]} features; {module} reads {W.shape[1]}")
    if side == "output" and M.shape[0] != W.shape[0]:
        raise ValueError(f"the map reads {M.shape[0]} features; {module} writes {W.shape[0]}")
    from .connect import apply_interface
    W0 = W.detach().double().clone()
    b0 = b.detach().double().clone() if b is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    g = np.random.default_rng(0)
    if side == "input":
        x = states if states is not None and states.shape[1] == M.shape[0] else \
            g.normal(size=(64, M.shape[0])) + mx.numpy()
        ref = torch.as_tensor(apply_interface(arrays, x)) @ W0.T + b0
    else:
        x = g.normal(size=(64, W.shape[1]))
        ref = torch.as_tensor(apply_interface(arrays, (torch.as_tensor(x) @ W0.T + b0).numpy()))
    _keep_original(rec, [f"{module}.weight", f"{module}.bias"])
    op = {"op": "fold", "module": module, "side": side}
    inputs = {"W": M, "mu_x": mx, "mu_y": my}
    res = fr.apply_edit(rec["model"], op, inputs)
    new = _module(handle, module)
    W2, b2, _ = fr.linear_view(new)
    got = torch.as_tensor(x) @ W2.detach().double().T + b2.detach().double()
    err = float((got - ref).abs().max())
    out = {"module": module, "side": side, "method": method, "new_shape": res["new_shape"],
           "equivalence_max_abs_error": err, "equivalence_reference": "apply_interface and the original layer on "
           + ("the interface's training states" if states is not None and side == "input" else "random states"),
           "recipe": "the map is applied to the part's own weights whenever an extracted part is built"}
    _record(handle, op, inputs, out)
    return out


def save_model(handle: str, name: str = "") -> dict:
    """Save the session's edit program for this handle: edits.json (the operations in order), edits.safetensors (their
    inputs under wsp.<i>.<input>) and originals.safetensors (the donor tensors before editing), in a folder under the
    workspace. Nothing is pickled. To put the edited donor in a machine, cut it with extract_part / extract_span /
    extract_heads on this handle: the fragment stores the original tensors plus this program, re-solved in every arm.
    load_edits replays the program on a fresh handle of the same donor."""
    from safetensors.torch import save_file
    rec = see.MODELS[handle]
    folder = see._out_dir() / see._out_name(name, "edits")
    folder.mkdir(parents=True, exist_ok=False)
    ops = [{k: v for k, v in e.items() if k != "inputs"} for e in rec.get("edits", [])]
    tensors = {f"wsp.{i}.{k}": v.contiguous() for i, e in enumerate(rec.get("edits", [])) for k, v in e["inputs"].items()}
    (folder / "edits.json").write_text(json.dumps({"source": rec.get("source"), "repo": rec.get("repo"),
                                                   "revision": rec.get("revision"), "edits": ops}, indent=1))
    if tensors:
        save_file(tensors, str(folder / "edits.safetensors"))
    if rec.get("originals"):
        save_file({k: v.contiguous() for k, v in rec["originals"].items()}, str(folder / "originals.safetensors"))
    return {"folder": str(folder), "edits": ops, "recipe_keys": sorted(tensors),
            "use": "extract_part / extract_span / extract_heads on this handle carry the edits into a fragment as "
                   "recipes; load_edits replays them on a fresh handle"}


def load_edits(handle: str, folder: str) -> dict:
    """Replay a saved edit program (save_model's folder) on a handle of the same donor, in order."""
    from safetensors.torch import load_file
    rec = see.MODELS[handle]
    f = see._confine(folder, "read")
    spec = json.loads((f / "edits.json").read_text())
    if spec.get("revision") and rec.get("revision") and spec["revision"] != rec["revision"]:
        raise ValueError(f"the edits were made on revision {spec['revision']}, this handle is {rec['revision']}")
    tensors = load_file(str(f / "edits.safetensors")) if (f / "edits.safetensors").exists() else {}
    done = []
    for i, op in enumerate(spec["edits"]):
        inputs = fr.edit_inputs(tensors, i)
        names = [op["name"]] if op["op"] == "set_weights" else [f"{op['module']}.weight", f"{op['module']}.bias"]
        _keep_original(rec, names)
        res = fr.apply_edit(rec["model"], op, inputs)
        _record(handle, op, inputs, res)
        done.append({"op": op["op"], **{k: v for k, v in res.items() if isinstance(v, (int, float, list))}})
    return {"replayed": done, "edits_on_handle": len(rec["edits"])}
