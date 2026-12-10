"""Runs ONE arm of a measurement in its own confined process (started only by judge.py, under sandbox.wrap): builds the
machine in its private io folder, re-derives every recipe from the training rows it is given, and writes the
machine's raw head outputs for the evaluation INPUTS. It never sees an evaluation label and never computes a score:
the trusted parent (judge.py) holds the labels and scores what this process wrote.

The io folder (the only place this process can read or write under ~/.autofm; network denied):
    job.json      {"domain", "tasks": [{"task", "kind"}], "probe": bool, "device": "auto"|"cpu", "seed", "threads"}
    rows.pkl      {"train": {task: (x_train, y_train)}, "eval": {task: x_eval}, "probe": [x, ...]} (written by the parent)
    machine/      a private copy of the machine (in a fake arm, its knowledge tensors are already fakes: this process
                  is never told which arm it runs)
  written here:
    out/<i>.npy   raw head outputs for task i, in the order of x_eval (float32)
    report.json   {"stage", "device", "done": [task, ...], "produced": {part: [keys]}, "dropped": {part: [keys]},
                   "error": traceback | null, "error_stage", "seconds": {...}}, rewritten after every task, so a
                  process killed midway leaves an honest partial record

Load guard (a tripwire inside the process; the OS confinement is the wall): weights reach a part only through its
constructor (the harness loads parts/<name>.safetensors), because those are what the judge can replace with fakes.
While parts are built and run, loading weight files is refused.

Recipe caches: the stored value of a recipe output is never trusted. After the recipes run, any stored recipe-key
tensor that no recipe re-produced in this process is dropped from its part (in every arm), so a stale or hand-set
value cannot survive into predictions under a recipe's name.
"""
from __future__ import annotations

import builtins
import importlib
import io
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PHASE = {"name": "setup"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".hdf5", ".npy", ".npz",
                   ".msgpack", ".onnx", ".pkl", ".pickle", ".joblib", ".dat", ".tflite", ".pb")


class LoadOutsideParts(RuntimeError):
    pass


def _refuse(what: str):
    raise LoadOutsideParts(f"{what} during {PHASE['name']}(): pretrained weights must be loaded in the part "
                           f"constructor (from parts/<name>.safetensors) so the judge can test them against fakes")


def _guard(fn, what):
    def wrapped(*a, **k):
        if PHASE["name"] not in ("setup", "parts"):
            _refuse(what)
        return fn(*a, **k)
    return wrapped


def _weightish(file) -> bool:
    try:
        return os.fspath(file).lower().endswith(WEIGHT_SUFFIXES) if not isinstance(file, int) else False
    except TypeError:
        return False


def install_guard() -> None:
    """Refuse weight-file loading during build/predict by every route a part can take in Python: open/io.open
    (and so Path.read_bytes/read_text/open and pickle.load on a weight file), os.open, numpy load/fromfile/memmap,
    torch.load, safetensors (both module bindings), transformers from_pretrained."""
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, *a, **k):
        if PHASE["name"] not in ("setup", "parts") and _weightish(file):
            _refuse(f"opening weight file {file}")
        return real_open(file, *a, **k)

    def guarded_os_open(path, *a, **k):
        if PHASE["name"] not in ("setup", "parts") and _weightish(path):
            _refuse(f"os.open of weight file {path}")
        return real_os_open(path, *a, **k)
    builtins.open = guarded_open
    io.open = guarded_open
    os.open = guarded_os_open
    for name in ("load", "fromfile", "memmap"):
        setattr(np, name, _guard(getattr(np, name), f"numpy.{name}"))
    import torch
    torch.load = _guard(torch.load, "torch.load")
    torch.serialization.load = _guard(torch.serialization.load, "torch.serialization.load")
    for mod, names in (("safetensors.torch", ("load_file", "load", "safe_open")),
                       ("safetensors", ("safe_open",)), ("safetensors.numpy", ("load_file", "load"))):
        try:
            m = importlib.import_module(mod)
            for n in names:
                if hasattr(m, n):
                    setattr(m, n, _guard(getattr(m, n), f"{mod}.{n}"))
        except ImportError:
            pass
    try:
        import transformers
        from transformers.models.auto.auto_factory import _BaseAutoModelClass
        for cls in (transformers.PreTrainedModel, _BaseAutoModelClass):
            orig = cls.from_pretrained.__func__
            cls.from_pretrained = classmethod(_guard(orig, f"{cls.__name__}.from_pretrained"))
    except Exception:
        pass


def fake_tensor(t, arm: str, seed: int):
    """One fake of one tensor: 'random' = a fresh draw with the tensor's mean and std; 'permuted' = its own values in
    a random order. The seed is per tensor (judge.py derives it from a secret), so a part cannot predict its fake."""
    import torch
    g = torch.Generator().manual_seed(int(seed) & ((1 << 63) - 1))
    if arm == "random":
        x = t.float()
        mu, sd = x.mean(), (x.std() if x.numel() > 1 else torch.tensor(0.0))
        return (torch.randn(t.shape, generator=g) * sd + mu).to(t.dtype)
    if arm == "permuted":
        flat = t.reshape(-1)
        return flat[torch.randperm(flat.numel(), generator=g)].reshape(t.shape)
    raise ValueError(arm)


def _to_prediction(out: np.ndarray, kind: str, want: str) -> np.ndarray:
    """Turn the machine head's output into what metric() takes. Classification: (n, C) class scores -> labels by
    argmax, or (n,) labels; with PREDICT 'proba': (n,) positive-class probability or (n, C) probabilities (binary ->
    column 1). Regression: values as they are ((n,) or (n, H))."""
    out = np.asarray(out)
    if kind == "classification":
        if want == "proba":
            return out[:, 1] if out.ndim == 2 and out.shape[1] == 2 else out
        return out.argmax(1) if out.ndim == 2 else np.rint(out).astype(int)
    return out


class _Report:
    def __init__(self, io_dir: Path):
        self.path = io_dir / "report.json"
        self.data = {"stage": "setup", "device": None, "done": [], "produced": {}, "dropped": {}, "error": None,
                     "error_stage": None, "seconds": {}}
        self.write()

    def write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        os.replace(tmp, self.path)

    def set(self, **kw) -> None:
        self.data.update(kw)
        self.write()


def _stale_recipe_caches(machine) -> dict:
    """{part: stored recipe-key tensors no recipe re-produced in this process}."""
    from autofm.machine import recipe_keys
    out = {}
    for name in machine.seq:
        spec = machine.bp["parts"][name]
        rk = recipe_keys(spec, machine._weights[name].keys())
        stale = sorted(rk - machine.produced.get(name, set()))
        if stale:
            out[name] = stale
    return out


def run(io_dir: Path) -> int:
    io_dir = Path(io_dir)
    rep = _Report(io_dir)
    t_start = time.time()
    try:
        job = json.loads((io_dir / "job.json").read_text())
        with open(io_dir / "rows.pkl", "rb") as f:
            rows = pickle.load(f)
        import torch
        seed = int(job.get("seed", 0))
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(int(job.get("threads", 8)))
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from autofm.machine import Machine, best_device, blueprint, load_weights, predict, stream
        from autofm.tasks import load_task, metric_of
        domain = load_task(job["domain"])
        mdir = io_dir / "machine"
        install_guard()
        PHASE["name"] = "parts"
        weights = {n: load_weights(mdir, n) for n in blueprint(mdir)["parts"]}
        PHASE["name"] = "build"
        rep.set(stage="build")
        machine = Machine(mdir, weights=weights)
        tasks = job["tasks"]
        if job.get("probe") and rows.get("probe"):
            rep.set(stage="validate")
            PHASE["name"] = "predict"
            probe = list(rows["probe"])[:4]
            stream(machine, probe, batch=len(probe))
            p = predict(machine, probe, tasks[0]["task"], tasks[0]["kind"], batch=len(probe))
            if not np.all(np.isfinite(p)):
                raise ValueError(f"the machine produced non-finite predictions for {tasks[0]['task']}")
        device = job.get("device") or "auto"
        device = best_device() if device == "auto" else device
        if device != "cpu":
            try:
                machine.to_device(device)
                PHASE["name"] = "predict"
                x0 = list(rows["probe"])[:8]
                predict(machine, x0, tasks[0]["task"], tasks[0]["kind"])
            except Exception as e:
                print(f"device {device} failed ({type(e).__name__}: {str(e)[:120]}); using cpu", flush=True)
                machine.to_device("cpu")
                device = "cpu"
        rep.set(device=device)
        if machine.derived():               # same recipe in every arm: re-derive from TRAINING rows on what this arm has
            from autofm.solve import derive
            PHASE["name"] = "build"
            rep.set(stage="derive")
            t0 = time.time()
            task_rows = [(t["task"], t["kind"], list(rows["train"][t["task"]][0]), np.asarray(rows["train"][t["task"]][1]))
                         for t in tasks]
            done = derive(machine, task_rows, metric=lambda t, yt, yp: metric_of(domain, t, yt, yp))
            stale = _stale_recipe_caches(machine)
            for name, keys in stale.items():
                machine.drop(name, keys)
            rep.data["seconds"]["derive"] = round(time.time() - t0, 1)
            rep.set(produced={n: sorted(k) for n, k in machine.produced.items()}, dropped=stale)
            print(f"derived {list(done)} in {time.time() - t0:.1f}s; dropped stale recipe caches {stale}", flush=True)
        (io_dir / "out").mkdir(exist_ok=True)
        rep.set(stage="predict")
        for i, t in enumerate(tasks):
            x = list(rows["eval"][t["task"]])
            t0 = time.time()
            PHASE["name"] = "predict"
            print(f"{t['task']}: predicting {len(x)} rows", flush=True)
            out = predict(machine, x, t["task"], t["kind"])
            PHASE["name"] = "setup"
            out = np.asarray(out, dtype=np.float32)
            if out.shape[:1] != (len(x),):
                raise ValueError(f"{t['task']}: the machine returned {out.shape[0]} predictions for {len(x)} rows")
            np.save(io_dir / "out" / f"{i}.npy", out, allow_pickle=False)
            rep.data["seconds"][t["task"]] = round(time.time() - t0, 1)
            rep.data["done"].append(t["task"])
            rep.write()
            print(f"{t['task']} done ({rep.data['seconds'][t['task']]}s, {device})", flush=True)
        rep.data["seconds"]["total"] = round(time.time() - t_start, 1)
        rep.set(stage="done")
        return 0
    except BaseException:
        stage = rep.data.get("stage")
        PHASE["name"] = "setup"
        rep.set(error=traceback.format_exc()[-4000:], error_stage=stage)
        print(traceback.format_exc()[-4000:], flush=True)
        return 1


def main() -> None:
    """Usage: python -m autofm.judge_worker <io_dir>"""
    sys.exit(run(Path(sys.argv[1])))


if __name__ == "__main__":
    main()
