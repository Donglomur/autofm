"""Domains (benchmarks). A domain is a folder tasks/<name>/ holding task.py (the adapter) and seed/ (the seed machine).

The adapter is the only domain-specific code, and the scientist writes it during onboarding (autofm onboard):

    DESCRIPTION: str                  what the benchmark measures, where the data came from
    tasks() -> list[str]              its task names (one or many)
    load(task, split) -> (X, y)       split "train" or "dev"; X = list of RAW examples (strings, arrays, ...), y = targets
    load_sealed(task) -> (X, y)       the held-out test split; its files live outside the repo and the workspace
    metric(task, y_true, y_pred) -> float   higher is better
    KIND: str | dict[task, str]       "classification" or "regression" (decides the harness's readout); default
                                      "classification"
    PANEL: {"tasks": [...], "train": int, "dev": int}
                                      the fixed panel every move is decided on: a few tasks covering the benchmark's
                                      families, sized so one measurement takes minutes. The whole benchmark runs only
                                      at milestones.
    VISIBLE: str (optional)           what the scientist may read, for its own exploration
    groups(task, split) -> array (optional)
                                      a group id per row (e.g. the series a forecast window came from). Rows of one
                                      group are kept in the same dev half and resampled together in the bootstrap, so
                                      correlated rows do not make the uncertainty look smaller than it is.
    BENCHMARK_NAMES: list[str] (optional)
                                      the names and aliases the benchmark (and the datasets it is built from) go by;
                                      a donor whose model card mentions them may have been trained on its labels
                                      (find_sources flags it). Default: the domain's name.
    PREDICT: dict[task, "label" | "proba"] (optional)
                                      what a classification readout hands metric(): hard labels (default) or class
                                      probabilities (positive-class score for binary, an n x classes array otherwise),
                                      for probability metrics such as ROC-AUC.

How the harness uses the rows (rows() below):
    assay  the PANEL tasks; readout fitted on PANEL["train"] train rows; scored on dev half A (the bench)
    judge  the same tasks and train rows; scored on dev half B, which the scientist's assays never touch, so a move
           tuned against the assays is still judged on rows it was not tuned on
    full   every task, every row load() returns (milestones)
    test   every task, scored on the sealed split (milestones)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
RUNS = ROOT / "runs"
from .sandbox import SEALED_ROOT  # noqa: E402
SEALED = SEALED_ROOT / "sealed"

REQUIRED = ("DESCRIPTION", "tasks", "load", "load_sealed", "metric", "PANEL")


def names() -> list[str]:
    return sorted(p.parent.name for p in TASKS.glob("*/task.py"))


def load_task(name: str):
    path = TASKS / name / "task.py"
    if not path.exists():
        raise SystemExit(f"no domain {name!r}; known: {', '.join(names())}")
    spec = importlib.util.spec_from_file_location(f"autofm_task_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [k for k in REQUIRED if not hasattr(mod, k)]
    if missing:
        raise SystemExit(f"domain {name!r} is missing {missing}")
    mod.NAME = name
    return mod


def predict_of(domain, task: str) -> str:
    return (getattr(domain, "PREDICT", {}) or {}).get(task, "label")


def kind_of(domain, task: str) -> str:
    k = getattr(domain, "KIND", "classification")
    return k.get(task, "classification") if isinstance(k, dict) else k


def metric_of(domain, task: str, y, pred) -> float:
    return float(domain.metric(task, np.asarray(y), np.asarray(pred)))


def _take(x, y, idx):
    return [x[i] for i in idx], np.asarray(y)[idx]


def _cap(n_rows: int, cap: int | None, seed: int) -> np.ndarray:
    idx = np.random.default_rng(seed).permutation(n_rows)
    return np.sort(idx[:cap] if cap else idx)


def rows(domain, scale: str) -> list[tuple]:
    """[(task, x_train, y_train, x_eval, y_eval, groups_eval | None)] for a measurement scale (module docstring)."""
    plan = []
    has_groups = hasattr(domain, "groups")
    if scale in ("assay", "judge"):
        panel = domain.PANEL
        for t in panel["tasks"]:
            xtr, ytr = domain.load(t, "train")
            xdv, ydv = domain.load(t, "dev")
            tr = _cap(len(ytr), panel.get("train"), 0)
            g = np.asarray(domain.groups(t, "dev")) if has_groups else np.arange(len(ydv))
            # split dev into halves by GROUP (a group's rows stay together), then cap each half by whole groups
            ug = np.random.default_rng(12345).permutation(np.unique(g))
            mine = set((ug[0::2] if scale == "assay" else ug[1::2]).tolist())
            half, cap = [], panel.get("dev")
            for gid in ug:
                if gid not in mine:
                    continue
                idx = np.flatnonzero(g == gid).tolist()
                if cap and half and len(half) + len(idx) > cap:
                    break
                half += idx
            half = np.sort(np.asarray(half, dtype=int))
            plan.append((t, *_take(xtr, ytr, tr), *_take(xdv, ydv, half), g[half] if has_groups else None))
    elif scale in ("full", "test"):
        for t in domain.tasks():
            xtr, ytr = domain.load(t, "train")
            split = "test" if scale == "test" else "dev"
            xev, yev = domain.load_sealed(t) if scale == "test" else domain.load(t, "dev")
            g = np.asarray(domain.groups(t, split)) if has_groups else None
            plan.append((t, list(xtr), np.asarray(ytr), list(xev), np.asarray(yev), g))
    else:
        raise ValueError(f"unknown scale {scale!r}")
    return plan
