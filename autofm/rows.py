"""TRAINING rows for train-only work (solving recipes, diagnosing a machine, checking it runs).

train_rows(domain, tasks=None, cap=None) -> [(task, kind, x_train, y_train)]
    Only domain.load(task, "train"): dev (the judge's held-out rows) and test are never touched, and while the rows
    load, any Python-level open of a file under ~/.autofm raises (paths.sealed_reads_denied). tasks: default the
    domain's PANEL tasks; cap: default PANEL["train"]. The rows are the SAME subset the judge's recipes are fitted on
    (tasks.rows uses the same seed-0 selection), so a recipe solved here equals what the judge re-derives.
    groups=True appends each task's training group ids (domain.groups(task, "train")) or None.
"""
from __future__ import annotations

import numpy as np

from . import paths


def _domain(domain):
    if isinstance(domain, str):
        from .tasks import load_task
        return load_task(domain)
    return domain


def task_list(domain, tasks=None) -> list[str]:
    """tasks as given ("all" = every task of the domain), else the PANEL tasks, else every task."""
    dom = _domain(domain)
    known = list(dom.tasks())
    if tasks:
        tasks = list(tasks)
        if tasks == ["all"]:
            return known
        bad = [t for t in tasks if t not in known]
        if bad:
            raise ValueError(f"unknown tasks {bad}; this domain has {known}")
        return tasks
    panel = getattr(dom, "PANEL", None) or {}
    return list(panel.get("tasks") or known)


def train_rows(domain, tasks=None, cap=None, *, groups: bool = False) -> list[tuple]:
    from .tasks import _cap, kind_of
    dom = _domain(domain)
    names = task_list(dom, tasks)
    if cap is None:
        cap = (getattr(dom, "PANEL", None) or {}).get("train")
    out = []
    with paths.sealed_reads_denied():
        for t in names:
            x, y = dom.load(t, "train")
            idx = _cap(len(y), cap, 0)              # the judge's own training subset (tasks.rows, seed 0)
            row = (t, kind_of(dom, t), [x[i] for i in idx], np.asarray(y)[idx])
            if groups:
                g = None
                if hasattr(dom, "groups"):
                    g = np.asarray(dom.groups(t, "train"))[idx]
                row = row + (g,)
            out.append(row)
    return out
