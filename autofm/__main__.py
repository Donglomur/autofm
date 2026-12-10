"""autoFM command line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import tasks


def check_machine(domain: str, machine: str, parent: str | None = None, devices: list[str] | None = None,
                  rows_per_task: int = 64) -> dict:
    """Validate a machine folder and run it the way the judge will: re-derive its recipes from TRAINING rows (every
    task), predict every task, on CPU and on the accelerator this process can see. Never touches dev or test rows.
    Returns {"ok", "tasks", "devices": {device: "ok" | error}, "ms_per_example", "skipped": reason or None,
    "describe", "diff"}. The tool server (which sees the judge's GPU) and `autofm check` both call this."""
    import time
    import numpy as np
    from .machine import Machine, best_device, describe, diff, predict, validate
    from .tasks import kind_of
    dom = tasks.load_task(domain)
    names = list(dom.tasks())
    from .rows import train_rows                   # the shared train-only path: never dev or test
    train = {t: (x, y) for t, _k, x, y in train_rows(domain, names, cap=None)}
    probe = {t: list(train[t][0][:2]) for t in names}
    xs = [x for t in names for x in probe[t]]
    out = {"ok": False, "tasks": len(names), "devices": {}, "skipped": None, "diff": None}
    problem = validate(Path(machine), xs[:8])          # the stream; each task's head is checked below
    if problem:
        out["devices"]["cpu"] = f"INVALID: {problem}"
        return out

    def run_on(dev: str) -> float:
        m = Machine(Path(machine)).to_device(dev)
        if m.derived():               # recipes are re-run for EVERY task, as the judge does
            from .solve import derive
            derive(m, [(t, kind_of(dom, t), list(train[t][0][:rows_per_task]),
                        np.asarray(train[t][1][:rows_per_task])) for t in names])
        t0 = time.time()
        for t in names:
            p = predict(m, probe[t], t, kind_of(dom, t))
            if not np.all(np.isfinite(p)):
                raise ValueError(f"{t}: non-finite predictions")
        return (time.time() - t0) / max(1, 2 * len(names))

    wanted = devices or ["cpu", best_device()]
    for dev in dict.fromkeys(wanted):
        if dev != "cpu" and best_device() != dev:
            out["skipped"] = f"{dev} check SKIPPED: no {dev} accelerator is visible to this process"
            continue
        try:
            per = run_on(dev)
            out["devices"][dev] = "ok"
            out.setdefault("ms_per_example", {})[dev] = round(per * 1000, 2)
        except Exception as ex:
            out["devices"][dev] = f"INVALID on {dev}: {type(ex).__name__}: {str(ex)[:400]}"
    if best_device() == "cpu" and out["skipped"] is None:
        out["skipped"] = ("GPU check SKIPPED: no accelerator is visible to this process (agent shells have none); "
                          "the `check` tool runs it on the judge's device")
    out["ok"] = bool(out["devices"]) and all(v == "ok" for v in out["devices"].values())
    out["describe"] = describe(Path(machine))
    if parent:
        out["diff"] = diff(Path(machine), Path(parent))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="autofm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("domains", help="list onboarded domains")
    o = sub.add_parser("onboard", help="the scientist onboards a new benchmark: adapter, seed machine, sealed test")
    o.add_argument("--domain", required=True, help="short name for the new domain")
    o.add_argument("--brief", required=True, help="what to onboard: the benchmark, links, anything the scientist needs")
    v = sub.add_parser("verify", help="the harness's checks on a domain's adapter and seed machine")
    v.add_argument("--domain", required=True)
    r = sub.add_parser("run", help="run the scientist for N rounds (each round on a pinned copy of the harness)")
    r.add_argument("--domain", required=True)
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--no-downloads", action="store_true", help="forbid the scientist from downloading models")
    r.add_argument("--no-final-milestone", action="store_true", help="skip the end-of-run milestone")
    r.add_argument("--no-pin", action="store_true", help="run on the live tree instead of a pinned copy (development)")
    r.add_argument("--no-shell-network", action="store_true",
                   help="agent shells get no network; model downloads still go through the sandboxed tool server")
    cy = sub.add_parser("cycle", help="the full system: lab rounds in every domain, then one harness-evolution cycle")
    cy.add_argument("--domains", nargs="+", required=True)
    cy.add_argument("--cycles", type=int, default=1)
    ev = sub.add_parser("evolve", help="harness evolution: one cycle, or --hours H to run alongside the labs")
    ev.add_argument("--domains", nargs="+", required=True)
    ev.add_argument("--hours", type=float, default=0)
    ev.add_argument("--holdout", nargs="*", default=[], help="domains given one round every --holdout-every kept changes")
    ev.add_argument("--holdout-every", type=int, default=3)
    ev.add_argument("--engineers", type=int, default=3)
    sub.add_parser("issues", help="the harness issues the scientist filed, with their status")
    s = sub.add_parser("status", help="the state of the science, as the scientist sees it (read-only)")
    s.add_argument("--domain", required=True)
    c = sub.add_parser("check", help="validate a machine folder, run it on training rows for every task (CPU and the "
                                     "visible accelerator), print blueprint and diff")
    c.add_argument("--domain", required=True)
    c.add_argument("--machine", required=True)
    c.add_argument("--parent")
    a_ = sub.add_parser("assay", help="the bench measurement of a candidate machine (what the scientist's tool runs)")
    a_.add_argument("--domain", required=True)
    a_.add_argument("--machine", required=True)
    a_.add_argument("--note", default="")
    m = sub.add_parser("milestone", help="the current champion on the whole benchmark and the sealed test")
    m.add_argument("--domain", required=True)
    a = ap.parse_args()

    if a.cmd == "domains":
        print("\n".join(tasks.names()))
    elif a.cmd == "onboard":
        from .onboard import onboard
        print(json.dumps(onboard(a.domain, a.brief), indent=1))
    elif a.cmd == "verify":
        from .onboard import verify
        rep = verify(a.domain)
        print(json.dumps(rep, indent=1))
        if not rep["ok"]:
            raise SystemExit(1)
    elif a.cmd == "run":
        import os
        from .loop import run
        if a.no_shell_network:
            os.environ["AUTOFM_SHELL_NETWORK"] = "0"           # inherited by the pinned re-exec and every session
        run(a.domain, a.rounds, not a.no_downloads, not a.no_final_milestone, pin=not a.no_pin)
    elif a.cmd == "cycle":
        from .evolve import cycle
        cycle(a.domains, a.cycles)
    elif a.cmd == "evolve":
        from .evolve import evolve_cycle, evolve_forever
        if a.hours:
            evolve_forever(a.domains, a.hours, holdout=a.holdout, holdout_every=a.holdout_every, engineers=a.engineers)
        else:
            if a.holdout:
                raise SystemExit("--holdout applies to `evolve --hours H` (held-out rounds run between kept changes); "
                                 "a single cycle has none")
            print(json.dumps(evolve_cycle(a.domains, engineers=a.engineers), indent=1, default=str)[:4000])
    elif a.cmd == "issues":
        from .evolve import issues_state
        for i in issues_state():
            print(f"{i['id']} [{i.get('status')}] {i.get('domain')} {i.get('severity')}: {i.get('title')}"
                  + (f" (by {i['by_change']})" if i.get("by_change") else ""))
    elif a.cmd == "status":
        from .loop import lab_for, view
        print(view(a.domain, lab_for(a.domain, create=False)))
    elif a.cmd == "check":
        rep = check_machine(a.domain, a.machine, a.parent)
        if not rep["ok"]:
            raise SystemExit("\n".join(f"{d}: {r}" for d, r in rep["devices"].items() if r != "ok") or "INVALID")
        print(rep["describe"])
        ms = rep.get("ms_per_example", {})
        print(f"OK: predicts every one of {rep['tasks']} tasks on {' and '.join(rep['devices'])}; "
              + ", ".join(f"{v} ms per example ({d})" for d, v in ms.items()))
        if rep["skipped"]:
            print(rep["skipped"])
        if rep["diff"] is not None:
            print("diff vs parent:", json.dumps(rep["diff"]))
    elif a.cmd == "assay":
        from .judge import assay
        from .custody import aggregate_only
        print(json.dumps(aggregate_only(assay(a.domain, a.machine, a.note)), indent=1)[:5000])
    elif a.cmd == "milestone":
        from .loop import MILESTONE_EVERY, lab_for, milestones
        from .custody import maybe_milestone
        lab = lab_for(a.domain, create=False)
        maybe_milestone(a.domain, lab, force=True, every=MILESTONE_EVERY)   # appends records; lab state untouched
        print(json.dumps(milestones(a.domain)[-1:], indent=1)[:5000])


if __name__ == "__main__":
    main()
