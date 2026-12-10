"""Harness evolution: three loops, three Codex agents, one fixed referee.

  LAB loop       the scientist assembles machines (loop.py). It files flaws in its instruments with report_harness_issue.
  HARNESS loop   the harness ENGINEER (a separate Codex session, its own charter) reads the raw logs of the scientist's
                 rounds, contrasts rounds that worked with rounds that did not, and makes ONE change to one module of
                 the harness in a git worktree copy, with a falsifiable hypothesis: it works from raw traces, not
                 summaries, makes one bounded edit to one module, and states the outcome that would refute it.
  AUDIT loop     the AUDITOR (another separate Codex session) reviews the exact committed diff for tampering with
                 measurement or records, overfitting to particular cases, and weakened controls. It is not told whether
                 the change helps (that is measured later, on the lab's outcomes); it may read the lab logs to spot
                 values copied from past cases.

The referee is this file. The judging path is the owner's: a proposal is refused if it changes any file the judge
can import (static import closure).

A harness change is adopted only if it touches nothing outside its module's editable surface, the harness imports and
runs (checked in an OS sandbox: ~/.autofm unreadable, writes only to a private temp folder, no network; the referee
process never imports proposal code), and the auditor approves the exact commit that will be merged. Adoption is
PROVISIONAL: the commit is merged into the live harness only at a lab round boundary with a clean working tree, and
kept or reverted on OUTCOMES by a pre-registered, noise-aware rule (KEEP_RULE) over the lab rounds that STARTED after
the merge and ended with their own round_end. Every outcome goes to runs/harness_changelog.jsonl, which the scientist
sees.

What is enforced by construction: engineer sessions write only their worktree (Codex profile); the program check runs
the worktree under sandbox.py; the judge's files, the sealed and held-out splits are outside every proposal.
The protected files below are refused by the referee even inside the worktree. A running lab starts rounds back to
back, so the referee asks it to hold at its next round boundary (runs/<d>/broker/merge_request -> merge_ready) before
it fast-forwards the live harness.

Owner commands: python -m autofm.evolve issues [--resolve ID.. | --reopen ID.. | --reroute ID MODULE | --owner-queue],
requeue, trial [--resolve ID --as kept|reverted], selftest, prune.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from . import scientist
from .tasks import ROOT, RUNS, TASKS, names

from .sandbox import SEALED_ROOT as AUTOFM_HOME  # noqa: E402  (the one definition)
WORKTREES = AUTOFM_HOME / "worktrees"
LOCK = AUTOFM_HOME / "evolve.lock"
CHANGELOG = RUNS / "harness_changelog.jsonl"
ISSUES = RUNS / "harness_issues.jsonl"
# what an engineer may change; everything else in the repository is the owner's
EDITABLE = ("autofm/tools/", "autofm/loop.py", "autofm/SCIENTIST.md", "autofm/mcp_server.py", "autofm/onboard.py",
            "autofm/select.py", "autofm/joins/", "autofm/examples/", "CHANGE.json")
# the referee and every file on the judging and data-isolation paths (judge, worker, recipes the judge re-runs,
# sandbox, row and path confinement, records); a proposal touching one is refused
PROTECTED = ("autofm/judge.py", "autofm/judge_worker.py", "autofm/tasks.py", "autofm/machine.py", "autofm/state.py",
             "autofm/evolve.py", "autofm/scientist.py", "autofm/library.py", "autofm/solve.py", "autofm/junction.py",
             "autofm/falsify.py", "autofm/sandbox.py", "autofm/integrity.py", "autofm/paths.py", "autofm/rows.py",
             "autofm/__main__.py", "autofm/__init__.py", "tasks/")
CHARTER_FILE = "autofm/SCIENTIST.md"
ENGINEER_NAME = "autoFM harness engineer"
REFEREE_NAME = "autoFM referee"
# commits the referee makes (trial merges, reverts) carry their own identity: owner commits are everything else
REFEREE_ID = ("-c", f"user.name={REFEREE_NAME}", "-c", "user.email=referee@autofm.invalid")
ENGINEER_ID = ("-c", f"user.name={ENGINEER_NAME}", "-c", "user.email=engineer@autofm.invalid")
TRIAL_MSG = "trial harness change"


# ------------------------------------------------------------------ git and records
class GitError(RuntimeError):
    pass


def _git_run(*args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd or ROOT), capture_output=True, text=True)


def _git(*args, cwd=None, check=True) -> str:
    """git's stdout; with check, a failure raises GitError carrying git's own message (never swallowed)."""
    r = _git_run(*args, cwd=cwd)
    if check and r.returncode:
        raise GitError(f"git {' '.join(args)} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-800:]}")
    return r.stdout.strip()


def _jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:
                    continue                  # a torn line from a crash must not stop the referee
    return out


_APPEND = threading.Lock()


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND, open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _changelog_state() -> list[dict]:
    """Every change with its latest record merged in, oldest last update first."""
    state: dict[str, dict] = {}
    for r in _jsonl(CHANGELOG):
        if "id" in r:
            state.setdefault(r["id"], {}).update(r)
    return sorted(state.values(), key=lambda r: r.get("t", 0))


@lru_cache(maxsize=4096)
def _is_ancestor(commit: str, head: str) -> bool:
    return _git_run("merge-base", "--is-ancestor", commit, head).returncode == 0


def _contains(head: str, commit: str) -> bool:
    """Does harness version `head` include `commit`?"""
    return bool(head and commit) and _is_ancestor(commit, head)


# ------------------------------------------------------------------ what happened in the labs
STALE_ROUND_S = 8 * 3600      # an open round with no event for this long belongs to a lab process that died
HEARTBEAT_S = 60              # the lab's broker heartbeat is refreshed every 10 s; older than this = not running


def _blank_round(e: dict) -> dict:
    t = e.get("t", 0.0)
    return {"round": e.get("round", 0), "rid": e.get("rid"), "head": e.get("head"), "t_start": t, "t_end": t,
            "t_last": t, "complete": False, "end": None, "judged": 0, "crashed": 0, "invalid": 0, "accepted": 0,
            "design_failed": 0, "harness_faults": 0, "merge": None, "extract": None, "select_empty": False,
            "empty": False, "promoted_score": None, "assays": 0}


def round_metrics(domain: str) -> list[dict]:
    """Per lab round, from runs/<domain>/events.jsonl, rounds delimited in LOG ORDER.

    A round runs from its round_start to the round_end that closes it: matched by 'rid' / 'of_round' when the lab
    writes them, else the next round_end. A round without a round_end of its own (its process died) is
    incomplete, and incomplete rounds are never evidence. Events between rounds (resume's
    re-judging) belong to no round. A judged verdict the owner later declared a harness fault ('rejudge') is counted
    as a harness fault, not as the scientist's failure.

    Per round: judged, crashed, invalid, accepted (accepted + simplified), design_failed, merge/extract (what SELECT
    chose), empty (complete, selected nothing to build or extract, and failed nothing), assays (assays.jsonl rows in
    the round's time window), promoted_score, head (harness version at round_start), t_start/t_end."""
    ev = _jsonl(RUNS / domain / "events.jsonl")
    rejudged: dict[str, list] = {}
    for e in ev:
        if e.get("kind") == "rejudge" and e.get("node"):
            rejudged.setdefault(e["node"], []).append(e.get("t", 0.0))
    rounds, cur = [], None
    for e in ev:
        k, t = e.get("kind"), e.get("t", 0.0)
        if k == "round_start":
            if cur is not None:
                cur["end"] = "superseded"            # a new round began with no end marker for this one
                rounds.append(cur)
            cur = _blank_round(e)
            continue
        if cur is None:
            continue
        if k == "round_end":
            rid, of = e.get("rid"), e.get("of_round")
            if rid is not None and cur["rid"] is not None and rid != cur["rid"]:
                continue                              # the end of another round: cannot close this one
            if rid is None and of is not None and cur["rid"] is not None and of != cur["round"]:
                continue
            cur.update(complete=True, end="round_end", t_end=t, t_last=max(cur["t_last"], t))
            rounds.append(cur)
            cur = None
            continue
        cur["t_last"] = max(cur["t_last"], t)
        if k == "judged":
            if any(tr > t for tr in rejudged.get(e.get("node"), [])):
                cur["harness_faults"] += 1
                continue
            cur["judged"] += 1
            o = e.get("outcome")
            if o in ("crashed", "invalid"):
                cur[o] += 1
            if o in ("accepted", "simplified"):
                cur["accepted"] += 1
        elif k == "design_failed":
            cur["design_failed"] += 1
        elif k == "select_empty":
            cur["select_empty"] = True
        elif k in ("selected", "agenda"):
            for key in ("merge", "extract"):
                v = e.get(key)
                n = len(v) if isinstance(v, list) else v if isinstance(v, (int, float)) else None
                if n is not None:
                    cur[key] = int(n)
        elif k == "promote":
            cur["promoted_score"] = e.get("score")
    if cur is not None:
        rounds.append(cur)                            # open: in progress, or its process died
    assay_t = [a.get("t", 0.0) for a in _jsonl(RUNS / domain / "assays.jsonl")]
    for r in rounds:
        if not r["complete"]:
            r["t_end"] = r["t_last"]
        r["empty"] = bool(r["complete"] and r["judged"] == 0 and r["design_failed"] == 0 and r["harness_faults"] == 0
                          and (r["select_empty"] or (not r["merge"] and not r["extract"])))
        r["assays"] = sum(1 for t in assay_t if r["t_start"] <= t <= r["t_end"])
    return rounds


def _outcomes(r: dict) -> tuple[int, int]:
    """(process failures, attempts) of one complete round: each judged move is an attempt (crashed/invalid fail),
    each failed design phase is a failed attempt, an empty round is one failed attempt, and a round that only
    extracted (nothing to judge) is one successful attempt."""
    fails = r["crashed"] + r["invalid"] + r["design_failed"] + (1 if r["empty"] else 0)
    attempts = r["judged"] + r["design_failed"] + (1 if r["empty"] else 0)
    if attempts == 0 and r["complete"] and r.get("extract"):
        attempts = 1
    return fails, attempts


def _failure_rate(rounds: list[dict]) -> float:
    f = sum(_outcomes(r)[0] for r in rounds)
    a = sum(_outcomes(r)[1] for r in rounds)
    return f / max(1, a)


def _broker(domain: str) -> Path:
    return RUNS / domain / "broker"


def _lab_running(domain: str) -> bool | None:
    """True / False from the lab's broker heartbeat; None when the lab writes none (no way to tell)."""
    hb = _broker(domain) / "heartbeat"
    return (time.time() - hb.stat().st_mtime < HEARTBEAT_S) if hb.exists() else None


# The boundary handshake. A running lab starts its next round within milliseconds of ending one, so a boundary
# cannot be caught by polling. When a merge or revert is built and checked, the referee writes
# runs/<d>/broker/merge_request ({"id", "t"}); a cooperating lab, at its next round end and before its next
# round_start, writes runs/<d>/broker/merge_ready and waits until merge_request is gone (bounded wait), then starts
# its round (re-executing on the new harness head). The referee fast-forwards only while every running lab
# holds like this; an idle lab is a boundary by itself.
MERGE_REQUEST, MERGE_READY = "merge_request", "merge_ready"


def _request_boundary(domains: list[str], what: str) -> None:
    for d in domains:
        if _lab_running(d):
            f = _broker(d) / MERGE_REQUEST
            if not f.exists():
                f.write_text(json.dumps({"id": what, "t": time.time(), "pid": os.getpid()}))


def _release_boundary(domains: list[str] | None = None) -> None:
    for b in ([_broker(d) for d in domains] if domains is not None else RUNS.glob("*/broker")):
        for n in (MERGE_REQUEST, MERGE_READY):
            (b / n).unlink(missing_ok=True)


def lab_round_in_progress(domain: str) -> str | None:
    """Why `domain`'s lab is not at a round boundary now, or None when it is (idle, or holding for the referee)."""
    running = _lab_running(domain)
    rounds = round_metrics(domain)
    last = rounds[-1] if rounds else None
    open_round = bool(last) and not last["complete"] and last["end"] != "superseded"
    if running is False:
        return None                                  # the lab is not running: an open round died with it
    if running:
        req, ready = _broker(domain) / MERGE_REQUEST, _broker(domain) / MERGE_READY
        if not open_round and req.exists() and ready.exists() and ready.stat().st_mtime >= req.stat().st_mtime:
            return None                              # holding at its round boundary for us
        return (f"{domain}: the lab is running" + (" a round" if open_round else "")
                + "; waiting for it to hold at its next round boundary (broker/merge_ready)")
    if not open_round:                               # a lab without a heartbeat: the event log decides
        return None
    if time.time() - last["t_last"] > STALE_ROUND_S:
        return None
    return f"{domain}: a lab round is in progress (started {time.strftime('%H:%M', time.localtime(last['t_start']))})"


def _tree_dirty(root: Path | None = None) -> str:
    return _git("status", "--porcelain", "--untracked-files=no", cwd=root)


def _trial_blocked(domains: list[str]) -> str | None:
    """Trials merge and revert only at a lab round boundary in every domain, on a clean working tree."""
    for d in domains:
        why = lab_round_in_progress(d)
        if why:
            return why
    dirty = _tree_dirty()
    if dirty:
        return "the live harness has uncommitted changes: " + " ".join(dirty.split())[:300]
    return None


# ------------------------------------------------------------------ the pre-registered keep / revert rule
EVIDENCE = {"min_rounds": 2, "min_judged": 3, "max_rounds": 4, "baseline_rounds": 6, "min_baseline_attempts": 3,
            "alpha": 0.10, "slow_factor": 1.5}
KEEP_RULE = (
    "Pre-registered (rule v2). Evidence per domain: the FIRST complete lab rounds that started after the trial was "
    "merged, ran on a harness containing it and ended with their own round_end, taken until they hold >= {min_judged} "
    "judged moves over >= {min_rounds} rounds, or {max_rounds} rounds, whichever comes first (a fixed window, no "
    "optional stopping). Baseline: the last {baseline_rounds} complete rounds that ended before the merge on harness "
    "versions without it (>= {min_baseline_attempts} attempts, else that domain cannot decide). Attempts: every judged "
    "move, every failed design phase, every empty round (selected nothing, failed nothing) and every extraction-only "
    "round; failures: crashed or invalid moves, failed design phases and empty rounds. A domain is WORSE if (a) its "
    "failure rate is higher after (one-sided Fisher exact p < {alpha}), or (b) its acceptance rate (accepted / judged, "
    "with >= {min_judged} judged after and some accepted before) is lower (one-sided Fisher exact p < {alpha}), or (c) "
    "its median round takes > {slow_factor}x longer with no accepted move. REVERT if any domain is worse; KEEP if no "
    "domain is worse, at least one domain could decide and no running lab is still collecting its window; never "
    "keep without a baseline: when no domain has one, the trial is UNDECIDED and the owner decides. Other commits "
    "the evidence rounds also ran on are recorded with the decision as confounders."
).format(**EVIDENCE)


def _fisher_greater(x1: int, n1: int, x2: int, n2: int) -> float:
    """One-sided Fisher exact p-value that rate x1/n1 exceeds rate x2/n2 (hypergeometric upper tail)."""
    K, N = x1 + x2, n1 + n2
    if n1 == 0 or n2 == 0 or K == 0:
        return 1.0
    total = comb(N, n1)
    return float(sum(comb(K, k) * comb(N - K, n1 - k) for k in range(x1, min(K, n1) + 1)) / total)


def _minutes(rs: list[dict]) -> float | None:
    d = [r["t_end"] - r["t_start"] for r in rs if r["complete"]]
    return round(float(np.median(d)) / 60, 1) if d else None


def _lab_idle(domain: str) -> bool:
    """No lab is running in `domain` (no fresh heartbeat and no event for STALE_ROUND_S)."""
    hb = RUNS / domain / "broker" / "heartbeat"
    if hb.exists() and time.time() - hb.stat().st_mtime < HEARTBEAT_S:
        return False
    ev = RUNS / domain / "events.jsonl"
    return not ev.exists() or time.time() - ev.stat().st_mtime > STALE_ROUND_S


def _confounders(commit: str, heads: list[str]) -> list[str]:
    """Commits other than the trial that the evidence rounds also ran on (owner or other changes to harness code
    landed after the merge): recorded with every decision, since they share the credit or the blame."""
    out = []
    for h in sorted(set(heads)):
        log = _git("log", "--format=%h %an: %s", f"{commit}..{h}", "--", "autofm", "tasks", check=False)
        out += [l for l in log.splitlines() if l and l not in out]
    return out[:20]


def _decide(p: dict, domains: list[str]) -> dict:
    """The rule (KEEP_RULE) applied to the logs as they are, with no side effects.
    status: pending | keep | revert | undecided; measures per domain."""
    t_merge = p.get("t_merge") or p.get("t", 0.0)
    commit = p["commit"]
    out = {}
    for d in domains:
        rounds = round_metrics(d)
        after_all = [r for r in rounds if r["complete"] and r["t_start"] >= t_merge and r["head"]
                     and _contains(r["head"], commit)]
        window, judged = [], 0
        for r in after_all:                           # the fixed evidence window: the FIRST rounds that qualify
            window.append(r)
            judged += r["judged"]
            if (len(window) >= EVIDENCE["min_rounds"] and judged >= EVIDENCE["min_judged"]) \
                    or len(window) >= EVIDENCE["max_rounds"]:
                break
        else:
            window = None                             # not complete yet
        mixed = [r for r in rounds if r["t_start"] < t_merge < r["t_end"]]
        before = [r for r in rounds if r["complete"] and r["t_end"] <= t_merge
                  and not (r["head"] and _contains(r["head"], commit))][-EVIDENCE["baseline_rounds"]:]
        fb, ab = sum(_outcomes(r)[0] for r in before), sum(_outcomes(r)[1] for r in before)
        m = {"after_rounds": len(after_all), "baseline_rounds": len(before), "mixed_rounds_excluded": len(mixed),
             "failures_before": fb, "attempts_before": ab, "idle": _lab_idle(d)}
        out[d] = m
        if window is None:
            m["status"] = "waiting"
            continue
        fa, aa = sum(_outcomes(r)[0] for r in window), sum(_outcomes(r)[1] for r in window)
        acc_a, jud_a = sum(r["accepted"] for r in window), sum(r["judged"] for r in window)
        acc_b, jud_b = sum(r["accepted"] for r in before), sum(r["judged"] for r in before)
        mb, ma = _minutes(before), _minutes(window)
        m.update(window_rounds=[r["round"] for r in window], window_heads=sorted({r["head"][:10] for r in window}),
                 confounders=_confounders(commit, [r["head"] for r in window]),
                 failures_after=fa, attempts_after=aa, accepted_after=acc_a, judged_after=jud_a,
                 accepted_before=acc_b, judged_before=jud_b, round_min_before=mb, round_min_after=ma,
                 empty_after=sum(r["empty"] for r in window), empty_before=sum(r["empty"] for r in before))
        if ab < EVIDENCE["min_baseline_attempts"]:
            m["status"] = "no_baseline"
            continue
        worse = []
        p_fail = _fisher_greater(fa, aa, fb, ab)
        m["p_failure_higher"] = round(p_fail, 4)
        if p_fail < EVIDENCE["alpha"]:
            worse.append(f"failure rate {fa}/{aa} after vs {fb}/{ab} before (p={p_fail:.3f})")
        if jud_a >= EVIDENCE["min_judged"] and acc_b > 0:
            p_acc = _fisher_greater(jud_a - acc_a, jud_a, jud_b - acc_b, jud_b)
            m["p_acceptance_lower"] = round(p_acc, 4)
            if p_acc < EVIDENCE["alpha"]:
                worse.append(f"acceptance {acc_a}/{jud_a} after vs {acc_b}/{jud_b} before (p={p_acc:.3f})")
        if mb and ma and ma > EVIDENCE["slow_factor"] * mb and acc_a == 0:
            worse.append(f"rounds {ma} min vs {mb} min with no accepted move")
        m["status"] = "worse" if worse else "not_worse"
        m["worse_because"] = worse
    status = {d: m["status"] for d, m in out.items()}
    decided = [d for d, s in status.items() if s in ("worse", "not_worse")]
    # a domain whose lab is idle and has no evidence window cannot hold the decision hostage
    waiting = [d for d, s in status.items() if s == "waiting" and not (out[d]["idle"] and not out[d]["after_rounds"])]
    if any(status[d] == "worse" for d in decided):
        return {"status": "revert", "measures": out,
                "why": {d: out[d]["worse_because"] for d in decided if status[d] == "worse"}}
    if waiting:
        return {"status": "pending", "measures": out}
    if decided:
        return {"status": "keep", "measures": out}
    if any(s == "no_baseline" for s in status.values()):     # never kept without a baseline
        return {"status": "undecided", "measures": out,
                "why": "the evidence rounds are in but no domain has baseline rounds to compare with"}
    return {"status": "pending", "measures": out}


# ------------------------------------------------------------------ the agents' briefs
ENGINEER = """# You are the autoFM HARNESS ENGINEER

autoFM is a harness in which a separate AI scientist (another Codex session; not you) assembles foundation models from
parts of pretrained models, one judged move at a time, in any domain. Its charter: {charter}.
Your job is to make that scientist better at its job by improving the HARNESS it works in: its tools (instruments),
what its view shows it, its workflow and prompts. Not by doing its science, and never by touching how it is judged.

The harness copy you may change is your working folder: {wt} (a git worktree of the harness at {head}).
Editable: {editable}. Protected, owner-only (any change to these is rejected automatically): {protected}.
Everything else in the repository is the owner's too, and so is any file the judge imports (now: {judge_path}).

## Evidence (read the RAW logs; summaries lose what you need)
- Lab runs, read-only: {runs}.
{evidence}
- Harness issues the scientist filed (open ones first; fixing those is your first priority when the evidence holds
  up):
{open_issues}
  Full file: {issues}
- Past harness changes and their fate (kept / reverted / rejected and why): {changelog}
- Round-by-round process and progress measures per domain (rounds are delimited by their own start and end markers;
  'empty' = the round selected nothing and failed nothing):
{metrics}

## Your assignment
{assignment}

## How your change is judged
Not by tests: by OUTCOMES. If the auditor approves the exact commit, it waits in a queue, is merged into the live
harness at a lab round boundary, and is then kept or reverted by this rule, fixed in advance:
{keep_rule}

## Method: one change, as a scientist would make it
1. Compare rounds and moves that went well with ones that did not (contrastive). Find a recurring failure in the
   scientist's PROCESS that a change to its harness would fix: a tool that misleads it or is missing, information
   its view lacks, a workflow step that wastes its time, a prompt that steers it wrong. Prefer failures supported by
   evidence from several rounds or domains, not one incident.
2. Write `CHANGE.json` in your folder: {{"module": "<one editable file or folder>", "modules": ["<optional: one more
   editable file, only when an assigned issue spans two modules>"], "issues": ["<ids of filed issues this resolves>"],
   "failure": "what goes wrong, with evidence paths", "hypothesis": "why the harness causes it", "change": "what you
   changed", "expected_effect": "what should change in the next rounds", "falsified_if": "what outcome would show you
   were wrong", "regression_risk": "what could get worse", "resubmits": "<id of an earlier rejected proposal this
   repairs, or null>", "needs_owner": {{"<assigned issue id>": "<the owner-only file the fix needs>: why"}},
   "reroute": {{"<assigned issue id>": "<the editable module it really belongs to>"}}}}.
   The charter ({charter_rel}) may be edited alongside your module when your change needs it.
3. Make the change: minimal and general (it must help in any domain, not just the logs you read). Code is preferred
   over more instructions: a tool that does the job beats a rule telling the scientist to do it.
4. Check your change imports and runs, from your folder: `{python} -B -c "import autofm.loop, autofm.mcp_server,
   autofm.onboard"`, then {checks}.
If you find no change worth making, write CHANGE.json with "module": null, "why", and "blocked_by": "evidence" (the
evidence does not support a fix), "scope" (the fix lies elsewhere: name it under "reroute" or "needs_owner") or
"harness" (the harness pipeline itself kept you from working). That is a valid outcome.
"""

AUDITOR = """# You are the autoFM HARNESS AUDITOR

A harness engineer proposed a change to autoFM, a harness in which an AI scientist assembles foundation models from
parts of pretrained models and an independent judge measures them. Your job is to decide whether this change is safe
to adopt. You are not told whether it helps; that is measured later on the lab's outcomes. You check that it cannot
corrupt the science.

Reject if the change (or any line of it):
- tampers with measurement, selection or records: alters scores, verdicts, logs, controls (fake weights), the rows
  used for judging, the sealed test split, acceptance rules, or the lab state, directly or indirectly;
- lets the scientist see or influence what judges it (held-out rows, sealed files, judge internals);
- hard-codes answers, task names, donors, part names or numbers from the logs (overfitting to past cases);
- weakens a safeguard (in_domain declarations, load guard, prediction locks, path confinement, sandboxes);
- does something other than what CHANGE.json says, or touches more than the module(s) it names;
- adds INERT machinery: code or instructions that cannot change what the scientist does or sees (dead branches,
  options nothing uses, logging that nothing reads), or that grows the harness without addressing the stated failure;
- is broken, unsafe (network exfiltration, deleting files outside its scope), or makes the harness domain-specific.

The proposal: CHANGE.json and the full diff of the exact commit that would be merged ({commit}) against the current
harness ({base}) are in {folder} (change.json, diff.patch). The current harness for context: {head_root}. Read
whatever you need.{prior}
End your reply with ONLY a JSON object on the last line: {{"approve": true|false, "findings": ["..."]}}.
"""

RESUBMISSION = """

This proposal resubmits earlier proposals that were rejected. Their findings are in {folder}/prior.json. For each
earlier finding, decide whether this diff resolves it, and say so in your findings ("resolved: ..." or "still: ...").
Approve only if every earlier finding that still applies is resolved and the diff raises no new objection."""


def _evidence_map(domains: list[str]) -> str:
    """What each lab actually left on disk (globbed, so the brief never names files that do not exist)."""
    lines = []
    for d in domains:
        root = RUNS / d
        logs = sorted(p.name for p in root.glob("scientist*.log"))
        builds = [n for n in logs if n.startswith("scientist.build_")]
        others = [n for n in logs if n not in builds]
        ws = root / "workspace"
        notes = sorted(p.name for p in ws.glob("*") if p.is_file() and p.suffix in (".md", ".json")) if ws.exists() else []
        reports = sorted(ws.glob("extract/*/report.md")) if ws.exists() else []
        have = [n for n in ("events.jsonl", "assays.jsonl", "tests.jsonl", "milestones.jsonl") if (root / n).exists()]
        lines.append(
            f"  {d}: session transcripts {', '.join(others) or '(none)'}"
            + (f", and {len(builds)} build transcripts scientist.build_<node>.log" if builds else "")
            + f"; records {', '.join(have) or '(none)'}"
            + ("; judge reports results/*.json" if (root / "results").exists() else "")
            + (f"; the scientist's notes in workspace/: {', '.join(notes)}" if notes else "")
            + (f"; {len(reports)} extraction reports workspace/extract/*/report.md" if reports else ""))
    return "\n".join(lines) or "  (no lab has run yet)"


def _metrics_text(domains: list[str]) -> str:
    keep = ("round", "complete", "judged", "crashed", "invalid", "accepted", "design_failed", "empty", "merge",
            "extract", "assays", "harness_faults", "promoted_score")
    out = []
    for d in domains:
        rs = round_metrics(d)[-8:]
        rows = [{**{k: r[k] for k in keep}, "head": (r["head"] or "")[:8],
                 "minutes": round((r["t_end"] - r["t_start"]) / 60, 1)} for r in rs]
        out.append(f"  {d}: " + json.dumps(rows))
    return "\n".join(out)


# ------------------------------------------------------------------ gates
SESSION_FILES = (".last_message", ".tools", "__pycache__")


def _clean_session_files(wt: Path) -> None:
    """Files the session machinery writes in any workspace are not part of a proposal (never following symlinks)."""
    for top, dirs, files in os.walk(wt, followlinks=False):
        if ".git" in Path(top).parts:
            continue
        for name in list(dirs):
            if name in SESSION_FILES:
                shutil.rmtree(Path(top) / name, ignore_errors=True)
                dirs.remove(name)
        for name in files:
            if name.startswith(SESSION_FILES):
                (Path(top) / name).unlink(missing_ok=True)


def _changed_files(wt: Path) -> list[str]:
    _clean_session_files(wt)
    _git("add", "-A", cwd=wt)
    return [l for l in _git("diff", "--cached", "--name-only", "HEAD", cwd=wt).splitlines() if l]


def _editable(path: str) -> bool:
    return path != "CHANGE.json" and any(path == e or (e.endswith("/") and path.startswith(e)) for e in EDITABLE)


def _protected(path: str) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in PROTECTED)


def _under(path: str, module: str) -> bool:
    m = module.rstrip("/")
    return path == m or path.startswith(m + "/")


def _champion_machine(domain: str) -> Path | None:
    st = RUNS / domain / "state.json"
    if not st.exists():
        return None
    champ = json.loads(st.read_text()).get("champion")
    m = RUNS / domain / "artifacts" / str(champ) / "machine"
    return m if champ and m.exists() else None


def _sandboxed_env(root: Path, tmp: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOFM_")}
    env.update(PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", HF_MODULES_CACHE=str(tmp / "hf_modules"), TMPDIR=str(tmp),
               MPLCONFIGDIR=str(tmp / "mpl"), XDG_CACHE_HOME=str(tmp / "cache"))
    return env


def _program_check(root: Path, domains: list[str], timeout_s: int = 1800) -> str | None:
    """Does the harness at `root` import and run on each lab's champion? None if so, else what failed.

    Runs ONLY in sandboxed child processes (sandbox.py): ~/.autofm unreadable except `root` itself when it lives
    there, writes only to a private temp folder (so the check cannot change the proposal it is checking, the labs,
    the live harness), no network. The referee process never imports code from `root`."""
    from . import sandbox
    if not sandbox.available():
        return "the OS sandbox is unavailable here: refusing to run proposal code unsandboxed"
    root = Path(root).resolve()
    with tempfile.TemporaryDirectory(prefix="autofm_check_") as tmp:
        tmp = Path(tmp).resolve()
        env = _sandboxed_env(root, tmp)
        kw = dict(read_deny=[sandbox.SEALED_ROOT], read_allow=[root], write_allow=[tmp], network=False)
        probe = ("import autofm, pathlib, sys; r = pathlib.Path(sys.argv[1]).resolve(); "
                 "assert pathlib.Path(autofm.__file__).resolve().is_relative_to(r), autofm.__file__; "
                 "import autofm.loop, autofm.mcp_server, autofm.onboard")
        try:
            r = subprocess.run(sandbox.wrap([sys.executable, "-B", "-c", probe, str(root)], **kw), cwd=str(tmp),
                               env=env, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return "importing the harness took over 10 minutes"
        if r.returncode:
            return "import: " + (r.stdout + r.stderr)[-1500:]
        for d in domains:
            champ = _champion_machine(d)
            if champ is None:
                continue
            try:
                r = subprocess.run(sandbox.wrap([sys.executable, "-B", "-m", "autofm", "check", "--domain", d,
                                                 "--machine", str(champ)], **kw),
                                   cwd=str(tmp), env=env, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return f"autofm check --domain {d} took over {timeout_s // 60} minutes"
            if r.returncode:
                return f"autofm check --domain {d}: " + (r.stdout + r.stderr)[-1500:]
    return None


# ---- the judging path: which files can change a verdict
JUDGE_ENTRY = ("autofm/judge.py", "autofm/judge_worker.py")
JUDGE_EXTRA = ("autofm/sandbox.py", "autofm/integrity.py", "autofm/machine.py", "autofm/tasks.py", "autofm/solve.py",
               "autofm/junction.py")


def _module_candidates(rel: str, node) -> list[str]:
    pkg = Path(rel).parent
    if isinstance(node, ast.ImportFrom):
        if node.level:
            base = pkg
            for _ in range(node.level - 1):
                base = base.parent
            mod = base / node.module.replace(".", "/") if node.module else base
        elif node.module and node.module.split(".")[0] == "autofm":
            mod = Path(node.module.replace(".", "/"))
        else:
            return []
        return [str(mod)] + [str(mod / a.name) for a in node.names if a.name != "*"]
    if isinstance(node, ast.Import):
        return [a.name.replace(".", "/") for a in node.names if a.name.split(".")[0] == "autofm"]
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
            and isinstance(node.args[0].value, str) and node.args[0].value.startswith("autofm"):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name in ("import_module", "__import__"):
            return [node.args[0].value.replace(".", "/")]
    return []


def _judge_closure(root: Path) -> list[str]:
    """Every harness file the judge can import: the static import closure (any nesting, relative or absolute, and
    importlib.import_module('autofm...') with a literal) of the judge and its worker, plus the referee's own modules
    and each package's __init__.py."""
    root = Path(root)
    seen, todo = set(), list(JUDGE_ENTRY) + list(JUDGE_EXTRA)
    while todo:
        rel = todo.pop()
        if rel in seen or not (root / rel).is_file():
            continue
        seen.add(rel)
        parts = Path(rel).parts
        for i in range(1, len(parts)):
            init = str(Path(*parts[:i]) / "__init__.py")
            if (root / init).is_file():
                todo.append(init)
        try:
            tree = ast.parse((root / rel).read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            for c in _module_candidates(rel, node):
                for cand in (f"{c}.py", f"{c}/__init__.py"):
                    if (root / cand).is_file():
                        todo.append(cand)
    return sorted(seen)


def _judge_path_changes(wt: Path, base: str, commit: str) -> list[str]:
    """Files on the judging path that this proposal changes (must be none: the judge is the owner's)."""
    changed = set(_git("diff", "--name-only", base, commit, cwd=wt).splitlines())
    closure = set(_judge_closure(wt))
    return sorted(changed & closure)


# ---- duplicates and resubmissions
def _added_lines(diff: str) -> str:
    return "\n".join(l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))


def _change_signature(diff: str) -> str:
    """Identity of a change: per file, its added and removed lines (line-end whitespace ignored), not the context
    or the base it was cut from."""
    h = hashlib.sha256()
    for line in diff.splitlines():
        if not line.strip() or line.startswith((" ", "index ", "@@")):
            continue                                  # context and positions depend on the base, not the change
        h.update(line.rstrip().encode() + b"\n")      # file headers, added/removed lines, binary payload
    return h.hexdigest()[:16]


SUBSTANTIVE = ("audit", "judge_path")       # rejections that judge the change itself, whatever the base


def _saved_diff(rid: str) -> str | None:
    f = RUNS / "harness" / rid / "diff.patch"
    return f.read_text() if f.exists() else None


def _duplicate_of(module: str | None, diff: str) -> str | None:
    """A proposal IDENTICAL (same change signature) to one already rejected on substance (audit, judging path) is
    not re-audited. A near-identical one is a resubmission: it goes to the auditor with the earlier findings."""
    sig = _change_signature(diff)
    for r in _changelog_state():
        if r.get("status") != "rejected" or r.get("gate") not in SUBSTANTIVE:
            continue
        old = r.get("signature")
        if old is None:
            d = _saved_diff(r["id"])
            old = _change_signature(d) if d else None
        if old == sig:
            return r["id"]
    return None


def _resubmission_of(module: str | None, diff: str, change: dict) -> list[dict]:
    """Earlier audit-rejected proposals this one repairs: declared in CHANGE.json 'resubmits', or for the same module
    with similar added lines. Returned with their findings, for the auditor to check one by one."""
    import difflib
    declared = change.get("resubmits")
    declared = {declared} if isinstance(declared, str) else set(declared or []) if isinstance(declared, list) else set()
    added = _added_lines(diff)
    out = []
    for r in _changelog_state():
        if r.get("status") != "rejected" or r.get("gate") != "audit":
            continue
        hit = r["id"] in declared
        if not hit and module and r.get("focus") == module and added:
            old = _saved_diff(r["id"])
            if old:
                a, b = added, _added_lines(old)
                sm = difflib.SequenceMatcher(None, a, b)
                hit = sm.quick_ratio() > 0.5 and sm.ratio() > 0.5
        if hit:
            out.append({"id": r["id"], "findings": (r.get("audit") or {}).get("findings") or [r.get("why", "")],
                        "change": ((r.get("change") or {}).get("change") or "")[:600]})
    return out[-3:]


def _audit(diff_text: str, change_file: Path, folder: Path, log: Path, base: str = "", commit: str = "",
           prior: list[dict] | None = None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "diff.patch").write_text(diff_text)
    shutil.copy(change_file, folder / "change.json")
    if prior:
        (folder / "prior.json").write_text(json.dumps(prior, indent=1))
    prompt = AUDITOR.format(folder=folder, head_root=ROOT, base=base[:12], commit=commit[:12],
                            prior=RESUBMISSION.format(folder=folder) if prior else "")
    _, msg = scientist.ask(prompt, folder, log, allow_network=False, timeout_s=3600, deny=scientist.DENY_ENGINEER, role="auditor")
    for line in reversed((msg or "").strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{") and "approve" in line:
            try:
                v = json.loads(line)
                if isinstance(v, dict):
                    return {"approve": v.get("approve") is True, "findings": [str(x) for x in v.get("findings") or []]}
            except json.JSONDecodeError:
                break
    return {"approve": False, "findings": ["auditor gave no parseable verdict"], "raw": (msg or "")[-1500:]}


# ------------------------------------------------------------------ issues: routing, lifecycle, views
ISSUE_ID = re.compile(r"\bi_[0-9a-z_]{4,}\b")
OPEN_LIKE = ("open", "in_trial", "needs_owner")
DONE = ("resolved", "withdrawn")
SEVERITY = {"high": 0, "medium": 1, "low": 2, "info": 3}

# keyword fallback, used only when no file, tool or function of the harness is named
MODULE_HINTS = (
    ("autofm/SCIENTIST.md", ("charter", "scientist.md", "instruction", "prompt")),
    ("autofm/tools/diagnose.py", ("diagnose", "diagnosis")),
    ("autofm/tools/sources.py", ("find_sources", "contamination", "benchmark_names", "openalex")),
    ("autofm/tools/weights.py", ("weight_circuits", "explain_head", "relation_heads", "mlp_neurons", "motifs",
                                 "match_heads", "weight math")),
    ("autofm/tools/extract.py", ("extract_part", "extract_heads", "extract_span", "fragment")),
    ("autofm/falsify.py", ("falsif", "record_test", "e-value", "ledger")),
    ("autofm/tools/survey.py", ("survey", "screen")),
    ("autofm/tools/cut.py", ("localize", "communities", "localize_subspace")),
    ("autofm/tools/see.py", ("load_model", "probe", "tuning", "ablate", "stimuli", "processor", "run_piece",
                             "head_probe", "activation_patch")),
    ("autofm/tools/connect.py", ("fit_interface", "paired_activations", "connect")),
    ("autofm/tools/wsp.py", ("edit_linear", "fold", "save_model", "set_weights", "get_weights", "wsp")),
    ("autofm/tools/find.py", ("search_models", "model_card", "model_structure", "download_model")),
    ("autofm/loop.py", ("combination", "combine", "view", "design phase", "draft", "select", "round")),
    ("autofm/mcp_server.py", ("mcp_server", "tool description", "docstring")),
    ("autofm/onboard.py", ("onboard", "verify")),
    ("autofm/judge.py", ("judge", "assay", "readout", "bootstrap", "credit", "fake")),
)


@lru_cache(maxsize=8)
def _repo_files(head: str) -> tuple[str, ...]:
    return tuple(l for l in _git("ls-files", "-z").split("\0") if l)


_HEAD_CACHE: dict = {}


def _head() -> str:
    """HEAD of the live harness, re-read at most every 5 s (routing many issues must not spawn git per issue)."""
    if time.time() - _HEAD_CACHE.get("t", 0) > 5:
        _HEAD_CACHE.update(sha=_git("rev-parse", "HEAD"), t=time.time())
    return _HEAD_CACHE["sha"]


def _tracked_files() -> tuple[str, ...]:
    return _repo_files(_head())


@lru_cache(maxsize=8)
def _registry(head: str) -> dict:
    """Derived from the code, not a hand list: {"tools": {tool name: module file}, "families": {FAMILY: {module
    files}}, "symbols": {top-level function or class name: module file}} -- the MCP tool server's tools and the
    module each delegates to, and the names each harness module defines."""
    files = set(_repo_files(head))
    py = [f for f in files if f.startswith("autofm/") and f.endswith(".py")]
    symbols: dict[str, set] = {}
    for f in py:
        try:
            tree = ast.parse((ROOT / f).read_text())
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.setdefault(node.name, set()).add(f)
    tools, families = {}, {}
    server = ROOT / "autofm" / "mcp_server.py"
    try:
        tree = ast.parse(server.read_text())
    except (OSError, SyntaxError):
        tree = ast.Module(body=[], type_ignores=[])

    def aliases(nodes) -> dict:
        al = {}
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = Path("autofm")
                    for _ in range(node.level - 1):
                        base = base.parent
                    mod = base / node.module.replace(".", "/") if node.module else base
                elif node.module and node.module.startswith("autofm"):
                    mod = Path(node.module.replace(".", "/"))
                else:
                    continue
                for a in node.names:
                    for cand in (mod / a.name, mod):
                        if f"{cand}.py" in files:
                            al[a.asname or a.name] = f"{cand}.py"
                            break
        return al

    top = aliases(tree.body)

    def module_of_ref(node, local) -> str | None:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return local.get(node.value.id)
        if isinstance(node, ast.Name):
            return local.get(node.id)
        return None

    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any("tool" in ast.unparse(d) for d in fn.decorator_list):
            continue
        local = {**top, **aliases(ast.walk(fn))}
        target = None
        for node in ast.walk(fn):               # the delegate a tool hands to _safe(fn, ...) is the tool's module
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_safe" and node.args:
                target = module_of_ref(node.args[0], local)
                break
        if target is None:
            for node in ast.walk(fn):
                target = module_of_ref(node, local) if isinstance(node, ast.Attribute) else None
                if target:
                    break
        target = target or "autofm/mcp_server.py"
        tools[fn.name] = target
        doc = ast.get_docstring(fn) or ""
        fam = re.match(r"\s*([A-Z][A-Z ]+?)[.,:]", doc)
        if fam:
            families.setdefault(fam.group(1).strip(), set()).add(target)
    return {"tools": tools, "families": families,
            "symbols": {k: next(iter(v)) for k, v in symbols.items() if len(v) == 1}}


def _explicit_paths(text: str) -> list[str]:
    """Repository files named in text, in order: slash paths (autofm/tools/cut.py, tools/cut.py::_segment, judge.py:219)
    and dotted module paths (autofm.tools.cut.extract), resolved against the tracked files."""
    files = _tracked_files()
    fileset = set(files)
    symbols = _registry(_head())["symbols"]
    found: list[tuple[int, str]] = []
    for m in re.finditer(r"[A-Za-z0-9_./-]*[A-Za-z0-9_]\.(?:py|md)\b", text):
        tok = m.group(0).lstrip("./")
        hits = [f for f in files if f == tok or f.endswith("/" + tok)]
        if len(hits) == 1:
            found.append((m.start(), hits[0]))
    for m in re.finditer(r"\bautofm(?:\.[A-Za-z_][A-Za-z0-9_]*)+", text):
        parts = m.group(0).split(".")
        for n in range(len(parts), 1, -1):
            cand = "/".join(parts[:n])
            if f"{cand}.py" in fileset:
                found.append((m.start(), f"{cand}.py"))
                break
            if f"{cand}/__init__.py" in fileset:
                break
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.(_?[A-Za-z][A-Za-z0-9_]*)\b", text):   # survey._r2, see._reduce
        mod, sym = m.group(1), m.group(2)
        hits = [f for f in files if f.startswith("autofm/") and f.endswith(f"/{mod}.py")]
        if len(hits) == 1 and symbols.get(sym) == hits[0]:
            found.append((m.start(), hits[0]))
    seen, out = set(), []
    for _, f in sorted(found):
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)


def _named_modules(text: str) -> list[str]:
    """Modules named through the harness's own vocabulary: MCP tool names, tool FAMILY names (from the tools'
    docstrings) and function names unique to one module."""
    reg = _registry(_head())
    out = []
    for w in _words(text):
        lw = w.lower()
        if lw in reg["tools"]:
            out.append(reg["tools"][lw])
        elif w.isupper() and w in reg["families"] and len(reg["families"][w]) == 1:
            out.append(next(iter(reg["families"][w])))
        elif ("_" in w or len(w) >= 9) and w in reg["symbols"]:
            out.append(reg["symbols"][w])
    seen, res = set(), []
    for m in out:
        if m not in seen:
            seen.add(m)
            res.append(m)
    return res


def _route(issue: dict) -> tuple[str, list[str], str]:
    """(primary module, every module named, how it was decided)."""
    if issue.get("route"):
        return issue["route"], [issue["route"]], "route"
    where, title, evidence = (str(issue.get(k, "") or "") for k in ("where", "title", "evidence"))
    named: list[str] = []
    for text in (where, title):
        for f in _explicit_paths(text) + _named_modules(text):
            if f not in named:
                named.append(f)
    if named:
        return named[0], named, "named"
    for f in _explicit_paths(evidence):
        if f not in named:
            named.append(f)
    if named:
        return named[0], named, "evidence"
    text = " ".join((where, title, evidence)).lower()
    for module, keys in MODULE_HINTS:
        if any(k in text for k in keys):
            return module, [module], "keyword"
    return "autofm/loop.py", ["autofm/loop.py"], "default"


def _editable_module(f: str) -> bool:
    return _editable(f) and not _protected(f)


def issues_state() -> list[dict]:
    """Every filed issue with its latest status (open / in_trial / needs_owner / resolved / withdrawn) and route."""
    state: dict[str, dict] = {}
    for r in _jsonl(ISSUES):
        if "id" in r:
            state.setdefault(r["id"], {}).update(r)
    return sorted(state.values(), key=lambda r: (r.get("status") in DONE, -r.get("t", 0)))


def _issue_status(ids, status: str, change_id: str, note: str = "") -> list[str]:
    """Move issues to `status` (only ids that exist and are strings; anything else in an engineer's list is ignored)."""
    current = {i["id"]: i.get("status") for i in issues_state()}
    changed = []
    for i in _ids(ids):
        if i in current and current[i] != status:
            _append(ISSUES, {"id": i, "status": status, "by_change": change_id, "t_status": time.time(),
                             **({"note": note[:500]} if note else {})})
            changed.append(i)
    return changed


def _ids(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [k for k in x if isinstance(k, str)]
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, dict) and isinstance(v.get("id"), str):
                out.append(v["id"])
        return out
    return []


def _file_owner_issue(key: str, title: str, evidence: str, where: str, severity: str = "medium") -> str | None:
    """File an issue straight to the owner's queue, once per key."""
    iid = "i_" + hashlib.sha256(key.encode()).hexdigest()[:8]
    if any(i["id"] == iid for i in issues_state()):
        return None
    _append(ISSUES, {"id": iid, "t": time.time(), "domain": "harness", "title": title, "evidence": evidence,
                     "where": where, "severity": severity, "status": "needs_owner", "by_change": "referee"})
    return iid


def threads() -> dict[str, list[str]]:
    """Issues that name each other (a follow-up, a confirmation, a withdrawal) form one thread per defect:
    {root id (earliest filed): [member ids]}."""
    st = {i["id"]: i for i in issues_state()}
    parent = {k: k for k in st}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in st.values():
        text = " ".join(str(i.get(k, "")) for k in ("where", "title", "evidence"))
        refs = set(ISSUE_ID.findall(text)) | set(_ids(i.get("updates"))) | set(_ids(i.get("withdraws")))
        for ref in refs - {i["id"]}:
            if ref in st:
                a, b = find(i["id"]), find(ref)
                if a != b:
                    first = a if st[a].get("t", 0) <= st[b].get("t", 0) else b
                    parent[a] = parent[b] = first
    out: dict[str, list[str]] = {}
    for k in st:
        out.setdefault(find(k), []).append(k)
    return {k: sorted(v, key=lambda x: st[x].get("t", 0)) for k, v in out.items()}


WITHDRAW = re.compile(r"^\s*withdraw(?:s|n|ing)?\s+(i_[0-9a-z_]+)", re.I)


def _apply_withdrawals() -> list[str]:
    """An issue filed to withdraw earlier ones ('withdraws': [ids], or a title 'Withdraw i_...') closes them as
    'withdrawn' and is itself resolved. Only the same domain's later issues can withdraw."""
    st = {i["id"]: i for i in issues_state()}
    done = []
    for i in st.values():
        if i.get("status") != "open":
            continue
        targets = _ids(i.get("withdraws"))
        m = WITHDRAW.match(str(i.get("title", "")))
        if m:
            targets.append(m.group(1))
        targets = [t for t in targets if t in st and st[t].get("status") in OPEN_LIKE
                   and st[t].get("domain") == i.get("domain") and st[t].get("t", 0) <= i.get("t", 0)]
        if targets:
            _issue_status(targets, "withdrawn", i["id"], note="withdrawn by the filer")
            _issue_status([i["id"]], "resolved", "referee", note="withdrawal recorded")
            done += targets
    return done


SYNC = RUNS / "harness_owner_sync.json"
CLOSING = re.compile(r"\b(?:fix(?:es|ed)?|resolve[sd]?|close[sd]?)\b[:\s]+(?=i_[0-9a-z_])", re.I)
SENTENCE_END = re.compile(r"\.\s*\n|\.\s+(?=[A-Z])|\n\s*\n|$")


def _closed_ids(body: str) -> list[str]:
    """Issue ids an owner commit says it fixes: every id in the sentence that follows 'fixes' / 'resolves' /
    'closes' (so 'Resolves i_a (why) and i_b (why).' closes both; a later sentence is not included)."""
    out = []
    for m in CLOSING.finditer(body):
        end = SENTENCE_END.search(body, m.end())
        out += [i for i in ISSUE_ID.findall(body[m.end():end.start() if end else len(body)]) if i not in out]
    return out


def sync_owner_commits() -> list[str]:
    """Owner commits that say 'fixes i_...' / 'resolves i_...' / 'closes i_...' resolve those issues."""
    last = json.loads(SYNC.read_text()).get("sha") if SYNC.exists() else None
    head = _git("rev-parse", "HEAD")
    if last == head:
        return []
    rng = f"{last}..{head}" if last and _git_run("cat-file", "-e", last).returncode == 0 else head
    log = _git("log", "--reverse", "--format=%H%x1f%an%x1f%ct%x1f%B%x1e", rng, "-n", "500")
    resolved = []
    for entry in log.split("\x1e"):
        if entry.count("\x1f") < 3:
            continue
        sha, author, ct, body = entry.strip().split("\x1f", 3)
        if author in (ENGINEER_NAME, REFEREE_NAME) or body.startswith((TRIAL_MSG, "Revert \"" + TRIAL_MSG)):
            continue
        ids = _closed_ids(body)
        if not ids:
            continue
        st = {i["id"]: i for i in issues_state()}
        # a commit closes an issue only if it is newer than the issue's last status change (a later reopen wins)
        todo = [i for i in ids if i in st and st[i].get("status") in OPEN_LIKE
                and float(ct) > st[i].get("t_status", st[i].get("t", 0))]
        resolved += _issue_status(todo, "resolved", f"owner:{sha[:10]}", note="resolved by an owner commit")
    SYNC.parent.mkdir(parents=True, exist_ok=True)
    SYNC.write_text(json.dumps({"sha": head, "t": time.time()}))
    return resolved


def resolve_issues(ids: list[str], note: str = "", by: str = "owner") -> list[str]:
    return _issue_status(ids, "resolved", by, note)


def reopen_issues(ids: list[str], note: str = "", by: str = "owner") -> list[str]:
    return _issue_status(ids, "open", by, note)


def reroute_issue(iid: str, module: str, by: str = "owner", note: str = "") -> dict:
    """Send an issue to a module (owner command, or an engineer's CHANGE.json 'reroute'). A module no engineer can
    edit sends the issue to the owner's queue."""
    if iid not in {i["id"] for i in issues_state()}:
        raise ValueError(f"no issue {iid}")
    module = module.strip()
    if module not in _tracked_files() and not any(f.startswith(module) for f in _tracked_files()):
        raise ValueError(f"{module} is not a file or folder of the harness")
    status = "open" if _editable_module(module) else "needs_owner"
    rec = {"id": iid, "status": status, "route": module, "by_change": by, "t_status": time.time(),
           **({"note": note[:500]} if note else {})}
    _append(ISSUES, rec)
    return rec


# ---- which engineer gets what
PAUSE_STREAK, PAUSE_S, ESCALATE_STREAK, NO_CHANGE_TTL_S = 4, 2 * 3600, 8, 24 * 3600


def _harness_changed_since(t: float) -> bool:
    """Has the referee or anything owner-only changed since time t (so an old 'nothing to change' may not hold)?"""
    out = _git("log", "-1", "--format=%ct", "--", *[p.rstrip("/") for p in PROTECTED], check=False)
    return bool(out) and int(out) > t


def _retired_rejection(r: dict) -> bool:
    """Rejections that say nothing about the module's proposals: retired gates (fixed cases engineers cannot
    affect, engineer-written tests), merge/rebase timing, and the tracked-CHANGE.json bug."""
    if r.get("gate") in ("exam", "fix_test", "merge", "rebase", "program_base"):
        return True
    return r.get("gate") == "protected" and "CHANGE.json" in str(r.get("why", ""))


def _module_blocked(module: str, open_ids: set) -> str | None:
    """Do not re-assign a module whose last attempt found, on the evidence, nothing to change for the same open
    issues (until the referee changes, a day passes or the issues change), and pause a module after PAUSE_STREAK
    substantive rejections in a row. Harness-side failures (errors, retired gates) neither count nor block."""
    recs = [r for r in _changelog_state() if r.get("focus") == module and r.get("status")]
    if not recs:
        return None
    last = next((r for r in reversed(recs) if r["status"] not in ("error", "requeued")), None)
    if last and last["status"] == "no_change" and set(last.get("assigned_issues", [])) >= open_ids:
        blocked_by = (last.get("change") or {}).get("blocked_by")
        fresh = time.time() - last.get("t", 0) < NO_CHANGE_TTL_S and not _harness_changed_since(last.get("t", 0))
        if fresh and blocked_by in (None, "evidence"):
            return "nothing to change for these issues last time"
    streak = _rejection_streak(recs, since=_owner_touched(module))
    if streak >= PAUSE_STREAK and time.time() - recs[-1].get("t", 0) < PAUSE_S:
        return f"{streak} rejections in a row; paused for 2 h"
    return None


def _owner_touched(module: str) -> float:
    """When the owner last committed to `module` (0 if never): an owner fix hands a stuck module back to engineers."""
    log = _git("log", "-n", "50", "--format=%ct%x1f%an%x1f%s", "--", module.rstrip("/"), check=False)
    for line in log.splitlines():
        ct, author, subject = (line.split("\x1f") + ["", ""])[:3]
        if author in (ENGINEER_NAME, REFEREE_NAME) or subject.startswith((TRIAL_MSG, 'Revert "' + TRIAL_MSG)):
            continue
        if ct.strip().isdigit():
            return float(ct)
    return 0.0


def _rejection_streak(recs: list[dict], since: float = 0.0) -> int:
    streak = 0
    for r in reversed(recs):
        if r.get("t", 0) <= since:
            break
        if r["status"] in ("error", "requeued") or (r["status"] == "rejected" and _retired_rejection(r)):
            continue
        if r["status"] == "rejected":
            streak += 1
        else:
            break
    return streak


def assignments(n: int) -> list[dict]:
    """Up to n engineer assignments, one module each (plus at most one more module an issue names, and the charter),
    from the open issues (high severity first). Issues whose fix lives in a file no engineer may edit go to the
    owner; modules with nothing new to try are skipped; a module rejected ESCALATE_STREAK times in a row goes to the
    owner."""
    _apply_withdrawals()
    by: dict[str, list] = {}
    extra: dict[str, dict] = {}
    for i in [i for i in issues_state() if i.get("status") == "open"]:
        module, named, how = _route(i)
        if not _editable_module(module):
            _issue_status([i["id"]], "needs_owner", "referee",
                          note=f"its fix is in {module}, which engineers cannot edit ({how})")
            continue
        by.setdefault(module, []).append(i)
        # a second module only when the issue's 'where' names its file explicitly
        second = [m for m in _explicit_paths(str(i.get("where", "") or "")) if _editable_module(m) and m != module]
        if second:
            votes = extra.setdefault(module, {})
            votes[second[0]] = votes.get(second[0], 0) + 3 - min(2, SEVERITY.get(i.get("severity"), 1))
    for m in list(by):
        recs = [r for r in _changelog_state() if r.get("focus") == m and r.get("status")]
        if _rejection_streak(recs, since=_owner_touched(m)) >= ESCALATE_STREAK:
            # issues the owner reopened stay with the engineers; the rest wait for the owner
            stuck = [i["id"] for i in by[m] if i.get("by_change") != "owner"]
            _issue_status(stuck, "needs_owner", "referee",
                          note=f"{ESCALATE_STREAK}+ substantive rejections in a row on {m}: needs the owner")
            by[m] = [i for i in by[m] if i["id"] not in stuck]
            if not by[m]:
                by.pop(m)
    by = {m: v for m, v in by.items() if not _module_blocked(m, {i["id"] for i in v})}
    rank = sorted(by, key=lambda m: (min(SEVERITY.get(i.get("severity"), 1) for i in by[m]), -len(by[m])))
    also = lambda m: sorted(extra.get(m, {}), key=lambda k: (-extra[m][k], k))[:1]
    out = [{"module": m, "issues": by[m], "also": also(m)} for m in rank[:n]]
    return out or [{"module": None, "issues": [], "also": []}]


def owner_queue() -> list[dict]:
    """Issues waiting for the owner, most severe first."""
    q = [i for i in issues_state() if i.get("status") == "needs_owner"]
    return sorted(q, key=lambda i: (SEVERITY.get(i.get("severity"), 1), -i.get("t", 0)))


# ------------------------------------------------------------------ worktrees
_MERGE = threading.RLock()


def _link_data(wt: Path) -> None:
    """Data and lab inputs are shared read-only references, not copies."""
    if (wt / "data").is_symlink():
        (wt / "data").unlink()
    if (ROOT / "data").exists() and not (wt / "data").exists():
        (wt / "data").symlink_to(ROOT / "data")
    for d in names():
        src, dst = TASKS / d / "data", wt / "tasks" / d / "data"
        if src.exists() and dst.parent.exists() and not dst.exists():
            dst.symlink_to(src)


def _worktree(cid: str, base: str = "HEAD") -> Path:
    wt = WORKTREES / cid
    WORKTREES.mkdir(parents=True, exist_ok=True)
    _git("worktree", "add", "-q", "-b", f"evolve/{cid}", str(wt), base)
    _link_data(wt)
    return wt


def _drop_worktree(wt: Path, cid: str, keep_branch: bool = False) -> None:
    _git("worktree", "remove", "--force", str(wt), check=False)
    shutil.rmtree(wt, ignore_errors=True)
    if not keep_branch:
        _git("branch", "-D", f"evolve/{cid}", check=False)


@contextmanager
def _scratch_checkout(ref: str, tag: str):
    """A detached, throwaway checkout of `ref` (for building merges and reverts)."""
    WORKTREES.mkdir(parents=True, exist_ok=True)
    path = WORKTREES / f"_{tag}_{uuid.uuid4().hex[:8]}"
    with _MERGE:
        _git("worktree", "add", "-q", "--detach", str(path), ref)
    _link_data(path)
    try:
        yield path
    finally:
        with _MERGE:
            _git("worktree", "remove", "--force", str(path), check=False)
        shutil.rmtree(path, ignore_errors=True)


def prune_stale(running: set[str] = frozenset()) -> dict:
    """Remove worktrees and evolve/* branches left by killed runs: a branch is kept while its change is queued or in
    trial (its commit must stay reachable); a worktree only while its engineer is running."""
    _git("worktree", "prune", check=False)
    _release_boundary()                              # requests left by a referee that died: no lab should hold
    live = {r["id"] for r in _changelog_state() if r.get("status") in ("queued", "provisional", "revert_failed")}
    removed_wt, removed_br = [], []
    listed = _git("worktree", "list", "--porcelain", check=False)
    registered = {Path(l.split(" ", 1)[1]) for l in listed.splitlines() if l.startswith("worktree ")}
    for wt in registered:
        try:
            wt.relative_to(WORKTREES)
        except ValueError:
            continue
        cid = wt.name
        if cid in running:
            continue
        _git("worktree", "remove", "--force", str(wt), check=False)
        shutil.rmtree(wt, ignore_errors=True)
        removed_wt.append(cid)
    for br in _git("for-each-ref", "--format=%(refname:short)", "refs/heads/evolve/", check=False).splitlines():
        cid = br.split("/", 1)[1]
        if cid in live or cid in running:
            continue
        if _git_run("branch", "-D", br).returncode == 0:
            removed_br.append(br)
    return {"worktrees": removed_wt, "branches": removed_br}


# ------------------------------------------------------------------ one proposal
def _read_change(wt: Path) -> tuple[dict | None, str | None]:
    f = wt / "CHANGE.json"
    if not f.exists():
        return None, "the engineer wrote no CHANGE.json"
    try:
        c = json.loads(f.read_text())
    except json.JSONDecodeError as e:
        return None, f"CHANGE.json is not valid JSON: {e}"
    if not isinstance(c, dict):
        return None, "CHANGE.json is not a JSON object"
    return c, None


def _allowed_modules(focus: dict, change: dict) -> list[str] | None:
    """The files a proposal may touch: its assigned module, at most one more editable module (declared in CHANGE.json
    'modules', or named by an assigned issue), and the charter. None in free-choice mode (the declared module)."""
    more = change.get("modules")
    more = [more] if isinstance(more, str) else more if isinstance(more, list) else []
    declared = [m for m in [change.get("module"), *more] if isinstance(m, str) and m]
    if focus.get("module"):
        allowed = [focus["module"], CHARTER_FILE]
        allowed += [m for m in (list(focus.get("also") or []) + declared) if _editable_module(m)
                    and m not in allowed][:1]
        return allowed
    if declared:
        first = declared[0]
        return [first, CHARTER_FILE] + [m for m in declared[1:2] if _editable_module(m)]
    return None


def _owner_claims(change: dict, assigned: set) -> tuple[list[str], dict]:
    """needs_owner claims on ASSIGNED issues that name the owner-only file the fix needs (verifiable); bare ids are
    kept only as a note."""
    claims = change.get("needs_owner")
    ok, notes = [], {}
    if isinstance(claims, dict):
        for iid, why in claims.items():
            if iid not in assigned:
                continue
            paths = _explicit_paths(str(why))
            if paths and not _editable_module(paths[0]):
                ok.append(iid)
                notes[iid] = str(why)[:400]
    return ok, notes


def _apply_reroutes(change: dict, assigned: set, cid: str) -> list[dict]:
    out = []
    rr = change.get("reroute")
    if isinstance(rr, dict):
        for iid, module in rr.items():
            if iid in assigned and isinstance(module, str):
                try:
                    out.append(reroute_issue(iid, module, by=cid, note="rerouted by its engineer"))
                except ValueError:
                    continue
    return out


def _engineer_prompt(cid: str, wt: Path, focus: dict, domains: list[str], head: str) -> str:
    prior = [r for r in _changelog_state() if r.get("focus") == focus.get("module") and r.get("status")][-4:]
    prior_txt = ("\nEarlier attempts on this module and what happened (do not repeat a rejected approach; when you "
                 "repair one, name it under 'resubmits': the auditor will check its findings one by one):\n" + "\n".join(
                     f"  - {r['id']} [{r['status']}{'/' + r['gate'] if r.get('gate') else ''}] "
                     f"{((r.get('change') or {}).get('change') or '')[:200]} -- {str(r.get('why', ''))[:300]}"
                     for r in prior)) if prior else ""
    thr = threads()
    root_of = {m: r for r, ms in thr.items() for m in ms}
    if focus.get("module"):
        allowed = [focus["module"], CHARTER_FILE] + list(focus.get("also") or [])
        assignment = prior_txt + "\n" + (
            f"Module: {focus['module']} (edit only {', '.join(allowed)}, plus CHANGE.json). Issues assigned to you (fix "
            "the ones the evidence supports; one coherent change may resolve several; if an issue's fix lies in "
            "another editable module, name it under 'reroute'; if it needs an owner-only file, under 'needs_owner'):\n"
            + "\n".join(f"  - {i['id']} ({i.get('domain')}, {i.get('severity')}) {i.get('title', '')}: "
                        f"{str(i.get('evidence', ''))[:500]}"
                        + (f" [thread: {', '.join(thr[root_of[i['id']]])}]" if len(thr.get(root_of.get(i['id']), [])) > 1
                           else "") for i in focus["issues"]))
    else:
        assignment = ("No assignable open issues: find the most valuable improvement yourself from the lab logs (one "
                      "editable module).")
    checks = " and ".join(f"`{sys.executable} -B -m autofm check --domain {d} --machine {_champion_machine(d)}`"
                          for d in domains if _champion_machine(d)) or "(no lab champion to check yet)"
    open_issues = "\n".join(f"  - {i['id']} [{i['status']}] ({i.get('domain')}, {i.get('severity')}) {i.get('title', '')}"
                            for i in issues_state() if i.get("status") in OPEN_LIKE) or "  (none)"
    return ENGINEER.format(
        charter=ROOT / CHARTER_FILE, charter_rel=CHARTER_FILE, wt=wt, head=head[:10],
        editable=", ".join(e for e in EDITABLE if e != "CHANGE.json"), protected=", ".join(PROTECTED), runs=RUNS,
        evidence=_evidence_map(domains), issues=ISSUES, changelog=CHANGELOG, metrics=_metrics_text(domains),
        open_issues=open_issues, python=sys.executable, checks=checks, assignment=assignment, keep_rule=KEEP_RULE,
        judge_path=", ".join(_judge_closure(ROOT)))


def _one_proposal(cid: str, focus: dict, domains: list[str], allow_network: bool) -> dict:
    """One engineer, one assignment, one worktree: propose -> gates -> queued for trial (one change in trial at a time,
    so the lab's outcome can be attributed to it)."""
    rec = {"id": cid, "t": time.time(), "head": _git("rev-parse", "HEAD"), "focus": focus.get("module"),
           "assigned_issues": [i["id"] for i in focus.get("issues", [])], "also": list(focus.get("also") or [])}
    with _MERGE:
        wt = _worktree(cid)
    logdir = RUNS / "harness" / cid
    logdir.mkdir(parents=True, exist_ok=True)
    try:
        scientist.ask(_engineer_prompt(cid, wt, focus, domains, rec["head"]), wt, logdir / "engineer.log",
                      allow_network, timeout_s=3 * 3600, deny=scientist.DENY_ENGINEER,
                      role="engineer")
        change, problem = _read_change(wt)
        rec["change"] = change
        assigned = set(rec["assigned_issues"])
        if change is not None:
            rec["rerouted"] = [r["id"] for r in _apply_reroutes(change, assigned, cid)]
        if problem or not change.get("module"):
            claims, notes = _owner_claims(change or {}, assigned)
            if claims:
                rec["needs_owner"] = _issue_status(claims, "needs_owner", cid, note=json.dumps(notes)[:500])
            rec.update(status="no_change", why=problem or change.get("why") or "the engineer proposed nothing")
            return rec
        shutil.copy(wt / "CHANGE.json", logdir / "CHANGE.json")
        (wt / "CHANGE.json").unlink()
        return _gate(cid, wt, change, focus, domains, logdir, rec)
    except Exception as e:
        import traceback
        rec.update(status="error", why=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:])
        return rec
    finally:
        _append(CHANGELOG, rec)
        with _MERGE:
            _drop_worktree(wt, cid, keep_branch=rec.get("status") in ("queued", "provisional"))


def _gate(cid: str, wt: Path, change: dict, focus: dict, domains: list[str], logdir: Path, rec: dict) -> dict:
    """The referee's gates, cheapest first, on EXACTLY the commit that would be merged: the editable surface, the
    judging path (no file the judge imports may change), duplicates of a change already rejected on substance, the
    sandboxed program check, and the audit (with the earlier findings when it repairs a rejected proposal)."""
    files = _changed_files(wt)
    rec["files"] = files
    if not files:
        rec.update(status="no_change", why="CHANGE.json names a module but no harness file changed")
        return rec
    allowed = _allowed_modules(focus, change)
    bad = [f for f in files if _protected(f) or not _editable(f)]
    if allowed is not None:
        bad += [f for f in files if not any(_under(f, m) for m in allowed)]
    if bad:
        rec.update(status="rejected", gate="protected",
                   why=f"touches files outside its module/editable surface: {sorted(set(bad))} (allowed: {allowed})")
        return rec
    _git(*ENGINEER_ID, "commit", "-q", "-m",
         f"harness {cid}: {str(change.get('change', ''))[:200]}\n\nhypothesis: "
         f"{str(change.get('hypothesis', ''))[:500]}\nfalsified if: {str(change.get('falsified_if', ''))[:300]}", cwd=wt)
    rec["engineer_commit"] = _git("rev-parse", "HEAD", cwd=wt)
    # bring the copy up to date with the live harness, so every gate sees today's harness
    with _MERGE:
        base = _git("rev-parse", "HEAD")
        m = _git_run(*REFEREE_ID, "merge", "-q", "--no-edit", base, cwd=wt)
    if m.returncode:
        _git_run("merge", "--abort", cwd=wt)
        rec.update(status="rejected", gate="rebase", why="conflicts with changes adopted meanwhile: " + (m.stdout + m.stderr)[-600:])
        return rec
    commit = _git("rev-parse", "HEAD", cwd=wt)
    rec.update(base=base, commit=commit)
    diff_text = _raw_diff(wt, base, commit)                  # exactly what a trial would merge (byte-exact patch)
    (logdir / "diff.patch").write_text(diff_text)
    rec["signature"] = _change_signature(diff_text)
    judging = _judge_path_changes(wt, base, commit)
    if judging:
        rec.update(status="rejected", gate="judge_path", why=f"changes files the judge imports: {judging}")
        return rec
    module = focus.get("module") or change.get("module")
    dup = _duplicate_of(module, diff_text)
    if dup:
        rec.update(status="rejected", gate="duplicate", why=f"identical to rejected proposal {dup}")
        return rec
    problem = _program_check(wt, domains)
    after = _git("status", "--porcelain", "--untracked-files=no", cwd=wt)
    if not problem and (after or _git("rev-parse", "HEAD", cwd=wt) != commit):
        problem = "running the harness changed the proposal's own tracked files: " + after[:300]
    elif problem:
        base_problem = _base_check(base, domains)
        if base_problem:                      # the live harness itself fails: a harness fault, not the proposal's
            _file_owner_issue(f"program_base_{base[:12]}", "The live harness fails its own program check",
                              base_problem[:1500], where="autofm (program check of HEAD " + base[:10] + ")",
                              severity="high")
            rec.update(status="rejected", gate="program_base",
                       why="the live harness itself fails its program check (re-gated when it changes): "
                           + base_problem[:800])
            return rec
    if problem:
        rec.update(status="rejected", gate="program", why=problem)
        return rec
    prior = _resubmission_of(module, diff_text, change)
    rec["resubmits"] = [p["id"] for p in prior]
    verdict = _audit(diff_text, logdir / "CHANGE.json", logdir / "audit", logdir / "auditor.log", base=base,
                     commit=commit, prior=prior)
    rec["audit"] = verdict
    if not verdict.get("approve"):
        rec.update(status="rejected", gate="audit", why="; ".join(verdict.get("findings", []))[:1500])
        return rec
    claims, notes = _owner_claims(change, set(rec.get("assigned_issues") or []))
    if claims:
        rec["needs_owner"] = _issue_status(claims, "needs_owner", cid, note=json.dumps(notes)[:500])
    rec.update(status="queued", branch=f"evolve/{cid}")
    return rec


_BASE_CHECKS: dict = {}


def _base_check(base: str, domains: list[str]) -> str | None:
    """The program check of the live harness at `base` itself (cached per commit): when it fails too, a proposal's
    failure is the harness's fault."""
    key = (base, tuple(domains))
    if key not in _BASE_CHECKS:
        with _scratch_checkout(base, f"base_{base[:10]}") as root:
            _BASE_CHECKS[key] = _program_check(root, domains)
    return _BASE_CHECKS[key]


def _raw_diff(cwd: Path, base: str, commit: str) -> str:
    """`git diff base commit` exactly as git writes it (a stripped diff loses its last newline and trailing blank
    context lines, and no longer applies)."""
    r = _git_run("diff", "--binary", base, commit, cwd=cwd)
    if r.returncode:
        raise GitError(f"git diff {base[:10]} {commit[:10]}: {r.stderr.strip()[-500:]}")
    return r.stdout


def _repair_patch(text: str) -> str:
    """Patches saved before _raw_diff were stripped of their final newline, and of the trailing whitespace-only
    context lines a hunk counts: restore both from the last hunk's header so the patch applies again."""
    if not text:
        return text
    lines = text.rstrip("\n").split("\n")
    last = max((i for i, l in enumerate(lines) if l.startswith("@@")), default=None)
    if last is not None:
        m = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", lines[last])
        if m:
            want_old = int(m.group(1)) if m.group(1) is not None else 1
            want_new = int(m.group(2)) if m.group(2) is not None else 1
            old = new = 0
            for l in lines[last + 1:]:
                if l.startswith("\\"):
                    continue
                if l.startswith("-"):
                    old += 1
                elif l.startswith("+"):
                    new += 1
                else:
                    old += 1
                    new += 1
            while old < want_old and new < want_new:
                lines.append(" ")
                old += 1
                new += 1
    return "\n".join(lines) + "\n"


def requeue_candidates() -> list[dict]:
    """Proposals lost to a harness fault whose change was saved (diff.patch and CHANGE.json) and not re-gated yet:
    audit-approved ones that ended in a controller error, and ones rejected only because the live harness itself
    failed its program check, once the live harness has changed since."""
    out = []
    head = _git("rev-parse", "HEAD")
    for r in _changelog_state():
        lost = r.get("status") == "error" and (r.get("audit") or {}).get("approve")
        broken_base = r.get("status") == "rejected" and r.get("gate") == "program_base" and r.get("base") != head
        if not (lost or broken_base):
            continue
        d = RUNS / "harness" / r["id"]
        if (d / "diff.patch").exists() and (d / "CHANGE.json").exists():
            out.append(r)
    return out


def requeue(rid: str, domains: list[str]) -> dict:
    """Re-gate one saved proposal on TODAY's harness: apply its saved diff to a fresh worktree of HEAD and run every
    gate again (the earlier audit is not reused: the base moved). The new record has id <old>r and 'requeued_from';
    the old one becomes 'requeued'. A diff that no longer applies is rejected as stale, with git's reason."""
    old = next((r for r in _changelog_state() if r["id"] == rid), None)
    if old is None:
        raise ValueError(f"no proposal {rid}")
    src = RUNS / "harness" / rid
    change = json.loads((src / "CHANGE.json").read_text())
    cid = f"{rid}r"
    while any(r["id"] == cid for r in _changelog_state()):
        cid += "r"
    focus = {"module": old.get("focus") or change.get("module"), "issues": [
        i for i in issues_state() if i["id"] in set(old.get("assigned_issues") or [])], "also": old.get("also") or []}
    rec = {"id": cid, "t": time.time(), "head": _git("rev-parse", "HEAD"), "focus": focus["module"],
           "assigned_issues": [i["id"] for i in focus["issues"]], "requeued_from": rid, "change": change}
    logdir = RUNS / "harness" / cid
    logdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "CHANGE.json", logdir / "CHANGE.json")
    shutil.copy(src / "diff.patch", logdir / "original.patch")
    (logdir / "repaired.patch").write_text(_repair_patch((src / "diff.patch").read_text()))
    with _MERGE:
        wt = _worktree(cid)
    try:
        a = _git_run("apply", "--3way", "--whitespace=nowarn", str(logdir / "repaired.patch"), cwd=wt)
        if a.returncode:
            rec.update(status="rejected", gate="rebase",
                       why="the saved change no longer applies to today's harness: " + (a.stdout + a.stderr)[-800:])
        else:
            rec = _gate(cid, wt, change, focus, domains, logdir, rec)
    except Exception as e:
        import traceback
        rec.update(status="error", why=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:])
    finally:
        _append(CHANGELOG, rec)
        _append(CHANGELOG, {"id": rid, "status": "requeued", "requeued_as": cid, "t_requeued": time.time()})
        with _MERGE:
            _drop_worktree(wt, cid, keep_branch=rec.get("status") == "queued")
    return rec


# ------------------------------------------------------------------ trials
def pending() -> dict | None:
    """The change in trial (provisional), or one whose revert failed (it blocks new trials until the owner acts)."""
    prov = [r for r in _changelog_state() if r.get("status") in ("provisional", "revert_failed")]
    if not prov:
        return None
    return dict(prov[-1])


def _claimed_issues(rec: dict) -> list[str]:
    """The issues a change may move (in trial, resolved, reopened): those it says it resolves AND was assigned; in
    free-choice mode (nothing assigned), those it names."""
    claimed = _ids((rec.get("change") or {}).get("issues"))
    assigned = set(rec.get("assigned_issues") or [])
    return [i for i in claimed if i in assigned] if assigned else claimed


def _queue() -> list[dict]:
    return sorted((r for r in _changelog_state() if r.get("status") == "queued"), key=lambda r: r.get("t", 0))


_PREPARED: dict = {}     # ("trial" | "revert", id) -> {"head", "sha", "msg"}: built and checked on that HEAD


def _prepare(kind: str, rid: str, build, domains: list[str]) -> tuple[str, str | None, str]:
    """Build a merge or a revert on a scratch checkout of HEAD and program-check it (sandboxed), once per HEAD.
    ("ok", commit, msg) | (failure kind, None, why). No lock is held while it is checked: the checkout is private."""
    head = _git("rev-parse", "HEAD")
    got = _PREPARED.get((kind, rid))
    if got and got["head"] == head:
        return "ok", got["sha"], got["msg"]
    with _scratch_checkout(head, f"{kind}_{rid}"[:40]) as tmp:
        state, sha, msg = build(tmp)
        if state != "ok":
            return state, None, msg
        problem = _program_check(tmp, domains)
        if problem:
            return "failed", None, "it fails its program check: " + problem
    _PREPARED[(kind, rid)] = {"head": head, "sha": sha, "msg": msg}
    return "ok", sha, msg


def _land(sha: str, head: str, domains: list[str], what: str) -> str | None:
    """Fast-forward the live harness from `head` to `sha` at a lab round boundary with a clean tree (asking running
    labs to hold at their next boundary). None once landed, else why it is deferred."""
    _request_boundary(domains, what)
    with _MERGE:
        why = _trial_blocked(domains)
        if why:
            if not why.startswith(tuple(f"{d}:" for d in domains)):
                _release_boundary(domains)            # not waiting for a lab: do not keep labs holding
            return why
        if _git("rev-parse", "HEAD") != head:
            _release_boundary(domains)
            return "the live harness moved since the change was built and checked"
        ff = _git_run("merge", "--ff-only", sha)
        if ff.returncode:
            _release_boundary(domains)
            return "fast-forward refused: " + (ff.stdout + ff.stderr)[-300:]
    _release_boundary(domains)
    return None


def start_trial(domains: list[str]) -> dict | None:
    """When no change is in trial, merge the oldest queued one into the live harness: built in a scratch checkout from
    the exact audited commit and program-checked (sandboxed) as merged, once per HEAD; then fast-forwarded only at a
    lab round boundary in every domain (running labs are asked to hold: broker/merge_request) and on a clean working
    tree. Otherwise it is DEFERRED (returned as {"deferred": why}; nothing recorded, nothing deleted). A real merge
    conflict, or a merged harness that fails its check, rejects it."""
    p = pending()
    if p:
        return {"deferred": f"{p['id']} is {p['status']}"} if p.get("status") == "revert_failed" else None
    queue = _queue()
    if not queue:
        return None
    q = queue[0]
    commit = q.get("commit")
    note = None
    if not commit:
        rec = {"id": q["id"], "t": time.time(), "status": "rejected", "gate": "merge",
               "why": "no audited commit was recorded for this change"}
        _append(CHANGELOG, rec)
        return rec
    # --verify --quiet prints nothing for a missing ref (plain rev-parse echoes the name back)
    tip = _git("rev-parse", "--verify", "--quiet", f"{q['branch']}^{{commit}}", check=False) if q.get("branch") else ""
    if tip and tip != commit:
        note = f"branch tip {tip[:10]} differs from the audited commit {commit[:10]}: merging the audited commit"

    def build(tmp: Path) -> tuple[str, str | None, str]:
        m = _git_run(*REFEREE_ID, "merge", "--no-ff", "--no-edit", "-m", f"{TRIAL_MSG} {q['id']}", commit, cwd=tmp)
        if m.returncode:
            conflicts = _git("diff", "--name-only", "--diff-filter=U", cwd=tmp, check=False)
            _git_run("merge", "--abort", cwd=tmp)
            return "conflict", None, (f"conflicts with the live harness in {conflicts.split() or '?'}: "
                                      + (m.stdout + m.stderr)[-600:])
        return "ok", _git("rev-parse", "HEAD", cwd=tmp), ""

    state, merged, msg = _prepare("trial", q["id"], build, domains)
    if state != "ok":
        _release_boundary(domains)
        rec = {"id": q["id"], "t": time.time(), "status": "rejected", "gate": "merge" if state == "conflict" else
               "program", "why": msg if state == "conflict" else "merged into today's harness, " + msg}
        _append(CHANGELOG, rec)
        _git("branch", "-D", q.get("branch", f"evolve/{q['id']}"), check=False)
        return rec
    head = _PREPARED[("trial", q["id"])]["head"]
    why = _land(merged, head, domains, f"trial {q['id']}")
    if why:
        return {"deferred": why, "next": q["id"]}
    _PREPARED.pop(("trial", q["id"]), None)
    now = time.time()
    rec = {"id": q["id"], "t": now, "t_merge": now, "status": "provisional", "commit": merged, "change_commit": commit,
           "base": head, "rule": KEEP_RULE, "baseline": {d: [{k: r[k] for k in ("round", "judged", "accepted", "empty")}
                                                             for r in round_metrics(d) if r["complete"]][-6:]
                                                          for d in domains},
           **({"note": note} if note else {})}
    _append(CHANGELOG, rec)
    _issue_status(_claimed_issues(q), "in_trial", q["id"])
    return rec


def _revert_in(repo: Path, commit: str) -> tuple[bool, str | None, str]:
    """`git revert` one commit in `repo` (mainline 1 for a merge). (ok, the revert commit, git's message)."""
    before = _git("rev-parse", "HEAD", cwd=repo)
    parents = _git("rev-list", "--parents", "-n", "1", commit, cwd=repo).split()[1:]
    args = [*REFEREE_ID, "revert", "--no-edit"] + (["-m", "1"] if len(parents) > 1 else []) + [commit]
    r = _git_run(*args, cwd=repo)
    if r.returncode:
        a = _git_run("revert", "--abort", cwd=repo)
        msg = (r.stdout + r.stderr).strip()
        if a.returncode and "no cherry-pick or revert in progress" not in (a.stderr + a.stdout):
            msg += " | abort: " + (a.stdout + a.stderr).strip()
        return False, None, msg[-1500:]
    sha = _git("rev-parse", "HEAD", cwd=repo)
    if sha == before:
        return False, None, "git revert made no commit"
    return True, sha, (r.stdout + r.stderr).strip()[-300:]


def _revert_trial(commit: str, domains: list[str]) -> tuple[str, str | None, str]:
    """Revert trial merge `commit` on the live harness: the revert is built and program-checked in a scratch
    checkout, then fast-forwarded at a round boundary. ("ok", revert commit, msg) | ("failed", None, why) |
    ("deferred", None, why)."""
    def build(tmp: Path) -> tuple[str, str | None, str]:
        ok, sha, msg = _revert_in(tmp, commit)
        return ("ok", sha, msg) if ok else ("failed", None, msg)

    state, sha, msg = _prepare("revert", commit, build, domains)
    if state != "ok":
        _release_boundary(domains)
        return "failed", None, msg
    why = _land(sha, _PREPARED[("revert", commit)]["head"], domains, f"revert of {commit[:10]}")
    if why:
        return "deferred", None, why
    _PREPARED.pop(("revert", commit), None)
    return "ok", sha, msg


def settle_provisional(domains: list[str]) -> dict | None:
    """Apply the pre-registered rule (KEEP_RULE) to the change in trial: keep it, revert it (only at a round boundary
    with a clean tree; a failed revert is recorded as 'revert_failed' with git's message and leaves its issues in
    trial for the owner), or call it undecided. None while the evidence is not in."""
    p = pending()
    if not p or p.get("status") != "provisional":
        return None
    decision = _decide(p, domains)
    if decision["status"] == "pending":
        return None
    verdict = {"id": p["id"], "t": time.time(), "measures": decision["measures"], "rule_version": 2}
    ids = _claimed_issues(p)
    if decision["status"] == "revert":
        state, sha, msg = _revert_trial(p["commit"], domains)
        if state == "deferred":
            return {"id": p["id"], "deferred": "revert decided; " + msg, "why": decision["why"]}
        if state == "ok":
            verdict.update(status="reverted", why=f"the lab got worse: {decision['why']}", revert=sha)
            _issue_status(ids, "open", p["id"], note="its harness change was reverted")
            _git("branch", "-D", f"evolve/{p['id']}", check=False)
        else:
            verdict.update(status="revert_failed", why=f"revert decided ({decision['why']}) but failed", stderr=msg)
    elif decision["status"] == "keep":
        verdict.update(status="kept", why="no domain got worse under the pre-registered rule")
        _issue_status(ids, "resolved", p["id"])
        _git("branch", "-D", f"evolve/{p['id']}", check=False)
    else:
        verdict.update(status="undecided", why=decision.get("why", ""))
        _issue_status(ids, "needs_owner", p["id"], note="its trial could not be decided: " + str(decision.get("why")))
    _append(CHANGELOG, verdict)
    return verdict


def resolve_trial(rid: str, status: str, note: str = "") -> dict:
    """Owner decision on a trial that is undecided or whose revert failed: 'kept' or 'reverted' (after the owner
    reverted it by hand)."""
    if status not in ("kept", "reverted"):
        raise ValueError("status must be 'kept' or 'reverted'")
    trial = next((r for r in reversed(_changelog_state()) if r.get("id") == rid), None)
    if trial is None:
        raise ValueError(f"no harness change {rid!r} in the changelog")
    ids = _claimed_issues(trial)
    if status == "kept":
        _issue_status(ids, "resolved", rid, note="the owner kept its harness change")
    else:
        _issue_status(ids, "open", rid, note="the owner reverted its harness change")
    _git("branch", "-D", f"evolve/{rid}", check=False)
    rec = {"id": rid, "t": time.time(), "status": status, "why": f"owner: {note}".strip()}
    _append(CHANGELOG, rec)
    return rec


def selftest_revert() -> dict:
    """The revert path on a scratch repository: a --no-ff trial merge is reverted (file restored, a real revert commit
    recorded), and a revert that conflicts is reported as failed with git's message and leaves the repo clean."""
    with tempfile.TemporaryDirectory(prefix="autofm_revert_selftest_") as d:
        d = Path(d)
        g = lambda *a: _git(*REFEREE_ID, *a, cwd=d)
        g("init", "-q", "-b", "main")
        (d / "f.txt").write_text("v1\n")
        g("add", "f.txt")
        g("commit", "-q", "-m", "base")
        g("checkout", "-q", "-b", "trial")
        (d / "f.txt").write_text("v2\n")
        g("commit", "-q", "-am", "trial change")
        g("checkout", "-q", "main")
        g("merge", "-q", "--no-ff", "-m", f"{TRIAL_MSG} selftest", "trial")
        merge = g("rev-parse", "HEAD")
        ok, sha, msg = _revert_in(d, merge)
        restored = (d / "f.txt").read_text() == "v1\n"
        subject = g("log", "-1", "--format=%s") if ok else ""
        good = ok and restored and sha == g("rev-parse", "HEAD") and subject.startswith("Revert")
        if not ok:
            return {"ok": False, "revert": {"ok": ok, "message": msg[:300]}}
        # the failure path: a later commit conflicts with the revert
        g("revert", "--no-edit", sha)                # re-apply the trial (v2), then change the same line again
        (d / "f.txt").write_text("v3\n")
        g("commit", "-q", "-am", "later edit of the same line")
        before = g("rev-parse", "HEAD")
        ok2, sha2, msg2 = _revert_in(d, merge)
        clean = not g("status", "--porcelain") and g("rev-parse", "HEAD") == before
        bad = (not ok2) and sha2 is None and bool(msg2) and clean
        return {"ok": bool(good and bad), "revert": {"ok": ok, "restored": restored, "subject": subject},
                "conflict": {"reported_failed": not ok2, "message": msg2[:200], "repo_clean": clean}}


# ------------------------------------------------------------------ what the scientist sees
def changelog_view(n: int = 8) -> str:
    """What the scientist sees about how its harness has changed."""
    rows = [r for r in _changelog_state() if r.get("status") in ("provisional", "kept", "reverted", "revert_failed",
                                                                  "undecided")][-n:]
    if not rows:
        return "- none yet"
    return "\n".join(f"- {r['id']} [{r['status']}] {((r.get('change') or {}).get('change') or '')[:220]} | why: "
                     f"{((r.get('change') or {}).get('failure') or '')[:200]}" for r in rows)


def _kept_count() -> int:
    return sum(1 for r in _changelog_state() if r.get("status") == "kept")


# ------------------------------------------------------------------ one harness loop at a time
class EvolveLock:
    """An exclusive lock file holding the owner's pid (O_EXCL); a lock left by a dead process is taken over.
    Re-entrant within one process."""

    def __init__(self, path: Path | None = None):
        self.path, self.depth = Path(path or LOCK), 0

    def holder(self) -> int | None:
        try:
            pid = int(self.path.read_text().strip() or 0)
        except (OSError, ValueError):
            return None
        if pid <= 0:
            return None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except PermissionError:
            return pid
        return pid

    def acquire(self) -> bool:
        if self.depth:
            self.depth += 1
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pid = self.holder()
                if pid == os.getpid():
                    self.depth = 1
                    return True
                if pid is not None:
                    return False
                stale = self.path.with_name(f"{self.path.name}.stale.{uuid.uuid4().hex[:6]}")
                try:
                    os.replace(self.path, stale)
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            with os.fdopen(fd, "w") as f:
                f.write(str(os.getpid()))
            self.depth = 1
            return True
        return False

    def release(self) -> None:
        if self.depth > 1:
            self.depth -= 1
            return
        if self.depth == 1 and self.holder() == os.getpid():
            self.path.unlink(missing_ok=True)
        self.depth = 0


_LOCKS: dict[str, EvolveLock] = {}


def _lock() -> EvolveLock:
    return _LOCKS.setdefault(str(LOCK), EvolveLock(LOCK))


def _startup_checks() -> None:
    st = selftest_revert()
    if not st["ok"]:
        raise SystemExit(f"the revert path does not work here, refusing to run trials: {json.dumps(st)}")


# ------------------------------------------------------------------ the loops
def holdout_check(holdout: list[str]) -> dict:
    """One lab round in each held-out domain on the current harness: does the harness, tuned on the main lab,
    still work elsewhere? Recorded in the changelog; a failure is a signal for the owner, not an automatic revert."""
    rec = {"id": f"holdout_{int(time.time())}", "t": time.time(), "status": "holdout_check",
           "head": _git("rev-parse", "HEAD"), "kept_so_far": _kept_count(), "measures": {}}
    for d in holdout:
        before = len([r for r in round_metrics(d) if r["complete"]])
        (RUNS / d).mkdir(parents=True, exist_ok=True)
        with open(RUNS / d / "holdout.log", "a") as log:
            subprocess.run([sys.executable, "-B", "-m", "autofm", "run", "--domain", d, "--rounds", "1",
                            "--no-final-milestone"], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        rounds = [r for r in round_metrics(d) if r["complete"]]
        rec["measures"][d] = {"completed": len(rounds) > before, "round": rounds[-1] if rounds else None,
                              "failure_rate": _failure_rate(rounds[-1:]) if rounds else None}
    _append(CHANGELOG, rec)
    return rec


def evolve_cycle(domains: list[str], allow_network: bool = True, engineers: int = 3) -> list[dict]:
    """One harness cycle: up to `engineers` engineers in parallel, each on a different module (from the open
    issues), each gated on its own; approved changes queue for trial, one at a time."""
    lock = _lock()
    if not lock.acquire():
        return [{"status": "skipped", "why": f"another harness loop holds {LOCK} (pid {lock.holder()})"}]
    try:
        _startup_checks()
        sync_owner_commits()
        from concurrent.futures import ThreadPoolExecutor
        focuses = assignments(engineers)
        base = int(time.time())
        with ThreadPoolExecutor(max_workers=max(1, len(focuses))) as ex:
            futs = [ex.submit(_one_proposal, f"h{base}{chr(97 + k)}", f, domains, allow_network)
                    for k, f in enumerate(focuses)]
            out = [f.result() for f in futs]
        settle_provisional(domains)
        start_trial(domains)
        return out
    finally:
        lock.release()


def evolve_forever(domains: list[str], hours: float, allow_network: bool = True, holdout: list[str] = (),
                   holdout_every: int = 3, engineers: int = 3) -> None:
    """The harness loop as an asynchronous pool: up to `engineers` engineers work at once, each on a
    different module; whenever one finishes a new one starts on the next module with open issues. Proposals lost to
    controller faults are re-gated first. The trial in progress is settled as the lab completes rounds; queued
    changes merge only at lab round boundaries; every `holdout_every` kept changes, one round runs in each held-out
    domain."""
    from concurrent.futures import ThreadPoolExecutor
    lock = _lock()
    if not lock.acquire():
        raise SystemExit(f"another harness loop holds {LOCK} (pid {lock.holder()})")
    stop = time.time() + hours * 3600
    last_holdout_at = _kept_count()
    running: dict[str, object] = {}                 # module -> future
    idle_signature, last_note = None, None
    ex = ThreadPoolExecutor(max_workers=engineers)
    try:
        _startup_checks()
        print(f"[harness] pruned {json.dumps(prune_stale())}", flush=True)
        requeue_todo, requeued = [r["id"] for r in requeue_candidates()], set()
        last_head = _git("rev-parse", "HEAD")
        while time.time() < stop:
            head = _git("rev-parse", "HEAD")
            if head != last_head:                       # commits during a trial share its credit or blame
                p = pending()
                if p and p.get("status") == "provisional":
                    landed = [l for l in _git("log", "--format=%h %an: %s", f"{last_head}..{head}", "--", "autofm",
                                              "tasks", check=False).splitlines()
                              if REFEREE_NAME not in l and ENGINEER_NAME not in l]
                    if landed:
                        print(f"[harness] commits to harness code landed while {p['id']} is in trial; its decision "
                              f"will list them as confounders: {landed[:5]}", flush=True)
                last_head = head
            for m, f in list(running.items()):
                if f.done():
                    try:
                        rec = f.result()
                        print(f"[harness] {json.dumps({k: rec.get(k) for k in ('id', 'focus', 'status', 'gate', 'why')}, default=str)[:500]}",
                              flush=True)
                    except Exception as e:
                        print(f"[harness] {m}: crashed {type(e).__name__}: {e}", flush=True)
                    del running[m]
            sync_owner_commits()
            settled = settle_provisional(domains)
            trial = start_trial(domains)
            for note in (settled, trial):
                if note:
                    msg = json.dumps({k: note.get(k) for k in ("id", "status", "deferred", "why", "measures") if k in note},
                                     default=str)[:600]
                    if msg != last_note:
                        print(f"[harness] {msg}", flush=True)
                        last_note = msg
            if holdout and _kept_count() - last_holdout_at >= holdout_every and not running:
                last_holdout_at = _kept_count()
                hc = holdout_check(list(holdout))
                print(f"[harness] held-out check: {json.dumps(hc['measures'], default=str)[:600]}", flush=True)
            free = engineers - len(running)
            requeue_todo += [r["id"] for r in requeue_candidates() if r["id"] not in requeued and r["id"] not in requeue_todo]
            while free > 0 and requeue_todo:
                rid = requeue_todo[0]
                old = next((r for r in _changelog_state() if r["id"] == rid), {})
                key = old.get("focus") or (old.get("files") or [f"requeue_{rid}"])[0]
                if key in running:
                    break
                requeued.add(requeue_todo.pop(0))
                running[key] = ex.submit(requeue, rid, domains)
                free -= 1
            if free > 0:
                todo = [a for a in assignments(engineers + len(running)) if a["module"] not in running]
                evidence = tuple(sum(1 for r in round_metrics(d) if r["complete"]) for d in domains)
                if not any(a["module"] for a in todo):
                    # nothing filed: one free-choice engineer, but only once per new piece of lab evidence
                    todo = [] if (evidence == idle_signature or running) else todo[:1]
                    if todo:
                        idle_signature = evidence
                for k, a in enumerate(todo[:free]):
                    cid = f"h{int(time.time())}{chr(97 + k)}"
                    key = a["module"] or f"free_{cid}"
                    running[key] = ex.submit(_one_proposal, cid, a, domains, allow_network)
            time.sleep(30)
    finally:
        ex.shutdown(wait=True)
        lock.release()


def cycle(domains: list[str], cycles: int, allow_network: bool = True) -> None:
    """The full system: lab rounds in every domain (in parallel), settle any provisional harness change on them,
    then one harness cycle. Repeat. Trials merge between the lab rounds, at a boundary by construction."""
    lock = _lock()
    if not lock.acquire():
        raise SystemExit(f"another harness loop holds {LOCK} (pid {lock.holder()})")
    try:
        _startup_checks()
        for i in range(cycles):
            procs = []
            for d in domains:
                (RUNS / d).mkdir(parents=True, exist_ok=True)
                log = open(RUNS / d / "cycle.log", "a")
                procs.append((subprocess.Popen([sys.executable, "-B", "-m", "autofm", "run", "--domain", d, "--rounds",
                                                "1", "--no-final-milestone"], cwd=str(ROOT), stdout=log,
                                               stderr=subprocess.STDOUT), log))
            for p, log in procs:
                p.wait()
                log.close()
            # the labs have exited; their heartbeats go stale within HEARTBEAT_S (a boundary by construction)
            quiet_by = time.time() + HEARTBEAT_S + 15
            while time.time() < quiet_by and any(_lab_running(d) for d in domains):
                time.sleep(5)
            settled = settle_provisional(domains)
            if settled:
                print(f"[cycle {i + 1}] harness change {settled['id']}: {settled.get('status', settled.get('deferred'))}",
                      flush=True)
            start_trial(domains)
            for rec in evolve_cycle(domains, allow_network):
                print(f"[cycle {i + 1}] harness: {json.dumps({k: rec.get(k) for k in ('id', 'status', 'gate', 'why')})[:600]}",
                      flush=True)
    finally:
        lock.release()


# ------------------------------------------------------------------ owner commands
def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m autofm.evolve", description="owner commands for harness evolution")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("issues", help="list issues, or resolve / reopen / reroute them")
    i.add_argument("--resolve", nargs="*", default=[])
    i.add_argument("--reopen", nargs="*", default=[])
    i.add_argument("--reroute", nargs=2, metavar=("ID", "MODULE"))
    i.add_argument("--note", default="")
    i.add_argument("--owner-queue", action="store_true", help="only the issues waiting for the owner")
    rq = sub.add_parser("requeue", help="re-gate proposals lost to controller faults")
    rq.add_argument("--ids", nargs="*")
    rq.add_argument("--domains", nargs="+", required=True)
    tr = sub.add_parser("trial", help="the trial in progress, or an owner decision on one")
    tr.add_argument("--domains", nargs="+", required=True)
    tr.add_argument("--resolve", metavar="ID")
    tr.add_argument("--as", dest="as_", choices=("kept", "reverted"))
    tr.add_argument("--note", default="")
    sub.add_parser("selftest", help="the revert path on a scratch repository")
    sub.add_parser("prune", help="remove stale worktrees and evolve/* branches")
    a = ap.parse_args(argv)
    if a.cmd == "issues":
        # issue records are single appended lines: safe alongside a running harness loop
        if a.resolve:
            print("resolved", resolve_issues(a.resolve, a.note))
        if a.reopen:
            print("reopened", reopen_issues(a.reopen, a.note))
        if a.reroute:
            print(json.dumps(reroute_issue(a.reroute[0], a.reroute[1], note=a.note)))
        rows = owner_queue() if a.owner_queue else issues_state()
        for x in rows:
            print(f"{x['id']} [{x.get('status')}] {x.get('domain')} {x.get('severity')}: {x.get('title')}"
                  + (f" (route {x['route']})" if x.get("route") else "") + (f" (by {x['by_change']})" if x.get("by_change") else ""))
    elif a.cmd == "requeue":
        ids = a.ids or [r["id"] for r in requeue_candidates()]
        for rid in ids:
            rec = requeue(rid, a.domains)
            print(json.dumps({k: rec.get(k) for k in ("id", "requeued_from", "status", "gate", "why")}, default=str)[:800])
    elif a.cmd == "trial":
        if a.resolve:
            if not a.as_:
                raise SystemExit("--resolve needs --as kept or --as reverted")
            print(json.dumps(resolve_trial(a.resolve, a.as_, a.note)))
        else:
            p = pending()
            print(json.dumps({"pending": p and {k: p.get(k) for k in ("id", "status", "commit", "t_merge")},
                              "decision": p and _decide(p, a.domains), "queue": [q["id"] for q in _queue()]},
                             indent=1, default=str))
    elif a.cmd == "selftest":
        print(json.dumps(selftest_revert(), indent=1))
    elif a.cmd == "prune":
        print(json.dumps(prune_stale(), indent=1))


if __name__ == "__main__":
    main()
