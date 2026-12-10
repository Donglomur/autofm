"""FALSIFY: test a hypothesis through its implications, on training rows, with controlled error (after Popper,
Huang et al. 2025: "Automated Hypothesis Validation with Agentic Sequential Falsifications").

A hypothesis predicts something measurable (its "predicts" field). The scientist turns one implication at a time
into a test: a script on TRAINING rows that prints, as the LAST JSON line of its output,
    {"p_support": <p for the predicted direction>, "p_against": <p for the opposite direction, or null>,
     "kind": "confirmatory" | "diagnostic", "rows": "fresh" | "reused", "n_rows": <int>}
(kind, rows and n_rows are optional). `record_test` RE-RUNS the script (in the tool server's sandbox, so no held-out
row is reachable) and records the p-values the run printed, never self-reported ones: a stated p-value that
disagrees with the run is refused.

Each p-value becomes an e-value through the calibrator e = kappa * p^(kappa - 1) with kappa = 1/2 (Vovk & Wang 2021).
How e-values combine depends on what the test may lean on:
  confirmatory, rows "fresh"   rows no earlier test of this hypothesis used: e-values MULTIPLY (the product stays
                               valid at any stopping time when each new test is valid given the earlier ones)
  confirmatory, rows "reused"  rows other tests used too (the default: all tests draw on the same training rows):
                               such tests are combined by AVERAGING with the product of the fresh ones, which stays
                               an e-value under any dependence
  diagnostic                   logged (a probe, a sanity check, a test that could not run), never combined
  support >= 1/alpha  supported;  against >= 1/alpha  refuted;  both  contradicted;  neither  undecided.
The same (hypothesis, script, implication) cannot be recorded twice, hypothesis ids must exist in the lab, and a test
can be RETRACTED (an append-only record with a reason) so it leaves the products. Older records without a kind that
carry p = 1 both ways (receipts of tests that were not run) count as diagnostic.
Tests are recorded in runs/<domain>/tests.jsonl with the script's path, hash and the run's output tail.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ALPHA = 0.1
KINDS = ("confirmatory", "diagnostic")
ROWS = ("fresh", "reused")


def e_value(p: float | None, kappa: float = 0.5) -> float:
    if p is None:
        return 1.0
    p = min(max(float(p), 1e-12), 1.0)
    return kappa * p ** (kappa - 1)


def _file(domain: str) -> Path:
    from .tasks import RUNS
    return RUNS / domain / "tests.jsonl"


def _records(domain: str) -> list[dict]:
    f = _file(domain)
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _kind(rec: dict) -> str:
    if rec.get("kind") in KINDS:
        return rec["kind"]
    if rec.get("p_support") == 1.0 and rec.get("p_against") in (1.0, None):
        return "diagnostic"                    # a receipt of a test that was not run
    return "confirmatory"


def tests_for(domain: str, hypothesis_id: str | None = None, include_retracted: bool = False) -> list[dict]:
    rows = _records(domain)
    retracted = {r["retract"] for r in rows if r.get("retract")}
    out = []
    for r in rows:
        if r.get("retract") or "hypothesis" not in r:
            continue
        if hypothesis_id is not None and r["hypothesis"] != hypothesis_id:
            continue
        rid = r.get("id") or f"legacy_{r.get('t')}"
        if rid in retracted and not include_retracted:
            continue
        out.append({**r, "id": rid, "kind": _kind(r), "rows": r.get("rows") if r.get("rows") in ROWS else "reused",
                    "retracted": rid in retracted})
    return out


def _combine(es: list[tuple[float, str]]) -> float:
    """Fresh tests multiply; reused ones are averaged with that product (valid under any dependence)."""
    fresh = [e for e, rows in es if rows == "fresh"]
    reused = [e for e, rows in es if rows != "fresh"]
    parts = ([math.prod(fresh)] if fresh else []) + reused
    return float(sum(parts) / len(parts)) if parts else 1.0


def standing(domain: str, hypothesis_id: str) -> dict:
    ts = tests_for(domain, hypothesis_id)
    conf = [t for t in ts if t["kind"] == "confirmatory"]
    es = _combine([(t["e_support"], t["rows"]) for t in conf])
    ea = _combine([(t["e_against"], t["rows"]) for t in conf])
    thr = 1 / ALPHA
    verdict = ("untested" if not conf else "contradicted" if es >= thr and ea >= thr else
               "supported" if es >= thr else "refuted" if ea >= thr else "undecided")
    return {"hypothesis": hypothesis_id, "tests": len(conf), "diagnostic": len(ts) - len(conf),
            "e_support": round(es, 3), "e_against": round(ea, 3), "threshold": thr, "verdict": verdict}


def _known_hypotheses(domain: str) -> set | None:
    from .tasks import RUNS
    f = RUNS / domain / "state.json"
    if not f.exists():
        return None
    try:
        return set(json.loads(f.read_text()).get("hypotheses", {}))
    except ValueError:
        return None


def _last_json(text: str) -> dict | None:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and "p_support" in line:
            try:
                d = json.loads(line)
                return d if isinstance(d, dict) else None
            except ValueError:
                continue
    return None


def run_script(script: Path, workspace: str = "", timeout_s: int = 1800) -> dict:
    """Run a test script and read the p-values it prints. Inside the tool server the run inherits its sandbox; called
    anywhere else, it is sandboxed here (no ~/.autofm, no network)."""
    cmd = [sys.executable, "-B", str(script)]
    from . import sandbox
    if not sandbox.inside():       # already confined (tool server, Codex shell): the run inherits that sandbox
        if not sandbox.available():
            raise RuntimeError("cannot sandbox the test script (sandbox-exec unavailable)")
        cmd = sandbox.wrap(cmd, read_deny=[sandbox.SEALED_ROOT], network=False)
    root = os.environ.get("AUTOFM_HARNESS_ROOT") or str(Path(__file__).resolve().parent.parent)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=str(workspace or script.parent), capture_output=True, text=True,
                           timeout=timeout_s, env={**os.environ, "PYTHONPATH": root})
    except subprocess.TimeoutExpired:
        return {"exit": None, "seconds": timeout_s, "error": f"the script did not finish in {timeout_s}s"}
    return {"exit": r.returncode, "seconds": round(time.time() - t0, 1), "printed": _last_json(r.stdout),
            "tail": (r.stdout[-600:] + ("\n[stderr] " + r.stderr[-600:] if r.returncode else ""))}


def _p(x) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("p-values must be numbers in [0, 1]")
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise ValueError("p-values must lie in [0, 1]")
    return x


def record_test(domain: str, hypothesis_id: str, implication: str, p_support: float | None = None,
                p_against: float | None = None, script: str = "", n_rows: int = 0, workspace: str = "",
                kind: str | None = None, rows: str | None = None, rerun: bool = True, timeout_s: int = 1800) -> dict:
    """Record one falsification test of a hypothesis's implication: the harness re-runs `script` and records the
    p-values it prints (see the module docstring). Returns the record and the hypothesis's standing."""
    known = _known_hypotheses(domain)
    if known is not None and hypothesis_id not in known:
        raise ValueError(f"no hypothesis {hypothesis_id!r} in this lab")
    stated_s, stated_a = _p(p_support), _p(p_against)
    sp = Path(script).expanduser() if script else None
    if sp is not None and not sp.is_absolute() and workspace:
        sp = Path(workspace) / sp
    if sp is None or not sp.is_file():
        raise ValueError("give the path of the script that computes the p-values: the harness re-runs it")
    sha = hashlib.sha256(sp.read_bytes()).hexdigest()
    implication = str(implication)[:600]
    for t in tests_for(domain, hypothesis_id):
        if t.get("script_sha256") == sha and t.get("implication") == implication:
            raise ValueError(f"this test is already recorded ({t['id']}): the same script and implication count once")
    run = None
    if rerun:
        run = run_script(sp, workspace, timeout_s)
        printed = run.get("printed")
        if run.get("exit") != 0 or not printed:
            raise ValueError("the re-run of the script did not print its p-values as a final JSON line "
                             f"{{\"p_support\": .., \"p_against\": ..}} (exit {run.get('exit')}): "
                             f"{run.get('error') or run.get('tail', '')[-400:]}")
        ps, pa = _p(printed.get("p_support")), _p(printed.get("p_against"))
        for name, stated, got in (("p_support", stated_s, ps), ("p_against", stated_a, pa)):
            if stated is not None and (got is None or abs(stated - got) > max(1e-6, 1e-3 * got)):
                raise ValueError(f"stated {name}={stated} but the re-run printed {got}: the run's value is the record")
        kind = kind or printed.get("kind")
        rows = rows or printed.get("rows")
        n_rows = n_rows or int(printed.get("n_rows") or 0)
    else:
        if stated_s is None:
            raise ValueError("p_support is required when the script is not re-run")
        ps, pa = stated_s, stated_a
    kind = kind if kind in KINDS else "confirmatory"
    rows = rows if rows in ROWS else "reused"
    rec = {"id": f"t_{uuid.uuid4().hex[:8]}", "t": time.time(), "hypothesis": hypothesis_id, "implication": implication,
           "p_support": ps, "p_against": pa, "e_support": round(e_value(ps), 4), "e_against": round(e_value(pa), 4),
           "kind": kind, "rows": rows, "n_rows": int(n_rows or 0), "script": str(sp), "script_sha256": sha,
           "rerun": ({k: run.get(k) for k in ("exit", "seconds", "tail")} if run else None)}
    f = _file(domain)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return {"recorded": rec, "standing": standing(domain, hypothesis_id)}


def retract_test(domain: str, test_id: str, reason: str) -> dict:
    """Withdraw a recorded test from the products (append-only: the test and its retraction both stay on file)."""
    tests = {t["id"]: t for t in tests_for(domain, include_retracted=True)}
    if test_id not in tests:
        raise ValueError(f"no recorded test {test_id!r}")
    if tests[test_id]["retracted"]:
        raise ValueError(f"test {test_id!r} is already retracted")
    if not str(reason).strip():
        raise ValueError("a retraction needs a reason")
    f = _file(domain)
    with open(f, "a") as fh:
        fh.write(json.dumps({"retract": test_id, "reason": str(reason)[:600], "t": time.time()}) + "\n")
    return {"retracted": test_id, "standing": standing(domain, tests[test_id]["hypothesis"])}
