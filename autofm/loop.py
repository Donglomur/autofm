"""The loop: the scientist assembles a machine, one justified move at a time.

The machine is the foundation model under construction: a format-2 blueprint (reader -> stream -> blocks -> head,
see machine.py). It starts as a seed. Every round runs on one pinned copy of the harness (pinning.py) and goes:

  UNDERSTAND (once)  the scientist studies the benchmark from its sources and writes understanding.md.
  DRAFT              one session updates beliefs, observations, lessons, hypotheses and open items, and drafts a
                     POOL of candidate experiments (extract items and merge moves, each with a locked forecast).
  SELECT             a separate session falsifies, screens and compares the candidates and picks what runs. A round
                     with a non-empty pool runs at least one experiment: an empty selection is asked once more under
                     that constraint, then the top comparison winner runs (select_empty, select_fallback events).
  EXTRACT || MERGE   extraction sessions (find, localize, cut, verify, register) and build sessions (one per merge
                     move) run in parallel; each merge is judged as soon as its build ends (custody.py: frozen
                     snapshot, judged against the champion it was planned against, records aggregate-only).
                     A crash gets one DEBUG session.
  SETTLE             hypotheses tested by a verdict move from pending to tested; the best accepted move is promoted
                     (saved at once); accepted moves that were not promoted enter the pool as combination candidates.

Around the rounds: an ASSAY BROKER thread serves the scientist's assay tool (the sandboxed tool server cannot read
held-out rows; the lab can), a canary proves the read denials before the run, sessions interrupted by a restart are
resumed, a free-disk floor and workspace quotas stop sessions before the disk fills, large intermediate arrays are
removed after their round, and the workspace is scanned for copies of held-out inputs after every round.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import custody, pinning, scientist
from .machine import blueprint, describe, load_weights
from .select import suggest_parents
from .state import LESSON_KINDS, LIVE, PENDING, REFUTED, SHELVED, TESTED, Lab, digest
from .tasks import TASKS, load_task
from .custody import machine_of, paths

CHARTER = (Path(__file__).parent / "SCIENTIST.md").read_text()
MAX_EXPERIMENTS = 3
MAX_EXTRACT = 3
MOVES = ("improve", "replace", "add", "insert", "remove", "rewire")
DESIGN_TIMEOUT_S = 3 * 3600
BUILD_TIMEOUT_S = 3 * 3600
EXTRACT_TIMEOUT_S = 75 * 60   # an extraction session may not hold the round hostage (short loop)
MILESTONE_EVERY = 3          # promotions between whole-benchmark + sealed-test checks
JUDGE_WORKERS = max(1, int(os.environ.get("AUTOFM_JUDGE_WORKERS", "3")))
ASSAY_WORKERS = max(1, int(os.environ.get("AUTOFM_ASSAY_WORKERS", "2")))
DISK_FLOOR_GB = float(os.environ.get("AUTOFM_DISK_FLOOR_GB", "60"))       # no session or judgment starts below it
SESSION_QUOTA_GB = float(os.environ.get("AUTOFM_SESSION_QUOTA_GB", "80"))  # one session's folder
LAB_QUOTA_GB = float(os.environ.get("AUTOFM_LAB_QUOTA_GB", "300"))         # the whole workspace
CLEAN_MIN_MB = float(os.environ.get("AUTOFM_CLEAN_MIN_MB", "64"))          # arrays this large are removed after their round
ARRAY_SUFFIXES = {".npy", ".npz", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".h5", ".hdf5", ".arrow", ".parquet",
                  ".mmap", ".memmap", ".dat"}
PART_MARKERS = ("blueprint.json", "cut.json", "card.json", "part.py")      # folders holding a part or a machine


def shell_network(allow_downloads: bool) -> bool:
    """Whether agent SHELLS get network. Model downloads go through the tool server either way (it has network unless
    downloads are off). With AUTOFM_SHELL_NETWORK=0 (`autofm run --no-shell-network`) a session's shell has none, so
    it cannot fetch files the tool server would refuse (public copies of benchmark splits, for one)."""
    return bool(allow_downloads) and os.environ.get("AUTOFM_SHELL_NETWORK", "1") != "0"


def _ask(prompt: str, domain: str, log: Path, allow_downloads: bool, timeout_s: int, folder: Path | None = None):
    p = paths(domain)
    return scientist.ask(prompt, p["ws"], log, shell_network(allow_downloads), timeout_s, domain=domain,
                         watch=_session_watch(domain, folder), allow_downloads=allow_downloads)


# ------------------------------------------------------------------ the lab
def lab_for(domain: str, create: bool = True) -> Lab:
    p = paths(domain)
    if not create and not (p["root"] / "state.json").exists():
        raise SystemExit(f"no lab for domain {domain!r} yet (start one with: autofm run --domain {domain})")
    lab = Lab(p["root"])
    if "root" not in lab.nodes:
        from .judge import seed_score
        for k in ("ws", "art", "results"):
            p[k].mkdir(parents=True, exist_ok=True)
        dst = machine_of(domain, "root")
        if not dst.exists():
            custody.copy_machine(TASKS / domain / "seed", dst, writable=True)
        log = custody.sealed_dir(domain) / "judge" / "root.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        res = seed_score(domain, dst, log=log)
        if res["outcome"] != "seed":
            raise SystemExit(f"the seed machine failed: {res.get('headline')}")
        custody.write_aggregate(p["results"] / "root.json", res)
        lab.add_root(res["scores"]["real"]["mean"], {k: v for k, v in res["scores"]["real"].items() if k != "mean"})
        lab.nodes["root"].artifact_hash = custody.tree_hash(dst)
        custody.make_readonly(dst)
        lab.save()
    return lab


def harness_head() -> str:
    """The harness commit this process runs (its pinned copy's, else the live HEAD)."""
    info = pinning.pin_info()
    if info:
        return info["sha"]
    try:
        return pinning.live_head()
    except Exception:
        return ""


def assays(domain: str) -> list[dict]:
    f = paths(domain)["root"] / "assays.jsonl"
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


milestones = custody.milestones
beyond = custody.beyond


def _diagnose_key() -> str:
    import hashlib
    f = pinning.current_root() / "autofm" / "tools" / "diagnose.py"
    return hashlib.sha256(f.read_bytes()).hexdigest()[:10] if f.exists() else "none"


def champion_diagnosis(domain: str, lab: Lab, compute: bool = True) -> dict | None:
    """The champion's diagnosis, computed once per champion and diagnose version (runs/<domain>/diagnosis/), in a
    sandboxed subprocess: the champion's part code never runs in the lab process, and diagnose works on TRAIN rows
    only (it cannot read held-out rows from there)."""
    d = paths(domain)["root"] / "diagnosis"
    key = _diagnose_key()
    f = d / f"{lab.champion}.{key}.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except ValueError:
            f.unlink(missing_ok=True)
    if not compute:
        old = sorted(d.glob(f"{lab.champion}*.json"), key=lambda x: x.stat().st_mtime)
        return json.loads(old[-1].read_text()) if old else None
    failed = d / f".{lab.champion}.{key}.failed"
    if failed.exists():                     # one attempt per champion and diagnose version: no retry every round
        return champion_diagnosis(domain, lab, compute=False)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{lab.champion}.{key}.{uuid.uuid4().hex[:6]}.tmp"
    code = ("import json, sys\nfrom autofm.tools.diagnose import diagnose\n"
            f"rep = diagnose({domain!r}, {str(machine_of(domain, lab.champion))!r})\n"
            f"open({str(tmp)!r}, 'w').write(json.dumps(rep, indent=1, default=str))\n")
    from . import sandbox
    import subprocess
    root = pinning.current_root()
    try:
        r = subprocess.run(sandbox.wrap([sys.executable, "-B", "-c", code], read_deny=scientist.scientist_denies(),
                                        network=True),
                           cwd=str(root), env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True,
                           text=True, timeout=3 * 3600)
        if r.returncode or not tmp.exists():
            raise RuntimeError((r.stderr or r.stdout)[-600:])
        rep = json.loads(tmp.read_text())
    except Exception as e:
        tmp.unlink(missing_ok=True)
        failed.write_text(f"{type(e).__name__}: {e}"[-2000:])
        lab.event("diagnosis_failed", node=lab.champion, error=f"{type(e).__name__}: {e}"[-600:])
        return champion_diagnosis(domain, lab, compute=False)
    os.replace(tmp, f)
    lab.event("diagnosed", node=lab.champion, summary=rep.get("summary"))
    return rep


# ------------------------------------------------------------------ disk
def disk_free_gb(domain: str) -> float:
    return shutil.disk_usage(paths(domain)["root"]).free / 2**30


def folder_gb(folder: Path) -> float:
    total = 0
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        for f in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total / 2**30


def _disk_ok(domain: str, lab: Lab, what: str) -> bool:
    free = disk_free_gb(domain)
    if free < DISK_FLOOR_GB:
        lab.event("disk_floor", refused=what, free_gb=round(free, 1), floor_gb=DISK_FLOOR_GB)
        return False
    return True


def _session_watch(domain: str, folder: Path | None, every_s: float = 60.0):
    """A watcher for one session: stop it when its folder passes SESSION_QUOTA_GB or the disk falls below half the
    floor (the session may be the one filling it)."""
    last = {"t": 0.0}

    def watch() -> str | None:
        if time.time() - last["t"] < every_s:
            return None
        last["t"] = time.time()
        free = disk_free_gb(domain)
        if free < DISK_FLOOR_GB / 2:
            return f"disk: {free:.1f} GB free < {DISK_FLOOR_GB / 2:.0f} GB (half the floor)"
        if folder is not None and folder.exists():
            used = folder_gb(folder)
            if used > SESSION_QUOTA_GB:
                return f"disk quota: {folder.name} holds {used:.1f} GB > {SESSION_QUOTA_GB:.0f} GB per session"
        return None
    return watch


def _is_part_folder(d: Path, stop: Path) -> bool:
    while True:
        if d.name == "machine" or any((d / m).exists() for m in PART_MARKERS):
            return True
        if d == stop or d.parent == d:
            return False
        d = d.parent


def clean_arrays(domain: str, lab: Lab, before: float) -> dict:
    """Remove large intermediate arrays written before `before` (the current round's start) from the workspace:
    array files of at least CLEAN_MIN_MB, outside machines and part folders. Reports, scripts, machines, parts and
    small files stay. Each cleaned folder gets a .cleanup.json listing what was removed."""
    ws = paths(domain)["ws"]
    removed, freed = {}, 0
    if not ws.exists():
        return {"files": 0, "gb": 0.0}
    for dirpath, dirnames, filenames in os.walk(ws, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in ("machine", "__pycache__")]
        d = Path(dirpath)
        for name in filenames:
            p = d / name
            if p.suffix.lower() not in ARRAY_SUFFIXES or p.is_symlink():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < CLEAN_MIN_MB * 2**20 or st.st_mtime >= before or _is_part_folder(d, ws):
                continue
            try:
                p.unlink()
            except OSError:
                continue
            freed += st.st_size
            removed.setdefault(d, []).append({"file": name, "mb": round(st.st_size / 2**20, 1),
                                              "modified": st.st_mtime})
    for d, files in removed.items():
        man = d / ".cleanup.json"
        try:
            old = json.loads(man.read_text()) if man.exists() else []
        except ValueError:
            old = []
        man.write_text(json.dumps(old + [{"round": lab.round, "t": time.time(), "removed": files}], indent=1))
    out = {"files": sum(len(v) for v in removed.values()), "gb": round(freed / 2**30, 2)}
    if out["files"]:
        lab.event("arrays_cleaned", **out, folders=[str(d.relative_to(ws)) for d in list(removed)[:20]])
    return out


# ------------------------------------------------------------------ the assay broker
class AssayBroker:
    """Serves the scientist's assay tool. The tool server is sandboxed and cannot read held-out rows; it writes a
    request to runs/<d>/broker/requests/<id>.json and polls broker/results/<id>.json. This thread (in the lab
    process) refreshes broker/heartbeat every 10 s, validates each request (the machine folder must lie inside the
    workspace and hold no links), runs judge.assay in a child process and writes the aggregate-only result."""

    def __init__(self, domain: str, lab: Lab | None = None):
        self.domain, self.lab = domain, lab
        b = paths(domain)["broker"]
        self.req, self.claimed, self.res, self.beat = b / "requests", b / "claimed", b / "results", b / "heartbeat"
        for d in (self.req, self.claimed, self.res):
            d.mkdir(parents=True, exist_ok=True)
        self.stop_ev = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=ASSAY_WORKERS, thread_name_prefix="assay")
        self.running: dict[str, object] = {}
        self.procs: dict[str, object] = {}                  # request id -> its assay process
        self.threads: list[threading.Thread] = []

    def set_lab(self, lab: Lab) -> None:
        self.lab = lab

    def _event(self, kind: str, **body) -> None:
        if self.lab is not None:
            self.lab.event(kind, **body)

    def _write(self, rid: str, res: dict) -> None:
        custody.write_aggregate(self.res / f"{rid}.json", res)

    def start(self) -> "AssayBroker":
        for f in self.claimed.glob("*.json"):           # claimed before a restart and never answered
            rid = f.stem
            if not (self.res / f"{rid}.json").exists():
                self._write(rid, {"id": rid, "error": "the lab restarted while this assay ran; request it again"})
            f.unlink(missing_ok=True)
        self._heartbeat()
        for target in (self._beat_loop, self._scan_loop):
            t = threading.Thread(target=target, daemon=True, name=f"broker-{target.__name__}")
            t.start()
            self.threads.append(t)
        return self

    def stop(self, wait_s: float = 0) -> None:
        """Stop serving: no heartbeat, queued requests dropped, running assay processes stopped (their requests get
        an error result when the broker next starts)."""
        self.stop_ev.set()
        self.beat.unlink(missing_ok=True)
        for proc in list(self.procs.values()):
            scientist.stop_group(proc)
        self.pool.shutdown(wait=wait_s > 0, cancel_futures=True)

    def _heartbeat(self) -> None:
        tmp = self.beat.with_suffix(".tmp")
        tmp.write_text(str(time.time()))
        os.replace(tmp, self.beat)

    def _beat_loop(self) -> None:
        while not self.stop_ev.wait(10):
            try:
                self._heartbeat()
            except OSError:
                pass

    def _scan_loop(self) -> None:
        while not self.stop_ev.wait(2):
            try:
                self.scan_once()
            except Exception as e:
                self._event("broker_error", error=f"{type(e).__name__}: {e}"[:400])

    def validate(self, req) -> tuple[dict | None, str | None]:
        """The request, normalized, or why it is refused."""
        if not isinstance(req, dict):
            return None, "the request is not a JSON object"
        rid = str(req.get("id", ""))
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", rid):
            return None, "bad request id"
        ws = paths(self.domain)["ws"].resolve()
        md = req.get("machine_dir")
        if not isinstance(md, str) or not md:
            return None, "machine_dir is missing"
        mdir = Path(os.path.realpath(os.path.expanduser(md)))
        if not str(mdir).startswith(str(ws) + os.sep):
            return None, f"machine_dir must be a folder inside the workspace {ws}"
        problems = custody.custody_problems(mdir)
        if problems:
            return None, f"the machine folder holds links or escapes: {problems[:4]}"
        fake = req.get("fake_parts")
        if fake is not None and not (isinstance(fake, list) and all(isinstance(x, str) for x in fake)):
            return None, "fake_parts must be a list of part names or null"
        ref = req.get("reference")
        out = {"id": rid, "machine_dir": str(mdir), "note": str(req.get("note") or "")[:2000],
               "fake_parts": fake or None, "t": req.get("t")}
        if ref:
            if not isinstance(ref, str):
                return None, "reference must be a machine folder path"
            rdir = Path(os.path.realpath(os.path.expanduser(ref)))
            art = paths(self.domain)["art"].resolve()
            if not (str(rdir).startswith(str(ws) + os.sep) or str(rdir).startswith(str(art) + os.sep)):
                return None, "reference must be a machine folder in the workspace or the lab's artifacts"
            if custody.custody_problems(rdir):
                return None, "the reference folder holds links or escapes"
            out["reference"] = str(rdir)
        return out, None

    def scan_once(self) -> None:
        for f in sorted(self.req.glob("*.json")):
            rid = f.stem
            dst = self.claimed / f.name
            try:
                os.replace(f, dst)                       # claim it: each request runs once
            except OSError:
                continue
            req = None
            for _ in range(10):                          # a request still being written: wait for it
                try:
                    req = json.loads(dst.read_text())
                    break
                except (ValueError, OSError):
                    time.sleep(0.5)
            norm, why = self.validate(req)
            if why:
                self._write(rid, {"id": rid, "error": f"assay refused: {why}"})
                dst.unlink(missing_ok=True)
                self._event("assay_refused", id=rid, why=why)
                continue
            if disk_free_gb(self.domain) < DISK_FLOOR_GB:
                self._write(rid, {"id": rid, "error": f"assay refused: the disk is below its {DISK_FLOOR_GB} GB floor"})
                dst.unlink(missing_ok=True)
                continue
            dst.write_text(json.dumps(norm))
            self.running[rid] = self.pool.submit(self._run, rid, dst)

    def _run(self, rid: str, req_file: Path) -> None:
        tmp_out = self.claimed / f"{rid}.result.tmp.json"
        root = pinning.current_root()
        t0 = time.time()
        try:
            with open(paths(self.domain)["root"] / "broker" / "assays.log", "a") as log:
                code, reason, _ = scientist.run_tree(
                    [sys.executable, "-B", "-m", "autofm.custody", "assay", self.domain, str(req_file), str(tmp_out)],
                    b"", log, timeout_s=3 * 3600 + 600, env={**os.environ, "PYTHONPATH": str(root)}, cwd=str(root),
                    on_start=lambda proc: self.procs.__setitem__(rid, proc))
            if tmp_out.exists():
                res = json.loads(tmp_out.read_text())
            else:
                res = {"id": rid, "error": f"the assay process ended without a result (exit {code}"
                                           + (f", {reason}" if reason else "") + ")"}
            self._write(rid, res)
            self._event("assay_served", id=rid, machine=json.loads(req_file.read_text()).get("machine_dir"),
                        read=res.get("read"), error=(res.get("error") or "")[:200] or None,
                        seconds=round(time.time() - t0, 1))
        except Exception as e:
            self._write(rid, {"id": rid, "error": f"broker failure: {type(e).__name__}: {e}"[:600]})
        finally:
            tmp_out.unlink(missing_ok=True)
            req_file.unlink(missing_ok=True)
            self.running.pop(rid, None)
            self.procs.pop(rid, None)
            try:
                custody.seal_reports(self.domain, paths(self.domain)["root"] / "assays")
            except Exception as e:
                self._event("seal_failed", error=repr(e)[:300])


# ------------------------------------------------------------------ what the scientist sees
def _num(x, fmt="+.4f", default="n/a") -> str:
    return format(x, fmt) if isinstance(x, (int, float)) and not isinstance(x, bool) else default


def verdict_text(n) -> str:
    """A node's verdict from its structured fields: outcome, gain over the champion it was judged against, breadth,
    harm, credit."""
    vc, cr = n.vs_champion or {}, n.credit or {}
    parts = [f"{n.outcome}"]
    if n.score is not None:
        parts.append(f"panel {_num(n.score, '.4f')}")
    if vc:
        parts.append(f"vs {n.champion_at_build or 'champion'} {_num(vc.get('gain'))} (SE {_num(vc.get('se'), '.4f')})")
        bd = vc.get("broad") or {}
        if bd:
            parts.append(f"{bd.get('tasks_up')}/{bd.get('tasks')} tasks up, without {bd.get('without_top_task')} "
                         f"{_num(bd.get('gain'))} (SE {_num(bd.get('se'), '.4f')})")
        if vc.get("broke"):
            parts.append(f"broke {vc['broke']}")
    if cr.get("best_fake"):
        parts.append(f"credit {cr.get('parts')} vs fakes {_num(cr.get('gain'))} (SE {_num(cr.get('se'), '.4f')})")
    elif cr.get("skipped"):
        parts.append(f"fakes not run ({cr['skipped'][:60]})")
    elif n.outcome not in (None, "crashed", "invalid", "seed"):
        parts.append("nothing to fake (no new knowledge-bearing tensors)")
    if n.vs_current:
        parts.append(f"vs current champion {n.vs_current.get('against')}: {n.vs_current.get('outcome')} "
                     f"{_num((n.vs_current.get('vs_champion') or {}).get('gain'))}")
    return "; ".join(parts)


def provenance(domain: str, lab: Lab) -> str:
    """How much of the champion is borrowed vs written, and which origin each accepted gain along its lineage came
    from, read from each node's OWN frozen machine (a part later replaced keeps the origin it had)."""
    d = machine_of(domain, lab.champion)
    bp = blueprint(d)
    w = {"borrowed": 0, "edited": 0, "written": 0}
    for n, spec in bp["parts"].items():
        o = spec.get("origin", "written")
        w[o if o in w else "written"] += sum(t.numel() for t in load_weights(d, n).values())
    gains = {"borrowed": 0.0, "edited": 0.0, "written": 0.0}
    for nid in lab.lineage():
        n = lab.nodes[nid]
        if nid == "root" or n.outcome not in ("accepted", "simplified"):
            continue
        g = (n.vs_champion or {}).get("gain")
        if not isinstance(g, (int, float)):
            continue
        try:
            own = blueprint(machine_of(domain, nid))["parts"]
        except (OSError, ValueError, KeyError):
            own = {}
        origins = {(own.get(x) or {}).get("origin", "written") for x in (n.credit or {}).get("parts", [])} or {"written"}
        o = "borrowed" if "borrowed" in origins else "edited" if "edited" in origins else "written"
        gains[o] += float(g)
    total = sum(v for v in gains.values() if v > 0)
    share = (f"{100 * (max(gains['borrowed'], 0) + max(gains['edited'], 0)) / total:.0f}% from borrowed or edited "
             "knowledge" if total > 0 else "no positive gain booked yet")
    return (f"Weights in the champion: borrowed {w['borrowed']:,}, edited {w['edited']:,}, written {w['written']:,}. "
            f"Panel gain along the champion's lineage (each move's gain over the champion it beat, booked by the "
            f"origin of its credited parts in its own machine): borrowed {gains['borrowed']:+.3f}, edited "
            f"{gains['edited']:+.3f}, written {gains['written']:+.3f} ({share}).")


def forecast_record(lab: Lab) -> dict:
    """Locked forecasts against the judge's measured gain over the champion each move was judged against (its paired
    comparison and SE). Moves off an empty seed (a champion scoring 0) are left out: they measure the seed."""
    rows = []
    for n in sorted((n for n in lab.nodes.values() if n.id != "root"), key=lambda n: n.t):
        pred = (n.prediction or {}).get("panel_gain") if isinstance(n.prediction, dict) else None
        vc = n.vs_champion or {}
        if not isinstance(pred, (int, float)) or isinstance(pred, bool) or n.outcome in (None, "crashed", "invalid"):
            continue
        if not isinstance(vc.get("gain"), (int, float)):
            continue
        comp = lab.nodes.get(n.champion_at_build or n.parent)
        if comp is not None and comp.id == "root" and not (comp.score or 0):
            continue
        rows.append({"node": n.id, "predicted": round(float(pred), 4), "actual": round(float(vc["gain"]), 4),
                     "se": round(float(vc.get("se") or 0), 4), "against": n.champion_at_build or n.parent,
                     "p_accept": (n.prediction or {}).get("p_accept"), "outcome": n.outcome})
    if not rows:
        return {"rows": []}
    pr, ac = np.array([r["predicted"] for r in rows]), np.array([r["actual"] for r in rows])
    return {"rows": rows[-8:], "n": len(rows), "median_predicted": round(float(np.median(pr)), 4),
            "median_actual": round(float(np.median(ac)), 4),
            "sign_agreement": round(float(np.mean(np.sign(pr) == np.sign(ac))), 2),
            "within_2se": round(float(np.mean([abs(r["predicted"] - r["actual"]) <= 2 * max(r["se"], 1e-9)
                                                for r in rows])), 2)}


def _report_key(p: Path) -> tuple:
    m = re.match(r"r(\d+)_(\d+)", p.parent.name)
    return (int(m.group(1)), int(m.group(2))) if m else (-1, -1)


def extract_reports(domain: str) -> list[Path]:
    """Extraction reports, oldest first, ordered by round and item (folder r<round>_<item>)."""
    d = paths(domain)["ws"] / "extract"
    return sorted(d.glob("*/report.md"), key=_report_key) if d.exists() else []


def _hyp_flag(lab: Lab, hid) -> str:
    h = lab.hypotheses.get(str(hid or ""))
    return f" [hypothesis {h.status.upper()}]" if h is not None and h.status not in LIVE else ""


def candidate_problem(lab: Lab, c: dict, forecasts: dict | None = None) -> str | None:
    """Why a pool candidate cannot run now (None: it can)."""
    h = lab.hypotheses.get(str(c.get("hypothesis") or ""))
    if h is not None and h.status in (REFUTED, SHELVED):
        return f"its hypothesis {h.id} is {h.status} ({h.reason[:80]})"
    if c.get("type") == "merge":
        pred = c.get("prediction") if c.get("prediction") else (forecasts or {}).get(c["id"])
        if not _valid_prediction(pred):
            return ("a harness-made candidate needs your forecast (agenda 'forecasts')" if c.get("origin") == "harness"
                    else "its prediction is not a dict with a numeric panel_gain")
    return None


def _sections(domain: str, lab: Lab) -> list[tuple[str, callable]]:
    p = paths(domain)
    champ = lab.nodes[lab.champion]

    def header():
        info = pinning.pin_info()
        return (f"Round {lab.round + 1}. Champion machine: node {champ.id}, PANEL mean {_num(champ.score, '.4f')} "
                f"(judge rows). Its folder (read-only): {machine_of(domain, champ.id)}\n"
                + (f"Harness: the pinned copy of {info['sha'][:10]} at {pinning.current_root()} (changes to the "
                   "harness take effect at the next round)" if info else
                   f"Harness: the live tree at {pinning.current_root()} (not pinned)"))

    def machine():
        return describe(machine_of(domain, champ.id))

    def capability():
        lines = [provenance(domain, lab)]
        bd = [b for b in beyond(domain) if b.get("node") == lab.champion]
        if bd and "error" not in bd[-1]:
            b = bd[-1]
            lines.append(f"Out-of-domain contribution (a record, not a target): the champion loses {_num(b.get('gain'))} "
                         f"(SE {_num(b.get('se'), '.4f')}) on the panel when its out-of-domain parts {b.get('parts')} "
                         f"are faked. In-domain parts: {b.get('in_domain_parts')}; undeclared: {b.get('undeclared')}.")
        elif bd:
            lines.append(f"Out-of-domain contribution: its measurement failed ({str(bd[-1].get('error'))[:200]}).")
        else:
            lines.append("Out-of-domain contribution: not measured for this champion yet (measured at each promotion).")
        return "\n".join(lines)

    def diagnosis():
        dg = champion_diagnosis(domain, lab, compute=False)
        if not dg:
            return "not available yet (computed at the start of each round for a new champion)"
        lines = ["Labels (training rows, the benchmark's metric):",
                 "  NEEDS_INFORMATION = the head reads what the stream holds and the task is WEAK (below its ceiling, "
                 "or below the panel median when no ceiling is known): the machine lacks knowledge -> borrow it "
                 "through the reasoning chain (the main reason to search for a part);",
                 "  UNUSED = only a nonlinear combination reads it -> add a computation that combines;",
                 "  LOST = the stream holds it, the head does not read it -> adapt (head, write-back, width; a change "
                 "that only re-derives recipes is judged on gain, breadth and harm);",
                 "  SERVED = the task is strong: not a need by itself. (the machine never "
                 "had it; treat it as NEEDS_INFORMATION.)"]
        for t, e in (dg.get("tasks") or {}).items():
            if not isinstance(e, dict):
                continue
            gs = [v for k, v in (e.get("error_slices") or {}).items() if k.startswith("group_") and isinstance(v, dict)]
            sl = ", ".join(f"{_num(v.get('error'), '.2f')} (n={v.get('size')})"
                           for v in sorted(gs, key=lambda v: -(v.get("error") or 0)))
            best = e.get("best") or {}
            ceil = e.get("ceiling")
            ceil_txt = (f"; ceiling {_num(ceil.get('score') if isinstance(ceil, dict) else ceil, '.3f')}"
                        + (f" ({ceil.get('source')})" if isinstance(ceil, dict) and ceil.get("source") else "")
                        if ceil is not None else "")
            lines.append(f"- {t}: {str(e.get('gap', '?')).upper()} | head reads {_num(e.get('head_reads'), '.3f')}; "
                         f"best readout {_num(best.get('score'), '.3f')} at {best.get('stage')}/{best.get('view')}"
                         f"{ceil_txt}; nonlinear {e.get('nonlinear_on_top64')} vs linear {e.get('linear_on_top64')}; "
                         f"raw-reader floor {_num(e.get('reader_floor'), '.3f')}"
                         + (f" | error by input group: {sl}" if sl else ""))
        lines.append(f"Recurring: {json.dumps(dg.get('summary'))[:600]}. Full report in runs/{domain}/diagnosis/")
        return "\n".join(lines)

    def per_task():
        return "\n".join(f"- {t}: {_num(sc, '.3f')}" for t, sc in sorted(champ.scores.items(), key=lambda kv: kv[1]))

    def milestone_s():
        ms = milestones(domain)
        return "\n".join(f"- {m.get('node')} (round {m.get('round')}): whole benchmark "
                         f"{_num((m.get('full') or {}).get('mean'), '.4f')}" for m in ms[-4:]) or "- none yet"

    def moves():
        out = []
        for n in sorted((n for n in lab.nodes.values() if n.id != "root"), key=lambda n: n.t)[-12:]:
            mv = n.move or {}
            out.append(f"- {n.id} on {n.parent} [{mv.get('kind', '?')} {', '.join(map(str, mv.get('parts', [])))}] "
                       f"(hyp {n.hypothesis}{', harness combination' if n.origin == 'harness' else ''}) -> "
                       f"{verdict_text(n) if n.outcome else 'not judged yet'} | build: "
                       f"{n.summary.split(' || ')[0][:200]} | report {p['results'] / (n.id + '.json')}")
        return "\n".join(out) or "- none yet"

    def parents():
        out = []
        for n in suggest_parents(lab):
            out.append(f"- {n.id}: {verdict_text(n) if n.id != 'root' else 'seed'}; visits {n.visits}; "
                       f"machine {machine_of(domain, n.id)}")
        return "\n".join(out)

    def hypotheses():
        from .falsify import standing
        live = sorted((h for h in lab.hypotheses.values() if h.status in LIVE),
                      key=lambda h: (h.status != PENDING, -h.touched))
        out = []
        for h in live[:20]:
            best = max((lab.nodes[i].score for i in h.nodes if i in lab.nodes and lab.nodes[i].score is not None),
                       default=None)
            stn = standing(domain, h.id)
            rel = [o.verdicts[h.id].get("relation") for o in lab.observations.values() if h.id in o.verdicts]
            out.append(f"- {h.id} [{h.status}] {h.statement[:220]}"
                       + (f" | explains: {h.explains[:140]}" if h.explains else "")
                       + (f" | predicts: {h.predicts[:140]}" if h.predicts else "")
                       + f" | belief {h.confidence if h.confidence is not None else 'unstated'}"
                       + (f" ({h.confidence_why[:120]})" if h.confidence_why else "")
                       + f" | tests {stn['tests']}: {stn['verdict']} (support e={stn['e_support']}, against "
                         f"e={stn['e_against']}) | observations +{rel.count('supports')} -{rel.count('refutes')}"
                       + (f" | best panel {best:.4f}" if best is not None else ""))
        if len(live) > 20:
            out.append(f"- ... {len(live) - 20} more live hypotheses in state.json")
        closed = sorted((h for h in lab.hypotheses.values() if h.status not in LIVE), key=lambda h: -h.touched)
        if closed:
            out.append(f"Closed ({len(closed)}; newest 6): " + "; ".join(
                f"{h.id} {h.status}: {h.statement[:70]} -- {h.reason[:60]}" for h in closed[:6]))
        return "\n".join(out) or "- none yet"

    def open_items():
        opn = [q for q in lab.open_items.values() if q.get("status") == "open"]
        return (f"({len(opn)} open; close one by explaining it)\n" +
                "\n".join(f"- {q['id']} [{q.get('kind')}] {str(q.get('text'))[:240]} ({q.get('source')})"
                          for q in opn[-15:]))

    def forecasts():
        fr = forecast_record(lab)
        if not fr.get("rows"):
            return "- no judged forecasts yet"
        out = [f"{fr['n']} judged moves: median predicted {fr['median_predicted']:+.4f}, median measured "
               f"{fr['median_actual']:+.4f}, sign agreement {fr['sign_agreement']}, within 2 SE {fr['within_2se']}"]
        for r in fr["rows"]:
            out.append(f"- {r['node']}: predicted {r['predicted']:+.4f}, measured {r['actual']:+.4f} (SE {r['se']:.4f}) "
                       f"vs {r['against']} -> {r['outcome']} (p_accept {r['p_accept']})")
        return "\n".join(out)

    def pool():
        open_ = [c for c in lab.pool if c.get("status") == "pool"]
        runnable = [c for c in open_ if candidate_problem(lab, c) is None or c.get("origin") == "harness"]
        parked = [c for c in open_ if c not in runnable]
        out = [f"({len(open_)} open: {len(runnable)} runnable, {len(parked)} parked because their hypothesis is "
               "refuted or shelved or their prediction is invalid; ids are POOL ids)"]
        for c in runnable[-24:]:
            pred = c.get("prediction") if isinstance(c.get("prediction"), dict) else {}
            what = (c.get("move") or {}).get("what") if isinstance(c.get("move"), dict) else None
            out.append(f"- {c['id']} [{c.get('type')}, round {c.get('round')}"
                       + (", HARNESS-MADE: needs your forecast" if c.get("origin") == "harness" else "")
                       + f"] hyp {c.get('hypothesis')}{_hyp_flag(lab, c.get('hypothesis'))}: "
                       f"{str(what or c.get('function') or c.get('need') or '')[:180]} | forecast "
                       f"{pred.get('panel_gain', 'n/a')} | resolves {c.get('resolves')}"
                       + (f" | last rejected: {str(c['rejected_why'])[:100]}" if c.get("rejected_why") else ""))
        return "\n".join(out)

    def library():
        from .library import library_cards
        cards = library_cards(domain)
        out = [f"({len(cards)} verified parts; each folder holds card.json with donor, cut, grain and verifications)"]
        for c in cards[-30:]:
            out.append(f"- {c.get('name')} ({c.get('grain')}, in_domain={c.get('in_domain')}, best margin "
                       f"{c.get('best_margin')}): {str(c.get('computes'))[:160]} | {c.get('path')}")
        return "\n".join(out) if cards else "- empty: the extract loop fills it"

    def reports():
        rs = extract_reports(domain)
        return ("newest last: " + ", ".join(str(r) for r in rs[-6:])) if rs else "- none yet"

    def assays_s():
        out = []
        for a in assays(domain)[-12:]:
            vf, vc = a.get("vs_fake") or {}, a.get("vs_champion") or {}
            out.append(f"- {a.get('assay')} vs {a.get('champion')}: {str(a.get('note', ''))[:140]} | parts "
                       f"{a.get('faked') or a.get('diff')} | vs fake {vf.get('gain', 'n/a')} (SE {vf.get('se', '-')}), "
                       f"vs champion {vc.get('gain', 'n/a')} (SE {vc.get('se', '-')}) -> {a.get('read')} | "
                       f"{a.get('machine')}")
        return "\n".join(out) or "- none yet"

    def observations():
        return "\n".join(f"- {o.id}: {o.content[:220]} " + json.dumps({k: v.get('relation') for k, v in o.verdicts.items()})
                         for o in list(lab.observations.values())[-10:]) or "- none yet"

    def lessons():
        return "\n".join(f"- [{l.kind}] {l.text[:220]}" + (f" ({l.node})" if l.node else "")
                         for l in lab.lessons[-20:]) or "- none yet"

    def harness():
        from .evolve import changelog_view
        return changelog_view()

    def disk():
        free = disk_free_gb(domain)
        used = folder_gb(p["ws"]) if p["ws"].exists() else 0.0
        return (f"{free:.0f} GB free on the lab's volume (floor {DISK_FLOOR_GB:.0f} GB: below it no session, "
                f"judgment or assay starts); workspace {used:.0f} GB (lab quota {LAB_QUOTA_GB:.0f} GB); one session "
                f"may write {SESSION_QUOTA_GB:.0f} GB before it is stopped. Array files of {CLEAN_MIN_MB:.0f} MB or "
                f"more ({', '.join(sorted(ARRAY_SUFFIXES))}) outside machines and part folders are removed after "
                "their round; each cleaned folder lists them in .cleanup.json.")

    secs = [("", header), ("The champion machine (execution order)", machine),
            ("Where the machine's capability comes from", capability),
            ("Diagnosis of the champion: WHY it fails, per task", diagnosis),
            ("Champion per panel task (judge rows; weakest first)", per_task),
            ("Milestones (champion on the whole benchmark; the sealed test is scored too, only the owner sees it)",
             milestone_s),
            ("Moves tried (newest last; verdict numbers from the judge)", moves),
            ("Machines you may build on (the champion, accepted moves and the seed; tree-search order)", parents),
            ("Hypotheses: live ones with your belief and their test standing (e >= 10: supported / refuted)",
             hypotheses),
            ("OPEN ITEMS: what is not yet explained", open_items),
            ("YOUR FORECASTS vs the judge's measured gain over the champion", forecasts),
            ("CANDIDATE POOL: drafted, not yet run", pool),
            ("This lab's part library", library), ("Extract reports", reports),
            ("Assays measured so far (newest last; full records in " + str(p["root"] / "assays.jsonl") + ")", assays_s),
            ("Observations (newest last)", observations), ("Lessons (typed, newest last)", lessons),
            ("Harness changes (made by the harness engineer from your logs and the issues you filed)", harness),
            ("Disk", disk)]
    return secs


def view(domain: str, lab: Lab, cap: int = 60000) -> str:
    """What the scientist sees: the machine, where it stands, and the state of the science. Every section is built on
    its own: one that fails says so instead of stopping the round."""
    lines = []
    for title, fn in _sections(domain, lab):
        try:
            body = fn()
        except Exception as e:
            body = f"(this section could not be built: {type(e).__name__}: {str(e)[:200]})"
        lines.append((f"\n## {title}\n" if title else "") + body)
    try:
        if lab.stagnating():
            lines.append("\nSTAGNATION: the champion has not improved for 2 rounds. Question the machine's design, not "
                         "only its parts: borrow new knowledge for the weakest tasks, remove, replace or rewire, or "
                         "a materially different hypothesis.")
    except Exception:
        pass
    text = "\n".join(lines)
    return text if len(text) <= cap else text[:cap] + "\n... (view truncated)"


def _understanding(domain_name: str, cap: int = 8000) -> str:
    f = paths(domain_name)["ws"] / "understanding.md"
    if not f.exists():
        return "(not written yet: the UNDERSTAND phase writes it before the first hypotheses)"
    t = f.read_text(errors="ignore")
    return t if len(t) <= cap else t[:cap] + f"\n... (truncated; the full file is {f})"


def context(domain_name: str, lab: Lab, allow_downloads: bool) -> str:
    domain = load_task(domain_name)
    root = pinning.current_root()
    dl = ("You may download whatever your hypotheses call for (download_model records the exact revision). Download "
          "only what you need, and delete donor files the machine no longer uses."
          + ("" if shell_network(allow_downloads) else " Your shell has no network in this run: download models "
             "with the tool server (download_model, load_model), which has.") if allow_downloads else
          "Downloads are switched off for this run: do not download models (your shell has no network and the tool "
          "server is told AUTOFM_ALLOW_DOWNLOADS=0). If a move needs a model, list it under 'needs_download' "
          "(repo id, approximate size, why) in candidates.json or agenda.json; the owner decides.")
    return f"""{CHARTER}

## This domain: {domain_name}
{domain.DESCRIPTION}
Visible data: {domain.VISIBLE}
Python with torch/transformers/sklearn: {sys.executable} (the harness you import is the pinned copy at {root})
Check a machine: the `check` tool runs it on CPU and on the judge's GPU, on training rows, for every task. In your
shell, `{sys.executable} -m autofm check --domain {domain_name} --machine <folder>/machine [--parent <folder>]` runs
the same check on CPU only (your shell has no GPU) and prints the blueprint and the diff.
Load any machine into the instruments with load_model("<machine folder>") to probe, localize or ablate its parts.

## Where parts come from
There is no inventory. Your hypotheses decide what you look for; then you go out and find it: model hubs, papers,
released code, any field and any modality. Whatever happens to be on this machine is irrelevant. {dl}

## UNDERSTANDING of this domain (written by the scientist from its sources; `understanding.md` in the workspace,
## extend or correct it when evidence demands)
{_understanding(domain_name)}

## State of the science
{view(domain_name, lab)}
"""


# ------------------------------------------------------------------ the asks
UNDERSTAND_ASK = """
# UNDERSTAND (once, before the first hypotheses): learn the domain
Study this benchmark the way a scientist of its field would. For each task (or family of tasks), from the benchmark's
own sources (the papers and datasets named in its description) and the field's literature (search the web; cite what
you use), write down:
- what a label MEANS in the world (what was measured, how, in which organism/system/setting);
- what in the INPUT determines it: the known mechanisms and features, how strong the evidence is, what is disputed;
- what is known to make it hard (confounds, label noise, class balance, what published methods fail on);
- which properties of an input you would check to see why a model fails on it.
Then, from the training rows only, check two or three of these claims against the data and say what you found.
Write it all to `understanding.md` in your workspace, with sources. Mark each claim as sourced, checked on the
training rows, or your inference. Later sessions read this file and may extend or correct it.
"""

HYPOTHESIS_ASK = f"""
# DRAFT (round phase 1 of 4): update what you believe, then draft a POOL of candidate experiments
A separate session SELECTS from the pool afterwards; you do not run experiments here. Read the state of the science
above: the champion's diagnosis, your BELIEFS and the test standing of each live hypothesis, the OPEN ITEMS, your
FORECAST record, the pool, the library, the last verdicts and the extract reports.

The NEED comes from the diagnosis, per task:
  NEEDS_INFORMATION (weak, and the head already reads what the stream holds): the machine lacks knowledge. This is
                    the main reason to borrow: reason the chain below for it.
  UNUSED            only a nonlinear combination reads it: add a computation that combines.
  LOST              the stream holds it, the head does not read it: adapt (a head, write-back or width). A change
                    whose only new tensors are recipe outputs carries no new knowledge: the judge has nothing to fake
                    and decides it on gain, breadth and harm.
  SERVED            the task is strong: not a need by itself.
Start from the WEAKEST tasks and reason the chain for each extraction: need -> function (in words that name no
field) -> which model's training must have built a circuit for it, and why (any field, this domain's included) ->
how to localize it in that model (weight math first, then running only those pieces) -> how to render the function
in this domain. A circuit cannot be searched for; it is reasoned to and then found by experiment. Borrow at whatever
grain carries the need, including a whole task-trained model. A prerequisite is not a reason to defer: make it an
extract item (a cheap test, probe or verification is an extraction).

Write `candidates.json` in your workspace:
{{
  "observations": [{{"content": "...", "verdicts": {{"<hypothesis id>": {{"relation": "supports|refutes|neutral", "why": "..."}}}}}}],
  "lessons": [{{"kind": one of {list(LESSON_KINDS)}, "text": "...", "node": "<node id or null>"}}],
  "hypothesis_ops": [ {{"op": "new" | "refine" | "refute" | "shelve" | "revive",
     for new/refine: "mechanism": "a claim about the WORLD: what in the data determines the labels and what the machine
                                   lacks to see it, in the domain's own terms (read UNDERSTANDING above)",
                     "explains": "which observed failures it accounts for (diagnosis labels, tasks, failing input groups)",
                     "predicts": "which inputs the machine gets wrong now, and what a fix would change: specific enough
                                  to be wrong",
                     "test": "how it will be tested: parts, controls, cuts, junctions, verification",
                     "rationale": "...",
     for refine also: "of": "<id>", "new_evidence": "the NEW observation that motivates refining",
     for refute/shelve/revive: "id", "reason" -- REFUTE a hypothesis whose prediction failed}} ],
  "beliefs": [{{"id": "<hypothesis id or new:i>", "confidence": <0..1, how likely it is TRUE given ALL the evidence>,
               "why": "the evidence for and against, including its tests"}}],
  "open_items": [{{"op": "new", "kind": "unexplained" | "gap" | "contradiction", "text": "what is not explained"}} |
                 {{"op": "close", "id": "<open item id>", "by": "what explained it"}}],
  "retract_tests": [{{"id": "<test id from tests.jsonl>", "reason": "why that record is not valid evidence"}}],
  "candidates_extract": [ 4 to 8 {{"id": "c<short name>", "hypothesis": "<id or new:i / refine:i>",
               "need": "the diagnosis label and its numbers, the tasks that share it, the inputs it fails on",
               "function": "the computation that would fix it, in words that name no field",
               "pressure": "WHICH kind of model must have built a circuit for that function and WHY (its training
                            objective could not be met without it); what would show this argument wrong",
               "donor": "the strongest recent model that pressure points to, and why it beats older or smaller ones",
               "localize": "the weight math to run first (weight_circuits, relation_heads, motifs, mlp_neurons,
                            match_heads) and the pieces to then run and patch (run_piece, head_probe,
                            activation_patch)",
               "donor_stimuli": "inputs in the DONOR's own domain where only the function varies",
               "machine_stimuli": "the same function rendered in THIS domain, to anchor the junction",
               "grain": "neurons|heads|subspace|circuit|span|layer|block|whole model",
               "prediction": "...", "falsified_if": "...",
               "resolves": ["<hypothesis or open item ids>"], "information": "what we learn whichever way"}} ],
  "candidates_merge": [ 4 to 8 {{"id": "c<short name>", "hypothesis": "<id or new:i>",
              "parent": "<the champion or an accepted node (see 'Machines you may build on')>",
              "dir": "merge_<short_name>",
              "move": {{"kind": one of {list(MOVES)}, "parts": ["<part names>"], "what": "which parts (library, the
                       machine's own, or cut in the build session) enter the stream where, through which junctions,
                       connectors, lanes or edits, and what the head reads"}},
              "prediction": {{"statement": "...", "panel_gain": <the panel-mean gain you expect over the champion this
                             move will be judged against: the judge's paired comparison>, "p_accept": <0..1>,
                             "tasks_expected_to_move": ["..."],
                             "why_fakes_will_fail": "why the same parts with fake weights would not do the same (or:
                                                     'recipe-only: no new knowledge, judged on gain/breadth/harm')",
                             "falsified_if": "..."}},
              "resolves": ["<hypothesis or open item ids>"], "information": "what we learn either way"}} ],
  "needs_download": [{{"repo": "...", "approx_gb": <number>, "why": "..."}}]   (only when downloads are off)
}}
Forecast what you actually expect: your record shows what you predicted and what the judge measured. Ids you give
are the pool's ids; a re-drafted id replaces its earlier pool entry.
"""

SELECT_ASK = """
# SELECT (round phase 2 of 4): choose what runs this round
`candidates.json` in your workspace holds this round's drafted candidates under their POOL ids; the CANDIDATE POOL
above holds the unselected ones from earlier rounds (HARNESS-MADE candidates bring an accepted move that is not in
the champion back for combination: they run only with a forecast from you). You did not write them in this session:
judge them fresh.
1. FALSIFY before building: for the hypotheses the leading candidates rest on, test their "predicts" claims on
   TRAINING rows with a script that prints its p-values as one JSON line {"p_support": .., "p_against": ..}, and
   record it with `record_test` (the harness re-runs the script and records what it prints; declare rows "fresh" or
   "reused" and kind "confirmatory" or "diagnostic"). A hypothesis that a cheap test already refutes does not get an
   expensive experiment.
2. SCREEN cheaply: weight math (`weight_circuits`, `relation_heads`, `motifs`, `match_heads`), `diagnose` (with
   donors, to see what a donor holds that the machine does not), `find_sources`, `check`, a small `assay` of an
   already-built variant. Never the judge.
3. COMPARE the candidates PAIRWISE on expected gain (forecast, discounted by your record), information (how much it
   would move your beliefs or close open items, whichever way it comes out), cost and risk. Keep diversity: at least
   one pick should open a new direction or resolve an open item, not only refine the leader.
4. CHOOSE AT LEAST ONE experiment when the pool is not empty: running nothing teaches nothing. A candidate whose
   prerequisite is unmet is not deferred: select the cheapest extract item that meets the prerequisite (an
   extraction session may run a test, a probe or a verification), or the merge itself when it is cheap.
Write `agenda.json`:
{
  "tests_run": ["<what you falsified and the standing>"],
  "comparisons": ["<cX> over <cY>: why", ...],
  "merge": ["<up to 3 pool ids>"], "extract": ["<up to 3 pool ids>"],
  "forecasts": {"<harness-made candidate id you selected>": {"statement": "...", "panel_gain": <number>,
                "p_accept": <0..1>, "why_fakes_will_fail": "...", "falsified_if": "..."}},
  "rejected": [{"id": "<pool id>", "why": "..."}],
  "beliefs": [{"id": "<hypothesis id>", "confidence": <0..1>, "why": "updated by the tests you just ran"}],
  "needs_download": [{"repo": "...", "approx_gb": <number>, "why": "..."}],
  "value": "why these, by what they would teach and gain"
}
Unselected candidates stay in the pool for later rounds.
"""

SELECT_RETRY = """
# SELECT, second pass: the first agenda selected nothing
The pool holds {n} runnable candidates, and a round that runs nothing teaches nothing. Write a new `agenda.json`
(same format) that selects AT LEAST ONE: the merge or extraction with the best information per cost, or the cheapest
extract item that tests the prerequisite blocking the others. If no candidate deserves to run, select the extraction
whose result would produce a better candidate. Problems with the first agenda: {problems}
What it said: {value}
"""

EXTRACT_ASK = """
# EXTRACT (round phase 3, in parallel with the merge builds): item {k}
{item}
Follow the item's chain with the instruments (the charter lists them all). A circuit cannot be looked up; it is
reasoned to, then found by experiment:
1. FIND the model the PRESSURE argument names: `find_sources` (literature -> released models), `search_models`,
   `model_card`, `model_structure`; prefer the strongest recent model whose training forced the function;
   `download_model` records the exact revision.
2. LOCALIZE BY MATH first (nothing is run): `weight_circuits`, `relation_heads`, `motifs`, `explain_head`,
   `mlp_neurons`, `match_heads` (the most similar head in another model).
3. CONFIRM BY EXPERIMENT on donor-domain stimuli where only the function varies (`make_stimuli` or your own): run only
   those pieces (`run_piece`), measure heads causally (`head_probe`, `activation_patch`), and units or directions
   (`probe`, `tuning`, `ablate`, `localize`, `localize_subspace`, `communities`). Decodability alone is not enough.
4. CUT at the grain that carries it, with parity against the donor: `extract_heads` (a set of heads),
   `extract_span` (a span from the middle of the model; it reads a stream in the donor's residual space through a
   junction), `extract_part` (a prefix that reads raw input). VERIFY with `verify_cut` against fakes, on the donor's
   own stimuli.
5. CARRY OVER: render the same function in this domain (machine stimuli); fit a junction (`solve` 'junction':
   ortho/affine when the donor runs on the same inputs, shared when it is from another field, moments otherwise) or
   `fit_interface`, report its anchor quality, and say whether the circuit still computes the function here.
6. REGISTER every cut that passes with `register_part` (files, what it computes, donor {{repo, revision}}, its
   tensor_map from cut.json, cut, grain, in_domain, verification ids).
If a step fails, say which one and why: that is a result. Work only under `extract/r{round}_{k}/`. No training of any
kind. Array files of 64 MB or more in this folder are removed after the round: keep what must persist small, or in a
part folder. Finish with `extract/r{round}_{k}/report.md`: what you looked for and where, every verification id with
its result, what you registered, and what was refuted.
"""

BUILD_ASK = """
# MERGE (round phase 3, in parallel with the extractions): build this move
{items}
The folder holds `machine/`, a copy of its parent (format 2: reader -> stream -> blocks -> head). Bring parts in as
BLOCKS on the stream: library parts, the machine's own, or a part you cut here (`extract_part`, `extract_span`,
`extract_heads`). A borrowed piece reads the stream through a junction (`solve` 'junction': stream -> its native input)
and writes back through a connector (`solve` 'connector_null' writes its top output directions into the stream's
least-used directions; 'connector_pca', 'connector_pls'), or works on a lane of a wider stream (a lane whose output
only the head reads is feature stacking: it must still beat its fakes).
Compute every new or changed weight WITHOUT TRAINING with the `solve` tool's closed-form recipes (head_ridge,
head_centroid, head_pos, connector_pca, connector_pls, connector_null, junction, edit, recipe): they are recorded in
the blueprint and re-derived by the judge in every arm, so fakes get the same recipe on their own features. The head
and every written part with weights MUST be recipes. A borrowed or edited part's other tensors must equal its donor's
checkpoint: declare "donor": {{"repo", "revision", "tensor_map"}} (the extract tools write the tensor_map). WSP tools
(edit_linear, fold, set_weights) produce fixed weights: explore with them, then make a winning edit a recipe (solve
'edit', or your own parts/<name>.recipe.py). No optimizer, no gradient steps, no training loop: the judge scans every
script in `<folder>/build/` and every piece of Python this session runs.
No symlinks or hard links inside `machine/`: the harness refuses them. Update the blueprint entries of the parts you
touch (origin, in_domain, role, donor); the harness stamps versions and history.
Check it with the `check` tool (CPU and the judge's GPU, every task), optionally `assay` it, then write
`<folder>/build.json`: {{"summary": "...", "parts": {{"<part>": {{"origin": "borrowed|edited|written",
"donor": {{...}} or null, "how": "cut, connectors, edits, how written"}}}}, "deviations": "anything different from the
agenda, or null", "new_instrument": "a technique the instruments lack that worked, or null"}}. You may not change the
locked prediction.
"""

DEBUG_ASK = """
# DEBUG: the judge could not run the machine in `{dir}` (node {node})
Its report:
{error}
Fix the implementation so it makes the SAME move and tests the SAME locked prediction; check it with the `check`
tool. Update `{dir}/build.json` and note the fix under "deviations".
"""

RESUME_NOTE = """
# RESUMED: this session was interrupted by a lab restart before it finished
Its folder holds what was done so far. Read it, then finish the SAME work as specified above (same move and locked
prediction for a build; same item for an extraction).
"""


# ------------------------------------------------------------------ reading the scientist's JSON
def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _str(x, cap: int = 2000) -> str:
    return (x if isinstance(x, str) else json.dumps(x, default=str) if x is not None else "")[:cap]


def _confidence(x) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return max(0.0, min(1.0, float(x)))
    if isinstance(x, str):
        try:
            return max(0.0, min(1.0, float(x)))
        except ValueError:
            return None
    return None


def _valid_prediction(pred) -> bool:
    return (isinstance(pred, dict) and isinstance(pred.get("panel_gain"), (int, float))
            and not isinstance(pred.get("panel_gain"), bool)
            and (pred.get("p_accept") is None or (isinstance(pred.get("p_accept"), (int, float))
                                                  and 0 <= pred["p_accept"] <= 1)))


def _apply_knowledge(lab: Lab, d) -> tuple[dict, list[str]]:
    """Hypothesis operations, observations, lessons, beliefs and open items. Returns (local refs new:i -> ids,
    problems). A malformed item is skipped and reported, never fatal."""
    made, problems = {}, []
    if not isinstance(d, dict):
        return made, ["the file is not a JSON object"]

    def items(key):
        v = d.get(key)
        if v is None:
            return []
        if not isinstance(v, list):
            problems.append(f"{key} is not a list")
            return []
        return v

    # Create hypotheses before binding evidence. Local references use the full operation-list index;
    # skipped operations and status changes must not shift indices or acquire aliases.
    for i, op in enumerate(items("hypothesis_ops")):
        if not isinstance(op, dict):
            problems.append(f"hypothesis_ops[{i}] is not an object")
            continue
        kind, h = op.get("op"), None
        fields = {k: _str(op.get(k, "")) for k in ("explains", "predicts", "test", "new_evidence")}
        mech = op.get("mechanism") or op.get("statement")
        mech = _str(mech) if mech else ""
        hid = op.get("id") if isinstance(op.get("id"), str) else None
        if kind == "new" and mech:
            h = lab.add_hypothesis(mech, _str(op.get("rationale", "")), **fields)
        elif kind == "refine" and isinstance(op.get("of"), str) and op["of"] in lab.hypotheses and mech:
            if fields["new_evidence"].strip():
                h = lab.add_hypothesis(mech, _str(op.get("rationale", "")), parent=op["of"], **fields)
            else:                       # narrowing without new evidence is not a refinement: it starts from scratch
                h = lab.add_hypothesis(mech, _str(op.get("rationale", "")), **fields)
                lab.event("refine_without_evidence", of=op["of"], new=h.id)
        elif kind == "refute" and hid in lab.hypotheses:
            lab.set_status(hid, REFUTED, _str(op.get("reason", ""), 400))
        elif kind == "shelve" and hid in lab.hypotheses:
            lab.set_status(hid, SHELVED, _str(op.get("reason", ""), 400))
        elif kind == "revive" and hid in lab.hypotheses:
            lab.set_status(hid, PENDING, _str(op.get("reason", ""), 400))
        else:
            problems.append(f"hypothesis_ops[{i}]: op {kind!r} with missing or unknown fields")
        if h:
            made[f"{kind}:{i}"] = h.id
    for i, o in enumerate(items("observations")):
        if isinstance(o, dict) and o.get("content"):
            v = o.get("verdicts") if isinstance(o.get("verdicts"), dict) else {}
            lab.add_observation(_str(o["content"]), {made.get(str(hid), str(hid)): x for hid, x in v.items()})
        else:
            problems.append(f"observations[{i}] is not an object with content")
    for i, l in enumerate(items("lessons")):
        if isinstance(l, dict) and l.get("text"):
            lab.add_lesson(_str(l.get("kind", "other"), 40), _str(l["text"]),
                           l.get("node") if isinstance(l.get("node"), str) else None)
        else:
            problems.append(f"lessons[{i}] is not an object with text")
    for i, b in enumerate(items("beliefs")):
        if not isinstance(b, dict):
            problems.append(f"beliefs[{i}] is not an object")
            continue
        hid = made.get(str(b.get("id", "")), str(b.get("id", "")))
        conf = _confidence(b.get("confidence"))
        if hid in lab.hypotheses and conf is not None:
            h = lab.hypotheses[hid]
            h.confidence, h.confidence_why = conf, _str(b.get("why", ""), 400)
        else:
            problems.append(f"beliefs[{i}]: unknown hypothesis or confidence not in [0, 1]")
    for i, q in enumerate(items("open_items")):
        if not isinstance(q, dict):
            problems.append(f"open_items[{i}] is not an object")
            continue
        if q.get("op") == "close" and isinstance(q.get("id"), str):
            if not lab.close_open_item(q["id"], _str(q.get("by", ""), 300)):
                problems.append(f"open_items[{i}]: no open item {q['id']}")
        elif q.get("op") == "new" and q.get("text"):
            lab.add_open_item(_str(q.get("kind", "unexplained"), 40), _str(q["text"], 600), "scientist")
        else:
            problems.append(f"open_items[{i}]: op must be 'new' with text or 'close' with id")
    for i, r in enumerate(items("retract_tests")):
        if not (isinstance(r, dict) and isinstance(r.get("id"), str) and r.get("reason")):
            problems.append(f"retract_tests[{i}] needs an id and a reason")
            continue
        try:
            from .falsify import retract_test
            retract_test(lab.root.name, r["id"], _str(r["reason"], 600))
            lab.event("test_retracted", test=r["id"], reason=_str(r["reason"], 300))
        except ValueError as e:
            problems.append(f"retract_tests[{i}]: {e}")
    return made, problems


def _clean_id(x, fallback: str) -> str:
    cid = "".join(ch for ch in str(x or "") if ch.isalnum() or ch in "_-")[:40]
    return cid or fallback


def _pool_add(lab: Lab, draft: dict, made: dict) -> tuple[list[dict], list[str]]:
    """This round's drafted candidates join the pool under their FINAL ids. A re-drafted id replaces the open pool
    entry it names (the old one is marked superseded); an id already used by a candidate that ran gets a round
    suffix. Malformed candidates are refused with a reason."""
    out, problems = [], []
    for typ, key in (("merge", "candidates_merge"), ("extract", "candidates_extract")):
        raw = draft.get(key) if isinstance(draft, dict) else None
        if raw is None:
            continue
        if not isinstance(raw, list):
            problems.append(f"{key} is not a list")
            continue
        for i, c in enumerate(raw):
            if not isinstance(c, dict):
                problems.append(f"{key}[{i}] is not an object")
                continue
            c = dict(c)
            if typ == "merge":
                mv = c.get("move")
                if not isinstance(mv, dict) or mv.get("kind") not in MOVES:
                    problems.append(f"{key}[{i}] ({c.get('id')}): move must be an object with kind in {MOVES}")
                    continue
                mv = dict(mv)
                mv["parts"] = [str(x) for x in mv.get("parts", [])] if isinstance(mv.get("parts"), list) else []
                mv["what"] = _str(mv.get("what", ""), 1500)
                c["move"] = mv
                if not _valid_prediction(c.get("prediction")):
                    problems.append(f"{key}[{i}] ({c.get('id')}): prediction must be an object with a numeric "
                                    "panel_gain (and p_accept in [0, 1] if given)")
                    continue
                c["parent"] = c.get("parent") if isinstance(c.get("parent"), str) else None
                c["dir"] = _clean_id(c.get("dir"), "merge")
            hyp = c.get("hypothesis")
            c["hypothesis"] = made.get(str(hyp), hyp if isinstance(hyp, str) else None)
            drafted = _clean_id(c.get("id"), f"c{len(lab.pool)}")
            cid = drafted
            for old in lab.pool:
                if old.get("id") == cid:
                    if old.get("status") == "pool" and old.get("type") == typ:
                        old.update(id=f"{cid}~r{old.get('round')}", status="superseded",
                                   superseded_by=cid, superseded_round=lab.round)
                    else:
                        cid = f"{drafted}_r{lab.round}"
            if any(x.get("id") == cid for x in lab.pool):
                cid = f"{cid}_{uuid.uuid4().hex[:4]}"
            c.update(id=cid, drafted_id=drafted, type=typ, round=lab.round, status="pool", origin="scientist")
            lab.pool.append(c)
            out.append(c)
    return out, problems


def _rewrite_candidates(path: Path, draft: dict, pooled: list[dict]) -> None:
    """candidates.json, rewritten with the pool ids the harness assigned (SELECT reads it)."""
    by = {"merge": [c for c in pooled if c["type"] == "merge"], "extract": [c for c in pooled if c["type"] == "extract"]}
    d = dict(draft)
    d["candidates_merge"], d["candidates_extract"] = by["merge"], by["extract"]
    d["note"] = "ids are POOL ids assigned by the harness; drafted_id is what the draft wrote"
    try:
        path.write_text(json.dumps(d, indent=1, default=str))
    except OSError:
        pass


def harness_candidates(domain: str, lab: Lab) -> list[dict]:
    """Accepted moves that are not in the champion's lineage are not silently dropped: each enters the pool once as
    a HARNESS-MADE merge candidate (bring its credited parts onto the current champion). It runs only when SELECT
    picks it and gives a forecast."""
    lineage = set(lab.lineage())
    known = {c.get("combines") for c in lab.pool if c.get("origin") == "harness"}
    out = []
    for n in sorted(lab.nodes.values(), key=lambda n: n.t):
        if n.outcome != "accepted" or n.id in lineage or n.id in known:
            continue
        parts = list((n.credit or {}).get("parts") or (n.diff or {}).get("added", []) + (n.diff or {}).get("changed", []))
        c = {"id": f"combine_{n.id}", "drafted_id": f"combine_{n.id}", "type": "merge", "origin": "harness",
             "combines": n.id, "hypothesis": n.hypothesis, "parent": lab.champion, "dir": f"combine_{n.id}",
             "move": {"kind": "add", "parts": parts,
                      "what": (f"bring the parts {parts} accepted in {n.id} (on {n.parent}: {verdict_text(n)[:200]}) "
                               f"onto the champion {lab.champion}: copy them from {machine_of(domain, n.id)}, wire "
                               "them into the champion's stream (junction/connector or a lane) and re-derive the head")},
             "prediction": None, "resolves": [], "round": lab.round, "status": "pool",
             "information": "whether independently accepted knowledge adds to the champion"}
        lab.pool.append(c)
        out.append(c)
    if out:
        lab.event("harness_candidates", added=[c["id"] for c in out])
    return out


def _picks(lab: Lab, agenda: dict) -> tuple[list[dict], list[dict], list[str]]:
    """The agenda's merge and extract picks, resolved against the open pool: unknown, duplicate, wrongly typed or
    ineligible picks are dropped and reported (never silently)."""
    by_id = {c["id"]: c for c in lab.pool if c.get("status") == "pool"}
    drafted = {}
    for c in by_id.values():
        if c.get("round") == lab.round:
            drafted.setdefault(c.get("drafted_id"), c)
    forecasts = agenda.get("forecasts") if isinstance(agenda.get("forecasts"), dict) else {}
    problems = []

    def pick(key, typ, cap):
        raw = agenda.get(key)
        if raw is None:
            return []
        if not isinstance(raw, list):
            problems.append(f"'{key}' is not a list")
            return []
        out, seen = [], set()
        for i in raw:
            if not isinstance(i, str):
                problems.append(f"{key}: {i!r} is not a candidate id")
                continue
            c = by_id.get(i) or drafted.get(i)
            if c is None:
                problems.append(f"{key}: no open pool candidate {i!r}")
                continue
            if c["id"] in seen:
                problems.append(f"{key}: {i!r} picked twice")
                continue
            if c.get("type") != typ:
                problems.append(f"{key}: {i!r} is a {c.get('type')} candidate")
                continue
            why = candidate_problem(lab, c, forecasts)
            if why:
                problems.append(f"{key}: {i!r} cannot run: {why}")
                continue
            if typ == "merge" and not c.get("prediction"):
                c = dict(c, prediction=forecasts[c["id"]], forecast_from_select=True)
            seen.add(c["id"])
            out.append(c)
        if len(out) > cap:
            problems.append(f"{key}: {len(out)} picks, only the first {cap} run")
        return out[:cap]

    return pick("merge", "merge", MAX_EXPERIMENTS), pick("extract", "extract", MAX_EXTRACT), problems


def _fallback_pick(lab: Lab, agendas: list[dict]) -> tuple[dict | None, str]:
    """When two selections chose nothing: the candidate that won the most pairwise comparisons (ties: the higher
    forecast, then the newer), else the merge with the highest forecast, else the newest extract item."""
    runnable = [c for c in lab.pool if c.get("status") == "pool" and candidate_problem(lab, c) is None]
    if not runnable:
        return None, "no runnable candidate"
    ids = {c["id"]: c for c in runnable}
    ids.update({c.get("drafted_id"): c for c in runnable if c.get("round") == lab.round and c.get("drafted_id") not in ids})
    wins: dict[str, int] = {}
    for a in agendas:
        comps = a.get("comparisons") if isinstance(a, dict) else None
        for s in comps if isinstance(comps, list) else []:
            m = re.match(r"\s*`?([A-Za-z0-9_~-]+)`?\s+(?:over|>|beats)\s+`?([A-Za-z0-9_~-]+)", str(s))
            if m and m.group(1) in ids:
                cid = ids[m.group(1)]["id"]
                wins[cid] = wins.get(cid, 0) + 1
    fc = lambda c: (c.get("prediction") or {}).get("panel_gain", -1e9) if isinstance(c.get("prediction"), dict) else -1e9
    if wins:
        best = max((ids[k] if k in ids else next(c for c in runnable if c["id"] == k) for k in wins),
                   key=lambda c: (wins[c["id"]], fc(c), c.get("round", 0)))
        return best, f"won {wins[best['id']]} pairwise comparisons"
    merges = [c for c in runnable if c["type"] == "merge"]
    if merges:
        best = max(merges, key=lambda c: (fc(c), c.get("round", 0)))
        return best, "highest forecast merge (no comparison parsed)"
    best = max((c for c in runnable if c["type"] == "extract"), key=lambda c: c.get("round", 0))
    return best, "newest extract item (no comparison parsed)"


def _select(domain: str, lab: Lab, ctx: str, allow_downloads: bool) -> tuple[dict | None, list, list]:
    p = paths(domain)
    code, _ = _ask(ctx + SELECT_ASK, domain, p["root"] / "scientist.select.log", allow_downloads, DESIGN_TIMEOUT_S)
    agenda = _read_json(p["ws"] / "agenda.json")
    if not isinstance(agenda, dict):
        lab.event("design_failed", stage="select", error="agenda.json missing or not a JSON object", codex_exit=code)
        return None, [], []
    _, bprobs = _apply_knowledge(lab, {"beliefs": agenda.get("beliefs") if isinstance(agenda.get("beliefs"), list) else []})
    _record_rejections(lab, agenda)
    merges, extracts, problems = _picks(lab, agenda)
    if problems or bprobs:
        lab.event("select_invalid", problems=(problems + bprobs)[:30])
    runnable = [c for c in lab.pool if c.get("status") == "pool" and
                (candidate_problem(lab, c) is None or c.get("origin") == "harness")]
    agendas = [agenda]
    if not (merges or extracts) and runnable:
        lab.event("select_empty", attempt=1, pool=len(runnable), value=_str(agenda.get("value"), 500))
        (p["ws"] / "agenda.json").unlink(missing_ok=True)
        code, _ = _ask(ctx + SELECT_ASK + SELECT_RETRY.format(
            n=len(runnable), problems="; ".join(problems)[:1500] or "none", value=_str(agenda.get("value"), 1500)),
            domain, p["root"] / "scientist.select.log", allow_downloads, DESIGN_TIMEOUT_S)
        second = _read_json(p["ws"] / "agenda.json")
        if isinstance(second, dict):
            _apply_knowledge(lab, {"beliefs": second.get("beliefs") if isinstance(second.get("beliefs"), list) else []})
            _record_rejections(lab, second)
            merges, extracts, problems = _picks(lab, second)
            if problems:
                lab.event("select_invalid", problems=problems[:30], attempt=2)
            agendas.append(second)
            agenda = second
        if not (merges or extracts):
            lab.event("select_empty", attempt=2, pool=len(runnable))
            c, how = _fallback_pick(lab, agendas)
            if c is not None:
                (merges if c["type"] == "merge" else extracts).append(c)
                lab.event("select_fallback", candidate=c["id"], type=c["type"], how=how)
            else:
                lab.event("design_failed", stage="select_empty", pool=len(runnable), why=how)
    return agenda, merges, extracts


def _record_rejections(lab: Lab, agenda: dict) -> None:
    by_id = {c["id"]: c for c in lab.pool if c.get("status") == "pool"}
    rej = agenda.get("rejected")
    for r in rej if isinstance(rej, list) else []:
        if isinstance(r, dict) and r.get("id") in by_id:
            by_id[r["id"]]["rejected_why"] = _str(r.get("why", ""), 300)


def _needs_download(lab: Lab, *docs) -> list:
    out = []
    for d in docs:
        nd = d.get("needs_download") if isinstance(d, dict) else None
        if isinstance(nd, list):
            out += [x for x in nd if isinstance(x, dict) and x.get("repo")]
    if out:
        lab.event("needs_download", models=out[:20])
    return out


# ------------------------------------------------------------------ planning and running experiments
def _plan_experiments(domain: str, lab: Lab, merges: list[dict]) -> list[dict]:
    """A node and a workspace folder per selected merge, built on an eligible, intact parent. A candidate is marked
    selected only once its node exists."""
    ws = paths(domain)["ws"]
    planned = []
    for c in merges:
        hid = c.get("hypothesis") if c.get("hypothesis") in lab.hypotheses else None
        want = c.get("parent") or lab.champion
        parent = want if custody.eligible_parent(lab, want) else lab.champion
        fault = custody.verify_artifact(domain, lab, parent)
        if fault and parent != lab.champion:
            parent, fault = lab.champion, custody.verify_artifact(domain, lab, lab.champion)
        if fault:
            lab.event("plan_refused", candidate=c["id"], why=fault)
            continue
        if parent != want:
            lab.event("parent_replaced", candidate=c["id"], wanted=want, used=parent,
                      why=f"{want} is not the champion, an accepted move or the seed"
                      if want in lab.nodes else f"no node {want!r}")
        pred = c["prediction"]
        name = _clean_id(c.get("dir") or c["id"], "exp")
        dst = ws / f"{name}_{len(lab.nodes):03d}"
        try:
            custody.copy_machine(machine_of(domain, parent), dst / "machine", writable=True)
        except (custody.CustodyError, OSError) as e:
            lab.event("plan_refused", candidate=c["id"], why=f"{type(e).__name__}: {e}"[:300])
            continue
        node = lab.add_node(parent, hid, dst.name, pred, digest(pred), dict(c["move"]),
                            origin=c.get("origin", "scientist"))
        for orig in lab.pool:
            if orig.get("id") == c["id"]:
                orig.update(status=f"selected r{lab.round}", node=node.id,
                            **({"prediction": pred} if c.get("forecast_from_select") else {}))
        planned.append({"node": node.id, "dir": dst.name, "parent": parent, "hypothesis": node.hypothesis,
                        "move": node.move, "prediction": pred, "candidate": c["id"]})
    return planned


def _build_prompt(ctx: str, x: dict) -> str:
    return ctx + BUILD_ASK.format(items=(
        f"- folder `{x['dir']}` (node {x['node']}, parent {x['parent']}, hypothesis {x['hypothesis']}): "
        f"move {json.dumps(x['move'])}; locked prediction {json.dumps(x['prediction'])}"))


def _judge_slot(domain: str, lab: Lab, node_id: str, slots: threading.Semaphore, **kw) -> dict:
    with slots:
        if not _disk_ok(domain, lab, f"judging {node_id}"):
            return {"outcome": None, "harness_fault": "disk below its floor: judging deferred",
                    "headline": "judging deferred: disk below its floor"}
        return custody.judge_node(domain, lab, node_id, **kw)


def _build_and_judge(domain: str, lab: Lab, x: dict, ctx: str, allow_downloads: bool, slots: threading.Semaphore,
                     resumed: bool = False, build: bool = True) -> dict:
    """Short loop: a merge is judged as soon as its build ends, while extractions run on. Any failure of the harness
    around a build becomes a 'crashed' verdict with its traceback; a crash gets one DEBUG session."""
    p = paths(domain)
    try:
        if build:
            if not _disk_ok(domain, lab, f"build {x['node']}"):
                return {"outcome": None, "harness_fault": "disk below its floor: build not started",
                        "headline": "build deferred: disk below its floor"}
            s = lab.start_session("build", node=x["node"], dir=x["dir"])
            try:
                _ask(_build_prompt(ctx, x) + (RESUME_NOTE if resumed else ""), domain,
                     p["root"] / f"scientist.build_{x['node']}.log", allow_downloads, BUILD_TIMEOUT_S, p["ws"] / x["dir"])
            finally:
                lab.end_session(s["sid"])
        res = _judge_slot(domain, lab, x["node"], slots)
        if res.get("outcome") == "crashed":                  # one debug session, then judge again
            report = (res.get("traceback") or "").strip() or res.get("headline") or "(no report)"
            s = lab.start_session("debug", node=x["node"], dir=x["dir"])
            try:
                _ask(ctx + DEBUG_ASK.format(dir=x["dir"], node=x["node"], error=report[-3000:]), domain,
                     p["root"] / f"scientist.debug_{x['node']}.log", allow_downloads, BUILD_TIMEOUT_S, p["ws"] / x["dir"])
            finally:
                lab.end_session(s["sid"])
            res = _judge_slot(domain, lab, x["node"], slots)
        return res
    except Exception as e:
        tb = traceback.format_exc()
        lab.event("harness_error", node=x["node"], error=f"{type(e).__name__}: {e}"[:300])
        res = {"outcome": "crashed", "stage": "harness", "headline": f"{type(e).__name__}: {e}"[:300], "traceback": tb}
        try:
            custody.record_verdict(domain, lab, lab.nodes[x["node"]], res)
            custody.write_aggregate(p["results"] / f"{x['node']}.json", res)
        except Exception:
            pass
        return res


def _extract_item(domain: str, lab: Lab, ctx: str, k: int, rnd: int, item: dict, allow_downloads: bool,
                  resumed: bool = False) -> None:
    p = paths(domain)
    folder = p["ws"] / "extract" / f"r{rnd}_{k}"
    if not _disk_ok(domain, lab, f"extract r{rnd}_{k}"):
        return
    folder.mkdir(parents=True, exist_ok=True)
    log = p["root"] / f"scientist.extract_{k}.log"
    start = log.stat().st_size if log.exists() else 0
    s = lab.start_session("extract", k=k, rnd=rnd, item=item, folder=str(folder))
    try:
        _ask(ctx + EXTRACT_ASK.format(k=k, round=rnd, item=json.dumps(item, indent=1, default=str))
             + (RESUME_NOTE if resumed else ""), domain, log, allow_downloads, EXTRACT_TIMEOUT_S, folder)
    finally:
        lab.end_session(s["sid"])
    _scan_session_for_training(domain, lab, log, start, f"extract r{rnd}_{k}")


def _scan_session_for_training(domain: str, lab: Lab, log: Path, start: int, what: str) -> None:
    """Extraction sessions cut parts that later enter machines as borrowed (the judge checks them against their
    donor). The Python they executed is also scanned for training machinery, as a record."""
    from .judge import trained
    try:
        text = ""
        if log.exists():
            with open(log, "rb") as fh:                  # only what this session appended
                fh.seek(start)
                text = fh.read().decode(errors="ignore")
        tmp = paths(domain)["transcripts"]
        tmp.mkdir(parents=True, exist_ok=True)
        f = tmp / f"{what.replace(' ', '_')}.{uuid.uuid4().hex[:6]}.executed.py"
        part = tmp / f".{f.name}.log"
        part.write_text(text)
        code = custody.executed_python(part)
        part.unlink(missing_ok=True)
        if not code.strip():
            return
        f.write_text(code)
        hit = trained([f])
        if hit:
            lab.event("training_in_session", session=what, match=hit[:300])
            with lab.lock:                               # sessions finish in parallel threads
                lab.add_open_item("unexplained", f"the {what} session executed training machinery: {hit[:200]}",
                                  "harness", key=f"training:{what}:{lab.round}")
    except Exception as e:
        lab.event("session_scan_failed", session=what, error=repr(e)[:200])


def _run_sessions(domain: str, lab: Lab, ctx: str, planned: list[dict], extract: list[dict],
                  allow_downloads: bool) -> dict:
    slots = threading.Semaphore(JUDGE_WORKERS)
    rnd = lab.round + 1
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, len(extract) + len(planned))) as ex:
        ext = [ex.submit(_extract_item, domain, lab, ctx, k + 1, rnd, item, allow_downloads)
               for k, item in enumerate(extract)]
        blt = {x["node"]: ex.submit(_build_and_judge, domain, lab, x, ctx, allow_downloads, slots) for x in planned}
        for nid, f in blt.items():
            results[nid] = f.result()
            lab.save()
        for f in ext:
            try:
                f.result()
            except Exception as e:
                lab.event("extract_failed", error=f"{type(e).__name__}: {e}"[:300])
    return results


# ------------------------------------------------------------------ open items the harness can see
def _auto_open_items(domain: str, lab: Lab, dg: dict | None) -> None:
    """Open items the harness can see by itself, each keyed so an item the scientist closed is re-opened only when
    the evidence behind it changes: the champion's diagnosed needs (keyed by champion), and hypotheses whose
    observations pull both ways (keyed by the number of observations bearing on them)."""
    if dg:
        for t, e in (dg.get("tasks") or {}).items():
            gap = str((e or {}).get("gap", "")).lower() if isinstance(e, dict) else ""
            if gap in ("lost", "unused", "needs_information", "absent"):
                best = (e.get("best") or {}).get("score")
                ceil = e.get("ceiling")
                ceil = ceil.get("score") if isinstance(ceil, dict) else ceil
                lab.add_open_item("gap", f"{t}: {gap.upper()} in champion {lab.champion} (head reads "
                                         f"{_num(e.get('head_reads'), '.3f')}, best readout {_num(best, '.3f')}"
                                  + (f", ceiling {_num(ceil, '.3f')}" if ceil is not None else "") + ")",
                                  f"diagnosis of {lab.champion}", key=f"gap:{t}:{gap}:{lab.champion}")
    for h in lab.hypotheses.values():
        if h.status not in (PENDING, TESTED):
            continue
        rel = [o.verdicts[h.id].get("relation") for o in lab.observations.values() if h.id in o.verdicts]
        if "supports" in rel and "refutes" in rel:
            lab.add_open_item("contradiction", f"{h.id}: {rel.count('supports')} observations support and "
                                               f"{rel.count('refutes')} refute '{h.statement[:160]}'",
                              "observations", key=f"contradiction:{h.id}:{len(rel)}")


# ------------------------------------------------------------------ after a round
def _post_round(domain: str, lab: Lab, t_start: float, canary: dict | None) -> None:
    """Checks after every round: did any session read the canary; did held-out inputs or per-row reports land in
    the lab folder; and large arrays of finished rounds are removed."""
    p = paths(domain)
    if canary and canary.get("token"):
        logs = [f for f in p["root"].glob("scientist*.log") if f.stat().st_mtime >= t_start]
        seen = scientist.canary_seen(canary["token"], logs)
        if seen:
            lab.event("canary_read", logs=seen)
            raise SystemExit(f"STOP: a session transcript contains the sealed canary ({seen}): the read denial failed")
    try:
        moved = custody.seal_reports(domain, p["results"]) + custody.seal_reports(domain, p["root"] / "assays")
        if moved:
            lab.event("reports_sealed", moved=moved[:20])
    except Exception as e:
        lab.event("seal_failed", error=repr(e)[:300])
    try:
        fps = custody.heldout_input_hashes(domain)
        scan = custody.scan_for_heldout([p["ws"]], fps["hashes"], since=t_start, budget_s=600)
        for h in scan["hits"]:
            src = Path(h["path"])
            dst = custody.sealed_dir(domain) / "quarantine" / src.relative_to(p["ws"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            lab.add_open_item("unexplained", f"a copy of held-out inputs was found in {src} ({h['matches']} rows) and "
                                             "removed by the harness", "harness", key=f"heldout_copy:{src}")
        if scan["hits"]:
            lab.event("heldout_copies_removed", files=[h["path"] for h in scan["hits"]][:20])
    except Exception as e:
        lab.event("heldout_scan_failed", error=repr(e)[:300])
    try:
        clean_arrays(domain, lab, before=t_start)
    except Exception as e:
        lab.event("cleanup_failed", error=repr(e)[:300])


# ------------------------------------------------------------------ one round
def round_(domain: str, allow_downloads: bool = True, broker: AssayBroker | None = None,
           canary: dict | None = None) -> dict:
    """One round of science; whatever happens inside, it is closed with its own round_end."""
    lab = lab_for(domain)
    if lab.rid:                                   # a round left open by a dead process
        lab.close_round("interrupted")
    info = pinning.pin_info()
    try:
        dirty = pinning.dirty()
    except Exception:
        dirty = []
    lab.open_round(head=harness_head(), pinned=bool(info), harness_root=str(pinning.current_root()),
                   live_dirty=dirty[:20])
    if broker is not None:
        broker.set_lab(lab)
    t_start = time.time()
    status, out = "error", {}
    try:
        out = _round_body(domain, lab, allow_downloads)
        status = out.get("status", "done")
    except SystemExit:
        status = "stopped"
        raise
    except Exception as e:
        status = "round_error"
        out = {"status": status, "error": f"{type(e).__name__}: {e}"[:500]}
        lab.event("round_error", error=out["error"], traceback=traceback.format_exc()[-3000:])
    finally:
        try:
            _post_round(domain, lab, t_start, canary)
        finally:
            lab.close_round(status, minutes=round((time.time() - t_start) / 60, 1))
    return out


def _round_body(domain: str, lab: Lab, allow_downloads: bool) -> dict:
    p = paths(domain)
    used = folder_gb(p["ws"]) if p["ws"].exists() else 0.0
    if used > LAB_QUOTA_GB:
        clean_arrays(domain, lab, before=time.time())
        used = folder_gb(p["ws"])
        if used > LAB_QUOTA_GB:
            lab.event("disk_quota", workspace_gb=round(used, 1), quota_gb=LAB_QUOTA_GB)
            return {"status": "disk_quota"}
    if not _disk_ok(domain, lab, "round"):
        return {"status": "disk_floor"}
    dg = champion_diagnosis(domain, lab)
    ctx = context(domain, lab, allow_downloads)
    if not (p["ws"] / "understanding.md").exists():      # learn the domain once, before the first hypotheses
        _ask(ctx + UNDERSTAND_ASK, domain, p["root"] / "scientist.understand.log", allow_downloads, DESIGN_TIMEOUT_S)
        lab.event("understood", written=(p["ws"] / "understanding.md").exists())
    _auto_open_items(domain, lab, dg)
    harness_candidates(domain, lab)
    lab.save()
    ctx = context(domain, lab, allow_downloads)
    for f in ("candidates.json", "agenda.json"):
        (p["ws"] / f).unlink(missing_ok=True)
    # DRAFT a pool (beliefs, open items, many candidates)
    code, _ = _ask(ctx + HYPOTHESIS_ASK, domain, p["root"] / "scientist.draft.log", allow_downloads, DESIGN_TIMEOUT_S)
    draft = _read_json(p["ws"] / "candidates.json")
    if not isinstance(draft, dict):
        lab.event("design_failed", stage="draft", error="candidates.json missing or not a JSON object", codex_exit=code)
        return {"status": "draft_failed"}
    made, problems = _apply_knowledge(lab, draft)
    drafted, pproblems = _pool_add(lab, draft, made)
    if problems or pproblems:
        lab.event("draft_invalid", problems=(problems + pproblems)[:40])
    _rewrite_candidates(p["ws"] / "candidates.json", draft, drafted)
    needs = _needs_download(lab, draft)
    lab.save()
    lab.event("drafted", candidates=len(drafted), pool=sum(1 for c in lab.pool if c.get("status") == "pool"))
    if not any(c.get("status") == "pool" and (candidate_problem(lab, c) is None or c.get("origin") == "harness")
               for c in lab.pool):
        lab.event("design_failed", stage="draft_empty", error="no runnable candidate in the pool after the draft")
        return {"status": "draft_empty", "needs_download": needs}
    # SELECT in a separate session (falsify, screen cheaply, compare pairwise; at least one experiment)
    ctx = context(domain, lab, allow_downloads)
    agenda, merges, extract = _select(domain, lab, ctx, allow_downloads)
    if agenda is None:
        return {"status": "select_failed"}
    needs += _needs_download(lab, agenda)
    planned = _plan_experiments(domain, lab, merges)
    for c in extract:
        for orig in lab.pool:
            if orig.get("id") == c["id"]:
                orig["status"] = f"selected r{lab.round}"
    lab.event("selected", merge=[c["id"] for c in merges], extract=[c["id"] for c in extract],
              planned=[x["node"] for x in planned],
              comparisons=len(agenda.get("comparisons") or []) if isinstance(agenda.get("comparisons"), list) else 0,
              tests=len(agenda.get("tests_run") or []) if isinstance(agenda.get("tests_run"), list) else 0)
    lab.event("agenda", extract=len(extract), merge=len(planned), value=_str(agenda.get("value"), 500))
    lab.save()
    if not planned and not extract:
        return {"status": "select_empty", "needs_download": needs}
    # EXTRACT and MERGE in parallel; each merge is judged as soon as its build ends
    ctx = context(domain, lab, allow_downloads)            # what SELECT just decided is part of the context
    results = _run_sessions(domain, lab, ctx, planned, extract, allow_downloads)
    from .library import library_cards
    lab.event("extracted", library_size=len(library_cards(domain)))
    for nid, r in results.items():
        if r.get("outcome") is None:
            lab.event("not_judged", node=nid, why=r.get("harness_fault") or r.get("headline"))
    best = custody.settle(domain, lab, results, MILESTONE_EVERY)
    return {"status": "judged" if planned else "extracted", "extract": len(extract),
            "experiments": [x["node"] for x in planned], "promoted": best, "champion": lab.champion,
            "outcomes": {nid: r.get("headline", r.get("outcome")) for nid, r in results.items()},
            "needs_download": needs}


# ------------------------------------------------------------------ resuming after a restart
def resume(domain: str, allow_downloads: bool = True) -> dict:
    """Finish what a restart interrupted, outside round accounting (no round number is used up):
      - a round left open is closed as interrupted;
      - moves the owner lists in rejudge.txt (a harness fault in their verdict) are judged again on their frozen
        machine, against the champion they were planned against; if that verdict accepts and the champion has
        changed since, a second comparison with the current champion decides promotion;
      - sessions in flight are resumed in their folders (builds are then judged), and built moves that were never
        judged are judged."""
    lab = lab_for(domain)
    p = paths(domain)
    if lab.rid:
        lab.close_round("interrupted")
    out = {}
    slots = threading.Semaphore(JUDGE_WORKERS)
    rq = p["root"] / "rejudge.txt"
    rejudge = []
    if rq.exists():
        rejudge = [line.strip() for line in rq.read_text().splitlines() if line.strip() in lab.nodes]
    results = {}
    for nid in rejudge:
        n = lab.nodes[nid]
        lab.event("rejudge", node=nid, why="harness fault in the earlier verdict", of_round=n.round)
        res = _judge_slot(domain, lab, nid, slots, resnapshot=False)
        if res.get("outcome") is None:
            continue
        if res.get("accept") and res.get("against") != lab.champion:
            cur = _judge_slot(domain, lab, nid, slots, resnapshot=False, record=False, against=lab.champion,
                              suffix=f".vs_{lab.champion}")
            n.vs_current = {"against": lab.champion, "accept": bool(cur.get("accept")), "outcome": cur.get("outcome"),
                            "vs_champion": cur.get("vs_champion", {}), "headline": cur.get("headline", "")}
        results[nid] = res
        out[nid] = res.get("headline", res.get("outcome"))
    rq.unlink(missing_ok=True)                       # consumed once every listed move has been judged again
    ctx = context(domain, lab, allow_downloads)
    builds = {}
    for s in list(lab.inflight):
        if s.get("kind") in ("build", "debug") and s.get("node") in lab.nodes and lab.nodes[s["node"]].outcome is None:
            builds[s["node"]] = True
        lab.end_session(s["sid"])
        if s.get("kind") == "extract" and isinstance(s.get("item"), dict):
            lab.event("resume_session", session="extract", folder=s.get("folder"))
            _extract_item(domain, lab, ctx, int(s.get("k", 1)), int(s.get("rnd", lab.round)), s["item"],
                          allow_downloads, resumed=True)
    for n in sorted(lab.nodes.values(), key=lambda n: n.t):
        if n.outcome is not None or n.id == "root" or n.id in results:
            continue
        if not (p["ws"] / str(n.dir) / "machine").exists():
            n.outcome, n.summary = "invalid", "its workspace folder is gone"
            lab.event("interrupted", node=n.id, why="no workspace folder")
            continue
        build = n.id in builds or not (p["ws"] / str(n.dir) / "build.json").exists()
        x = {"node": n.id, "dir": n.dir, "parent": n.parent, "hypothesis": n.hypothesis, "move": n.move,
             "prediction": n.prediction}
        lab.event("resume_session" if build else "resume_judge", session="build", node=n.id, of_round=n.round)
        res = _build_and_judge(domain, lab, x, ctx, allow_downloads, slots, resumed=True, build=build)
        if res.get("outcome") is not None:
            results[n.id] = res
        out[n.id] = res.get("headline", res.get("outcome"))
    if results:
        custody.settle(domain, lab, results, MILESTONE_EVERY)
    lab.save()
    return out


# ------------------------------------------------------------------ the run
def _preflight(domain: str, allow_downloads: bool) -> dict:
    """Before any session: the tool server can be sandboxed, the read denials hold (canary), and readable copies of
    held-out inputs outside ~/.autofm are found and denied to the scientist."""
    from . import sandbox
    if not sandbox.available():
        raise SystemExit("sandbox-exec is unavailable or failed its self-test: the tool server cannot be sandboxed")
    p = paths(domain)
    p["ws"].mkdir(parents=True, exist_ok=True)
    lab = lab_for(domain)
    live = pinning.live_repo()
    roots = [live / "data", live / "tasks" / domain] + [Path(x) for x in
                                                       os.environ.get("AUTOFM_SCAN_ROOTS", "").split(":") if x]
    try:
        fps = custody.heldout_input_hashes(domain)
        scan = custody.scan_for_heldout([r.resolve() for r in roots if r.exists()], fps["hashes"], budget_s=900,
                                        cache=custody.sealed_dir(domain) / "scan_cache.json")
        # the domain's own training files are readable by design: a held-out input that also sits in one of them
        # (benchmarks share inputs across tasks) is part of the benchmark, not a copy the harness can withdraw
        from . import integrity
        own_train = {f.resolve() for f in integrity.train_files(load_task(domain))}
        hits = [Path(h["path"]) for h in scan["hits"] if Path(h["path"]).resolve() not in own_train]
        scientist.EXTRA_DENY[:] = hits
        lab.event("heldout_copies_scan", files=scan["files"], hits=[str(h) for h in hits][:50],
                  not_scannable=fps.get("skipped"), truncated=scan["truncated"])
        if hits:
            print(f"[preflight] {len(hits)} readable files hold held-out inputs; denied to the scientist: "
                  f"{[str(h) for h in hits[:10]]}", flush=True)
    except Exception as e:                         # without the scan, readable copies of held-out rows go unblocked
        lab.event("heldout_copies_scan_failed", error=repr(e)[:300])
        raise SystemExit(f"the pre-run scan for readable copies of held-out rows failed ({e!r}); not starting the run")
    canary = scientist.canary_check(p["ws"], shell_network(allow_downloads))
    lab.event("canary", ok=canary["ok"], checks={k: {kk: vv for kk, vv in v.items() if kk != "detail"}
                                                 for k, v in canary["checks"].items()})
    if not canary["ok"]:
        raise SystemExit(f"the read denial failed its canary test: {json.dumps(canary['checks'])[:1500]}")
    return canary


def run(domain: str, rounds: int, allow_downloads: bool = True, final_milestone: bool = True, pin: bool = True) -> None:
    """`rounds` rounds of the loop, each on a pinned harness copy; a milestone for the final champion at the end."""
    pin = pin and os.environ.get("AUTOFM_NO_PIN") != "1"
    if pin:
        sha = pinning.live_head()
        if not pinning.running_pinned(sha):
            print(f"[harness] running from the pinned copy of {sha[:10]}", flush=True)
            pinning.reexec(pinning.pin(sha), _argv(domain, rounds, allow_downloads, final_milestone))
    canary = _preflight(domain, allow_downloads)
    broker = AssayBroker(domain, lab_for(domain)).start()
    errors = 0
    try:
        done = resume(domain, allow_downloads)
        if done:
            print(f"[resumed] {json.dumps(done, default=str)[:3000]}", flush=True)
        for i in range(rounds):
            if pin and i > 0:
                sha = pinning.live_head()
                if not pinning.running_pinned(sha):
                    print(f"[harness changed] continuing on {sha[:10]} for {rounds - i} more rounds", flush=True)
                    broker.stop()
                    pinning.reexec(pinning.pin(sha), _argv(domain, rounds - i, allow_downloads, final_milestone))
            out = round_(domain, allow_downloads, broker, canary)
            print(f"[round {i + 1}/{rounds}] {json.dumps(out, default=str)[:4000]}", flush=True)
            errors = errors + 1 if out.get("status") == "round_error" else 0
            if errors >= 2:
                raise SystemExit("two rounds in a row failed inside the harness (round_error events): stopping")
        lab = lab_for(domain)
        if final_milestone:
            custody.maybe_milestone(domain, lab, force=True, every=MILESTONE_EVERY)
        ms = milestones(domain)
        if ms:
            print(f"[milestone] {json.dumps({k: (v.get('mean') if isinstance(v, dict) else v) for k, v in ms[-1].items()})}",
                  flush=True)
        try:
            pinning.prune()
        except Exception:
            pass
    finally:
        broker.stop()


def _argv(domain: str, rounds: int, allow_downloads: bool, final_milestone: bool) -> list[str]:
    return (["run", "--domain", domain, "--rounds", str(rounds)] + ([] if allow_downloads else ["--no-downloads"])
            + ([] if final_milestone else ["--no-final-milestone"]))
