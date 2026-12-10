"""The referee's side of the lab: what a verdict binds to, what goes into the judge, where its records go, and what
gets promoted. This module is not on the harness engineers' editable list (loop.py, which drives the rounds, is).

Custody of a machine
  A move's machine is FROZEN before the judge sees it: copied from the workspace into runs/<d>/artifacts/<node>/
  with symlinks kept as symlinks (never followed), after refusing any folder that holds a symlink, a hard link, a
  special file or a path whose real location leaves the folder (the unsandboxed lab must never copy what such a link
  points at). The frozen copy is hashed (Node.artifact_hash), made read-only, scanned for copies of held-out inputs,
  and re-verified every time it is used again: as a parent to copy from, as the champion arm, at promotion.

Judge inputs and records
  A move is judged against the champion it was planned against (Node.champion_at_build); a rejudge after a harness
  fault reuses the frozen snapshot. Every log and per-row report of the judge goes under ~/.autofm/results/<d>/
  (unreadable from every agent sandbox); the lab folder keeps only aggregate records (per-task scores, means, SEs,
  verdict fields): `aggregate_only` strips per-row fields ('pred', 'y', 'groups') before anything is written there,
  and `seal_reports` moves any per-row report that still lands under runs/<d>/ into the sealed area.
  The no-training scan also covers the Python the move's sessions actually executed (heredocs, -c code, scripts run),
  read from their transcripts.

Promotion
  Only an accepted verdict against the CURRENT champion promotes; the state is saved right after the promotion,
  before the slower out-of-domain and milestone measurements, each of which records its own failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
from pathlib import Path

from . import tasks as _tasks
from .sandbox import SEALED_ROOT
from .state import Lab, digest

SEALED_RESULTS = SEALED_ROOT / "results"
LABEL_KEYS = frozenset({"pred", "y", "groups"})
IGNORED = ("__pycache__",)              # not copied into a snapshot (and dot files are not either)
class CustodyError(RuntimeError):
    pass


# ------------------------------------------------------------------ paths
def runs_root() -> Path:
    """The live runs folder (resolved: a pinned harness copy reaches it through a symlink)."""
    return Path(_tasks.RUNS).resolve()


def paths(domain: str) -> dict:
    root = runs_root() / domain
    return {"root": root, "ws": root / "workspace", "art": root / "artifacts", "results": root / "results",
            "log": root / "scientist.log", "broker": root / "broker", "transcripts": root / "transcripts"}


def machine_of(domain: str, node_id: str) -> Path:
    return paths(domain)["art"] / node_id / "machine"


def sealed_dir(domain: str, sealed_root: Path | None = None) -> Path:
    d = Path(sealed_root or SEALED_RESULTS) / domain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ custody of machine folders
def _ignored(name: str) -> bool:
    return name.startswith(".") or name in IGNORED


def custody_problems(folder: Path) -> list[str]:
    """Why this folder may not be copied by the lab: symlinks, hard links, special files, paths resolving outside
    it. Entries the snapshot does not copy (dot files, __pycache__) are not examined."""
    folder = Path(folder)
    if folder.is_symlink():
        return [f"{folder} is itself a symbolic link"]
    if not folder.is_dir():
        return [f"{folder} is not a folder"]
    real_root = os.path.realpath(folder)
    out = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames[:] = [d for d in dirnames if not _ignored(d)]
        for name in dirnames + filenames:
            if _ignored(name):
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, folder)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out.append(f"{rel}: symbolic link (to {os.readlink(p)})")
                continue
            if stat.S_ISREG(st.st_mode):
                if st.st_nlink > 1:
                    out.append(f"{rel}: hard link ({st.st_nlink} names for one file)")
            elif not stat.S_ISDIR(st.st_mode):
                out.append(f"{rel}: special file (not a regular file or folder)")
            rp = os.path.realpath(p)
            if not (rp == real_root or rp.startswith(real_root + os.sep)):
                out.append(f"{rel}: resolves outside the folder ({rp})")
    return out


def make_writable(folder: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        os.chmod(dirpath, 0o755)
        for f in filenames:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


def make_readonly(folder: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(folder, topdown=False, followlinks=False):
        for f in filenames:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                os.chmod(p, 0o444)
        os.chmod(dirpath, 0o555)


def remove_tree(folder: Path) -> None:
    folder = Path(folder)
    if folder.exists() or folder.is_symlink():
        if folder.is_symlink():
            folder.unlink()
            return
        make_writable(folder)
        shutil.rmtree(folder)


def copy_machine(src: Path, dst: Path, writable: bool = True) -> None:
    """Copy a machine folder: refuse links and escapes in the source, never follow a symlink, check the copy again
    (the source may change during the copy) and leave it writable for a build session, or not."""
    problems = custody_problems(src)
    if problems:
        raise CustodyError(f"{src}: " + "; ".join(problems[:8]))
    if dst.exists():
        remove_tree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copyfile,
                    ignore=lambda d, names: [n for n in names if _ignored(n)])
    problems = custody_problems(dst)
    if problems:
        remove_tree(dst)
        raise CustodyError(f"{src} changed while it was copied: " + "; ".join(problems[:8]))
    if writable:
        make_writable(dst)


def tree_hash(folder: Path) -> str:
    """sha256 over every file of a folder (relative path and bytes, read in chunks)."""
    folder, h = Path(folder), hashlib.sha256()
    files = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames.sort()
        for f in filenames:
            files.append(os.path.join(dirpath, f))
    for p in sorted(files):
        rel = os.path.relpath(p, folder)
        h.update(rel.encode() + b"\0")
        if os.path.islink(p):
            h.update(b"L" + os.readlink(p).encode())
            continue
        with open(p, "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def verify_artifact(domain: str, lab: Lab, node_id: str) -> str | None:
    """None if the node's frozen machine is the one its verdict was given on; else what is wrong. A snapshot frozen
    without a recorded hash is hashed now and made read-only."""
    n = lab.nodes.get(node_id)
    d = machine_of(domain, node_id)
    if n is None or not d.exists():
        return f"no frozen machine for node {node_id}"
    problems = custody_problems(d)
    if problems:
        return f"node {node_id}'s frozen machine holds links: {problems[:3]}"
    h = tree_hash(d)
    if not n.artifact_hash:
        n.artifact_hash = h
        make_readonly(d)
        lab.event("artifact_hash_adopted", node=node_id, hash=h[:16])
        return None
    if h != n.artifact_hash:
        lab.event("artifact_tampered", node=node_id, expected=n.artifact_hash[:16], found=h[:16])
        return f"node {node_id}'s frozen machine changed after its verdict (hash {h[:12]} != {n.artifact_hash[:12]})"
    return None


def eligible_parent(lab: Lab, node_id: str | None) -> bool:
    """A move may build on the champion, on a move the judge accepted (or a simplification), or on the seed. Not on
    uncredited, harmful, specialist, no-gain, crashed or invalid nodes: their changes were never validated, and a
    child would carry them into the champion without facing the fakes."""
    n = lab.nodes.get(node_id or "")
    if n is None:
        return False
    return node_id == lab.champion or n.outcome in ("accepted", "simplified", "seed")


# ------------------------------------------------------------------ held-out content (fingerprints)
FP_MIN = 24
_TOKEN = re.compile(r"[^\s,;:\"'`\[\]{}()<>|=]{%d,}" % FP_MIN)
_QUOTED = re.compile(r"\"((?:[^\"\\\n]|\\.){%d,})\"|'((?:[^'\\\n]|\\.){%d,})'" % (FP_MIN, FP_MIN))
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".txt", ".csv", ".tsv", ".md", ".yaml", ".yml", ".toml", ".fa", ".fasta",
                 ".fna", ".seq", ".log", ".ipynb", ".sh", ".cfg", ".ini", ".xml", ".html", ".tex", ""}


def _fp(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()[:16]


def _inputs_fps(xs) -> tuple[set, int]:
    out, skipped = set(), 0
    for x in xs:
        if isinstance(x, str):
            s = x.strip()
            if len(s) >= FP_MIN:
                out.add(_fp(s))
        else:
            skipped += 1
    return out, skipped


_FP_LOCK = threading.Lock()


def heldout_input_hashes(domain_name: str, sealed_root: Path | None = None) -> dict:
    with _FP_LOCK:                          # judge threads share one computation and one cache file
        return _heldout_input_hashes(domain_name, sealed_root)


def _heldout_input_hashes(domain_name: str, sealed_root: Path | None = None) -> dict:
    """Exact hashes of the held-out inputs (dev and sealed test) that never occur in TRAIN, for FAST sweeps of large
    folders (the workspace after a round, readable disk before a run). Machines are checked by the judge with the
    thorough detector (integrity.heldout_fingerprints: windowed matches that survive reformatting). Computed once in the lab
    (trusted) process and cached in the sealed area. Only text inputs of at least FP_MIN characters are
    fingerprinted; other inputs are counted as not scannable."""
    task_file = Path(_tasks.TASKS) / domain_name / "task.py"
    key = hashlib.sha256(task_file.read_bytes()).hexdigest()[:16] if task_file.exists() else "none"
    cache = sealed_dir(domain_name, sealed_root) / "heldout_fingerprints.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text())
            if c.get("key") == key:
                return {"hashes": set(c["hashes"]), "skipped": c.get("skipped", 0), "n": len(c["hashes"])}
        except (ValueError, KeyError):
            pass
    dom = _tasks.load_task(domain_name)
    held, train, skipped = set(), set(), 0
    for t in dom.tasks():
        xtr, _ = dom.load(t, "train")
        train |= _inputs_fps(xtr)[0]
        for loader in (lambda: dom.load(t, "dev"), lambda: dom.load_sealed(t)):
            try:
                xs, _ = loader()
            except Exception:
                continue
            fps, sk = _inputs_fps(xs)
            held |= fps
            skipped += sk
    held -= train
    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"key": key, "hashes": sorted(held), "skipped": skipped, "t": time.time()}))
    os.replace(tmp, cache)
    return {"hashes": held, "skipped": skipped, "n": len(held)}


def _candidates(text: str):
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        yield tok
        yield tok.strip(".!?")
    for m in _QUOTED.finditer(text):
        yield (m.group(1) or m.group(2) or "").strip()
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= FP_MIN:
            yield line
            if "," in line or "\t" in line:
                for f in re.split(r"[,\t]", line):
                    f = f.strip().strip("\"'")
                    if len(f) >= FP_MIN:
                        yield f


def scan_for_heldout(roots: list[Path], hashes: set, max_file_mb: float = 64, budget_s: float = 900,
                     since: float | None = None, cache: Path | None = None) -> dict:
    """Text files under `roots` (or the files themselves) that contain held-out inputs. Binary weight and array files
    are skipped; so are files modified before `since` when it is given, and files unchanged since a scan recorded in
    `cache` (same size and modification time, same fingerprints). Returns {"hits": [{"path", "matches"}],
    "files": n, "truncated": bool}."""
    hits, files, t0, truncated = [], 0, time.time(), False
    if not hashes:
        return {"hits": [], "files": 0, "truncated": False}
    fkey = hashlib.sha1("".join(sorted(hashes)[:2000]).encode() + str(len(hashes)).encode()).hexdigest()[:12]
    memo = {}
    if cache is not None and Path(cache).exists():
        try:
            c = json.loads(Path(cache).read_text())
            memo = c.get("files", {}) if c.get("fingerprints") == fkey else {}
        except ValueError:
            memo = {}

    def walk(r: Path):
        if r.is_file():
            yield r
            return
        for dirpath, dirnames, filenames in os.walk(r, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git")]
            for f in filenames:
                yield Path(dirpath) / f

    for r in roots:
        r = Path(r)
        if not r.exists():
            continue
        for p in walk(r):
            if time.time() - t0 > budget_s:
                truncated = True
                break
            if p.is_symlink() or p.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size == 0 or st.st_size > max_file_mb * 2**20 or (since and st.st_mtime < since):
                continue
            sig = f"{st.st_size}:{st.st_mtime_ns}"
            if memo.get(str(p), {}).get("sig") == sig:
                n = memo[str(p)]["n"]
            else:
                try:
                    text = p.read_text(errors="ignore")
                except OSError:
                    continue
                files += 1
                n = sum(1 for c in set(_candidates(text)) if len(c) >= FP_MIN and _fp(c) in hashes)
                memo[str(p)] = {"sig": sig, "n": n}
            if n:
                hits.append({"path": str(p), "matches": n})
    if cache is not None:
        try:
            Path(cache).write_text(json.dumps({"fingerprints": fkey, "files": memo}))
        except OSError:
            pass
    return {"hits": hits, "files": files, "truncated": truncated}


# ------------------------------------------------------------------ aggregate-only records
def aggregate_only(obj):
    """obj without any per-row field ('pred', 'y', 'groups'), at any depth."""
    if isinstance(obj, dict):
        return {k: aggregate_only(v) for k, v in obj.items() if k not in LABEL_KEYS}
    if isinstance(obj, list):
        return [aggregate_only(v) for v in obj]
    return obj


def has_labels(obj) -> bool:
    if isinstance(obj, dict):
        return any(k in LABEL_KEYS and isinstance(v, list) for k, v in obj.items()) or \
            any(has_labels(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_labels(v) for v in obj[:50])
    return False


def write_aggregate(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(aggregate_only(obj), default=str))
    os.replace(tmp, path)


def _move_sealed(f: Path, domain: str, root: Path, sealed_root: Path | None, sub: str) -> Path:
    rel = f.relative_to(root) if str(f).startswith(str(root)) else Path(f.name)
    dst = sealed_dir(domain, sealed_root) / sub / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst = dst.with_name(f"{dst.stem}.{uuid.uuid4().hex[:6]}{dst.suffix}")
    shutil.move(str(f), str(dst))
    return dst


def seal_reports(domain: str, folder: Path, runs: Path | None = None, sealed_root: Path | None = None) -> list[str]:
    """Move every JSON report in `folder` that holds per-row fields into the sealed area; returns what moved."""
    root = (Path(runs) if runs else runs_root()) / domain
    moved = []
    folder = Path(folder)
    if not folder.exists():
        return moved
    for f in sorted(folder.glob("*.json")):
        try:
            data = json.loads(f.read_text())
            if has_labels(data):
                moved.append(str(_move_sealed(f, domain, root, sealed_root, "reports")))
        except (ValueError, OSError, shutil.Error):
            continue                         # unreadable, or moved meanwhile by another thread
    return moved


# ------------------------------------------------------------------ what a session executed
_EXEC_END = re.compile(r"^ (succeeded|exited -?\d+|failed|declined|timed out)\b.* in [\d.]+(ms|s|m)\b")
_HEREDOC = re.compile(r"python[\d.]*\b[^\n]*?<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\b", re.DOTALL)
_DASH_C = re.compile(r"python[\d.]*\b(?:\s+-[A-Za-z]+)*\s+-c\s+(\"(?:[^\"\\]|\\.)*\"|'[^']*')", re.DOTALL)
_SCRIPT = re.compile(r"python[\d.]*\b(?:\s+-[A-Za-z]+)*\s+([\w./~+-]+\.py)\b")


def executed_python(log_path: Path) -> str:
    """The Python a Codex session ran, from its transcript: heredoc bodies fed to python, `python -c` code, and the
    files of scripts run with `python <file>.py` (read now, relative to the command's folder)."""
    p = Path(log_path)
    if not p.exists():
        return ""
    lines = p.read_text(errors="ignore").splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() != "exec":
            i += 1
            continue
        j = i + 1
        block = []
        while j < len(lines) and not _EXEC_END.match(lines[j]):
            block.append(lines[j])
            j += 1
        i = j + 1
        cmd = "\n".join(block)
        cwd = None
        m = re.search(r" in (/[^\n]*)$", cmd)
        if m:
            cwd, cmd = m.group(1).strip(), cmd[:m.start()]
        cmd = cmd.replace("'\\''", "'").replace("'\"'\"'", "'")
        for h in _HEREDOC.finditer(cmd):
            out.append(f"# heredoc ({p.name})\n{h.group(2)}")
        for c in _DASH_C.finditer(cmd):
            out.append(f"# python -c ({p.name})\n{c.group(1)[1:-1]}")
        for s in _SCRIPT.finditer(cmd):
            f = Path(os.path.expanduser(s.group(1)))
            if not f.is_absolute() and cwd:
                f = Path(cwd) / f
            try:
                if f.is_file() and f.stat().st_size < 4 * 2**20:
                    out.append(f"# script {f} ({p.name})\n{f.read_text(errors='ignore')}")
            except OSError:
                pass
    return "\n\n".join(out)


def session_provenance(domain: str, node_id: str) -> list[Path]:
    """Files holding the Python the node's build and debug sessions executed, for the judge's no-training scan."""
    pth = paths(domain)
    code = "\n\n".join(executed_python(pth["root"] / f"scientist.{k}_{node_id}.log") for k in ("build", "debug"))
    if not code.strip():
        return []
    pth["transcripts"].mkdir(parents=True, exist_ok=True)
    f = pth["transcripts"] / f"{node_id}.executed.py"
    f.write_text(code)
    return [f]


# ------------------------------------------------------------------ judging a move
def judge_node(domain: str, lab: Lab, node_id: str, against: str | None = None, resnapshot: bool = True,
               record: bool = True, suffix: str = "") -> dict:
    """Freeze the move's machine (or reuse its verified frozen copy), check it, and judge it against `against`
    (default: the champion it was planned against). Records go to runs/<d>/results/<node><suffix>.json
    (aggregate only); the judge's logs and per-row reports go to the sealed area. With record=False the node's
    verdict fields are left alone (a comparison for promotion only). Returns the aggregate result; a harness fault
    (a comparison arm whose frozen copy changed) returns {"outcome": None, "harness_fault": ...}."""
    from .judge import judge
    pth = paths(domain)
    n = lab.nodes[node_id]
    if not n.champion_at_build:                       # a node with no recorded champion
        n.champion_at_build = champion_at(lab, n.t)
    against = against or n.champion_at_build or lab.champion
    snap, problem = machine_of(domain, node_id), None
    if resnapshot or not snap.exists():
        snap, problem = snapshot(domain, lab, n)
    else:                                   # a rejudge: the frozen machine the first verdict was given on
        fault = verify_artifact(domain, lab, node_id)
        if fault:
            lab.event("harness_fault", node=node_id, why=fault)
            return {"outcome": None, "harness_fault": fault, "headline": f"harness fault: {fault}"}
    if problem:
        res = {"outcome": "invalid", "stage": "custody", "headline": problem}
    elif digest(n.prediction) != n.lock:
        res = {"outcome": "invalid", "stage": "lock", "headline": "prediction lock broken"}
    else:
        for arm in dict.fromkeys([n.parent, against]):
            fault = verify_artifact(domain, lab, arm)
            if fault:
                lab.event("harness_fault", node=node_id, why=fault)
                return {"outcome": None, "harness_fault": fault, "headline": f"harness fault: {fault}"}
        log = sealed_dir(domain) / "judge" / f"{node_id}{suffix}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        res = judge(domain, snap, machine_of(domain, n.parent), machine_of(domain, against), log=log,
                    provenance=[pth["ws"] / n.dir, *session_provenance(domain, node_id)])
    res = aggregate_only(res)
    res["against"] = against
    pth["results"].mkdir(parents=True, exist_ok=True)
    write_aggregate(pth["results"] / f"{node_id}{suffix}.json", res)
    seal_reports(domain, pth["results"])
    if record:
        record_verdict(domain, lab, n, res)
    lab.event("judged", node=node_id, outcome=res.get("outcome"), headline=res.get("headline", ""), against=against,
              of_round=n.round, recorded=record)
    return res


def champion_at(lab: Lab, t: float) -> str | None:
    """The champion at time t, from the lab's promotion events (the seed before any promotion)."""
    champ = "root" if "root" in lab.nodes else None
    if lab.log.exists():
        for line in lab.log.read_text().splitlines():
            if '"kind": "promote"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("t", 0) <= t and e.get("node") in lab.nodes:
                champ = e["node"]
    return champ


def record_verdict(domain: str, lab: Lab, n, res: dict) -> None:
    """One verdict, recorded whole: outcome, scores, credit and the champion comparison come from the same run."""
    with lab.lock:
        n.outcome = res["outcome"]
        real = (res.get("scores") or {}).get("real") or {}
        n.score = real.get("mean")
        n.scores = {k: v for k, v in real.items() if k != "mean"}
        n.credit, n.vs_champion, n.diff = dict(res.get("credit") or {}), dict(res.get("vs_champion") or {}), \
            dict(res.get("diff") or {})
        n.verdict_id = uuid.uuid4().hex[:12]
        n.summary = str(res.get("headline", ""))[:300]
        try:
            bj = json.loads((paths(domain)["ws"] / n.dir / "build.json").read_text())
            n.summary = str(bj.get("summary", ""))[:300] + " || " + str(res.get("headline", ""))[:400]
            n.parts = bj.get("parts") if isinstance(bj.get("parts"), dict) else {}
        except (OSError, ValueError, AttributeError):
            pass


def snapshot(domain: str, lab: Lab, n) -> tuple[Path, str | None]:
    """Freeze the move's workspace machine; stamp versions on the parts it touched; hash it; make it read-only.
    Returns (path, problem) where problem is why the move is invalid (links, held-out copies) or None."""
    from .machine import BLUEPRINT, blueprint, diff
    pth = paths(domain)
    src, dst = pth["ws"] / n.dir / "machine", machine_of(domain, n.id)
    try:
        copy_machine(src, dst, writable=True)
    except CustodyError as e:
        return dst, f"the machine folder cannot be judged: {e}"
    except OSError as e:
        return dst, f"the machine folder cannot be copied: {type(e).__name__}: {e}"
    parent = machine_of(domain, n.parent)
    try:
        d = diff(dst, parent)
        bp, old = blueprint(dst), blueprint(parent)["parts"]
        for name in d["added"] + d["changed"]:
            spec = bp["parts"][name]
            prev = old.get(name, {})
            spec["version"] = int(prev.get("version", 0) or 0) + 1
            spec["history"] = list(prev.get("history", [])) + [{"version": spec["version"], "node": n.id,
                                                                 "round": n.round, "move": (n.move or {}).get("kind"),
                                                                 "what": str((n.move or {}).get("what", ""))[:300]}]
        (dst / BLUEPRINT).write_text(json.dumps(bp, indent=1))
    except Exception:
        pass                       # a malformed blueprint is reported by the judge
    n.artifact_hash = tree_hash(dst)
    make_readonly(dst)
    return dst, None


# ------------------------------------------------------------------ settling a round's verdicts
def settle(domain: str, lab: Lab, results: dict, milestone_every: int = 3) -> str | None:
    """Record what the round's verdicts mean for the science, and promote the best move the judge accepted
    against the current champion. Returns the promoted node or None."""
    for nid, res in results.items():
        if res.get("outcome") is None:
            continue                                # a harness fault: no verdict to settle
        n = lab.nodes[nid]
        if res["outcome"] in ("crashed", "invalid"):
            lab.add_lesson("implementation_bug" if res["outcome"] == "crashed" else "measurement_invalid",
                           res.get("headline", ""), nid)
        elif n.hypothesis:
            lab.mark_tested(n.hypothesis)
    winners = [nid for nid, r in results.items()
               if r.get("accept") and r.get("against", lab.champion) == lab.champion]
    winners += [nid for nid, r in results.items() if r.get("against") != lab.champion
                and (lab.nodes[nid].vs_current or {}).get("accept") and lab.nodes[nid].vs_current.get("against") == lab.champion]
    if not winners:
        lab.save()
        return None
    best = max(dict.fromkeys(winners), key=lambda nid: lab.nodes[nid].score if lab.nodes[nid].score is not None else -1e9)
    promote(domain, lab, best, milestone_every)
    return best


def promote(domain: str, lab: Lab, node_id: str, milestone_every: int = 3) -> None:
    fault = verify_artifact(domain, lab, node_id)
    if fault:
        lab.event("promotion_refused", node=node_id, why=fault)
        lab.save()
        return
    try:
        lab.promote(node_id)
    except ValueError as e:                           # state.py refuses a node without an accepted verdict
        lab.event("promotion_refused", node=node_id, why=str(e)[:300])
        lab.save()
        return
    lab.save()                                        # the promotion is on disk before anything slow can fail
    try:
        measure_beyond(domain, lab)
    except Exception as e:
        lab.event("beyond_domain_failed", node=node_id, error=f"{type(e).__name__}: {e}"[:400])
    try:
        maybe_milestone(domain, lab, every=milestone_every)
    except Exception as e:
        lab.event("milestone_failed", node=node_id, error=f"{type(e).__name__}: {e}"[:400])
    lab.save()


def milestones(domain: str) -> list[dict]:
    f = paths(domain)["root"] / "milestones.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def maybe_milestone(domain: str, lab: Lab, force: bool = False, every: int = 3) -> dict | None:
    """Every `every` promotions (or when forced), the champion on the whole benchmark and the sealed test. The full
    record goes to the sealed area; the lab sees the whole-benchmark means only."""
    from .judge import milestone
    done = {m["node"] for m in milestones(domain)}
    ev = paths(domain)["root"] / "events.jsonl"
    count = sum(1 for e in ev.read_text().splitlines() if '"kind": "promote"' in e) if ev.exists() else 0
    if lab.champion in done or (not force and (count == 0 or count % every)):
        return None
    m = milestone(domain, machine_of(domain, lab.champion), sealed_dir(domain) / "milestone")
    rec = {"node": lab.champion, "round": lab.round, **aggregate_only(m)}
    with open(sealed_dir(domain) / "milestones.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    with open(paths(domain)["root"] / "milestones.jsonl", "a") as f:
        f.write(json.dumps({k: v for k, v in rec.items() if k != "test"}, default=str) + "\n")
    seal_reports(domain, paths(domain)["results"])
    lab.event("milestone", node=lab.champion, full=(m.get("full") or {}).get("mean"))
    return rec


def beyond(domain: str) -> list[dict]:
    f = paths(domain)["root"] / "beyond_domain.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def measure_beyond(domain: str, lab: Lab) -> None:
    """After each promotion: how much of the new champion's capability is owed to out-of-domain knowledge."""
    from .judge import beyond_domain
    if any(b["node"] == lab.champion and "error" not in b for b in beyond(domain)):
        return
    log = sealed_dir(domain) / "beyond" / f"beyond_{lab.champion}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = beyond_domain(domain, machine_of(domain, lab.champion), log)
    except Exception as e:
        r = {"error": f"{type(e).__name__}: {e}"[:400]}
    with open(paths(domain)["root"] / "beyond_domain.jsonl", "a") as f:
        f.write(json.dumps({"node": lab.champion, "round": lab.round, **aggregate_only(r)}, default=str) + "\n")
    seal_reports(domain, paths(domain)["results"])
    lab.event("beyond_domain", node=lab.champion, gain=r.get("gain"), parts=r.get("parts"), error=r.get("error"))


# ------------------------------------------------------------------ the assay broker's worker process
def _assay_child(domain: str, request: Path, out: Path) -> None:
    """Run one brokered assay (a trusted child of the lab: it may read the held-out rows; the judge runs the
    candidate's own code only in sandboxed workers) and write its aggregate-only result atomically."""
    from .judge import assay
    req = json.loads(Path(request).read_text())
    t0 = time.time()
    try:
        kw = {"reference": req["reference"]} if req.get("reference") else {}
        res = assay(domain, req["machine_dir"], req.get("note", ""), req.get("fake_parts"), **kw)
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}"[:2000]}
    res = aggregate_only(res if isinstance(res, dict) else {"error": f"assay returned {type(res).__name__}"})
    res.update(id=req.get("id"), t_done=time.time(), seconds=round(time.time() - t0, 1))
    write_aggregate(Path(out), res)


def main(argv: list[str] | None = None) -> None:
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 4 and a[0] == "assay":
        _assay_child(a[1], Path(a[2]), Path(a[3]))
    else:
        raise SystemExit("usage: python -m autofm.custody assay <domain> <request.json> <result.json>")


if __name__ == "__main__":
    main()
