"""Harness pinning: every lab round runs on ONE fixed copy of the harness.

Harness changes (an engineer's trial merged, an owner commit) must not land under running sessions: a session's
scripts and tool server would break mid-run when a helper they use changes, and the round could not be attributed to
one harness version. So:

  - at the start of every round the lab reads the live repository's HEAD and makes (once per commit) a pristine copy
    of the tracked files at that commit: `git archive <sha>` unpacked into PIN_ROOT/<sha> (no git metadata is
    changed). Inside the copy, `runs`, `data` and each `tasks/<d>/data` are links to the live folders, so the copy
    reads and writes the same lab records and data while its CODE stays fixed;
  - if the lab process is not already running from that copy, it re-executes itself from it (`os.execve`, same
    pid), with PYTHONPATH and AUTOFM_HARNESS_ROOT pointing at it; every session's shell, its tool server and every
    judge worker then import the pinned copy, and the round records the pinned sha;
  - uncommitted edits in the live tree are NOT in effect until committed (round_start records that the tree was
    dirty, so the owner can see it).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from io import BytesIO
from pathlib import Path

from . import tasks as _tasks

PIN_ROOT = Path(os.environ.get("AUTOFM_PIN_ROOT", Path.home() / ".cache" / "autofm" / "harness"))
MARK = ".autofm_pin.json"


def current_root() -> Path:
    """The harness copy this process runs from."""
    return Path(_tasks.ROOT).resolve()


def pin_info(root: Path | None = None) -> dict | None:
    f = Path(root or current_root()) / MARK
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except ValueError:
        return None


def live_repo() -> Path:
    """The live harness repository (the one engineers merge into and the owner commits to)."""
    env = os.environ.get("AUTOFM_HARNESS_REPO")
    if env:
        return Path(env)
    info = pin_info()
    if info and info.get("repo"):
        return Path(info["repo"])
    return current_root()


def _git(repo: Path, *args, binary: bool = False):
    r = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode().strip()


def live_head(repo: Path | None = None) -> str:
    return _git(repo or live_repo(), "rev-parse", "HEAD")


def dirty(repo: Path | None = None) -> list[str]:
    """Tracked files with uncommitted changes in the live tree (they are not in effect in pinned rounds)."""
    out = _git(repo or live_repo(), "status", "--porcelain", "--untracked-files=no", binary=True).decode()
    return [line[3:] for line in out.splitlines() if line.strip()]


def pin(sha: str, repo: Path | None = None, root: Path | None = None) -> Path:
    """The pinned copy of commit `sha` (made once): the harness code at that commit, plus links to the live runs/,
    data/ and tasks/ folders. Domains belong to each user (onboarding writes them into tasks/), so they are never
    frozen with the code and need not be committed."""
    repo = Path(repo or live_repo()).resolve()
    root = Path(root or PIN_ROOT)
    dst = root / sha[:16]
    if (dst / MARK).exists():
        return dst
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".tmp_{sha[:16]}_{uuid.uuid4().hex[:6]}"
    tmp.mkdir()
    try:
        blob = _git(repo, "archive", "--format=tar", sha, binary=True)
        with tarfile.open(fileobj=BytesIO(blob)) as tf:
            tf.extractall(tmp, filter="data")
        links = {"runs": repo / "runs", "data": repo / "data", "tasks": repo / "tasks"}
        for target in links.values():
            target.mkdir(exist_ok=True)              # a fresh clone has none yet; the lab's state must live here
        shutil.rmtree(tmp / "tasks", ignore_errors=True)   # the live domains, not a commit's copy of them
        for rel, target in links.items():
            if not (tmp / rel).exists():
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp / rel).symlink_to(target.resolve(), target_is_directory=True)
        (tmp / MARK).write_text(json.dumps({"sha": sha, "repo": str(repo), "t": time.time()}))
        try:
            os.rename(tmp, dst)
        except OSError:                   # another process pinned the same commit first
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return dst


def running_pinned(sha: str) -> bool:
    info = pin_info()
    return bool(info and info.get("sha") == sha)


def reexec(dst: Path, argv: list[str]) -> None:
    """Replace this process with `python -B -m autofm <argv>` running from the pinned copy `dst`."""
    env = {**os.environ, "PYTHONPATH": str(dst), "AUTOFM_HARNESS_ROOT": str(dst),
           "AUTOFM_HARNESS_REPO": str(live_repo())}
    sys.stdout.flush()
    sys.stderr.flush()
    os.chdir(dst)
    os.execve(sys.executable, [sys.executable, "-B", "-m", "autofm", *argv], env)


def prune(keep: int = 8, root: Path | None = None) -> list[str]:
    """Remove all but the newest `keep` pinned copies (never the one this process runs from)."""
    root = Path(root or PIN_ROOT)
    if not root.exists():
        return []
    cur = current_root()
    pins = sorted((p for p in root.iterdir() if (p / MARK).exists()), key=lambda p: (p / MARK).stat().st_mtime)
    out = []
    for p in pins[:-keep] if keep else pins:
        if p.resolve() != cur:
            shutil.rmtree(p, ignore_errors=True)
            out.append(p.name)
    return out
