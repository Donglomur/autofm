"""PATHS: the one gate for every path a scientist's tool takes, and the guards for processes that run its code.

confine(path, mode="read" | "write", extra_allowed=()) -> Path
    Resolves symlinks (realpath) and returns the resolved absolute path, or raises PermissionError.
    - ALWAYS refuses anything under ~/.autofm (the sealed area: held-out rows, test splits, results),
      however the path is spelled (symlinks, "..", hard links are checked by confine_tree).
    - write: only inside $AUTOFM_WS (the session's workspace) or extra_allowed. An existing file with more than one
      hard link is refused (writing through it would change a file somewhere else).
    - read: inside $AUTOFM_WS, the model caches (Hugging Face, torch hub), the repo's code (autofm/, tasks/<d>/*.py,
      tasks/<d>/seed/), TRAIN files of tasks/<d>/data and data/<d> (file names with a "train" token and no
      dev/test/validation/held-out token), or extra_allowed.
    Relative paths resolve against $AUTOFM_WS (else the current directory).
confine_tree(path, mode, extra_allowed, allow_symlinks=True) -> Path
    confine() plus every entry under a directory: no symlink whose target leaves the allowed places (or no symlink
    at all), no hard-linked file outside the model caches. Used where a tool copies or executes a whole folder.
sealed_reads_denied()
    A context manager: while it is active in a thread, opening any file under ~/.autofm from Python raises
    PermissionError (an audit hook; defense in depth under the OS sandbox, e.g. for an adapter's train loader).
guard(write_allow, deny_spawn=True)
    For a child process that runs scientist code (machine parts, recipes, property files): from then on the process
    may not open files under ~/.autofm, may write only under write_allow, the model caches and the system temp
    folders, and (deny_spawn) may not start other programs. Python audit hooks cannot be removed, so this is for
    dedicated child processes only. It complements, never replaces, the OS sandbox the tool server runs in.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from .sandbox import SEALED_ROOT as AUTOFM_HOME  # noqa: E402  (the one definition)
SEALED_ROOT = AUTOFM_HOME

_DENY_TOKENS = {"dev", "test", "tests", "val", "valid", "validation", "heldout", "held", "holdout", "sealed", "eval"}
_TRAIN_TOKENS = {"train", "training"}


def _real(p) -> Path:
    return Path(os.path.realpath(os.fsdecode(p)))


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def sealed_root() -> Path:
    return _real(AUTOFM_HOME)


def workspace() -> Path | None:
    """The session's workspace ($AUTOFM_WS, resolved), or None outside a scientist session."""
    ws = os.environ.get("AUTOFM_WS", "")
    return _real(Path(ws).expanduser()) if ws else None


def model_caches() -> list[Path]:
    """Where downloaded models live: the Hugging Face cache (HF_HOME / HF_HUB_CACHE / legacy variables) and the
    torch hub cache."""
    home = Path.home()
    cands = [Path(os.environ.get("HF_HOME") or home / ".cache" / "huggingface")]
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if os.environ.get(var):
            cands.append(Path(os.environ[var]))
    cands.append(Path(os.environ.get("TORCH_HOME") or home / ".cache" / "torch"))
    out = []
    for c in cands:
        r = _real(c.expanduser())
        if r not in out:
            out.append(r)
    return out


def temp_dirs() -> list[Path]:
    out = []
    for c in (tempfile.gettempdir(), "/tmp", "/private/tmp", "/var/folders", "/private/var/folders"):
        r = _real(c)
        if r not in out:
            out.append(r)
    return out


def _tokens(name: str) -> set[str]:
    return set(t for t in re.split(r"[^a-z0-9]+", name.lower()) if t)


def is_train_file_name(name: str) -> bool:
    """A data file the tools may read: its name says TRAIN and nothing that says dev/test/validation/held-out."""
    toks = _tokens(name)
    return bool(toks & _TRAIN_TOKENS) and not (toks & _DENY_TOKENS)


def _data_roots() -> list[Path]:
    roots = [_real(ROOT / "data")]
    roots += [_real(p) for p in (ROOT / "tasks").glob("*/data")]
    return roots


def _code_ok(p: Path) -> bool:
    """The repo's code: autofm/ (the harness, examples), tasks/<d>/*.py (adapters) and tasks/<d>/seed/ (seeds)."""
    if _inside(p, _real(ROOT / "autofm")):
        return True
    tasks = _real(ROOT / "tasks")
    if _inside(p, tasks) and p != tasks:
        rel = p.relative_to(tasks).parts
        if len(rel) == 2 and rel[1].endswith(".py"):
            return True
        if len(rel) >= 2 and rel[1] == "seed":
            return True
    return False


def _resolve(path) -> tuple[Path, Path]:
    """(the absolute path as given, its realpath). Relative paths are read against the workspace."""
    if path is None or (isinstance(path, str) and not path.strip()):
        raise PermissionError("empty path")
    p = Path(os.fsdecode(path)).expanduser()
    if not p.is_absolute():
        p = (workspace() or Path.cwd()) / p
    return p, _real(p)


def _sealed(given: Path, real: Path) -> bool:
    sr = sealed_root()
    lexical = Path(os.path.normpath(str(given)))
    return _inside(real, sr) or _inside(lexical, Path(os.path.normpath(str(AUTOFM_HOME))))


def confine(path, mode: str = "read", extra_allowed=()) -> Path:
    """The resolved path if a tool may read (mode "read") or write (mode "write") it; else PermissionError. See the
    module docstring for the rules."""
    if mode not in ("read", "write"):
        raise ValueError("mode must be 'read' or 'write'")
    given, real = _resolve(path)
    if _sealed(given, real):
        raise PermissionError(f"{path}: the sealed area (~/.autofm) is never readable or writable by tools")
    extra = [_real(Path(os.fsdecode(e)).expanduser()) for e in (extra_allowed or ())]
    extra = [e for e in extra if not _inside(e, sealed_root())]
    ws = workspace()
    if mode == "write":
        roots = ([ws] if ws else []) + extra
        if not any(_inside(real, r) for r in roots):
            raise PermissionError(f"{path} resolves to {real}: tools write only inside the workspace "
                                  f"({ws or 'no AUTOFM_WS set'})")
        if real.is_file() and os.stat(real).st_nlink > 1:
            raise PermissionError(f"{path} is a hard-linked file: writing it would change another file")
        return real
    if ws and _inside(real, ws):
        return real
    if any(_inside(real, r) for r in extra) or any(_inside(real, c) for c in model_caches()) or _code_ok(real):
        return real
    if any(_inside(real, r) for r in _data_roots()):
        if real.is_file() and is_train_file_name(real.name):
            return real
        raise PermissionError(f"{path}: only TRAIN files of the domain data may be read (file names with 'train' "
                              "and no dev/test/validation/held-out token)")
    raise PermissionError(f"{path} resolves to {real}: tools read only the workspace ({ws or 'no AUTOFM_WS set'}), "
                          "the model caches, the repo's code, the domain's TRAIN files"
                          + (f" and {[str(e) for e in extra]}" if extra else ""))


def confine_tree(path, mode: str = "read", extra_allowed=(), allow_symlinks: bool = True) -> Path:
    """confine(path) and, for a directory, every entry under it: symlinks must stay inside the allowed places (or are
    refused entirely with allow_symlinks=False), and no file may have another hard link (outside the model caches)."""
    real = confine(path, mode, extra_allowed)
    given, _ = _resolve(path)
    if os.path.islink(given) and not allow_symlinks:
        raise PermissionError(f"{path} is a symlink")
    if not real.is_dir():
        if real.is_file() and os.stat(real).st_nlink > 1 and not any(_inside(real, c) for c in model_caches()):
            raise PermissionError(f"{path} is a hard-linked file")
        return real
    caches = model_caches()
    in_cache = any(_inside(real, c) for c in caches)
    for dirpath, dirnames, filenames in os.walk(real, followlinks=False):
        for nm in dirnames + filenames:
            q = Path(dirpath) / nm
            if os.path.islink(q):
                if not allow_symlinks:
                    raise PermissionError(f"{q} is a symlink (copy the file itself into the folder)")
                try:
                    confine(os.path.realpath(q), "read", extra_allowed)
                except PermissionError as e:
                    raise PermissionError(f"{q} is a symlink to a place tools may not read: {e}") from None
            elif not in_cache and q.is_file() and os.lstat(q).st_nlink > 1:
                raise PermissionError(f"{q} is a hard-linked file (another path shares its contents)")
    return real


def safe_name(name: str, what: str = "name") -> str:
    """A bare output name (no folders, no '..'): letters, digits, '_', '-', '.'."""
    name = str(name or "")
    if name and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,120}", name) or ".." in name):
        raise PermissionError(f"{what} {name!r} must be a bare name (letters, digits, _ - .), not a path")
    return name


# ------------------------------------------------------------------ audit-hook guards (Python-level, defense in depth)
_TL = threading.local()
_STATE = {"installed": False, "child": None}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_SPAWN_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
                 "pty.spawn"}
_PATH_WRITE_EVENTS = {"os.remove": (0,), "os.unlink": (0,), "os.rmdir": (0,), "os.mkdir": (0,),
                      "os.rename": (0, 1), "os.replace": (0, 1), "os.symlink": (1,), "os.link": (1,),
                      "os.truncate": (0,), "os.chmod": (0,), "os.chown": (0,), "os.utime": (0,),
                      "shutil.rmtree": (0,), "shutil.copyfile": (1,), "shutil.copytree": (1,), "shutil.move": (0, 1),
                      "os.removexattr": (0,), "os.setxattr": (0,)}


def _as_path(x) -> str | None:
    if isinstance(x, (str, bytes, os.PathLike)):
        try:
            return os.fsdecode(x)
        except Exception:
            return None
    return None


def _hook(event, args):
    child = _STATE["child"]
    active = getattr(_TL, "depth", 0) > 0
    if not active and child is None:
        return
    if event == "open":
        p = _as_path(args[0]) if args else None
        if p is None:
            return
        rp = _real(p)
        if _inside(rp, sealed_root()):
            raise PermissionError(f"reading or writing {p} (the sealed area ~/.autofm) is not allowed here")
        if child is not None:
            mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
            writing = (any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & _WRITE_FLAGS))
            if writing and not any(_inside(rp, r) for r in child["write"]):
                raise PermissionError(f"writing {p} is not allowed in this process (allowed: "
                                      f"{[str(r) for r in child['write'][:3]]} ...)")
        return
    if child is None:
        return
    if child["deny_spawn"] and (event in _SPAWN_EVENTS or event.startswith("os.exec") or event.startswith("os.spawn")):
        raise PermissionError(f"starting other programs ({event}) is not allowed in this process")
    idx = _PATH_WRITE_EVENTS.get(event)
    if idx:
        for i in idx:
            p = _as_path(args[i]) if len(args) > i else None
            if p is None:
                continue
            rp = _real(p)
            if _inside(rp, sealed_root()) or not any(_inside(rp, r) for r in child["write"]):
                raise PermissionError(f"{event} on {p} is not allowed in this process")


def _install() -> None:
    if not _STATE["installed"]:
        sys.addaudithook(_hook)
        _STATE["installed"] = True


@contextlib.contextmanager
def sealed_reads_denied():
    """While active in this thread, Python-level opens of files under ~/.autofm raise PermissionError."""
    _install()
    _TL.depth = getattr(_TL, "depth", 0) + 1
    try:
        yield
    finally:
        _TL.depth -= 1


def guard(write_allow=(), deny_spawn: bool = True) -> None:
    """Confine THIS process (a dedicated child running scientist code) for the rest of its life: no file under
    ~/.autofm, writes only under write_allow + the model caches + the system temp folders + /dev, and (deny_spawn) no
    other programs."""
    write = [_real(Path(os.fsdecode(w)).expanduser()) for w in write_allow] + model_caches() + temp_dirs() + [Path("/dev")]
    write = [w for w in write if not _inside(w, sealed_root())]
    _STATE["child"] = {"write": write, "deny_spawn": bool(deny_spawn)}
    _install()
