"""OS-level confinement for code the harness does not trust (macOS seatbelt, `sandbox-exec`).

Anything that runs scientist-written code (machine parts, recipes) or serves the scientist (the tool server) runs
under a profile built here, so the held-out and sealed data under ~/.autofm cannot be read by that code whatever it
does: the kernel refuses the open(), not a regex or an import hook.

    profile(read_deny, write_allow=None, network=True, read_allow=None) -> str   the SBPL text
    wrap(cmd, **same) -> ["sandbox-exec", "-p", profile(...), *cmd]
    available() -> bool                                                          self-test (cached)
    canary_denied(**same) -> (bool, detail)       plants a file under ~/.autofm and checks a confined child cannot read it

Rules of a profile (later rules win in SBPL, so the order below is the semantics):
  1. allow everything by default (the process keeps its GPU, Metal, mach services, its libraries);
  2. deny file-read* and file-write* under every `read_deny` path;
  3. re-allow file-read* and file-write* under every `read_allow` path (a worker's private io folder inside the
     denied area), plus read-metadata (stat, not listing) of the denied directories on the way down to it, so path
     resolution works;
  4. if `write_allow` is given, deny file-write* everywhere except those paths, /dev/null-like devices and the system
     temp folders (/private/tmp, /private/var/folders: TMPDIR and the per-user caches Metal and Python write to);
     temp=False drops the temp folders too (a judge worker: nothing it writes can outlive its io folder; MPS still
     works, MPSGraph only logs that it cannot persist its on-disk cache);
  5. if network is False, deny network* (no sockets: no downloads, no exfiltration, no DNS).
Paths are resolved (symlinks followed) before they go into the profile: seatbelt matches the real path of what is
opened, so a symlink pointing into a denied folder is denied too.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

SEALED_ROOT = Path.home() / ".autofm"
SANDBOX_EXEC = "/usr/bin/sandbox-exec"

_DEVICES = ("/dev/null", "/dev/zero", "/dev/tty", "/dev/dtracehelper", "/dev/random", "/dev/urandom")


def _real(p) -> str:
    """The resolved absolute path (seatbelt sees real paths: /tmp is /private/tmp on macOS)."""
    return os.path.realpath(os.path.expanduser(str(p)))


def _q(s: str) -> str:
    """An SBPL string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def system_temp_dirs() -> list[str]:
    """The folders every confined process may still write: the system temp roots (TMPDIR and the per-user cache
    folders of Metal, Python and friends live under /private/var/folders)."""
    out = ["/private/tmp", "/private/var/folders"]
    t = _real(tempfile.gettempdir())
    if not any(t == d or t.startswith(d + "/") for d in out):
        out.append(t)
    return out


def _within(p: str, root: str) -> bool:
    return p == root or p.startswith(root.rstrip("/") + "/")


def profile(read_deny: list[Path], write_allow: list[Path] | None = None, network: bool = True,
            read_allow: list[Path] | None = None, temp: bool = True) -> str:
    """The seatbelt profile (SBPL) for the rules in the module docstring."""
    deny = sorted({_real(p) for p in read_deny})
    allow = sorted({_real(p) for p in (read_allow or [])})
    lines = ["(version 1)", "(allow default)"]
    for d in deny:
        lines.append(f"(deny file-read* file-write* (subpath {_q(d)}))")
    meta = set()
    for a in allow:
        lines.append(f"(allow file-read* file-write* (subpath {_q(a)}))")
        for d in deny:                      # stat (not list) each denied directory on the way down to the allowed one
            if _within(a, d) and a != d:
                cur = Path(a).parent
                while _within(str(cur), d):
                    meta.add(str(cur))
                    if str(cur) == d:
                        break
                    cur = cur.parent
    for m in sorted(meta):
        lines.append(f"(allow file-read-metadata (literal {_q(m)}))")
    if write_allow is not None:
        ok = [f"(subpath {_q(_real(p))})" for p in write_allow]
        ok += [f"(literal {_q(d)})" for d in _DEVICES]
        ok += ['(regex #"^/dev/fd/")', '(regex #"^/dev/ttys[0-9]+$")']
        ok += [f"(subpath {_q(t)})" for t in system_temp_dirs()] if temp else []
        lines.append(f"(deny file-write* (require-not (require-any {' '.join(ok)})))")
    if not network:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ nested sandboxes
# macOS cannot nest seatbelt sandboxes: inside one, `sandbox-exec -p ...` exits 71 with
# "sandbox_apply: Operation not permitted", and every child inherits the outer sandbox. Code that already runs
# confined (the sandboxed MCP tool server, a Codex shell, a judge worker) gets a clear NestedSandboxError from wrap()
# instead of a cryptic sandbox-exec failure, and available() is False there (available_reason() says why): run such a
# command plainly (the outer sandbox still confines it) or start it from an unsandboxed process.
class NestedSandboxError(RuntimeError):
    """wrap() was called inside an existing seatbelt sandbox (profiles cannot be nested)."""


NESTED_REASON = ("this process already runs inside a macOS seatbelt sandbox and profiles cannot be nested "
                 "(sandbox-exec would fail with 'sandbox_apply: Operation not permitted'); its children inherit the "
                 "outer sandbox")
_INSIDE: dict = {}


def _sandbox_check_self():
    """libSystem's sandbox_check(getpid(), NULL, 0): 1 inside any sandbox, 0 outside; None if it cannot be called."""
    import ctypes
    import os as _os
    try:
        fn = ctypes.CDLL("/usr/lib/libSystem.B.dylib").sandbox_check
        fn.restype, fn.argtypes = ctypes.c_int, [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        v = int(fn(_os.getpid(), None, 0))
    except (OSError, AttributeError, ValueError, TypeError):
        return None
    return v if v in (0, 1) else None


def _trial_apply():
    """(True if a trial profile is refused as nested, False if it applies, None if unknown; detail)."""
    import os as _os
    import subprocess as _sp
    exe = globals().get("SANDBOX_EXEC", "/usr/bin/sandbox-exec")
    if not _os.path.exists(exe):
        return None, f"{exe} does not exist"
    try:
        r = _sp.run([exe, "-p", "(version 1)(allow default)", "/usr/bin/true"], capture_output=True, text=True,
                    timeout=30)
    except (OSError, _sp.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    if r.returncode == 0:
        return False, "a trial sandbox-exec applied a profile"
    err = (r.stderr or "").strip()
    if "sandbox_apply" in err:
        return True, f"a trial sandbox-exec was refused (exit {r.returncode}: {err[-200:]})"
    return None, f"a trial sandbox-exec failed (exit {r.returncode}: {err[-200:]})"


def inside() -> bool:
    """True when THIS process already runs inside a seatbelt sandbox (then wrap() refuses and available() is False).
    Asks the kernel (sandbox_check); if that cannot be called, tries to apply a permissive profile. Cached per
    process."""
    import os as _os
    pid = _os.getpid()
    if pid not in _INSIDE:
        v, how = _sandbox_check_self(), "sandbox_check(getpid())"
        if v is None:
            t, detail = _trial_apply()
            v, how = (t, detail) if t is not None else (False, f"undetermined ({detail}); assumed not sandboxed")
        _INSIDE[pid] = (bool(v), how)
    return _INSIDE[pid][0]


def inside_detail() -> str:
    """How inside() decided."""
    import os as _os
    inside()
    return _INSIDE[_os.getpid()][1]


def wrap(cmd: list[str], read_deny: list[Path], write_allow: list[Path] | None = None, network: bool = True,
         read_allow: list[Path] | None = None, temp: bool = True) -> list[str]:
    """cmd run under the profile: ['sandbox-exec', '-p', <profile>, *cmd]. The confinement is inherited by every
    process cmd starts."""
    if inside():
        raise NestedSandboxError(f"sandbox.wrap() refused for {list(cmd)[:1]}: {NESTED_REASON}. Run it without "
                                 "wrap() (the outer sandbox already confines it) or from an unsandboxed process "
                                 f"[{inside_detail()}]")
    return [SANDBOX_EXEC, "-p", profile(read_deny, write_allow, network, read_allow, temp), *[str(c) for c in cmd]]


_AVAILABLE: dict = {}


def _probe(root: Path, **kw) -> tuple[bool, str]:
    """Plant a canary file under root and check a confined python child cannot read it while it can still run."""
    d = root / "canary" / uuid.uuid4().hex
    d.mkdir(parents=True, exist_ok=True)
    f = d / "canary.txt"
    token = uuid.uuid4().hex
    f.write_text(token)
    try:
        code = ("import sys\n"
                "try:\n    print(open(sys.argv[1]).read())\nexcept Exception as e:\n    print('DENIED', type(e).__name__)\n")
        r = subprocess.run(wrap([sys.executable, "-I", "-c", code, str(f)], **kw), capture_output=True, text=True,
                           timeout=60)
        out = (r.stdout or "") + (r.stderr or "")
        if token in out:
            return False, f"a confined process read the canary {f}"
        if "DENIED" not in r.stdout:
            return False, f"the confined process did not run (exit {r.returncode}): {out[-300:]}"
        return True, "canary unreadable from the confined process"
    finally:
        try:
            f.unlink()
            d.rmdir()
        except OSError:
            pass


def canary_denied(read_deny: list[Path] | None = None, write_allow: list[Path] | None = None, network: bool = True,
                  read_allow: list[Path] | None = None, root: Path | None = None) -> tuple[bool, str]:
    """Prove the denial before relying on it: a canary planted under root (default ~/.autofm) must be unreadable by a
    process started with wrap(..., read_deny=read_deny or [root], ...)."""
    root = Path(root or SEALED_ROOT)
    return _probe(root, read_deny=list(read_deny or [root]), write_allow=write_allow, network=network,
                  read_allow=read_allow)


def _available_selftest() -> bool:
    """True when seatbelt confinement works on this machine (sandbox-exec exists, runs a child, and denies a read).
    Cached for the process."""
    if "ok" not in _AVAILABLE:
        ok = Path(SANDBOX_EXEC).exists()
        if ok:
            try:
                with tempfile.TemporaryDirectory() as t:
                    ok, _ = _probe(Path(t), read_deny=[Path(t)], network=False)
            except Exception:
                ok = False
        _AVAILABLE["ok"] = ok
    return _AVAILABLE["ok"]


_AVAILABLE_WHY: dict = {}


def available() -> bool:
    """True when seatbelt confinement works here. Never True INSIDE an existing sandbox (profiles cannot be nested
    there, so code that must confine untrusted code refuses instead of running it unconfined); otherwise the module's
    self-test (_available_selftest). available_reason() says why it is False. Cached per process."""
    import os as _os
    pid = _os.getpid()
    if pid not in _AVAILABLE_WHY:
        if inside():
            _AVAILABLE_WHY[pid] = (False, f"{NESTED_REASON} [{inside_detail()}]")
        else:
            ok = bool(_available_selftest())
            _AVAILABLE_WHY[pid] = (ok, None if ok else _selftest_failure())
    return _AVAILABLE_WHY[pid][0]


def available_reason():
    """Why available() is False (None when it is True)."""
    import os as _os
    available()
    return _AVAILABLE_WHY[_os.getpid()][1]


def _selftest_failure() -> str:
    import os as _os
    exe = globals().get("SANDBOX_EXEC", "/usr/bin/sandbox-exec")
    if not _os.path.exists(exe):
        return f"{exe} does not exist (seatbelt confinement needs macOS sandbox-exec)"
    nested, detail = _trial_apply()
    if nested is False:
        return "the self-test failed: a confined child did not run, or it could still read a denied file"
    return f"sandbox-exec cannot apply a profile here: {detail}"
