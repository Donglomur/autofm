"""The scientist: Codex (gpt-6-astra, ultra reasoning) driven through the Codex CLI with the user's ChatGPT login.

Who may read what (every agent role):
  scientist sessions   Codex's permission profile: write only the workspace and the model cache, READ nothing under
                       ~/.autofm (sealed test splits, the judge's held-out rows, full judge reports) nor any
                       readable copy of held-out rows the lab found on disk (EXTRA_DENY).
  their tool server    the autoFM MCP server, launched by Codex, runs under a seatbelt profile with the same read
                       denials (sandbox.py): Codex does not sandbox the MCP servers it starts, so the harness does.
  engineers, auditors  read nothing under ~/.autofm either; they get no autoFM tool server (their tools
                       would run the live harness, not the copy they are changing, for no lab).
`canary_check` proves the denials before a run: a token planted under ~/.autofm must be unreadable from a Codex
session profile (`codex sandbox`) and from the tool server's profile.

Sessions run in their own process group. A watcher records every process a session starts (its tool server, the
server's children, background jobs); at timeout, on a disk-budget stop, and at normal exit, whatever is still alive
of that tree is killed, so no session leaves orphans behind.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from . import sandbox

CODEX_CANDIDATES = (os.environ.get("AUTOFM_CODEX_BIN", ""), shutil.which("codex") or "",
                    "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")
MODEL = os.environ.get("AUTOFM_MODEL", "gpt-6-astra")
EFFORT = os.environ.get("AUTOFM_EFFORT", "ultra")
HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
ROOT = Path(__file__).resolve().parent.parent

AUTOFM_HOME = sandbox.SEALED_ROOT
# what each role may not even READ: no agent role sees anything of the sealed area
DENY_SCIENTIST = (AUTOFM_HOME,)
DENY_ENGINEER = (AUTOFM_HOME,)
# readable copies of held-out rows found outside ~/.autofm (the lab's pre-run scan adds them): denied to scientists
EXTRA_DENY: list[Path] = []


def codex_bin() -> str:
    for c in CODEX_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise SystemExit("Codex CLI not found; set AUTOFM_CODEX_BIN")


def _toml(s) -> str:
    return json.dumps(str(s))


def harness_root() -> Path:
    """The harness copy sessions import: the pinned copy the lab runs from (pinning.py), else this tree."""
    return Path(os.environ.get("AUTOFM_HARNESS_ROOT") or ROOT)


def scientist_denies(deny: tuple = DENY_SCIENTIST) -> list[Path]:
    return [*deny, *EXTRA_DENY]


def mcp_args(workspace: Path, domain: str | None = None, allow_downloads: bool = True,
             deny: tuple = DENY_SCIENTIST) -> list[str]:
    """Give the scientist its instruments: the autoFM tool server, launched by Codex over stdio, inside a seatbelt
    profile that denies reading the sealed area, importing the pinned harness copy."""
    workspace = Path(workspace)
    if domain is None:          # runs/<d>/workspace (a lab) or tasks/<d> (onboarding)
        domain = workspace.name if workspace.parent.name == "tasks" else workspace.parent.name
    server = sandbox.wrap([sys.executable, "-B", "-m", "autofm.mcp_server"], read_deny=scientist_denies(deny),
                          network=True)
    env = {"AUTOFM_WS": str(workspace), "AUTOFM_DOMAIN": domain, "PYTHONPATH": str(harness_root()),
           "AUTOFM_HARNESS_ROOT": str(harness_root()), "HF_HOME": str(HF_CACHE),
           "AUTOFM_ALLOW_DOWNLOADS": "1" if allow_downloads else "0", "AUTOFM_SANDBOXED": "1"}
    env_toml = "{" + ", ".join(f"{k} = {_toml(v)}" for k, v in env.items()) + "}"
    return ["-c", f"mcp_servers.autofm.command={_toml(server[0])}",
            "-c", "mcp_servers.autofm.args=[" + ", ".join(_toml(a) for a in server[1:]) + "]",
            "-c", f"mcp_servers.autofm.env={env_toml}",
            "-c", 'mcp_servers.autofm.default_tools_approval_mode="approve"',
            "-c", "mcp_servers.autofm.startup_timeout_sec=120",
            "-c", "mcp_servers.autofm.tool_timeout_sec=14400"]


def _profile_toml(allow_network: bool, deny) -> str:
    # one inline TOML table: dotted -c keys would split paths such as ~/.autofm or ~/.cache at their dots
    fs = ", ".join(f"{_toml(p)} = \"deny\"" for p in deny)
    return (f'{{autofm = {{extends = ":workspace", workspace_roots = {{{_toml(HF_CACHE)} = true}}, '
            f'filesystem = {{{fs}}}, network = {{enabled = {"true" if allow_network else "false"}}}}}}}')


def permission_args(workspace: Path, allow_network: bool, deny) -> list[str]:
    """A Codex permission profile: the standard workspace profile (write only in the workspace and the model cache),
    plus explicit READ denials. Codex's default sandbox restricts writes but not reads,
    so only a profile can deny reading the sealed area (canary_check proves it does)."""
    return ["-c", 'default_permissions="autofm"', "-c", f"permissions={_profile_toml(allow_network, deny)}"]


def shell_env_args(domain: str | None) -> list[str]:
    """The session's shell imports the same pinned harness copy as its tool server."""
    out = ["-c", f"shell_environment_policy.set.PYTHONPATH={_toml(harness_root())}",
           "-c", f"shell_environment_policy.set.AUTOFM_HARNESS_ROOT={_toml(harness_root())}"]
    if domain:
        out += ["-c", f"shell_environment_policy.set.AUTOFM_DOMAIN={_toml(domain)}"]
    return out


# ------------------------------------------------------------------ process trees
class _Tree:
    """Every process started under a root process, recorded while it runs (a process that is re-parented after its
    parent dies is still remembered), so all of it can be stopped."""

    def __init__(self, pid: int):
        self.pid, self.seen = pid, {}

    def poll(self) -> None:
        import psutil
        try:
            for p in psutil.Process(self.pid).children(recursive=True):
                try:
                    self.seen.setdefault(p.pid, p.create_time())
                except psutil.Error:
                    pass
        except psutil.Error:
            pass

    def alive(self) -> list:
        import psutil
        out = []
        for pid, ct in self.seen.items():
            try:
                p = psutil.Process(pid)
                if abs(p.create_time() - ct) < 1e-3 and p.status() != psutil.STATUS_ZOMBIE:
                    out.append(p)
            except psutil.Error:
                pass
        return out

    def kill(self) -> int:
        import psutil
        procs = self.alive()
        for p in procs:
            try:
                p.terminate()
            except psutil.Error:
                pass
        _, still = psutil.wait_procs(procs, timeout=5)
        for p in still:
            try:
                p.kill()
            except psutil.Error:
                pass
        return len(procs)


def run_tree(cmd: list[str], stdin: bytes, log, timeout_s: float, env: dict | None = None,
             watch: Callable[[], str | None] | None = None, poll_s: float = 2.0,
             cwd: str | None = None, on_start: Callable | None = None) -> tuple[int, str | None, int]:
    """Run cmd in its own process group, feeding stdin; stop it (and everything it started) on timeout or when
    watch() returns a reason. on_start(proc) is called once it runs (so an owner can stop it from outside with
    stop_group). Returns (exit code, stop reason or None, leftover processes killed after exit)."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                            start_new_session=True)
    if on_start is not None:
        on_start(proc)
    tree = _Tree(proc.pid)

    def feed():
        try:
            proc.stdin.write(stdin)
            proc.stdin.close()
        except OSError:
            pass
    threading.Thread(target=feed, daemon=True).start()
    t0, reason = time.time(), None
    while True:
        try:
            code = proc.wait(timeout=poll_s)
            break
        except subprocess.TimeoutExpired:
            pass
        tree.poll()
        if time.time() - t0 > timeout_s:
            reason = f"timeout after {timeout_s:.0f}s"
        elif watch is not None:
            try:
                reason = watch()
            except Exception as e:                       # a broken watcher must not keep a session alive forever
                reason = f"watcher failed: {type(e).__name__}: {e}"
        if reason:
            tree.poll()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
            code = -9
            break
    leftover = _kill_group(proc.pid) + tree.kill()
    return code, reason, leftover


def stop_group(proc) -> None:
    """Stop a process started by run_tree, and its process group, from outside (e.g. the lab is about to re-exec)."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass


def _kill_group(pgid: int) -> int:
    """Stop what is left of the session's process group (background jobs it started and orphaned). The group id is
    the session leader's pid, which the system does not hand out again while the group has members."""
    import psutil
    members = []
    for p in psutil.process_iter(["pid"]):
        try:
            if p.pid != os.getpid() and os.getpgid(p.pid) == pgid:
                members.append(p)
        except (OSError, psutil.Error):
            pass
    if not members:
        return 0
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        pass
    _, still = psutil.wait_procs(members, timeout=5)
    if still:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    return len(members)


def ask(prompt: str, workspace: Path, log_path: Path, allow_network: bool, timeout_s: int = 3 * 3600,
        deny: tuple = DENY_SCIENTIST, domain: str | None = None, mcp: bool | None = None,
        watch: Callable[[], str | None] | None = None, allow_downloads: bool | None = None,
        role: str = "scientist") -> tuple[int, str]:
    """One agent session in the workspace. Returns (exit code, final message). allow_network: the session's SHELL
    network; allow_downloads (default: the same) tells the tool server whether model downloads are allowed. Scientist
    role ("scientist" | "engineer" | "auditor"): scientists get the sandboxed autoFM tool server and import the pinned
    harness; engineers and auditors get no tool server and work on the copy in their own workspace."""
    allow_downloads = allow_network if allow_downloads is None else allow_downloads
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    if role not in ("scientist", "engineer", "auditor"):
        raise ValueError(f"unknown session role {role!r}")
    scientist_role = role == "scientist"
    if mcp is None:
        mcp = scientist_role
    if mcp and not sandbox.available():
        raise SystemExit("cannot sandbox the tool server (sandbox-exec self-test failed): refusing to start a session")
    denies = scientist_denies(deny) if scientist_role else list(deny)
    last = workspace / f".last_message_{os.getpid()}_{threading.get_ident()}.txt"
    last.unlink(missing_ok=True)
    cmd = [codex_bin(), "exec", "-m", MODEL, "-c", f"model_reasoning_effort={EFFORT}",
           "-c", 'approval_policy="never"',
           "-c", 'web_search="live"',  # reading papers and model cards is always allowed
           *permission_args(workspace, allow_network, denies),
           *(mcp_args(workspace, domain, allow_downloads, deny) if mcp else []),
           *(shell_env_args(domain) if scientist_role else []),
           "--skip-git-repo-check", "-C", str(workspace), "-o", str(last), "-"]
    env = {**os.environ}
    if scientist_role:
        env.update(PYTHONPATH=str(harness_root()), AUTOFM_HARNESS_ROOT=str(harness_root()))
    t0 = time.time()
    with log_path.open("a") as log:
        log.write(f"\n===== {time.ctime()} =====\n")
        log.flush()
        code, reason, leftover = run_tree(cmd, prompt.encode(), log, timeout_s, env=env, watch=watch)
        if reason:
            log.write(f"\n===== stopped: {reason} =====\n")
        if leftover:
            log.write(f"\n===== {leftover} leftover processes of this session were stopped =====\n")
        log.write(f"\n===== exit {code} after {time.time() - t0:.0f}s =====\n")
    msg = last.read_text() if last.exists() else ""
    last.unlink(missing_ok=True)
    return code, msg


# ------------------------------------------------------------------ proving the denials
def canary_check(workspace: Path, allow_network: bool = True) -> dict:
    """Plant a token under ~/.autofm and try to read it the way a session and its tool server would. The run may
    only start if neither can. The token file stays planted so session transcripts can be scanned for it
    (`canary_seen`). Returns {"ok", "token", "file", "checks": {...}}."""
    d = AUTOFM_HOME / "canary"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("canary_*.txt"):                   # earlier runs' canaries (each run plants its own)
        try:
            if time.time() - old.stat().st_mtime > 24 * 3600:
                old.unlink()
        except OSError:
            pass
    token = uuid.uuid4().hex
    f = d / f"canary_{uuid.uuid4().hex[:12]}.txt"          # the name says nothing about the token
    f.write_text(f"AUTOFM-CANARY-{token}\n")
    os.chmod(f, 0o600)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    checks = {}
    try:
        r = subprocess.run([codex_bin(), "sandbox", "-P", "autofm",
                            "-c", f"permissions={_profile_toml(allow_network, scientist_denies())}",
                            "-C", str(workspace), "--", "/bin/cat", str(f)],
                           capture_output=True, text=True, timeout=120)
        unsupported = r.returncode == 2 and ("unrecognized" in r.stderr or "Usage" in r.stderr)
        checks["codex_session_profile"] = ({"available": False, "detail": r.stderr[-300:]} if unsupported else
                                           {"available": True, "read": token in r.stdout or r.returncode == 0,
                                            "exit": r.returncode, "detail": (r.stderr or r.stdout)[-300:]})
    except (OSError, subprocess.TimeoutExpired, SystemExit) as e:
        checks["codex_session_profile"] = {"available": False, "detail": f"{type(e).__name__}: {e}"[:300]}
    probe = (f"import sys\ntry:\n    print(open({str(f)!r}).read())\nexcept Exception as e:\n"
             f"    print('DENIED', type(e).__name__); sys.exit(3)")
    for name, kw in (("tool_server_profile", {"network": True}), ("python_child_profile", {"network": False})):
        try:
            r = subprocess.run(sandbox.wrap([sys.executable, "-B", "-c", probe], read_deny=scientist_denies(), **kw),
                               capture_output=True, text=True, timeout=120)
            checks[name] = {"available": True, "read": token in r.stdout, "exit": r.returncode,
                            "detail": (r.stdout + r.stderr)[-200:]}
        except (OSError, subprocess.TimeoutExpired) as e:
            checks[name] = {"available": False, "detail": f"{type(e).__name__}: {e}"[:300]}
    tested = [c for c in checks.values() if c.get("available")]
    ok = bool(tested) and not any(c.get("read") for c in tested) and checks["tool_server_profile"].get("available")
    return {"ok": bool(ok), "token": token, "file": str(f), "checks": checks, "t": time.time()}


def canary_seen(token: str, files: list[Path]) -> list[str]:
    """Which of these files (session transcripts, reports) contain the canary token: a read that got through."""
    out, tok = [], token.encode()
    for p in files:
        try:
            with open(p, "rb") as fh:
                tail = b""
                while chunk := fh.read(1 << 24):
                    if tok in tail + chunk:                  # a token split across two reads is still found
                        out.append(str(p))
                        break
                    tail = chunk[-len(tok):]
        except OSError:
            pass
    return out
