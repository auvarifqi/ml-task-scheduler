"""`tsched` for everyone but the coordinator's account: commands go to the gateway
(gateway.py) over its Unix socket; `join` and `leave` also edit your own authorized_keys.

    python -m ml_task_scheduler.client ARGS...

Environment (set by the `tsched` script): TSCHED_GATEWAY, the socket; TSCHED_COORDINATOR_UID, the
account that must own it (so nobody can put a fake gateway in your way); TSCHED_SCRIPT, the
tsched command, linked into ~/.local/bin by `join`.
"""

import json
import os
import shlex
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, TextIO, Tuple

from ml_task_scheduler.members import REMOTE_EDIT, with_line, without_tsched

LOCAL_ADDRS = ("127.0.0.1", "localhost", "::1")


class ClientError(RuntimeError):
    pass


def check_socket(path: Path, owner_uid: int) -> None:
    """Refuse a socket that the coordinator's account did not create."""
    try:
        sock_st, dir_st = os.lstat(path), os.stat(path.parent)
    except OSError:
        raise ClientError(f"the tsched gateway is not running ({path} is missing); tell the "
                          "tsched admin") from None
    if not stat.S_ISSOCK(sock_st.st_mode):
        raise ClientError(f"{path} is not a socket")
    if sock_st.st_uid != owner_uid or dir_st.st_uid != owner_uid \
            or dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ClientError(f"{path} is not owned by the tsched coordinator; not using it")


def call(path: Path, argv: Sequence[str], out: TextIO, err: TextIO,
         environ: Mapping[str, str], cwd: str, width: int) -> int:
    """Run one command at the gateway, printing what it prints; its exit code."""
    request = {"argv": list(argv), "cwd": cwd, "env": dict(environ), "width": width}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(path))
        conn.sendall((json.dumps(request) + "\n").encode())
        buffer = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                raise ClientError("the gateway closed the connection")
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                frame = json.loads(line)
                if "exit" in frame:
                    return int(frame["exit"])
                stream = out if "o" in frame else err
                stream.write(frame.get("o", frame.get("e", "")))
                stream.flush()


def captured(path: Path, argv: Sequence[str], environ: Mapping[str, str], cwd: str
             ) -> Tuple[int, str, str]:
    import io
    out, err = io.StringIO(), io.StringIO()
    code = call(path, argv, out, err, environ, cwd, 100)
    return code, out.getvalue(), err.getvalue()


Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def edit_local_keys(line: Optional[str], home: Path) -> None:
    """Put `line` (None: remove) as the tsched line of ~/.ssh/authorized_keys."""
    ssh = home / ".ssh"
    ssh.mkdir(mode=0o700, exist_ok=True)
    keys = ssh / "authorized_keys"
    text = keys.read_text() if keys.exists() else ""
    new = with_line(text, line) if line else without_tsched(text)
    tmp = keys.with_name("authorized_keys.tsched.tmp")
    tmp.write_text(new)
    os.chmod(tmp, 0o600)
    os.replace(tmp, keys)


def edit_remote_keys(user: str, addr: str, line: Optional[str], run: Runner) -> Optional[str]:
    """The same on another host, through your own SSH login (it may ask your password
    there). Returns what went wrong, or None."""
    argv = ["ssh", "-o", "StrictHostKeyChecking=accept-new", f"{user}@{addr}",
            f"sh -c {shlex.quote(REMOTE_EDIT)}"]
    try:
        done = run(argv, input=(line or "") + "\n", text=True, capture_output=False,
                   stdout=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    return None if done.returncode == 0 else f"ssh exited with {done.returncode}"


def join(path: Path, out: TextIO, environ: Mapping[str, str], cwd: str, home: Path,
         run: Runner = subprocess.run, script: Optional[str] = None) -> int:
    code, text, err = captured(path, ["join-info"], environ, cwd)
    if code:
        raise ClientError(err.strip() or "join-info failed")
    info = json.loads(text)
    user = info["user"]
    out.write(f"Letting tsched run your tasks as {user}:\n")
    for host in info["hosts"]:
        if host["addr"] in LOCAL_ADDRS:
            edit_local_keys(host["line"], home)
            out.write(f"  {host['name']}: key added\n")
            continue
        out.write(f"  {host['name']}: adding the key over ssh {user}@{host['addr']} "
                  "(it may ask your password there)...\n")
        out.flush()
        problem = edit_remote_keys(user, host["addr"], host["line"], run)
        out.write(f"  {host['name']}: " + (f"skipped ({problem}; no account there?)\n"
                                           if problem else "key added\n"))
    code, text, err = captured(path, ["join-verify"], environ, cwd)
    if code:
        raise ClientError(err.strip() or "join-verify failed")
    results = json.loads(text)
    out.write("Checked by tsched:\n")
    for name, result in results.items():
        out.write(f"  {name}: {'ready' if result == 'ok' else 'not ready: ' + result}\n")
    if script:
        link_command(script, home, out)
    ok = any(r == "ok" for r in results.values())
    out.write("Done: try 'tsched free' and 'tsched submit -h'.\n" if ok else
              "tsched cannot run tasks as you yet; ask the tsched admin.\n")
    return 0 if ok else 1


def leave(path: Path, out: TextIO, environ: Mapping[str, str], cwd: str, home: Path,
          run: Runner = subprocess.run) -> int:
    code, text, err = captured(path, ["join-info"], environ, cwd)
    if code:
        raise ClientError(err.strip() or "join-info failed")
    info = json.loads(text)
    for host in info["hosts"]:
        if host["addr"] in LOCAL_ADDRS:
            edit_local_keys(None, home)
        else:
            problem = edit_remote_keys(info["user"], host["addr"], None, run)
            if problem:
                out.write(f"  {host['name']}: could not remove the key ({problem}); remove "
                          "the line ending in 'tsched-coordinator' from "
                          "~/.ssh/authorized_keys there\n")
        out.write(f"  {host['name']}: key removed\n")
    captured(path, ["leave-done"], environ, cwd)
    out.write("tsched no longer runs tasks as you.\n")
    return 0


def link_command(script: str, home: Path, out: TextIO) -> None:
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    link = bin_dir / "tsched"
    if link.is_symlink() or not link.exists():
        if link.is_symlink():
            link.unlink()
        link.symlink_to(script)
        out.write(f"Command: {link} (open a new terminal if 'tsched' is not found)\n")


def main(argv: Optional[Sequence[str]] = None, environ: Mapping[str, str] = os.environ,
         out: TextIO = sys.stdout, err: TextIO = sys.stderr) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        path = Path(environ["TSCHED_GATEWAY"])
        owner = int(environ["TSCHED_COORDINATOR_UID"])
    except (KeyError, ValueError):
        err.write("error: run tsched through its 'tsched' command\n")
        return 2
    home = Path(environ.get("HOME") or Path.home())
    cwd = os.getcwd()
    try:
        check_socket(path, owner)
        if argv[:1] == ["join"]:
            return join(path, out, environ, cwd, home, script=environ.get("TSCHED_SCRIPT"))
        if argv[:1] == ["leave"]:
            return leave(path, out, environ, cwd, home)
        width = shutil.get_terminal_size().columns
        return call(path, argv, out, err, environ, cwd, width)
    except ClientError as exc:
        err.write(f"error: {exc}\n")
        return 1
    except (OSError, ValueError) as exc:
        err.write(f"error: cannot reach the tsched gateway: {exc}\n")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
