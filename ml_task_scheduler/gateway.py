"""The gateway: how other accounts use tsched, with their identity verified by the kernel.

The coordinator's state (database, keys) is private to its account. Other users' `tsched`
(client.py) connects to a Unix socket instead: `<home>/public/gateway.sock`. The gateway
reads the caller's uid from the socket itself (SO_PEERCRED), so nobody can claim to be
someone else. It then runs the command with the normal CLI code, as that user: their tasks
get `run_as` = them, they may change only their own tasks, and they see only their own
tasks' output (cli.Context).

Protocol, newline-delimited JSON. Request: {"argv": [...], "cwd": "...", "env": {...},
"width": N}. Replies: {"o": text} (stdout), {"e": text} (stderr), then {"exit": code}.
"""

import io
import json
import logging
import os
import pwd
import select
import socket
import struct
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

log = logging.getLogger(__name__)

ALLOWED_COMMANDS = frozenset({
    "submit", "free", "status", "cancel", "update", "resubmit", "gpus", "whoami",
    "join-info", "join-verify", "leave-done",
})
MAX_REQUEST_BYTES = 4 * 1024 * 1024
ACCEPT_TIMEOUT = 1.0

RunCli = Callable[[Sequence[str], Any], int]


def peer_uid(conn: socket.socket) -> int:
    """The uid of the process on the other end of a Unix socket (from the kernel)."""
    creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    _, uid, _ = struct.unpack("3i", creds)
    return uid


def user_name(uid: int) -> str:
    return pwd.getpwuid(uid).pw_name


class Hangup(BrokenPipeError):
    """The client went away."""


class ReplyStream(io.TextIOBase):
    """A text stream that sends what is written to the client as {key: text} frames."""

    def __init__(self, conn: socket.socket, key: str, lock: threading.Lock):
        self._conn = conn
        self._key = key
        self._lock = lock

    def write(self, text: str) -> int:
        if text:
            send(self._conn, {self._key: text}, self._lock)
        return len(text)

    def isatty(self) -> bool:
        return False


def send(conn: socket.socket, frame: Mapping[str, Any], lock: threading.Lock) -> None:
    data = (json.dumps(frame) + "\n").encode()
    with lock:
        try:
            conn.sendall(data)
        except OSError as exc:
            raise Hangup(str(exc)) from None


def read_request(conn: socket.socket) -> Dict[str, Any]:
    data = b""
    while not data.endswith(b"\n"):
        chunk = conn.recv(65536)
        if not chunk:
            break
        data += chunk
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError("request too large")
    request = json.loads(data or b"null")
    if not isinstance(request, dict):
        raise ValueError("bad request")
    return request


def check_argv(argv: Any) -> List[str]:
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise ValueError("bad request")
    if not argv or argv[0] not in ALLOWED_COMMANDS:
        shown = argv[0] if argv else "(none)"
        usable = sorted(c for c in ALLOWED_COMMANDS if "-" not in c)
        raise ValueError(f"'{shown}' is not available here; you can use: {', '.join(usable)}")
    return argv


def sleeper(conn: socket.socket) -> Callable[[float], None]:
    """`sleep` for a command that waits (status -f): it stops when the client hangs up."""

    def sleep(seconds: float) -> None:
        readable, _, _ = select.select([conn], [], [], seconds)
        if readable and not conn.recv(1, socket.MSG_PEEK):
            raise Hangup("client went away")

    return sleep


class Gateway:
    def __init__(self, socket_path: Path, base_argv: Sequence[str], run_cli: RunCli,
                 make_runtime: Callable[..., Any], stop: threading.Event,
                 resolve_user: Callable[[int], str] = user_name):
        """`base_argv`: global options of every command (the coordinator's --home and
        --config). `make_runtime(**fields)`: a cli.Runtime."""
        self._path = Path(socket_path)
        self._base = list(base_argv)
        self._run_cli = run_cli
        self._make_runtime = make_runtime
        self._stop = stop
        self._resolve_user = resolve_user

    def serve(self) -> None:
        if self._path.exists() or self._path.is_symlink():
            self._path.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self._path))
        os.chmod(self._path, 0o666)  # anyone may connect; who they are comes from the kernel
        server.listen(32)
        server.settimeout(ACCEPT_TIMEOUT)
        log.info("gateway listening on %s", self._path)
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self.handle, args=(conn,), daemon=True,
                                 name="gateway-client").start()
        finally:
            server.close()
            try:
                self._path.unlink()
            except OSError:  # pragma: no cover - removed by hand
                pass

    def handle(self, conn: socket.socket) -> None:
        lock = threading.Lock()
        with conn:
            code = 1
            try:
                user = self._resolve_user(peer_uid(conn))
                request = read_request(conn)
                argv = check_argv(request.get("argv"))
                env = {str(k): str(v) for k, v in dict(request.get("env") or {}).items()}
                env["USER"] = env["LOGNAME"] = user  # labels follow the verified account
                cwd = str(request.get("cwd") or "/")
                width = int(request.get("width") or 100)
                log.info("%s: %s", user, " ".join(argv[:2]))
                rt = self._make_runtime(
                    user=user, environ=env, getcwd=lambda: cwd,
                    out=ReplyStream(conn, "o", lock), err=ReplyStream(conn, "e", lock),
                    sleep=sleeper(conn), install_signal_handlers=False,
                    is_interactive=lambda: False, terminal_width=lambda: width,
                    stop=threading.Event())
                code = self._run_cli(self._base + argv, rt)
            except Hangup:
                return
            except (ValueError, KeyError) as exc:
                self._reply_error(conn, lock, f"error: {exc}\n")
            except Exception:
                log.exception("gateway request failed")
                self._reply_error(conn, lock, "error: internal error in the tsched gateway\n")
            try:
                send(conn, {"exit": code}, lock)
            except Hangup:
                pass

    @staticmethod
    def _reply_error(conn: socket.socket, lock: threading.Lock, text: str) -> None:
        try:
            send(conn, {"e": text}, lock)
        except Hangup:
            pass


def gateway_argv(home: Path, config_file: Optional[Path]) -> List[str]:
    argv = ["--home", str(home)]
    if config_file is not None:
        argv += ["--config", str(config_file)]
    return argv
