"""Launching and tracking task processes."""

import json
import os
import signal
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, NamedTuple,
                    Optional, Sequence, Tuple)

if TYPE_CHECKING:  # pragma: no cover
    from ml_task_scheduler.observe import FileInfo


@dataclass(frozen=True)
class LaunchSpec:
    command: str
    args: Sequence[str]
    use_shell: bool
    cwd: str
    env: Mapping[str, str]
    stdout_path: Path
    stderr_path: Path
    status_path: Path
    """Where the launcher records the process id and how the command ended."""


@dataclass(frozen=True)
class LaunchedProcess:
    pgid: int
    """The launcher's pid: leader of the task's session and process group."""


class ProcessManager(ABC):
    @abstractmethod
    def launch(self, spec: LaunchSpec) -> LaunchedProcess:
        """Start the launcher for `spec` detached in its own session."""

    @abstractmethod
    def is_alive(self, pgid: int) -> bool:
        """True while any process of the task's session / process group exists."""

    @abstractmethod
    def session_processes(self, pgid: int) -> List["ProcInfo"]:
        """Processes of the task's session / process group, zombies included."""

    @abstractmethod
    def cmdline(self, pid: int) -> Optional[List[str]]: ...

    @abstractmethod
    def uptime(self) -> Optional[float]:
        """Seconds since boot, the base of `ProcInfo.start_seconds`."""

    @abstractmethod
    def booted_at(self, now: float) -> Optional[float]:
        """When this host, or the container it runs in, started: the start of process 1.
        No process older than that can still run."""

    @abstractmethod
    def signal_group(self, pgid: int, sig: int) -> None:
        """Send `sig` to every process of the task's session / process group."""

    @abstractmethod
    def session_of(self, pid: int) -> Optional[int]: ...

    @abstractmethod
    def pid_alive(self, pid: int) -> bool: ...

    @abstractmethod
    def signal_pid(self, pid: int, sig: int) -> None: ...

    # Files on the host the tasks run on: launcher status, output files, working directory.
    # The local manager reads them directly; a remote one asks the host (remote.py).

    def read_status(self, path: str) -> Dict[str, Any]:
        """The launcher's status file, {} if missing or unreadable."""
        from ml_task_scheduler.launcher import read_status
        return read_status(path)

    def read_tail(self, path: Optional[str], max_bytes: int
                  ) -> Tuple[Optional[int], Optional[str]]:
        """(size, last `max_bytes` decoded) of an output file; (None, None) if unreadable."""
        from ml_task_scheduler.observe import read_tail
        return read_tail(path, max_bytes)

    def file_info(self, path: Optional[str]) -> Optional["FileInfo"]:
        """Size and modification time of a file, None if it cannot be read."""
        from ml_task_scheduler.observe import file_info
        return file_info(path)

    def is_dir(self, path: str) -> bool:
        return os.path.isdir(path)

    def whoami(self) -> str:
        """The account the processes and files are accessed as."""
        import getpass
        return getpass.getuser()

    def output_problem(self, path: str) -> Optional[str]:
        """Why an output path template cannot be written here (None: it can)."""
        from ml_task_scheduler.service import output_problem
        return output_problem(path)


class GracefulKiller:
    """SIGTERM on the first request, SIGKILL on a request after the grace period."""

    def __init__(self, grace_seconds: float, send: Callable[[int, int], None]):
        self._grace = grace_seconds
        self._send = send
        self._term_sent_at: Dict[int, float] = {}

    def kill(self, target: int, now: float) -> Optional[int]:
        """Returns the signal sent, or None while waiting for the grace period."""
        sent_at = self._term_sent_at.get(target)
        if sent_at is None:
            self._term_sent_at[target] = now
            sig = signal.SIGTERM
        elif now - sent_at >= self._grace:
            sig = signal.SIGKILL
        else:
            return None
        self._send(target, sig)
        return sig

    def forget(self, target: int) -> None:
        self._term_sent_at.pop(target, None)


CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


class ProcInfo(NamedTuple):
    pid: int
    state: str
    pgrp: int
    session: int
    ppid: int = 0
    cpu_seconds: float = 0.0
    """utime + stime."""
    rss_bytes: int = 0
    start_seconds: float = 0.0
    """Start time, in seconds since boot."""


def read_proc_stat(proc_root: str, pid: int) -> Optional[ProcInfo]:
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as f:
            data = f.read()
    except OSError:
        return None
    try:
        # comm is in parentheses and may itself contain spaces or ')'
        fields = data[data.rindex(")") + 2 :].split()
        info = ProcInfo(pid, fields[0], int(fields[2]), int(fields[3]), int(fields[1]))
        if len(fields) > 21:  # utime, stime, starttime, rss (stat fields 14, 15, 22, 24)
            info = info._replace(
                cpu_seconds=(int(fields[11]) + int(fields[12])) / CLOCK_TICKS,
                start_seconds=int(fields[19]) / CLOCK_TICKS,
                rss_bytes=int(fields[21]) * PAGE_SIZE,
            )
        return info
    except (ValueError, IndexError):
        return None


class PosixProcessManager(ProcessManager):
    def __init__(self, proc_root: str = "/proc", python: str = sys.executable):
        self._proc_root = proc_root
        self._python = python
        self._children: Dict[int, subprocess.Popen] = {}

    def launch(self, spec: LaunchSpec) -> LaunchedProcess:
        run_dir = spec.status_path.parent
        run_dir.mkdir(parents=True, exist_ok=True)
        if spec.status_path.exists():
            spec.status_path.unlink()
        payload = json.dumps({
            "command": spec.command,
            "args": list(spec.args),
            "use_shell": spec.use_shell,
            "cwd": spec.cwd,
            "env": dict(spec.env),
            "stdout_path": str(spec.stdout_path),
            "stderr_path": str(spec.stderr_path),
        }).encode()
        # the launcher's own output, if any (it only writes there when something is broken)
        with open(run_dir / "launcher.log", "ab") as log:
            proc = subprocess.Popen(
                [self._python, "-m", "ml_task_scheduler.launcher", str(spec.status_path)],
                cwd="/",
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        assert proc.stdin is not None
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except BrokenPipeError:  # pragma: no cover - the launcher died at once; reap sees it
            pass
        self._children[proc.pid] = proc
        # start_new_session makes the launcher a session and group leader: pid == pgid == sid
        return LaunchedProcess(pgid=proc.pid)

    def _reap(self) -> None:
        """Wait on our own exited launchers so they do not linger as zombies."""
        for pid, proc in list(self._children.items()):
            if proc.poll() is not None:
                del self._children[pid]

    def _processes(self) -> Iterator[ProcInfo]:
        try:
            names = os.listdir(self._proc_root)
        except OSError:
            return
        for name in names:
            if name.isdigit():
                info = read_proc_stat(self._proc_root, int(name))
                if info is not None:
                    yield info

    def session_processes(self, pgid: int) -> List[ProcInfo]:
        self._reap()
        return sorted(
            (p for p in self._processes() if p.session == pgid or p.pgrp == pgid),
            key=lambda p: p.pid,
        )

    def _members(self, pgid: int) -> List[int]:
        return [p.pid for p in self.session_processes(pgid) if p.state != "Z"]

    def is_alive(self, pgid: int) -> bool:
        return bool(self._members(pgid))

    def cmdline(self, pid: int) -> Optional[List[str]]:
        try:
            with open(os.path.join(self._proc_root, str(pid), "cmdline"), "rb") as f:
                data = f.read()
        except OSError:
            return None
        return [part.decode(errors="replace") for part in data.split(b"\0") if part]

    def uptime(self) -> Optional[float]:
        try:
            with open(os.path.join(self._proc_root, "uptime")) as f:
                return float(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def booted_at(self, now: float) -> Optional[float]:
        uptime, init = self.uptime(), read_proc_stat(self._proc_root, 1)
        if uptime is None or init is None:
            return None
        return now - uptime + init.start_seconds

    def signal_group(self, pgid: int, sig: int) -> None:
        """killpg reaches the process group; processes of the session that moved to a
        group of their own (all of them, if killpg failed) are signalled one by one, so
        each process gets `sig` once."""
        self._reap()
        try:
            os.killpg(pgid, sig)
            group_done = True
        except OSError:
            group_done = False
        for p in self.session_processes(pgid):
            if p.state != "Z" and not (group_done and p.pgrp == pgid):
                self.signal_pid(p.pid, sig)

    def session_of(self, pid: int) -> Optional[int]:
        info = read_proc_stat(self._proc_root, pid)
        return info.session if info else None

    def pid_alive(self, pid: int) -> bool:
        self._reap()
        info = read_proc_stat(self._proc_root, pid)
        return info is not None and info.state != "Z"

    def signal_pid(self, pid: int, sig: int) -> None:
        try:
            os.kill(pid, sig)
        except OSError:
            pass
