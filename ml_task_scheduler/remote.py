"""Hosts reached over SSH: GPU readings and task processes, through `ml_task_scheduler.agent`.

Every call is one `ssh HOST python -m ml_task_scheduler.agent` with a JSON request; SSH
connection sharing (ControlMaster in `Config.ssh_options`) keeps that cheap. A failed call
raises RemoteError: the caller must not mistake an unreachable host for a dead task, so
the scheduler skips that host's cycle and tries again on the next one.
"""

import json
import shlex
import subprocess
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.config import HostConfig
from ml_task_scheduler.gpu import GpuReader
from ml_task_scheduler.models import GpuProcess, GpuSnapshot
from ml_task_scheduler.observe import FileInfo
from ml_task_scheduler.process import LaunchSpec, LaunchedProcess, ProcessManager, ProcInfo

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

# What a task on a remote host keeps of the submitter's environment: the rest (PATH, conda,
# virtualenvs, library paths) describes the machine it was submitted on. Activate the
# environment in the command instead: `source .venv/bin/activate && python train.py`.
PORTABLE_ENV = ("HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ",
                "WANDB_API_KEY", "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY", "HF_HOME",
                "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
REMOTE_PATH = "{home}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def remote_environment(env: Mapping[str, str]) -> Dict[str, str]:
    """The environment a task gets on a remote host: portable variables of the submitter's
    (`PORTABLE_ENV`, `LC_*`), and a plain PATH."""
    kept = {k: v for k, v in env.items() if k in PORTABLE_ENV or k.startswith("LC_")}
    kept["PATH"] = REMOTE_PATH.format(home=kept.get("HOME", "~"))
    return kept


class RemoteError(RuntimeError):
    pass


class Ssh:
    def __init__(self, host: HostConfig, options: Sequence[str], timeout: float,
                 run: Runner = subprocess.run, key: Optional[str] = None):
        """`key`: private key to use, and only it (the coordinator's)."""
        if host.ssh is None:
            raise ValueError(f"host {host.name} has no ssh target")
        self.host = host
        self._options = list(options)
        if key:
            self._options += ["-i", str(key), "-o", "IdentitiesOnly=yes"]
        self._timeout = timeout
        self._run = run

    @property
    def remote_command(self) -> str:
        cmd = f"{shlex.quote(self.host.python)} -m ml_task_scheduler.agent"
        if self.host.pythonpath:
            cmd = f"PYTHONPATH={shlex.quote(self.host.pythonpath)} {cmd}"
        return cmd

    def call(self, op: str, **args: Any) -> Any:
        request = json.dumps({"op": op, **args})
        argv = ["ssh", *self._options, str(self.host.ssh), self.remote_command]
        try:
            proc = self._run(argv, input=request, capture_output=True, text=True,
                             timeout=self._timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RemoteError(f"{self.host.name}: ssh failed: {exc}") from None
        lines = proc.stdout.strip().splitlines()
        try:
            reply = json.loads(lines[-1]) if lines else None
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            detail = (proc.stderr.strip().splitlines() or [f"exit code {proc.returncode}"])[-1]
            raise RemoteError(f"{self.host.name}: {op}: {detail}")
        if not reply.get("ok"):
            raise RemoteError(f"{self.host.name}: {op}: {reply.get('error')}")
        return reply.get("result")


class RemoteGpuReader(GpuReader):
    def __init__(self, ssh: Ssh):
        self._ssh = ssh

    def read(self) -> List[GpuSnapshot]:
        return [
            GpuSnapshot(
                index=g["index"], uuid=g["uuid"], util=g["util"],
                mem_used_mib=g["mem_used_mib"], mem_total_mib=g["mem_total_mib"],
                processes=tuple(GpuProcess(p["pid"], p["user"], p["used_mem_mib"])
                                for p in g.get("processes", [])),
            )
            for g in self._ssh.call("gpus")
        ]


class RemoteProcessManager(ProcessManager):
    """Task processes on a remote host. Paths are paths on that host."""

    def __init__(self, ssh: Ssh):
        self._ssh = ssh

    def launch(self, spec: LaunchSpec) -> LaunchedProcess:
        pgid = self._ssh.call(
            "launch", command=spec.command, args=list(spec.args), use_shell=spec.use_shell,
            cwd=spec.cwd, env=dict(spec.env), stdout_path=str(spec.stdout_path),
            stderr_path=str(spec.stderr_path), status_path=str(spec.status_path))
        return LaunchedProcess(pgid=int(pgid))

    def is_alive(self, pgid: int) -> bool:
        return bool(self._ssh.call("is_alive", pgid=pgid))

    def session_processes(self, pgid: int) -> List[ProcInfo]:
        return [ProcInfo(*p) for p in self._ssh.call("session_processes", pgid=pgid)]

    def cmdline(self, pid: int) -> Optional[List[str]]:
        return self._ssh.call("cmdline", pid=pid)

    def uptime(self) -> Optional[float]:
        return self._ssh.call("uptime")

    def booted_at(self, now: float) -> Optional[float]:
        return self._ssh.call("booted_at", now=now)

    def signal_group(self, pgid: int, sig: int) -> None:
        self._ssh.call("signal_group", pgid=pgid, sig=int(sig))

    def session_of(self, pid: int) -> Optional[int]:
        return self._ssh.call("session_of", pid=pid)

    def pid_alive(self, pid: int) -> bool:
        return bool(self._ssh.call("pid_alive", pid=pid))

    def signal_pid(self, pid: int, sig: int) -> None:
        self._ssh.call("signal_pid", pid=pid, sig=int(sig))

    def read_status(self, path: str) -> Dict[str, Any]:
        result = self._ssh.call("read_status", path=path)
        return result if isinstance(result, dict) else {}

    def read_tail(self, path: Optional[str], max_bytes: int
                  ) -> Tuple[Optional[int], Optional[str]]:
        if not path:
            return None, None
        size, text = self._ssh.call("read_tail", path=path, max_bytes=max_bytes)
        return size, text

    def file_info(self, path: Optional[str]) -> Optional[FileInfo]:
        if not path:
            return None
        result = self._ssh.call("file_info", path=path)
        return None if result is None else FileInfo(result[0], result[1])

    def is_dir(self, path: str) -> bool:
        return bool(self._ssh.call("is_dir", path=path))

    def output_problem(self, path: str) -> Optional[str]:
        return self._ssh.call("output_problem", path=path)

    def whoami(self) -> str:
        return str(self._ssh.call("whoami"))
