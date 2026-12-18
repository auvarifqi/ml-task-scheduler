"""The host side of remote scheduling: `python -m ml_task_scheduler.agent`, one JSON request on
stdin, one JSON reply on stdout.

The coordinator runs it over SSH (remote.py) to read GPUs, start tasks through the launcher
and watch or signal their processes on that host. It keeps no state: tasks run detached
under the launcher, which records how they end in their status file on the host.

Request: {"op": NAME, ...arguments}. Reply: {"ok": true, "result": ...} or
{"ok": false, "error": "..."}.
"""

import dataclasses
import getpass
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TextIO

from ml_task_scheduler.process import LaunchSpec, PosixProcessManager, ProcessManager


def _gpus(args: Mapping[str, Any], pm: ProcessManager) -> Any:  # pragma: no cover - driver
    from ml_task_scheduler.gpu import NvmlGpuReader

    reader = NvmlGpuReader()
    try:
        return [dataclasses.asdict(s) for s in reader.read()]
    finally:
        reader.close()


def _launch(args: Mapping[str, Any], pm: ProcessManager) -> Any:
    spec = LaunchSpec(
        command=args["command"], args=args.get("args", []), use_shell=args["use_shell"],
        cwd=args["cwd"], env=args["env"], stdout_path=Path(args["stdout_path"]),
        stderr_path=Path(args["stderr_path"]), status_path=Path(args["status_path"]),
    )
    return pm.launch(spec).pgid


def _file_info(args: Mapping[str, Any], pm: ProcessManager) -> Any:
    info = pm.file_info(args.get("path"))
    return None if info is None else [info.size, info.mtime]


OPS: Dict[str, Callable[[Mapping[str, Any], ProcessManager], Any]] = {
    "ping": lambda a, pm: {"time": time.time(), "python": sys.version.split()[0]},
    "gpus": _gpus,
    "launch": _launch,
    "is_alive": lambda a, pm: pm.is_alive(a["pgid"]),
    "session_processes": lambda a, pm: [list(p) for p in pm.session_processes(a["pgid"])],
    "cmdline": lambda a, pm: pm.cmdline(a["pid"]),
    "uptime": lambda a, pm: pm.uptime(),
    "booted_at": lambda a, pm: pm.booted_at(a["now"]),
    "signal_group": lambda a, pm: pm.signal_group(a["pgid"], a["sig"]),
    "session_of": lambda a, pm: pm.session_of(a["pid"]),
    "pid_alive": lambda a, pm: pm.pid_alive(a["pid"]),
    "signal_pid": lambda a, pm: pm.signal_pid(a["pid"], a["sig"]),
    "read_status": lambda a, pm: pm.read_status(a["path"]),
    "read_tail": lambda a, pm: list(pm.read_tail(a.get("path"), a["max_bytes"])),
    "file_info": _file_info,
    "is_dir": lambda a, pm: pm.is_dir(a["path"]),
    "output_problem": lambda a, pm: pm.output_problem(a["path"]),
    "whoami": lambda a, pm: getpass.getuser(),
}

# Path arguments may start with ~: the home of the account the agent runs as, on its host
# (other users' task files live in their own homes).
PATH_ARGS = ("path", "cwd", "stdout_path", "stderr_path", "status_path")


def _expand(request: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: os.path.expanduser(v) if k in PATH_ARGS and isinstance(v, str) else v
            for k, v in request.items()}


def handle(request: Mapping[str, Any], pm: ProcessManager) -> Dict[str, Any]:
    op = OPS.get(str(request.get("op")))
    if op is None:
        return {"ok": False, "error": f"unknown op {request.get('op')!r}"}
    try:
        return {"ok": True, "result": op(_expand(request), pm)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: Optional[Sequence[str]] = None, stdin: TextIO = sys.stdin,
         stdout: TextIO = sys.stdout, pm: Optional[ProcessManager] = None) -> int:
    try:
        request = json.load(stdin)
    except ValueError as exc:
        reply: Dict[str, Any] = {"ok": False, "error": f"bad request: {exc}"}
    else:
        reply = handle(request, pm or PosixProcessManager())
    stdout.write(json.dumps(reply) + "\n")
    return 0 if reply["ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
