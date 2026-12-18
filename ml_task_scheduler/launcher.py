"""Runs one task attempt: `python -m ml_task_scheduler.launcher <status file>`, spec on stdin.

The scheduler starts it as a session leader, so its pid is the task's pgid. It opens the
output files, forks and execs the user's command, waits for it and records how it ended
in the status file. The record is exact (exit code vs. killing signal, core dump, rusage)
and survives scheduler restarts. Standard library only: it starts for every task.

Status file (JSON, replaced atomically): `launcher_pid`; once the command runs `pid`,
`start_time`; when it ends `end_time`, `exit_code` or `signal` + `core_dumped`, `max_rss`
(bytes), `user_cpu_s`, `sys_cpu_s`, `oom_kills` (cgroup OOM kills meanwhile, None if
unknown); or `error` if the command could not be started.
"""

import json
import os
import signal
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

BASH = "/bin/bash"
LAUNCH_FAILED = 127
# Kept alive through the SIGTERM sent to the whole group on cancel / timeout, so the
# launcher can still record how its child ended. A caught (not ignored) signal is reset
# to its default by exec, so the user's command is not affected.
SURVIVE = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
# Python ignores these at startup; ignored signals stay ignored across exec.
RESTORE = (signal.SIGPIPE, signal.SIGXFSZ)


def build_argv(command: str, args: Sequence[str], use_shell: bool) -> List[str]:
    if use_shell:
        # $0 is "tsched", the args (exec-form tasks made by code, not the CLI) are $1...; with pipefail a
        # pipeline fails if any step fails, not only the last one
        return [BASH, "-o", "pipefail", "-c", command, "tsched", *args]
    return [command, *args]


def write_status(path: str, data: Mapping[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def read_status(path: str) -> Dict[str, Any]:
    """The status file's content, {} if missing or unreadable."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_key(path: str, key: str) -> Optional[int]:
    try:
        with open(path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return None


def read_oom_kills(proc_root: str = "/proc", cgroup_root: str = "/sys/fs/cgroup") -> Optional[int]:
    """OOM kills so far in this process's memory cgroup (v2 or v1), None if unknown."""
    try:
        with open(os.path.join(proc_root, "self", "cgroup")) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        rel = path.lstrip("/")
        found = None
        if hierarchy == "0" and controllers == "" and path:
            found = _read_key(os.path.join(cgroup_root, rel, "memory.events"), "oom_kill")
        elif "memory" in controllers.split(","):
            found = _read_key(os.path.join(cgroup_root, "memory", rel, "memory.oom_control"),
                              "oom_kill")
        if found is not None:
            return found
    return None


def signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"SIG{signum}"


def open_outputs(stdout_path: str, stderr_path: str) -> Tuple[int, int]:
    fds = {}
    for path in dict.fromkeys((stdout_path, stderr_path)):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fds[path] = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
    return fds[stdout_path], fds[stderr_path]


# Runs in the forked child, which leaves through exec or _exit (so coverage never sees it).
def _child(spec: Mapping[str, Any], out: int, err: int, errpipe: int) -> None:  # pragma: no cover
    step = "set up"
    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.dup2(out, 1)
        os.dup2(err, 2)
        for sig in SURVIVE + RESTORE:
            signal.signal(sig, signal.SIG_DFL)
        step = f"chdir to {spec['cwd']!r}"
        os.chdir(spec["cwd"])
        argv = build_argv(spec["command"], spec.get("args", []), spec.get("use_shell", False))
        step = f"exec {argv[0]!r}"
        os.execvpe(argv[0], argv, spec["env"])
    except BaseException as exc:
        try:
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            os.write(errpipe, f"cannot {step}: {reason}".encode())
        finally:
            os._exit(LAUNCH_FAILED)


def _read_all(fd: int) -> bytes:
    chunks = []
    while True:
        chunk = os.read(fd, 4096)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def launch(spec: Mapping[str, Any], status_path: str) -> int:
    """Run the command in `spec` to completion, recording it in `status_path`.

    Returns the command's exit code, 128 + n if it died from signal n, 127 if it could
    not be started.
    """
    status: Dict[str, Any] = {"launcher_pid": os.getpid()}
    oom_before = read_oom_kills()
    try:
        out, err = open_outputs(spec["stdout_path"], spec["stderr_path"])
    except OSError as exc:
        status.update(error=f"cannot open output file: {exc}", end_time=time.time())
        write_status(status_path, status)
        return LAUNCH_FAILED
    previous = {sig: signal.signal(sig, lambda signum, frame: None) for sig in SURVIVE}
    try:
        read_end, write_end = os.pipe()  # close-on-exec: EOF once exec succeeded
        pid = os.fork()
        if pid == 0:  # pragma: no cover - forked child
            _child(spec, out, err, write_end)
        os.close(write_end)
        for fd in {out, err}:
            os.close(fd)
        start = time.time()
        failure = _read_all(read_end)
        os.close(read_end)
        status.update(pid=pid, start_time=start)
        if failure:
            os.waitpid(pid, 0)
            status.update(error=failure.decode(errors="replace"), end_time=time.time())
            write_status(status_path, status)
            return LAUNCH_FAILED
        write_status(status_path, status)
        _, wstatus, usage = os.wait4(pid, 0)
        status["end_time"] = time.time()
        if os.WIFSIGNALED(wstatus):
            signum = os.WTERMSIG(wstatus)
            status.update(signal=signal_name(signum), core_dumped=os.WCOREDUMP(wstatus))
            code = 128 + signum
        else:
            code = os.WEXITSTATUS(wstatus)
            status["exit_code"] = code
        oom_after = read_oom_kills()
        status.update(
            max_rss=usage.ru_maxrss * 1024,  # KiB on Linux
            user_cpu_s=usage.ru_utime,
            sys_cpu_s=usage.ru_stime,
            oom_kills=None if oom_before is None or oom_after is None else oom_after - oom_before,
        )
        write_status(status_path, status)
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m ml_task_scheduler.launcher <status file>  (spec on stdin)",
              file=sys.stderr)
        return 2
    return launch(json.load(sys.stdin), argv[0])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
