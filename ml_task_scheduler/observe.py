"""Observing running tasks: process-tree samples, output files, stall detection."""

import os
from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.models import GpuRecord, RunSample, Task, TaskRun
from ml_task_scheduler.process import ProcInfo


@dataclass(frozen=True)
class FileInfo:
    size: int
    mtime: float


def file_info(path: Optional[str]) -> Optional[FileInfo]:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return FileInfo(st.st_size, st.st_mtime)


def read_tail(path: Optional[str], max_bytes: int) -> Tuple[Optional[int], Optional[str]]:
    """(size, last `max_bytes` decoded) of a file; (None, None) if it cannot be read.

    A tail that starts mid-line drops that partial first line.
    """
    if not path:
        return None, None
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = max(0, size - max_bytes)
            f.seek(start)
            data = f.read(max_bytes)
    except OSError:
        return None, None
    if start > 0:
        newline = data.find(b"\n")
        if 0 <= newline < len(data) - 1:
            data = data[newline + 1:]
    return size, data.decode(errors="replace")


def tail_lines(text: Optional[str], lines: int) -> str:
    if not text:
        return ""
    return "\n".join(text.rstrip("\n").split("\n")[-lines:])


def make_sample(
    run: TaskRun,
    procs: Sequence[ProcInfo],
    now: float,
    previous_cpu: Optional[Tuple[float, float]],
    gpu_latest: Mapping[int, GpuRecord],
    files: Optional[Callable[[Optional[str]], Optional[FileInfo]]] = None,
) -> Tuple[RunSample, float]:
    """A sample of `run` and the tree's total CPU seconds (for the next sample's CPU %).

    `previous_cpu`: (ts, cpu seconds) of the previous sample. Processes that exited since
    take their CPU time with them, so the rate is clamped at 0. `files` reads output file
    sizes on the run's host (default: this machine).
    """
    files = files or file_info
    assert run.run_id is not None
    states = [p.state for p in procs]
    cpu_total = sum(p.cpu_seconds for p in procs if p.state != "Z")
    cpu_pct = None
    if previous_cpu is not None and now > previous_cpu[0]:
        cpu_pct = max(0.0, (cpu_total - previous_cpu[1]) / (now - previous_cpu[0]) * 100)
    records = [gpu_latest[g] for g in run.gpus if g in gpu_latest]
    out = files(run.stdout_path)
    err = None if run.merged_output else files(run.stderr_path)
    written = [f for f in (out, err) if f is not None and f.size > 0]
    sample = RunSample(
        run_id=run.run_id,
        ts=now,
        nproc=sum(1 for s in states if s != "Z"),
        n_running=states.count("R"),
        n_sleeping=sum(1 for s in states if s in ("S", "I")),
        n_dstate=states.count("D"),
        n_zombie=states.count("Z"),
        cpu_pct=cpu_pct,
        rss_bytes=sum(p.rss_bytes for p in procs if p.state != "Z"),
        gpu_mem_mib=sum(r.mem_used_max for r in records) if records else None,
        gpu_util=sum(r.util_mean for r in records) / len(records) if records else None,
        stdout_bytes=out.size if out else None,
        stderr_bytes=err.size if err else None,
        last_output_at=max(f.mtime for f in written) if written else None,
    )
    return sample, cpu_total


def latest_gpu_records(history: Iterable[GpuRecord], since: float) -> Mapping[int, GpuRecord]:
    latest = {}
    for r in history:
        if r.ts >= since and (r.gpu_index not in latest or r.ts > latest[r.gpu_index].ts):
            latest[r.gpu_index] = r
    return latest


def recent_gpus(history: Iterable[GpuRecord], since: float) -> FrozenSet[int]:
    """The GPUs with telemetry since `since`: the GPUs of the host, empty if unknown."""
    return frozenset(latest_gpu_records(history, since))


def stall_minutes_of(task: Task, default: float) -> float:
    """The task's stall limit in minutes: its own (`--stall`), else `default`; 0: never."""
    return default if task.stall_minutes is None else task.stall_minutes


def quiet_seconds(run: TaskRun, sample: RunSample, now: float) -> float:
    """Seconds since the run last wrote output (since it started, if it wrote none)."""
    assert run.start_time is not None
    return now - max(sample.last_output_at or run.start_time, run.start_time)


def is_stalled(
    run: Optional[TaskRun], sample: Optional[RunSample], now: float, stall_minutes: float,
    idle_pct: float = 5.0, shared_gpu: bool = False,
) -> bool:
    """No output for `stall_minutes` (counting from the start if there was none yet), and
    CPU (and GPU) utilisation below `idle_pct` in the latest sample. 0 minutes: never.

    `shared_gpu`: the task shares its GPUs with other people's jobs (`--mem`), so the GPU
    utilisation (read for the whole device) says nothing about the task and only its CPU is
    looked at. A process driving a GPU keeps a core busy, so a working task does not pass
    as idle; one deadlocked on a lock (e.g. a forked DataLoader worker) does."""
    if stall_minutes <= 0:
        return False
    if run is None or sample is None or run.start_time is None or sample.cpu_pct is None:
        return False
    if quiet_seconds(run, sample, now) < stall_minutes * 60:
        return False
    if sample.cpu_pct >= idle_pct:
        return False
    return shared_gpu or sample.gpu_util is None or sample.gpu_util < idle_pct
