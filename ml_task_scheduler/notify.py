"""Task lifecycle notifications: what is said about an event (`Note`) and the interface
that sends it. The providers in messaging/ (Slack, Lark) render notes as messages."""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ml_task_scheduler.durations import format_duration
from ml_task_scheduler.heartbeat import Heartbeat
from ml_task_scheduler.models import HOST_RESTARTED, RunSample, Task, TaskRun, TaskState
from ml_task_scheduler.observe import tail_lines
from ml_task_scheduler.owner import owner_label
from ml_task_scheduler.policy import queue_order

MAX_COMMAND_CHARS = 500
MAX_QUEUE_LINES = 30
TAIL_LINES = 15
MAX_TAIL_CHARS = 1500
QUEUE_COMMAND_CHARS = 90


@dataclass
class Note:
    """One notification: a title, field lines, an optional block (queue / output tail)."""

    kind: str
    """registered, launched, succeeded, failed, cancelled, retry; started or restarted (the
    scheduler)."""
    title: str
    lines: List[str]
    block_title: Optional[str] = None
    block: str = ""
    task: Optional[Task] = field(default=None, repr=False)
    mentions: List[str] = field(default_factory=list)
    """Owners to @, besides the owner of a failed `task`."""

    @property
    def text(self) -> str:
        parts = [f"[tsched] {self.title}", *self.lines]
        if self.block.strip():
            parts += [f"--- {self.block_title} ---" if self.block_title else "", self.block]
        return "\n".join(parts)


class Notifier:
    def task_submitted(self, task: Task, queue: Sequence[Task]) -> None:
        """`queue` holds the running and pending tasks, including `task`."""
        raise NotImplementedError

    def task_launched(self, task: Task) -> None:
        raise NotImplementedError

    def task_finished(self, task: Task) -> None:
        """`task` is in its post-exit state with the run that ended as `task.run`. A
        PENDING state means the task was requeued for a retry."""
        raise NotImplementedError

    def scheduler_started(self, start: "SchedulerStart") -> None:
        raise NotImplementedError

    def task_stalled(self, task: Task, sample: RunSample, quiet_seconds: float,
                     stall_minutes: float, killing: bool) -> None:
        """`task` (running) has written nothing for `quiet_seconds` (its limit: `stall_minutes`)
        while its processes sat idle; `killing`: the scheduler is stopping it (`--on-stall kill`)."""

    def task_recovered(self, task: Task, stalled_for: float) -> None:
        """A task reported stalled wrote output again, `stalled_for` seconds after the report."""


@dataclass
class SchedulerStart:
    """What a starting scheduler found: its previous heartbeat, and the tasks that ended
    while it was down, settled by `Scheduler.reconcile`."""

    now: float
    previous: Optional[Heartbeat]
    booted_at: Optional[float]
    """When this host (or container) started."""
    settled: List[Task]


def _owner_lines(task: Task) -> List[str]:
    owner = owner_label(task)
    return [f"owner: {owner}"] if owner else []


def _command_line(task: Task) -> str:
    command = task.display_command
    if len(command) > MAX_COMMAND_CHARS:
        command = command[:MAX_COMMAND_CHARS] + "..."
    return f"command: {command}"


def _gpus(task: Task) -> str:
    return ",".join(str(g) for g in task.assigned_gpus) or "none"


def shorten_middle(text: str, width: int) -> str:
    """Collapse whitespace and cut the middle, keeping the end (e.g. a config path)."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    head = width // 3
    return text[:head] + "…" + text[len(text) - (width - head - 1):]


def _queue_line(task: Task, new_id: Optional[int]) -> str:
    if task.state == TaskState.RUNNING:
        gpus = f"gpus [{_gpus(task)}]"
    else:
        gpus = f"{task.num_gpus} gpu{'' if task.num_gpus == 1 else 's'}"
    parts = [f"#{task.task_id}", task.state.value, gpus]
    owner = owner_label(task)
    if owner:
        parts.append(owner)
    if task.serial_group:
        parts.append(f"[{task.serial_group}]")
    parts.append(shorten_middle(task.display_command, QUEUE_COMMAND_CHARS))
    return "  " + "  ".join(parts) + ("  ← new" if task.task_id == new_id else "")


def format_submitted(task: Task, queue: Sequence[Task], hostname: str) -> Note:
    running = [t for t in queue if t.state == TaskState.RUNNING]
    pending = queue_order(t for t in queue if t.state == TaskState.PENDING)
    ordered = running + pending
    shown = ordered[:MAX_QUEUE_LINES]
    settings = [f"gpus: {task.num_gpus}{f' ({task.gpu_label})' if task.gpu_label else ''}"
                + (f" · {task.mem_label}" if task.mem_mib is not None else "")]
    if task.cancellable:
        settings.append("cancellable")
    if task.serial_group:
        settings.append(f"serial group: {task.serial_group}")
    if task.timeout:
        settings.append(f"timeout: {format_duration(task.timeout)}")
    return Note(
        "registered", f"task {task.task_id} registered on {hostname}",
        [*_owner_lines(task), *([f"resubmit of task {task.resubmit_of}"]
                                if task.resubmit_of is not None else []),
         " · ".join(settings), f"cwd: {task.cwd}", _command_line(task)],
        f"queue now: {len(running)} running, {len(pending)} pending (in start order)",
        "\n".join([
            *(_queue_line(t, task.task_id) for t in shown),
            *([f"  … and {len(ordered) - len(shown)} more"] if len(ordered) > len(shown) else []),
        ]),
        task,
    )


def format_launch(task: Task, hostname: str) -> Note:
    note = Note("launched", f"task {task.task_id} launched on {hostname}", [
        *_owner_lines(task),
        f"gpus: [{_gpus(task)}]" + (f" · {task.mem_label}" if task.mem_mib else ""),
        *([f"serial group: {task.serial_group}"] if task.serial_group else []),
        f"cwd: {task.cwd}",
        _command_line(task),
    ], task=task)
    return _with_output(note, task.run) if task.run else note


def _with_output(note: Note, run: TaskRun) -> Note:
    """Add the paths of the run's output and the last lines of stderr (stdout if it is
    empty)."""
    if run.merged_output:
        note.lines.append(f"output: {run.stdout_path}")
    else:
        note.lines += [f"stdout: {run.stdout_path or '-'}", f"stderr: {run.stderr_path or '-'}"]
    name, tail = "stderr", run.stderr_tail
    if not (tail or "").strip():
        name, tail = ("output" if run.merged_output else "stdout"), run.stdout_tail
    text = tail_lines(tail, TAIL_LINES)
    if len(text) > MAX_TAIL_CHARS:
        text = "…" + text[len(text) - MAX_TAIL_CHARS:]
    if text.strip():
        note.block_title, note.block = f"last lines of {name}", text
    return note


def format_finish(task: Task, hostname: str) -> Note:
    """`task` comes with the run that just ended; PENDING means it will be retried."""
    run = task.run
    retry = task.state == TaskState.PENDING
    kind = "retry" if retry else task.state.value
    status = "exited, will retry" if retry else task.state.value
    if run is None:
        return Note(kind, f"task {task.task_id} {status} on {hostname}", [], task=task)
    runtime = None if run.end_time is None else run.runtime(run.end_time)
    attempt = (f" (attempt {run.attempt}/{task.max_attempts})" if task.max_attempts > 1
               else "")
    note = Note(kind, f"task {task.task_id} {status} on {hostname}{attempt}", [
        *_owner_lines(task),
        f"result: {run.result}" + (f" · {run.message}" if run.message and run.message not in
                                   run.result else ""),
        f"runtime: {format_duration(runtime)}",
        f"gpus: [{','.join(str(g) for g in run.gpus) or 'none'}]",
        f"cwd: {task.cwd}",
        _command_line(task),
    ], task=task)
    return _with_output(note, run)


def _when(ts: float) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(ts))


def _settled_line(task: Task) -> str:
    run = task.run
    if task.state == TaskState.PENDING:
        how = (f"killed by the host restart, runs again (attempt {task.attempt + 1}/"
               f"{task.max_attempts})" if run and run.message == HOST_RESTARTED
               else f"{run.result if run else 'ended'}, will retry")
    else:
        how = f"{task.state.value}: {run.result}" if run else task.state.value
    parts = [f"#{task.task_id}", owner_label(task) or "-", how,
             shorten_middle(task.display_command, QUEUE_COMMAND_CHARS)]
    return "  " + "  ".join(parts)


def format_started(start: SchedulerStart, hostname: str) -> Note:
    """The scheduler started: how long it was down, whether the host restarted, and what
    happened to the tasks that were running."""
    prev, now = start.previous, start.now
    lines = []
    clean = prev is not None and prev.stopped_at is not None
    if prev is None:
        title = f"scheduler started on {hostname}"
        lines.append("no record of an earlier run")
    else:
        down_since = prev.stopped_at if prev.stopped_at is not None else prev.last_seen
        down = format_duration(max(0.0, now - down_since))
        title = f"scheduler {'started' if clean else 'back'} on {hostname} after {down}"
        lines.append(f"stopped normally at {_when(down_since)}" if clean else
                     f"last seen {_when(down_since)}; it did not stop normally")
    if start.booted_at is not None and prev is not None and start.booted_at > prev.last_seen:
        # Split the gap: the host was down, then up without a scheduler until someone started it.
        lines.append(f"host back at {_when(start.booted_at)}, "
                     f"{format_duration(start.booted_at - prev.last_seen)} after it was last seen; "
                     f"the scheduler started {format_duration(now - start.booted_at)} later")
    settled = sorted(start.settled, key=lambda t: t.task_id or 0)
    again = sum(t.state == TaskState.PENDING for t in settled)
    if settled:
        counts = [f"{again} run again"] if again else []
        for state in (TaskState.FAILED, TaskState.SUCCEEDED, TaskState.CANCELLED):
            n = sum(t.state == state for t in settled)
            if n:
                counts.append(f"{n} {state.value}")
        lines.append(f"tasks that ended while it was down: {', '.join(counts)}")
    mentions = []
    for task in settled:
        owner = owner_label(task)
        if owner and task.state != TaskState.SUCCEEDED and owner not in mentions:
            mentions.append(owner)
    return Note(
        "started" if clean or (prev is None and not settled) else "restarted", title, lines,
        "tasks" if settled else None, "\n".join(_settled_line(t) for t in settled),
        mentions=mentions,
    )


def format_stalled(task: Task, sample: RunSample, quiet_seconds: float, stall_minutes: float,
                   killing: bool, hostname: str) -> Note:
    """A running task stopped writing output and its processes are idle: likely hung."""
    run = task.run
    assert run is not None
    if killing:
        retry = (f", it runs again (attempt {task.attempt + 1}/{task.max_attempts})"
                 if task.retries_left else ", no retries left")
        action = f"stopping it (--on-stall kill){retry}"
    else:
        action = (f"still running; stop it with `tsched cancel {task.task_id} --by NAME`, or let "
                  f"tsched do it next time with --on-stall kill")
    cpu = "-" if sample.cpu_pct is None else f"{sample.cpu_pct:.1f}%"
    note = Note("stalled", f"task {task.task_id} looks hung on {hostname}: no output for "
                           f"{format_duration(quiet_seconds)}", [
        *_owner_lines(task),
        f"limit: {format_duration(stall_minutes * 60)} without output · {action}",
        f"processes: {sample.nproc} ({sample.n_running} running, {sample.n_sleeping} sleeping, "
        f"{sample.n_dstate} in disk wait) · cpu {cpu}"
        + ("" if sample.gpu_util is None or task.mem_mib is not None
           else f" · gpu {sample.gpu_util:.0f}%"),
        f"gpus: [{_gpus(task)}]" + (f" · {task.mem_label}" if task.mem_mib else ""),
        f"runtime: {format_duration(run.runtime(sample.ts))}",
        f"cwd: {task.cwd}",
        _command_line(task),
    ], task=task)
    return _with_output(note, run)


def format_recovered(task: Task, stalled_for: float, hostname: str) -> Note:
    """A task reported stalled wrote output again, `stalled_for` seconds after the report."""
    return Note("recovered", f"task {task.task_id} is writing output again on {hostname}", [
        *_owner_lines(task),
        f"output resumed {format_duration(stalled_for)} after it was reported stalled",
        _command_line(task),
    ], task=task)
