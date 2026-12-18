"""Domain objects shared by all components. Timestamps are unix epoch seconds."""

import enum
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class TaskState(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_STATES


TERMINAL_STATES = frozenset({TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED})


class RunStatus(str, enum.Enum):
    """Lifecycle of one attempt. STARTING: GPUs booked, process not launched yet."""

    STARTING = "starting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    LAUNCH_ERROR = "launch_error"
    LOST = "lost"
    """The process group is gone and no exit status was recorded; `message` says why, if
    known (HOST_RESTARTED)."""

    @property
    def is_terminal(self) -> bool:
        return self not in (RunStatus.STARTING, RunStatus.RUNNING)


HOST_RESTARTED = "killed by a host restart"
"""Message of a LOST run that started before this host (or container) did."""


class KillReason(str, enum.Enum):
    TIMEOUT = "timeout"
    CANCEL = "cancel"
    STALL = "stall"


ON_STALL_ACTIONS = ("notify", "kill")
"""What `Task.on_stall` may be."""


@dataclass
class TaskRun:
    """One attempt at running a task: process ids, timing, how it ended, where output went."""

    task_id: int
    attempt: int
    hostname: str
    gpus: List[int] = field(default_factory=list)
    status: RunStatus = RunStatus.STARTING
    run_id: Optional[int] = None
    pid: Optional[int] = None
    """The user's process (the launcher's child)."""
    pgid: Optional[int] = None
    """The launcher: process group and session leader of everything the task starts."""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    exit_code: Optional[int] = None
    signal: Optional[str] = None
    """Name of the signal that killed the user's process, e.g. SIGKILL."""
    core_dumped: bool = False
    term_sent_at: Optional[float] = None
    kill_sent_at: Optional[float] = None
    kill_reason: Optional[KillReason] = None
    """Set when the scheduler signalled the task; None for anything else (external kill)."""
    oom_suspected: bool = False
    max_rss: Optional[int] = None
    """Bytes, from wait4: the user's process and the descendants it waited for."""
    user_cpu_s: Optional[float] = None
    sys_cpu_s: Optional[float] = None
    stdout_path: Optional[str] = None
    stderr_path: Optional[str] = None
    stdout_size: Optional[int] = None
    stderr_size: Optional[int] = None
    stdout_tail: Optional[str] = None
    stderr_tail: Optional[str] = None
    message: Optional[str] = None
    stall_noticed_at: Optional[float] = None
    """When the scheduler found this run stalled (no output, idle); None if it is not."""

    @property
    def merged_output(self) -> bool:
        """stdout and stderr go to the same file."""
        return self.stdout_path is not None and self.stdout_path == self.stderr_path

    def runtime(self, now: float) -> Optional[float]:
        if self.start_time is None:
            return None
        return (self.end_time or now) - self.start_time

    @property
    def result(self) -> str:
        """One line on how the attempt ended (or that it has not)."""
        if self.status == RunStatus.LAUNCH_ERROR:
            return self.message or "launch error"
        if self.signal:
            text = f"killed by {self.signal}" + (" (core dumped)" if self.core_dumped else "")
            if self.kill_reason is not None:
                text += f", sent by scheduler ({self.kill_reason.value})"
            elif self.oom_suspected:
                text += ", likely the OOM killer"
            return text
        if self.exit_code is not None:
            text = f"exit code {self.exit_code}"
            if self.status == RunStatus.TIMED_OUT:
                text += " after timeout"
            return text
        if self.status == RunStatus.LOST:
            return "lost: " + (self.message or "process gone, exit status unknown")
        if self.status == RunStatus.CANCELLED:
            return "cancelled"
        if self.status == RunStatus.TIMED_OUT:
            return "timed out"
        return self.status.value

    @property
    def short_result(self) -> str:
        """Compact form for tables: exit 0, SIGKILL, timeout, lost, ..."""
        if self.status == RunStatus.TIMED_OUT:
            return "timeout"
        if self.signal:
            return self.signal
        if self.exit_code is not None:
            return f"exit {self.exit_code}"
        if self.status.is_terminal:
            return self.status.value
        return "-"


@dataclass
class Task:
    """What to run (the spec, fixed at submission) plus a summary of where it stands."""

    command: str
    """Program to exec, or the script for `bash -c` when `use_shell`."""
    num_gpus: int
    cwd: str
    hostname: str
    submitted_at: float
    args: List[str] = field(default_factory=list)
    use_shell: bool = False
    env: Optional[Dict[str, str]] = None
    timeout: Optional[float] = None
    stdout_path: Optional[str] = None
    """Path template ({id}, {attempt}, {host}); None means the default under <home>/logs."""
    stderr_path: Optional[str] = None
    cancellable: bool = False
    """A tag: the owner says anyone may cancel it (any task can be cancelled by anyone)."""
    retries: int = 0
    force: bool = False
    """`--now`: start on `gpu_ids` as soon as no other task has booked them: no idle check and no
    queue order. A forced task without gpu_ids takes any unbooked GPUs."""
    gpu_ids: List[int] = field(default_factory=list)
    """The GPUs the task may use: a forced task runs on exactly these; a queued task waits
    for `num_gpus` of them (its GPU scope). Empty: any GPU."""
    mem_mib: Optional[float] = None
    """GPU memory the task needs on each of its GPUs (`--mem`): it may start on a GPU that
    other people also use, if that much has stayed free. None: it needs whole idle GPUs."""
    stall_minutes: Optional[float] = None
    """Minutes without output (while the process tree is idle) after which the task counts as
    stalled; None: the config's `stall_minutes`; 0: never."""
    on_stall: str = "notify"
    """What the scheduler does with a stalled run: "notify" (one alert, it keeps running) or
    "kill" (alert, then stop it; it runs again if it has retries left)."""
    serial_group: Optional[str] = None
    """Tasks sharing a serial group run one at a time, in submission order."""
    submitted_by: Optional[str] = None
    """Owner as given at submission (--owner); None means not given (see owner.py)."""
    state: TaskState = TaskState.PENDING
    task_id: Optional[int] = None
    attempt: int = 0
    """Number of runs started so far."""
    cancel_requested_at: Optional[float] = None
    cancel_requested_by: Optional[str] = None
    message: Optional[str] = None
    """Task-level note, e.g. "cancelled before start"; how a run ended is on the run."""
    finished_at: Optional[float] = None
    """When the task reached a terminal state."""
    updated_at: Optional[float] = None
    """Last `tsched update`."""
    restarts: int = 0
    """Runs killed by a host restart and run again; they do not count against `retries`."""
    resubmit_of: Optional[int] = None
    """The task this one was copied from by `tsched resubmit`."""
    queue_key: Optional[float] = None
    """Place in the queue (smaller starts first): `submitted_at` unless the owner moved the
    task among their own (`tsched update --first`, ...). None until stored: the queue then uses
    `submitted_at`."""
    run_as: Optional[str] = None
    """Unix account the task runs as, verified when it was submitted (the gateway's peer);
    None: the coordinator's own account."""
    run: Optional[TaskRun] = None
    """The latest run, loaded by the repository."""

    @property
    def queue_place(self) -> float:
        return self.submitted_at if self.queue_key is None else self.queue_key

    @property
    def retries_left(self) -> bool:
        return self.attempt - self.restarts <= self.retries

    @property
    def max_attempts(self) -> int:
        """Runs the task may have: the first, `retries`, and one per host restart."""
        return self.retries + 1 + self.restarts

    @property
    def exclusive(self) -> bool:
        """Needs whole idle GPUs (no `--mem`)."""
        return self.mem_mib is None

    @property
    def gpu_label(self) -> str:
        """'now on 4,5' (forced), 'only on 4,5' (scoped), 'now' (forced, any unbooked GPU),
        or '' for a task that may run on any GPU."""
        ids = ",".join(map(str, self.gpu_ids))
        if self.force:
            return f"now on {ids}" if ids else "now"
        return f"only on {ids}" if ids else ""

    @property
    def mem_label(self) -> str:
        """'40G/gpu' for a task that shares GPUs, 'whole gpu' for one that needs idle GPUs."""
        if self.mem_mib is None:
            return "whole gpu"
        gib = self.mem_mib / 1024
        return f"{gib:.0f}G/gpu" if gib == int(gib) else f"{gib:.1f}G/gpu"

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_requested_at is not None

    @property
    def display_command(self) -> str:
        if self.use_shell:
            return self.command + (" -- " + shlex.join(self.args) if self.args else "")
        return shlex.join([self.command, *self.args])

    @property
    def current_run(self) -> Optional[TaskRun]:
        """The latest run, unless the task is pending again for a retry."""
        return None if self.state == TaskState.PENDING else self.run

    @property
    def assigned_gpus(self) -> List[int]:
        run = self.current_run
        return list(run.gpus) if run else []

    @property
    def pid(self) -> Optional[int]:
        run = self.current_run
        return run.pid if run else None

    @property
    def pgid(self) -> Optional[int]:
        run = self.current_run
        return run.pgid if run else None

    @property
    def started_at(self) -> Optional[float]:
        run = self.current_run
        return run.start_time if run else None

    def runtime(self, now: float) -> Optional[float]:
        run = self.current_run
        return run.runtime(now) if run else None


@dataclass(frozen=True)
class RunSample:
    """Periodic observation of a running task's process tree and output files."""

    run_id: int
    ts: float
    nproc: int
    n_running: int
    n_sleeping: int
    n_dstate: int
    n_zombie: int
    cpu_pct: Optional[float]
    """Summed over the tree, so 400 means four busy cores; None on the first sample."""
    rss_bytes: int
    gpu_mem_mib: Optional[float]
    """Memory used on the run's GPUs (whole GPUs, which are booked exclusively)."""
    gpu_util: Optional[float]
    stdout_bytes: Optional[int]
    stderr_bytes: Optional[int]
    """None when stderr goes to the stdout file."""
    last_output_at: Optional[float]


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    user: Optional[str]
    """Unix account running the process; None if not visible (e.g. in a container)."""
    used_mem_mib: float


@dataclass(frozen=True)
class GpuSnapshot:
    """One instantaneous reading of one GPU."""

    index: int
    uuid: str
    util: float
    mem_used_mib: float
    mem_total_mib: float
    processes: Tuple[GpuProcess, ...] = ()


@dataclass(frozen=True)
class GpuRecord:
    """Per-minute aggregate of one GPU, as stored in `gpu_history`."""

    hostname: str
    gpu_index: int
    gpu_uuid: str
    ts: float
    util_mean: float
    util_max: float
    mem_used_mean: float
    mem_used_max: float
    mem_total: float
    processes: Tuple[GpuProcess, ...] = ()


@dataclass(frozen=True)
class Booking:
    hostname: str
    gpu_index: int
    task_id: int
    booked_at: float
    released_at: Optional[float] = None


class PruneAction(str, enum.Enum):
    REPORTED = "reported"
    KILLED = "killed"
    FORCE_KILLED = "force_killed"


@dataclass(frozen=True)
class PruneLogEntry:
    hostname: str
    ts: float
    gpu_index: int
    pid: int
    user: Optional[str]
    idle_minutes: float
    action: PruneAction
