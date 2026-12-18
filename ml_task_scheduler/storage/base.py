"""Storage interfaces. Components depend on these, never on a concrete backend.

Every repository is bound to one host: reads are filtered by its name and writes are
tagged with it. All hosts share one database; tasks that may run on any host belong to
the pool host (config.POOL) until a host's scheduler claims them (`start_task`).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.models import (
    Booking,
    GpuRecord,
    PruneLogEntry,
    RunSample,
    Task,
    TaskRun,
    TaskState,
)


class TaskRepository(ABC):
    @abstractmethod
    def add_task(self, task: Task) -> Task:
        """Insert a new task and return it with `task_id` set. Its `queue_key` is its queue
        place, made distinct from the other tasks' (just after any equal one)."""

    @abstractmethod
    def get_task(self, task_id: int) -> Optional[Task]:
        """The task with its latest run, output tails included."""

    @abstractmethod
    def list_tasks(
        self, states: Optional[Iterable[TaskState]] = None, limit: Optional[int] = None
    ) -> List[Task]:
        """Tasks ordered by task_id (oldest first); `limit` keeps the most recent ones.

        Each comes with its latest run, without the output tails.
        """

    @abstractmethod
    def list_runs(self, task_id: int) -> List[TaskRun]:
        """All runs of a task, oldest first, output tails included."""

    @abstractmethod
    def serial_group_finished_at(self, group: str) -> Optional[float]:
        """When the last finished task of a serial group ended, None if none has."""

    @abstractmethod
    def request_cancel(self, task_id: int, now: float, by: Optional[str]) -> Optional[Task]:
        """Atomically cancel a pending task, or flag a running task for the scheduler to kill.

        A failed task whose last run was lost only gets the request recorded (so it is not
        resubmitted by `resubmit --lost`); other terminal tasks are left unchanged. Returns
        the task after the update, None if unknown.
        """

    @abstractmethod
    def update_task(
        self, task_id: int, fields: Mapping[str, Any], states: Iterable[TaskState], now: float
    ) -> Optional[Task]:
        """Atomically set spec `fields` (Task attribute names) and `updated_at`, only if the
        task is in one of `states`. Returns the updated task, None if it was not changed."""

    @abstractmethod
    def set_queue_keys(self, keys: Mapping[int, float], expected: Mapping[int, float]
                       ) -> bool:
        """Atomically set the `queue_key` of tasks (task_id -> key), only if every task in
        `expected` is still pending with that queue place. Returns whether it was done."""

    @abstractmethod
    def host_of(self, task_id: int) -> Optional[str]:
        """The host a task belongs to, whichever host this repository is bound to."""

    @abstractmethod
    def start_task(
        self, task_id: int, gpus: Sequence[int], now: float, stdout_path: str, stderr_path: str,
        claim_from: Optional[str] = None,
    ) -> Optional[Task]:
        """Atomically move pending -> running, bump attempt, add a STARTING run, book `gpus`.
        `claim_from`: the task belongs to that (pool) host; move it to this one first.

        Returns None (and changes nothing) if the task is no longer pending (or no longer in
        `claim_from`) or a GPU is already booked.
        """

    @abstractmethod
    def set_run_launched(self, run_id: int, pgid: int, now: float) -> None:
        """STARTING -> RUNNING once the launcher process exists."""

    @abstractmethod
    def update_run(self, run_id: int, **fields: object) -> None:
        """Set some of: pid, start_time, term_sent_at, kill_sent_at, kill_reason."""

    @abstractmethod
    def finish_run(
        self, run: TaskRun, task_state: TaskState, now: float, message: Optional[str] = None,
        host_restart: bool = False,
    ) -> None:
        """Atomically store the ended `run` (all its fields) and move its task from running
        to `task_state` (terminal, or pending for a retry), releasing its bookings.
        `host_restart`: the run was killed by a host restart; count it in `restarts`."""


class RunSampleRepository(ABC):
    @abstractmethod
    def add_run_sample(self, sample: RunSample) -> None: ...

    @abstractmethod
    def run_samples(self, run_id: int) -> List[RunSample]:
        """Oldest first."""

    @abstractmethod
    def latest_run_samples(self, run_ids: Iterable[int]) -> Dict[int, RunSample]: ...

    @abstractmethod
    def delete_run_samples_before(self, ts: float) -> int: ...


class BookingRepository(ABC):
    @abstractmethod
    def active_bookings(self) -> List[Booking]: ...

    @abstractmethod
    def bookings_since(self, ts: float) -> List[Booking]:
        """Bookings active at or after `ts` (including active ones), by (gpu_index, booked_at)."""

    @abstractmethod
    def release_orphan_bookings(self, now: float) -> int:
        """Release active bookings whose task is not running. Returns the count."""


class GpuHistoryRepository(ABC):
    @abstractmethod
    def add_gpu_history(self, records: Iterable[GpuRecord]) -> None: ...

    @abstractmethod
    def gpu_history_since(self, ts: float) -> List[GpuRecord]:
        """Records with `ts >= ts`, ordered by (gpu_index, ts)."""

    @abstractmethod
    def delete_gpu_history_before(self, ts: float) -> int: ...


class PruneLogRepository(ABC):
    @abstractmethod
    def add_prune_log(self, entry: PruneLogEntry) -> None: ...

    @abstractmethod
    def list_prune_log(self, limit: Optional[int] = None) -> List[PruneLogEntry]:
        """Entries ordered oldest first; `limit` keeps the most recent ones."""


class MemberRepository(ABC):
    """Who may run tasks as themselves on which host (`tsched join`); every host shares it.
    The coordinator account is a member everywhere without a row."""

    @abstractmethod
    def add_member(self, user: str, host: str, now: float) -> None: ...

    @abstractmethod
    def remove_member(self, user: str, host: Optional[str] = None) -> int:
        """Remove `user` from `host` (None: from every host); returns rows removed."""

    @abstractmethod
    def list_members(self) -> List[Tuple[str, str]]:
        """(user, host) pairs."""


class Repository(
    TaskRepository, RunSampleRepository, BookingRepository, GpuHistoryRepository,
    PruneLogRepository, MemberRepository,
):
    hostname: str

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "Repository":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
