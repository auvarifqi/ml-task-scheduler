"""All hosts as one repository, for the CLI: tasks are found on whichever host they belong
to, lists merge every host. Schedulers and telemetry use one host's repository instead.

GPU history and bookings come back for all hosts (each record says its host): callers that
look at GPUs group them by `hostname` first, since GPU numbers repeat across hosts.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.models import (
    Booking, GpuRecord, PruneLogEntry, RunSample, Task, TaskRun, TaskState,
)
from ml_task_scheduler.storage.base import Repository


class HostsRepository(Repository):
    def __init__(self, repos: Mapping[str, Repository], hostname: str):
        """`repos`: host name -> its repository (the pool included). `hostname`: the host
        new tasks go to unless they say otherwise."""
        self._repos = dict(repos)
        self.hostname = hostname
        self._any = next(iter(self._repos.values()))

    def repo(self, host: str) -> Repository:
        try:
            return self._repos[host]
        except KeyError:
            raise ValueError(f"unknown host {host!r}") from None

    @property
    def hosts(self) -> List[str]:
        return list(self._repos)

    def _of(self, task_id: int) -> Optional[Repository]:
        host = self._any.host_of(task_id)
        return self._repos.get(host) if host is not None else None

    # ---- tasks ---------------------------------------------------------------------------

    def add_task(self, task: Task) -> Task:
        return self.repo(task.hostname).add_task(task)

    def host_of(self, task_id: int) -> Optional[str]:
        return self._any.host_of(task_id)

    def get_task(self, task_id: int) -> Optional[Task]:
        repo = self._of(task_id)
        return repo.get_task(task_id) if repo else None

    def list_tasks(self, states: Optional[Iterable[TaskState]] = None,
                   limit: Optional[int] = None) -> List[Task]:
        states = None if states is None else list(states)
        tasks = sorted((t for r in self._repos.values() for t in r.list_tasks(states, limit)),
                       key=lambda t: t.task_id or 0)
        return tasks[-limit:] if limit is not None else tasks

    def list_runs(self, task_id: int) -> List[TaskRun]:
        repo = self._of(task_id)
        return repo.list_runs(task_id) if repo else []

    def serial_group_finished_at(self, group: str) -> Optional[float]:
        times = [t for r in self._repos.values()
                 if (t := r.serial_group_finished_at(group)) is not None]
        return max(times) if times else None

    def request_cancel(self, task_id: int, now: float, by: Optional[str]) -> Optional[Task]:
        repo = self._of(task_id)
        return repo.request_cancel(task_id, now, by) if repo else None

    def update_task(self, task_id: int, fields: Mapping[str, Any],
                    states: Iterable[TaskState], now: float) -> Optional[Task]:
        repo = self._of(task_id)
        return repo.update_task(task_id, fields, states, now) if repo else None

    def set_queue_keys(self, keys: Mapping[int, float], expected: Mapping[int, float]
                       ) -> bool:
        by_host: Dict[str, Dict[int, float]] = {}
        for task_id in {*keys, *expected}:
            host = self.host_of(task_id)
            if host is None:
                return False
            by_host.setdefault(host, {})
        if len(by_host) > 1:
            raise ValueError("these tasks are on different hosts; their queues are separate")
        (host,) = by_host or {self.hostname: {}}
        return self.repo(host).set_queue_keys(keys, expected)

    def start_task(self, task_id: int, gpus: Sequence[int], now: float, stdout_path: str,
                   stderr_path: str, claim_from: Optional[str] = None) -> Optional[Task]:
        raise NotImplementedError("tasks are started by a host's scheduler")

    def set_run_launched(self, run_id: int, pgid: int, now: float) -> None:
        raise NotImplementedError("runs are changed by a host's scheduler")

    def update_run(self, run_id: int, **fields: object) -> None:
        raise NotImplementedError("runs are changed by a host's scheduler")

    def finish_run(self, run: TaskRun, task_state: TaskState, now: float,
                   message: Optional[str] = None, host_restart: bool = False) -> None:
        raise NotImplementedError("runs are changed by a host's scheduler")

    # ---- samples, bookings, telemetry, prune log: every host ------------------------------

    def add_run_sample(self, sample: RunSample) -> None:
        raise NotImplementedError("samples are written by a host's scheduler")

    def run_samples(self, run_id: int) -> List[RunSample]:
        return self._any.run_samples(run_id)  # run ids are unique across hosts

    def latest_run_samples(self, run_ids: Iterable[int]) -> Dict[int, RunSample]:
        return self._any.latest_run_samples(run_ids)

    def delete_run_samples_before(self, ts: float) -> int:
        return sum(r.delete_run_samples_before(ts) for r in self._repos.values())

    def active_bookings(self) -> List[Booking]:
        return [b for r in self._repos.values() for b in r.active_bookings()]

    def bookings_since(self, ts: float) -> List[Booking]:
        return [b for r in self._repos.values() for b in r.bookings_since(ts)]

    def release_orphan_bookings(self, now: float) -> int:
        raise NotImplementedError("bookings are changed by a host's scheduler")

    def add_gpu_history(self, records: Iterable[GpuRecord]) -> None:
        raise NotImplementedError("GPU history is written by a host's telemetry")

    def gpu_history_since(self, ts: float) -> List[GpuRecord]:
        return [g for r in self._repos.values() for g in r.gpu_history_since(ts)]

    def delete_gpu_history_before(self, ts: float) -> int:
        return sum(r.delete_gpu_history_before(ts) for r in self._repos.values())

    def add_prune_log(self, entry: PruneLogEntry) -> None:
        self.repo(entry.hostname).add_prune_log(entry)

    def list_prune_log(self, limit: Optional[int] = None) -> List[PruneLogEntry]:
        entries = sorted((e for r in self._repos.values() for e in r.list_prune_log(limit)),
                         key=lambda e: e.ts)
        return entries[-limit:] if limit is not None else entries

    def add_member(self, user: str, host: str, now: float) -> None:
        self._any.add_member(user, host, now)

    def remove_member(self, user: str, host: Optional[str] = None) -> int:
        return self._any.remove_member(user, host)

    def list_members(self) -> List[Tuple[str, str]]:
        return self._any.list_members()

    def close(self) -> None:
        for r in self._repos.values():
            r.close()
