"""Find processes that hold GPU memory without doing work. Report-only unless `prune_kill`."""

import logging
import signal
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

from ml_task_scheduler.clock import Clock
from ml_task_scheduler.config import Config
from ml_task_scheduler.models import PruneAction, PruneLogEntry, TaskState
from ml_task_scheduler.process import GracefulKiller, ProcessManager
from ml_task_scheduler.storage import Repository
from ml_task_scheduler.telemetry import group_by_gpu

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PruneCandidate:
    gpu_index: int
    pid: int
    user: Optional[str]
    idle_minutes: float


class Pruner:
    def __init__(
        self,
        repo: Repository,
        processes: ProcessManager,
        clock: Clock,
        config: Config,
        notify: Callable[[str], None] = log.warning,
    ):
        self._repo = repo
        self._processes = processes
        self._clock = clock
        self._config = config
        self._notify = notify
        self._reported: Set[Tuple[int, int]] = set()
        self._killer = GracefulKiller(config.kill_grace_seconds, processes.signal_pid)

    def find_candidates(self, now: float) -> List[PruneCandidate]:
        """Processes present on a GPU whose util_max was 0 for the whole idle window.

        Processes in the session of a scheduler-launched task are never candidates.
        """
        cfg = self._config
        window = cfg.prune_idle_minutes
        history = self._repo.gpu_history_since(now - window * 60 - cfg.telemetry_stale_seconds)
        tracked = {
            t.pgid for t in self._repo.list_tasks([TaskState.RUNNING]) if t.pgid is not None
        }
        candidates = []
        for gpu, records in group_by_gpu(history).items():
            if now - records[-1].ts > cfg.telemetry_stale_seconds or len(records) < window:
                continue
            if any(r.util_max > 0 for r in records):
                continue
            pids = set.intersection(
                *({p.pid for p in r.processes if p.used_mem_mib > 0} for r in records)
            )
            users = {p.pid: p.user for p in records[-1].processes}
            idle_minutes = (records[-1].ts - records[0].ts) / 60 + 1
            for pid in sorted(pids):
                session = self._processes.session_of(pid)
                if session is not None and session in tracked:
                    continue
                candidates.append(PruneCandidate(gpu, pid, users[pid], idle_minutes))
        return candidates

    def run(self) -> List[PruneCandidate]:
        now = self._clock.now()
        candidates = self.find_candidates(now)
        for c in candidates:
            key = (c.gpu_index, c.pid)
            if key not in self._reported:
                self._reported.add(key)
                self._record(c, now, PruneAction.REPORTED)
                self._notify(
                    f"idle GPU process: gpu={c.gpu_index} pid={c.pid} user={c.user} "
                    f"idle={c.idle_minutes:.0f}min"
                )
            if self._config.prune_kill and c.user in self._config.prune_user_allowlist:
                self._kill(c, now)
        return candidates

    def _kill(self, c: PruneCandidate, now: float) -> None:
        if not self._processes.pid_alive(c.pid):
            self._killer.forget(c.pid)
            return
        sig = self._killer.kill(c.pid, now)
        if sig == signal.SIGTERM:
            self._record(c, now, PruneAction.KILLED)
            self._notify(f"sent SIGTERM to idle GPU process pid={c.pid} user={c.user}")
        elif sig == signal.SIGKILL:
            self._record(c, now, PruneAction.FORCE_KILLED)
            self._notify(f"sent SIGKILL to idle GPU process pid={c.pid} user={c.user}")

    def _record(self, c: PruneCandidate, now: float, action: PruneAction) -> None:
        self._repo.add_prune_log(
            PruneLogEntry(self._config.hostname, now, c.gpu_index, c.pid, c.user,
                          c.idle_minutes, action)
        )
