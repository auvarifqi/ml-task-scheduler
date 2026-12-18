"""Scheduling policy: first come, first served, with backfill (pure functions).

Owners may reorder their own pending tasks (`tsched update --first`, ...): a task then takes the queue
place of another of theirs, so nobody else waits longer.
"""

from dataclasses import dataclass
from typing import AbstractSet, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ml_task_scheduler.availability import GpuAvailability
from ml_task_scheduler.models import Task


@dataclass(frozen=True)
class Assignment:
    task: Task
    gpus: Tuple[int, ...]


def queue_order(tasks: Iterable[Task]) -> List[Task]:
    """First come, first served, as reordered by owners among their own tasks."""
    return sorted(tasks, key=lambda t: (t.queue_place, t.task_id or 0))


def in_queue(task: Task) -> bool:
    """Whether a pending task waits its turn: --now tasks with GPUs do not."""
    return not (task.force and task.gpu_ids)


def queue_positions(pending: Iterable[Task]) -> Dict[int, int]:
    """task_id -> place in the queue (1 = next) of the pending tasks that wait their turn."""
    queued = queue_order(t for t in pending if in_queue(t) and t.task_id is not None)
    return {t.task_id or 0: i for i, t in enumerate(queued, 1)}


def serial_waiting(pending: Sequence[Task], running: Iterable[Task]) -> Dict[int, int]:
    """Pending tasks that must wait for their serial group: task_id -> id of the task in
    the way (the group's running task, else its oldest pending one)."""
    ahead: Dict[str, int] = {}
    for t in running:
        if t.serial_group and t.task_id is not None:
            ahead[t.serial_group] = t.task_id
    for t in sorted(pending, key=lambda t: t.task_id or 0):
        if t.serial_group and t.task_id is not None:
            ahead.setdefault(t.serial_group, t.task_id)
    return {
        t.task_id: ahead[t.serial_group]
        for t in pending
        if t.serial_group and t.task_id is not None and ahead[t.serial_group] != t.task_id
    }


def select_tasks(
    pending: Iterable[Task],
    gpus: GpuAvailability,
    now: float,
    head_wait_limit: float,
    running: Iterable[Task] = (),
    ready_since: Optional[Mapping[int, float]] = None,
    mem_headroom_mib: float = 0.0,
    never_hold: AbstractSet[Optional[int]] = frozenset(),
) -> List[Assignment]:
    """Pick tasks to launch now and the GPUs each one gets.

    Tasks run in queue order while they fit. A task without `mem_mib` needs GPUs that stayed
    idle for the whole window and takes the lowest-numbered ones; a task with `mem_mib`
    needs GPUs that kept `mem_mib + mem_headroom_mib` free for the whole window (other
    people may use them) and takes those with the most free memory. A task with `gpu_ids`
    (its scope) only takes GPUs among them. Tasks that can never fit here (more GPUs than
    the scope has, or more memory than its GPUs have) are skipped.

    The first task that does not fit is the blocked head: later tasks may still run if they
    fit (backfill), but once the head has waited longer than `head_wait_limit`, the GPUs of
    its scope are held for it so that they accumulate: nothing else starts on them.

    Forced (--now) tasks with `gpu_ids` go first, in submission order, regardless of the
    blocked head: each starts as soon as its GPUs are known (fresh telemetry) and
    unbooked, whether or not they are idle; otherwise it waits without blocking anyone.
    Forced tasks without `gpu_ids` queue as usual but only need unbooked GPUs.

    Tasks in `never_hold` (the pool's, which other hosts may run) never become the blocked
    head here: they only take GPUs that are free.

    Tasks waiting for their serial group are not candidates at all. A task's wait counts
    from `ready_since[task_id]` if given (when its group's previous task ended), else
    from submission.
    """
    pending = list(pending)
    waiting = serial_waiting(pending, running)
    ready_since = ready_since or {}
    taken: Set[int] = set()
    held: Set[int] = set()
    head_seen = False
    selected: List[Assignment] = []
    candidates = [t for t in pending if t.task_id not in waiting]
    for task in sorted((t for t in candidates if not in_queue(t)),
                       key=lambda t: (t.submitted_at, t.task_id or 0)):
        chosen = tuple(sorted(task.gpu_ids))
        if set(gpus.unbooked).issuperset(chosen) and taken.isdisjoint(chosen):
            taken.update(chosen)
            selected.append(Assignment(task, chosen))
    for task in queue_order(t for t in candidates if in_queue(t)):
        need = None if task.mem_mib is None else task.mem_mib + mem_headroom_mib
        scope = set(gpus.known) & set(task.gpu_ids) if task.gpu_ids else set(gpus.known)
        if need is not None:
            scope = {g for g in scope if gpus.total_mib.get(g, 0.0) >= need}
        if task.num_gpus > len(scope):
            continue
        if task.force:
            free: Set[int] = set(gpus.unbooked)
        elif need is None:
            free = set(gpus.available)
        else:
            free = set(gpus.fitting(need))
        pool = (free & scope) - held - taken
        if task.num_gpus <= len(pool):
            if need is None:
                ordered = sorted(pool)
            else:
                ordered = sorted(pool, key=lambda g: (-gpus.free_mib.get(g, 0.0), g))
            chosen = tuple(sorted(ordered[: task.num_gpus]))
            taken.update(chosen)
            selected.append(Assignment(task, chosen))
        elif not head_seen and task.task_id not in never_hold:
            head_seen = True
            waited_from = ready_since.get(task.task_id or 0, task.submitted_at)
            if now - waited_from > head_wait_limit:
                held |= scope
    return selected
