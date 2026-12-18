"""Which GPUs are free, from per-minute telemetry over a window (pure functions).

Two rules: a task without --mem needs a GPU that stayed idle (no real use) for the whole
window; a task with --mem needs a GPU that kept that much memory free for the whole window,
whoever else uses it. Either way the GPU must not be booked by another tsched task.
"""

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, Sequence

from ml_task_scheduler.config import Config
from ml_task_scheduler.models import Booking, GpuRecord
from ml_task_scheduler.telemetry import BUCKET_SECONDS, group_by_gpu


@dataclass(frozen=True)
class GpuAvailability:
    known: FrozenSet[int]
    """GPUs with fresh telemetry."""
    idle: FrozenSet[int]
    """GPUs observed idle for the whole window."""
    booked: Dict[int, int]
    """gpu_index -> task_id of the active booking."""
    free_mib: Dict[int, float] = field(default_factory=dict)
    """GPU memory that stayed free for the whole window (the minimum over it), for GPUs
    with a full window of telemetry."""
    total_mib: Dict[int, float] = field(default_factory=dict)
    """Memory size of each known GPU."""

    def fitting(self, need_mib: float) -> FrozenSet[int]:
        """Unbooked GPUs that kept at least `need_mib` free for the whole window."""
        return frozenset(g for g, free in self.free_mib.items()
                         if free >= need_mib and g not in self.booked)

    @property
    def available(self) -> FrozenSet[int]:
        return frozenset(g for g in self.idle if g not in self.booked)

    @property
    def unbooked(self) -> FrozenSet[int]:
        return frozenset(g for g in self.known if g not in self.booked)


def history_window_start(now: float, config: Config) -> float:
    return now - config.idle_window_minutes * 60 - config.telemetry_stale_seconds


def is_idle_record(record: GpuRecord, config: Config) -> bool:
    return (
        record.mem_used_max < config.mem_threshold_mib
        and record.util_max < config.util_threshold
    )


def during_booking(record: GpuRecord, bookings: Iterable[Booking]) -> bool:
    """Whether the record's minute overlaps a tsched booking of its GPU."""
    return any(
        b.gpu_index == record.gpu_index
        and b.booked_at < record.ts + BUCKET_SECONDS
        and (b.released_at is None or b.released_at > record.ts)
        for b in bookings
    )


def counts_as_idle(record: GpuRecord, config: Config, bookings: Iterable[Booking]) -> bool:
    """Below the thresholds, or busy only because a tsched task held the GPU."""
    return is_idle_record(record, config) or during_booking(record, bookings)


def idle_minutes(
    records: Sequence[GpuRecord], config: Config, bookings: Sequence[Booking] = ()
) -> int:
    """Length of the current run of minutes counting as idle (records oldest first)."""
    count = 0
    for r in reversed(records):
        if not counts_as_idle(r, config, bookings):
            break
        count += 1
    return count


def compute_availability(
    history: Iterable[GpuRecord],
    bookings: Sequence[Booking],
    now: float,
    config: Config,
    past_bookings: Sequence[Booking] = (),
) -> GpuAvailability:
    """`history` should cover at least `history_window_start(now)`; older records are ignored.

    A GPU is idle when its latest record is fresh, the window holds at least
    `idle_window_minutes` records, and every record in the window is below the thresholds.
    Its free memory is the least that was free in any minute of the window.
    Minutes when a tsched task held the GPU (`bookings` + released `past_bookings`) count
    as idle, so the next task need not wait out the window; the latest record must still
    come after the release and be below the thresholds (memory freed).
    Missing or stale telemetry means "not idle".
    """
    start = history_window_start(now, config)
    own = [*bookings, *past_bookings]
    known = set()
    idle = set()
    free: Dict[int, float] = {}
    total: Dict[int, float] = {}
    for gpu, records in group_by_gpu(r for r in history if r.ts >= start).items():
        latest = records[-1]
        if now - latest.ts > config.telemetry_stale_seconds:
            continue
        known.add(gpu)
        total[gpu] = latest.mem_total
        if len(records) < config.idle_window_minutes or during_booking(latest, own):
            continue
        # minutes when our own task held the GPU say nothing about other people's use
        free[gpu] = min(r.mem_total - r.mem_used_max for r in records
                        if not during_booking(r, own))
        if is_idle_record(latest, config) and all(counts_as_idle(r, config, own)
                                                  for r in records):
            idle.add(gpu)
    return GpuAvailability(
        known=frozenset(known),
        idle=frozenset(idle),
        booked={b.gpu_index: b.task_id for b in bookings},
        free_mib=free,
        total_mib=total,
    )
