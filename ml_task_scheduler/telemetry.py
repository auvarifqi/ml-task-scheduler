"""GPU telemetry: sample every few seconds, store one aggregated record per GPU per minute."""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from ml_task_scheduler.clock import Clock
from ml_task_scheduler.config import Config
from ml_task_scheduler.gpu import GpuReader
from ml_task_scheduler.models import GpuProcess, GpuRecord, GpuSnapshot
from ml_task_scheduler.storage import GpuHistoryRepository

log = logging.getLogger(__name__)

BUCKET_SECONDS = 60
RETENTION_CHECK_SECONDS = 3600


@dataclass
class _Bucket:
    uuid: str
    mem_total: float
    utils: List[float] = field(default_factory=list)
    mems: List[float] = field(default_factory=list)
    processes: Dict[int, GpuProcess] = field(default_factory=dict)

    def add(self, snap: GpuSnapshot) -> None:
        self.uuid = snap.uuid
        self.mem_total = snap.mem_total_mib
        self.utils.append(snap.util)
        self.mems.append(snap.mem_used_mib)
        for p in snap.processes:
            prev = self.processes.get(p.pid)
            if prev is None or p.used_mem_mib > prev.used_mem_mib:
                self.processes[p.pid] = p


class MinuteAggregator:
    """Collects snapshots and turns each finished minute into one GpuRecord per GPU."""

    def __init__(self, hostname: str):
        self._hostname = hostname
        self._buckets: Dict[Tuple[float, int], _Bucket] = {}

    @staticmethod
    def bucket_of(ts: float) -> float:
        return float(int(ts // BUCKET_SECONDS) * BUCKET_SECONDS)

    def add(self, ts: float, snapshots: Iterable[GpuSnapshot]) -> None:
        start = self.bucket_of(ts)
        for snap in snapshots:
            key = (start, snap.index)
            if key not in self._buckets:
                self._buckets[key] = _Bucket(snap.uuid, snap.mem_total_mib)
            self._buckets[key].add(snap)

    def flush(self, now: Optional[float] = None) -> List[GpuRecord]:
        """Pop buckets that ended before `now` (all buckets if `now` is None)."""
        current = None if now is None else self.bucket_of(now)
        done = sorted(k for k in self._buckets if current is None or k[0] < current)
        return [self._to_record(k, self._buckets.pop(k)) for k in done]

    def _to_record(self, key: Tuple[float, int], b: _Bucket) -> GpuRecord:
        ts, index = key
        return GpuRecord(
            hostname=self._hostname,
            gpu_index=index,
            gpu_uuid=b.uuid,
            ts=ts,
            util_mean=sum(b.utils) / len(b.utils),
            util_max=max(b.utils),
            mem_used_mean=sum(b.mems) / len(b.mems),
            mem_used_max=max(b.mems),
            mem_total=b.mem_total,
            processes=tuple(b.processes[pid] for pid in sorted(b.processes)),
        )


class TelemetryDaemon:
    def __init__(self, reader: GpuReader, repo: GpuHistoryRepository, clock: Clock, config: Config):
        self._reader = reader
        self._repo = repo
        self._clock = clock
        self._config = config
        self._aggregator = MinuteAggregator(config.hostname)
        self._last_retention: Optional[float] = None

    def step(self) -> None:
        now = self._clock.now()
        self._aggregator.add(now, self._reader.read())
        self._store(self._aggregator.flush(now))
        self._apply_retention(now)

    def shutdown(self) -> None:
        self._store(self._aggregator.flush())
        self._reader.close()

    def _store(self, records: List[GpuRecord]) -> None:
        if records:
            self._repo.add_gpu_history(records)
            log.debug("stored %d gpu history records", len(records))

    def _apply_retention(self, now: float) -> None:
        if self._last_retention is not None and now - self._last_retention < RETENTION_CHECK_SECONDS:
            return
        self._last_retention = now
        cutoff = now - self._config.history_retention_days * 86400
        deleted = self._repo.delete_gpu_history_before(cutoff)
        if deleted:
            log.info("retention: deleted %d gpu history records", deleted)


def group_by_gpu(records: Iterable[GpuRecord]) -> Dict[int, List[GpuRecord]]:
    """Group records per GPU, each list sorted oldest first."""
    groups: Dict[int, List[GpuRecord]] = defaultdict(list)
    for r in records:
        groups[r.gpu_index].append(r)
    for recs in groups.values():
        recs.sort(key=lambda r: r.ts)
    return dict(groups)
