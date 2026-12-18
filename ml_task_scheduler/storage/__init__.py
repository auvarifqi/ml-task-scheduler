from pathlib import Path
from typing import Union

from ml_task_scheduler.storage.base import (
    BookingRepository,
    GpuHistoryRepository,
    PruneLogRepository,
    Repository,
    RunSampleRepository,
    TaskRepository,
)
from ml_task_scheduler.storage.sqlite import SqliteRepository

__all__ = [
    "BookingRepository",
    "GpuHistoryRepository",
    "PruneLogRepository",
    "Repository",
    "RunSampleRepository",
    "SqliteRepository",
    "TaskRepository",
    "open_repository",
]


def open_repository(db_path: Union[str, Path], hostname: str) -> Repository:
    """Single place that picks the storage backend."""
    return SqliteRepository(str(db_path), hostname)
