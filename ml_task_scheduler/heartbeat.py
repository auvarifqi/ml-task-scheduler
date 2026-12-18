"""The scheduler's heartbeat: `<home>/heartbeat.json`, rewritten every cycle.

The next start reads it to say how long the scheduler was down and whether it stopped
normally; `tsched admin status` and the watchdog read it to notice a scheduler that stopped.
"""

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ml_task_scheduler.models import Task
from ml_task_scheduler.owner import owner_label


@dataclass
class Heartbeat:
    host: str
    pid: int
    started_at: float
    last_seen: float
    stopped_at: Optional[float] = None
    """Set by a normal stop; None while running, and after a crash or a host restart."""
    running: List[Dict[str, Any]] = field(default_factory=list)
    """{"id", "host", "owner", "gpus"} of the tasks running at `last_seen`."""


def read_heartbeat(path: Path) -> Optional[Heartbeat]:
    """None if there is none (or it cannot be read)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        return Heartbeat(**data)
    except TypeError:
        return None


def write_heartbeat(path: Path, beat: Heartbeat) -> None:
    """Replace the file atomically, so a reader never sees half of it."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(dataclasses.asdict(beat)))
    os.replace(tmp, path)


def running_summary(tasks: Sequence[Task]) -> List[Dict[str, Any]]:
    return [{"id": t.task_id, "host": t.hostname, "owner": owner_label(t),
             "gpus": t.assigned_gpus} for t in tasks]
