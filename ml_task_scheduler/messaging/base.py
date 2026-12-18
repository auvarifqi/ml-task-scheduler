"""What every messaging provider shares: the HTTP call, the secrets file, and a `Notifier`
that decides which events are posted. A provider only renders a `Note` and delivers it."""

import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from ml_task_scheduler.config import POOL, Config
from ml_task_scheduler.models import RunSample, Task, TaskState
from ml_task_scheduler.notify import (
    Note, Notifier, SchedulerStart, format_finish, format_launch, format_recovered,
    format_stalled, format_started, format_submitted,
)
from ml_task_scheduler.owner import task_owner

log = logging.getLogger(__name__)

Http = Callable[[str, Mapping[str, str], bytes], Tuple[int, Dict[str, Any]]]
"""(url, headers, body) -> (HTTP status, JSON reply)."""

DEFAULT_EVENTS = ("launched", "finished", "started")


class MessagingError(ValueError):
    """A provider is misconfigured or refused a message."""


def http_request(url: str, headers: Mapping[str, str], body: bytes
                 ) -> Tuple[int, Dict[str, Any]]:  # pragma: no cover - network
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {}


def read_env_file(path: str) -> Dict[str, str]:
    """KEY=VALUE lines; blank lines and # comments are skipped, quotes are stripped."""
    values = {}
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def host_labels(config: Config) -> Dict[str, str]:
    labels = {h.name: h.display for h in config.machines}
    labels[POOL] = "any host"
    return labels


def people_to_mention(note: Note) -> List[str]:
    """Owners a note is addressed to: its `mentions`, and the owner of a task in trouble."""
    people = list(note.mentions)
    if note.task is not None and note.kind in ("failed", "retry", "stalled"):
        owner = task_owner(note.task)
        if owner and owner not in people:
            people.append(owner)
    return people


def clip(text: str, limit: int) -> str:
    """The last `limit` characters: the end of an output tail is what matters."""
    return text if len(text) <= limit else "…" + text[len(text) - limit + 1:]


class ChannelNotifier(Notifier):
    """Posts task events to one channel. Subclasses implement `deliver` and `check`, and
    `from_config`; everything about *which* events are posted lives here."""

    provider = "channel"

    def __init__(self, labels: Mapping[str, str], events: Sequence[str] = DEFAULT_EVENTS,
                 users: Mapping[str, str] = {}):
        """`labels`: host name -> name shown; `users`: owner -> the provider's member id."""
        self._labels = dict(labels)
        self._events = set(events)
        self._users = dict(users)

    @classmethod
    def from_config(cls, config: Config, http: Http = http_request) -> "ChannelNotifier":
        raise NotImplementedError

    def deliver(self, note: Note) -> None:
        """Send one note; raise MessagingError or OSError when that fails."""
        raise NotImplementedError

    def check(self) -> str:
        """One line saying what works; raises MessagingError when the settings do not."""
        raise NotImplementedError

    def _label(self, host: str) -> str:
        return self._labels.get(host, host)

    def _send(self, note: Note) -> None:
        try:
            self.deliver(note)
        except (MessagingError, OSError) as exc:  # notifications never stop the scheduler
            log.warning("%s: %s", self.provider, exc)

    def task_submitted(self, task: Task, queue: Sequence[Task]) -> None:
        if "registered" in self._events:
            same = [t for t in queue if t.hostname == task.hostname]
            self._send(format_submitted(task, same, self._label(task.hostname)))

    def task_launched(self, task: Task) -> None:
        if "launched" in self._events:
            self._send(format_launch(task, self._label(task.hostname)))

    def task_finished(self, task: Task) -> None:
        if "finished" in self._events or (task.state == TaskState.FAILED
                                          and "failed" in self._events):
            self._send(format_finish(task, self._label(task.hostname)))

    def scheduler_started(self, start: SchedulerStart) -> None:
        if "started" in self._events:
            self._send(format_started(start, ", ".join(
                v for k, v in self._labels.items() if k != POOL)))

    def task_stalled(self, task: Task, sample: RunSample, quiet_seconds: float,
                     stall_minutes: float, killing: bool) -> None:
        # always sent, like a failure: a hung task is what nobody would otherwise see
        self._send(format_stalled(task, sample, quiet_seconds, stall_minutes, killing,
                                  self._label(task.hostname)))

    def task_recovered(self, task: Task, stalled_for: float) -> None:
        self._send(format_recovered(task, stalled_for, self._label(task.hostname)))
