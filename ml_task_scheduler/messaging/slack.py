"""Slack: posts notes to one channel with a bot token, through the Web API
(chat.postMessage), standard library only.

Settings: `notify_provider: "slack"`, `notify_channel` (name or id), and `notify_env_file`
with a line `SLACK_BOT_TOKEN=xoxb-...` that only its owner can read."""

import json
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.config import Config
from ml_task_scheduler.messaging.base import (
    ChannelNotifier, Http, MessagingError, clip, host_labels, http_request,
    people_to_mention, read_env_file,
)
from ml_task_scheduler.notify import Note

API = "https://slack.com/api/"

ICONS = {"registered": ":inbox_tray:", "launched": ":rocket:", "succeeded": ":white_check_mark:",
         "failed": ":x:", "cancelled": ":no_entry_sign:", "retry": ":repeat:",
         "started": ":green_circle:", "restarted": ":large_orange_circle:",
         "stalled": ":hourglass:", "recovered": ":arrow_forward:"}


class SlackError(MessagingError):
    pass


class SlackClient:
    def __init__(self, token: str, http: Http = http_request):
        self._token = token
        self._http = http

    def call(self, method: str, **payload: Any) -> Dict[str, Any]:
        status, reply = self._http(
            API + method,
            {"Authorization": f"Bearer {self._token}",
             "Content-Type": "application/json; charset=utf-8"},
            json.dumps(payload).encode())
        if not reply.get("ok"):
            raise SlackError(f"{method}: {reply.get('error') or f'HTTP {status}'}")
        return reply

    def post(self, channel: str, text: str, blocks: Optional[Sequence[Dict[str, Any]]] = None
             ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"channel": channel, "text": text, "unfurl_links": False}
        if blocks:
            payload["blocks"] = list(blocks)
        return self.call("chat.postMessage", **payload)


def note_message(note: Note, mention: Mapping[str, str] = {}) -> Tuple[str, list]:
    """Fallback text and Block Kit blocks for a note. `mention`: owner -> Slack member id;
    the owner of a failed task, and the note's `mentions`, are @-mentioned."""
    icon = ICONS.get(note.kind, ":information_source:")
    title = f"{icon} *{note.title}*"
    tags = " ".join(f"<@{mention[p]}>" for p in people_to_mention(note) if p in mention)
    body = "\n".join(note.lines)
    blocks: list = [{"type": "section", "text": {"type": "mrkdwn",
                                                 "text": f"{title} {tags}".strip()}}]
    if body:
        blocks.append({"type": "context", "elements": [
            {"type": "mrkdwn", "text": clip(body, 2900)}]})
    if note.block.strip():
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": clip(
            f"_{note.block_title or ''}_\n```{clip(note.block, 2700)}```", 2990)}})
    return f"{note.title}", blocks


class SlackNotifier(ChannelNotifier):
    provider = "slack"

    def __init__(self, client: SlackClient, channel: str, labels: Mapping[str, str],
                 events: Sequence[str] = ("launched", "finished", "started"),
                 users: Mapping[str, str] = {}):
        super().__init__(labels, events, users)
        self._client = client
        self._channel = channel

    @classmethod
    def from_config(cls, config: Config, http: Http = http_request) -> "SlackNotifier":
        if not config.notify_env_file or not config.notify_channel:
            raise SlackError("slack needs notify_env_file and notify_channel")
        token = read_env_file(str(config.notify_env_file)).get("SLACK_BOT_TOKEN")
        if not token:
            raise SlackError(f"no SLACK_BOT_TOKEN in {config.notify_env_file}")
        return cls(SlackClient(token, http), str(config.notify_channel), host_labels(config),
                   config.notify_events, config.notify_users)

    def check(self) -> str:
        bot = self._client.call("auth.test").get("user", "?")
        return f"bot {bot} can post to {self._channel}"

    def deliver(self, note: Note) -> None:
        text, blocks = note_message(note, self._users)
        self._client.post(self._channel, text, blocks)
