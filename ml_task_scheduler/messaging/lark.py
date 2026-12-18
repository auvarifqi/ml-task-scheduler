"""Lark / Feishu: posts notes to one group through a custom bot's webhook, standard
library only.

Settings: `notify_provider: "lark"` and `notify_env_file` with
`LARK_WEBHOOK_URL=https://open.larksuite.com/open-apis/bot/v2/hook/...` (Feishu:
`open.feishu.cn`). When the bot has "signature verification" on, also
`LARK_WEBHOOK_SECRET=...`. `notify_users` maps a task owner to a Lark open_id (`ou_...`)."""

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from ml_task_scheduler.config import Config
from ml_task_scheduler.messaging.base import (
    ChannelNotifier, Http, MessagingError, clip, host_labels, http_request,
    people_to_mention, read_env_file,
)
from ml_task_scheduler.notify import Note

COLORS = {"registered": "blue", "launched": "turquoise", "succeeded": "green", "failed": "red",
          "cancelled": "grey", "retry": "orange", "started": "green", "restarted": "orange",
          "stalled": "yellow", "recovered": "turquoise"}
"""Note kind -> the card header's colour."""


class LarkError(MessagingError):
    pass


def sign(timestamp: int, secret: str) -> str:
    """The signature Lark expects: HMAC-SHA256 of nothing, keyed by "timestamp\\nsecret"."""
    key = f"{timestamp}\n{secret}".encode()
    return base64.b64encode(hmac.new(key, digestmod=hashlib.sha256).digest()).decode()


def note_card(note: Note, mention: Mapping[str, str] = {}) -> Dict[str, Any]:
    """An interactive card for a note. `mention`: owner -> Lark open_id."""
    elements = []
    tags = " ".join(f"<at id={mention[p]}></at>" for p in people_to_mention(note)
                    if p in mention)
    body = "\n".join(note.lines)
    if tags:
        body = f"{tags}\n{body}" if body else tags
    if body:
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": clip(body, 2900)}})
    if note.block.strip():
        elements.append({"tag": "hr"})
        if note.block_title:
            elements.append({"tag": "note", "elements": [
                {"tag": "plain_text", "content": note.block_title}]})
        elements.append({"tag": "div", "text": {"tag": "plain_text",
                                                "content": clip(note.block, 2700)}})
    return {
        "config": {"wide_screen_mode": True},
        "header": {"template": COLORS.get(note.kind, "blue"),
                   "title": {"tag": "plain_text", "content": note.title}},
        "elements": elements,
    }


class LarkNotifier(ChannelNotifier):
    provider = "lark"

    def __init__(self, url: str, labels: Mapping[str, str],
                 events: Sequence[str] = ("launched", "finished", "started"),
                 users: Mapping[str, str] = {}, secret: Optional[str] = None,
                 http: Http = http_request, now: Callable[[], float] = time.time):
        super().__init__(labels, events, users)
        self._url = url
        self._secret = secret
        self._http = http
        self._now = now

    @classmethod
    def from_config(cls, config: Config, http: Http = http_request) -> "LarkNotifier":
        if not config.notify_env_file:
            raise LarkError("lark needs notify_env_file")
        env = read_env_file(str(config.notify_env_file))
        url = env.get("LARK_WEBHOOK_URL")
        if not url:
            raise LarkError(f"no LARK_WEBHOOK_URL in {config.notify_env_file}")
        return cls(url, host_labels(config), config.notify_events, config.notify_users,
                   secret=env.get("LARK_WEBHOOK_SECRET") or None, http=http)

    def check(self) -> str:
        """A webhook has no call that tests it without posting, so this checks its form."""
        if not self._url.startswith("https://") or "/open-apis/bot/" not in self._url:
            raise LarkError("LARK_WEBHOOK_URL is not a Lark or Feishu bot webhook "
                            "(https://.../open-apis/bot/v2/hook/...)")
        return "webhook set" + (", signed" if self._secret else "") + " (not sent a message)"

    def deliver(self, note: Note) -> None:
        payload: Dict[str, Any] = {"msg_type": "interactive",
                                   "card": note_card(note, self._users)}
        if self._secret:
            timestamp = int(self._now())
            payload["timestamp"] = str(timestamp)
            payload["sign"] = sign(timestamp, self._secret)
        status, reply = self._http(
            self._url, {"Content-Type": "application/json; charset=utf-8"},
            json.dumps(payload).encode())
        code = reply.get("code", reply.get("StatusCode"))
        if status >= 300 or code not in (0, None):
            raise LarkError(str(reply.get("msg") or reply.get("StatusMessage")
                                or f"HTTP {status}"))
