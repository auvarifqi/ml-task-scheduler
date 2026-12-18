"""Where task events are posted: Slack, Lark / Feishu, or a provider of your own.

To add one: subclass `ChannelNotifier` (base.py) with `from_config`, `deliver` and `check`,
then register it in `PROVIDERS` below. Nothing else in tsched needs to change."""

from typing import Callable, Dict, Optional

from ml_task_scheduler.config import Config
from ml_task_scheduler.messaging.base import (
    ChannelNotifier, Http, MessagingError, http_request,
)


def _slack(config: Config, http: Http) -> ChannelNotifier:
    from ml_task_scheduler.messaging.slack import SlackNotifier
    return SlackNotifier.from_config(config, http)


def _lark(config: Config, http: Http) -> ChannelNotifier:
    from ml_task_scheduler.messaging.lark import LarkNotifier
    return LarkNotifier.from_config(config, http)


PROVIDERS: Dict[str, Callable[[Config, Http], ChannelNotifier]] = {
    "slack": _slack,
    "lark": _lark,
    "feishu": _lark,
}


def make_notifier(config: Config, http: Http = http_request) -> Optional[ChannelNotifier]:
    """The notifier of `notify_provider`; None when no provider is set."""
    name = config.notify_provider
    if not name:
        return None
    try:
        build = PROVIDERS[name]
    except KeyError:
        raise MessagingError(f"unknown notify_provider {name!r}: use one of "
                             f"{', '.join(sorted(PROVIDERS))}") from None
    return build(config, http)


__all__ = ["ChannelNotifier", "Http", "MessagingError", "PROVIDERS", "http_request",
           "make_notifier"]
