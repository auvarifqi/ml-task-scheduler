# Messages: Slack, Lark, or your own

The scheduler posts a message when a job starts, ends, fails or looks hung, and when the
scheduler itself (re)starts. Pick one provider in `config.json`. Without one, `tsched`
works the same and posts nothing.

A failed message never stops the scheduler: it is logged
(`tsched admin log scheduler`) and the queue goes on.

After setting it up: `tsched admin check`, then `tsched admin restart scheduler`.

## Slack

1. Create an app at <https://api.slack.com/apps> (from scratch), add the bot scope
   `chat:write`, and install it to your workspace.
2. Invite the bot to the channel: `/invite @your-bot`.
3. Put the bot token in a file only the coordinator can read:

   ```bash
   umask 077
   echo 'SLACK_BOT_TOKEN=xoxb-...' > ~/.tsched/notify.env
   ```
4. In `~/.tsched/config.json`:

   ```json
   {
     "notify_provider": "slack",
     "notify_env_file": "notify.env",
     "notify_channel": "#gpu-queue",
     "notify_users": {"dana": "U0123ABCD"}
   }
   ```

`notify_users` maps a Unix account to a Slack member id (profile → ⋮ → *Copy member ID*).
`tsched admin check` calls `auth.test`, so it tells you whether the token works.

## Lark / Feishu

1. In the group: *Settings → Bots → Add Bot → Custom Bot*. Copy the webhook URL.
2. Optional, recommended: under the bot's security settings, turn on *Set signature
   verification* and copy the secret.
3. Put them in a file only the coordinator can read:

   ```bash
   umask 077
   cat > ~/.tsched/notify.env <<'END'
   LARK_WEBHOOK_URL=https://open.larksuite.com/open-apis/bot/v2/hook/xxxxxxxx
   LARK_WEBHOOK_SECRET=xxxxxxxx
   END
   ```
   Feishu uses `https://open.feishu.cn/...`; the rest is the same.
4. In `~/.tsched/config.json`:

   ```json
   {
     "notify_provider": "lark",
     "notify_env_file": "notify.env",
     "notify_users": {"dana": "ou_0123456789abcdef"}
   }
   ```

`notify_users` maps a Unix account to a Lark `open_id`. A webhook has no call that tests it
without posting, so `tsched admin check` only checks the URL's form. To see a real message,
submit a small job.

If the bot uses an IP allowlist, add the coordinator machine's public address. If it uses
keywords, add `task` (every title contains it) or `tsched`.

## Your own provider

A provider turns a `Note` (a title, a few lines, an optional block of output) into one
message. Everything about *which* events are posted is already in `ChannelNotifier`.

```python
# ml_task_scheduler/messaging/discord.py
import json

from ml_task_scheduler.messaging.base import (
    ChannelNotifier, MessagingError, host_labels, http_request, read_env_file,
)


class DiscordNotifier(ChannelNotifier):
    provider = "discord"

    def __init__(self, url, labels, events, users, http=http_request):
        super().__init__(labels, events, users)
        self._url, self._http = url, http

    @classmethod
    def from_config(cls, config, http=http_request):
        url = read_env_file(str(config.notify_env_file)).get("DISCORD_WEBHOOK_URL")
        if not url:
            raise MessagingError(f"no DISCORD_WEBHOOK_URL in {config.notify_env_file}")
        return cls(url, host_labels(config), config.notify_events, config.notify_users, http)

    def check(self):
        return "webhook set"

    def deliver(self, note):
        status, _ = self._http(self._url, {"Content-Type": "application/json"},
                               json.dumps({"content": note.text[:1900]}).encode())
        if status >= 300:
            raise MessagingError(f"HTTP {status}")
```

Then register it in `ml_task_scheduler/messaging/__init__.py`:

```python
def _discord(config, http):
    from ml_task_scheduler.messaging.discord import DiscordNotifier
    return DiscordNotifier.from_config(config, http)

PROVIDERS = {..., "discord": _discord}
```

`tests/test_messaging.py` shows how to test a provider with a recording `http` function, so
no test needs the network.
