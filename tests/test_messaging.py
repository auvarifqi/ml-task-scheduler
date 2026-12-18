import json

import pytest

from conftest import make_task

from ml_task_scheduler.config import make_config
from ml_task_scheduler.messaging import MessagingError, make_notifier
from ml_task_scheduler.messaging.lark import LarkNotifier, note_card, sign
from ml_task_scheduler.messaging.slack import SlackNotifier, note_message
from ml_task_scheduler.models import TaskState
from ml_task_scheduler.notify import Note


class Recorder:
    def __init__(self, reply=None, status=200):
        self.calls = []
        self._reply = {"ok": True, "code": 0} if reply is None else reply
        self._status = status

    def __call__(self, url, headers, body):
        self.calls.append((url, dict(headers), json.loads(body)))
        return self._status, self._reply


def configured(tmp_path, provider, secrets, **extra):
    env = tmp_path / "notify.env"
    env.write_text(secrets)
    return make_config(tmp_path, {
        "hosts": [{"name": "a", "label": "Node A"}],
        "notify_provider": provider, "notify_env_file": str(env), **extra})


def failed_note():
    task = make_task(4, host="a", submitted_by="dana")
    return Note("failed", "task 4 failed on Node A", ["exit code 1"], "last output",
                "Traceback ...", task)


def test_no_provider_means_no_notifier(tmp_path):
    assert make_notifier(make_config(tmp_path, {})) is None


def test_unknown_provider_names_the_choices(tmp_path):
    with pytest.raises(MessagingError, match="feishu, lark, slack"):
        make_notifier(make_config(tmp_path, {"notify_provider": "pigeon"}))


# ---- Slack ---------------------------------------------------------------------------------

def test_slack_posts_launches_to_the_channel(tmp_path):
    http = Recorder()
    config = configured(tmp_path, "slack", "SLACK_BOT_TOKEN='xoxb-test'\n",
                        notify_channel="#gpu-queue")
    notifier = make_notifier(config, http)
    assert isinstance(notifier, SlackNotifier)
    notifier.task_launched(make_task(4, host="a"))
    url, headers, payload = http.calls[0]
    assert url.endswith("chat.postMessage")
    assert headers["Authorization"] == "Bearer xoxb-test"
    assert payload["channel"] == "#gpu-queue"
    assert payload["text"] == "task 4 launched on Node A"


def test_slack_needs_a_token_and_a_channel(tmp_path):
    with pytest.raises(MessagingError, match="SLACK_BOT_TOKEN"):
        make_notifier(configured(tmp_path, "slack", "# empty\n", notify_channel="#q"))
    with pytest.raises(MessagingError, match="notify_channel"):
        make_notifier(configured(tmp_path, "slack", "SLACK_BOT_TOKEN=x\n"))


def test_slack_mentions_the_owner_of_a_failed_task():
    text, blocks = note_message(failed_note(), {"dana": "U123"})
    assert text == "task 4 failed on Node A"
    assert "<@U123>" in blocks[0]["text"]["text"]
    assert "Traceback" in blocks[-1]["text"]["text"]


def test_a_refused_message_never_raises_into_the_scheduler(tmp_path, caplog):
    http = Recorder({"ok": False, "error": "channel_not_found"})
    config = configured(tmp_path, "slack", "SLACK_BOT_TOKEN=x\n", notify_channel="#gone")
    make_notifier(config, http).task_launched(make_task(4, host="a"))
    assert "channel_not_found" in caplog.text


def test_only_chosen_events_are_posted(tmp_path):
    http = Recorder()
    config = configured(tmp_path, "slack", "SLACK_BOT_TOKEN=x\n", notify_channel="#q",
                        notify_events=["failed"])
    notifier = make_notifier(config, http)
    notifier.task_launched(make_task(1, host="a"))
    notifier.task_finished(make_task(2, host="a", state=TaskState.SUCCEEDED))
    assert http.calls == []
    notifier.task_finished(make_task(3, host="a", state=TaskState.FAILED))
    assert len(http.calls) == 1


# ---- Lark / Feishu -------------------------------------------------------------------------

HOOK = "https://open.larksuite.com/open-apis/bot/v2/hook/abc"


def test_lark_posts_a_card_to_the_webhook(tmp_path):
    http = Recorder()
    notifier = make_notifier(configured(tmp_path, "lark", f"LARK_WEBHOOK_URL={HOOK}\n"), http)
    assert isinstance(notifier, LarkNotifier)
    notifier.task_launched(make_task(4, host="a"))
    url, _, payload = http.calls[0]
    assert url == HOOK
    assert payload["msg_type"] == "interactive"
    assert payload["card"]["header"]["title"]["content"] == "task 4 launched on Node A"
    assert "sign" not in payload
    assert "webhook set" in notifier.check()


def test_lark_signs_when_a_secret_is_set():
    http = Recorder()
    notifier = LarkNotifier(HOOK, {}, secret="s3cret", http=http, now=lambda: 1700000000.4)
    notifier.task_launched(make_task(4))
    payload = http.calls[0][2]
    assert payload["timestamp"] == "1700000000"
    assert payload["sign"] == sign(1700000000, "s3cret")
    assert len(payload["sign"]) == 44  # base64 of a SHA-256 digest


def test_lark_card_mentions_and_colours():
    card = note_card(failed_note(), {"dana": "ou_1"})
    assert card["header"]["template"] == "red"
    assert "<at id=ou_1></at>" in card["elements"][0]["text"]["content"]
    assert card["elements"][-1]["text"]["content"] == "Traceback ..."


def test_lark_reports_a_refusal(tmp_path, caplog):
    http = Recorder({"code": 19021, "msg": "sign match fail"})
    LarkNotifier(HOOK, {}, http=http).task_launched(make_task(4))
    assert "sign match fail" in caplog.text


def test_lark_check_refuses_a_url_that_is_not_a_webhook(tmp_path):
    notifier = make_notifier(configured(tmp_path, "feishu", "LARK_WEBHOOK_URL=http://x\n"))
    with pytest.raises(MessagingError, match="not a Lark or Feishu bot webhook"):
        notifier.check()
