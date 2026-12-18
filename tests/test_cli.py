"""The CLI end to end against a temporary state directory, with fake GPUs."""

import json


def test_submit_then_status(tsched):
    code, out, _ = tsched("submit", "--gpus", "1", "--mem", "8G", "--timeout", "1h", "--",
                          "python", "train.py")
    assert code == 0 and "submitted task 1" in out
    code, out, _ = tsched("status", "--json")
    (task,) = json.loads(out)
    assert task["id"] == 1 and task["state"] == "pending" and task["place"] == 1
    assert task["mem_gib"] == 8.0 and task["command"] == "python train.py"


def test_queue_places_follow_submission_order(tsched):
    for _ in range(3):
        tsched("submit", "--gpus", "1", "--", "true")
    tasks = json.loads(tsched("status", "--json")[1])
    assert {t["id"]: t["place"] for t in tasks} == {1: 1, 2: 2, 3: 3}


def test_cancel_a_waiting_task(tsched):
    tsched("submit", "--gpus", "1", "--", "true")
    code, _, _ = tsched("cancel", "1", "--by", "dana")
    assert code == 0
    assert json.loads(tsched("status", "--json", "--all")[1])[0]["state"] == "cancelled"


def test_update_a_waiting_task(tsched):
    tsched("submit", "--gpus", "1", "--mem", "8G", "--", "true")
    code, _, err = tsched("update", "1", "--mem", "16G")
    assert code == 0, err
    assert json.loads(tsched("status", "--json")[1])[0]["mem_gib"] == 16.0


def test_errors_are_one_line_not_a_traceback(tsched):
    code, _, err = tsched("status", "99")
    assert code == 1 and err.startswith("error:")
    code, _, err = tsched("submit", "--host", "nowhere", "--gpus", "1", "--", "true")
    assert code == 1 and "unknown host" in err


def test_check_lists_each_hosts_gpus(tsched):
    code, out, _ = tsched("check")
    assert code == 0
    assert "2 GPUs: 0:24G, 1:80G" in out
    assert "notifications: not configured" in out


def test_check_reports_the_messaging_provider(tsched, tmp_path):
    (tmp_path / "lark.env").write_text(
        "LARK_WEBHOOK_URL=https://open.feishu.cn/open-apis/bot/v2/hook/abc\n")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"notify_provider": "lark", "notify_env_file": "lark.env"}))
    code, out, _ = tsched("check", config_file=config)
    assert code == 0 and "[OK] lark: webhook set" in out


def test_a_broken_provider_warns_but_submit_still_works(tsched, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"notify_provider": "slack", "notify_channel": "#q",
                                  "notify_env_file": "missing.env",
                                  "notify_events": ["registered"]}))
    code, out, err = tsched("submit", "--gpus", "1", "--", "true", config_file=config)
    assert code == 0 and "submitted task 1" in out
