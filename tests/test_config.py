import json

import pytest

from ml_task_scheduler.config import POOL, load_config, make_config


def test_defaults_describe_one_local_machine(tmp_path):
    config = make_config(tmp_path, {})
    assert [h.name for h in config.machines] == [config.hostname]
    assert config.default_host == POOL
    assert config.notify_provider is None


def test_hosts_of_any_shape(tmp_path):
    config = make_config(tmp_path, {"hosts": [
        {"name": "a", "label": "Node A"},
        {"name": "b", "ssh": "svc@192.0.2.11", "addr": "192.0.2.11"},
        {"name": "c", "ssh": "svc@192.0.2.12"},
    ]})
    assert [h.is_remote for h in config.machines] == [False, True, True]
    assert config.host("a").display == "Node A"
    assert config.host("b").display == "b"
    # another user's tasks reach a host as themselves, through their `join` key
    assert config.host_as("b", "dana").ssh == "dana@192.0.2.11"
    with pytest.raises(ValueError, match="only as"):
        config.host_as("c", "dana")


@pytest.mark.parametrize("hosts, message", [
    ([{"name": "a"}, {"name": "a", "ssh": "x@y"}], "unique"),
    ([{"name": "any"}], "unique"),
    ([{"name": "a"}, {"name": "b"}], "only one host may be local"),
    ([{"ssh": "x@y"}], "at least a name"),
    ([{"name": "a", "gpu": "big"}], "unknown host keys"),
])
def test_bad_hosts_are_refused(tmp_path, hosts, message):
    with pytest.raises(ValueError, match=message):
        make_config(tmp_path, {"hosts": hosts})


def test_unknown_keys_and_hosts_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown config keys: typo"):
        make_config(tmp_path, {"typo": 1})
    with pytest.raises(ValueError, match="unknown host"):
        make_config(tmp_path, {"default_host": "nowhere"})


def test_legacy_slack_keys_still_work(tmp_path):
    config = make_config(tmp_path, {
        "slack_env_file": "/secrets/slack.env", "slack_channel": "#gpu-queue",
        "slack_notify": ["failed"], "slack_users": {"dana": "U123"}})
    assert config.notify_provider == "slack"
    assert config.notify_channel == "#gpu-queue"
    assert config.notify_events == ("failed",)
    assert config.notify_users == {"dana": "U123"}


def test_legacy_and_current_key_together_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="both slack_channel and notify_channel"):
        make_config(tmp_path, {"slack_channel": "#a", "notify_channel": "#b"})


def test_env_file_is_relative_to_the_config_file(tmp_path):
    path = tmp_path / "etc" / "config.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"notify_provider": "lark", "notify_env_file": "lark.env"}))
    config = load_config(tmp_path / "home", {}, path)
    assert config.notify_env_file == str(tmp_path / "etc" / "lark.env")


def test_a_named_config_file_must_exist(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_config(tmp_path, {}, tmp_path / "missing.json")


def test_every_example_config_loads(tmp_path):
    from pathlib import Path
    examples = sorted((Path(__file__).parent.parent / "examples").glob("*.json"))
    assert examples
    for example in examples:
        config = load_config(tmp_path, {}, example)
        assert config.machines
