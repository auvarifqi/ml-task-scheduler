import pytest

from ml_task_scheduler.durations import format_duration, parse_duration


@pytest.mark.parametrize("text, seconds", [
    ("90", 90), ("90s", 90), ("30m", 1800), ("2h", 7200), ("1h30m", 5400), ("1d", 86400),
    (" 2H ", 7200), ("1.5h", 5400),
])
def test_parse(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "soon", "2 hours", "h2", "0", "-5m"])
def test_parse_refuses(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("seconds, text", [
    (None, "-"), (5, "5s"), (65, "1m05s"), (3700, "1h01m"), (90000, "1d1h"), (-3, "0s"),
])
def test_format(seconds, text):
    assert format_duration(seconds) == text
