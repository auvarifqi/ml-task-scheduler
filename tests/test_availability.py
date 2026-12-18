from conftest import GIB, minute_records

from ml_task_scheduler.availability import compute_availability
from ml_task_scheduler.models import Booking

NOW = 1_000_000.0 * 60  # on a minute boundary


def test_idle_gpu_after_a_full_window(config):
    result = compute_availability(minute_records(0, NOW), [], NOW, config)
    assert result.known == {0} and result.idle == {0} and result.available == {0}
    assert result.free_mib[0] == 24 * GIB


def test_a_short_history_is_known_but_not_free(config):
    result = compute_availability(minute_records(0, NOW, minutes=3), [], NOW, config)
    assert result.known == {0} and result.idle == frozenset() and result.free_mib == {}


def test_stale_telemetry_means_unknown(config):
    result = compute_availability(minute_records(0, NOW - 3600), [], NOW, config)
    assert result.known == frozenset()


def test_shared_gpu_offers_its_lowest_free_memory(config):
    records = minute_records(0, NOW, used_gib=10, util=40, total_gib=80)
    peak = records[4]
    records[4] = type(peak)(**{**peak.__dict__, "mem_used_max": 30 * GIB})
    result = compute_availability(records, [], NOW, config)
    assert result.idle == frozenset()
    assert result.free_mib[0] == 50 * GIB
    assert result.fitting(44 * GIB) == {0} and result.fitting(60 * GIB) == frozenset()


def test_booked_gpus_are_not_offered(config):
    booking = Booking("node", 0, task_id=7, booked_at=NOW - 3000)
    result = compute_availability(minute_records(0, NOW), [booking], NOW, config)
    assert result.booked == {0: 7}
    assert result.available == frozenset() and result.unbooked == frozenset()


def test_our_own_finished_task_does_not_restart_the_window(config):
    # busy for 8 of the last 12 minutes, but only because a tsched task held the GPU
    start = NOW - 12 * 60
    records = (minute_records(0, start + 8 * 60, minutes=8, used_gib=20, util=95)
               + minute_records(0, NOW, minutes=4))
    past = Booking("node", 0, task_id=3, booked_at=start, released_at=start + 8 * 60)
    assert compute_availability(records, [], NOW, config).idle == frozenset()
    assert compute_availability(records, [], NOW, config, past_bookings=[past]).idle == {0}
