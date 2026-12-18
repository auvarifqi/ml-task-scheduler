"""The queue rules, on GPUs of different sizes: nothing here knows a GPU model."""

from conftest import GIB, make_task

from ml_task_scheduler.availability import GpuAvailability
from ml_task_scheduler.policy import queue_positions, select_tasks, serial_waiting

HOUR = 3600.0


def gpus(free_gib, total_gib=None, idle=(), booked=None):
    """`free_gib`: GPU index -> memory that stayed free over the window."""
    total_gib = total_gib or free_gib
    return GpuAvailability(
        known=frozenset(total_gib), idle=frozenset(idle), booked=dict(booked or {}),
        free_mib={g: v * GIB for g, v in free_gib.items()},
        total_mib={g: v * GIB for g, v in total_gib.items()})


def picked(assignments):
    return {a.task.task_id: a.gpus for a in assignments}


def select(pending, availability, now=0.0, **kwargs):
    kwargs.setdefault("head_wait_limit", 2 * HOUR)
    return picked(select_tasks(pending, availability, now, **kwargs))


def test_first_come_first_served():
    tasks = [make_task(2, submitted_at=20), make_task(1, submitted_at=10)]
    assert select(tasks, gpus({0: 24}, idle={0})) == {1: (0,)}


def test_whole_gpu_tasks_take_the_lowest_idle_gpus():
    assert select([make_task(1, gpus=2)], gpus({0: 24, 1: 24, 2: 24}, idle={1, 2})) == {
        1: (1, 2)}


def test_memory_tasks_take_the_gpu_with_the_most_room():
    availability = gpus({0: 10, 1: 60, 2: 30}, total_gib={0: 24, 1: 80, 2: 48})
    assert select([make_task(1, mem_gib=8)], availability) == {1: (1,)}


def test_headroom_is_kept_on_top_of_the_request():
    availability = gpus({0: 22}, total_gib={0: 24})
    assert select([make_task(1, mem_gib=20)], availability, mem_headroom_mib=4 * GIB) == {}
    assert select([make_task(1, mem_gib=18)], availability, mem_headroom_mib=4 * GIB) == {
        1: (0,)}


def test_one_tsched_task_per_gpu():
    availability = gpus({0: 80}, total_gib={0: 80})
    tasks = [make_task(1, mem_gib=10, submitted_at=1), make_task(2, mem_gib=10, submitted_at=2)]
    assert select(tasks, availability) == {1: (0,)}
    booked = gpus({0: 80}, total_gib={0: 80}, booked={0: 1})
    assert select([tasks[1]], booked) == {}


def test_a_smaller_task_backfills_past_a_blocked_head():
    availability = gpus({0: 20, 1: 20}, total_gib={0: 80, 1: 80})
    head = make_task(1, mem_gib=60, submitted_at=0)
    small = make_task(2, mem_gib=10, submitted_at=10)
    assert select([head, small], availability, now=HOUR) == {2: (0,)}


def test_gpus_are_held_for_a_head_that_waited_too_long():
    availability = gpus({0: 20, 1: 20}, total_gib={0: 80, 1: 80})
    head = make_task(1, mem_gib=60, submitted_at=0)
    small = make_task(2, mem_gib=10, submitted_at=10)
    assert select([head, small], availability, now=3 * HOUR) == {}


def test_holding_only_covers_the_gpus_the_head_could_use():
    # the head needs 60G: only the 80G card can ever hold it, so the 24G card stays open
    availability = gpus({0: 20, 1: 20}, total_gib={0: 24, 1: 80})
    head = make_task(1, mem_gib=60, submitted_at=0)
    small = make_task(2, mem_gib=10, submitted_at=10)
    assert select([head, small], availability, now=3 * HOUR) == {2: (0,)}


def test_a_task_that_can_never_fit_does_not_block_the_queue():
    availability = gpus({0: 24}, total_gib={0: 24}, idle={0})
    too_big = make_task(1, mem_gib=100, submitted_at=0)
    too_many = make_task(2, gpus=4, submitted_at=1)
    ok = make_task(3, submitted_at=2)
    assert select([too_big, too_many, ok], availability, now=10 * HOUR) == {3: (0,)}


def test_gpu_scope_limits_where_a_task_may_run():
    availability = gpus({0: 24, 1: 24}, idle={0, 1})
    assert select([make_task(1, gpu_ids=[1])], availability) == {1: (1,)}


def test_forced_tasks_skip_the_queue_but_not_bookings():
    busy = gpus({}, total_gib={0: 24, 1: 24}, booked={1: 9})
    waiting = make_task(1, submitted_at=0)
    now0 = make_task(2, force=True, gpu_ids=[0], submitted_at=5)
    now1 = make_task(3, force=True, gpu_ids=[1], submitted_at=6)
    assert select([waiting, now0, now1], busy) == {2: (0,)}


def test_pool_tasks_never_hold_gpus_here():
    availability = gpus({0: 20}, total_gib={0: 80})
    pooled = make_task(1, mem_gib=60, submitted_at=0)
    small = make_task(2, mem_gib=10, submitted_at=10)
    assert select([pooled, small], availability, now=3 * HOUR, never_hold={1}) == {2: (0,)}


def test_serial_groups_run_one_at_a_time():
    first = make_task(1, serial_group="sweep", submitted_at=0)
    second = make_task(2, serial_group="sweep", submitted_at=1)
    other = make_task(3, submitted_at=2)
    assert serial_waiting([second, other], [first]) == {2: 1}
    availability = gpus({0: 24, 1: 24}, idle={0, 1})
    assert select([second, other], availability, running=[first]) == {3: (0,)}
    assert select([first, second], availability) == {1: (0,)}


def test_queue_positions_follow_owner_reordering():
    a = make_task(1, submitted_at=10)
    b = make_task(2, submitted_at=20, queue_key=5.0)
    forced = make_task(3, force=True, gpu_ids=[0], submitted_at=1)
    assert queue_positions([a, b, forced]) == {2: 1, 1: 2}
