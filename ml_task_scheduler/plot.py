"""Terminal view of GPU history: a "now" table, then one section per metric with a bar
row per GPU, so GPUs can be compared on the same time axis."""

import math
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.availability import GpuAvailability, idle_minutes, is_idle_record
from ml_task_scheduler.config import Config
from ml_task_scheduler.durations import format_duration
from ml_task_scheduler.formatting import format_table, gpu_status, truncate
from ml_task_scheduler.models import Booking, GpuRecord, Task
from ml_task_scheduler.owner import owner_label
from ml_task_scheduler.telemetry import group_by_gpu

RECORD_SECONDS = 60
BLOCKS = "▁▂▃▄▅▆▇█"
RIGHT = 8  # width of the per-row summary after the chart, e.g. "│ 61.5G"
MIN_COLS = 20
MIN_TICK_GAP = 14
TICK_STEPS = (300, 600, 900, 1800, 3600, 2 * 3600, 3 * 3600, 6 * 3600, 12 * 3600, 86400,
              2 * 86400)


def sample(
    records: Sequence[GpuRecord], since: float, until: float, n: int,
    key: Callable[[GpuRecord], float],
) -> List[Optional[float]]:
    """Max of `key` per slot of [since, until) split in `n`; None where there is no data.

    A record covers its whole minute, so it fills every slot it overlaps.
    """
    out: List[Optional[float]] = [None] * n
    step = (until - since) / n
    for r in records:
        first = max(0, math.floor((r.ts - since) / step))
        last = min(n - 1, math.ceil((r.ts + RECORD_SECONDS - since) / step) - 1)
        value = key(r)
        for i in range(first, last + 1):
            current = out[i]
            if current is None or value > current:
                out[i] = value
    return out


def bar_rows(values: Sequence[Optional[float]], vmax: float, height: int) -> List[str]:
    """Vertical bars, `height` rows tall (top row first). Any reading gets at least the
    lowest block so zero is visible; None (no data) stays blank."""
    rows = [[" "] * len(values) for _ in range(height)]
    for x, v in enumerate(values):
        if v is None:
            continue
        level = max(1, round(min(max(v / vmax, 0.0), 1.0) * height * 8))
        for r in range(height):
            fill = min(8, level - 8 * r)
            if fill > 0:
                rows[height - 1 - r][x] = BLOCKS[fill - 1]
    return ["".join(row) for row in rows]


def task_row(
    bookings: Sequence[Booking], since: float, until: float, cols: int, now: float
) -> str:
    """`[#3────]` per booking; `>` instead of `]` while it is still held."""
    row = [" "] * cols
    width = (until - since) / cols
    for b in sorted(bookings, key=lambda b: b.booked_at):
        active = b.released_at is None
        end = now if active else b.released_at
        first = max(0, math.floor((b.booked_at - since) / width))
        last = min(cols - 1, math.ceil((end - since) / width) - 1)
        length = last - first + 1
        if length < 1:
            continue
        close = ">" if active else "]"
        label = f"#{b.task_id}"
        if length == 1:
            text = close
        elif length < len(label) + 2:
            text = "[" + "─" * (length - 2) + close
        else:
            text = "[" + label + "─" * (length - 2 - len(label)) + close
        row[first:last + 1] = text
    return "".join(row)


def time_axis(since: float, until: float, cols: int) -> Tuple[str, str]:
    """Tick line and label line for [since, until) on `cols` columns, in local time."""
    span = until - since
    step = next((s for s in TICK_STEPS if s / span * cols >= MIN_TICK_GAP), TICK_STEPS[-1])
    offset = time.localtime(since).tm_gmtoff
    fmt = "%m-%d" if step >= 86400 else "%H:%M"
    ticks = ["─"] * cols
    labels = [" "] * cols
    free_from = 0
    t = math.ceil((since + offset) / step) * step - offset
    while t < until:
        c = int((t - since) / span * cols)
        ticks[c] = "┬"
        text = time.strftime(fmt, time.localtime(t))
        if c >= free_from and c + len(text) <= cols:
            labels[c:c + len(text)] = text
            free_from = c + len(text) + 1
        t += step
    return "".join(ticks), "".join(labels).rstrip()


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f} GiB"


def _short_gib(mib: float) -> str:
    return f"{mib / 1024:.1f}G"


def now_table(
    indices: Sequence[int], groups: Mapping[int, Sequence[GpuRecord]],
    avail: GpuAvailability, config: Config, past_bookings: Sequence[Booking] = (),
) -> str:
    rows = []
    for index in indices:
        records = groups.get(index, [])
        latest = records[-1] if records else None
        fresh = latest is not None and index in avail.known
        idle_now = {index} if fresh and is_idle_record(latest, config) else set()
        status = gpu_status(index, avail, idle_now)
        idle_for = "-"
        if status.startswith("idle") or status == "available":
            streak = min(idle_minutes(records, config, past_bookings),
                         config.idle_window_minutes)
            idle_for = f"{streak}/{config.idle_window_minutes} min"
        procs = "-"
        if fresh:
            procs = ", ".join(
                f"pid {p.pid}{f' ({p.user})' if p.user else ''} {_gib(p.used_mem_mib)}"
                for p in latest.processes
            ) or "none"
        rows.append([
            str(index),
            status,
            f"{latest.util_max:.0f}%" if fresh else "-",
            f"{latest.mem_used_max / 1024:.1f} / {latest.mem_total / 1024:.1f}" if fresh else "-",
            idle_for,
            procs,
        ])
    return format_table(["GPU", "STATUS", "UTIL", "MEM GiB", "IDLE FOR", "PROCESSES"], rows)


class _Layout:
    def __init__(self, indices: Sequence[int], width: int, since: float, until: float):
        self.label_width = max(len(f"GPU {i} ") for i in indices)
        self.cols = max(MIN_COLS, width - self.label_width - 1 - RIGHT)
        self.since = since
        self.until = until

    def title(self, text: str, right: str) -> str:
        return text.ljust(self.label_width + 1 + self.cols) + " " + right

    def row(self, label: str, chart: str, right: str = "") -> str:
        line = f"{label:<{self.label_width}}│{chart}│"
        return (line + " " + right) if right else line

    def axis(self) -> List[str]:
        ticks, labels = time_axis(self.since, self.until, self.cols)
        pad = " " * self.label_width
        return [pad + "└" + ticks + "┘", pad + " " + labels]


def _chart_section(
    layout: _Layout, title: str, right_title: str, indices: Sequence[int],
    shown: Mapping[int, Sequence[GpuRecord]], key: Callable[[GpuRecord], float],
    vmax: Callable[[int], float], summary: Callable[[Sequence[GpuRecord]], str],
    height: int,
) -> List[str]:
    lines = [layout.title(title, right_title)]
    for index in indices:
        records = shown.get(index, [])
        values = sample(records, layout.since, layout.until, layout.cols, key)
        rows = bar_rows(values, vmax(index), height)
        for i, chart in enumerate(rows):
            last = i == height - 1
            lines.append(layout.row(f"GPU {index}" if last else "", chart,
                                    (summary(records) if records else "-") if last else ""))
    return lines + layout.axis()


def task_table(task_ids: Sequence[int], owners: Mapping[int, Optional[Task]]) -> List[str]:
    rows = []
    for task_id in task_ids:
        task = owners.get(task_id)
        if task is None:
            rows.append([f"#{task_id}", "-", "-", "(no longer in the task table)"])
        else:
            rows.append([f"#{task_id}", owner_label(task) or "-", task.state.value,
                         truncate(task.display_command, 100)])
    table = format_table(["TASK", "OWNER", "STATE", "COMMAND"], rows)
    return ["  " + line for line in table.splitlines()]


def render_history(
    history: Sequence[GpuRecord],
    bookings: Sequence[Booking],
    owners: Mapping[int, Optional[Task]],
    avail: GpuAvailability,
    since: float,
    now: float,
    config: Config,
    width: int,
    height: int = 1,
    gpus: Optional[Sequence[int]] = None,
    past_bookings: Sequence[Booking] = (),
    title: Optional[str] = None,
) -> str:
    """`history` (of one host) must cover both the plotted range and the idle window used
    for status; `past_bookings` the bookings of that window (their minutes count as idle).
    `title`: the host's name for people; default: its name."""
    groups = group_by_gpu(history)
    by_gpu: Dict[int, List[Booking]] = {}
    for b in bookings:
        by_gpu.setdefault(b.gpu_index, []).append(b)
    indices = sorted(set(groups) | set(avail.booked) | set(by_gpu))
    if gpus:
        indices = [i for i in indices if i in gpus]
    if not indices:
        return f"{title or config.hostname}: no GPU telemetry yet; is `tsched admin start` done?"

    layout = _Layout(indices, width, since, now)
    shown = {i: [r for r in groups.get(i, []) if r.ts > since - RECORD_SECONDS]
             for i in indices}
    mem_total = {i: (groups[i][-1].mem_total if groups.get(i) else 1.0) for i in indices}
    totals = sorted({round(m / 1024, 1) for i, m in mem_total.items() if groups.get(i)})
    mem_scale = f"{totals[0]:g} GiB" if len(totals) == 1 else "each GPU's total"

    out = [
        f"GPU history on {title or config.hostname} · last {format_duration(now - since)} "
        f"({time.strftime('%m-%d %H:%M', time.localtime(since))} → "
        f"{time.strftime('%H:%M', time.localtime(now))}) · "
        f"1 column = {format_duration((now - since) / layout.cols)}",
        "",
        now_table(indices, groups, avail, config, past_bookings),
        f"idle = util < {config.util_threshold:g}% and mem < {config.mem_threshold_mib:g} MiB, "
        f"for {config.idle_window_minutes} min before a GPU is available;",
        "       time a tsched task held the GPU counts as idle",
        "",
    ]
    out += _chart_section(
        layout, "Utilisation (peak per column, ▁ = 0%, █ = 100%, blank = no data)", "avg",
        indices, shown, lambda r: r.util_max, lambda i: 100.0,
        lambda rs: f"{sum(r.util_mean for r in rs) / len(rs):.0f}%", height,
    )
    out.append("")
    out += _chart_section(
        layout, f"Memory used (peak per column, ▁ = 0, █ = {mem_scale})", "peak",
        indices, shown, lambda r: r.mem_used_max, lambda i: mem_total[i],
        lambda rs: _short_gib(max(r.mem_used_max for r in rs)), height,
    )
    out.append("")
    task_ids = sorted({b.task_id for b in bookings if b.gpu_index in indices})
    if not task_ids:
        out.append("Tasks: no tsched task held these GPUs in this range")
        return "\n".join(out)
    out.append("Tasks (when a tsched task held the GPU; ] = released, > = still held)")
    for index in indices:
        out.append(layout.row(f"GPU {index}",
                              task_row(by_gpu.get(index, []), since, now, layout.cols, now)))
    out += layout.axis()
    out += task_table(task_ids, owners)
    return "\n".join(out)
