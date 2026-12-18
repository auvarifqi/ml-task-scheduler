import dataclasses
import shlex
import time
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.availability import GpuAvailability
from ml_task_scheduler.durations import format_duration
from ml_task_scheduler.models import RunSample, Task, TaskRun
from ml_task_scheduler.observe import FileInfo, file_info
from ml_task_scheduler.owner import owner_label, task_owner
from ml_task_scheduler.process import ProcInfo


def format_time(ts: Optional[float]) -> str:
    if ts is None:
        return "-"
    return time.strftime("%m-%d %H:%M:%S", time.localtime(ts))


def truncate(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows)]
    lines = [
        "  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip()
        for row in [headers, *rows]
    ]
    return "\n".join(lines)


def format_gpus(gpus: Sequence[int]) -> str:
    return ",".join(str(g) for g in gpus) or "-"


def format_bytes(n: Optional[float]) -> str:
    if n is None:
        return "-"
    value, unit = float(n), "B"
    for bigger in ("KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024:
            break
        value, unit = value / 1024, bigger
    return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"


def environment_label(env: Optional[Mapping[str, str]]) -> str:
    """The Python environment a task inherits (conda env or venv), and the size of its env."""
    if env is None:
        return "the scheduler's"
    if env.get("VIRTUAL_ENV"):
        python = f"venv {env['VIRTUAL_ENV']}"
    elif env.get("CONDA_DEFAULT_ENV") or env.get("CONDA_PREFIX"):
        python = f"conda {env.get('CONDA_DEFAULT_ENV') or env['CONDA_PREFIX']}"
    else:
        python = "no conda env or venv"
    return f"{python} (inherited, {len(env)} variables)"


# differ between any two shells, so they say nothing about why a task behaves differently
VOLATILE_ENV = ("PWD", "OLDPWD", "SHLVL", "_", "COLUMNS", "LINES")


def format_env_diff(task_env: Mapping[str, str], here: Mapping[str, str]) -> str:
    """How a task's environment differs from `here` (this terminal's). Variables that end in
    PATH are compared entry by entry."""
    keys = (set(task_env) | set(here)) - set(VOLATILE_ENV)
    only_task = sorted(k for k in keys if k not in here)
    only_here = sorted(k for k in keys if k not in task_env)
    changed = sorted(k for k in keys if k in task_env and k in here and task_env[k] != here[k])
    out = [f"the task vs this terminal (ignoring {', '.join(VOLATILE_ENV)})"]
    if not (only_task or only_here or changed):
        return out[0] + ": no differences"
    if only_task:
        out += ["", "only in the task:", *(f"  + {k}={task_env[k]}" for k in only_task)]
    if only_here:
        out += ["", "only in this terminal:", *(f"  - {k}={here[k]}" for k in only_here)]
    if changed:
        out += ["", "different:"]
        for k in changed:
            out += _value_diff(k, task_env[k], here[k])
    return "\n".join(out)


def _value_diff(key: str, task_value: str, here_value: str) -> List[str]:
    if not key.endswith("PATH"):
        return [f"  ~ {key}", f"      task:     {task_value}", f"      terminal: {here_value}"]
    task_parts, here_parts = task_value.split(":"), here_value.split(":")
    lines = [f"  ~ {key}"]
    lines += [f"      only in the task:     {p}" for p in task_parts if p not in here_parts]
    lines += [f"      only in the terminal: {p}" for p in here_parts if p not in task_parts]
    if len(lines) == 1:
        lines.append("      same entries, different order")
    return lines


def task_state_label(task: Task, stalled: bool = False, place: Optional[int] = None) -> str:
    """`place`: the pending task's place in the queue (1 = next)."""
    label = task.state.value + (f" #{place}" if place is not None else "")
    if task.cancel_requested and not task.state.is_terminal:
        label += "*"
    return label + (" (stalled?)" if stalled else "")


def format_task_table(
    tasks: Sequence[Task], now: float, stalled: AbstractSet[int] = frozenset(),
    places: Optional[Mapping[int, int]] = None,
) -> str:
    """`stalled`: ids of running tasks to flag (see observe.is_stalled). `places`: queue
    places of pending tasks (policy.queue_positions)."""
    headers = ["ID", "HOST", "STATE", "OWNER", "CANCELLABLE", "GPUS", "MEM", "ASSIGNED", "TRY",
               "GROUP", "SUBMITTED", "RUNTIME", "RESULT", "COMMAND"]
    rows = [
        [
            str(t.task_id),
            t.hostname,
            task_state_label(t, t.task_id in stalled, (places or {}).get(t.task_id or 0)),
            owner_label(t) or "-",
            "yes" if t.cancellable else "-",
            str(t.num_gpus) + ("!" if t.force else ""),
            t.mem_label.replace("/gpu", "") if t.mem_mib is not None else "whole",
            format_gpus(t.assigned_gpus) if t.assigned_gpus else
            (t.gpu_label.replace(" on ", " ") if t.gpu_ids else "-"),
            f"{t.attempt}/{t.max_attempts}",
            t.serial_group or "-",
            format_time(t.submitted_at),
            format_duration(t.runtime(now)),
            t.run.short_result if t.run else "-",
            truncate(t.display_command, 50),
        ]
        for t in tasks
    ]
    return format_table(headers, rows)


def _fields(fields: Sequence[Tuple[str, object]], indent: str = "  ") -> List[str]:
    width = max(len(k) for k, _ in fields)
    return [f"{indent}{k.ljust(width)}  {v}" for k, v in fields]


def file_note(path: Optional[str], recorded_size: Optional[int], ended: bool,
              files: Callable[[Optional[str]], Optional[FileInfo]] = file_info) -> str:
    """Size of an output file now, flagging one that is gone or changed since the run.
    `files`: reads a file's size on the machine the task ran on."""
    if not path:
        return "-"
    info = files(path)
    if info is None:
        return f"{path}  (missing)"
    note = format_bytes(info.size)
    if ended and recorded_size is not None and info.size != recorded_size:
        note += f", was {format_bytes(recorded_size)} when the run ended"
    return f"{path}  ({note})"


def format_runs_table(runs: Sequence[TaskRun], now: float) -> str:
    headers = ["TRY", "STATUS", "PID", "PGID", "GPUS", "START", "END", "DURATION", "RESULT"]
    rows = [
        [
            str(r.attempt), r.status.value, str(r.pid or "-"), str(r.pgid or "-"),
            format_gpus(r.gpus), format_time(r.start_time), format_time(r.end_time),
            format_duration(r.runtime(now)), r.short_result,
        ]
        for r in runs
    ]
    return format_table(headers, rows)


def format_task_overview(
    task: Task, runs: Sequence[TaskRun], run: Optional[TaskRun], now: float,
    stalled: bool = False, files: Callable[[Optional[str]], Optional[FileInfo]] = file_info,
) -> str:
    """The task and one of its runs (default: the last), leaving out empty fields."""
    owner = owner_label(task) or "no owner"
    head = [f"task {task.task_id}", task_state_label(task, stalled), owner]
    if run is not None:
        head.append(f"gpus [{format_gpus(run.gpus)}]")
    else:
        head.append(f"{task.num_gpus} gpu{'' if task.num_gpus == 1 else 's'}")
    if run is not None and (len(runs) > 1 or task.max_attempts > 1):
        head.append(f"attempt {run.attempt}/{task.max_attempts}")
    fields: List[Tuple[str, object]] = [
        ("command", task.display_command + ("" if task.use_shell else "  [exec]")),
        ("cwd", task.cwd),
        ("env", environment_label(task.env)),
    ]
    queue = []
    if task.cancellable:
        queue.append("cancellable")
    if task.serial_group:
        queue.append(f"serial group {task.serial_group}")
    if task.retries:
        queue.append(f"retries {task.retries}")
    if task.gpu_label:
        queue.append(task.gpu_label)
    if task.mem_mib is not None:
        queue.append(task.mem_label)
    if task.timeout:
        queue.append(f"timeout {format_duration(task.timeout)}")
    fields.insert(0, ("host", task.hostname))
    if queue:
        fields.append(("options", " · ".join(queue)))
    fields.append(("submitted", format_time(task.submitted_at)))
    if task.resubmit_of is not None:
        fields.append(("resubmit of", f"task {task.resubmit_of}"))
    if task.updated_at is not None:
        fields.append(("updated", format_time(task.updated_at)))
    if task.cancel_requested:
        by = f" by {task.cancel_requested_by}" if task.cancel_requested_by else ""
        fields.append(("cancel", f"requested {format_time(task.cancel_requested_at)}{by}"))
    if task.message:
        fields.append(("note", task.message))
    if run is None:
        out, err = task.stdout_path or "(default)", task.stderr_path or "(default)"
        fields += [("output", out)] if out == err else [("stdout", out), ("stderr", err)]
        return "\n".join(["  ·  ".join(head), *_fields(fields)])

    ended = run.status.is_terminal
    end = format_time(run.end_time) if ended else "now"
    fields += [
        ("time", f"{format_time(run.start_time)} → {end}  ({format_duration(run.runtime(now))})"),
        ("result", run.result),
    ]
    if run.message and run.message not in run.result:
        fields.append(("message", run.message))
    if run.kill_reason is not None:
        signals = f"SIGTERM {format_time(run.term_sent_at)}"
        if run.kill_sent_at is not None:
            signals += f", SIGKILL {format_time(run.kill_sent_at)}"
        fields.append(("signals", f"{signals} ({run.kill_reason.value})"))
    if run.user_cpu_s is not None or run.max_rss is not None:
        fields.append(("resources", f"cpu {format_duration(run.user_cpu_s)} user / "
                                    f"{format_duration(run.sys_cpu_s)} sys · "
                                    f"max rss {format_bytes(run.max_rss)}"))
    fields.append(("pid / pgid", f"{run.pid or '-'} / {run.pgid or '-'}"))
    if run.merged_output:
        fields.append(("output", file_note(run.stdout_path, run.stdout_size, ended, files)))
    else:
        fields.append(("stdout", file_note(run.stdout_path, run.stdout_size, ended, files)))
        fields.append(("stderr", file_note(run.stderr_path, run.stderr_size, ended, files)))
    out = ["  ·  ".join(head), *_fields(fields)]
    if len(runs) > 1:
        out += ["", "runs", *("  " + line for line in format_runs_table(runs, now).splitlines())]
    return "\n".join(out)


def task_details_json(
    task: Task, runs: Sequence[TaskRun], sample: Optional[RunSample], stalled: bool
) -> Dict[str, Any]:
    """Machine-readable `show`. Environment values are left out (they may hold secrets)."""
    spec = dataclasses.asdict(task)
    spec.pop("run")
    env = spec.pop("env")
    spec["env_count"] = None if env is None else len(env)
    spec["display_command"] = task.display_command
    spec["owner"] = task_owner(task)
    spec["stalled"] = stalled
    return {
        "task": spec,
        "runs": [dataclasses.asdict(r) for r in runs],
        "latest_sample": dataclasses.asdict(sample) if sample else None,
    }


def format_process_tree(
    procs: Sequence[ProcInfo], cmdlines: Mapping[int, Optional[List[str]]],
    uptime: Optional[float], width: int = 200,
) -> str:
    """Processes as a tree (children under their parent), like `ps -f --forest`."""
    by_pid = {p.pid: p for p in procs}
    children: Dict[int, List[ProcInfo]] = {}
    roots = []
    for p in procs:
        if p.ppid in by_pid and p.ppid != p.pid:
            children.setdefault(p.ppid, []).append(p)
        else:
            roots.append(p)
    rows: List[List[str]] = []

    def walk(p: ProcInfo, depth: int) -> None:
        prefix = "  " * (depth - 1) + "└ " if depth else ""
        cmd = " ".join(cmdlines.get(p.pid) or []) or "?"
        elapsed = None if uptime is None else uptime - p.start_seconds
        rows.append([
            str(p.pid), str(p.ppid), p.state, format_duration(p.cpu_seconds),
            format_bytes(p.rss_bytes), format_duration(elapsed),
            prefix + truncate(cmd, max(10, width - len(prefix))),
        ])
        for child in children.get(p.pid, []):
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    return format_table(["PID", "PPID", "S", "CPU TIME", "RSS", "ELAPSED", "COMMAND"], rows)


SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: Sequence[Optional[float]], width: int) -> str:
    """Max per column of `values` split into `width` columns; blank where all None."""
    if not values:
        return ""
    width = max(1, min(width, len(values)))
    cols: List[Optional[float]] = []
    for i in range(width):
        chunk = [v for v in values[i * len(values) // width:(i + 1) * len(values) // width]
                 if v is not None]
        cols.append(max(chunk) if chunk else None)
    present = [v for v in cols if v is not None]
    top = max(present) if present else 0
    return "".join(
        " " if v is None else SPARK[0 if top <= 0 else min(7, int(v / top * 7.999))]
        for v in cols
    )


def format_usage(samples: Sequence[RunSample], now: float, width: int = 40) -> str:
    """One sparkline per metric over the run's samples, with min / max / last."""
    first, last = samples[0], samples[-1]
    rates: List[Optional[float]] = [None]
    for a, b in zip(samples, samples[1:]):
        written = [(x or 0) + (y or 0) for x, y in ((a.stdout_bytes, a.stderr_bytes),
                                                    (b.stdout_bytes, b.stderr_bytes))]
        rates.append(max(0.0, written[1] - written[0]) / (b.ts - a.ts) if b.ts > a.ts else None)
    metrics: List[Tuple[str, List[Optional[float]], Callable[[float], str]]] = [
        ("cpu", [s.cpu_pct for s in samples], lambda v: f"{v:.0f}%"),
        ("rss", [float(s.rss_bytes) for s in samples], format_bytes),
        ("gpu mem", [s.gpu_mem_mib for s in samples],
         lambda v: format_bytes(v * 1024 * 1024)),
        ("gpu util", [s.gpu_util for s in samples], lambda v: f"{v:.0f}%"),
        ("procs", [float(s.nproc) for s in samples], lambda v: f"{v:.0f}"),
        ("output", rates, lambda v: format_bytes(v) + "/s"),
    ]
    rows = []
    for name, values, fmt in metrics:
        present = [v for v in values if v is not None]
        if not present:
            continue
        last_value = values[-1]
        rows.append([name, sparkline(values, width), fmt(min(present)), fmt(max(present)),
                     "-" if last_value is None else fmt(last_value)])
    title = (f"usage, {format_time(first.ts)} → {format_time(last.ts)} "
             f"({len(samples)} samples, one each minute)")
    out = [title, *("  " + line for line in
                    format_table(["", "HISTORY", "MIN", "MAX", "LAST"], rows).splitlines())]
    quiet = "no output yet" if last.last_output_at is None else \
        f"last output {format_duration(now - last.last_output_at)} ago"
    out.append(f"  {quiet}")
    return "\n".join(out)


def gpu_status(index: int, gpus: GpuAvailability, idle_now: AbstractSet[int]) -> str:
    if index in gpus.booked:
        return f"booked by task {gpus.booked[index]}"
    if index not in gpus.known:
        return "no fresh telemetry"
    if index in gpus.idle:
        return "available"
    if index in idle_now:
        return "idle, observing"
    return "busy"


def describe_value(name: str, value: object) -> str:
    if value is None:
        return "-"
    if name == "timeout":
        return format_duration(float(value))  # type: ignore[arg-type]
    if isinstance(value, bool):
        return "yes" if value else "no"
    if name == "args":
        return shlex.join(value) or "(none)"  # type: ignore[arg-type]
    if name == "gpu_ids":
        return ",".join(map(str, value)) or "any"  # type: ignore[call-overload]
    return str(value)


def describe_change(name: str, old: object, new: object) -> str:
    label = {"submitted_by": "owner", "num_gpus": "gpus", "stdout_path": "stdout",
             "stderr_path": "stderr", "serial_group": "serial group",
             "gpu_ids": "gpu ids"}.get(name, name)
    return f"  {label}: {describe_value(name, old)} → {describe_value(name, new)}"
