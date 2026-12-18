"""Command line interface: `tsched <command>`."""

import argparse
import io
import json
import logging
import os
import shlex
import sqlite3
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, TextIO, Tuple

from ml_task_scheduler.availability import compute_availability, history_window_start
from ml_task_scheduler.clock import Clock, SystemClock
from ml_task_scheduler.config import POOL, Config, HostConfig, load_config
from ml_task_scheduler.daemon import AlreadyRunning, install_stop_handlers, run_loop, single_instance
from ml_task_scheduler.durations import format_duration, parse_duration
from ml_task_scheduler.formatting import (
    describe_change,
    environment_label,
    format_bytes,
    format_env_diff,
    format_process_tree,
    format_table,
    format_task_overview,
    format_task_table,
    format_usage,
    truncate,
    task_details_json,
)
from ml_task_scheduler.gpu import GpuReader, NvmlGpuReader
from ml_task_scheduler.heartbeat import Heartbeat, read_heartbeat, running_summary, write_heartbeat
from ml_task_scheduler.models import (
    ON_STALL_ACTIONS,
    TERMINAL_STATES,
    RunSample,
    RunStatus,
    Task,
    TaskRun,
    TaskState,
)
from ml_task_scheduler.notify import Notifier, SchedulerStart
from ml_task_scheduler.interactive import (
    Aborted,
    FormContext,
    Prompter,
    ask_task,
    submit_command,
    summary,
    update_command,
)
from ml_task_scheduler.observe import file_info, is_stalled, recent_gpus, stall_minutes_of, tail_lines
from ml_task_scheduler.owner import owned_by, task_owner
from ml_task_scheduler.plot import render_history
from ml_task_scheduler.policy import in_queue, queue_positions
from ml_task_scheduler.process import PosixProcessManager, ProcessManager
from ml_task_scheduler.pruner import Pruner
from ml_task_scheduler.scheduler import Scheduler, injected_environment
from ml_task_scheduler.service import TaskNotFound, TaskService, check_owner, parse_gpu_ids
from ml_task_scheduler.remote import RemoteGpuReader, RemoteProcessManager, Ssh, remote_environment
from ml_task_scheduler.messaging import Http, http_request, make_notifier
from ml_task_scheduler.gateway import Gateway, gateway_argv
from ml_task_scheduler.members import authorized_line
from ml_task_scheduler.storage import Repository, open_repository
from ml_task_scheduler.storage.hosts import HostsRepository
from ml_task_scheduler.telemetry import TelemetryDaemon


def _ssh(config: Config, host: HostConfig) -> Ssh:
    key = config.key_path
    return Ssh(host, config.ssh_options, config.ssh_timeout,
               key=str(key) if key is not None else None)


def _default_gpu_reader(config: Config, host: HostConfig) -> GpuReader:  # pragma: no cover
    if host.is_remote:
        return RemoteGpuReader(_ssh(config, host))
    return NvmlGpuReader()


def _default_process_manager(config: Config, host: HostConfig) -> ProcessManager:
    if host.is_remote:
        return RemoteProcessManager(_ssh(config, host))
    return PosixProcessManager()


@dataclass
class Runtime:
    """Everything the CLI takes from the outside world; replaced wholesale in tests."""

    clock: Clock = field(default_factory=SystemClock)
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    getcwd: Callable[[], str] = os.getcwd
    out: TextIO = field(default_factory=lambda: sys.stdout)
    err: TextIO = field(default_factory=lambda: sys.stderr)
    sleep: Callable[[float], None] = time.sleep
    stop: threading.Event = field(default_factory=threading.Event)
    gpu_reader: Callable[[Config, HostConfig], GpuReader] = _default_gpu_reader
    process_manager: Callable[[Config, HostConfig], ProcessManager] = _default_process_manager
    http: Http = http_request
    terminal_width: Callable[[], int] = lambda: shutil.get_terminal_size().columns
    install_signal_handlers: bool = True
    input: Callable[[str], str] = input
    is_interactive: Callable[[], bool] = lambda: sys.stdin.isatty() and sys.stdout.isatty()
    setup_line_editing: Callable[[], None] = lambda: setup_readline()
    user: Optional[str] = None
    """The verified account asking (set by the gateway); None: whoever runs this process,
    the coordinator's account."""


@dataclass
class Context:
    args: argparse.Namespace
    config: Config
    repo: Repository
    """All hosts (storage/hosts.py)."""
    rt: Runtime
    target: str = POOL
    """The host new tasks go to: --host, else the config's default_host."""

    @property
    def user(self) -> Optional[str]:
        """The account asking, None for the coordinator's (which may change any task)."""
        user = self.rt.user
        return None if self.config.is_coordinator(user) else user

    @property
    def tasks(self) -> TaskService:
        user = self.user
        cfg = self.config
        out, err = ((cfg.default_stdout_template, cfg.default_stderr_template) if user is None
                    else (cfg.user_stdout_template, cfg.user_stderr_template))
        return TaskService(self.repo, self.rt.clock, self.target, out, err, self.known_gpus,
                           cwd_exists=self.cwd_exists,
                           is_local=lambda host: (user is None and host != POOL
                                                  and not self.is_remote(host)),
                           user=user,
                           output_check=lambda host, path: self.processes(
                               host, user).output_problem(path),
                           hosts_allowed=self.hosts_joined)

    def hosts_joined(self) -> FrozenSet[str]:
        """The hosts where the asking account may run tasks."""
        if self.user is None:
            return frozenset(h.name for h in self.config.machines)
        return frozenset(h for u, h in self.repo.list_members() if u == self.user)

    def cwd_exists(self, host: str, path: str) -> bool:
        """Whether `path` is a directory on `host` (the pool: on any host), as the account
        the task will run as."""
        hosts = sorted(self.hosts_joined()) if host == POOL else [host]
        for name in hosts:
            try:
                if self.processes(name, self.user).is_dir(path):
                    return True
            except Exception as exc:  # an unreachable host cannot confirm it
                print(f"warning: cannot check {path} on {name}: {exc}", file=self.rt.err)
        return False

    def known_gpus(self) -> FrozenSet[int]:
        """The GPUs of the target host (fresh telemetry), empty if unknown or the pool."""
        since = self.rt.clock.now() - self.config.telemetry_stale_seconds
        return recent_gpus((r for r in self.repo.gpu_history_since(since)
                            if r.hostname == self.target), since)

    def processes(self, host: str, user: Optional[str] = None) -> ProcessManager:
        """Processes and files of a host (over SSH for a remote one), as `user` (None: the
        coordinator's account)."""
        return self.rt.process_manager(self.config, self.config.host_as(host, user))

    def task_processes(self, task: Task) -> Optional[ProcessManager]:
        """Where `task`'s processes and files are, as the account it runs as; None when they
        are on this machine under this account (read directly)."""
        if task.hostname == POOL:
            return None
        if self.config.is_coordinator(task.run_as) and not self.is_remote(task.hostname):
            return None
        return self.processes(task.hostname, task.run_as)

    def private(self, task: Task) -> bool:
        """Whether `task` belongs to another account than the asking one: its output,
        processes and environment (which may hold tokens) are not shown."""
        return not self.tasks.may_change(task)

    def is_remote(self, host: str) -> bool:
        return host != POOL and self.config.host(host).is_remote

    def print(self, text: str = "") -> None:
        print(text, file=self.rt.out)


# ---- commands ------------------------------------------------------------------------------

def parse_command(a: argparse.Namespace) -> Optional[str]:
    """The command line after `--`, None if not given. One word is the command line as is
    (`-- 'source x && python t.py'`); several words are joined with shell quoting."""
    parts = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shlex.join(parts)


def output_paths(a: argparse.Namespace) -> Tuple[Optional[str], Optional[str]]:
    if a.log and (a.stdout or a.stderr):
        raise ValueError("--log cannot be combined with --stdout / --stderr")
    return a.log or a.stdout, a.log or a.stderr


def _print_outputs(ctx: Context, task: Task) -> None:
    if task.stdout_path == task.stderr_path:
        ctx.print(f"  output: {task.stdout_path}")
    else:
        ctx.print(f"  stdout: {task.stdout_path}")
        ctx.print(f"  stderr: {task.stderr_path}")


def _submitted(ctx: Context, task: Task) -> int:
    ctx.print(f"submitted task {task.task_id}"
              + (f" (serial group {task.serial_group})" if task.serial_group else ""))
    _print_outputs(ctx, task)
    notifier = _notifier(ctx)
    if notifier is not None:
        notifier.task_submitted(task, ctx.tasks.list([TaskState.RUNNING, TaskState.PENDING]))
    return 0


PRIORITY_GONE = ("--priority was removed: tasks run in submission order. Use --cancellable to "
                 "tag a task that anyone may cancel.")


def _stall_minutes(text: Optional[str]) -> Optional[float]:
    """`--stall`: a duration in minutes; "0" turns stall detection off; None: not given."""
    if text is None:
        return None
    if text.strip() == "0":
        return 0.0
    return parse_duration(text) / 60


def parse_mem(text: str) -> float:
    """--mem: GPU memory per GPU, '40G', '40g', '40960M' or a number of GiB; MiB."""
    t = text.strip().upper().removesuffix("B")
    unit = {"G": 1024.0, "M": 1.0, "T": 1024.0 ** 2}.get(t[-1:], None)
    try:
        value = float(t[:-1] if unit else t) * (unit or 1024.0)
    except ValueError:
        raise ValueError(f"invalid --mem {text!r}: use e.g. 40G or 24000M") from None
    if value <= 0:
        raise ValueError("--mem must be more than 0")
    return value


def _check_pool_options(ctx: Context, gpu_ids: Sequence[int], force: bool,
                        serial: Optional[str]) -> None:
    if ctx.target != POOL:
        return
    if gpu_ids or force or serial:
        raise ValueError("--gpu-ids, --now and --serial need a specific host: add "
                         f"--host {' or --host '.join(h.name for h in ctx.config.machines)}")


def cmd_submit(ctx: Context) -> int:
    a = ctx.args
    if a.priority is not None:
        raise ValueError(PRIORITY_GONE)
    if a.interactive:
        return _submit_interactive(ctx)
    gpu_ids = parse_gpu_ids(a.gpu_ids) if a.gpu_ids is not None else []
    _check_pool_options(ctx, gpu_ids, a.force, a.serial)
    if a.gpus is None and not gpu_ids:
        raise ValueError("--gpus is required (or use -i to be asked for everything)")
    command = parse_command(a)
    if command is None:
        raise ValueError("missing command, usage: tsched submit --gpus N -- COMMAND")
    stdout, stderr = output_paths(a)
    task = ctx.tasks.submit(
        command=command,
        num_gpus=len(gpu_ids) if a.gpus is None else a.gpus,
        cwd=a.cwd or ctx.rt.getcwd(),
        env=dict(ctx.rt.environ),
        cancellable=a.cancellable is not False,
        timeout=parse_duration(a.timeout) if a.timeout else None,
        retries=a.retries,
        force=a.force,
        gpu_ids=gpu_ids,
        stdout_path=stdout,
        stderr_path=stderr,
        serial_group=a.serial,
        submitted_by=a.owner if a.owner is not None else ctx.rt.environ.get("USER"),
        mem_mib=parse_mem(a.mem) if a.mem else None,
        stall_minutes=_stall_minutes(a.stall),
        on_stall=a.on_stall or "notify",
    )
    return _submitted(ctx, task)


def _prompter(ctx: Context, flags: Sequence[str]) -> Prompter:
    if flags:
        raise ValueError(f"-i asks for everything; it cannot be combined with "
                         f"{', '.join(flags)}")
    if not ctx.rt.is_interactive():
        raise ValueError("-i needs a terminal; pass the options instead (see --help)")
    ctx.rt.setup_line_editing()
    return Prompter(ctx.rt.input, ctx.rt.out)


def _form_context(ctx: Context) -> FormContext:
    return FormContext(
        cwd=ctx.rt.getcwd(),
        default_stdout=ctx.config.default_stdout_template,
        default_stderr=ctx.config.default_stderr_template,
        guess_owner=lambda cwd: ctx.rt.environ.get("USER"),
        known_gpus=ctx.known_gpus(),
    )


def _given_flags(ctx: Context, ignore: Sequence[str]) -> List[str]:
    """Options of the current subcommand that differ from their defaults."""
    sub = SUBPARSERS[ctx.args.cmd]
    given = []
    for action in sub._actions:
        if not action.option_strings or action.dest in ignore:
            continue
        if getattr(ctx.args, action.dest, None) != action.default:
            given.append(action.option_strings[-1])
    if ctx.args.command:
        given.append("a command")
    return given


def _submit_interactive(ctx: Context) -> int:
    p = _prompter(ctx, _given_flags(ctx, ("interactive", "help")))
    form = _form_context(ctx)
    try:
        answers = ask_task(p, form)
        p.say("")
        for line in summary(answers, form.guess_owner(answers.cwd),
                            environment_label(ctx.rt.environ)):
            p.say(line)
        p.say("")
        p.say("Equivalent command:")
        p.say("  " + submit_command(answers, form.cwd, form.default_stdout, form.default_stderr))
        if not p.yes_no("Submit?", True):
            raise Aborted()
    except Aborted:
        ctx.print("nothing submitted")
        return 1
    return _submitted(ctx, ctx.tasks.submit(env=dict(ctx.rt.environ), **answers.fields()))


def _report_update(ctx: Context, task: Task, diff: Mapping[str, Tuple[object, object]]) -> int:
    if not diff:
        ctx.print(f"task {task.task_id}: nothing changed")
        return 0
    ctx.print(f"updated task {task.task_id}")
    for name, (old, new) in diff.items():
        ctx.print(describe_change(name, old, new))
    return 0


def _queue_place(a: argparse.Namespace) -> Optional[Dict[str, object]]:
    """TaskService.move arguments from --first / --last / --before / --after, None if none
    was given; raises ValueError if --by is missing or given alone."""
    place: Optional[Dict[str, object]] = None
    if a.first or a.last or a.before is not None or a.after is not None:
        place = {"before": a.before, "after": a.after, "last": a.last}
    if place is not None and a.by is None:
        raise ValueError("--first, --last, --before and --after need --by NAME: your name, "
                         "the owner of the task")
    if place is None and a.by is not None:
        raise ValueError("--by is only for --first, --last, --before and --after")
    return place


def _move(ctx: Context, task_id: int, by: str, saved: bool, **place: object) -> int:
    """Move the pending task among its owner's; `saved`: other changes were saved before."""
    try:
        mine = ctx.tasks.move(task_id, by, **place)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ValueError(f"{exc}" + ("; the other changes were saved" if saved else "")
                         ) from None
    places = queue_positions(ctx.tasks.list([TaskState.PENDING]))
    ctx.print(f"task {task_id} is #{places.get(task_id)} in the queue (of {len(places)})")
    if len(mine) > 1:
        ctx.print(f"queued tasks of {check_owner(by)}, in start order:")
        for t in mine:
            ctx.print(f"  #{places.get(t.task_id or 0, '?'):<4} {t.task_id:<5} "
                      f"{truncate(t.display_command, 60)}")
    return 0


def cmd_update(ctx: Context) -> int:
    a = ctx.args
    task = ctx.tasks.get(a.task_id)
    if a.interactive:
        return _update_interactive(ctx, task)
    place = _queue_place(a)
    changes: Dict[str, object] = {}
    if a.owner is not None:
        changes["submitted_by"] = a.owner
    if a.cwd is not None:
        changes["cwd"] = a.cwd
    if a.gpus is not None:
        changes["num_gpus"] = a.gpus
    if a.priority is not None:
        raise ValueError(PRIORITY_GONE)
    if a.cancellable is not None:
        changes["cancellable"] = a.cancellable
    if a.retries is not None:
        changes["retries"] = a.retries
    if a.timeout is not None and a.no_timeout:
        raise ValueError("--timeout cannot be combined with --no-timeout")
    if a.timeout is not None:
        changes["timeout"] = parse_duration(a.timeout)
    if a.no_timeout:
        changes["timeout"] = None
    if a.stall is not None:
        changes["stall_minutes"] = _stall_minutes(a.stall)
    if a.on_stall is not None:
        changes["on_stall"] = a.on_stall
    if a.serial is not None and a.no_serial:
        raise ValueError("--serial cannot be combined with --no-serial")
    if a.serial is not None:
        changes["serial_group"] = a.serial
    if a.no_serial:
        changes["serial_group"] = None
    if a.force is not None:
        changes["force"] = a.force
    if a.gpu_ids is not None and a.no_gpu_ids:
        raise ValueError("--gpu-ids cannot be combined with --no-gpu-ids")
    if a.gpu_ids is not None:
        changes["gpu_ids"] = parse_gpu_ids(a.gpu_ids)
    if a.no_gpu_ids or (a.force is False and a.gpu_ids is None):
        changes["gpu_ids"] = []  # --no-now alone: queue on any GPUs
    if a.mem is not None and a.no_mem:
        raise ValueError("--mem cannot be combined with --no-mem")
    if a.mem is not None:
        changes["mem_mib"] = parse_mem(a.mem)
    if a.no_mem:
        changes["mem_mib"] = None
    if task.hostname == POOL:
        _check_pool_options(replace(ctx, target=POOL), changes.get("gpu_ids", []) or [],
                            bool(changes.get("force")), changes.get("serial_group"))  # type: ignore
    stdout, stderr = output_paths(a)
    if stdout:
        changes["stdout_path"] = stdout
    if stderr:
        changes["stderr_path"] = stderr
    command = parse_command(a)
    if command is not None:
        changes.update(command=command, args=[], use_shell=True)
    if not changes and place is None:
        raise ValueError("nothing to update; pass the options to change (see --help) or -i")
    if changes:
        task, diff = ctx.tasks.update(a.task_id, **changes)
        _report_update(ctx, task, diff)
    if place is not None:
        return _move(ctx, a.task_id, a.by, bool(changes), **place)
    return 0


def _update_interactive(ctx: Context, task: Task) -> int:
    if task.state.is_terminal:
        raise ValueError(f"task {task.task_id} is {task.state.value}; finished tasks cannot "
                         "be updated")
    p = _prompter(ctx, _given_flags(ctx, ("interactive", "help")))
    if task.state == TaskState.RUNNING:
        p.say(f"task {task.task_id} is running: only owner and timeout can be changed")
    form = _form_context(ctx)
    try:
        answers = ask_task(p, form, base=task)
        fields = answers.fields()
        if answers.command == task.display_command:  # unchanged: keep it as stored
            for name in ("command", "args", "use_shell"):
                fields.pop(name)
        defaults = {"stdout_path": form.default_stdout, "stderr_path": form.default_stderr}
        for name, default in defaults.items():  # not set (default) and kept: stays unset
            if getattr(task, name) is None and fields[name] == default:
                fields.pop(name)
        if task.state == TaskState.RUNNING:
            fields = {k: fields[k] for k in ("submitted_by", "timeout")}
        changed = {k for k, v in fields.items() if v != getattr(task, k)}
        # the owner (as entered) may start a queued task before their other pending tasks
        owner = task_owner(replace(task, submitted_by=answers.submitted_by))
        first = (task.state == TaskState.PENDING and in_queue(task) and owner is not None
                 and p.yes_no(f"Start it before the other pending tasks of {owner}?", False))
        if not changed and not first:
            ctx.print(f"task {task.task_id}: nothing changed")
            return 0
        p.say("")
        for name in sorted(changed):
            p.say(describe_change(name, getattr(task, name), fields[name]))
        if first:
            p.say(f"  place: before the other pending tasks of {owner}")
        p.say("")
        p.say("Equivalent command:")
        command = update_command(task.task_id or 0, changed, answers)
        p.say("  " + command + (" " + shlex.join(["--first", "--by", owner or ""]) if first
                                else ""))
        if not p.yes_no("Apply?", True):
            raise Aborted()
    except Aborted:
        ctx.print("nothing changed")
        return 1
    if changed:
        updated, diff = ctx.tasks.update(task.task_id or 0, **fields)
        _report_update(ctx, updated, diff)
    if first:
        return _move(ctx, task.task_id or 0, owner or "", bool(changed))
    return 0


def _notifier(ctx: Context) -> Optional[Notifier]:
    """None when no messaging provider is configured, or (with a warning) cannot be used."""
    try:
        return make_notifier(ctx.config, ctx.rt.http)
    except (OSError, ValueError) as exc:
        print(f"warning: no notifications: {exc}", file=ctx.rt.err)
        return None


def _parse_states(values: Optional[Sequence[str]]) -> Optional[List[TaskState]]:
    if not values:
        return None
    states = []
    for value in values:
        for name in value.split(","):
            try:
                states.append(TaskState(name.strip().lower()))
            except ValueError:
                choices = ", ".join(s.value for s in TaskState)
                raise ValueError(f"invalid state {name!r}, expected one of: {choices}") from None
    return states


def _latest_samples(ctx: Context, tasks: Sequence[Task]) -> Dict[int, RunSample]:
    """Latest sample of each running task, by task id."""
    runs = {t.task_id: t.run for t in tasks
            if t.state == TaskState.RUNNING and t.run and t.run.run_id is not None}
    samples = ctx.repo.latest_run_samples(r.run_id for r in runs.values() if r.run_id)
    return {tid: samples[r.run_id] for tid, r in runs.items()
            if tid is not None and r.run_id in samples}


def _is_stalled(ctx: Context, task: Task, sample: Optional[RunSample]) -> bool:
    return task.state == TaskState.RUNNING and is_stalled(
        task.run, sample, ctx.rt.clock.now(), stall_minutes_of(task, ctx.config.stall_minutes),
        shared_gpu=task.mem_mib is not None)


def _is_lost(task: Task) -> bool:
    return (task.state == TaskState.FAILED and task.run is not None
            and task.run.status == RunStatus.LOST)


def cmd_cancel(ctx: Context) -> int:
    if check_owner(ctx.args.by) is None:
        raise ValueError("--by must name who is cancelling")
    status = 0
    for task_id in ctx.args.task_ids:
        try:
            before = ctx.tasks.get(task_id)
            lost = _is_lost(before)
            task = (before if before.state.is_terminal and not lost
                    else ctx.tasks.cancel(task_id, ctx.args.by))
        except TaskNotFound as exc:
            print(f"error: {exc}", file=ctx.rt.err)
            status = 1
            continue
        if lost:
            by = task.cancel_requested_by
            ctx.print(f"task {task_id} failed (lost), cancelled by {by}: "
                      "'resubmit --lost' leaves it out")
        elif before.state.is_terminal:
            ctx.print(f"task {task_id} already {task.state.value}")
        elif task.state == TaskState.RUNNING:
            ctx.print(f"task {task_id} is running; the scheduler will stop it")
        else:
            ctx.print(f"task {task_id} {task.state.value}")
    return status


def cmd_resubmit(ctx: Context) -> int:
    """Submit finished tasks again as new tasks, with their environment and options."""
    a = ctx.args
    if bool(a.task_ids) == a.lost:
        raise ValueError("give task numbers or --lost")
    changes: Dict[str, object] = {}
    if a.gpus is not None:
        changes["num_gpus"] = a.gpus
    if a.priority is not None:
        raise ValueError(PRIORITY_GONE)
    if a.cancellable is not None:
        changes["cancellable"] = a.cancellable
    if a.owner is not None:
        changes["submitted_by"] = check_owner(a.owner)
    if a.host is not None:
        changes["hostname"] = a.host
    if a.lost:
        since = ctx.rt.clock.now() - parse_duration(a.since)
        tasks = ctx.tasks.lost(since)
        if not tasks:
            ctx.print(f"no lost tasks in the last {a.since} that were not resubmitted")
            return 0
        ctx.print(f"lost tasks of the last {a.since}:")
        ctx.print(format_task_table(tasks, ctx.rt.clock.now()))
        if not a.yes:
            if not ctx.rt.is_interactive():
                raise ValueError("add -y to resubmit them")
            ctx.rt.setup_line_editing()
            try:
                ok = Prompter(ctx.rt.input, ctx.rt.out).yes_no(
                    f"Resubmit these {len(tasks)} tasks?", False)
            except Aborted:
                ok = False
            if not ok:
                ctx.print("nothing submitted")
                return 1
        ids = [t.task_id or 0 for t in tasks]
    else:
        ids = a.task_ids
        for task_id in ids:  # check them all before submitting any
            task = ctx.tasks.get(task_id)
            if not task.state.is_terminal:
                raise ValueError(f"task {task_id} is {task.state.value}; only finished tasks "
                                 "can be resubmitted")
    notifier = _notifier(ctx)
    for task_id in ids:
        task = ctx.tasks.resubmit(task_id, **changes)
        ctx.print(f"task {task_id} resubmitted as task {task.task_id}")
        if notifier is not None:
            notifier.task_submitted(task, ctx.tasks.list([TaskState.RUNNING, TaskState.PENDING]))
    return 0


def read_last_lines(path: Path, lines: int, block: int = 64 * 1024) -> Tuple[bytes, int]:
    """(the last `lines` lines of `path`, its size)."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        start, data = size, b""
        while start > 0 and data.count(b"\n") <= lines:
            start = max(0, start - block)
            f.seek(start)
            data = f.read(size - start)
    kept = data.split(b"\n")
    if data.endswith(b"\n"):
        kept = kept[:-1]
    text = b"\n".join(kept[-lines:]) if lines else b""
    return text + (b"\n" if text and data.endswith(b"\n") else b""), size


def follow_file(
    path: Path,
    is_done: Callable[[], bool],
    out: TextIO,
    sleep: Callable[[float], None],
    poll_interval: float = 1.0,
    start: int = 0,
) -> None:
    """Print `path` from byte `start` as it grows until `is_done()` and all is printed."""
    pos = start
    while True:
        done = is_done()
        if path.is_file():
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read()
            pos += len(data)
            out.write(data.decode(errors="replace"))
            out.flush()
        if done:
            return
        sleep(poll_interval)


def _pick_run(ctx: Context, task: Task, attempt: Optional[int]) -> Optional[TaskRun]:
    runs = ctx.tasks.runs(task.task_id or 0)
    if attempt is None:
        return runs[-1] if runs else None
    for run in runs:
        if run.attempt == attempt:
            return run
    raise ValueError(f"task {task.task_id} has no attempt {attempt} "
                     f"(attempts: {', '.join(str(r.attempt) for r in runs) or 'none'})")


def exit_status(task: Task) -> int:
    """Shell-style status of a finished task: its exit code, 128 + n for signal n."""
    if task.state == TaskState.SUCCEEDED:
        return 0
    run = task.run
    if run is not None and run.signal:
        try:
            return 128 + signal.Signals[run.signal].value
        except KeyError:
            return 1
    if run is not None and run.exit_code:
        return run.exit_code
    return 1


def cmd_status(ctx: Context) -> int:
    if ctx.args.task_id is None:
        return _status_list(ctx)
    if ctx.args.owner is not None:
        raise ValueError("--owner lists a person's tasks; it cannot be combined with TASK_ID")
    return _status_task(ctx)


def _status_list(ctx: Context) -> int:
    a = ctx.args
    owner = check_owner(a.owner) if a.owner is not None else None

    def mine(tasks: List[Task]) -> List[Task]:
        return [t for t in tasks if owner is None or owned_by(t, owner)]

    if a.all or a.state:
        tasks = mine(ctx.tasks.list(_parse_states(a.state)))
        hidden = 0
    else:
        active = mine(ctx.tasks.list([TaskState.RUNNING, TaskState.PENDING]))
        finished = mine(ctx.tasks.list(sorted(TERMINAL_STATES, key=lambda s: s.value)))
        shown = finished[-a.recent:] if a.recent > 0 else []
        hidden = len(finished) - len(shown)
        tasks = sorted(active + shown, key=lambda t: t.task_id or 0)
    if a.host is not None:
        tasks = [t for t in tasks if t.hostname == a.host]
    if not tasks and a.json:
        ctx.print("[]")
    elif not tasks:
        ctx.print(f"no tasks of {owner}" if owner else "no tasks")
    else:
        samples = _latest_samples(ctx, tasks)
        stalled = {t.task_id for t in tasks
                   if t.task_id is not None and _is_stalled(ctx, t, samples.get(t.task_id))}
        places = _queue_places(ctx.tasks.list([TaskState.PENDING]))
        if a.json:
            ctx.print(json.dumps([_task_summary(t, places.get(t.task_id or 0),
                                                t.task_id in stalled) for t in tasks], indent=2))
        else:
            ctx.print(format_task_table(tasks, ctx.rt.clock.now(), stalled, places))
    if hidden and not a.json:  # --json output must stay pure JSON
        ctx.print(f"({hidden} older finished tasks not shown; use --all)")
    return 0


def _queue_places(pending: Sequence[Task]) -> Dict[int, int]:
    """Place of each pending task in its host's queue (the pool is a queue of its own)."""
    places: Dict[int, int] = {}
    for host in {t.hostname for t in pending}:
        places.update(queue_positions(t for t in pending if t.hostname == host))
    return places


def _task_summary(task: Task, place: Optional[int], stalled: bool) -> Dict[str, object]:
    """One task of `tsched status --json`."""
    run = task.current_run or task.run
    return {
        "id": task.task_id, "host": task.hostname, "state": task.state.value,
        "run_as": task.run_as, "place": place, "owner": task_owner(task), "gpus": task.num_gpus,
        "mem_gib": None if task.mem_mib is None else round(task.mem_mib / 1024, 1),
        "assigned": task.assigned_gpus, "attempt": task.attempt,
        "submitted_at": task.submitted_at, "started_at": task.started_at,
        "finished_at": task.finished_at, "result": run.short_result if run else None,
        "stalled": stalled, "cwd": task.cwd, "command": task.display_command,
    }


REMOTE_TAIL_BYTES = 256 * 1024
REMOTE_LOG_BYTES = 64 * 1024 * 1024


def _log_section(run: TaskRun, name: str, lines: int,
                 remote: Optional[ProcessManager] = None) -> Optional[str]:
    """The last `lines` lines of one output stream: the file, else the saved tail.
    `remote`: the run's host, when it is not this machine."""
    stderr = name == "stderr"
    path_text = run.stderr_path if stderr else run.stdout_path
    saved = run.stderr_tail if stderr and not run.merged_output else run.stdout_tail
    path = Path(path_text) if path_text else None
    remote_text = (remote.read_tail(path_text, REMOTE_TAIL_BYTES)[1]
                   if remote is not None and path_text else None)
    if remote_text is not None:
        text, note = tail_lines(remote_text, lines) + "\n", ""
    elif remote is None and path is not None and path.is_file():
        text, note = read_last_lines(path, lines)[0].decode(errors="replace"), ""
    elif saved:
        text, note = tail_lines(saved, lines) + "\n", ", saved when the run ended (file gone)"
    else:
        return None
    if not text.strip():
        return None
    return f"--- {name}, last {lines} lines{note} ---\n{text.rstrip(chr(10))}"


def _status_text(ctx: Context, task: Task, runs: Sequence[TaskRun], run: Optional[TaskRun],
                 a: argparse.Namespace) -> str:
    now = ctx.rt.clock.now()
    current = (run is not None and run.attempt == runs[-1].attempt
               and task.state == TaskState.RUNNING)
    sample = _latest_samples(ctx, [task]).get(task.task_id or 0) if current else None
    remote = ctx.task_processes(task)
    files = remote.file_info if remote is not None else file_info
    parts = [format_task_overview(task, runs, run, now, _is_stalled(ctx, task, sample), files)]
    if run is None:
        return parts[0]
    if ctx.private(task):
        parts.append(f"(output and processes are visible to {task.run_as or 'the coordinator'} "
                     "only)")
        return "\n\n".join(parts)
    if current and run.pgid is not None:
        processes = remote or ctx.processes(task.hostname)
        procs = processes.session_processes(run.pgid)
        if procs:
            cmdlines = {p.pid: processes.cmdline(p.pid) for p in procs}
            parts.append("processes\n" + indent(format_process_tree(
                procs, cmdlines, processes.uptime(),
                width=max(40, ctx.rt.terminal_width() - 52))))
        else:
            parts.append("processes\n  none left in the session")
    samples = ctx.repo.run_samples(run.run_id) if run.run_id is not None else []
    if samples:
        parts.append(format_usage(samples, now, max(20, min(60, ctx.rt.terminal_width() - 50))))
    if run.merged_output:
        streams = ["output"]
    else:
        streams = ["stderr"] if a.stderr else ["stdout", "stderr"]
    logs = [section for name in streams
            if (section := _log_section(run, name, a.lines, remote))]
    parts += logs or ["(no output yet)"]
    return "\n\n".join(parts)


def _without_output(data: object) -> object:
    """`data` (task JSON) without output tails."""
    if isinstance(data, dict):
        return {k: _without_output(v) for k, v in data.items()
                if k not in ("stdout_tail", "stderr_tail")}
    if isinstance(data, list):
        return [_without_output(v) for v in data]
    return data


def indent(text: str, prefix: str = "  ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def _status_task(ctx: Context) -> int:
    a = ctx.args
    task = ctx.tasks.get(a.task_id)
    runs = ctx.tasks.runs(a.task_id)
    run = _pick_run(ctx, task, a.attempt)
    if a.json:
        sample = _latest_samples(ctx, [task]).get(a.task_id)
        stalled = _is_stalled(ctx, task, sample)
        details = task_details_json(task, runs, sample, stalled)
        ctx.print(json.dumps(_without_output(details) if ctx.private(task) else details,
                             indent=2))
        return 0
    if ctx.private(task) and (a.env or a.env_diff or a.follow or a.log):
        raise ValueError(f"task {task.task_id} runs as {task.run_as or 'the coordinator'}; "
                         "only they can see its output and environment")
    if a.env or a.env_diff:
        return _print_env(ctx, task, run, a.env_diff)
    if a.follow:
        return _follow(ctx, task, a)
    if a.log or a.path:
        return _print_log(ctx, task, run, a)
    ctx.print(_status_text(ctx, task, runs, run, a))
    return 0


def _follow_remote(ctx: Context, pm: ProcessManager, path: str, done: Callable[[], bool],
                   lines: int, interval: float) -> None:
    """Print a remote output file as it grows (polled over SSH) until `done()`."""
    size, text = pm.read_tail(path, REMOTE_TAIL_BYTES)
    if text and lines:
        ctx.rt.out.write(tail_lines(text, lines) + "\n")
    seen = size or 0
    while True:
        finished = done()
        size, text = pm.read_tail(path, REMOTE_TAIL_BYTES)
        if size is not None and text is not None and size > seen:
            new = size - seen
            ctx.rt.out.write(text[-new:] if new < len(text) else text)
            ctx.rt.out.flush()
            seen = size
        if finished:
            return
        ctx.rt.sleep(interval)


def task_environment(task: Task, run: Optional[TaskRun], remote: bool = False
                     ) -> Tuple[Dict[str, str], List[str]]:
    """The environment the task's run gets (`run` None: its next run), and notes on what is
    not known yet. Variables in the command line itself come on top of this. `remote`: it
    runs on another machine, which gets only the portable part (remote.py)."""
    env = remote_environment(task.env or {}) if remote else dict(task.env or {})
    notes = []
    if remote:
        notes.append("on another machine a task keeps only portable variables and a plain "
                     "PATH; activate environments in the command")
    if task.env is None:
        notes.append("the task uses the scheduler daemon's environment, which tsched does "
                     "not store; only what tsched adds is shown")
    if run is None:
        injected = injected_environment(task.task_id or 0, [], task.attempt + 1)
        for later in ("CUDA_VISIBLE_DEVICES", "TSCHED_ATTEMPT"):
            del injected[later]
        notes.append("CUDA_VISIBLE_DEVICES and TSCHED_ATTEMPT are set when the task starts")
    else:
        injected = injected_environment(task.task_id or 0, run.gpus, run.attempt)
    env.update(injected)
    return env, notes


def _print_env(ctx: Context, task: Task, run: Optional[TaskRun], diff: bool) -> int:
    """`--env`: the task's environment as KEY=VALUE lines; `--env-diff`: against this one."""
    env, notes = task_environment(task, run, ctx.is_remote(task.hostname))
    for note in notes:
        print(f"# {note}", file=ctx.rt.err)
    if diff:
        ctx.print(format_env_diff(env, ctx.rt.environ))
    else:
        for key in sorted(env):
            ctx.print(f"{key}={env[key]}")
    return 0


def _stream_path(run: TaskRun, stderr: bool) -> Optional[str]:
    return run.stderr_path if stderr else run.stdout_path


def _print_log(ctx: Context, task: Task, run: Optional[TaskRun], a: argparse.Namespace) -> int:
    """`--log`: the whole stdout (stderr with -e); `--path`: only its path."""
    if run is None:
        ctx.print(f"task {task.task_id} has not started yet")
        return 0
    path_text = _stream_path(run, a.stderr)
    if a.path:
        ctx.print(path_text or "-")
        return 0
    path = Path(path_text) if path_text else None
    remote = ctx.task_processes(task)
    if remote is not None and path_text:
        size, text = remote.read_tail(path_text, REMOTE_LOG_BYTES)
        if text is not None:
            if size is not None and size > REMOTE_LOG_BYTES:
                print(f"note: showing the last {format_bytes(REMOTE_LOG_BYTES)} of "
                      f"{format_bytes(size)}", file=ctx.rt.err)
            ctx.rt.out.write(text)
            return 0
    elif path is not None and path.is_file():
        ctx.rt.out.write(path.read_text(errors="replace"))
        return 0
    saved = run.stderr_tail if a.stderr and not run.merged_output else run.stdout_tail
    if saved:
        print(f"note: {path_text} is gone; this is the last part, saved when the run ended",
              file=ctx.rt.err)
        ctx.rt.out.write(saved)
    else:
        print(f"no output in {path_text or '-'}", file=ctx.rt.err)
    return 0


def _follow(ctx: Context, task: Task, a: argparse.Namespace) -> int:
    """Print the output as it comes, through retries, until the task stops. Exit with the
    task's status."""
    followed: Optional[int] = None
    while True:
        task = ctx.tasks.get(a.task_id)
        run = task.current_run
        if run is not None and run.attempt != followed:
            path = Path(_stream_path(run, a.stderr) or "")
            attempt = run.attempt

            def run_done() -> bool:
                current = _pick_run(ctx, task, attempt)
                return current is None or current.status.is_terminal

            remote = ctx.task_processes(task)
            if remote is not None:
                _follow_remote(ctx, remote, str(path), run_done,
                               a.lines if followed is None else 0, a.interval)
            else:
                start = 0
                if followed is None and path.is_file():
                    data, start = read_last_lines(path, a.lines)
                    ctx.rt.out.write(data.decode(errors="replace"))
                follow_file(path, run_done, ctx.rt.out, ctx.rt.sleep, start=start)
            followed = attempt
            continue
        if task.state.is_terminal:
            break
        ctx.rt.sleep(a.interval)
    result = task.run.result if task.run else (task.message or "-")
    print(f"task {task.task_id} {task.state.value}: {result}", file=ctx.rt.err)
    return exit_status(task)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def cmd_gc(ctx: Context) -> int:
    """Delete output files under <home>/logs and launcher files of old finished tasks.
    Output files elsewhere (chosen by the user) and all database records are kept."""
    a, config = ctx.args, ctx.config
    cutoff = ctx.rt.clock.now() - parse_duration(a.older_than)
    files: List[Path] = []
    dirs: List[Path] = []
    tasks = 0
    for task in ctx.tasks.list([TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED]):
        if task.task_id is None or task.finished_at is None or task.finished_at >= cutoff:
            continue
        found = False
        for run in ctx.tasks.runs(task.task_id):
            for text in {run.stdout_path, run.stderr_path} - {None}:
                path = Path(str(text))
                if _inside(path, config.logs_dir) and path.is_file():
                    files.append(path)
                    found = True
        run_root = config.runs_dir / str(task.task_id)
        if run_root.is_dir():
            dirs.append(run_root)
            found = True
        tasks += found
    size = sum(p.stat().st_size for p in files)
    size += sum(f.stat().st_size for d in dirs for f in d.rglob("*") if f.is_file())
    verb = "would remove" if a.dry_run else "removed"
    if not a.dry_run:
        for path in files:
            path.unlink()
            parent = path.parent
            if parent != config.logs_dir and _inside(parent, config.logs_dir) \
                    and not any(parent.iterdir()):
                parent.rmdir()
        for d in dirs:
            shutil.rmtree(d)
    ctx.print(f"{verb} {len(files)} output files and {len(dirs)} run dirs of {tasks} tasks "
              f"finished more than {a.older_than} ago ({format_bytes(size)})")
    return 0


def _hosts_shown(ctx: Context, wanted: Optional[str]) -> List[HostConfig]:
    if wanted is None or wanted == POOL:
        return list(ctx.config.machines)
    return [ctx.config.host(wanted)]


def cmd_gpus(ctx: Context) -> int:
    """GPU state now and over time, with the tasks that held the GPUs, for each host."""
    a, config, rt = ctx.args, ctx.config, ctx.rt
    now = rt.clock.now()
    span = min(parse_duration(a.since), config.history_retention_days * 86400)
    if a.height < 1:
        raise ValueError("--height must be >= 1")
    since = now - span
    start = min(since, history_window_start(now, config))
    sections = []
    for host in _hosts_shown(ctx, a.host):
        repo = ctx.repo.repo(host.name) if isinstance(ctx.repo, HostsRepository) else ctx.repo
        hc = config.for_host(host.name)
        history = repo.gpu_history_since(start)
        recent = repo.bookings_since(start)
        bookings = [b for b in recent if b.released_at is None or b.released_at >= since]
        owners = {tid: ctx.repo.get_task(tid) for tid in {b.task_id for b in bookings}}
        gpus = compute_availability(history, repo.active_bookings(), now, hc, recent)
        sections.append(render_history(
            history, bookings, owners, gpus, since, now, hc,
            width=a.width or rt.terminal_width(), height=a.height, gpus=a.gpu,
            past_bookings=recent, title=host.display,
        ))
    ctx.print("\n\n".join(sections))
    return 0


def cmd_free(ctx: Context) -> int:
    """GPUs a task could start on now, per host, as a table or JSON (for agents)."""
    a, config, rt = ctx.args, ctx.config, ctx.rt
    now = rt.clock.now()
    need = parse_mem(a.mem) if a.mem else None
    rows = []
    for host in _hosts_shown(ctx, a.host):
        repo = ctx.repo.repo(host.name) if isinstance(ctx.repo, HostsRepository) else ctx.repo
        hc = config.for_host(host.name)
        start = history_window_start(now, hc)
        gpus = compute_availability(repo.gpu_history_since(start), repo.active_bookings(),
                                    now, hc, repo.bookings_since(start))
        for g in sorted(gpus.known):
            free = gpus.free_mib.get(g)
            usable = (g in gpus.available if need is None else
                      g in gpus.fitting(need + config.mem_headroom_mib))
            rows.append({"host": host.name, "gpu": g, "total_gib": round(
                gpus.total_mib.get(g, 0) / 1024, 1),
                "free_gib": None if free is None else round(free / 1024, 1),
                "idle": g in gpus.idle, "booked_by": gpus.booked.get(g), "usable": usable})
    if a.json:
        ctx.print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        ctx.print("no GPU telemetry yet; is the telemetry daemon running? (tsched admin status)")
        return 0
    what = f"a task needing {format_bytes(need * 1024 * 1024)}/gpu" if need else \
        "a whole-GPU task (no --mem)"
    ctx.print(f"GPUs free for {what}, judged over the last {config.idle_window_minutes} min "
              f"(+{config.mem_headroom_mib / 1024:.0f}G headroom for --mem):")
    table = [[r["host"], str(r["gpu"]), f"{r['total_gib']:g}G",
              "-" if r["free_gib"] is None else f"{r['free_gib']:g}G",
              "idle" if r["idle"] else "in use",
              f"task {r['booked_by']}" if r["booked_by"] else "-",
              "YES" if r["usable"] else "no"] for r in rows]
    ctx.print(format_table(["host", "gpu", "size", "free (window)", "now", "booked", "usable"],
                           table))
    return 0


def _run_daemon(ctx: Context, step: Callable[[], None], interval: float) -> None:
    if ctx.rt.install_signal_handlers:
        install_stop_handlers(ctx.rt.stop)
    run_loop(step, interval, ctx.rt.stop, max_iterations=1 if ctx.args.once else None)


def _host_repo(ctx: Context, name: str) -> Repository:
    """A host's own repository (a connection of its own, for its daemon thread)."""
    return open_repository(ctx.config.db_path, name)


def cmd_scheduler(ctx: Context) -> int:
    """One scheduler per host, stepped in turn: hosts in config order get the first pick of
    the pool. A host that cannot be reached is skipped until it can."""
    config, rt = ctx.config, ctx.rt
    log = logging.getLogger(__name__)
    with single_instance(config.lock_path("scheduler")):
        notifier = _notifier(ctx)
        pool = _host_repo(ctx, POOL)
        schedulers: Dict[str, Scheduler] = {}
        repos: Dict[str, Repository] = {}
        for host in config.machines:
            hc = config.for_host(host.name)
            repos[host.name] = repo = _host_repo(ctx, host.name)
            processes = rt.process_manager(config, host)
            pruner = (Pruner(repo, processes, rt.clock, hc)
                      if config.prune_enabled and not host.is_remote else None)
            schedulers[host.name] = Scheduler(
                repo, processes, rt.clock, hc, pruner=pruner, notifier=notifier, pool=pool,
                task_environment=remote_environment if host.is_remote else None,
                processes_as=lambda user, name=host.name: rt.process_manager(
                    config, config.host_as(name, user)))
        log.info("scheduler started for %s, notifications %s",
                 ", ".join(schedulers), config.notify_provider if notifier else "off")
        previous = read_heartbeat(config.heartbeat_path)
        now = rt.clock.now()
        beat = Heartbeat(config.hostname, os.getpid(), started_at=now, last_seen=now)
        settled: List[Task] = []
        pending_reconcile = set(schedulers)

        def reconcile() -> None:
            for name in sorted(pending_reconcile):
                try:
                    settled.extend(schedulers[name].reconcile())
                    pending_reconcile.discard(name)
                except Exception as exc:
                    log.warning("%s: cannot reconcile yet: %s", name, exc)

        reconcile()
        local = next((h for h in config.machines if not h.is_remote), None)
        booted = (rt.process_manager(config, local).booted_at(now) if local else None)
        start = SchedulerStart(now, previous, booted, list(settled))
        if previous is not None:
            down_since = previous.stopped_at or previous.last_seen
            log.info("previous run %s at %s, down %s",
                     "stopped" if previous.stopped_at else "last seen (no normal stop)",
                     time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(down_since)),
                     format_duration(now - down_since))

        def heartbeat() -> None:
            beat.last_seen = rt.clock.now()
            beat.running = running_summary(
                [t for r in repos.values() for t in r.list_tasks([TaskState.RUNNING])])
            write_heartbeat(config.heartbeat_path, beat)

        def step() -> None:
            try:
                if pending_reconcile:
                    reconcile()
                for name, scheduler in schedulers.items():
                    if name in pending_reconcile:
                        continue
                    try:
                        scheduler.run_once()
                    except Exception as exc:
                        log.error("%s: cycle failed: %s", name, exc)
            finally:
                heartbeat()

        heartbeat()  # after reconciling: replaces the previous one before the loop starts
        if notifier is not None:
            notifier.scheduler_started(start)
        try:
            _run_daemon(ctx, step, config.loop_interval)
        finally:
            beat.stopped_at = rt.clock.now()
            write_heartbeat(config.heartbeat_path, beat)
            for repo in [pool, *repos.values()]:
                repo.close()
    return 0


def cmd_telemetry(ctx: Context) -> int:
    """GPU readings of every host, one thread each: local NVML every sample_interval,
    remote hosts over SSH every remote_sample_interval."""
    config, rt = ctx.config, ctx.rt
    log = logging.getLogger(__name__)
    with single_instance(config.lock_path("telemetry")):
        if rt.install_signal_handlers:
            install_stop_handlers(rt.stop)
        threads = []

        def watch(host: HostConfig) -> None:
            repo = _host_repo(ctx, host.name)
            daemon = TelemetryDaemon(rt.gpu_reader(config, host), repo, rt.clock,
                                     config.for_host(host.name))
            interval = config.remote_sample_interval if host.is_remote else \
                config.sample_interval
            try:
                run_loop(daemon.step, interval, rt.stop,
                         max_iterations=1 if ctx.args.once else None)
            finally:
                try:
                    daemon.shutdown()
                except Exception as exc:  # pragma: no cover - e.g. host gone at shutdown
                    log.warning("%s: shutdown: %s", host.name, exc)
                repo.close()

        for host in config.machines:
            thread = threading.Thread(target=watch, args=(host,), name=f"telemetry-{host.name}",
                                      daemon=True)
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
    return 0


def cmd_gateway(ctx: Context) -> int:
    """The gateway daemon: other accounts' `tsched` commands, over a Unix socket."""
    config, rt = ctx.config, ctx.rt
    with single_instance(config.lock_path("gateway")):
        if rt.install_signal_handlers:
            install_stop_handlers(rt.stop)
        base = gateway_argv(config.home, ctx.args.config)
        Gateway(config.gateway_socket, base, main, Runtime, rt.stop).serve()
    return 0


def _asker(ctx: Context) -> str:
    return ctx.user or ctx.config.coordinator_user


def cmd_whoami(ctx: Context) -> int:
    """`tsched whoami`: the account tsched sees, and where its tasks may run."""
    joined = ctx.hosts_joined()
    lines = [f"user: {_asker(ctx)}" + (" (coordinator)" if ctx.user is None else "")]
    for host in ctx.config.machines:
        mark = "joined" if host.name in joined else "not joined"
        lines.append(f"  {host.name:<10} {mark:<11} {host.display}")
    if not joined:
        lines.append("run 'tsched join' to let tsched run your tasks as you")
    ctx.print("\n".join(lines))
    return 0


def _public_key(config: Config) -> str:
    key = config.key_path
    if key is None:
        raise ValueError("the coordinator has no ssh_key configured")
    return Path(f"{key}.pub").read_text().strip()


def cmd_join_info(ctx: Context) -> int:
    """Hidden, for the client's `tsched join`: the authorized_keys line for each host."""
    public = _public_key(ctx.config)
    hosts = [{"name": h.name, "addr": h.addr, "label": h.display,
              "line": authorized_line(public, h.python, h.pythonpath, ctx.config.ssh_from)}
             for h in ctx.config.machines if h.addr]
    ctx.print(json.dumps({"user": _asker(ctx), "hosts": hosts}))
    return 0


def cmd_join_verify(ctx: Context) -> int:
    """Hidden: check that tsched reaches each host as the asking account; record the ones
    that work."""
    user = _asker(ctx)
    results = {}
    for host in ctx.config.machines:
        if not host.addr:
            continue
        try:
            seen = ctx.processes(host.name, ctx.user).whoami()
            ok = seen == user
            results[host.name] = "ok" if ok else f"reached {seen}, not {user}"
        except Exception as exc:
            ok, results[host.name] = False, str(exc)
        if ok and ctx.user is not None:
            ctx.repo.add_member(user, host.name, ctx.rt.clock.now())
        elif ctx.user is not None:
            ctx.repo.remove_member(user, host.name)
    ctx.print(json.dumps(results))
    return 0


def cmd_leave_done(ctx: Context) -> int:
    """Hidden: forget where the asking account joined (its keys are removed by the client)."""
    removed = ctx.repo.remove_member(_asker(ctx)) if ctx.user is not None else 0
    ctx.print(json.dumps({"removed": removed}))
    return 0


def cmd_check(ctx: Context) -> int:
    """`tsched admin check`: can each host be reached, and what does it have?"""
    status = 0
    for host in ctx.config.machines:
        try:
            gpus = ctx.rt.gpu_reader(ctx.config, host).read()
            ok = f"{len(gpus)} GPUs: " + ", ".join(
                f"{g.index}:{g.mem_total_mib / 1024:.0f}G" for g in gpus)
        except Exception as exc:
            ok, status = f"FAILED: {exc}", 1
        where = host.ssh or "local"
        ctx.print(f"[{'NO' if ok.startswith('FAILED') else 'OK'}] {host.name} ({where}): {ok}")
    config = ctx.config
    try:
        notifier = make_notifier(config, ctx.rt.http)
        if notifier is None:
            ctx.print("[--] notifications: not configured (notify_provider)")
        else:
            ctx.print(f"[OK] {config.notify_provider}: {notifier.check()}")
    except (OSError, ValueError) as exc:
        ctx.print(f"[NO] {config.notify_provider}: {exc}")
        status = 1
    return status


# ---- parser --------------------------------------------------------------------------------


SUBPARSERS: Dict[str, argparse.ArgumentParser] = {}


def complete_path(text: str, state: int) -> Optional[str]:
    """readline completer for file system paths."""
    expanded = os.path.expanduser(text)
    directory = os.path.dirname(expanded) or "."
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return None
    prefix = os.path.basename(expanded)
    matches = []
    for name in names:
        if name.startswith(prefix) and (prefix.startswith(".") or not name.startswith(".")):
            full = os.path.join(os.path.dirname(text), name)
            matches.append(full + "/" if os.path.isdir(os.path.join(directory, name)) else full)
    return matches[state] if state < len(matches) else None


def setup_readline() -> None:  # pragma: no cover - needs a terminal
    """Line editing and history for input(), and Tab completion of paths."""
    try:
        import readline
    except ImportError:
        return
    readline.set_completer_delims(" \t\n")
    readline.set_completer(complete_path)
    readline.parse_and_bind("tab: complete")


DURATION_HELP = "Examples: 90m, 2h, 1h30m, 2d."


def _command(sub: "argparse._SubParsersAction", name: str, summary: str,
             description: str = "", examples: Sequence[str] = (),
             usage: Optional[str] = None) -> argparse.ArgumentParser:
    """A subcommand: `summary` for `tsched -h`, `description` and examples for its own -h."""
    epilog = "examples:\n" + "\n".join(f"  {e}" for e in examples) if examples else None
    p = sub.add_parser(name, help=summary, description=description or summary,
                       epilog=epilog, usage=usage, add_help=False,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _plain_help(p)
    return p


def _plain_help(p: argparse.ArgumentParser) -> None:
    p._positionals.title = "arguments"
    p._optionals.title = "options"
    p.add_argument("-h", "--help", action="help", help="Show this help.")


def _task_id(p: argparse.ArgumentParser) -> None:
    p.add_argument("task_id", type=int, metavar="TASK_ID", help="Task number.")


def _add_task_options(p: argparse.ArgumentParser, update: bool) -> None:
    """Options that submit and update share. For update, a missing option means no change."""
    g = p.add_argument_group("where")
    if not update:
        g.add_argument("--host", metavar="NAME",
                       help="Machine to run on (see 'tsched free'), or 'any': the first one "
                            "where it fits and DIR exists. Default: the config's default_host.")
    g.add_argument("--cwd", metavar="DIR",
                   help="Working directory, on the machine it runs on." + ("" if update else
                                                " Default: the current directory."))

    g = p.add_argument_group("output")
    stdout_default = "" if update else " Default: <state>/logs/{id}/{attempt}.out."
    stderr_default = "" if update else " Default: <state>/logs/{id}/{attempt}.err."
    g.add_argument("--stdout", metavar="PATH",
                   help=f"File for standard output.{stdout_default} tsched replaces {{id}}, "
                        "{attempt} and {host} with their values.")
    g.add_argument("--stderr", metavar="PATH", help=f"File for standard error.{stderr_default}")
    g.add_argument("--log", metavar="PATH",
                   help="One file for standard output and standard error.")

    g = p.add_argument_group("scheduling")
    g.add_argument("--gpus", type=int, metavar="N",
                   help="Number of GPUs." + ("" if update else " Necessary without -i, unless "
                                             "--gpu-ids gives the GPUs."))
    g.add_argument("--mem", metavar="SIZE",
                   help="GPU memory the task needs on each GPU, e.g. 40G. It may then share "
                        "GPUs with other people's jobs: it starts on GPUs that kept that much "
                        "(plus headroom) free for the whole idle window. Without --mem it "
                        "waits for whole idle GPUs." + (" --no-mem: whole GPUs again."
                                                        if update else ""))
    if update:
        g.add_argument("--no-mem", action="store_true", help=argparse.SUPPRESS)
    g.add_argument("--timeout", metavar="TIME",
                   help=f"Stop the task after this time. {DURATION_HELP}")
    g.add_argument("--max-runtime", dest="timeout", help=argparse.SUPPRESS)
    if update:
        g.add_argument("--no-timeout", action="store_true", help="Remove the timeout.")
    g.add_argument("--stall", metavar="TIME",
                   help="Count the task as stalled (hung) after this long without output while "
                        "its processes sit idle, e.g. 40m; 0: never. Default: the config's "
                        "stall_minutes (30m). " + DURATION_HELP)
    g.add_argument("--on-stall", choices=ON_STALL_ACTIONS, default=None,
                   help="What to do with a stalled task: notify (alert once, keep it running) or "
                        "kill (alert and stop it; with --retries it runs again)."
                        + ("" if update else " Default: notify."))
    g.add_argument("--priority", help=argparse.SUPPRESS)  # removed; says what to use instead
    g.add_argument("--cancellable", action=argparse.BooleanOptionalAction, default=None,
                   help="Whether the task is free for cancelling: anyone may cancel it (a "
                        "tag)." + ("" if update else " Default: cancellable."))
    g.add_argument("--retries", type=int, metavar="N", default=None if update else 0,
                   help="After a failure, run the task again, N times at most." +
                        ("" if update else " Default: 0."))
    g.add_argument("--serial", metavar="GROUP",
                   help="Run the tasks of GROUP one at a time, in the sequence of submission.")
    now_help = ("Run now on all the GPUs of --gpu-ids: start as soon as no other task has "
                "booked them, without waiting for them to be idle or for the queue.")
    if update:
        g.add_argument("--no-serial", action="store_true", help="Remove the serial group.")
        g.add_argument("--now", dest="force", action=argparse.BooleanOptionalAction,
                       default=None,
                       help=now_help + " --no-now: queue as usual, on any GPUs (or on those "
                            "of --gpu-ids).")
    else:
        g.add_argument("--now", dest="force", action="store_true", help=now_help)
    g.add_argument("--gpu-ids", metavar="GPUS",
                   help="Run only on these GPUs, e.g. 1 or 4,5,6,7: the task waits in the queue "
                        "until --gpus N of them are free. With --now: run on all of them now. "
                        + ("" if update else "--gpus defaults to their number."))
    if update:
        g.add_argument("--no-gpu-ids", action="store_true",
                       help="Remove the GPU list: run on any GPUs.")

    g = p.add_argument_group("owner")
    g.add_argument("--owner", metavar="NAME",
                   help="Remove the owner with ''." if update else
                        "Person who owns the task. Default: your Unix user name.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tsched", description="Queue GPU tasks across machines; run them on free GPUs.",
        add_help=False,
        epilog="Use 'tsched COMMAND -h' to show the options of a command.",
    )
    _plain_help(parser)
    parser.add_argument("--home", type=Path, metavar="DIR",
                        help="State directory. Default: $TSCHED_HOME or ~/.tsched.")
    parser.add_argument("--config", type=Path, metavar="FILE",
                        help="Settings file. Default: <home>/config.json.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug messages.")
    sub = parser.add_subparsers(dest="cmd", metavar="COMMAND", required=True,
                                title="commands")

    # ---- tasks ----

    p = _command(
        sub, "submit", "Add a task to the queue.",
        "Add a task to the queue. The scheduler starts it when enough GPUs are free.\n"
        "The task runs COMMAND with bash in DIR. On this machine it gets the environment\n"
        "of this terminal (for example, the active conda environment); on another machine\n"
        "it gets a plain one, so activate what it needs in COMMAND. Write COMMAND as in a\n"
        "terminal.\n"
        "If a step of a pipeline fails, the task fails (bash -o pipefail).\n"
        "Use -i to enter each field at a prompt.",
        ["tsched submit -i",
         "tsched submit --host any --gpus 1 --mem 20G -- 'source .venv/bin/activate && "
         "python train.py'",
         "tsched submit --host gpu-a --gpus 2 --mem 60G --timeout 6h --log run.log -- "
         "'uv run train.py --config cfg.yaml'",
         "tsched submit --host gpu-b --gpus 1 -- python eval.py   (waits for an idle GPU)",
         "tsched submit --host gpu-b --gpus 1 --gpu-ids 0 -- python eval.py  (only GPU 0)",
         "tsched submit --host gpu-a --now --gpu-ids 3 --timeout 2h -- 'vllm serve ...'"],
        usage="tsched submit [-i] [OPTIONS] -- COMMAND",
    )
    p.add_argument("-i", "--interactive", action="store_true",
                   help="Enter each field at a prompt.")
    _add_task_options(p, update=False)
    p.add_argument("command", nargs=argparse.REMAINDER, metavar="-- COMMAND",
                   help="The command line. Put it in quotes if it has &&, | or >.")
    p.set_defaults(handler=cmd_submit)

    p = _command(
        sub, "update", "Change a task.",
        "Change a task. Options that you do not give stay the same.\n"
        "Before the task starts, you can change all fields.\n"
        "When the task runs, you can change only --timeout, --no-timeout, --stall, --on-stall\n"
        "and --owner.\n"
        "A pending task can also start before your other ones (--first --by NAME).\n"
        "You cannot change a task that stopped.\n"
        "To replace the command, give -- COMMAND.",
        ["tsched update 12 --timeout 8h",
         "tsched update 12 --stall 40m --on-stall kill",
         "tsched update 12 --gpus 2 -- python train.py --lr 3e-4",
         "tsched update 15 --first --by alice     (start 15 before your other tasks)",
         "tsched update 15 --before 12 --by alice",
         "tsched update 12 -i"],
        usage="tsched update TASK_ID [OPTIONS] [-- COMMAND]",
    )
    _task_id(p)
    p.add_argument("-i", "--interactive", action="store_true",
                   help="Enter each field at a prompt. The current values are the defaults.")
    _add_task_options(p, update=True)
    g = p.add_argument_group(
        "place in the queue (a pending task, among your own)",
        "The task takes the place in the queue of one of your pending tasks, and your other\n"
        "tasks shift into the rest: the tasks of other people keep their places.\n"
        "'tsched status' shows the places (pending #3).")
    where = g.add_mutually_exclusive_group()
    where.add_argument("--first", action="store_true",
                       help="Start it before your other pending tasks.")
    where.add_argument("--last", action="store_true",
                       help="Start it after your other pending tasks.")
    where.add_argument("--before", type=int, metavar="ID",
                       help="Start it just before your task ID.")
    where.add_argument("--after", type=int, metavar="ID",
                       help="Start it just after your task ID.")
    g.add_argument("--by", metavar="NAME",
                   help="Your name: the owner of the task. Necessary with the options above.")
    # `-- COMMAND` is split off by main() before parsing
    p.set_defaults(handler=cmd_update, command=[])

    p = _command(
        sub, "cancel", "Cancel tasks. Stop them if they run.",
        "Cancel tasks. If a task runs, the scheduler stops it. The records stay.\n"
        "A task that failed because its processes were lost stays failed; cancelling it\n"
        "keeps 'tsched resubmit --lost' from submitting it again.",
        ["tsched cancel 12 13 --by alice"],
    )
    p.add_argument("task_ids", type=int, nargs="+", metavar="TASK_ID", help="Task numbers.")
    p.add_argument("--by", metavar="NAME", required=True, help="Your name. Necessary.")
    p.set_defaults(handler=cmd_cancel)

    p = _command(
        sub, "resubmit", "Submit finished tasks again, as new tasks.",
        "Submit finished tasks again, as new tasks. A new task gets the command, the\n"
        "directory, the environment and the options of the old one; the options below\n"
        "change some. With --lost: the tasks that failed because their processes were\n"
        "lost (for example when the host restarted), unless they were resubmitted or\n"
        "cancelled ('tsched cancel').\n"
        "A task that is running when its host restarts runs again by itself; you do not\n"
        "need to resubmit it.",
        ["tsched resubmit 12 13",
         "tsched resubmit 12 --gpus 2 --cancellable",
         "tsched resubmit --lost --since 2d"],
        usage="tsched resubmit (TASK_ID ... | --lost) [OPTIONS]",
    )
    p.add_argument("task_ids", type=int, nargs="*", metavar="TASK_ID", help="Task numbers.")
    p.add_argument("--lost", action="store_true",
                   help="Resubmit the lost tasks. tsched shows them and asks first.")
    p.add_argument("--since", default="7d", metavar="TIME",
                   help=f"With --lost: tasks that stopped in this period. {DURATION_HELP} "
                        "Default: 7d.")
    p.add_argument("-y", "--yes", action="store_true", help="With --lost: do not ask.")
    p.add_argument("--gpus", type=int, metavar="N", help="Number of GPUs.")
    p.add_argument("--priority", help=argparse.SUPPRESS)
    p.add_argument("--cancellable", action=argparse.BooleanOptionalAction, default=None,
                   help="Tag the new tasks as free for cancelling (or not).")
    p.add_argument("--owner", metavar="NAME", help="Person who owns the new tasks.")
    p.add_argument("--host", metavar="NAME",
                   help="Machine for the new tasks, or 'any'. Default: where the old one ran.")
    p.set_defaults(handler=cmd_resubmit)

    p = _command(
        sub, "status", "Show the tasks, or one task with its output.",
        "Without TASK_ID: show the tasks. Default: the active tasks and the 10 newest\n"
        "finished tasks.\n"
        "With TASK_ID: show the task, its processes, its resource use and the last lines\n"
        "of its output. If an output file is gone, tsched shows the part that it kept.",
        ["tsched status",
         "tsched status --owner alice",
         "tsched status 12",
         "tsched status 12 -f              (exit status = the task's exit status)",
         "tsched status 12 --log | less",
         "tsched status 12 --env-diff        (it runs here but fails in tsched: compare)",
         "tsched status 12 -e -n 50"],
        usage="tsched status [TASK_ID] [OPTIONS]",
    )
    p.add_argument("task_id", type=int, nargs="?", metavar="TASK_ID", help="Task number.")
    g = p.add_argument_group("task list (without TASK_ID)")
    g.add_argument("--all", action="store_true", help="Show all the tasks.")
    g.add_argument("--state", action="append", metavar="STATE",
                   help="Show only the tasks in this state: pending, running, succeeded, "
                        "failed or cancelled. Use commas for more states.")
    g.add_argument("--recent", type=int, default=10, metavar="N",
                   help="Number of finished tasks to show. Default: 10.")
    g.add_argument("--owner", metavar="NAME",
                   help="Show only the tasks of this owner (the name given with --owner at "
                        "submit, else the submitting user). Case does not matter.")
    g.add_argument("--host", metavar="NAME",
                   help="Show only the tasks of this machine ('any': not yet placed).")
    g = p.add_argument_group("one task (with TASK_ID)")
    g.add_argument("-n", "--lines", type=int, default=10, metavar="N",
                   help="Number of output lines to show. Default: 10.")
    g.add_argument("-e", "--stderr", action="store_true",
                   help="Show only standard error.")
    g.add_argument("-f", "--follow", action="store_true",
                   help="Show new output until the task stops. Then exit with its status.")
    g.add_argument("--log", action="store_true",
                   help="Show all of standard output (with -e: standard error), and nothing "
                        "else.")
    g.add_argument("--path", action="store_true", help="Show only the path of the output file.")
    g.add_argument("--env", action="store_true",
                   help="Show the environment variables of the task, as KEY=VALUE lines.")
    g.add_argument("--env-diff", action="store_true",
                   help="Show how the environment of the task differs from this terminal.")
    g.add_argument("-a", "--attempt", type=int, metavar="N",
                   help="Show run N. Default: the last run.")
    g.add_argument("--json", action="store_true",
                   help="Show the data as JSON (also for the task list).")
    g.add_argument("--interval", type=float, default=5.0, help=argparse.SUPPRESS)
    p.set_defaults(handler=cmd_status)

    p = _command(sub, "free", "Show which GPUs a task could start on now.",
                 "Show, for each machine, which GPUs a task could start on now: whole idle GPUs\n"
                 "for a task without --mem, or GPUs with enough free memory for --mem SIZE.",
                 ["tsched free", "tsched free --mem 40G", "tsched free --host gpu-a --json"])
    p.add_argument("--mem", metavar="SIZE", help="Memory the task needs per GPU, e.g. 40G.")
    p.add_argument("--host", metavar="NAME", help="Only this machine.")
    p.add_argument("--json", action="store_true", help="Show the data as JSON.")
    p.set_defaults(handler=cmd_free)

    p = _command(sub, "gpus", "Show the GPUs now and over time.",
                 "Show the GPUs now, their use over time, and the tasks that used them.",
                 ["tsched gpus", "tsched gpus --host gpu-a --since 1d -g 0 -g 1"])
    p.add_argument("--host", metavar="NAME", help="Only this machine. Default: all.")
    p.add_argument("--since", default="6h", metavar="TIME",
                   help=f"Start of the period. {DURATION_HELP} Default: 6h.")
    p.add_argument("-g", "--gpu", type=int, action="append", metavar="N",
                   help="Show only GPU N. Use again for more GPUs.")
    p.add_argument("--width", type=int, metavar="N",
                   help="Width in columns. Default: the terminal width.")
    p.add_argument("--height", type=int, default=1, metavar="N",
                   help="Rows for each chart. More rows show more detail. Default: 1.")
    p.set_defaults(handler=cmd_gpus)

    # ---- hidden: run by `tsched admin ...` ----

    p = sub.add_parser(
        "gc", add_help=False, prog="tsched admin gc",
        description="Delete the output files of old tasks in the default log directory. "
                    "tsched does not delete files at other paths. The records stay.")
    _plain_help(p)
    p.add_argument("--older-than", default="30d", metavar="TIME",
                   help="Delete the files of tasks that stopped before this time. "
                        "Default: 30d.")
    p.add_argument("--dry-run", action="store_true",
                   help="Show what tsched would delete. Do not delete.")
    p.set_defaults(handler=cmd_gc)

    # daemons, started by `tsched admin start`

    p = sub.add_parser("check", add_help=False, prog="tsched admin check",
                       description="Check that every host answers and notifications work.")
    _plain_help(p)
    p.set_defaults(handler=cmd_check)

    p = _command(sub, "whoami", "Show your account and the machines where tsched runs "
                 "your tasks.")
    p.set_defaults(handler=cmd_whoami)
    for name, handler in (("join-info", cmd_join_info), ("join-verify", cmd_join_verify),
                          ("leave-done", cmd_leave_done)):
        p = sub.add_parser(name, add_help=False)
        _plain_help(p)
        p.set_defaults(handler=handler)

    p = sub.add_parser("gateway", add_help=False)
    _plain_help(p)
    p.set_defaults(handler=cmd_gateway)

    for name, handler in (("scheduler", cmd_scheduler), ("telemetry", cmd_telemetry)):
        p = sub.add_parser(name, add_help=False)
        _plain_help(p)
        p.add_argument("--once", action="store_true", help="Do one cycle, then stop.")
        p.set_defaults(handler=handler)

    SUBPARSERS.update(sub.choices)
    return parser


GLOBAL_OPTIONS_WITH_VALUE = ("--home", "--config")


def split_trailing_command(argv: Sequence[str]) -> Tuple[List[str], Optional[List[str]]]:
    """For `update`, (arguments, the command after the first `--`): argparse cannot take a
    trailing command after a positional (task_id) and options."""
    argv = list(argv)
    i = 0
    while i < len(argv) and argv[i].startswith("-"):
        i += 2 if argv[i] in GLOBAL_OPTIONS_WITH_VALUE else 1
    if i >= len(argv) or argv[i] != "update" or "--" not in argv[i:]:
        return argv, None
    cut = argv.index("--", i)
    return argv[:cut], argv[cut + 1:]


def main(argv: Optional[Sequence[str]] = None, rt: Optional[Runtime] = None) -> int:
    rt = rt or Runtime()
    argv, trailing = split_trailing_command(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if trailing is not None:
        args.command = trailing
    daemon = args.cmd in ("scheduler", "telemetry", "gateway")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else (logging.INFO if daemon else logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.home, rt.environ, args.config)
        config.ensure_dirs()
        target = getattr(args, "host", None) or config.default_host
        if target != POOL:
            config.host(target)
        names = [h.name for h in config.machines] + [POOL]
        repo = HostsRepository({n: open_repository(config.db_path, n) for n in names},
                               target)
        with repo:
            return args.handler(Context(args, config, repo, rt, target))
    except (ValueError, TaskNotFound, AlreadyRunning) as exc:
        print(f"error: {exc}", file=rt.err)
        return 1
    except BrokenPipeError:  # the reader stopped early, e.g. `tsched status 12 --env | head`
        try:
            # Python flushes stdout at exit; point it at /dev/null so that does not fail too
            os.dup2(os.open(os.devnull, os.O_WRONLY), rt.out.fileno())
        except (OSError, ValueError, io.UnsupportedOperation):
            pass
        return 128 + signal.SIGPIPE
    except (OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=rt.err)
        return 1
