"""Scheduler: the only writer of booking / running state, one instance per host.

Each iteration: reap finished tasks, compute free GPUs, launch what fits (this host's queue
and the pool of tasks that may run on any host), sample running tasks, apply retention,
optionally prune. Processes and files on the host go through its ProcessManager (local, or
over SSH for a remote host).
"""

import dataclasses
import logging
import os
import signal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ml_task_scheduler.availability import GpuAvailability, compute_availability, history_window_start
from ml_task_scheduler.clock import Clock
from ml_task_scheduler.config import Config
from ml_task_scheduler.durations import format_duration
from ml_task_scheduler.models import (
    HOST_RESTARTED, KillReason, RunSample, RunStatus, Task, TaskRun, TaskState,
)
from ml_task_scheduler.notify import Notifier
from ml_task_scheduler.observe import (
    is_stalled, latest_gpu_records, make_sample, quiet_seconds, stall_minutes_of,
)
from ml_task_scheduler.policy import select_tasks
from ml_task_scheduler.process import LaunchSpec, ProcessManager
from ml_task_scheduler.pruner import Pruner
from ml_task_scheduler.service import resolve_output_path
from ml_task_scheduler.storage import Repository

log = logging.getLogger(__name__)

RETENTION_CHECK_SECONDS = 3600


def injected_environment(task_id: int, gpus: Sequence[int], attempt: int) -> Dict[str, str]:
    """What the scheduler adds to a task's environment when it starts it."""
    return {
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpus),
        # NVML (and therefore our GPU indices) uses PCI bus order; CUDA's default differs
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "TSCHED_TASK_ID": str(task_id),
        "TSCHED_ATTEMPT": str(attempt),
    }


def timeout_exceeded(task: Task, run: TaskRun, now: float) -> bool:
    return (
        task.timeout is not None
        and run.start_time is not None
        and now - run.start_time > task.timeout
    )


class Scheduler:
    def __init__(
        self,
        repo: Repository,
        processes: ProcessManager,
        clock: Clock,
        config: Config,
        pruner: Optional[Pruner] = None,
        base_environ: Mapping[str, str] = os.environ,
        notifier: Optional[Notifier] = None,
        pool: Optional[Repository] = None,
        task_environment: Optional[Callable[[Mapping[str, str]], Dict[str, str]]] = None,
        processes_as: Optional[Callable[[str], ProcessManager]] = None,
    ):
        """`pool`: the tasks that may run on any host; this scheduler claims those that
        fit here. `task_environment`: turns a task's saved environment into the one it
        runs with (a remote host keeps only the portable part); default: as saved.
        `processes_as(user)`: this host's processes and files as another account, for the
        tasks that run as it (`Task.run_as`); `processes` serves the coordinator's own."""
        self._repo = repo
        self._processes = processes
        self._clock = clock
        self._config = config
        self._pruner = pruner
        self._notifier = notifier
        self._base_environ = base_environ
        self._pool = pool
        self._task_environment = task_environment or dict
        self._processes_as = processes_as
        self._as: Dict[str, ProcessManager] = {}
        # run_id -> (ts, cpu seconds) of its last sample
        self._cpu: Dict[int, Tuple[float, float]] = {}
        # run_id -> its last sample (for stall checks)
        self._latest: Dict[int, RunSample] = {}
        self._last_retention: Optional[float] = None
        self._booted_at: Optional[float] = None

    def reconcile(self) -> List[Task]:
        """On startup: settle tasks whose processes exited while we were down. Returns them
        in their new state; they are not notified one by one (the start notice lists them).
        """
        self._booted_at = self._processes.booted_at(self._clock.now())
        settled = self.reap(notify=False)
        released = self._repo.release_orphan_bookings(self._clock.now())
        if released:
            log.warning("released %d orphan bookings", released)
        return settled

    def _pm(self, task: Task) -> ProcessManager:
        """The processes and files of `task`: as the account it runs as."""
        user = task.run_as
        if self._config.is_coordinator(user):
            return self._processes
        assert user is not None
        if user not in self._as:
            if self._processes_as is None:
                raise ValueError(f"task {task.task_id} runs as {user}, but this scheduler "
                                 "cannot reach other accounts")
            self._as[user] = self._processes_as(user)
        return self._as[user]

    def _status_path(self, task: Task, attempt: int) -> str:
        assert task.task_id is not None
        if self._config.is_coordinator(task.run_as):
            return str(self._config.status_path(task.task_id, attempt))
        return self._config.user_status_path(task.task_id, attempt)

    def _output_templates(self, task: Task) -> Tuple[str, str]:
        cfg = self._config
        if cfg.is_coordinator(task.run_as):
            out, err = cfg.default_stdout_template, cfg.default_stderr_template
        else:
            out, err = cfg.user_stdout_template, cfg.user_stderr_template
        return task.stdout_path or out, task.stderr_path or err

    def run_once(self) -> None:
        self.reap()
        self.schedule(self.availability())
        self.sample()
        self.check_stalls()
        self.apply_retention()
        if self._pruner is not None:
            self._pruner.run()

    # ---- reap ----------------------------------------------------------------------------

    def reap(self, notify: bool = True) -> List[Task]:
        """Settle the running tasks whose processes are gone; returns them settled."""
        now = self._clock.now()
        settled = []
        for task in self._repo.list_tasks([TaskState.RUNNING]):
            run = task.run
            if run is None:  # only possible if the run row was removed by hand
                log.error("task %d: running without a run record", task.task_id)
                continue
            try:
                pm = self._pm(task)
                if run.pgid is not None and pm.is_alive(run.pgid):
                    self._note_pid(task, run)
                    self._enforce(task, run, now)
                else:
                    settled.append(self._settle(task, run, now, notify))
            except Exception as exc:
                if self._config.is_coordinator(task.run_as):
                    raise  # the host itself is unreachable: the caller skips its cycle
                log.warning("task %d: cannot reach it as %s: %s", task.task_id, task.run_as,
                            exc)
        return settled

    def _status(self, task: Task, run: TaskRun) -> Dict[str, Any]:
        return self._pm(task).read_status(self._status_path(task, run.attempt))

    def _note_pid(self, task: Task, run: TaskRun) -> None:
        """Record the user's pid (and exact start) once the launcher has written them."""
        if run.pid is not None or run.run_id is None:
            return
        status = self._status(task, run)
        if "pid" in status:
            self._repo.update_run(run.run_id, pid=status["pid"],
                                  start_time=status.get("start_time", run.start_time))

    def _enforce(self, task: Task, run: TaskRun, now: float) -> None:
        assert run.pgid is not None and run.run_id is not None
        if task.cancel_requested:
            reason = KillReason.CANCEL
        elif timeout_exceeded(task, run, now):
            reason = KillReason.TIMEOUT
        elif run.kill_reason == KillReason.STALL:
            reason = KillReason.STALL  # being stopped by check_stalls: escalate to SIGKILL
        else:
            return
        self._stop(task, run, now, reason)

    def _stop(self, task: Task, run: TaskRun, now: float, reason: KillReason) -> None:
        """SIGTERM the task's process group, then SIGKILL after `kill_grace_seconds`."""
        assert run.pgid is not None and run.run_id is not None
        if run.term_sent_at is None:
            self._pm(task).signal_group(run.pgid, signal.SIGTERM)
            self._repo.update_run(run.run_id, term_sent_at=now, kill_reason=reason)
            log.info("task %d: %s, sent SIGTERM", task.task_id, reason.value)
        elif now - run.term_sent_at >= self._config.kill_grace_seconds:
            self._pm(task).signal_group(run.pgid, signal.SIGKILL)
            if run.kill_sent_at is None:
                self._repo.update_run(run.run_id, kill_sent_at=now)
                log.info("task %d: still alive after SIGTERM, sent SIGKILL", task.task_id)

    def _ended_run(self, task: Task, run: TaskRun, now: float) -> TaskRun:
        """`run` completed with what the launcher recorded and the output files."""
        pm = self._pm(task)
        status = self._status(task, run)
        ended = dataclasses.replace(
            run,
            pid=status.get("pid", run.pid),
            start_time=status.get("start_time", run.start_time),
            end_time=status.get("end_time") or now,
            max_rss=status.get("max_rss"),
            user_cpu_s=status.get("user_cpu_s"),
            sys_cpu_s=status.get("sys_cpu_s"),
        )
        if "error" in status:
            ended.status, ended.message = RunStatus.LAUNCH_ERROR, status["error"]
        elif "exit_code" in status or "signal" in status:
            ended.exit_code = status.get("exit_code")
            ended.signal = status.get("signal")
            ended.core_dumped = bool(status.get("core_dumped"))
            ended.oom_suspected = (ended.signal == "SIGKILL" and run.kill_reason is None
                                   and (status.get("oom_kills") or 0) > 0)
            ended.status = RunStatus.FAILED
        else:
            if run.kill_sent_at is not None:  # SIGKILL took the launcher down too
                ended.signal, ended.status = "SIGKILL", RunStatus.FAILED
            else:
                ended.status = RunStatus.LOST
                ended.end_time = self._last_sign_of_life(pm, run, now)
                if self._booted_at is not None and run.start_time is not None \
                        and run.start_time < self._booted_at:
                    ended.message = HOST_RESTARTED
        tail = self._config.output_tail_bytes
        ended.stdout_size, ended.stdout_tail = pm.read_tail(run.stdout_path, tail)
        if not run.merged_output:
            ended.stderr_size, ended.stderr_tail = pm.read_tail(run.stderr_path, tail)
        return ended

    def _last_sign_of_life(self, pm: ProcessManager, run: TaskRun, now: float) -> float:
        """When a run that vanished was last seen alive: its last sample or output. Found
        only when the scheduler starts again, it may have died long before `now`."""
        assert run.run_id is not None
        times = []
        sample = self._repo.latest_run_samples([run.run_id]).get(run.run_id)
        if sample is not None:
            times += [sample.ts, sample.last_output_at or sample.ts]
        for path in {run.stdout_path, run.stderr_path} - {None}:
            info = pm.file_info(path)
            if info is not None:
                times.append(info.mtime)
        return min(max(times), now) if times else now

    def _settle(self, task: Task, run: TaskRun, now: float, notify: bool = True) -> Task:
        assert task.task_id is not None and run.run_id is not None
        ended = self._ended_run(task, run, now)
        self._cpu.pop(run.run_id, None)
        self._latest.pop(run.run_id, None)
        failed_cleanly = ended.status == RunStatus.FAILED
        host_restart = False
        if task.cancel_requested:
            ended.status, task_state = RunStatus.CANCELLED, TaskState.CANCELLED
            ended.message = "cancelled" + (f" by {task.cancel_requested_by}"
                                           if task.cancel_requested_by else "")
        elif run.kill_reason == KillReason.TIMEOUT:
            ended.status, task_state = RunStatus.TIMED_OUT, TaskState.FAILED
            ended.message = f"timeout after {format_duration(task.timeout)}"
        elif run.kill_reason == KillReason.STALL:
            ended.status = RunStatus.FAILED
            limit = stall_minutes_of(task, self._config.stall_minutes)
            ended.message = f"stalled: no output for {format_duration(limit * 60)}, stopped"
            task_state = TaskState.PENDING if task.retries_left else TaskState.FAILED
        elif failed_cleanly and ended.exit_code == 0 and ended.signal is None:
            ended.status, task_state = RunStatus.SUCCEEDED, TaskState.SUCCEEDED
        elif ended.status == RunStatus.LAUNCH_ERROR:
            task_state = TaskState.FAILED  # starting again would fail the same way
        elif ended.message == HOST_RESTARTED and self._config.requeue_after_restart:
            task_state, host_restart = TaskState.PENDING, True
        elif task.retries_left:
            task_state = TaskState.PENDING
        else:
            task_state = TaskState.FAILED
        self._repo.finish_run(ended, task_state, now, host_restart=host_restart)
        retry = ""
        if host_restart:
            retry = ", will run again"
        elif task_state == TaskState.PENDING:
            retry = f", retry {task.attempt - task.restarts}/{task.retries}"
        log.info("task %d: %s (%s%s)", task.task_id, task_state.value, ended.result, retry)
        finished = self._repo.get_task(task.task_id)
        assert finished is not None
        if notify and self._notifier is not None:
            self._notifier.task_finished(finished)
        return finished

    # ---- availability & scheduling -------------------------------------------------------

    def availability(self) -> GpuAvailability:
        now = self._clock.now()
        window_start = history_window_start(now, self._config)
        history = self._repo.gpu_history_since(window_start)
        gpus = compute_availability(history, self._repo.active_bookings(), now, self._config,
                                    self._repo.bookings_since(window_start))
        if not gpus.known:
            log.warning("no fresh GPU telemetry; is the telemetry daemon running?")
        return gpus

    def _pool_candidates(self) -> List[Task]:
        """Pending tasks of the pool that could run here: their account joined this host,
        and as it, their directory exists and their output paths can be written here (an
        output under a directory that is read-only here keeps the task for another host)."""
        if self._pool is None:
            return []
        host = self._config.hostname
        members = {u for u, h in self._repo.list_members() if h == host}
        checked: Dict[Tuple[Optional[str], str, str, str], bool] = {}
        found = []
        for task in self._pool.list_tasks([TaskState.PENDING]):
            if not (self._config.is_coordinator(task.run_as) or task.run_as in members):
                continue
            out, err = self._output_templates(task)
            key = (task.run_as, task.cwd, out, err)
            if key not in checked:
                try:
                    pm = self._pm(task)
                    checked[key] = pm.is_dir(task.cwd) and not any(
                        pm.output_problem(p) for p in {out, err})
                except Exception as exc:  # e.g. the user's key no longer works here
                    log.warning("task %d: cannot check it here: %s", task.task_id, exc)
                    checked[key] = False
            if checked[key]:
                found.append(task)
        return found

    def schedule(self, gpus: GpuAvailability) -> None:
        now = self._clock.now()
        pooled = self._pool_candidates()
        pool_ids = {t.task_id for t in pooled}
        pending = self._repo.list_tasks([TaskState.PENDING]) + pooled
        running = self._repo.list_tasks([TaskState.RUNNING])
        ended: Dict[str, Optional[float]] = {
            g: self._repo.serial_group_finished_at(g)
            for g in {t.serial_group for t in pending if t.serial_group}
        }
        ready_since = {
            t.task_id: max(t.submitted_at, ended_at)
            for t in pending
            if t.serial_group and t.task_id is not None
            and (ended_at := ended[t.serial_group]) is not None
        }
        for assignment in select_tasks(pending, gpus, now, self._config.head_wait_limit,
                                       running=running, ready_since=ready_since,
                                       mem_headroom_mib=self._config.mem_headroom_mib,
                                       never_hold=pool_ids):
            self.launch(assignment.task, assignment.gpus,
                        claim=assignment.task.task_id in pool_ids)

    def launch(self, task: Task, gpus: Sequence[int], claim: bool = False) -> Optional[Task]:
        """Start `task` on `gpus`; `claim`: it is a pool task, which becomes this host's."""
        assert task.task_id is not None
        now = self._clock.now()
        attempt = task.attempt + 1
        host = self._config.hostname
        out_template, err_template = self._output_templates(task)
        stdout = resolve_output_path(out_template, task.task_id, attempt, host)
        stderr = resolve_output_path(err_template, task.task_id, attempt, host)
        claim_from = self._pool.hostname if claim and self._pool is not None else None
        started = self._repo.start_task(task.task_id, gpus, now, stdout, stderr,
                                        claim_from=claim_from)
        if started is None or started.run is None or started.run.run_id is None:
            log.info("task %d: no longer launchable, skipped", task.task_id)
            return None
        run = started.run
        gpu_list = ",".join(str(g) for g in gpus)
        env = self._task_environment(task.env if task.env is not None else self._base_environ)
        env.update(injected_environment(task.task_id, gpus, run.attempt))
        spec = LaunchSpec(
            command=task.command,
            args=task.args,
            use_shell=task.use_shell,
            cwd=task.cwd,
            env=env,
            stdout_path=Path(stdout),
            stderr_path=Path(stderr),
            status_path=Path(self._status_path(task, run.attempt)),
        )
        try:
            proc = self._pm(task).launch(spec)
        except Exception as exc:
            failed = dataclasses.replace(run, status=RunStatus.LAUNCH_ERROR, end_time=now,
                                         message=f"launch error: {exc}")
            self._repo.finish_run(failed, TaskState.FAILED, now)
            log.error("task %d: launch failed: %s", task.task_id, exc)
            return None
        self._repo.set_run_launched(run.run_id, proc.pgid, now)
        log.info("task %d: launched pgid=%d on gpus [%s]", task.task_id, proc.pgid, gpu_list)
        launched = self._repo.get_task(task.task_id)
        if self._notifier is not None and launched is not None:
            self._notifier.task_launched(launched)
        return launched

    # ---- observation ---------------------------------------------------------------------

    def sample(self) -> None:
        """Record a sample of each running task, at most every `run_sample_interval`."""
        now = self._clock.now()
        cfg = self._config
        gpu_latest = None
        for task in self._repo.list_tasks([TaskState.RUNNING]):
            run = task.run
            if run is None or run.run_id is None or run.pgid is None:
                continue
            previous = self._cpu.get(run.run_id)
            if previous is not None and now - previous[0] < cfg.run_sample_interval:
                continue
            if gpu_latest is None:
                since = now - cfg.telemetry_stale_seconds
                gpu_latest = latest_gpu_records(self._repo.gpu_history_since(since), since)
            try:
                pm = self._pm(task)
                procs = pm.session_processes(run.pgid)
                sample, cpu_total = make_sample(run, procs, now, previous, gpu_latest,
                                                files=pm.file_info)
            except Exception as exc:
                if self._config.is_coordinator(task.run_as):
                    raise
                log.warning("task %d: cannot sample it as %s: %s", task.task_id,
                            task.run_as, exc)
                continue
            self._repo.add_run_sample(sample)
            self._cpu[run.run_id] = (now, cpu_total)
            self._latest[run.run_id] = sample

    def check_stalls(self) -> None:
        """Alert on running tasks that look hung: no output for their stall limit while their
        processes sit idle (see `is_stalled`). Once per stall: the run keeps `stall_noticed_at`
        until it writes output again (then a "recovered" note). `--on-stall kill` also stops
        it, and it runs again if it has retries left."""
        now = self._clock.now()
        for task in self._repo.list_tasks([TaskState.RUNNING]):
            run = task.run
            if run is None or run.run_id is None or run.term_sent_at is not None:
                continue
            sample = self._latest.get(run.run_id)
            if sample is None:
                continue
            limit = stall_minutes_of(task, self._config.stall_minutes)
            try:
                if run.stall_noticed_at is None:
                    if is_stalled(run, sample, now, limit, shared_gpu=task.mem_mib is not None):
                        self._stalled(task, run, sample, now, limit)
                elif (sample.last_output_at or 0) > run.stall_noticed_at:
                    self._repo.update_run(run.run_id, stall_noticed_at=None)
                    log.info("task %d: writing output again", task.task_id)
                    if self._notifier is not None:
                        self._notifier.task_recovered(task, now - run.stall_noticed_at)
            except Exception as exc:
                if self._config.is_coordinator(task.run_as):
                    raise
                log.warning("task %d: cannot check it as %s: %s", task.task_id, task.run_as, exc)

    def _stalled(self, task: Task, run: TaskRun, sample: RunSample, now: float,
                 limit: float) -> None:
        assert run.run_id is not None
        quiet = quiet_seconds(run, sample, now)
        killing = task.on_stall == "kill" and run.pgid is not None
        self._repo.update_run(run.run_id, stall_noticed_at=now)
        log.warning("task %d: stalled, no output for %s at %.1f%% cpu%s", task.task_id,
                    format_duration(quiet), sample.cpu_pct or 0.0,
                    ", stopping it" if killing else "")
        if self._notifier is not None:
            self._notifier.task_stalled(self._with_live_tail(task, run), sample, quiet, limit,
                                        killing)
        if killing:
            self._stop(task, run, now, KillReason.STALL)

    def _with_live_tail(self, task: Task, run: TaskRun) -> Task:
        """`task` with the current last lines of its output (a running run has none stored)."""
        pm, size = self._pm(task), self._config.output_tail_bytes
        try:
            _, out = pm.read_tail(run.stdout_path, size)
            err = None if run.merged_output else pm.read_tail(run.stderr_path, size)[1]
        except Exception as exc:  # the alert goes out without the tail
            log.warning("task %d: cannot read its output: %s", task.task_id, exc)
            return task
        return dataclasses.replace(task, run=dataclasses.replace(run, stdout_tail=out,
                                                                 stderr_tail=err))

    def apply_retention(self) -> None:
        now = self._clock.now()
        last = self._last_retention
        if last is not None and now - last < RETENTION_CHECK_SECONDS:
            return
        self._last_retention = now
        deleted = self._repo.delete_run_samples_before(
            now - self._config.sample_retention_days * 86400)
        if deleted:
            log.info("retention: deleted %d task samples", deleted)

