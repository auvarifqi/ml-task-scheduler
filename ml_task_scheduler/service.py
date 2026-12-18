"""User-facing task operations. Only inserts tasks and marks cancellation."""

import dataclasses
import os
import re
import string
from typing import (AbstractSet, Any, Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

from ml_task_scheduler.clock import Clock
from ml_task_scheduler.config import POOL
from ml_task_scheduler.models import ON_STALL_ACTIONS, RunStatus, Task, TaskRun, TaskState
from ml_task_scheduler.owner import owned_by, task_owner
from ml_task_scheduler.policy import in_queue, queue_order
from ml_task_scheduler.storage import TaskRepository

SERIAL_GROUP_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


class TaskNotFound(LookupError):
    def __init__(self, task_id: int):
        super().__init__(f"task {task_id} not found")
        self.task_id = task_id


PLACEHOLDERS = {"id": 1, "attempt": 1, "host": "host"}


def resolve_output_path(template: str, task_id: int, attempt: int, hostname: str) -> str:
    return template.format(id=task_id, attempt=attempt, host=hostname)


def check_output_template(template: str, cwd: str, check_fs: bool = True,
                          expand_home: bool = True) -> str:
    """Absolute form of an output path template; raises ValueError if it cannot work.

    Placeholders: {id}, {attempt}, {host}. Missing directories are created at launch, so
    the nearest existing one must be a writable directory (checked when `check_fs`: the
    task runs on this machine). `expand_home` False: a leading ~ stays, for the home of
    the account the task runs as, on its host.
    """
    template = os.path.expanduser(template) if expand_home else template
    path = template if template.startswith("~") else os.path.join(cwd, template)
    try:
        sample = path.format(**PLACEHOLDERS)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"invalid output path {template!r} ({exc}); placeholders are {{id}}, {{attempt}}, "
            "{host}; write {{ and }} for literal braces"
        ) from None
    if not check_fs:
        return path
    if os.path.isdir(sample):
        raise ValueError(f"output path {sample!r} is a directory")
    # directories before the first placeholder are fixed, later ones may differ per run
    fixed = ""
    for literal, field_name, _, _ in string.Formatter().parse(path):
        fixed += literal
        if field_name is not None:
            break
    parent = os.path.dirname(fixed)
    while parent and not os.path.exists(parent):
        parent = os.path.dirname(parent)
    if not os.path.isdir(parent) or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"cannot write output path {sample!r}: {parent!r} is not a writable "
                         "directory")
    return path


def output_problem(path: str) -> Optional[str]:
    """Why output path template `path` (absolute, or under ~) cannot be written on this
    machine by this account; None when it can."""
    try:
        check_output_template(os.path.expanduser(path), "/")
    except ValueError as exc:
        return str(exc)
    return None


# fields of the spec that `update` can change
SPEC_FIELDS = ("command", "args", "use_shell", "cwd", "env", "timeout", "stdout_path",
               "stderr_path", "num_gpus", "cancellable", "retries", "force", "gpu_ids",
               "serial_group", "submitted_by", "mem_mib", "stall_minutes", "on_stall")
UPDATABLE_WHILE_RUNNING = frozenset({"timeout", "submitted_by", "stall_minutes", "on_stall"})
OWNER_MAX_CHARS = 64


def check_owner(name: Optional[str]) -> Optional[str]:
    """A given owner name, stripped; None (or blank) means not given."""
    if name is None or not name.strip():
        return None
    name = name.strip()
    if len(name) > OWNER_MAX_CHARS or any(c.isspace() for c in name):
        raise ValueError(f"invalid owner {name!r}: use up to {OWNER_MAX_CHARS} characters "
                         "without spaces")
    return name


def parse_gpu_ids(text: str) -> List[int]:
    """'4,5' -> [4, 5]."""
    try:
        ids = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"invalid GPUs {text!r}: give GPU numbers like 4,5") from None
    return sorted(ids)


def check_gpu_ids(task: Task) -> None:
    """A forced (--now) task names its GPUs, as many as it needs. A queued task may name the
    GPUs it can use (its scope), at least as many as it needs."""
    ids = task.gpu_ids
    text = ",".join(map(str, ids))
    if any(g < 0 for g in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid GPUs {text}: give distinct GPU numbers")
    if task.force:
        if not ids:
            raise ValueError("--now needs the GPUs to run on: --now --gpu-ids 4,5")
        if task.num_gpus != len(ids):
            raise ValueError(f"--gpus {task.num_gpus} does not match the {len(ids)} GPUs of "
                             f"--gpu-ids {text} (a --now task runs on all of them)")
    elif ids and task.num_gpus == 0:
        raise ValueError("a task with --gpus 0 uses no GPU; it cannot have --gpu-ids")
    elif task.num_gpus > len(ids) > 0:
        raise ValueError(f"--gpus {task.num_gpus} is more than the {len(ids)} GPUs of "
                         f"--gpu-ids {text}")


def check_known_gpus(ids: Iterable[int], known: AbstractSet[int]) -> None:
    """`ids` are GPUs of this host; not checked when `known` is empty (no fresh telemetry)."""
    missing = sorted(set(ids) - set(known))
    if known and missing:
        raise ValueError(f"no GPU {','.join(map(str, missing))} on this host (it has "
                         f"{','.join(map(str, sorted(known)))})")


def validated(task: Task, fields: Optional[AbstractSet[str]] = None,
              cwd_exists: Callable[[str], bool] = os.path.isdir, local: bool = True,
              output_check: Optional[Callable[[str], Optional[str]]] = None) -> Task:
    """`task` with its spec checked and normalised; raises ValueError for a bad field.

    `fields`: only check these (and what depends on them), e.g. what an update changes.
    `cwd_exists`: whether a directory exists where the task may run; `local`: it runs on
    this machine as this account, so output paths can be checked here; else
    `output_check(path)` says what is wrong with one where it runs (None: fine).
    """
    def check(*names: str) -> bool:
        return fields is None or any(n in fields for n in names)

    if check("serial_group") and task.serial_group is not None \
            and not SERIAL_GROUP_RE.fullmatch(task.serial_group):
        raise ValueError(
            f"invalid serial group {task.serial_group!r}: use 1-64 letters, digits, '.', '_', '-'"
        )
    if check("command") and not task.command.strip():
        raise ValueError("command must not be empty")
    if check("num_gpus") and task.num_gpus < 0:
        raise ValueError("num_gpus must be >= 0")
    if check("force", "gpu_ids", "num_gpus"):
        check_gpu_ids(task)
    if check("retries") and task.retries < 0:
        raise ValueError("retries must be >= 0")
    if check("timeout") and task.timeout is not None and task.timeout <= 0:
        raise ValueError("timeout must be positive")
    if check("stall_minutes") and task.stall_minutes is not None and task.stall_minutes < 0:
        raise ValueError("stall must be >= 0 (0: never)")
    if check("on_stall") and task.on_stall not in ON_STALL_ACTIONS:
        raise ValueError(f"on-stall must be one of {', '.join(ON_STALL_ACTIONS)}")
    if check("mem_mib") and task.mem_mib is not None and task.mem_mib <= 0:
        raise ValueError("mem must be positive")
    cwd = os.path.abspath(task.cwd)
    if check("cwd") and not cwd_exists(cwd):
        raise ValueError(f"cwd {cwd!r} is not a directory on {task.hostname}")
    out, err = task.stdout_path, task.stderr_path

    def output(template: str) -> str:
        path = check_output_template(template, cwd, local, expand_home=task.run_as is None)
        problem = None if local or output_check is None else output_check(path)
        if problem:
            raise ValueError(problem)
        return path

    if check("cwd", "stdout_path"):
        out = output(out) if out else None
    if check("cwd", "stderr_path") and err:
        err = out if err == task.stdout_path and check("cwd", "stdout_path") else output(err)
    return dataclasses.replace(
        task, cwd=cwd, args=list(task.args), env=None if task.env is None else dict(task.env),
        stdout_path=out, stderr_path=err, submitted_by=check_owner(task.submitted_by),
        gpu_ids=sorted(task.gpu_ids),
    )


def _running_error(task_id: int, fields: Sequence[str]) -> str:
    return (f"task {task_id} is running; only timeout and owner can be changed now "
            f"(not {', '.join(fields)})")


class TaskService:
    def __init__(
        self,
        repo: TaskRepository,
        clock: Clock,
        hostname: str,
        default_stdout: Optional[str] = None,
        default_stderr: Optional[str] = None,
        known_gpus: Callable[[], AbstractSet[int]] = frozenset,
        cwd_exists: Optional[Callable[[str, str], bool]] = None,
        is_local: Optional[Callable[[str], bool]] = None,
        user: Optional[str] = None,
        output_check: Optional[Callable[[str, str], Optional[str]]] = None,
        hosts_allowed: Optional[Callable[[], AbstractSet[str]]] = None,
    ):
        """`default_stdout` / `default_stderr`: output templates for tasks that give none.
        `known_gpus`: the GPUs of this host (empty if unknown), to check `gpu_ids`.
        `cwd_exists(host, path)`: whether a directory exists on a host (the pool: on any);
        `is_local(host)`: tasks on that host run on this machine as this account; else
        `output_check(host, path)` checks output paths there. Default: one local host.
        `user`: the verified account asking, whose tasks run as them; None: the
        coordinator's account, which may change any task. `hosts_allowed`: the hosts
        `user` joined."""
        self._cwd_exists = cwd_exists or (lambda host, path: os.path.isdir(path))
        self._is_local = is_local or (lambda host: True)
        self._user = user
        self._output_check = output_check
        self._hosts_allowed = hosts_allowed
        self._repo = repo
        self._known_gpus = known_gpus
        self._clock = clock
        self._hostname = hostname
        self._default_stdout = default_stdout
        self._default_stderr = default_stderr

    def submit(
        self,
        command: str,
        num_gpus: int,
        cwd: str,
        args: Sequence[str] = (),
        use_shell: bool = True,
        env: Optional[Mapping[str, str]] = None,
        cancellable: bool = True,
        timeout: Optional[float] = None,
        retries: int = 0,
        force: bool = False,
        gpu_ids: Sequence[int] = (),
        stdout_path: Optional[str] = None,
        stderr_path: Optional[str] = None,
        serial_group: Optional[str] = None,
        submitted_by: Optional[str] = None,
        resubmit_of: Optional[int] = None,
        mem_mib: Optional[float] = None,
        hostname: Optional[str] = None,
        stall_minutes: Optional[float] = None,
        on_stall: str = "notify",
    ) -> Task:
        """`command` is a bash command line (`use_shell=False` with `args` is the exec form).
        Output paths are templates resolved against `cwd`; pass the same path for both to
        merge stderr into stdout. `hostname`: where it runs; default: this service's host."""
        host = hostname or self._hostname
        task = Task(
            command=command,
            args=list(args),
            use_shell=use_shell,
            num_gpus=num_gpus,
            cwd=cwd,
            hostname=host,
            submitted_at=self._clock.now(),
            env=None if env is None else dict(env),
            cancellable=cancellable,
            timeout=timeout,
            retries=retries,
            force=force,
            gpu_ids=list(gpu_ids),
            stdout_path=stdout_path or self._default_stdout,
            stderr_path=stderr_path or self._default_stderr,
            serial_group=serial_group,
            submitted_by=submitted_by,
            resubmit_of=resubmit_of,
            mem_mib=mem_mib,
            stall_minutes=stall_minutes,
            on_stall=on_stall,
            run_as=self._user,
        )
        self._check_host_allowed(host)
        task = validated(task, cwd_exists=lambda path: self._cwd_exists(host, path),
                         local=self._is_local(host), output_check=self._check_output(host))
        if host == self._hostname:
            check_known_gpus(task.gpu_ids, self._known_gpus())
        return self._repo.add_task(task)

    def _check_host_allowed(self, host: str) -> None:
        if self._user is None or self._hosts_allowed is None:
            return
        allowed = self._hosts_allowed()
        if not allowed:
            raise ValueError(f"{self._user} has not joined tsched yet: run 'tsched join'")
        if host != POOL and host not in allowed:
            raise ValueError(f"{self._user} cannot run tasks on {host} (joined: "
                             f"{', '.join(sorted(allowed))}); run 'tsched join' after you get "
                             f"an account there")

    def _check_output(self, host: str) -> Optional[Callable[[str], Optional[str]]]:
        check = self._output_check
        if check is None or host == POOL:
            return None
        return lambda path: check(host, path)

    def may_change(self, task: Task) -> bool:
        """Whether the asking account may update or move `task`: its own, or anyone's for
        the coordinator account."""
        return self._user is None or task.run_as == self._user

    def _check_may_change(self, task: Task, what: str) -> None:
        if not self.may_change(task):
            raise ValueError(f"task {task.task_id} runs as {task.run_as or 'the coordinator'}; "
                             f"you can {what} only your own tasks")

    def resubmit(self, task_id: int, hostname: Optional[str] = None, **changes: Any) -> Task:
        """A new task with the spec of finished task `task_id` (its environment too), with
        `changes` to some of SPEC_FIELDS, on `hostname` (default: the old task's host)."""
        unknown = set(changes) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"cannot change {', '.join(sorted(unknown))}")
        old = self.get(task_id)
        if not old.state.is_terminal:
            raise ValueError(f"task {task_id} is {old.state.value}; only finished tasks can be "
                             "resubmitted")
        spec = {name: getattr(old, name) for name in SPEC_FIELDS}
        spec.update(changes)
        return self.submit(resubmit_of=task_id, hostname=hostname or old.hostname, **spec)

    def lost(self, since: float) -> List[Task]:
        """Failed tasks whose last run was lost, finished at or after `since`, that were not
        resubmitted or cancelled yet."""
        tasks = self._repo.list_tasks()
        resubmitted = {t.resubmit_of for t in tasks}
        return [t for t in tasks if t.state == TaskState.FAILED and t.run is not None
                and t.run.status == RunStatus.LOST and (t.finished_at or 0) >= since
                and t.task_id not in resubmitted and not t.cancel_requested]

    def update(self, task_id: int, **changes: Any) -> Tuple[Task, Dict[str, Tuple[Any, Any]]]:
        """Change spec fields of a task: any of SPEC_FIELDS while it is pending, only
        UPDATABLE_WHILE_RUNNING once it runs. Returns the task and {field: (old, new)} of
        what actually changed."""
        unknown = set(changes) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"cannot update {', '.join(sorted(unknown))}")
        current = self.get(task_id)
        self._check_may_change(current, "update")
        if current.state.is_terminal:
            raise ValueError(f"task {task_id} is {current.state.value}; finished tasks cannot "
                             "be updated")
        changed = {name for name, value in changes.items() if value != getattr(current, name)}
        if "gpu_ids" in changed and "num_gpus" not in changes \
                and changes.get("force", current.force):
            changes = dict(changes, num_gpus=len(changes["gpu_ids"]))  # --now: all of them
            changed.add("num_gpus")
        host = current.hostname
        new = validated(dataclasses.replace(current, **changes), changed,
                        cwd_exists=lambda path: self._cwd_exists(host, path),
                        local=self._is_local(host), output_check=self._check_output(host))
        if "gpu_ids" in changed:
            check_known_gpus(new.gpu_ids, self._known_gpus())
        diff = {name: (getattr(current, name), getattr(new, name)) for name in SPEC_FIELDS
                if getattr(new, name) != getattr(current, name)}
        if not diff:
            return current, {}
        pending_only = sorted(set(diff) - UPDATABLE_WHILE_RUNNING)
        if current.state == TaskState.RUNNING and pending_only:
            raise ValueError(_running_error(task_id, pending_only))
        states = [TaskState.PENDING] if pending_only else [TaskState.PENDING, TaskState.RUNNING]
        updated = self._repo.update_task(task_id, {k: v[1] for k, v in diff.items()}, states,
                                         self._clock.now())
        if updated is None:  # it started (or ended) since we read it
            state = self.get(task_id).state
            if state == TaskState.RUNNING:
                raise ValueError(_running_error(task_id, pending_only))
            raise ValueError(f"task {task_id} is {state.value}; finished tasks cannot be updated")
        return updated, diff

    def get(self, task_id: int) -> Task:
        task = self._repo.get_task(task_id)
        if task is None:
            raise TaskNotFound(task_id)
        return task

    def runs(self, task_id: int) -> List[TaskRun]:
        self.get(task_id)
        return self._repo.list_runs(task_id)

    def list(
        self, states: Optional[Iterable[TaskState]] = None, limit: Optional[int] = None
    ) -> List[Task]:
        return self._repo.list_tasks(states, limit)

    def cancel(self, task_id: int, by: str) -> Task:
        """Pending tasks are cancelled at once; running ones are killed by the scheduler; a
        lost task is marked so `lost` leaves it out. `by`, who cancels, is required."""
        name = self._user or check_owner(by)
        if name is None:
            raise ValueError("say who is cancelling (--by NAME)")
        current = self.get(task_id)
        if not (self.may_change(current) or current.cancellable):
            raise ValueError(f"task {task_id} runs as {current.run_as or 'the coordinator'} "
                             "and is not cancellable; ask its owner")
        task = self._repo.request_cancel(task_id, self._clock.now(), name)
        if task is None:
            raise TaskNotFound(task_id)
        return task

    def move(self, task_id: int, by: str, before: Optional[int] = None,
             after: Optional[int] = None, last: bool = False) -> List[Task]:
        """Move pending task `task_id` among the queued tasks of its owner `by`: to the
        first of their places (default), the last, or just before / after another of their
        tasks. The task takes one of the owner's places in the queue and their other tasks
        shift into the rest, so nobody else's tasks move. Returns the owner's queued tasks
        in their new order."""
        if sum((before is not None, after is not None, last)) > 1:
            raise ValueError("give one of --first, --last, --before and --after")
        name = check_owner(by)
        if name is None:
            raise ValueError("say who you are (--by NAME): you can move only your own tasks")
        task = self.get(task_id)
        self._check_may_change(task, "move")
        if task.state != TaskState.PENDING:
            raise ValueError(f"task {task_id} is {task.state.value}; only pending tasks can "
                             "be moved")
        if not in_queue(task):
            raise ValueError(f"task {task_id} runs now (--now) on its GPUs; it is not in the "
                             "queue")
        if not owned_by(task, name):
            owner = task_owner(task)
            if owner is None:
                raise ValueError(f"task {task_id} has no owner; set it first: tsched update "
                                 f"{task_id} --owner NAME")
            raise ValueError(f"task {task_id} belongs to {owner}; you can move only your own "
                             "tasks")
        mine = queue_order(t for t in self._repo.list_tasks([TaskState.PENDING])
                           if in_queue(t) and owned_by(t, name))
        others = [t for t in mine if t.task_id != task_id]
        index = 0
        for other_id in (before, after):
            if other_id is None:
                continue
            if other_id == task_id:
                raise ValueError("move a task before or after another task")
            found = [i for i, t in enumerate(others) if t.task_id == other_id]
            if not found:
                raise ValueError(f"task {other_id} is not a queued task of {name}")
            index = found[0] + (other_id == after)
        if last:
            index = len(others)
        order = others[:index] + [task] + others[index:]
        if order == mine:
            return mine
        # the keys are distinct (add_task), so the queue order follows them exactly
        places = sorted(t.queue_place for t in mine)
        keys = {t.task_id or 0: place for t, place in zip(order, places)}
        if not self._repo.set_queue_keys(keys, {t.task_id or 0: t.queue_place for t in mine}):
            raise ValueError("the queue changed meanwhile (a task started or was added); "
                             "try again")
        return [self.get(t.task_id or 0) for t in order]
