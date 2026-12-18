"""Interactive `submit -i` / `update -i`: one prompt per field, each checked as it is typed.

The answers are turned into the same arguments the flag-based commands take, and shown as
the equivalent command line before anything is submitted.
"""

import os
import shlex
from dataclasses import dataclass, field
from typing import AbstractSet, Callable, Dict, List, Mapping, Optional, TextIO, TypeVar

from ml_task_scheduler.durations import format_duration, parse_duration
from ml_task_scheduler.models import Task
from ml_task_scheduler.service import (SERIAL_GROUP_RE, check_known_gpus, check_output_template,
                                    check_owner, parse_gpu_ids)

T = TypeVar("T")
NONE_WORDS = ("none", "-")


class Aborted(Exception):
    """The user left with Ctrl-C / Ctrl-D or declined to confirm."""


class Prompter:
    def __init__(self, input_fn: Callable[[str], str], out: TextIO):
        self._input = input_fn
        self._out = out

    def say(self, text: str = "") -> None:
        print(text, file=self._out)

    def raw(self, prompt: str) -> str:
        try:
            return self._input(prompt)
        except (EOFError, KeyboardInterrupt):
            self.say()
            raise Aborted() from None

    def ask(self, label: str, check: Callable[[str], T], default: str = "",
            shown_default: Optional[str] = None) -> T:
        """Ask until `check` accepts the answer (blank = `default`); `check` raises
        ValueError with the reason otherwise."""
        shown = default if shown_default is None else shown_default
        prompt = f"{label} [{shown}]: " if shown else f"{label}: "
        while True:
            text = self.raw(prompt).strip() or default
            try:
                return check(text)
            except ValueError as exc:
                self.say(f"  {exc}")

    def yes_no(self, label: str, default: Optional[bool]) -> bool:
        """`default` None: no default, an answer is required."""
        def check(text: str) -> bool:
            if text.lower() in ("y", "yes"):
                return True
            if text.lower() in ("n", "no"):
                return False
            raise ValueError("answer y or n")
        if default is None:
            return self.ask(f"{label} [y/n]", check)
        return self.ask(f"{label} [{'Y/n' if default else 'y/N'}]", check,
                        "y" if default else "n", shown_default="")


# ---- per-field checks ------------------------------------------------------------------------


def _optional(text: str) -> Optional[str]:
    return None if text.lower() in NONE_WORDS else text


def check_cwd(text: str) -> str:
    path = os.path.abspath(os.path.expanduser(text))
    if not os.path.isdir(path):
        raise ValueError(f"{path} is not a directory")
    return path


def check_nonempty(text: str) -> str:
    if not text:
        raise ValueError("required")
    return text


def check_count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ValueError("enter a whole number") from None
    if value < 0:
        raise ValueError("must be >= 0")
    return value


def check_timeout(text: str) -> Optional[float]:
    value = _optional(text)
    return None if not value else parse_duration(value)


def check_serial(text: str) -> Optional[str]:
    value = _optional(text)
    if value and not SERIAL_GROUP_RE.fullmatch(value):
        raise ValueError("use 1-64 letters, digits, '.', '_', '-'")
    return value or None


def check_gpu_list(text: str, needed: int, known: AbstractSet[int]) -> List[int]:
    """'4,5' -> [4, 5]; 'any' (or blank) -> []: any GPUs. At least `needed` GPUs, all
    `known` (if known)."""
    value = _optional(text)
    if not value or value.lower() == "any":
        return []
    ids = parse_gpu_ids(value)
    if any(g < 0 for g in ids) or len(set(ids)) != len(ids):
        raise ValueError("give distinct GPU numbers")
    if len(ids) < needed:
        raise ValueError(f"the task needs {needed} GPUs: give at least {needed}")
    check_known_gpus(ids, known)
    return ids


def duration_arg(seconds: float) -> str:
    """`seconds` in the shortest form parse_duration reads back exactly."""
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{int(seconds // size)}{unit}"
    return f"{seconds:g}s"


# ---- the form --------------------------------------------------------------------------------


@dataclass
class Answers:
    """The task fields as answered."""

    submitted_by: Optional[str]
    cwd: str
    command: str
    num_gpus: int
    timeout: Optional[float]
    stdout_path: str
    stderr_path: str
    cancellable: bool
    retries: int = 0
    serial_group: Optional[str] = None
    force: bool = False
    gpu_ids: List[int] = field(default_factory=list)

    def fields(self) -> Dict[str, object]:
        """Keyword arguments for TaskService.submit / update (the command runs in a shell)."""
        return {"submitted_by": self.submitted_by, "cwd": self.cwd, "command": self.command,
                "args": [], "use_shell": True, "num_gpus": self.num_gpus,
                "timeout": self.timeout, "stdout_path": self.stdout_path,
                "stderr_path": self.stderr_path, "cancellable": self.cancellable,
                "retries": self.retries, "serial_group": self.serial_group,
                "force": self.force, "gpu_ids": self.gpu_ids}


@dataclass(frozen=True)
class FormContext:
    cwd: str
    default_stdout: str
    default_stderr: str
    guess_owner: Callable[[str], Optional[str]]
    """Owner guessed for a task in this directory, shown as a hint."""
    known_gpus: AbstractSet[int] = frozenset()
    """The GPUs of this host, empty if unknown."""


def ask_task(p: Prompter, ctx: FormContext, base: Optional[Task] = None) -> Answers:
    """Ask for every field; `base` (for update) provides the defaults."""
    owner_default = (base.submitted_by or "") if base else ""
    guess = ctx.guess_owner(base.cwd if base else ctx.cwd)
    hint = f"empty = not set{f', guessed as {guess}' if guess else ''}"
    if owner_default:
        hint = f"{owner_default}; '-' = not set"
    owner = p.ask(f"Owner ({hint})", lambda t: check_owner(_optional(t)), owner_default,
                  shown_default="")
    cwd = p.ask("Working directory", check_cwd, base.cwd if base else ctx.cwd)
    command = p.ask("Command (as you type it in a terminal)", check_nonempty,
                    base.display_command if base else "")
    num_gpus = p.ask("GPUs", check_count, str(base.num_gpus) if base else "1")
    timeout = p.ask("Timeout (e.g. 6h, 'none')", check_timeout,
                    duration_arg(base.timeout) if base and base.timeout else "none")
    stdout_default = base.stdout_path if base and base.stdout_path else ctx.default_stdout
    stdout = p.ask("stdout", lambda t: check_output_template(t, cwd), stdout_default)
    stderr_default = base.stderr_path if base and base.stderr_path else ctx.default_stderr
    if base and base.stderr_path and base.stderr_path == base.stdout_path:
        stderr_default = "="
    stderr = p.ask("stderr ('=' = same file as stdout)",
                   lambda t: stdout if t == "=" else check_output_template(t, cwd),
                   stderr_default)

    cancellable = p.yes_no("Free for cancelling (anyone may cancel it)?",
                           base.cancellable if base else True)
    answers = Answers(owner, cwd, command, num_gpus, timeout, stdout, stderr, cancellable)
    if base is not None:
        answers.retries = base.retries
        answers.serial_group, answers.force = base.serial_group, base.force
        answers.gpu_ids = list(base.gpu_ids)
    if p.yes_no("More options (retries, serial group, which GPUs, run now)?", False):
        answers.retries = p.ask("Retries", check_count, str(answers.retries))
        answers.serial_group = p.ask("Serial group ('none' = no group)", check_serial,
                                     answers.serial_group or "none")
        answers.gpu_ids = p.ask("Run only on these GPUs (e.g. 1 or 4,5; 'any' = any GPUs)",
                                lambda t: check_gpu_list(t, num_gpus, ctx.known_gpus),
                                ",".join(map(str, answers.gpu_ids)) or "any")
        answers.force = bool(answers.gpu_ids) and p.yes_no(
            "Run now on all of them, without waiting for them to be idle or for the queue?",
            answers.force)
        if answers.force:
            answers.num_gpus = len(answers.gpu_ids)
    return answers


def summary(a: Answers, guess: Optional[str], conda: Optional[str]) -> List[str]:
    """`conda`: the environment the task inherits, as shown by environment_label."""
    output = (f"{a.stdout_path} (stdout + stderr)" if a.stdout_path == a.stderr_path
              else f"{a.stdout_path} / {a.stderr_path}")
    extras = [f"gpus {a.num_gpus}", f"timeout {format_duration(a.timeout)}",
              "cancellable" if a.cancellable else "not cancellable"]
    if a.retries:
        extras.append(f"retries {a.retries}")
    if a.serial_group:
        extras.append(f"serial group {a.serial_group}")
    if a.gpu_ids:
        extras.append(f"{'now' if a.force else 'only'} on {','.join(map(str, a.gpu_ids))}")
    owner = a.submitted_by or (f"{guess} (guessed)" if guess else "-")
    rows = [("owner", owner), ("cwd", a.cwd), ("command", a.command),
            ("env", conda or "-"), ("", " · ".join(extras)), ("output", output)]
    return [f"  {k.ljust(8)}  {v}" for k, v in rows]


def submit_command(a: Answers, cwd: str, default_stdout: str, default_stderr: str) -> str:
    """The non-interactive `tsched submit` that does the same."""
    argv = ["tsched", "submit"]
    if a.submitted_by:
        argv += ["--owner", a.submitted_by]
    if a.cwd != cwd:
        argv += ["--cwd", a.cwd]
    argv += ["--gpus", str(a.num_gpus)]
    if a.timeout is not None:
        argv += ["--timeout", duration_arg(a.timeout)]
    if not a.cancellable:
        argv.append("--no-cancellable")
    if a.retries:
        argv += ["--retries", str(a.retries)]
    if a.serial_group:
        argv += ["--serial", a.serial_group]
    if a.force:
        argv.append("--now")
    if a.gpu_ids:
        argv += ["--gpu-ids", ",".join(map(str, a.gpu_ids))]
    if a.stdout_path == a.stderr_path:
        argv += ["--log", a.stdout_path]
    else:
        if a.stdout_path != default_stdout:
            argv += ["--stdout", a.stdout_path]
        if a.stderr_path != default_stderr:
            argv += ["--stderr", a.stderr_path]
    return shlex.join(argv + ["--", a.command])


def update_command(task_id: int, diff: Mapping[str, object], a: Answers) -> str:
    """The non-interactive `tsched update` that makes the changes in `diff`."""
    argv = ["tsched", "update", str(task_id)]
    if "submitted_by" in diff:
        argv += ["--owner", a.submitted_by or ""]
    if "cwd" in diff:
        argv += ["--cwd", a.cwd]
    if "num_gpus" in diff:
        argv += ["--gpus", str(a.num_gpus)]
    if "timeout" in diff:
        argv += ["--timeout", duration_arg(a.timeout)] if a.timeout else ["--no-timeout"]
    if "cancellable" in diff:
        argv.append("--cancellable" if a.cancellable else "--no-cancellable")
    if "retries" in diff:
        argv += ["--retries", str(a.retries)]
    if "serial_group" in diff:
        argv += ["--serial", a.serial_group] if a.serial_group else ["--no-serial"]
    if "force" in diff:
        argv.append("--now" if a.force else "--no-now")
    if "gpu_ids" in diff:
        argv += ["--gpu-ids", ",".join(map(str, a.gpu_ids))] if a.gpu_ids else ["--no-gpu-ids"]
    if "stdout_path" in diff or "stderr_path" in diff:
        if a.stdout_path == a.stderr_path:
            argv += ["--log", a.stdout_path]
        else:
            argv += ["--stdout", a.stdout_path, "--stderr", a.stderr_path]
    if {"command", "args", "use_shell"} & set(diff):
        argv += ["--", a.command]
    return shlex.join(argv)
