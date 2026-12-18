"""Who a task or GPU process belongs to.

A task's owner is the name given at submission (--owner), which defaults to the Unix
user who submitted it. GPU processes belong to the Unix account that runs them.
"""

import os
import pwd
from typing import Optional

from ml_task_scheduler.models import Task


def submitter(task: Task) -> Optional[str]:
    """The Unix user whose shell submitted the task, from its saved environment."""
    env = task.env or {}
    return env.get("USER") or env.get("LOGNAME") or None


def task_owner(task: Task) -> Optional[str]:
    """`submitted_by` if it was given, else the submitting Unix user."""
    return task.submitted_by or submitter(task)


def owned_by(task: Task, name: str) -> bool:
    """Whether `name` is the task's owner; case does not matter."""
    owner = task_owner(task)
    return owner is not None and owner.lower() == name.strip().lower()


def owner_label(task: Task) -> Optional[str]:
    """Owner for display."""
    return task_owner(task)


def process_owner(pid: int, proc_root: str = "/proc") -> Optional[str]:
    """The Unix account running `pid`; None if the process is not visible (for example,
    it runs in a container with its own process namespace)."""
    try:
        uid = os.stat(os.path.join(proc_root, str(pid))).st_uid
    except OSError:
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)
