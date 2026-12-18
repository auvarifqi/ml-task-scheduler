"""`tsched join`: let the coordinator run your tasks as you.

Joining adds one line to your `~/.ssh/authorized_keys` on each host: the coordinator's
public key, restricted so that it can do one thing, run the tsched agent (agent.py), which
starts, watches and stops your tasks. No shell, no port forwarding, no pty. `tsched leave`
removes the line. The line is marked with MARKER, so it can be found again and nothing else
in the file is touched.
"""

import shlex
from typing import Optional, Sequence

MARKER = "tsched-coordinator"


def agent_command(python: str, pythonpath: Optional[str]) -> str:
    cmd = f"{python} -m ml_task_scheduler.agent"
    return f"PYTHONPATH={shlex.quote(pythonpath)} {cmd}" if pythonpath else cmd


def authorized_line(public_key: str, python: str, pythonpath: Optional[str],
                    from_addrs: Sequence[str] = ()) -> str:
    """The authorized_keys line for the coordinator's `public_key` ("ssh-ed25519 AAAA...")."""
    parts = public_key.split()
    if len(parts) < 2 or not parts[0].startswith(("ssh-", "ecdsa-")):
        raise ValueError(f"not an SSH public key: {public_key[:40]!r}")
    command = agent_command(python, pythonpath).replace('"', '\\"')
    options = ["restrict", f'command="{command}"']
    if from_addrs:
        options.insert(1, f'from="{",".join(from_addrs)}"')
    return f"{','.join(options)} {parts[0]} {parts[1]} {MARKER}"


def without_tsched(text: str) -> str:
    """`text` (an authorized_keys file) without the lines tsched added."""
    kept = [line for line in text.splitlines() if not line.rstrip().endswith(" " + MARKER)]
    return "".join(line + "\n" for line in kept)


def with_line(text: str, line: str) -> str:
    """`text` with `line` as its only tsched line (added once, however often you join)."""
    return without_tsched(text) + line + "\n"


def has_line(text: str) -> bool:
    return any(line.rstrip().endswith(" " + MARKER) for line in text.splitlines())


# The same edit on another host, run there with the user's own SSH login: reads the new
# line (or nothing, to remove) on stdin. Only POSIX sh, so it needs nothing installed.
REMOTE_EDIT = (
    'umask 077; mkdir -p ~/.ssh; f=~/.ssh/authorized_keys; touch "$f"; '
    'line=$(cat); grep -v " ' + MARKER + '$" "$f" > "$f.tsched.tmp" || true; '
    '[ -n "$line" ] && printf "%s\\n" "$line" >> "$f.tsched.tmp"; '
    'mv "$f.tsched.tmp" "$f"; chmod 600 "$f"'
)
