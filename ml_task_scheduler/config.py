"""Configuration: dataclass defaults, overridable by `<home>/config.json` or `--config`.

The home directory defaults to `~/.tsched` and can be set via `TSCHED_HOME`.
"""

import dataclasses
import getpass
import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

HOME_ENV = "TSCHED_HOME"
CONFIG_FILE = "config.json"
POOL = "any"
"""Host name of tasks that may run on any host: the first one that claims them."""


@dataclass(frozen=True)
class HostConfig:
    """One machine tsched schedules on."""

    name: str
    """Short name used everywhere: `--host NAME`, status, notifications."""
    ssh: Optional[str] = None
    """`user@address` to reach it over SSH; None for the machine the coordinator runs on."""
    python: str = "python3"
    """Python on that machine that can import ml_task_scheduler (and pynvml)."""
    pythonpath: Optional[str] = None
    """Directory holding the ml_task_scheduler package on that machine, if not installed."""
    label: Optional[str] = None
    """Longer name for people, e.g. "Node A (4x 80G)"."""
    addr: Optional[str] = None
    """Address the tasks of other users are started at, as `<user>@addr` over SSH (their
    `tsched join` key): 127.0.0.1 for the coordinator's own machine. None: only the
    coordinator's account runs tasks here."""

    @property
    def is_remote(self) -> bool:
        return self.ssh is not None

    @property
    def display(self) -> str:
        return self.label or self.name


@dataclass(frozen=True)
class Config:
    home: Path
    hostname: str = field(default_factory=socket.gethostname)
    db_file: str = "scheduler.db"
    logs_subdir: str = "logs"
    runs_subdir: str = "runs"

    # telemetry
    sample_interval: float = 5.0
    history_retention_days: float = 90.0

    # availability
    idle_window_minutes: int = 10
    mem_threshold_mib: float = 1024.0
    util_threshold: float = 5.0
    telemetry_stale_seconds: float = 180.0

    # scheduler
    loop_interval: float = 30.0
    head_wait_limit: float = 2 * 3600.0
    kill_grace_seconds: float = 30.0
    requeue_after_restart: bool = True
    """Run tasks killed by a host restart again (same task, next attempt)."""
    scheduler_alert_seconds: float = 300.0
    """The watchdog posts an alert when the scheduler's heartbeat is this old; 0 = never."""

    # task observability
    run_sample_interval: float = 60.0
    sample_retention_days: float = 30.0
    output_tail_bytes: int = 16 * 1024
    stall_minutes: float = 30.0
    """A running task with no output for this long and an idle CPU / GPU is flagged."""

    # pruner (report-only unless prune_kill is set)
    prune_enabled: bool = False
    prune_kill: bool = False
    prune_idle_minutes: int = 30
    prune_user_allowlist: Tuple[str, ...] = ()  # Unix accounts never pruned

    # machines: the coordinator runs here and reaches the others over SSH
    hosts: Tuple["HostConfig", ...] = ()
    """The machines tsched schedules on. Empty: only this machine, as `hostname`."""
    default_host: str = "any"
    """Where `submit` puts a task without --host: a host name, or "any" (the first host
    where it fits, in the order of `hosts`)."""
    remote_sample_interval: float = 15.0
    """Seconds between GPU readings of a remote host (one SSH call each)."""
    ssh_options: Tuple[str, ...] = (
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ControlMaster=auto", "-o", "ControlPath=/tmp/tsched-ssh-%r@%h:%p",
        "-o", "ControlPersist=120", "-o", "ServerAliveInterval=30",
    )
    ssh_timeout: float = 60.0
    ssh_from: Tuple[str, ...] = ()
    """Addresses the coordinator connects from, for `from=` in users' authorized_keys
    lines; empty: no such restriction."""
    ssh_key: Optional[str] = None
    """Private key of the coordinator for every SSH call (users authorise its public key
    with `tsched join`); relative paths are relative to the home directory."""

    # people: each task runs as the account that submitted it
    coordinator_user: str = field(default_factory=getpass.getuser)
    """The account that runs the daemons; its tasks need no `tsched join`."""
    user_dir: str = "~/.tsched"
    """Where the task files of another user go on each host, in their home (expanded there)."""

    # sharing GPUs with other people's processes (tasks with --mem)
    mem_headroom_mib: float = 4096.0
    """Free memory kept on top of a task's --mem, for other users' jobs to grow."""

    # notifications (messaging/): where task events are posted
    notify_provider: Optional[str] = None
    """"slack", "lark" (or "feishu"); None: no notifications."""
    notify_env_file: Optional[str] = None
    """File with the provider's secrets, readable only by its owner: SLACK_BOT_TOKEN=xoxb-...
    for Slack, LARK_WEBHOOK_URL=... for Lark. Relative paths are relative to the config file."""
    notify_channel: Optional[str] = None
    """Slack: channel name (#gpu-queue) or id. Lark: unused, the webhook belongs to a group."""
    notify_events: Tuple[str, ...] = ("launched", "finished", "started")
    """Events posted: registered, launched, finished (or only "failed"), started."""
    notify_users: Mapping[str, str] = field(default_factory=dict)
    """Task owner (Unix user) -> the provider's member id, to @-mention them when their
    task fails."""

    @property
    def machines(self) -> Tuple["HostConfig", ...]:
        """`hosts`, or this machine alone."""
        return self.hosts or (HostConfig(self.hostname),)

    def host(self, name: str) -> "HostConfig":
        for h in self.machines:
            if h.name == name:
                return h
        raise ValueError(f"unknown host {name!r}: use one of "
                         f"{', '.join(h.name for h in self.machines)}, or {POOL}")

    def for_host(self, name: str) -> "Config":
        """This config as seen by one host's scheduler and telemetry."""
        return dataclasses.replace(self, hostname=name)

    def host_as(self, name: str, user: Optional[str]) -> "HostConfig":
        """How the scheduler reaches `name` to run tasks as `user`: the coordinator's own
        account as configured, anyone else as `user@addr` (also on the local machine)."""
        host = self.host(name)
        if user is None or user == self.coordinator_user:
            return host
        if not host.addr:
            raise ValueError(f"{name} runs tasks only as {self.coordinator_user}")
        return dataclasses.replace(host, ssh=f"{user}@{host.addr}")

    def is_coordinator(self, user: Optional[str]) -> bool:
        return user is None or user == self.coordinator_user

    @property
    def gateway_socket(self) -> Path:
        """Unix socket where other users' `tsched` reaches the gateway daemon."""
        return self.home / "public" / "gateway.sock"

    @property
    def key_path(self) -> Optional[Path]:
        return self.home / Path(self.ssh_key).expanduser() if self.ssh_key else None

    def user_status_path(self, task_id: int, attempt: int) -> str:
        return f"{self.user_dir}/runs/{task_id}/{attempt}/status.json"

    @property
    def user_stdout_template(self) -> str:
        return f"{self.user_dir}/logs/{{id}}/{{attempt}}.out"

    @property
    def user_stderr_template(self) -> str:
        return f"{self.user_dir}/logs/{{id}}/{{attempt}}.err"

    @property
    def heartbeat_path(self) -> Path:
        return self.home / "heartbeat.json"

    @property
    def db_path(self) -> Path:
        return self.home / self.db_file

    @property
    def logs_dir(self) -> Path:
        return self.home / self.logs_subdir

    @property
    def runs_dir(self) -> Path:
        return self.home / self.runs_subdir

    @property
    def default_stdout_template(self) -> str:
        return str(self.logs_dir / "{id}" / "{attempt}.out")

    @property
    def default_stderr_template(self) -> str:
        return str(self.logs_dir / "{id}" / "{attempt}.err")

    def lock_path(self, daemon: str) -> Path:
        return self.home / f"{daemon}.lock"

    def run_dir(self, task_id: int, attempt: int) -> Path:
        """Scheduler-internal files of one run (launcher status and log)."""
        return self.runs_dir / str(task_id) / str(attempt)

    def status_path(self, task_id: int, attempt: int) -> Path:
        return self.run_dir(task_id, attempt) / "status.json"

    def ensure_dirs(self) -> None:
        """Create the state dirs. The db stores submitters' environments: the home is
        pass-through only (others reach public/, the gateway socket), logs and runs are
        owner-only."""
        modes = ((self.home, 0o711), (self.logs_dir, 0o700), (self.runs_dir, 0o700),
                 (self.gateway_socket.parent, 0o755))
        for path, mode in modes:
            path.mkdir(parents=True, exist_ok=True)
            os.chmod(path, mode)


def default_home(environ: Mapping[str, str] = os.environ) -> Path:
    return Path(environ.get(HOME_ENV) or Path.home() / ".tsched").expanduser()


def load_config(
    home: Optional[Path] = None,
    environ: Mapping[str, str] = os.environ,
    config_file: Optional[Path] = None,
) -> Config:
    """`config_file` must exist when given; otherwise `<home>/config.json` is optional."""
    home = Path(home).expanduser() if home else default_home(environ)
    overrides: Dict[str, Any] = {}
    if config_file is not None:
        config_file = Path(config_file).expanduser()
        if not config_file.is_file():
            raise ValueError(f"config file {config_file} not found")
    else:
        config_file = home / CONFIG_FILE
    if config_file.exists():
        overrides = _current_keys(json.loads(config_file.read_text()))
        env_file = overrides.get("notify_env_file")
        if env_file:
            overrides["notify_env_file"] = str(config_file.parent / Path(env_file).expanduser())
    return make_config(home, overrides)


LEGACY_KEYS = {"slack_env_file": "notify_env_file", "slack_channel": "notify_channel",
               "slack_notify": "notify_events", "slack_users": "notify_users"}
"""Names from when Slack was the only provider; still read, and they imply it."""


def _current_keys(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """`overrides` with the legacy `slack_*` keys under their `notify_*` names."""
    values = {k: v for k, v in overrides.items() if k not in LEGACY_KEYS}
    for old, new in LEGACY_KEYS.items():
        if old not in overrides:
            continue
        if new in values:
            raise ValueError(f"config has both {old} and {new}: keep {new}")
        values[new] = overrides[old]
    if (not values.get("notify_provider") and overrides.get("slack_env_file")
            and overrides.get("slack_channel")):
        values["notify_provider"] = "slack"
    return values


def make_config(home: Path, overrides: Mapping[str, Any]) -> Config:
    overrides = _current_keys(overrides)
    known = {f.name for f in dataclasses.fields(Config)} - {"home"}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
    values = dict(overrides)
    for key in ("prune_user_allowlist", "notify_events", "ssh_options", "ssh_from"):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    if "hosts" in values:
        values["hosts"] = tuple(_host(h) for h in values["hosts"])
        names = [h.name for h in values["hosts"]]
        if len(set(names)) != len(names) or POOL in names:
            raise ValueError(f"host names must be unique and not {POOL!r}: {names}")
        if sum(not h.is_remote for h in values["hosts"]) > 1:
            raise ValueError("only one host may be local (without ssh)")
    config = Config(home=home, **values)
    if config.default_host != POOL:
        config.host(config.default_host)
    return config


def _host(data: Any) -> HostConfig:
    if not isinstance(data, Mapping) or "name" not in data:
        raise ValueError(f"each host needs at least a name: {data!r}")
    fields = {f.name for f in dataclasses.fields(HostConfig)}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"unknown host keys: {', '.join(sorted(unknown))}")
    return HostConfig(**data)
