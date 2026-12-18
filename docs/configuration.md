# Configuration

`tsched` reads `<home>/config.json`, where `<home>` is `$TSCHED_HOME` or `~/.tsched` of the
coordinator account. Every key is optional. An unknown key is an error, so a typo cannot
pass silently. After a change, run `tsched admin restart`.

Ready-made files are in [examples/](../examples).

## Machines

| Key | Default | Meaning |
|---|---|---|
| `hosts` | this machine only | The machines to schedule on, in order of preference. See below. |
| `default_host` | `"any"` | Where a job goes without `--host`: a host name, or `"any"` for the first host where it fits. |
| `ssh_key` | none | The coordinator's private key for every SSH call. A relative path is relative to `<home>`. Users authorise its public half with `tsched join`. |
| `ssh_from` | `[]` | Addresses the coordinator connects from. When set, each user's key line gets `from="..."`, so the key is useless from anywhere else. |
| `ssh_options` | batch mode, connection sharing | Options for every `ssh` call. |
| `ssh_timeout` | `60` | Seconds before an SSH call counts as failed. |
| `remote_sample_interval` | `15` | Seconds between GPU readings of a remote host. |
| `user_dir` | `"~/.tsched"` | Where a user's job files (logs, status) go on each host, in their home. |

### One host

```json
{"name": "gpu-b", "label": "Node B (2× 24G)", "ssh": "tsched@192.0.2.11",
 "addr": "192.0.2.11", "python": "/usr/bin/python3", "pythonpath": "/opt/tsched"}
```

| Key | Meaning |
|---|---|
| `name` | Short name: `--host NAME`, status tables, messages. Required. Not `any`. |
| `label` | Longer name for people. The GPU sizes are read from the driver; the label is only text. |
| `ssh` | `user@address` of the coordinator's login there. Leave it out for the machine the coordinator runs on (at most one host). |
| `addr` | Address at which *other users'* jobs are started, as `<user>@addr`. Use `127.0.0.1` for the coordinator's own machine. Without it, only the coordinator account runs jobs on that host. |
| `python` | A Python there that can import `ml_task_scheduler` and `pynvml`. |
| `pythonpath` | Directory holding the `ml_task_scheduler` package there. Leave it out when the package is pip-installed. `scripts/deploy.sh` copies the code to this directory. |

## When a GPU is free

| Key | Default | Meaning |
|---|---|---|
| `idle_window_minutes` | `10` | How long a GPU must have been idle, or have kept the memory free. |
| `mem_headroom_mib` | `4096` | Memory kept free on top of a job's `--mem`, so other people's processes can grow. |
| `mem_threshold_mib` | `1024` | A GPU using less than this counts as idle. |
| `util_threshold` | `5` | A GPU below this utilisation (%) counts as idle. |
| `telemetry_stale_seconds` | `180` | A GPU without a reading for this long is unknown, and nothing starts on it. |
| `sample_interval` | `5` | Seconds between GPU readings of the local host. |
| `history_retention_days` | `90` | How long per-minute GPU history is kept. |

## Queue

| Key | Default | Meaning |
|---|---|---|
| `head_wait_limit` | `7200` | Seconds the first job that does not fit may be overtaken. After that, GPUs are held for it. |
| `loop_interval` | `30` | Seconds between scheduler cycles. |
| `kill_grace_seconds` | `30` | Seconds between SIGTERM and SIGKILL when a job is stopped. |
| `requeue_after_restart` | `true` | Run a job again when a host restart killed it. Such runs do not count against `--retries`. |
| `scheduler_alert_seconds` | `300` | The watchdog reports a scheduler whose heartbeat is older than this. `0`: never. |

## Watching jobs

| Key | Default | Meaning |
|---|---|---|
| `stall_minutes` | `30` | A job with no output for this long and idle processes is reported. A job's `--stall` overrides it. |
| `run_sample_interval` | `60` | Seconds between samples of a running job (processes, CPU, memory, output size). |
| `sample_retention_days` | `30` | How long those samples are kept. |
| `output_tail_bytes` | `16384` | How much of a job's output is kept with its result. |

## Idle processes

The pruner looks for processes of *any* user that hold GPU memory without doing work. It
only reports unless `prune_kill` is set. It runs on the coordinator's own machine.

| Key | Default | Meaning |
|---|---|---|
| `prune_enabled` | `false` | Look for idle processes. |
| `prune_kill` | `false` | Also stop them. Agree on this with your team first. |
| `prune_idle_minutes` | `30` | How long a process must have been idle. |
| `prune_user_allowlist` | `[]` | Unix accounts whose processes are never touched. |

## Messages

| Key | Default | Meaning |
|---|---|---|
| `notify_provider` | none | `"slack"`, `"lark"` or `"feishu"`. Without it, nothing is posted. |
| `notify_env_file` | none | File with the provider's secrets. A relative path is relative to the config file. Mode 600. |
| `notify_channel` | none | Slack: the channel. Lark: unused. |
| `notify_events` | `["launched", "finished", "started"]` | Which events are posted: `registered`, `launched`, `finished` (or only `failed`), `started` (the scheduler itself). Stall alerts are always posted. |
| `notify_users` | `{}` | Unix user -> the provider's member id, to mention people when their job fails or stalls. |

Setup for each provider: [messaging.md](messaging.md). The older names `slack_env_file`,
`slack_channel`, `slack_notify` and `slack_users` are still read.

## Environment

| Variable | Meaning |
|---|---|
| `TSCHED_HOME` | The state directory, instead of `~/.tsched`. |
| `TSCHED_PYTHON` | The Python the `tsched` script runs, instead of `.venv/bin/python` next to it or `python3`. |

A job gets `CUDA_VISIBLE_DEVICES`, `TSCHED_TASK_ID` and `TSCHED_ATTEMPT` when it starts.
