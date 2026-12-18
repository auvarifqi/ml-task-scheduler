# Design

How `tsched` works inside, and why. Read [the README](../README.md) first.

## Goals

1. **No root and no cluster manager.** One ordinary account must be able to run it.
2. **Coexist with people who do not use it.** GPUs are shared with notebooks, model servers
   and jobs started by hand, so the scheduler must look at real GPU use, not only at its
   own bookings.
3. **Hardware is data.** Machines come from config, GPUs from the driver. No code path
   depends on a GPU model, a host name or a count.
4. **Never lose track of a job**, also when the scheduler, the SSH link or a host restarts.
5. **Small enough to read.** Standard library, SQLite, one process per daemon.

## Processes

| Process | Where | What it does |
|---|---|---|
| `tsched` (bash) | every user | Finds the Python, then either talks to the gateway (users) or runs the CLI directly (coordinator). Also starts and stops the daemons. |
| `telemetry` | coordinator | Reads every GPU every few seconds and stores one record per GPU per minute. |
| `scheduler` | coordinator | One loop per host: settle finished jobs, compute free GPUs, start what fits, sample running jobs. |
| `gateway` | coordinator | A Unix socket where other accounts' `tsched` sends commands. |
| `agent` | each remote host, per call | `python -m ml_task_scheduler.agent`: one JSON request on stdin, one reply. No state. |
| `launcher` | next to each job | Starts the job, waits for it, writes how it ended to a status file. |

A cron entry (`tsched admin start` installs it) restarts a daemon that stopped and starts
all of them after a reboot. Each daemon holds a file lock, so two copies cannot run.

## Module map

```
ml_task_scheduler/
  cli.py          commands, wiring; Runtime holds everything from the outside world
  service.py      submit / update / cancel / resubmit, with validation
  policy.py       which pending tasks start now, on which GPUs    (pure)
  availability.py which GPUs are free, from the history            (pure)
  scheduler.py    the loop: reap, schedule, launch, sample, stalls
  telemetry.py    GPU readings -> per-minute records
  gpu.py          GpuReader, and the NVML implementation
  process.py      ProcessManager: start, inspect and signal a job's process group
  launcher.py     runs one attempt and records its end
  remote.py       GpuReader and ProcessManager over SSH
  agent.py        the other end of remote.py
  gateway.py      the Unix socket for other accounts
  client.py       what other accounts run; also join / leave
  members.py      the restricted authorized_keys line
  observe.py      samples of running jobs, the stall rule          (pure)
  pruner.py       idle processes holding GPU memory
  notify.py       what is said about an event (Note)
  messaging/      who it is said to: Slack, Lark, yours
  storage/        Repository interface, SQLite, the all-hosts view
  formatting.py, plot.py, interactive.py, durations.py   the terminal side
```

The three modules marked *pure* hold the decisions. They take plain data and return plain
data, with no clock, database or process access, which is why they can be tested
exhaustively without a GPU.

## State

Everything is in one SQLite file, `<home>/scheduler.db`, owned by the coordinator.

| Table | Holds |
|---|---|
| `task` | What to run, as submitted, and where it stands. |
| `task_run` | One row per attempt: pids, times, how it ended, where output went. |
| `task_run_sample` | Periodic samples of a running attempt: processes, CPU, memory, output size. |
| `gpu_history` | One row per GPU per minute: mean and peak utilisation and memory, and the processes seen. |
| `gpu_booking` | Which task holds which GPU, from start to release. |
| `member` | Which user joined which host. |
| `prune_log` | Idle processes found or stopped. |

Each scheduler loop is the only writer of booking and running state for its host. The CLI
writes tasks; the scheduler picks them up on its next cycle. There is no message bus: the
database is the queue.

A task belongs to a host, or to the **pool** (`--host any`). Each host's loop looks at its
own queue and at the pool, and claims a pool task in one transaction when it starts it, so
two hosts cannot start the same task.

## When is a GPU free?

Bookings alone are not enough, because other people use the GPUs too. The scheduler
therefore decides from the **last N minutes of observed use**
(`availability.compute_availability`):

- **known**: a reading newer than `telemetry_stale_seconds`. No fresh reading, no start.
- **idle**: every minute of the window was under the memory and utilisation thresholds.
  Jobs without `--mem` need idle GPUs.
- **free memory**: the *least* memory that was free in any minute of the window. Jobs with
  `--mem` need `mem + headroom` of it. Taking the minimum means a neighbour that briefly
  peaks every few minutes is counted at its peak.
- **booked**: held by a tsched task. One tsched task per GPU.

Minutes when one of our own tasks held the GPU count as idle. Otherwise every job that
ends would force the next one to wait out a full window on a GPU that only we were using.

## Which task starts?

`policy.select_tasks`, in this order:

1. `--now` tasks with explicit GPUs start as soon as those GPUs are known and unbooked.
2. The rest go in queue order: submission time, unless an owner moved a task among their
   own (which never makes anyone else wait longer).
3. A task that fits takes GPUs: the lowest-numbered idle ones, or for `--mem` tasks the
   ones with the most free memory.
4. The first task that does not fit is the **blocked head**. Later tasks may still start
   (backfill). Once the head has waited longer than `head_wait_limit`, the GPUs *it could
   use* are held: nothing else starts on them, so they drain. GPUs too small for the head
   stay open, which matters on mixed machines: a job that needs 60G never blocks the 24G
   cards.
5. A task that can never fit on this host (more GPUs than it has, more memory than its
   cards have) is skipped here and does not block anyone.
6. Tasks of one `--serial` group run one at a time.

## Running a job

```
scheduler ── ProcessManager.launch ──> launcher (session leader) ──> bash -c "your command"
                                           │
                                           └── status.json: pid, start, exit code or signal,
                                               peak memory, CPU time, OOM kills
```

- The launcher is the leader of a new session, so its pid is the job's process group.
  Stopping a job signals the whole group: SIGTERM, then SIGKILL after a grace period.
- The scheduler does not wait on the job. It reads the status file. So the scheduler can
  restart, or lose its SSH link for an hour, and still learn exactly how the job ended.
- On start-up the scheduler **reconciles**: every task it believed running is checked. A
  process group that vanished without a status file is `lost`; if the host booted after the
  run started, the cause is a restart and the task is queued again.
- An unreachable host is not a dead job. A failed SSH call skips that host's cycle.

On the local host a job gets the environment of the terminal that submitted it. On a remote
host it gets a plain one (home, user, a standard PATH, and a short list of variables such
as `HF_TOKEN` and `WANDB_API_KEY`), because the rest describes another machine. Commands
should activate their own environment.

## Who runs it: the gateway and `join`

The database holds everyone's commands and environments, so it is private to the
coordinator. Other users reach it through the gateway socket. The kernel tells the gateway
the caller's uid (`SO_PEERCRED`); a user cannot claim to be someone else. The gateway then
runs the normal CLI code as that user: they may change only their own tasks and read only
their own output.

To start a process as another user without sudo, `tsched join` adds one line to that
user's `~/.ssh/authorized_keys` on each host:

```
restrict,from="<coordinator>",command="python3 -m ml_task_scheduler.agent" ssh-ed25519 AAAA... tsched-coordinator
```

`restrict` and `command=` mean the key can do one thing: run the agent, which starts,
watches and stops that user's tsched jobs. No shell, no port forwarding, no pty.
`tsched leave` removes the line.

### Trust

This design moves trust into the coordinator account: whoever controls it can start
processes as every joined user. Run the coordinator as a dedicated service account that
your admins control, keep `<home>` on a local disk, and set `ssh_from`. If your site can
give the scheduler root or run Slurm, that is a stronger boundary; `tsched` is for sites
that cannot.

## Hung jobs

`observe.is_stalled`: no output for the stall limit, and the job's processes under 5% CPU
in the latest sample. For whole-GPU jobs the GPU must be idle too. For `--mem` jobs the GPU
is shared, so its utilisation says nothing about this job and only CPU counts: a process
that drives a GPU keeps a core busy, and one deadlocked on a lock does not.

A stalled job is reported once, with its last output, and again when output resumes. With
`--on-stall kill` it is stopped, and retried if it has retries left.

## Extension points

| Interface | File | Implement it to |
|---|---|---|
| `GpuReader` | `gpu.py` | read another vendor's GPUs, or a simulator |
| `ProcessManager` | `process.py` | start jobs some other way (containers, another transport) |
| `Repository` | `storage/base.py` | keep state somewhere other than SQLite |
| `ChannelNotifier` | `messaging/base.py` | post to another chat tool |
| `Clock` | `clock.py` | control time in tests |

`cli.Runtime` gathers all of them, so a test (or an embedding program) replaces the outside
world in one place. `tests/conftest.py` does exactly that.

## What it does not do

- No priorities, quotas or fair-share between users: the order is arrival, and people talk.
- No preemption. A running job is stopped only by its owner, its timeout or its stall rule.
- No CPU or RAM scheduling. Only GPUs are counted.
- One coordinator. It is not highly available; it is restartable.
