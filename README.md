# ml-task-scheduler

**One GPU queue for all of your team's machines.** Submit a job, say how many GPUs and how
much GPU memory it needs, and `tsched` starts it on the first machine where it fits. If
nothing fits yet, the job waits its turn.

No root, no cluster manager, no containers. It is a small Python program that one account
runs on one machine and that reaches the others over SSH. It works the same for a single
workstation with one GPU and for a rack of mixed servers.

```bash
tsched free --mem 40G                                  # where would a 40G job start now?
tsched submit --gpus 1 --mem 40G -- python train.py    # queue it (any machine)
tsched status                                          # the queue
tsched status 12 -f                                    # follow job 12's output
tsched cancel 12 --by $USER
```

## Why

Shared GPU machines without a queue end the same way: people start jobs by hand, two jobs
land on one GPU and one dies of out-of-memory at 3 a.m., and a forgotten notebook holds
80G for a week. Slurm and Kubernetes solve this, but they need an administrator, root and a
rebuilt workflow. `tsched` is for the teams in between.

- **Any hardware.** Machines and GPUs come from one JSON file and from the NVIDIA driver.
  Nothing in the code knows a GPU model: a 24G card and an 80G card sit in the same queue.
- **Shares GPUs honestly.** A job that asks for `--mem 40G` may start on a GPU other people
  already use, when that much memory has stayed free for the last 10 minutes. A job without
  `--mem` waits for fully idle GPUs.
- **Jobs run as the person who submitted them**, with their files and permissions, without
  sudo: each user authorises one restricted SSH key (`tsched join`).
- **Fair order.** First come, first served, with backfill: small jobs may start ahead of a
  big one that does not fit yet, until it has waited too long. Then GPUs are held for it.
- **Notices hung jobs.** No output for 30 minutes while the processes sit idle is reported,
  and optionally stopped and retried.
- **Tells the team.** Start, finish, failure and stall messages go to Slack or Lark, and
  a new provider is one small file.
- **Made for coding agents.** [skills/tsched](skills/tsched/SKILL.md) teaches Claude Code,
  Codex and other agents to size, submit and watch jobs through the queue.
- **Small.** About 9,000 lines of Python, standard library only (plus the NVIDIA bindings),
  SQLite for state. You can read all of it.

## How it fits together

```mermaid
flowchart LR
    subgraph coord["Coordinator machine (one account)"]
        cli["tsched CLI"] --> gw["gateway<br/>Unix socket, verifies who you are"]
        gw --> db[("SQLite<br/>queue, runs, GPU history")]
        tel["telemetry daemon<br/>GPU use per minute"] --> db
        db <--> sch["scheduler daemon<br/>one loop per host"]
    end
    sch -- "start / watch / stop" --> la["launcher<br/>local GPUs"]
    sch -- "SSH as the job's owner" --> ag["agent + launcher<br/>remote host GPUs"]
    tel -- SSH --> ag
    sch --> msg["Slack / Lark"]
```

Every user's `tsched` talks to the gateway; the gateway knows who is asking from the socket
itself. Telemetry records each GPU once a minute. The scheduler reads that history, decides
what fits, and starts jobs through a tiny launcher that records exactly how each one ended.
[docs/DESIGN.md](docs/DESIGN.md) has the details.

## Requirements

- Linux machines with NVIDIA GPUs and a working driver (`nvidia-smi` runs).
- Python 3.9 or newer and the `nvidia-ml-py` package on each machine.
- One account (the *coordinator*) that can SSH to the other machines with a key.
- macOS and Windows are fine for reading the code and running the tests, not for running
  the queue.

## Quickstart

### One machine

```bash
git clone https://github.com/auvarifqi/ml-task-scheduler.git "$HOME/ml-task-scheduler"
cd "$HOME/ml-task-scheduler"
python3 -m venv .venv
.venv/bin/python -m pip install nvidia-ml-py
./tsched admin install          # puts `tsched` in ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"
tsched admin start              # telemetry, scheduler, gateway + a cron watchdog
tsched admin check              # lists the GPUs it found
tsched submit --gpus 1 --mem 1G -- nvidia-smi -L
tsched status
```

The wrapper automatically uses the local `.venv`. To follow the submitted job, run
`tsched status ID -f` with the ID printed by `tsched submit`.

With no config file, `tsched` schedules on the GPUs of the machine it runs on. A job needs
10 minutes of GPU history before it can start, so the first one waits that long.

### Several machines

1. Pick the coordinator: the machine where the queue lives, and a service account on it.
2. Describe your machines in `~/.tsched/config.json`. Start from an example:

   ```bash
   mkdir -p ~/.tsched/keys && chmod 700 ~/.tsched/keys
   cp examples/two-nodes.json ~/.tsched/config.json     # then edit names and addresses
   ssh-keygen -t ed25519 -N '' -f ~/.tsched/keys/tsched_ed25519
   ssh-copy-id -i ~/.tsched/keys/tsched_ed25519.pub tsched@<other-host>
   ```
3. Copy the code to every machine and start:

   ```bash
   scripts/deploy.sh             # tests, copies to each host's "pythonpath", restarts
   ```
4. Each teammate runs `<install-dir>/tsched join` once on the coordinator machine.

| Example | Cluster |
|---|---|
| [single-node.json](examples/single-node.json) | one machine, a few settings changed |
| [two-nodes.json](examples/two-nodes.json) | a big server and a smaller one, Slack |
| [mixed-cluster.json](examples/mixed-cluster.json) | four machines of different sizes, idle-process reports |
| [lark.json](examples/lark.json) | two machines, Lark / Feishu notifications |

Every setting is in [docs/configuration.md](docs/configuration.md).

## How it decides

### Where a job runs
- `--host NAME`: only on that machine.
- No `--host` (or `--host any`): the first machine, in config order, where you have joined,
  the job fits, its `--cwd` exists and its output path is writable. A job whose output goes
  to a disk that only one machine can write therefore runs on that machine.

### When a GPU counts as free
- **With `--mem 40G`:** the GPU has had at least 40G + headroom (4G by default) free for
  the whole window (10 minutes by default). Other people's processes may share the GPU,
  but only one tsched job uses each GPU.
- **Without `--mem`:** the GPU has been fully idle (under 5% utilisation and under 1G used)
  for the whole window.

### Order
First come, first served. A smaller job may start ahead of one that does not fit yet. After
that job has waited 2 hours, the GPUs it could use are held for it until it starts.
`--serial NAME` makes jobs of one group run one after another. `--now --gpu-ids 3` starts a
job on a GPU at once, whatever runs there, for things that must share (a model server).

### Hung jobs
A running job that writes no output for 30 minutes (`--stall TIME`, `0` for never) while
its processes sit under 5% CPU counts as stalled. The team channel gets an alert with the
last log lines, and another when output resumes. With `--on-stall kill` the job is stopped,
and with `--retries` it runs again. For overnight training:
`--stall 40m --on-stall kill --retries 1`.

## Make it yours

| To change | Edit |
|---|---|
| Machines, addresses, labels | `hosts` in `config.json` |
| Idle window, headroom, wait limit, stall limit | [docs/configuration.md](docs/configuration.md) |
| Where messages go | `notify_provider`: [docs/messaging.md](docs/messaging.md) |
| What your team reads | [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md), a template with `<placeholders>` |
| What agents know about your cluster | the marked blocks in [skills/tsched](skills/tsched/SKILL.md) |
| Queue rules | `ml_task_scheduler/policy.py`: pure functions, covered by tests |
| Storage backend | `ml_task_scheduler/storage/`: implement `Repository` |
| GPU vendor | `ml_task_scheduler/gpu.py`: implement `GpuReader` |

## Develop

```bash
python3 -m pip install -e '.[dev]'
pytest                  # no GPU, SSH or network needed
ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Limits, stated plainly

- NVIDIA GPUs only, for now (`GpuReader` is the seam for others).
- The coordinator is one machine. If it is down, running jobs continue and are settled when
  it returns, but nothing new starts.
- `tsched` does not stop people from starting jobs by hand. It sees their memory use and
  schedules around it; the rest is team agreement.
- The coordinator account can start processes as each joined user. Give it to a service
  account your admins control. [docs/DESIGN.md](docs/DESIGN.md#trust) explains the key.

## License

[MIT](LICENSE)
