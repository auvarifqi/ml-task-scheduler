---
name: tsched
description: Train, fine-tune, evaluate or run inference on the team's shared GPU machines through the tsched queue. Use whenever a job needs a GPU, when the user asks to train or launch a run, asks which GPUs are free, or wants to check, follow or cancel a queued job. Never start GPU jobs by hand on these machines.
---

# Training on the team GPUs with tsched

The team's GPU machines share one queue. The coordinator runs on one of them; jobs run as
the person who submitted them.

<!-- EDIT FOR YOUR CLUSTER: list your machines. `tsched admin check` prints the GPUs of each. -->
| Host name | Machine | GPUs |
|---|---|---|
| `gpu-a` | `<address>` (coordinator) | `<e.g. 4× 80G>` |
| `gpu-b` | `<address>` | `<e.g. 2× 24G>` |
<!-- END EDIT -->

If the table above is not filled in, run `tsched free` and `tsched gpus`: they show every
host, its GPUs and their sizes.

**Rule: never start a GPU job by hand** (`python train.py &`, `nohup`, `screen`, a
hand-picked `CUDA_VISIBLE_DEVICES`). Always submit it with `tsched`. tsched picks GPUs that
really have room, sets `CUDA_VISIBLE_DEVICES`, keeps jobs from landing on each other, and
posts start and finish messages to the team channel.

Short CPU-only checks (imports, data loading on a few samples, `--help`) are fine to run
directly.

## Access

tsched runs on the **coordinator machine**: the queue and the `tsched` command live there.

- **On the coordinator machine:** run `tsched whoami`.
  - It lists hosts as `joined`: go on.
  - `tsched: command not found`: run `<install-dir>/tsched join` once (ask the user first;
    it adds a restricted key to their `~/.ssh/authorized_keys`), then use `tsched`.
  - "has not joined": the same `join`.
- **On another machine:** run `ssh <user>@<coordinator> '~/.local/bin/tsched ...'`, or ask
  the user to submit from the coordinator machine.
- **Shared accounts:** add `--owner <person>` to every submit.
- Jobs run as the account that submitted them, in its own files. You see and change only
  your own jobs' output and settings.

## Workflow for a training run

Follow these steps in order. Tell the user what you chose at each decision.

### 1. Prepare the run so it is safe to queue
- **Code, data and the environment must exist on the machine that runs the job.** Check
  with `ls`. A path on storage shared by all machines lets the job run on any of them.
- **Outputs and checkpoints** must go to a path that is writable on that machine. When an
  output path is writable on only one machine, tsched sends the job there.
<!-- EDIT FOR YOUR CLUSTER: name your shared and local storage paths here. -->
- **Make the command non-interactive:** no prompts, no `input()`, no notebook. Everything
  goes in arguments or a config file.
- **Save checkpoints** to a path on that machine, regularly (e.g. every N steps or 30 min).
  Make the script **resume from the latest checkpoint** when one exists, so a retry or
  requeue continues where the run stopped.
- **Log metrics** to a file or W&B. With `report_to=wandb`, the job gets `WANDB_*` from the
  environment.
- **Smoke test** before a long run: submit the same command with a tiny setting (e.g.
  `--max_steps 20`, `--timeout 20m`) and check the log. A failed 8-hour run costs everyone.

### 2. Size the job
- **`--gpus N`:** number of GPUs. For multi-GPU, the command itself starts the workers
  (`torchrun --nproc_per_node N`, `accelerate launch --num_processes N`, `deepspeed`).
- **`--mem SIZE`:** peak GPU memory **per GPU**. Estimate it with
  [memory.md](memory.md), then add 10–20%. If a previous run exists, use its measured peak
  (`tsched status ID` shows GPU memory, or `torch.cuda.max_memory_allocated()`).
- **Leave `--mem` off** only when the job needs whole idle GPUs (big multi-GPU training that
  uses nearly all memory and compute). Such a job waits until GPUs are fully idle.
- **`--timeout`:** about 1.5× the expected time, so a hung run frees the GPUs.
- **Hangs:** tsched alerts the team channel when a job writes no output for 30 minutes while its
  processes sit idle (e.g. a deadlocked DataLoader worker). For long or overnight runs add
  `--stall 40m --on-stall kill --retries 1`: the hung run is stopped and started again (it must
  resume from its last checkpoint). Pick `--stall` longer than the longest quiet stretch
  (eval, checkpoint save), and log at least that often. `--stall 0` turns it off.

### 3. Choose the host
- **Set up on every machine:** leave `--host` off. tsched takes the first machine where the
  job fits and `--cwd` exists.
- **Code or data on only one machine:** `--host` that machine.
- **You joined only some machines** (see `tsched whoami`): your jobs run there.
- **More memory per GPU, or more GPUs, than a machine has:** tsched skips that machine by
  itself. Name a host only when you have a reason.
- **Small jobs:** prefer the machine with the smallest GPUs that fit, so the big ones stay
  available for big jobs.
<!-- EDIT FOR YOUR CLUSTER: add your own rules, e.g. "over 24G per GPU: --host gpu-a". -->

### 4. Check what is free (optional)
```bash
tsched free --mem 40G      # GPUs that would take a 40G-per-GPU job now, per machine
```
If nothing is free, submit anyway: the job waits in line and starts by itself.

### 5. Submit
```bash
tsched submit --gpus 2 --mem 60G --timeout 12h \
  --cwd ~/projects/asr --log ~/projects/asr/logs/run-lr3e-4.log -- \
  'source ~/envs/asr/bin/activate && torchrun --nproc_per_node 2 train.py --config cfg.yaml --lr 3e-4'
```
- Everything after `--` is the command, run with `bash -c` in `--cwd`. Quote it when it has
  `&&`, `|`, `>` or `source`.
- **Jobs on a machine other than the coordinator get a plain environment** (HOME, USER,
  PATH starting with `~/.local/bin`, HF and WANDB variables), because they are submitted
  from another machine. **Always activate the environment inside the command**
  (`source .../bin/activate && ...`, an absolute interpreter path, or `uv run ...`).
- On the coordinator machine, the job also gets the environment of the terminal you submit
  from. Still activate inside the command, so it works on any machine.
- `--log PATH` puts stdout and stderr in one file on the machine that runs the job. Without
  it, output goes to `~/.tsched/logs/ID/`.
- More options:
  - `--retries 1`: rerun after a crash or a hang stopped by `--on-stall kill` (needs resume
    from checkpoint).
  - `--serial sweep1`: jobs in that group run one after another.
  - `--owner NAME`: credit a teammate.
- `submit` prints the job number. **Tell the user the job number, host, GPUs, `--mem` and
  log path.**

### 6. Watch it
```bash
tsched status                 # the queue: pending #N = place in line on that host
tsched status 12              # job 12: host, GPUs, processes, GPU memory, last output lines
tsched status 12 -f           # follow the output until it ends; exit code = the job's
tsched status 12 --log        # all of stdout
tsched status --json          # machine-readable list
```
- **Right after it starts:** check the first output lines for errors (paths, imports, CUDA
  OOM) and fix them quickly.
- **`CUDA out of memory`:** cancel, then resubmit with a higher `--mem` or a smaller batch
  size.
- **`stalled?` in status:** no output for the stall limit (30 minutes, or `--stall`) at idle
  CPU (and GPU, for whole-GPU jobs), and an alert went out. Look at the log; if it is
  hung, cancel it, or set `tsched update ID --on-stall kill` so tsched stops it next time.
  `--stall` and `--on-stall` can be changed while the job runs.

### 7. Finish
- When it ends, report the result (`tsched status 12`: exit code, runtime), the final metrics
  from the log, and where the checkpoints are.
- If it failed, read the end of the log (`tsched status 12 -n 50`), fix the cause, and
  resubmit (`tsched resubmit 12` reruns the same command).

## Sweeps and several runs

- Submit one job per configuration. They start as GPUs free up. Don't wrap a sweep into one
  long job that holds GPUs between runs.
- Use `--serial NAME` when runs must not overlap (e.g. they write the same output dir).
- `tsched update ID --first --by $USER` moves one of your waiting jobs ahead of your others.

## Changing or stopping

```bash
tsched update 12 --mem 40G --timeout 8h     # change a waiting job
tsched update 12 --stall 40m --on-stall kill  # stop it if it hangs (also while running)
tsched cancel 12 --by $USER                 # stop it: SIGTERM, then SIGKILL after 30 s
```
Only cancel other people's jobs when they're marked cancellable and you have told them.

## Etiquette

- Ask for what you need. If `--mem` is too high, your job waits longer. If it's too low, the
  job can run out of memory when others share the GPU.
- Don't leave processes holding GPU memory while idle (notebooks, dead servers).
- Always set `--timeout`.
- Clean up big checkpoints you no longer need.
