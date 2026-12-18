# Training on the team GPUs: guide for the team

> **This is a template.** Replace every `<placeholder>`, delete what does not apply, and put
> it where your team reads things.

## TL;DR

- One GPU queue, **tsched**, covers all our machines: `<list them, e.g. gpu-a (4× 80G),
  gpu-b (2× 24G)>`.
- Log in to **`<coordinator machine>`** and run `<install-dir>/tsched join` once. After
  that, `tsched submit ...` queues your jobs, and **they run as you**, under your own
  account, with your own files.
- Don't start GPU jobs by hand. Submit them, or let your coding agent do it with the
  **tsched skill**: *"Train X on the team GPUs with tsched."*
- `<channel>` gets a message when each job starts and ends.

## Get access (2 minutes, once)

1. Log in to `<coordinator machine>` with your own account.
2. Run:
   ```bash
   <install-dir>/tsched join
   ```
   - It adds one restricted line to your `~/.ssh/authorized_keys`. That line lets tsched
     start, watch and stop **your** tsched jobs, and nothing else: no shell, no port
     forwarding.
   - If you have accounts on the other machines, it adds the same line there through your
     own SSH login. It may ask for your password once; tsched never sees it.
   - It puts the `tsched` command in `~/.local/bin`.
3. Check: `tsched whoami` lists the machines where tsched can run your jobs.

To undo it: `tsched leave`.

### Who can use what
- You can run jobs on every machine where you have an account and have joined.
  `--host any` picks among those.
- **Shared accounts:** jobs run as that account. Add `--owner yourname` so everyone can see
  whose job it is.

## Where to put things

`<Describe your storage. For example:>`

- **Code and data:** `<shared path>` is the same on every machine, so a job can run on any
  of them.
- **Outputs and checkpoints:** `<which disks are writable from which machine>`.
- If a job's `--log` or working directory can only be written on one machine, tsched sends
  the job there.

## Set up your agent

### Claude Code
Link the skill once:

```bash
mkdir -p ~/.claude/skills
ln -s <install-dir>/skills/tsched ~/.claude/skills/tsched
```

Then ask: *"Fine-tune `<model>` on `<dataset>`, 1 GPU, about 6 hours, with tsched."*

### Codex and other agents
Link the same folder into `~/.agents/skills/tsched`, or paste `SKILL.md` into your project's
`AGENTS.md`.

### What the agent will do
1. Check the code, data and environment.
2. Estimate the GPU memory (`--mem`), pick the machine, and run a short smoke test.
3. Submit, and tell you the job number, machine and log path.
4. Watch the start and report the result.

## Doing it yourself

```bash
tsched free --mem 40G                                   # where would a 40G job start now?
tsched submit --gpus 1 --mem 40G --timeout 8h --cwd ~/proj \
  --log ~/logs/run1.log -- 'source ~/envs/x/bin/activate && python train.py'
tsched status                                           # the queue
tsched status 12 -f                                     # follow your job's output
tsched cancel 12 --by $USER
```

`tsched -h` and `tsched submit -h` list every option.

### Memory rule
- `--mem 40G` means the GPU must have had 40G + `<headroom, default 4G>` free for the last
  `<window, default 10>` minutes.
- Without `--mem`, the job waits for fully idle GPUs.
- Each GPU runs at most one tsched job, but it may share with other people's processes.

### Privacy
- Everyone sees the queue: who, what command, which GPUs.
- Only you see your jobs' output, processes and environment, which may contain tokens.
- Only you can change your jobs. Anyone can cancel a job marked cancellable, which is the
  default; submit with `--no-cancellable` to prevent that.

## Trust

`tsched join` lets the tsched coordinator account (`<account>` on `<coordinator machine>`)
start processes as you, through the restricted key. That is how your jobs run as you
without sudo. `tsched leave` removes it at any time.

## Team etiquette

- Ask for the memory you need, no more and no less.
- Always set `--timeout`.
- For long runs, also set `--stall 40m --on-stall kill --retries 1`: a run that hangs (no
  output, idle processes) is stopped and started again instead of holding GPUs all night.
  Without it, tsched only posts an alert after 30 quiet minutes.
- Don't leave notebooks or servers holding GPU memory while idle.
- Save checkpoints often, and make your script resume from the last one.
