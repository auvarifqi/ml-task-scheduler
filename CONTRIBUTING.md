# Contributing

Thanks for looking. The project is small on purpose; changes that keep it readable are the
ones most likely to be merged.

## Set up

```bash
python3 -m pip install -e '.[dev]'
pytest
ruff check .
```

The tests need no GPU, no SSH and no network. They run on Linux and macOS.

## Ground rules

- **Standard library only** in the package, apart from the NVIDIA bindings. The launcher
  and the agent start for every job, on machines you do not control.
- **Nothing site-specific in the code.** No host names, addresses, GPU models or channel
  names. Those belong in `config.json`, and examples use `gpu-a` / `gpu-b` and the
  documentation addresses `192.0.2.x`.
- **Decisions stay pure.** `policy.py`, `availability.py` and `observe.py` take data and
  return data. A change to a queue rule comes with a test in `tests/test_policy.py` that
  states the rule in its name.
- **The outside world goes through an interface**: `GpuReader`, `ProcessManager`,
  `Repository`, `ChannelNotifier`, `Clock`, all gathered in `cli.Runtime`. A test should
  never need to patch a module.
- **An unknown config key is an error.** When you add a setting, add it to
  `docs/configuration.md` too.
- Aim for lines of 100 characters (the linter allows 105). Docstrings say what a caller needs to know, not how the body
  works.

## Good first changes

- A messaging provider (Discord, Teams, Telegram, email): see `docs/messaging.md`.
- A `GpuReader` for another vendor.
- Tests for the scheduler loop with a fake `ProcessManager`.
- A `systemd --user` unit as an alternative to the cron watchdog.

## Reporting a problem

Include the output of `tsched admin status` and `tsched admin check`, the last lines of
`tsched admin log scheduler`, and `tsched status ID` for the job. Remove tokens and
addresses first.
