# Changelog

## 0.1.0

First public version.

- The Python package is `ml_task_scheduler`; the command is `tsched`.
- Machines come from `config.json` and GPUs from the driver; nothing in the code names a
  host or a GPU model.
- Messaging providers: Slack and Lark / Feishu, behind `ChannelNotifier`. Settings are
  `notify_provider`, `notify_env_file`, `notify_channel`, `notify_events`, `notify_users`.
  The earlier `slack_*` names are still read.
- `scripts/deploy.sh` copies the code to every host in a config.
- `TSCHED_PYTHON` chooses the interpreter the `tsched` script runs.
- Tests for the queue rules, GPU availability, config, messaging and the CLI.
