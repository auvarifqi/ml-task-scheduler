"""Shared builders. Nothing here touches a real GPU, SSH or the network."""

import io
from typing import List

import pytest

from ml_task_scheduler.cli import Runtime, main
from ml_task_scheduler.config import make_config
from ml_task_scheduler.models import GpuRecord, GpuSnapshot, Task

GIB = 1024.0


def make_task(task_id: int, gpus: int = 1, mem_gib=None, submitted_at: float = 0.0,
              host: str = "node", **fields) -> Task:
    return Task(command="python train.py", num_gpus=gpus, cwd="/tmp", hostname=host,
                submitted_at=submitted_at, task_id=task_id,
                mem_mib=None if mem_gib is None else mem_gib * GIB, **fields)


def minute_records(gpu: int, now: float, minutes: int = 12, used_gib: float = 0.0,
                   util: float = 0.0, total_gib: float = 24.0, host: str = "node"
                   ) -> List[GpuRecord]:
    """One record per minute for the `minutes` before `now`, oldest first."""
    start = now - minutes * 60
    return [GpuRecord(host, gpu, f"GPU-{gpu}", start + i * 60, util, util,
                      used_gib * GIB, used_gib * GIB, total_gib * GIB)
            for i in range(minutes)]


class FakeGpuReader:
    def __init__(self, sizes_gib=(24.0, 80.0)):
        self._sizes = sizes_gib

    def read(self) -> List[GpuSnapshot]:
        return [GpuSnapshot(i, f"GPU-{i}", 0.0, 0.0, size * GIB)
                for i, size in enumerate(self._sizes)]

    def close(self) -> None:
        pass


@pytest.fixture
def config(tmp_path):
    return make_config(tmp_path, {})


@pytest.fixture
def tsched(tmp_path):
    """Run the CLI against a fresh state directory: `tsched("status")` -> (code, out, err)."""
    home = tmp_path / "state"
    posts = []

    def http(url, headers, body):
        posts.append((url, dict(headers), body))
        return 200, {"ok": True, "code": 0, "user": "queue-bot"}

    def run(*argv: str, config_file=None):
        out, err = io.StringIO(), io.StringIO()
        rt = Runtime(environ={}, getcwd=lambda: str(tmp_path), out=out, err=err,
                     gpu_reader=lambda config, host: FakeGpuReader(), http=http,
                     terminal_width=lambda: 200, install_signal_handlers=False,
                     is_interactive=lambda: False)
        prefix = ["--home", str(home)]
        if config_file is not None:
            prefix += ["--config", str(config_file)]
        code = main([*prefix, *argv], rt)
        return code, out.getvalue(), err.getvalue()

    run.posts = posts
    run.home = home
    return run
