"""Reading GPUs through NVML, and the key line that lets the coordinator run your tasks."""

from types import SimpleNamespace

import pytest

from ml_task_scheduler.gpu import MIB, NvmlGpuReader
from ml_task_scheduler.members import MARKER, authorized_line, has_line, with_line, without_tsched


class FakeNvml:
    """Two cards of different sizes; the second runs somebody's process."""

    NVMLError = RuntimeError
    SIZES = (24 * 1024 * MIB, 80 * 1024 * MIB)

    def __init__(self):
        self.shut = False

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        self.shut = True

    def nvmlDeviceGetCount(self):
        return len(self.SIZES)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle):
        return SimpleNamespace(total=self.SIZES[handle], used=handle * 1024 * MIB)

    def nvmlDeviceGetUUID(self, handle):
        return f"GPU-{handle}".encode()

    def nvmlDeviceGetUtilizationRates(self, handle):
        return SimpleNamespace(gpu=50 * handle)

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [SimpleNamespace(pid=42, usedGpuMemory=512 * MIB)] if handle else []

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle):
        raise self.NVMLError("not supported")


def test_reader_reports_whatever_cards_the_host_has():
    nvml = FakeNvml()
    reader = NvmlGpuReader(nvml, user_of=lambda pid: "dana")
    small, big = reader.read()
    assert (small.index, small.uuid, small.mem_total_mib) == (0, "GPU-0", 24 * 1024)
    assert (big.mem_total_mib, big.mem_used_mib, big.util) == (80 * 1024, 1024, 50.0)
    assert small.processes == ()
    (proc,) = big.processes
    assert (proc.pid, proc.user, proc.used_mem_mib) == (42, "dana", 512)
    reader.close()
    assert nvml.shut


KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIexample coordinator@host"


def test_join_line_can_only_run_the_agent():
    line = authorized_line(KEY, "/usr/bin/python3", "/opt/tsched", ["192.0.2.10"])
    assert line.startswith('restrict,from="192.0.2.10",command="PYTHONPATH=/opt/tsched ')
    assert "-m ml_task_scheduler.agent" in line
    assert line.endswith(MARKER)


def test_join_and_leave_touch_only_the_tsched_line():
    theirs = "ssh-rsa AAAA mine\n"
    line = authorized_line(KEY, "python3", None)
    joined = with_line(with_line(theirs, line), line)
    assert joined.count(MARKER) == 1 and has_line(joined)
    assert without_tsched(joined) == theirs


def test_not_a_public_key():
    with pytest.raises(ValueError, match="not an SSH public key"):
        authorized_line("hello", "python3", None)
