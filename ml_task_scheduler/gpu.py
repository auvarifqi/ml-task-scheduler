"""Reading instantaneous GPU state. Process owners are Unix accounts (owner.process_owner)."""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from ml_task_scheduler.models import GpuProcess, GpuSnapshot
from ml_task_scheduler.owner import process_owner

MIB = 1024 * 1024


class GpuReader(ABC):
    @abstractmethod
    def read(self) -> List[GpuSnapshot]: ...

    def close(self) -> None:
        pass


class NvmlGpuReader(GpuReader):
    """GpuReader backed by NVML. `nvml` is injectable (defaults to the pynvml module)."""

    def __init__(
        self,
        nvml: Any = None,
        user_of: Callable[[int], Optional[str]] = process_owner,
    ):
        if nvml is None:  # pragma: no cover - needs a real driver
            import pynvml as nvml
        self._nvml = nvml
        self._user_of = user_of
        self._nvml.nvmlInit()

    def read(self) -> List[GpuSnapshot]:
        nvml = self._nvml
        snapshots = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            snapshots.append(
                GpuSnapshot(
                    index=index,
                    uuid=_text(nvml.nvmlDeviceGetUUID(handle)),
                    util=float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu),
                    mem_used_mib=mem.used / MIB,
                    mem_total_mib=mem.total / MIB,
                    processes=tuple(self._processes(handle)),
                )
            )
        return snapshots

    def _processes(self, handle: Any) -> List[GpuProcess]:
        nvml = self._nvml
        used: Dict[int, float] = {}
        for getter in (
            nvml.nvmlDeviceGetComputeRunningProcesses,
            nvml.nvmlDeviceGetGraphicsRunningProcesses,
        ):
            try:
                procs = getter(handle)
            except nvml.NVMLError:
                continue
            for p in procs:
                mem = (p.usedGpuMemory or 0) / MIB
                used[p.pid] = max(used.get(p.pid, 0.0), mem)
        return [GpuProcess(pid, self._user_of(pid), mem) for pid, mem in sorted(used.items())]

    def close(self) -> None:
        self._nvml.nvmlShutdown()


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
