import contextlib
import fcntl
import logging
import signal
import threading
from pathlib import Path
from typing import Callable, Iterator, Optional

log = logging.getLogger(__name__)


def run_loop(
    step: Callable[[], None],
    interval: float,
    stop: threading.Event,
    max_iterations: Optional[int] = None,
) -> int:
    """Call `step` every `interval` seconds until `stop` is set. A failing step is logged
    and the loop keeps going. Returns the number of iterations run."""
    count = 0
    while not stop.is_set():
        try:
            step()
        except Exception:
            log.exception("iteration failed")
        count += 1
        if max_iterations is not None and count >= max_iterations:
            break
        stop.wait(interval)
    return count


def install_stop_handlers(stop: threading.Event) -> None:
    def handler(signum: int, frame: object) -> None:
        log.info("received %s, stopping", signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


class AlreadyRunning(RuntimeError):
    pass


@contextlib.contextmanager
def single_instance(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `lock_path` while the daemon runs.

    Two schedulers on one home would each keep their own in-memory kill / timeout state
    and race on reaping. The lock is released by the kernel if the process dies, and is
    not inherited by launched tasks (Python fds are non-inheritable).
    """
    with open(lock_path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AlreadyRunning(f"another instance holds {lock_path}") from None
        yield
