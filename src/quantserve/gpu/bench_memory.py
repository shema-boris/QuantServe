"""Sample whole-device NVIDIA memory over a benchmark client invocation."""

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread
from time import monotonic, sleep

SAMPLE_INTERVAL = 0.2
Sample = dict[str, float | int]


def gpu_query(fields: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip()


def memory_mib() -> int:
    return int(gpu_query("memory.used"))


@contextmanager
def sample_memory() -> Iterator[list[Sample]]:
    stop = Event()
    start = monotonic()
    samples = [{"elapsed_seconds": 0.0, "memory_mib": memory_mib()}]
    errors: list[Exception] = []

    def collect() -> None:
        while not stop.wait(SAMPLE_INTERVAL):
            try:
                used = memory_mib()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                errors.append(error)
                return
            samples.append({"elapsed_seconds": monotonic() - start, "memory_mib": used})

    worker = Thread(target=collect)
    worker.start()
    try:
        yield samples
    finally:
        stop.set()
        worker.join()
    if errors:
        raise RuntimeError(f"GPU memory sampling failed: {errors[0]}")


def wait_for_gpu_release(unloaded_mib: int, timeout: float = 60.0) -> None:
    deadline = monotonic() + timeout
    while memory_mib() > unloaded_mib + 128:
        if monotonic() >= deadline:
            raise RuntimeError(
                "GPU memory did not return near its pre-server value after shutdown"
            )
        sleep(1)
