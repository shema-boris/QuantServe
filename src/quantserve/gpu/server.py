"""Launch a vLLM server, wait for readiness, and manage its process lifetime."""

import argparse
import os
import shlex
import signal
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from ipaddress import IPv4Address
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError


class ServerConfig(BaseModel):
    model: str = Field(pattern=r"^\S+$")
    served_model_name: str = Field(pattern=r"^\S+$")
    dtype: Literal["half", "bfloat16", "float32", "auto"] = "half"
    host: IPv4Address = IPv4Address("127.0.0.1")
    port: int = Field(default=8001, ge=1, le=65535)
    max_model_len: int = Field(default=2048, gt=0)
    startup_timeout: float = Field(default=600, gt=0, allow_inf_nan=False)
    log_path: Path = Path("logs/vllm.log")
    revision: str | None = Field(default=None, pattern=r"^\S+$")

    @property
    def url(self) -> str:
        probe_host = "127.0.0.1" if self.host.is_unspecified else str(self.host)
        return f"http://{probe_host}:{self.port}"


def build_command(config: ServerConfig) -> list[str]:
    command = [
        "vllm",
        "serve",
        config.model,
        "--served-model-name",
        config.served_model_name,
        "--dtype",
        config.dtype,
        "--host",
        str(config.host),
        "--port",
        str(config.port),
        "--max-model-len",
        str(config.max_model_len),
        "--disable-log-requests",
    ]
    if config.revision:
        command.extend(
            ["--revision", config.revision, "--tokenizer-revision", config.revision]
        )
    return command


def wait_ready(
    process: subprocess.Popen[bytes], url: str, timeout: float, log_path: Path
) -> None:
    deadline = monotonic() + timeout
    with httpx.Client(trust_env=False) as client:
        while True:
            if (status := process.poll()) is not None:
                raise RuntimeError(
                    f"Server exited with status {status}. See {log_path}"
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"Server did not become ready at {url}. See {log_path}"
                )
            try:
                ready = client.get(url, timeout=min(remaining, 1)).status_code == 200
            except httpx.RequestError:
                ready = False
            if ready and process.poll() is None:
                return
            sleep(min(0.5, max(0, deadline - monotonic())))


@contextmanager
def run_http_process(
    command: list[str],
    *,
    host: str,
    port: int,
    ready_url: str,
    timeout: float,
    log_path: Path,
    env: dict[str, str] | None = None,
) -> Iterator[subprocess.Popen[bytes]]:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            wait_ready(process, ready_url, timeout, log_path)
            yield process
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@contextmanager
def run_server(config: ServerConfig) -> Iterator[subprocess.Popen[bytes]]:
    with run_http_process(
        build_command(config),
        host=str(config.host),
        port=config.port,
        ready_url=f"{config.url}/health",
        timeout=config.startup_timeout,
        log_path=config.log_path,
    ) as process:
        yield process


def install_signal_handler() -> None:
    def terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name", default="quantserve")
    parser.add_argument("--dtype", default="half")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--log-path", type=Path, default=Path("logs/vllm.log"))
    parser.add_argument("--revision")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dry_run = args.dry_run
    del args.dry_run
    try:
        config = ServerConfig.model_validate(vars(args))
    except ValidationError as error:
        parser.error(str(error))

    if dry_run:
        print(shlex.join(build_command(config)))
        return 0

    install_signal_handler()
    try:
        with run_server(config) as process:
            print(f"vLLM ready at {config.url}. Logs: {config.log_path}", flush=True)
            raise RuntimeError(
                f"vLLM exited with status {process.wait()}. See {config.log_path}"
            )
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
