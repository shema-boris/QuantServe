import shlex
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from quantserve.gpu.server import run_http_process


def test_dry_run_builds_fp16_command(tmp_path: Path) -> None:
    logfile = tmp_path / "unused.log"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantserve.gpu.server",
            "--dry-run",
            "--model",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "--served-model-name",
            "quantserve",
            "--dtype",
            "half",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--max-model-len",
            "2048",
            "--revision",
            "989aa79",
            "--log-path",
            str(logfile),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert shlex.split(result.stdout) == [
        "vllm",
        "serve",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--served-model-name",
        "quantserve",
        "--dtype",
        "half",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
        "--max-model-len",
        "2048",
        "--disable-log-requests",
        "--revision",
        "989aa79",
        "--tokenizer-revision",
        "989aa79",
    ]
    assert not logfile.exists()


def test_reaps_http_process_after_scope(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with run_http_process(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        host="127.0.0.1",
        port=port,
        ready_url=f"http://127.0.0.1:{port}/",
        log_path=tmp_path / "server.log",
        timeout=5,
    ) as process:
        assert process.poll() is None
    assert process.poll() is not None


def test_startup_failure_reports_exit_and_log(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = tmp_path / "server.log"
    with (
        pytest.raises(RuntimeError, match=r"status 7.*server.log"),
        run_http_process(
            [sys.executable, "-c", "import sys; print('start failed'); sys.exit(7)"],
            host="127.0.0.1",
            port=port,
            ready_url=f"http://127.0.0.1:{port}/health",
            log_path=log_path,
            timeout=5,
        ),
    ):
        pytest.fail("The child should exit before readiness")
    assert "start failed" in log_path.read_text()
