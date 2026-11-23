"""Run resumable paired vLLM benchmarks on one Colab GPU."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantserve.gpu.baseline import MODEL, runtime_metadata, write_json
from quantserve.gpu.bench_memory import (
    SAMPLE_INTERVAL,
    gpu_query,
    memory_mib,
    sample_memory,
    wait_for_gpu_release,
)
from quantserve.gpu.server import (
    ServerConfig,
    build_command,
    install_signal_handler,
    run_http_process,
)

Variant = Literal["fp16", "gptq"]
Mode = Literal["smoke", "full", "sweep"]
ALIAS = "quantserve"
# The grouped-help fix leaves the original measurement settings unchanged.
LEGACY_HELP_COMMIT = "1ef756c080336280392a7326600533b20195ac4a"
METRIC_FIELDS = (
    "duration",
    "request_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "mean_tpot_ms",
    "p50_e2el_ms",
    "p95_e2el_ms",
    "p95_client_queue_time_ms",
)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=1)


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_revision: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    profiles: list[Profile] = Field(min_length=1)
    concurrency: list[int] = Field(min_length=1)
    repetitions: int = Field(ge=3)
    smoke_requests: int = Field(ge=100)
    full_requests: int = Field(ge=200)
    warmup_requests: int = Field(gt=0)
    seed: int = Field(ge=0, le=2**31 - 1)
    request_rates: list[float]

    @model_validator(mode="after")
    def validate_workloads(self) -> "Matrix":
        profiles = [(p.input_tokens, p.output_tokens) for p in self.profiles]
        if len(set(profiles)) != len(profiles) or any(sum(p) >= 2048 for p in profiles):
            raise ValueError(
                "Profiles must be unique and fit within the 2048-token context"
            )
        if (
            sorted(set(self.concurrency)) != self.concurrency
            or min(self.concurrency) < 1
        ):
            raise ValueError(
                "Concurrency levels must be unique, positive, and ascending"
            )
        if sorted(set(self.request_rates)) != self.request_rates or any(
            not math.isfinite(rate) or rate <= 0 for rate in self.request_rates
        ):
            raise ValueError(
                "Request rates must be positive, finite, unique, and ascending"
            )
        return self


@dataclass(frozen=True)
class Workload:
    variant: Variant
    input_tokens: int
    output_tokens: int
    concurrency: int
    rate: str
    repeat: int
    requests: int
    seed: int

    def repetitions_dir(self, root: Path) -> Path:
        return (
            root
            / self.variant
            / f"in{self.input_tokens}_out{self.output_tokens}"
            / f"c{self.concurrency}_rps{self.rate}"
        )


def expand(matrix: Matrix, mode: Mode) -> list[Workload]:
    profiles = matrix.profiles
    concurrency = matrix.concurrency
    repetitions = matrix.repetitions
    rates = ["inf"]
    requests = matrix.full_requests
    if mode == "smoke":
        profiles = profiles[:1]
        concurrency = concurrency[:1]
        repetitions = 1
        requests = matrix.smoke_requests
    if mode == "sweep":
        profiles = [profiles[len(profiles) // 2]]
        concurrency = [concurrency[len(concurrency) // 2]]
        rates = [str(rate) for rate in matrix.request_rates]
        if not rates:
            raise ValueError(
                "The rate sweep needs at least one configured request rate"
            )

    variants: tuple[Variant, ...] = ("fp16", "gptq")
    return [
        Workload(
            variant,
            p.input_tokens,
            p.output_tokens,
            c,
            rate,
            repeat,
            requests,
            (matrix.seed + repeat - 1) % 2**32,
        )
        for variant in variants
        for p in profiles
        for c in concurrency
        for rate in rates
        for repeat in range(1, repetitions + 1)
    ]


def new_attempt(root: Path, work: Workload) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run = (
        work.repetitions_dir(root)
        / f"repeat{work.repeat:02}_{stamp}_{uuid4().hex[:10]}"
    )
    run.mkdir(parents=True)
    return run


def parse_benchmark(
    path: Path, expected_requests: int
) -> dict[str, int | float | bool]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Unexpected benchmark JSON at {path}")
    completed = raw.get("completed")
    failed = raw.get("failed")
    if (
        type(completed) is not int
        or type(failed) is not int
        or completed <= 0
        or failed < 0
        or completed + failed != expected_requests
    ):
        raise ValueError(
            f"Unexpected request counts for {expected_requests} requests in {path}"
        )
    summary: dict[str, int | float | bool] = {"completed": completed, "failed": failed}
    for key in METRIC_FIELDS + ("total_input_tokens", "total_output_tokens"):
        value = raw.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or invalid {key} in {path}")
        summary[key] = value
    summary["client_queue_observed"] = summary["p95_client_queue_time_ms"] > 0
    return summary


def completed_attempt(root: Path, work: Workload) -> bool:
    for path in work.repetitions_dir(root).glob(
        f"repeat{work.repeat:02}_*/metadata.json"
    ):
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
            if evidence.get("status") == "completed" and evidence.get(
                "workload"
            ) == asdict(work):
                parse_benchmark(path.with_name("benchmark.json"), work.requests)
                if path.with_name("memory.json").is_file():
                    return True
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return False


def benchmark_command(
    work: Workload,
    server: ServerConfig,
    tokenizer: Path,
    folder: Path,
    *,
    warmups: int = 0,
) -> list[str]:
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        server.url,
        "--endpoint",
        "/v1/completions",
        "--model",
        MODEL,
        "--served-model-name",
        ALIAS,
        "--tokenizer",
        str(tokenizer),
        "--dataset-name",
        "random",
        "--random-input-len",
        str(work.input_tokens),
        "--random-output-len",
        str(work.output_tokens),
        "--random-range-ratio",
        "0",
        "--random-prefix-len",
        "0",
        "--num-prompts",
        str(warmups or work.requests),
        "--seed",
        str(work.seed ^ 2**31 if warmups else work.seed),
        "--max-concurrency",
        str(work.concurrency),
        "--request-rate",
        "inf" if warmups else work.rate,
        "--ignore-eos",
        "--temperature",
        "0",
        "--disable-tqdm",
        "--percentile-metrics",
        "ttft,tpot,e2el,client_queue_time,e2el_including_client_queue",
        "--metric-percentiles",
        "50,95",
        "--save-result",
        "--result-dir",
        str(folder),
        "--result-filename",
        "warmup.json" if warmups else "benchmark.json",
    ]


def check_cli(command: list[str], prefix: list[str], help_path: Path) -> None:
    result = subprocess.run(
        [*prefix, "--help"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    help_text = result.stdout
    options = set(re.findall(r"--[\w-]+", help_text))
    needed = {arg for arg in command if arg.startswith("--")}
    if not needed <= options:
        result = subprocess.run(
            [*prefix, "--help=all"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        help_text = result.stdout
        options = set(re.findall(r"--[\w-]+", help_text))
    help_path.write_text(help_text, encoding="utf-8")
    if missing := needed - options:
        raise ValueError(
            f"Installed {' '.join(prefix)} lacks flags: {', '.join(sorted(missing))}"
        )


def server_command(server: ServerConfig, tokenizer: Path) -> list[str]:
    return [
        *build_command(server),
        "--tokenizer",
        str(tokenizer),
        "--generation-config",
        "vllm",
        "--disable-prefix-caching",
    ]


def run_client(command: list[str], log: Path) -> None:
    with log.open("xb") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            if (status := process.wait()) != 0:
                raise RuntimeError(
                    f"Benchmark client exited with status {status}. See {log}"
                )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def run_attempt(
    root: Path,
    work: Workload,
    server: ServerConfig,
    tokenizer: Path,
    warmups: int,
    runtime: dict[str, object],
    server_args: list[str],
) -> None:
    folder = new_attempt(root, work)
    print(f"Running {folder}", flush=True)
    warmup_command = benchmark_command(work, server, tokenizer, folder, warmups=warmups)
    command = benchmark_command(work, server, tokenizer, folder)
    metadata = {
        "workload": asdict(work),
        "runtime": runtime,
        "server_command": server_args,
        "server_log": str(server.log_path),
        "warmup_command": warmup_command,
        "benchmark_command": command,
    }
    write_json(folder / "attempt.json", metadata)
    run_client(warmup_command, folder / "warmup.log")
    warmup_metrics = parse_benchmark(folder / "warmup.json", warmups)
    if warmup_metrics["failed"]:
        raise ValueError(f"Warmup had failed requests. See {folder / 'warmup.log'}")
    idle = memory_mib()
    with sample_memory() as samples:
        run_client(command, folder / "benchmark.log")
    write_json(
        folder / "memory.json",
        {"samples": samples, "interval_seconds": SAMPLE_INTERVAL},
    )
    metrics = parse_benchmark(folder / "benchmark.json", work.requests)
    write_json(
        folder / "metadata.json",
        {
            **metadata,
            "status": "completed",
            "metrics": metrics,
            "idle_loaded_mib": idle,
            "sampled_peak_mib": max(sample["memory_mib"] for sample in samples),
            "memory_window": "Client invocation after warmup, including the vLLM CLI preflight",
            "output_budget_met": metrics["total_output_tokens"]
            == work.output_tokens * metrics["completed"],
        },
    )


def checkpoint_digest(checkpoint: Path, revision: str) -> str:
    manifest = json.loads(
        (checkpoint / "quantization.json").read_text(encoding="utf-8")
    )
    if manifest["config"]["model_revision"] != revision:
        raise ValueError(
            "GPTQ checkpoint revision does not match the benchmark base revision"
        )
    smoke = json.loads(
        (checkpoint.parent / "vllm-smoke.json").read_text(encoding="utf-8")
    )
    if (
        smoke["status"] != "passed"
        or Path(smoke["checkpoint_path"]).resolve() != checkpoint
    ):
        raise ValueError("The GPTQ checkpoint must have passed the Step 05 smoke test")
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights:
        raise ValueError("GPTQ checkpoint has no safetensors")
    digest = hashlib.sha256()
    for path in [checkpoint / "config.json", *weights]:
        with path.open("rb") as file:
            digest.update(path.name.encode())
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def prepare_campaign(root: Path, identity: dict[str, object], resume: bool) -> None:
    manifest = root / "campaign.json"
    if resume:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        runtime = identity.get("runtime")
        if (
            isinstance(runtime, dict)
            and saved.get("runtime", {}).get("code_commit") == LEGACY_HELP_COMMIT
        ):
            identity = {
                **identity,
                "runtime": {**runtime, "code_commit": LEGACY_HELP_COMMIT},
            }
        if saved != identity:
            raise ValueError(
                "Campaign settings, weights, code, or runtime differ from the existing run"
            )
    else:
        root.mkdir(parents=True)
        write_json(manifest, identity)


def run_campaign(
    matrix: Matrix, mode: Mode, output: Path, checkpoint: Path, resume: bool
) -> None:
    from transformers import AutoTokenizer

    workloads = expand(matrix, mode)
    fp16 = ServerConfig(
        model=MODEL, served_model_name=ALIAS, revision=matrix.model_revision
    )
    runtime = runtime_metadata(fp16)
    gpu_name = gpu_query("name")
    gpu = "t4" if re.search(r"\bT4\b", gpu_name) else "a100"
    root = output / gpu / mode
    identity = {
        "matrix": matrix.model_dump(),
        "mode": mode,
        "runtime": runtime,
        "checkpoint_sha256": checkpoint_digest(checkpoint, matrix.model_revision),
    }
    prepare_campaign(root, identity, resume)
    pending = [work for work in workloads if not completed_attempt(root, work)]
    if not pending:
        print(f"All {len(workloads)} workloads already recorded in {root}")
        return

    invocation = root / f"session-{uuid4().hex}"
    invocation.mkdir()
    metadata = {**runtime, "gpu_uuid": gpu_query("uuid")}
    unloaded_mib = memory_mib()
    if unloaded_mib > 512:
        raise RuntimeError(
            f"GPU already uses {unloaded_mib} MiB. Stop other GPU jobs first."
        )
    with TemporaryDirectory(prefix="quantserve-tokenizer-") as directory:
        tokenizer = Path(directory)
        AutoTokenizer.from_pretrained(
            MODEL, revision=matrix.model_revision
        ).save_pretrained(tokenizer)
        check_cli(
            server_command(fp16, tokenizer),
            ["vllm", "serve"],
            invocation / "serve-help.txt",
        )
        check_cli(
            benchmark_command(pending[0], fp16, tokenizer, root),
            ["vllm", "bench", "serve"],
            invocation / "bench-help.txt",
        )
        for variant in ("fp16", "gptq"):
            selected = [work for work in pending if work.variant == variant]
            if not selected:
                continue
            server = fp16.model_copy(
                update={"log_path": invocation / f"{variant}-server.log"}
            )
            if variant == "gptq":
                server = server.model_copy(
                    update={"model": str(checkpoint), "revision": None}
                )
            command = server_command(server, tokenizer)
            with run_http_process(
                command,
                host=str(server.host),
                port=server.port,
                ready_url=f"{server.url}/health",
                timeout=server.startup_timeout,
                log_path=server.log_path,
            ):
                for work in selected:
                    run_attempt(
                        root,
                        work,
                        server,
                        tokenizer,
                        matrix.warmup_requests,
                        metadata,
                        command,
                    )
            wait_for_gpu_release(unloaded_mib)


def main() -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--mode", choices=("smoke", "full", "sweep"), default="smoke")
    parser.add_argument(
        "--plan", action="store_true", help="Expand the matrix without a GPU"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.plan and (args.checkpoint is None or args.output is None):
        parser.error("--checkpoint and --output are required for live runs")
    install_signal_handler()
    try:
        matrix = Matrix.model_validate(
            yaml.safe_load(args.config.read_text(encoding="utf-8"))
        )
        if args.plan:
            print(
                json.dumps(
                    [asdict(item) for item in expand(matrix, args.mode)], indent=2
                )
            )
        else:
            run_campaign(
                matrix,
                args.mode,
                args.output.resolve(),
                args.checkpoint.resolve(),
                args.resume,
            )
    except KeyboardInterrupt:
        return 130
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        httpx.HTTPError,
        subprocess.SubprocessError,
        yaml.YAMLError,
    ) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
