import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from quantserve.gpu.bench import (
    LEGACY_HELP_COMMIT,
    METRIC_FIELDS,
    Matrix,
    benchmark_command,
    check_cli,
    completed_attempt,
    expand,
    new_attempt,
    parse_benchmark,
    prepare_campaign,
)
from quantserve.gpu.server import ServerConfig

CONFIG = Path(__file__).resolve().parents[1] / "configs/benchmark.yaml"


@pytest.fixture
def matrix() -> Matrix:
    return Matrix.model_validate(yaml.safe_load(CONFIG.read_text()))


def test_matrix_expands_matched_variants(matrix: Matrix) -> None:
    workloads = expand(matrix, "full")
    assert len(workloads) == 72
    left, right = workloads[:36], workloads[36:]
    assert {item.variant for item in left} == {"fp16"}
    assert {item.variant for item in right} == {"gptq"}
    assert [{**asdict(item), "variant": "gptq"} for item in left] == [
        asdict(item) for item in right
    ]
    assert {item.concurrency for item in left} == {1, 2, 4, 8}
    assert {item.repeat for item in left} == {1, 2, 3}
    assert {item.requests for item in expand(matrix, "smoke")} == {100}
    assert {item.rate for item in expand(matrix, "sweep")} == {"2.0", "4.0"}


def test_attempt_names_are_unique_and_include_workload(
    matrix: Matrix, tmp_path: Path
) -> None:
    work = expand(matrix, "smoke")[0]
    root = tmp_path / "t4" / "smoke"
    first, second = new_attempt(root, work), new_attempt(root, work)
    assert first != second
    assert first.relative_to(tmp_path).parts[:-1] == (
        "t4",
        "smoke",
        "fp16",
        "in64_out32",
        "c1_rpsinf",
    )
    assert first.name.startswith("repeat01_")


def fake_results(requests: int) -> dict:
    return {
        **dict.fromkeys(METRIC_FIELDS, 1.2),
        "completed": requests - 1,
        "failed": 1,
        "total_input_tokens": 6336,
        "total_output_tokens": 3168,
    }


def test_parse_vllm_metrics_and_reject_missing_counts(tmp_path: Path) -> None:
    raw = tmp_path / "benchmark.json"
    raw.write_text(json.dumps(fake_results(100)))
    summary = parse_benchmark(raw, 100)
    assert summary["completed"] == 99
    assert summary["client_queue_observed"] is True
    with pytest.raises(ValueError, match="request counts"):
        parse_benchmark(raw, 200)


def test_resume_after_interruption_preserves_attempts(
    matrix: Matrix, tmp_path: Path
) -> None:
    root = tmp_path / "t4" / "smoke"
    signature = {"matrix": matrix.model_dump(), "version": "synthetic-test"}
    prepare_campaign(root, signature, resume=False)
    work = expand(matrix, "smoke")[0]
    interrupted = new_attempt(root, work)
    (interrupted / "benchmark.json").write_text("{")
    prepare_campaign(root, signature, resume=True)
    assert not completed_attempt(root, work)

    attempt = new_attempt(root, work)
    (attempt / "benchmark.json").write_text(json.dumps(fake_results(work.requests)))
    (attempt / "memory.json").write_text("{}")
    (attempt / "metadata.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "workload": asdict(work),
            }
        )
    )
    assert completed_attempt(root, work)
    assert (interrupted / "benchmark.json").read_text() == "{"
    with pytest.raises(ValueError, match="differ"):
        prepare_campaign(root, {**signature, "version": "changed"}, resume=True)


def test_command_keeps_warmup_out_of_measurement(
    matrix: Matrix, tmp_path: Path
) -> None:
    work = expand(matrix, "sweep")[0]
    server = ServerConfig(model="test", served_model_name="quantserve")
    warm = benchmark_command(work, server, tmp_path, tmp_path, warmups=8)
    measured = benchmark_command(work, server, tmp_path, tmp_path)
    assert warm[warm.index("--request-rate") + 1] == "inf"
    assert measured[measured.index("--request-rate") + 1] == work.rate
    assert warm[warm.index("--seed") + 1] != measured[measured.index("--seed") + 1]
    assert "--ignore-eos" in measured
    assert "--save-detailed" not in measured


def test_bench_cli_uses_full_help_for_grouped_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = ["vllm", "bench", "serve"]
    calls = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        stdout = (
            "--backend --tokenizer" if command[-1] == "--help=all" else "Config Groups"
        )
        return subprocess.CompletedProcess(command, 0, stdout)

    monkeypatch.setattr(subprocess, "run", run)
    path = tmp_path / "bench-help.txt"
    check_cli([*prefix, "--backend", "openai", "--tokenizer", "local"], prefix, path)
    assert calls == [[*prefix, "--help"], [*prefix, "--help=all"]]
    assert "--tokenizer" in path.read_text()


def test_resume_legacy_help_fix_preserves_runtime_checks(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    original = {"runtime": {"code_commit": LEGACY_HELP_COMMIT, "vllm": "0.33.0"}}
    prepare_campaign(root, original, resume=False)
    updated = {"runtime": {"code_commit": "fixed", "vllm": "0.33.0"}}
    prepare_campaign(root, updated, resume=True)
    assert json.loads((root / "campaign.json").read_text()) == original
    with pytest.raises(ValueError, match="differ"):
        prepare_campaign(
            root,
            {"runtime": {"code_commit": "fixed", "vllm": "different"}},
            resume=True,
        )
