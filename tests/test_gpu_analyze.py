import json
from pathlib import Path

import pytest

from quantserve.gpu.analyze import accuracy_row, benchmark_rows, plots, write_csv
from quantserve.gpu.bench import METRIC_FIELDS


def save(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item))


def test_matched_statistics_and_gpu_separation(tmp_path: Path) -> None:
    for gpu, scale in (("t4", 1), ("a100", 10)):
        for variant, ratio in (("fp16", 1), ("gptq", 2)):
            for repeat in (1, 2, 3):
                if variant == "fp16" and repeat == 3:
                    continue
                folder = (
                    tmp_path
                    / gpu
                    / "full"
                    / variant
                    / "in64_out32"
                    / "c1_rpsinf"
                    / f"repeat{repeat}_fake"
                )
                save(
                    folder / "metadata.json",
                    {
                        "status": "completed",
                        "output_budget_met": True,
                        "idle_loaded_mib": 100,
                        "sampled_peak_mib": 110,
                        "workload": {
                            "variant": variant,
                            "input_tokens": 64,
                            "output_tokens": 32,
                            "concurrency": 1,
                            "rate": "inf",
                            "requests": 200,
                            "repeat": repeat,
                            "seed": 40 + repeat,
                        },
                    },
                )
                save(
                    folder / "benchmark.json",
                    {
                        **dict.fromkeys(METRIC_FIELDS, scale * ratio * repeat),
                        "completed": 200,
                        "failed": 0,
                        "total_input_tokens": 12800,
                        "total_output_tokens": 6400,
                    },
                )
    rows = benchmark_rows(tmp_path)
    throughput = [row for row in rows if row["metric"] == "output_throughput"]
    assert [row["gpu"] for row in throughput] == ["a100", "t4"]
    assert [row["fp16_median"] for row in throughput] == [15, 1.5]
    assert all(row["matched_repeats"] == 2 for row in throughput)
    assert all(row["paired_median_throughput_ratio"] == 2 for row in throughput)
    assert throughput[-1]["gptq_max"] == 4
    write_csv(tmp_path / "summary.csv", rows)
    assert "paired_median_delta" in (tmp_path / "summary.csv").read_text()

    pytest.importorskip("matplotlib")
    plots(
        tmp_path,
        rows,
        {
            "fp16_accuracy_percent": 70,
            "gptq_accuracy_percent": 68,
            "gpu": "T4",
            "sample_count": 10,
            "population": 20,
        },
    )
    assert all(
        (tmp_path / file).stat().st_size > 0
        for file in (
            "t4-performance.png",
            "a100-performance.png",
            "arc-easy.png",
        )
    )


def test_accuracy_reports_percentage_points_and_checks_counts(tmp_path: Path) -> None:
    save(
        tmp_path / "evaluation.json",
        {
            "runtime": {"gpus": [{"name": "Tesla T4"}]},
            "sample_count": 10,
            "population": 20,
            "fewshot": 0,
            "aggregation": "mean",
            "seed": 42,
            "sampling": "uniform without replacement",
        },
    )
    for variant, score in (("fp16", 0.8), ("gptq", 0.7)):
        save(
            tmp_path / variant / "raw/results_fake.json",
            {
                "n-shot": {"arc_easy": 0},
                "versions": {"arc_easy": 1},
                "n-samples": {"arc_easy": {"effective": 10}},
                "results": {"arc_easy": {"acc,none": score}},
            },
        )
    row = accuracy_row(tmp_path)
    assert row["gptq_minus_fp16_pp"] == pytest.approx(-10)
    assert row["task_version"] == 1
    result = tmp_path / "gptq/raw/results_fake.json"
    broken = json.loads(result.read_text())
    broken["n-samples"]["arc_easy"]["effective"] = 9
    save(result, broken)
    with pytest.raises(ValueError, match="counts"):
        accuracy_row(tmp_path)


def test_plots_ignore_colab_inline_backend(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    pytest.importorskip("matplotlib")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; from quantserve.gpu.analyze import plots; "
                "import sys; plots(Path(sys.argv[1]), [], "
                "dict(fp16_accuracy_percent=80, gptq_accuracy_percent=70, gpu='T4', "
                "sample_count=10, population=20))"
            ),
            str(tmp_path),
        ],
        env={**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"},
        check=True,
    )
    assert (tmp_path / "arc-easy.png").stat().st_size > 0
