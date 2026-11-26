"""Summarize matched benchmark repetitions and paired ARC-Easy results."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

from quantserve.gpu.accuracy import TASK, score_file
from quantserve.gpu.bench import parse_benchmark

METRICS = (
    "request_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "mean_tpot_ms",
    "p50_e2el_ms",
    "p95_e2el_ms",
    "idle_loaded_mib",
    "sampled_peak_mib",
    "completed",
    "failed",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_rows(campaign: Path) -> list[dict]:
    groups = defaultdict(lambda: defaultdict(dict))
    for gpu in ("t4", "a100"):
        root = campaign / gpu / "full"
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*/in*/c*/repeat*/metadata.json")):
            record = read_json(path)
            if record["status"] != "completed":
                continue
            work = record["workload"]
            variant = work["variant"]
            if variant not in ("fp16", "gptq"):
                continue
            key = (
                gpu,
                *(
                    work[k]
                    for k in (
                        "input_tokens",
                        "output_tokens",
                        "concurrency",
                        "rate",
                        "requests",
                    )
                ),
            )
            metrics = parse_benchmark(
                path.with_name("benchmark.json"), work["requests"]
            )
            metrics.update(
                {field: record[field] for field in METRICS if field.endswith("_mib")}
            )
            repeats = groups[key][variant]
            if work["repeat"] in repeats:
                raise ValueError(
                    f"Multiple completed attempts for repetition at {path}"
                )
            repeats[work["repeat"]] = (
                work["seed"],
                metrics,
                bool(record["output_budget_met"]),
            )
    rows = []
    for key, variants in sorted(groups.items()):
        left, right = variants["fp16"], variants["gptq"]
        common = sorted(left.keys() & right.keys())
        if not common:
            continue
        if any(left[i][0] != right[i][0] for i in common):
            raise ValueError(f"Mismatched seeds for {key}")
        for metric in METRICS:
            fp16 = [left[i][1][metric] for i in common]
            gptq = [right[i][1][metric] for i in common]
            rows.append(
                {
                    **dict(
                        zip(
                            (
                                "gpu",
                                "input_tokens",
                                "output_tokens",
                                "concurrency",
                                "rate",
                                "requests",
                            ),
                            key,
                            strict=True,
                        )
                    ),
                    "metric": metric,
                    "matched_repeats": len(common),
                    "fp16_median": median(fp16),
                    "fp16_min": min(fp16),
                    "fp16_max": max(fp16),
                    "gptq_median": median(gptq),
                    "gptq_min": min(gptq),
                    "gptq_max": max(gptq),
                    "paired_median_delta": median(
                        b - a for a, b in zip(fp16, gptq, strict=True)
                    ),
                    "paired_median_throughput_ratio": (
                        median(b / a for a, b in zip(fp16, gptq, strict=True))
                        if metric.endswith("throughput") and all(fp16)
                        else None
                    ),
                    "output_budget_met_all": all(
                        left[i][2] and right[i][2] for i in common
                    ),
                }
            )
    return rows


def accuracy_row(folder: Path) -> dict:
    meta = read_json(folder / "evaluation.json")
    raw = [
        read_json(score_file(folder / variant / "raw")) for variant in ("fp16", "gptq")
    ]
    versions = [item["versions"][TASK] for item in raw]
    counts = [item["n-samples"][TASK]["effective"] for item in raw]
    scores = [item["results"][TASK]["acc,none"] for item in raw]
    if (
        versions[0] != versions[1]
        or counts != [meta["sample_count"]] * 2
        or any(item["n-shot"][TASK] != meta["fewshot"] for item in raw)
        or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores)
    ):
        raise ValueError(
            "ARC-Easy task versions, counts, few-shot settings, or scores are invalid"
        )
    return {
        "gpu": meta["runtime"]["gpus"][0]["name"],
        "task": TASK,
        "task_version": versions[0],
        "fewshot": meta["fewshot"],
        "aggregation": meta["aggregation"],
        "sample_count": counts[0],
        "population": meta["population"],
        "sampling": meta["sampling"],
        "seed": meta["seed"],
        "fp16_accuracy_percent": scores[0] * 100,
        "gptq_accuracy_percent": scores[1] * 100,
        "gptq_minus_fp16_pp": (scores[1] - scores[0]) * 100,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(output: Path, rows: list[dict], accuracy: dict) -> None:
    # Matplotlib reads MPLBACKEND when imported, including in Colab subprocesses.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_metrics = {
        "output_throughput": "Output throughput (tokens/s)",
        "p95_e2el_ms": "P95 latency (ms)",
    }
    for gpu in sorted({row["gpu"] for row in rows}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, (metric, label) in zip(axes, axes_metrics.items(), strict=True):
            for variant, style in (("fp16", "-"), ("gptq", "--")):
                for lengths in sorted(
                    {
                        (r["input_tokens"], r["output_tokens"])
                        for r in rows
                        if r["gpu"] == gpu
                    }
                ):
                    subset = [
                        r
                        for r in rows
                        if r["gpu"] == gpu
                        and r["metric"] == metric
                        and (r["input_tokens"], r["output_tokens"]) == lengths
                        and r["rate"] == "inf"
                    ]
                    if not subset:
                        continue
                    x = [r["concurrency"] for r in subset]
                    center = [r[f"{variant}_median"] for r in subset]
                    (line,) = ax.plot(
                        x,
                        center,
                        style,
                        marker="o",
                        label=f"{variant.upper()} {lengths[0]}/{lengths[1]}",
                    )
                    ax.fill_between(
                        x,
                        [r[f"{variant}_min"] for r in subset],
                        [r[f"{variant}_max"] for r in subset],
                        color=line.get_color(),
                        alpha=0.12,
                    )
            ax.set(xlabel="Maximum concurrency", ylabel=label)
            ax.legend(fontsize=8)
        fig.suptitle(f"{gpu.upper()} benchmark medians and observed ranges")
        fig.savefig(output / f"{gpu}-performance.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.bar(
        ["FP16", "GPTQ"],
        [accuracy["fp16_accuracy_percent"], accuracy["gptq_accuracy_percent"]],
    )
    ax.set(
        ylabel="Accuracy (%)",
        ylim=(0, 100),
        title=f"ARC-Easy on {accuracy['gpu']} · {accuracy['sample_count']}/{accuracy['population']} items",
    )
    fig.savefig(output / "arc-easy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--accuracy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = benchmark_rows(args.campaign)
    if not rows:
        parser.error("No matched benchmark repetitions found")
    accuracy = accuracy_row(args.accuracy)
    args.output.mkdir(parents=True)
    write_csv(args.output / "benchmark-summary.csv", rows)
    write_csv(args.output / "arc-easy.csv", [accuracy])
    plots(args.output, rows, accuracy)
    print(f"CSV summaries and plots saved to {args.output}")


if __name__ == "__main__":
    main()
