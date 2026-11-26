"""Score ARC-Easy with the same vLLM settings for FP16 and GPTQ."""

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from quantserve.gpu.baseline import MODEL, runtime_metadata, write_json
from quantserve.gpu.bench import checkpoint_digest
from quantserve.gpu.bench_memory import memory_mib, wait_for_gpu_release
from quantserve.gpu.server import ServerConfig, install_signal_handler

TASK = "arc_easy"
REVISION = "989aa79"


def score_file(folder: Path) -> Path:
    files = sorted(folder.rglob("results*.json"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one raw lm-eval result under {folder}, found {len(files)}"
        )
    return files[0]


def evaluate(checkpoint: Path, output: Path, subset: int | None, seed: int) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    help_text = subprocess.check_output(
        [sys.executable, "-m", "lm_eval", "run", "--help"], text=True
    )
    flags = {
        "--model",
        "--model_args",
        "--tasks",
        "--num_fewshot",
        "--batch_size",
        "--output_path",
        "--seed",
        "--log_samples",
    }
    if subset is not None:
        flags.add("--samples")
    if missing := flags - set(re.findall(r"--[\w-]+", help_text)):
        raise ValueError(f"Installed lm-eval lacks flags: {', '.join(sorted(missing))}")

    config = ServerConfig(
        model=MODEL, served_model_name="quantserve", revision=REVISION
    )
    runtime = runtime_metadata(config)
    del runtime["vllm_command"]
    digest = checkpoint_digest(checkpoint, REVISION)
    baseline = memory_mib()
    if baseline > 512:
        raise RuntimeError("Stop existing GPU services before evaluation")
    dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    size = len(dataset)
    indices = None
    if subset is not None:
        if not 1 <= subset < size:
            raise ValueError(f"--subset must be between 1 and {size - 1}")
        indices = sorted(random.Random(seed).sample(range(size), subset))
    output.mkdir(parents=True)
    write_json(
        output / "evaluation.json",
        {
            "task": TASK,
            "dataset": "allenai/ai2_arc",
            "split": "test",
            "fewshot": 0,
            "aggregation": "mean of per-question correctness",
            "seed": seed,
            "sample_indices": indices,
            "sample_count": subset or size,
            "population": size,
            "sampling": "uniform without replacement"
            if indices is not None
            else "full test split",
            "base_model": MODEL,
            "base_revision": REVISION,
            "checkpoint_sha256": digest,
            "runtime": runtime,
            "lm_eval_version": version("lm_eval"),
        },
    )
    with TemporaryDirectory(prefix="qs-arc-tokenizer-") as directory:
        AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(
            directory
        )
        for variant, model in (("fp16", MODEL), ("gptq", str(checkpoint))):
            folder = output / variant
            folder.mkdir()
            args = f"pretrained={model},tokenizer={directory},dtype=float16,max_model_len=2048"
            if variant == "fp16":
                args += f",revision={REVISION}"
            command = [
                sys.executable,
                "-m",
                "lm_eval",
                "run",
                "--model",
                "vllm",
                "--model_args",
                args,
                "--tasks",
                TASK,
                "--num_fewshot",
                "0",
                "--batch_size",
                "1",
                "--seed",
                str(seed),
                "--log_samples",
                "--output_path",
                str(folder / "raw"),
            ]
            if indices is not None:
                command.extend(["--samples", json.dumps({TASK: indices})])
            write_json(folder / "command.json", {"argv": command})
            with (
                (folder / "evaluation.log").open("xb") as log,
                subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                ) as process,
            ):
                try:
                    status = process.wait()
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
                if status:
                    raise RuntimeError(
                        f"{variant} lm-eval exited {status}. See {log.name}"
                    )
            score_file(folder / "raw")
            wait_for_gpu_release(baseline)
    print(f"Paired ARC-Easy results saved to {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--subset", type=int, help="Development only, sample this many test rows"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    install_signal_handler()
    try:
        evaluate(
            args.checkpoint.resolve(), args.output.resolve(), args.subset, args.seed
        )
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
