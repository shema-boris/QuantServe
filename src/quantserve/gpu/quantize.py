"""Build and verify a custom GPTQ W4A16 checkpoint in Colab."""

import argparse
import json
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantserve.api.schemas import ChatCompletion, ModelList
from quantserve.gpu.baseline import MODEL, runtime_metadata, write_json
from quantserve.gpu.server import ServerConfig, install_signal_handler, run_server

Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{7,40}$")]


class GPTQConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: Literal["Qwen/Qwen2.5-1.5B-Instruct"]
    model_revision: Commit
    dataset: Literal["HuggingFaceH4/ultrachat_200k"]
    dataset_revision: Commit
    dataset_split: Literal["train_sft"]
    calibration_pool: int = Field(gt=0)
    num_calibration_samples: int = Field(gt=0)
    max_seq_length: int = Field(gt=0, le=2048)
    seed: int = Field(ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def validate_calibration_pool(self) -> "GPTQConfig":
        if self.num_calibration_samples > self.calibration_pool:
            raise ValueError("Calibration sample count exceeds the pool size")
        return self


def load_config(path: Path) -> GPTQConfig:
    import yaml

    try:
        raw_config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}") from error
    return GPTQConfig.model_validate(raw_config)


def prepare_run(run_dir: Path, config: GPTQConfig, resume: bool) -> Path:
    manifest = run_dir / "run.json"
    expected = {"schema_version": 1, "config": config.model_dump(mode="json")}
    if resume:
        if json.loads(manifest.read_text(encoding="utf-8")) != expected:
            raise ValueError("Resume requires the same quantization configuration")
    else:
        run_dir.mkdir(parents=True)
        write_json(manifest, expected)
    return run_dir / "checkpoint"


def checkpoint_sizes(checkpoint: Path) -> dict[str, int]:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    quant = config.get("quantization_config") or {}
    groups = list((quant.get("config_groups") or {}).values())
    if (
        quant.get("quant_method") != "compressed-tensors"
        or quant.get("format") != "pack-quantized"
        or not groups
        or not all(
            (group.get("weights") or {}).get("num_bits") == 4
            and (group.get("weights") or {}).get("type") == "int"
            and group.get("input_activations") is None
            and group.get("output_activations") is None
            for group in groups
        )
    ):
        raise ValueError(
            "Checkpoint config does not describe packed INT4 W4A16 weights"
        )
    if not (checkpoint / "tokenizer_config.json").is_file():
        raise ValueError("Checkpoint is missing tokenizer_config.json")
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights or any(
        not path.is_file() or path.stat().st_size == 0 for path in weights
    ):
        raise ValueError("Checkpoint is missing nonempty safetensors weights")
    return {
        "checkpoint_bytes": sum(
            path.stat().st_size for path in checkpoint.rglob("*") if path.is_file()
        ),
        "weights_bytes": sum(path.stat().st_size for path in weights),
    }


def save_quantized(config: GPTQConfig, checkpoint: Path) -> None:
    import torch
    from datasets import Dataset, load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Quantization requires a CUDA runtime")
    set_seed(config.seed)
    device = torch.cuda.get_device_properties(0)
    metadata = {
        "algorithm": "GPTQ",
        "scheme": "W4A16",
        "targets": "Linear",
        "ignore": ["lm_head"],
        "config": config.model_dump(mode="json"),
        "checkpoint_path": str(checkpoint),
        "python": sys.version,
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "llmcompressor": version("llmcompressor"),
        "compressed_tensors": version("compressed-tensors"),
        "transformers": version("transformers"),
        "datasets": version("datasets"),
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    tokenizer = AutoTokenizer.from_pretrained(
        config.model, revision=config.model_revision
    )
    source = load_dataset(
        config.dataset,
        revision=config.dataset_revision,
        split=config.dataset_split,
        streaming=True,
    )
    pool = list(source.take(config.calibration_pool))
    if len(pool) != config.calibration_pool:
        raise ValueError(
            f"Expected {config.calibration_pool} calibration rows, got {len(pool)}"
        )

    indices = random.Random(config.seed).sample(
        range(len(pool)), config.num_calibration_samples
    )
    calibration = Dataset.from_dict(
        {
            "text": [
                tokenizer.apply_chat_template(
                    pool[index]["messages"], tokenize=False, add_generation_prompt=False
                )
                for index in indices
            ]
        }
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model, revision=config.model_revision, torch_dtype=torch.float16
    )
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    with TemporaryDirectory(prefix=".checkpoint-", dir=checkpoint.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        oneshot(
            model=model,
            tokenizer=tokenizer,
            dataset=calibration,
            recipe=recipe,
            max_seq_length=config.max_seq_length,
            num_calibration_samples=config.num_calibration_samples,
            shuffle_calibration_samples=False,
            output_dir=str(staged),
            save_compressed=True,
        )
        metadata.update(checkpoint_sizes(staged))
        metadata["calibration_row_indices"] = indices
        write_json(staged / "quantization.json", metadata)
        staged.rename(checkpoint)


def quantize(config: GPTQConfig, run_dir: Path, resume: bool) -> None:
    checkpoint = prepare_run(run_dir, config, resume)
    if checkpoint.exists():
        checkpoint_sizes(checkpoint)
        manifest = json.loads(
            (checkpoint / "quantization.json").read_text(encoding="utf-8")
        )
        if manifest.get("config") != config.model_dump(mode="json"):
            raise ValueError("Checkpoint manifest does not match the run configuration")
        print(f"Reusing saved checkpoint: {checkpoint}")
        return
    save_quantized(config, checkpoint)
    print(f"Saved custom GPTQ checkpoint: {checkpoint}")


def smoke(run_dir: Path) -> None:
    checkpoint = run_dir / "checkpoint"
    evidence = run_dir / "vllm-smoke.json"
    if evidence.exists():
        raise FileExistsError(f"Smoke evidence already exists: {evidence}")
    checkpoint_sizes(checkpoint)
    metadata = json.loads(
        (checkpoint / "quantization.json").read_text(encoding="utf-8")
    )
    config = GPTQConfig.model_validate(metadata["config"])
    server = ServerConfig(
        model=str(checkpoint),
        served_model_name="quantserve",
        log_path=run_dir / "vllm-gptq.log",
    )
    runtime = runtime_metadata(server)
    with run_server(server), httpx.Client(trust_env=False, timeout=150.0) as client:
        listing = client.get(f"{server.url}/v1/models").raise_for_status()
        models = ModelList.model_validate_json(listing.content)
        if not any(item.id == server.served_model_name for item in models.data):
            raise RuntimeError("vLLM did not advertise the GPTQ checkpoint alias")
        response = client.post(
            f"{server.url}/v1/chat/completions",
            json={
                "model": server.served_model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": "In one short sentence, explain what a CPU cache does.",
                    }
                ],
                "max_tokens": 48,
                "temperature": 0.0,
                "stream": False,
            },
        ).raise_for_status()
        completion = ChatCompletion.model_validate_json(response.content)
        if completion.model != server.served_model_name or completion.usage is None:
            raise RuntimeError(
                "GPTQ smoke response has an unexpected model ID or missing usage"
            )

    write_json(
        evidence,
        {
            "status": "passed",
            "checkpoint_path": str(checkpoint),
            "weights_bytes": metadata["weights_bytes"],
            "checkpoint_bytes": metadata["checkpoint_bytes"],
            "base_model": MODEL,
            "base_model_revision": config.model_revision,
            "runtime": runtime,
            "completion": response.json(),
        },
    )
    print(f"GPTQ checkpoint generated text and vLLM stopped. Evidence: {evidence}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("validate", help="Validate the YAML without GPU imports")
    build = commands.add_parser(
        "build", help="Write a custom compressed GPTQ checkpoint"
    )
    reload = commands.add_parser(
        "smoke", help="Serve the saved checkpoint and verify generation"
    )
    for command in (plan, build):
        command.add_argument("--config", type=Path, default=Path("configs/gptq.yaml"))
    for command in (build, reload):
        command.add_argument("--run-dir", type=Path, required=True)
    build.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    install_signal_handler()
    try:
        if args.command == "validate":
            print(load_config(args.config).model_dump_json(indent=2))
        elif args.command == "build":
            quantize(load_config(args.config), args.run_dir.resolve(), args.resume)
        else:
            smoke(args.run_dir.resolve())
    except KeyboardInterrupt:
        return 130
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        httpx.HTTPError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"GPTQ {args.command} failed: {error}", file=sys.stderr)
        if "out of memory" in str(error).lower():
            print(
                "Stop other GPU jobs and try a fresh run. If T4 still runs out of memory, "
                "record the blocker and try A100 or a separate run with a smaller calibration budget.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
