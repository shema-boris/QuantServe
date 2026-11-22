import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from quantserve.gpu.quantize import (
    GPTQConfig,
    checkpoint_sizes,
    load_config,
    prepare_run,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/gptq.yaml"


def test_validate_cli_without_gpu() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantserve.gpu.quantize",
            "validate",
            "--config",
            str(CONFIG),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    config = json.loads(result.stdout)
    assert config["num_calibration_samples"] == 128
    assert config["max_seq_length"] == 512
    assert config["dataset_split"] == "train_sft"
    assert config["model_revision"] == "989aa79"


def test_rejects_calibration_count_larger_than_pool() -> None:
    data = load_config(CONFIG).model_dump()
    with pytest.raises(ValidationError, match="exceeds the pool"):
        GPTQConfig.model_validate(
            {**data, "num_calibration_samples": data["calibration_pool"] + 1}
        )


def test_resume_requires_original_config(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    config = load_config(CONFIG)
    checkpoint = prepare_run(run_dir, config, resume=False)
    assert checkpoint == run_dir / "checkpoint"
    with pytest.raises(FileExistsError):
        prepare_run(run_dir, config, resume=False)
    assert prepare_run(run_dir, config, resume=True) == checkpoint
    with pytest.raises(ValueError, match="same quantization configuration"):
        prepare_run(run_dir, config.model_copy(update={"seed": 23}), resume=True)


def test_checkpoint_requires_compressed_int4_weights(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="packed INT4"):
        checkpoint_sizes(tmp_path)

    path.write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "pack-quantized",
                    "config_groups": {
                        "group_0": {"weights": {"num_bits": 4, "type": "int"}}
                    },
                }
            }
        )
    )
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="nonempty safetensors"):
        checkpoint_sizes(tmp_path)

    (tmp_path / "model.safetensors").write_bytes(b"size fixture")
    sizes = checkpoint_sizes(tmp_path)
    assert sizes["weights_bytes"] == 12
    assert sizes["checkpoint_bytes"] > sizes["weights_bytes"]
