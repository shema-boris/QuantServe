"""Run and record the Colab FP16 smoke test."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import httpx

from quantserve.api.schemas import (
    ChatCompletion,
    GenerateRequest,
    GenerateResponse,
    ModelList,
)

from .server import (
    ServerConfig,
    build_command,
    install_signal_handler,
    run_http_process,
    run_server,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SERVED_MODEL_NAME = "quantserve"
GATEWAY_PORT = 8000


def runtime_metadata(config: ServerConfig) -> dict[str, object]:
    import torch

    gpu_csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = [
        {"name": name, "memory_mib": int(memory), "driver_version": driver}
        for name, memory, driver in csv.reader(
            gpu_csv.splitlines(), skipinitialspace=True
        )
    ]
    if len(gpus) != 1 or not re.search(r"\b(T4|A100)\b", gpus[0]["name"]):
        raise RuntimeError("The baseline requires one NVIDIA T4 or A100 GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA in this runtime")
    return {
        "gpus": gpus,
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "model": config.model,
        "model_revision": config.revision,
        "tokenizer_revision": config.revision,
        "vllm_command": build_command(config),
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")


def verify_baseline(config: ServerConfig, output_dir: Path) -> None:
    output_dir.mkdir(parents=True)
    write_json(output_dir / "metadata.json", runtime_metadata(config))
    print(f"Starting vLLM. Logs: {config.log_path}", flush=True)
    request = GenerateRequest(
        prompt="In one short sentence, explain what a CPU cache does.", max_tokens=48
    )
    gateway_url = f"http://127.0.0.1:{GATEWAY_PORT}"
    gateway_env = {
        **os.environ,
        "BACKEND_BASE_URL": config.url,
        "BACKEND_MODEL": config.served_model_name,
        "BACKEND_API_KEY": "",
    }
    with run_server(config), httpx.Client(trust_env=False, timeout=150.0) as client:
        client.get(f"{config.url}/health").raise_for_status()
        models_response = client.get(f"{config.url}/v1/models").raise_for_status()
        models = ModelList.model_validate_json(models_response.content)
        if not any(model.id == config.served_model_name for model in models.data):
            raise RuntimeError("vLLM did not list the configured model")
        direct_response = client.post(
            f"{config.url}/v1/chat/completions",
            json={
                "model": config.served_model_name,
                "messages": [{"role": "user", "content": request.prompt}],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "stream": False,
            },
        ).raise_for_status()
        direct = ChatCompletion.model_validate_json(direct_response.content)
        write_json(output_dir / "direct.json", direct_response.json())

        with run_http_process(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "quantserve.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(GATEWAY_PORT),
            ],
            host="127.0.0.1",
            port=GATEWAY_PORT,
            ready_url=f"{gateway_url}/readyz",
            timeout=30,
            log_path=output_dir / "gateway.log",
            env=gateway_env,
        ):
            client.get(f"{gateway_url}/healthz").raise_for_status()
            gateway_response = client.post(
                f"{gateway_url}/v1/generate", json=request.model_dump()
            ).raise_for_status()
            gateway = GenerateResponse.model_validate_json(gateway_response.content)
            write_json(output_dir / "gateway.json", gateway.model_dump())
            if (
                direct.model != config.served_model_name
                or gateway.model != direct.model
            ):
                raise RuntimeError(
                    "The response model ID did not match the requested alias"
                )
            if not gateway.text.strip() or not direct.usage or not gateway.usage:
                raise RuntimeError(
                    "Smoke responses must include generated text and token usage"
                )
    write_json(
        output_dir / "smoke.json",
        {
            "status": "passed",
            "text_matches_direct": gateway.text == direct.choices[0].message.content,
        },
    )
    print(
        f"Both requests passed and processes stopped. Evidence: {output_dir}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Hugging Face model commit")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New run directory"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{7,40}", args.revision):
        parser.error("--revision must be an immutable Hugging Face commit hash")
    config = ServerConfig(
        model=MODEL,
        served_model_name=SERVED_MODEL_NAME,
        revision=args.revision,
        log_path=args.output_dir / "vllm.log",
    )
    install_signal_handler()
    try:
        verify_baseline(config, args.output_dir)
    except KeyboardInterrupt:
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        httpx.HTTPError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Baseline failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
