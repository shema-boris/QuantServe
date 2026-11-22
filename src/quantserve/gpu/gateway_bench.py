"""Compare non-streaming chat latency directly and through the local gateway."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import httpx

from quantserve.api.schemas import ChatCompletion, GenerateRequest, GenerateResponse
from quantserve.gpu.baseline import MODEL, runtime_metadata, write_json
from quantserve.gpu.server import ServerConfig


def measure(
    client: httpx.Client, path: str, payload: dict[str, object]
) -> tuple[float, int]:
    started = perf_counter()
    response = client.post(path, json=payload).raise_for_status()
    elapsed_ms = (perf_counter() - started) * 1000
    if path.endswith("/generate"):
        generation = GenerateResponse.model_validate_json(response.content)
        if not generation.text.strip():
            raise ValueError("Gateway returned no text")
    else:
        generation = ChatCompletion.model_validate_json(response.content)
    if generation.usage is None:
        raise ValueError(f"No token usage returned by {path}")
    return elapsed_ms, generation.usage.completion_tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--revision", default="989aa79")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.output.exists():
        parser.error("--output already exists")

    config = ServerConfig(
        model=MODEL, served_model_name="quantserve", revision=args.revision
    )
    runtime = runtime_metadata(config)
    # Both services are started by the operator and use the same vLLM instance.
    del runtime["vllm_command"]
    request = GenerateRequest(
        prompt="In one short sentence, explain what a CPU cache does.", max_tokens=48
    )
    direct_path = f"{config.url}/v1/chat/completions"
    gateway_path = "http://127.0.0.1:8000/v1/generate"
    payloads = {
        direct_path: {
            "model": config.served_model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": False,
        },
        gateway_path: request.model_dump(),
    }
    records = []
    with httpx.Client(trust_env=False, timeout=150.0) as client:
        client.get(f"{config.url}/health").raise_for_status()
        client.get("http://127.0.0.1:8000/readyz").raise_for_status()
        for index in range(args.pairs + 2):
            order = (
                [direct_path, gateway_path]
                if index % 2 == 0
                else [gateway_path, direct_path]
            )
            measured = {path: measure(client, path, payloads[path]) for path in order}
            if index >= 2:
                direct_ms, direct_tokens = measured[direct_path]
                gateway_ms, gateway_tokens = measured[gateway_path]
                records.append(
                    {
                        "direct_first": index % 2 == 0,
                        "direct_ms": direct_ms,
                        "gateway_ms": gateway_ms,
                        "gateway_minus_direct_ms": gateway_ms - direct_ms,
                        "direct_completion_tokens": direct_tokens,
                        "gateway_completion_tokens": gateway_tokens,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "runtime": runtime,
            "warmup_pairs": 2,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "pairs": records,
        },
    )
    print(f"Gateway comparison written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
