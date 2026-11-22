# QuantServe

QuantServe is a project for serving small language models, benchmarking FP16
against custom GPTQ on Colab GPUs, and deploying CPU inference locally.

## Development setup

From the repository root in Ubuntu WSL, use Python 3.11.

```bash
quantserve_python="$(uv python find --managed-python 3.11)"
"$quantserve_python" --version
"$quantserve_python" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
```

## Gateway

Copy `.env.example` to `.env` to override backend settings. Use a backend
base URL without the trailing `/v1` and set `BACKEND_MODEL` to the ID from
the backend's `/v1/models`. Set `BACKEND_API_KEY` only if the backend requires
bearer authentication. Timeout values are in seconds.

```bash
python -m uvicorn quantserve.api.main:app --host 127.0.0.1 --port 8000
```

`GET /healthz` checks the gateway process. `GET /readyz` returns 200 when the
backend lists the configured model and 503 otherwise. `GET /metrics` exposes
generation request counts by status and a latency histogram.

`POST /v1/generate` accepts `prompt`, `max_tokens` (1 to 4096, default 128),
and `temperature` (0 to 2, default 0). It returns `text`, `model`, and
`usage`. If upstream omits token counts, `usage` is null.

| Status | Meaning |
| --- | --- |
| 422 | Invalid generation request |
| 502 | Upstream HTTP error, connection failure, or invalid response |
| 503 | Backend unavailable or configured model absent during readiness check |
| 504 | Upstream generation request timed out |

## Run CPU inference with Docker Compose

Use the Ubuntu WSL checkout with Docker Desktop integration enabled. Allow a
few GB of disk space for the images and the 491 MB GGUF download, and start
with at least 2 GiB of RAM available to Docker. The RAM figure is a setup
recommendation. Actual usage depends on the context size and workload.

From the repository root, with the development virtual environment active:

```bash
python -m pip install -e '.[cpu,dev]'
python scripts/download_cpu_model.py
docker compose -f docker/compose.yaml up --build -d --wait --wait-timeout 180
docker compose -f docker/compose.yaml ps
python scripts/smoke_test.py --url http://127.0.0.1:8000
```

The downloader places the official
[Qwen2.5-0.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/6dd44a1/qwen2.5-0.5b-instruct-q4_k_m.gguf)
in the ignored `models/` directory. Compose mounts that file read-only into
llama.cpp. The backend uses two CPU threads, a 2048-token context, and one
server slot. Compose waits for the backend's `/health` before starting the
gateway. Only the gateway is published on the host at `127.0.0.1:8000`.

The smoke test checks process health and backend readiness, then prints a
nonempty generated sentence about CPU caches. It exits with an error when
any request fails or generation returns no text.

If startup is slow or readiness fails, check the model file and service logs.
Repeat the download command if the model file is missing. The backend model
alias should appear in the model listing below.

```bash
ls -lh models/qwen2.5-0.5b-instruct-q4_k_m.gguf
docker compose -f docker/compose.yaml ps -a
docker compose -f docker/compose.yaml logs --tail=100 llama-cpp gateway
docker compose -f docker/compose.yaml exec llama-cpp curl -fsS http://127.0.0.1:8080/v1/models
```

Stop and remove the containers and Compose network when finished. The
downloaded model remains in `models/`.

```bash
docker compose -f docker/compose.yaml down
```

## FP16 baseline on Colab

Open `colab/01_baseline.ipynb` in a T4 or A100 runtime. Use a commit that
contains Step 04 and an exact vLLM release chosen for that runtime's Python
and CUDA driver. Follow the
[vLLM NVIDIA install guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
and inspect the installed release's `vllm serve --help`. The notebook uses a
separate virtual environment and asks for the release number. GPU compatibility
and inference still require a successful Colab run.

The background smoke command starts vLLM on port 8001, waits for `/health`,
checks the served model via `/v1/models`, and calls `/v1/chat/completions`.
It then starts the gateway on port 8000 and requests `/v1/generate` with the
same prompt and decoding parameters. Both services bind to loopback. Each
run writes GPU, driver, Python, PyTorch, CUDA, vLLM, code and model revision
metadata, server logs, and the two smoke responses to a unique Drive
directory. A successful run writes `smoke.json` after both processes stop.
Keep this evidence outside Git and report T4 and A100 runs separately.

To run the smoke command directly from a Colab terminal or script, activate
the Colab environment with vLLM installed, work from the repository root,
and point it at a new output directory on the mounted Drive.

```bash
python -m quantserve.gpu.baseline --revision 989aa79 \
  --output-dir "/content/drive/MyDrive/quantserve/baseline/$(date -u +%Y%m%dT%H%M%S)-$$"
```

The standalone launcher can print the vLLM command without importing vLLM
or accessing a GPU. Omit `--dry-run` to serve until Ctrl+C or SIGTERM.

```bash
python -m quantserve.gpu.server --model Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa79 --dtype half --max-model-len 2048 --dry-run
```
