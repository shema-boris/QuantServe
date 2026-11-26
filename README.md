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

## Custom GPTQ W4A16 on Colab

Use the same Qwen2.5-1.5B-Instruct revision and tokenizer as the FP16
baseline. Step 05 calibrates on 128 fixed-seed examples drawn from the first
2,048 rows of UltraChat `train_sft`, with Qwen's chat template and a
512-token cap. Keep evaluation data separate from this calibration split.

Check out the Step 05 code as `/content/quantserve`, mount Drive, and stop
other GPU jobs. Keep the working FP16 vLLM environment for the reload. In a
Colab shell, choose an exact candidate LLM Compressor version from the
[upstream installation documentation](https://docs.vllm.ai/projects/llm-compressor/en/latest/).
The compressor and serving environments are separate so a compressor install
does not change the vLLM and PyTorch versions used for the FP16 comparison.

```bash
cd /content/quantserve
read -r -p 'Exact LLM Compressor release: ' compressor_version
python -m uv venv /content/quantserve-gptq-venv
compressor_python=/content/quantserve-gptq-venv/bin/python
python -m uv pip install --python "$compressor_python" --torch-backend=auto \
  . "llmcompressor==$compressor_version" datasets PyYAML
python -m uv pip check --python "$compressor_python"
"$compressor_python" -m quantserve.gpu.quantize validate --config configs/gptq.yaml
```

Run `colab/02_quantize.ipynb` or use the following commands from the same
checkout. Use the same GPU type and vLLM release as the FP16 run when you
intend to compare the two variants. Change the serving environment path
below if your FP16 environment lives elsewhere.

```bash
run_dir="/content/drive/MyDrive/quantserve/gptq/$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$compressor_python" -m quantserve.gpu.quantize build --run-dir "$run_dir"
serving_env=/content/quantserve-uv-venv
PYTHONPATH="$PWD/src" PATH="$serving_env/bin:$PATH" "$serving_env/bin/python" \
  -m quantserve.gpu.quantize smoke --run-dir "$run_dir"
```

The build stores the compressed checkpoint and `quantization.json` in
`checkpoint/`. The manifest records the exact checkpoint path, calibration
indices, package versions, and byte totals for weights and checkpoint files.
These are on-disk sizes. The smoke command loads that directory in vLLM
and checks for a valid generated response through `/v1/chat/completions`.
A passing reload writes `vllm-smoke.json` after vLLM stops. Keep the
checkpoint, manifests, and smoke output on Drive.

Use one Colab runtime per run directory. To pick up a saved checkpoint or
restart an interrupted build with the same config, repeat the build with
`--resume`. A build interrupted before the checkpoint finished restarts
calibration. Completed outputs are protected from overwrite. If T4 runs out
of memory, stop other GPU jobs and record the error. Try A100 or use a
separate run directory with a reduced calibration context or sample count,
and record the altered settings. The compressor version and GPU reload
remain candidates until the Colab build and smoke pass.

## Paired GPU benchmarks

Use a T4 or A100 Colab GPU, a Drive-mounted results directory, a GPTQ
checkpoint that passed Step 05, and the vLLM environment from the FP16 run.
Fetch and check out the commit containing Step 06. The runner reads the
installed `vllm serve` and `vllm bench serve` help before launching and saves
the help alongside the server logs.

Run `colab/03_benchmark.ipynb`, or use these commands from the repository
root in a Colab shell. The smoke run uses one paired configuration with
100 requests per variant. The full run uses 200 requests, three repeats,
and all configured input/output lengths and concurrency levels.

```bash
serving_env=/content/quantserve-uv-venv
export PATH="$serving_env/bin:$PATH"
export PYTHONPATH="$PWD/src"
checkpoint=/content/drive/MyDrive/quantserve/gptq/YOUR_GPTQ_RUN_ID/checkpoint
output=/content/drive/MyDrive/quantserve/benchmarks/qwen-paired-01

python -m quantserve.gpu.bench --mode smoke --checkpoint "$checkpoint" --output "$output"
python -m quantserve.gpu.bench --mode full --checkpoint "$checkpoint" --output "$output"
```

Substitute the exact verified checkpoint path if it differs. Run one campaign
at a time on a dedicated Colab GPU. To resume after interruption, repeat
the same command with `--resume`. It validates the saved campaign settings
and checkpoint fingerprint, skips complete runs, and preserves incomplete
attempts. Use a different campaign ID if the GPU, software, or config changes.
The optional `--mode sweep` tests finite offered request rates at the middle
profile and concurrency. Inspect achieved request throughput and client
queue latency alongside the configured offered rate.

Both variants use the pinned FP16 tokenizer, greedy decoding, identical
per-repetition random prompt seeds, and disabled prefix caching. The runner
restarts the server between variants and checks that GPU memory returns near
the pre-server value. vLLM uses `ignore_eos` for a fixed output budget.
Inspect the observed input/output token counts and `output_budget_met` before
comparing results. Each attempt writes raw benchmark JSON, metadata, logs,
and GPU memory samples directly to Drive under its GPU-specific path. The
benchmark summaries include throughput, TTFT, TPOT, end-to-end P50/P95, and
request counts. Finite-rate raw results also retain queue-inclusive latency.

VRAM values measure whole-device used MiB. Idle loaded memory is one
`nvidia-smi` reading after the separate warmup finishes. Peak is the maximum
sample during the measured client invocation, which includes CLI startup
and its preflight request. The sampler targets a 0.2-second interval plus
query time. The saved offsets show actual timing. Peaks between samples can
be missed, and vLLM's allocations include reserved KV-cache memory.
Checkpoint bytes are recorded separately by the quantization workflow.

### Gateway latency comparison

Run this separately from the throughput matrix on the same GPU. Start one
FP16 vLLM instance and one gateway in two Colab shell sessions. Use the same
`PATH` and `PYTHONPATH` exports shown above in each session.

```bash
# Session 1
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision 989aa79 --tokenizer-revision 989aa79 \
  --served-model-name quantserve --dtype half --max-model-len 2048 \
  --host 127.0.0.1 --port 8001 --disable-prefix-caching \
  --generation-config vllm --disable-log-requests
```

```bash
# Session 2
BACKEND_BASE_URL=http://127.0.0.1:8001 BACKEND_MODEL=quantserve BACKEND_API_KEY= \
  python -m uvicorn quantserve.api.main:app --host 127.0.0.1 --port 8000
```

```bash
# Session 3, after both endpoints are ready
python -m quantserve.gpu.gateway_bench --pairs 30 \
  --output "/content/drive/MyDrive/quantserve/benchmarks/gateway-$(date -u +%Y%m%dT%H%M%SZ)-$$.json"
```

The comparison alternates request order and records client-side end-to-end
latencies and output token counts through each non-streaming route. It
uses the same chat prompt and decoding settings for both paths. Stop both
services after collecting results.

## ARC-Easy evaluation and statistical reporting

On Colab, use the verified T4 serving environment and stop any existing GPU
server. Use an exact candidate version of lm-eval and constrain vLLM to the
version used for benchmarking. Verify that package installation preserves the
benchmark's serving stack. See the [harness CLI guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md).

```bash
cd /content/quantserve
serving_env=/content/quantserve-uv-venv
export PATH="$serving_env/bin:$PATH" PYTHONPATH="$PWD/src"
read -r -p 'Exact candidate lm-eval version: ' eval_version
/usr/bin/python3 -m uv pip install --python "$serving_env/bin/python" "lm-eval==$eval_version" "vllm==0.33.0" matplotlib
python -m lm_eval run --help
checkpoint=/content/drive/MyDrive/quantserve/gptq/YOUR_GPTQ_RUN_ID/checkpoint
campaign=/content/drive/MyDrive/quantserve/benchmarks/qwen-paired-01
evaluation=/content/drive/MyDrive/quantserve/evaluation/t4-arc-easy-01
python -m quantserve.gpu.accuracy --checkpoint "$checkpoint" --output "$evaluation"
python -m quantserve.gpu.analyze --campaign "$campaign" --accuracy "$evaluation" \
  --output "${evaluation}-report"
```

ARC-Easy scores the choices using conditional log-likelihood. Both variants
use the same tokenizer, held-out test questions, and zero worked examples
before each question. The primary score is the mean fraction correct.
Use `--subset 32` and a different output directory for a development run.
The seeded subset is sampled uniformly without replacement. Use the full
test split for final reporting. The CLI keeps unedited harness outputs and
per-question logs on Drive.

The analyzer matches model variants by GPU type, workload, repetition
and seed. It writes medians, observed minimum and maximum, and the median
of within-pair differences. Throughput ratios are GPTQ divided by FP16.
Accuracy difference is GPTQ minus FP16 in percentage points. Plot bands
show the observed range across repeats. The CSV reports the number of
matched repeats and whether the output token budget was met.

## Run CPU inference in kind

Use Docker Desktop with WSL integration, kind v0.33.0, and a kubectl client
compatible with the pinned Kubernetes 1.34 node image. Install kind for your
WSL architecture using its [installation guide](https://kind.sigs.k8s.io/docs/user/quick-start/#installation).
Start with one gateway Pod and one model Pod. Allocate enough Docker memory
for the control plane and the model.

From the WSL checkout, activate the project environment and download the CPU
model if needed. The deployment script resolves the absolute Linux model
path, checks that the kind node can read the same file, builds and loads the
gateway image, and waits for both Deployments to become ready. Set
`QUANTSERVE_MODELS_DIR` to use another existing Linux model directory.

```bash
source .venv/bin/activate
python scripts/download_cpu_model.py
./scripts/deploy-local.sh
export KUBECONFIG="$PWD/logs/kind-kubeconfig"
kubectl get pods,services
kubectl port-forward service/quantserve-gateway 8000:8000
```

In a second terminal in the same checkout:

```bash
.venv/bin/python scripts/smoke_test.py --url http://127.0.0.1:8000
kubectl --kubeconfig logs/kind-kubeconfig logs deployment/quantserve-llama-cpp --tail=50
```

Use the dedicated kubeconfig for all commands below. If port 8000 is already
in use, use `8002:8000` in the port-forward and pass port 8002 to the smoke test.

### Verify recovery

Stop the port-forward before replacing Pods. Deleting the gateway Pod
lets its Deployment create a replacement. Compare Pod names and measure
the time until the new Pod is ready. A single gateway replica can incur
downtime during this test and during a rollout.

```bash
export KUBECONFIG="$PWD/logs/kind-kubeconfig"
old_pod="$(kubectl get pods -l app=quantserve-gateway -o jsonpath='{.items[0].metadata.name}')"
time (
  kubectl delete pod "$old_pod" --wait=false &&
  kubectl wait --for=delete "pod/$old_pod" --timeout=120s &&
  kubectl wait --for=condition=Ready pod -l app=quantserve-gateway --timeout=180s
)
kubectl get pods -l app=quantserve-gateway
kubectl rollout restart deployment/quantserve-gateway
kubectl rollout status deployment/quantserve-gateway --timeout=180s
```

Scale the model Deployment to zero to demonstrate the difference between
gateway liveness and backend readiness. Query the gateway Pod directly
while it is unready. Once the model is restored, forward the Service again
and rerun the smoke test.

```bash
kubectl scale deployment/quantserve-llama-cpp --replicas=0
kubectl rollout status deployment/quantserve-llama-cpp --timeout=120s
kubectl wait --for=condition=Ready=false pod -l app=quantserve-gateway --timeout=90s
kubectl exec deployment/quantserve-gateway -- python -c '
import httpx
with httpx.Client(base_url="http://127.0.0.1:8000") as client:
    print(client.get("/healthz").status_code)
    print(client.get("/readyz").status_code)
    print(client.post("/v1/generate", json={"prompt": "hello"}).status_code)
'
# Expected in order during the outage: 200, 503, 502.
kubectl scale deployment/quantserve-llama-cpp --replicas=1
kubectl rollout status deployment/quantserve-llama-cpp --timeout=360s
kubectl wait --for=condition=Ready pod -l app=quantserve-gateway --timeout=180s
```

If rollout fails, inspect `kubectl get pods`, `kubectl describe pod <pod-name>`,
and `kubectl logs deployment/quantserve-llama-cpp`. If the selected model
directory changes, recreate the cluster to update its Docker bind mount.
Remove the dedicated cluster when finished with `kind delete cluster --name quantserve`.

## Observe CPU inference with Prometheus and Grafana

Add the monitoring overlay to the CPU Compose stack. Use the CPU model
setup documented above. If port 8000 is occupied, export
`QUANTSERVE_GATEWAY_PORT=18000` before starting Compose.

```bash
docker compose -f docker/compose.yaml -f docker/compose.monitoring.yaml up --build -d --wait
curl -fsS http://127.0.0.1:9090/api/v1/targets
```

Open the [QuantServe dashboard](http://127.0.0.1:3000/d/quantserve) and select
the last 5 minutes. Grafana reads the provisioned Prometheus data source.
Generate real traffic from WSL and inspect the dashboard while it runs.

```bash
seq 8 | xargs -P 4 -I '{}' curl -fsS -o /dev/null \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Write ten short facts about CPU caches. Test request {}.","max_tokens":64}' \
  "http://127.0.0.1:${QUANTSERVE_GATEWAY_PORT:-8000}/v1/generate"
curl -fsS "http://127.0.0.1:${QUANTSERVE_GATEWAY_PORT:-8000}/metrics"
```

The dashboard shows generation requests per second, P50/P95 latency estimates
from histogram buckets, the fraction of generation responses with a 5xx status,
backend readiness, and in-flight generation requests. Request rate and latency
need a few scrapes and recent generation traffic. The readiness gauge is
refreshed by a bounded probe during each scrape. Backend failures include
timeouts, and the timeout counter measures that subset separately.

To switch to kind, stop the Compose stack to free the local ports. Rebuild
the gateway in kind to pick up the instrumentation, then apply monitoring.

```bash
docker compose -f docker/compose.yaml -f docker/compose.monitoring.yaml down
./scripts/deploy-local.sh
./scripts/deploy-monitoring.sh
export KUBECONFIG="$PWD/logs/kind-kubeconfig"
kubectl get pods,services
```

Run these port-forwards in separate terminals with that same kubeconfig,
then use the load and dashboard commands above. Unset
`QUANTSERVE_GATEWAY_PORT` if you overrode it for Compose.

```bash
kubectl port-forward service/quantserve-gateway 8000:8000
kubectl port-forward service/prometheus 9090:9090
kubectl port-forward service/grafana 3000:3000
```

In kind, the internal metrics Service includes unready gateway Pods so a
scrape can report backend readiness as zero during an outage. The normal
gateway Service sends inference traffic to ready Pods. Grafana is configured
for local anonymous read-only viewing. Keep its port-forward or Compose port
bound to loopback. Dashboard definitions and scrape configuration are
versioned. Time series in this local kind setup are ephemeral.

## Continuous integration and local CPU verification

[GitHub Actions](.github/workflows/ci.yml) runs on pull requests and pushes
to `main`. The Python job installs the package on Python 3.11, checks
resolved dependencies, runs Ruff, and runs pytest. Gateway integration
tests use an HTTP stub to cover generation and failure paths. The deployment
job validates Compose, Kubernetes, Prometheus, and dashboard JSON. It also
builds the gateway image and verifies that the container is healthy while
its unconfigured backend keeps it unready.

For the same Python checks in WSL:

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,report]'
python -m pip check
python -m ruff check .
python -m pytest -q
```

To verify real generation, use the existing
[CPU Compose runbook](#run-cpu-inference-with-docker-compose) or the
[kind runbook](#run-cpu-inference-in-kind). Download the GGUF in WSL and run
`python scripts/smoke_test.py --url http://127.0.0.1:8000` against your
running deployment. CI verifies the code and image with small test
fixtures. The local smoke test verifies that the real CPU model generates
text through the gateway. The workflow builds the image on the runner.
