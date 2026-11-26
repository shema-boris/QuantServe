# QuantServe learning notes

These notes walk through Steps 00–10. Read them in order to see how an empty
checkout became a working inference service and a controlled GPU experiment.
The [README](README.md) contains operating commands. The
[implementation plan](IMPLEMENTATION_PLAN.md) defines what each step must prove.

## The two paths through the project

**Inference** means using a trained model to produce a prediction or generate text.
A **checkpoint** is the collection of files that stores a model's weights and
configuration. A **tokenizer** turns text into token IDs the model can process.

Both project paths use the same request flow:

```text
Client → POST /v1/generate → FastAPI gateway → /v1/chat/completions → model server
```

- **Local deployment:** Windows and WSL2 run Docker Compose. llama.cpp serves
  Qwen2.5-0.5B-Instruct from a Q4_K_M GGUF file on the CPU.
- **GPU experiment:** Colab runs vLLM with Qwen2.5-1.5B-Instruct. We compare the
  same base model in FP16 and in a custom GPTQ W4A16 checkpoint.

The local CPU model demonstrates that the application can serve real requests
on the laptop. A quantization speed comparison needs the GPU experiment, where
both variants run on matching hardware under the same conditions.

## Step 00 — Verify the development environment

**What we did.** We confirmed Ubuntu 22.04.5 was running under WSL2, checked Git,
Python, Docker, and Compose, and copied the checkout to `~/projects/quantserve`.
VS Code opened that folder in the Ubuntu WSL workspace. The Linux filesystem
keeps development close to the environment that runs the tools.

**What we learned.** A Docker client can be installed even when its server is
unreachable. `docker version` must show a server section. The first reachable
daemon reported Ubuntu itself. After Docker Desktop integration was enabled,
`docker info` identified the server as `docker-desktop`. The verified setup used
Docker Desktop 4.55.0, Engine 29.1.3, Compose 5.0.0, and Git 2.34.1.

Ubuntu's Python 3.11 package installed `3.11.0rc1`. Adding
`python3.11-venv` let that interpreter create a virtual environment, but it was
still a release candidate. We chose stable CPython 3.11.18 through `uv` and
verified that a virtual environment created with it contained pip.

```bash
wsl.exe --list --verbose
git --version
docker version
docker info --format 'Name={{.Name}} OS={{.OperatingSystem}}'
docker compose version
qs_python="$(uv python find --managed-python 3.11)"
"$qs_python" --version
```

## Step 01 — Make QuantServe installable

**What we built.** [pyproject.toml](pyproject.toml) defines the package and its
dependencies. Python code lives under [src/quantserve](src/quantserve), and
[tests/test_import.py](tests/test_import.py) checks that it can be imported.
`.gitignore` keeps environments, local configuration, model files, and results
out of Git. `.gitattributes` uses LF line endings for shell scripts so Linux can
run them reliably. `.env.example` provides sample settings without credentials.

**Why.** The `src` layout helps test the installed package. An editable install
makes edits available immediately. We put pytest, Ruff, and HTTP test tools in a
development extra so the deployed gateway needs only its runtime dependencies.

**Proof.** The editable install worked on Python 3.11.18, `pip check` passed, the
import test passed, and Ruff passed. See the [setup commands](README.md#development-setup).

## Step 02 — Build the gateway and HTTP adapter

**What we built.** [The FastAPI app](src/quantserve/api/main.py) accepts
`POST /v1/generate` with a prompt, token limit, and temperature.
[The backend adapter](src/quantserve/api/backend.py) translates it into an
OpenAI-compatible chat completion request. [Settings](src/quantserve/api/settings.py)
supply the backend URL, model alias, optional bearer key, and timeouts.
A pooled asynchronous HTTP client is opened at app startup and closed at shutdown.

**Why.** FastAPI validates the request and forwards it. The backend loads weights
and generates text. This lets us swap llama.cpp for vLLM without changing the
public response format. Pooling reuses connections, and async I/O lets the
gateway serve other requests while it waits on the backend.

| Endpoint or status | What it tells us |
| --- | --- |
| `/healthz` | The gateway process can answer HTTP requests |
| `/readyz` | The backend is reachable and lists the configured model |
| `/metrics` | Prometheus can read generation counts and latency |
| `422` | The public request failed validation |
| `502` | The upstream failed or returned an invalid response |
| `503` | The readiness check failed |
| `504` | Upstream generation timed out |

We return `usage: null` if the upstream omits token counts. Request logs record
an ID, status, and timing. Metrics use status labels so the number of metric
series stays bounded. Prompts and generated text are kept out of default logs.

**Proof.** Twelve tests passed using controlled HTTP stubs. A live Uvicorn
process with an unavailable backend returned 200 from `/healthz` and 503 from
`/readyz`. Real model generation was verified in the next step.

## Step 03 — Serve a real model on the laptop

**What we built.** [The downloader](scripts/download_cpu_model.py) fetches the
official Qwen2.5-0.5B-Instruct Q4_K_M file into `models/`.
[Compose](docker/compose.yaml) runs the gateway and llama.cpp in separate
containers. The model mounts read-only into llama.cpp. The gateway image is
built from the package files and publishes port 8000 on localhost. Compose
waits for the backend's health check before starting the gateway.

**Why.** GGUF is a format supported by llama.cpp. The small quantized model is
practical for a CPU laptop. The backend uses two CPU threads, a 2,048-token
context, and one server slot. We inspected the actual llama.cpp CLI help
before pinning the image digest so the serving flags match the image.

**Proof.** We matched the downloaded file's checksum against Qwen's published
checksum, checked the model alias through `/v1/models`, and ran
[the smoke test](scripts/smoke_test.py). The gateway returned a generated
sentence about CPU caches. We inspected the read-only mount, checked the
gateway image for GGUF files, and ran Compose teardown. Sixteen tests passed.
See the [Compose runbook](README.md#run-cpu-inference-with-docker-compose).

## Step 04 — Establish the FP16 baseline in Colab

**What we built.** [The launcher](src/quantserve/gpu/server.py) starts vLLM
in a background child process, polls `/health`, and cleans up its process
group on exit. [The baseline command](src/quantserve/gpu/baseline.py) checks
the model listing, requests a completion directly from vLLM, and sends the
same request through the gateway. The
[Colab notebook](colab/01_baseline.ipynb) calls these tools.

**Why.** FP16 uses 16-bit floating-point weights for the baseline comparison.
We pinned Qwen's model and tokenizer to revision `989aa79`, used the
`quantserve` alias, and bound both services to loopback. Running the client
and services inside Colab avoids introducing the laptop's network into the
experiment. Each run has separate logs and metadata to make it reproducible.

**What went wrong.** The runtime failed while creating a standard Python venv.
Two standalone uv bootstrap attempts then failed because the expected
executable path was missing. Installing uv through the notebook's Python and
calling `python -m uv` got the environment working with vLLM 0.33.0. A later
launch ended with status 143, which means it received SIGTERM. Its logs showed
that vLLM had fallen back from FlashAttention 2 to Triton attention and was
still loading. On retry we ran the launch and status cells, leaving the optional
cancellation cell alone.

**Proof.** Colab generated valid responses through both paths, reported
`text_matches_direct: true`, stopped both services, and saved `metadata.json`,
`direct.json`, `gateway.json`, and `smoke.json` to Drive.

## Step 05 — Create and reload the GPTQ checkpoint

**What we built.** [The GPTQ config](configs/gptq.yaml) uses the same base model
and tokenizer revision as the FP16 baseline. The
[quantization CLI](src/quantserve/gpu/quantize.py) selects 128 UltraChat
`train_sft` rows with a fixed seed of 42, applies Qwen's chat template, and caps
calibration sequences at 512 tokens. It runs LLM Compressor's GPTQ modifier on
linear layers with `lm_head` excluded, then saves compressed weights and a
manifest. The [Colab notebook](colab/02_quantize.ipynb) calls the build and
smoke commands.

**Why.** GPTQ uses example inputs during calibration to help decide how to
represent weights at lower precision. W4A16 means four-bit weights for the
quantized layers and 16-bit activations, the intermediate values computed
during inference. We fixed the calibration sample and kept it separate from
evaluation data. LLM Compressor runs in its own environment to preserve the
vLLM and PyTorch setup used for FP16.

**What went wrong.** The build finished, but the reload command initially
failed. Setting `PYTHONPATH` to the checkout's `src` directory let the serving
environment load the Step 05 code while retaining its existing dependencies.
We saved that correction in the notebook and README. Repeating the reload
did not require rebuilding the checkpoint.

**Proof.** vLLM loaded the saved checkpoint and generated text through
`/v1/chat/completions`. The Drive run `20261122T191907Z-b7219770` contains
the checkpoint, its quantization manifest, and `vllm-smoke.json` with the
exact path and byte counts. Local config, CLI, and output checks passed.

## Step 06 — Compare FP16 and GPTQ on the T4

**What we built.** [The benchmark matrix](configs/benchmark.yaml) contains three
input/output profiles (64/32, 128/128, and 512/256), four concurrency levels
(1, 2, 4, and 8), and three repeats per variant. The
[benchmark runner](src/quantserve/gpu/bench.py) starts with FP16, shuts down its
server, checks that GPU memory has been released, then starts GPTQ. It uses
the same tokenizer, prompt seeds, decoding settings, and warmup for both.
The runner disables prefix caching and sends `ignore_eos` to request the full
output budget. Check the observed token counts before interpreting results.

**Why.** Concurrency is the number of requests allowed in flight. At higher
concurrency, vLLM can batch work and change throughput and latency.
The main matrix tests saturation. The optional rate sweep controls how
quickly requests are offered. Repeated workloads help show run-to-run
variation. The separate [gateway comparison](src/quantserve/gpu/gateway_bench.py)
measures end-to-end latency with and without the gateway on the same Colab
backend. T4 and A100 campaigns must be interpreted separately.

| Measurement | How to read it |
| --- | --- |
| Request and output throughput | Completed requests and generated tokens per second |
| TTFT | Time until the first generated token |
| TPOT | Average time per output token after the first |
| P50 and P95 latency | The median and the latency at or below which 95% of measured requests fall |
| Completed and failed requests | Counts that qualify the throughput and latency results |
| Idle loaded VRAM | Whole-device memory sampled after warmup |
| Sampled peak VRAM | Highest reading during the measured client invocation, sampled about every 0.2 seconds plus query overhead |
| Checkpoint size | On-disk file bytes from Step 05 |

**What went wrong.** vLLM 0.33.0's short help showed groups, so the runner
incorrectly reported missing flags. We added a full-help fallback
(`--help=all`). Colab disconnected after 25 workloads had been saved.
An older notebook later pointed at a checkout without the benchmark module.
The updated [benchmark notebook](colab/03_benchmark.ipynb) checks out the
benchmark code, restores the environment if needed, and detects the saved
campaign. The percentage counts completed workloads. A long workload,
especially 512/256 at concurrency 1, can keep the display flat while the
GPU stays busy. Check the last run's log and `nvidia-smi` before restarting.

**Proof.** The paired smoke run completed 100 requests per variant as its
configured workload. The resumed `qwen-paired-01/t4/full` campaign finished
with exit code 0 and 72 saved workloads, 36 FP16 and 36 GPTQ. Each full
workload requested 200 prompts. The run count verifies coverage.
Request-level success counts and performance comparisons come from the saved
metrics. The seven benchmark regression tests passed when the gate was checked.

## Where to find the evidence

- **Git:** Code, notebooks, configuration, tests, and the gate checklist.
  Make commits and pushes from the Ubuntu checkout with GitHub authentication.
- **Drive:** Raw benchmark JSON, memory samples, run metadata, logs, and model
  artifacts under `MyDrive/quantserve/`. Resume from the same campaign folder.

## Step 07 — Measure accuracy and summarize performance

**What we built.** The [evaluation CLI](src/quantserve/gpu/accuracy.py)
uses ARC-Easy to test both checkpoints with identical zero-shot settings.
Zero-shot means the question contains no worked examples. The harness
scores each answer choice using conditional log-likelihood, a measure of
how probable the choice is given the question. Accuracy is the fraction
of test questions answered correctly. The full test split is the default.
Small development samples use a fixed seed and have their selected rows
recorded in the run manifest.

**Why.** Speed and accuracy answer different questions. A model can
generate quickly and still choose the wrong answer. The
[analysis tool](src/quantserve/gpu/analyze.py) pairs benchmark repeats from
the same GPU type and workload. It reports the median and the observed
minimum and maximum. The median is the middle observed value when the runs
are sorted. The range shows variation across those runs. A drop from 80%
accuracy to 78% would be a change of minus 2 percentage points. Those
numbers illustrate the calculation.

**What went wrong.** Colab passed its notebook plotting backend to the
report subprocess. Matplotlib rejected it during import. We selected Agg,
which writes PNG files without a display, and reran the report using the
evaluation files already saved on Drive. The analyzer now sets this backend
before importing Matplotlib.

**Verification.** The Tesla T4 run scored all 2,376 ARC-Easy v1.0 test questions
with zero worked examples. FP16 scored 76.73% and GPTQ scored 73.40%, a
difference of −3.32 percentage points (GPTQ minus FP16, calculated before
rounding). The report generated `arc-easy.csv`, `arc-easy.png`,
`benchmark-summary.csv`, and `t4-performance.png` from saved results.

## Step 08 — Run the CPU service in Kubernetes

**What we built.** [kind](https://kind.sigs.k8s.io/) runs a small Kubernetes
cluster inside Docker. Our cluster has one node. A Pod is the running unit
for a container. We created one Pod for the FastAPI gateway and one for
llama.cpp. A Deployment keeps the requested number of Pods running.
A Service gives clients a stable address even when a Pod is replaced.
The gateway reaches the model server by its Service name, and a local
port-forward lets us call the gateway from WSL.

**Why.** The [kind template](infra/kind/cluster-template.yaml) mounts the WSL
model directory into the Docker node. The
[model Deployment](infra/k8s/llama-cpp.yaml) mounts the GGUF file from that
node into the Pod. Both mounts are read-only. This keeps the weights in
one place and lets the same image run with a separately supplied model.
The [deployment script](scripts/deploy-local.sh) checks the model path and
its checksum before loading the gateway image into kind.

Kubernetes uses a startup probe to give llama.cpp time to load. A liveness
probe checks whether the gateway process is healthy. A readiness probe
checks whether the configured model can serve requests. The gateway can
stay healthy during a model outage and become ready again when the model
returns. We kept one replica of each service to limit laptop resource use.

**Verification.** Both Pods became ready and the CPU model generated text
through the gateway Service. After deleting the gateway Pod, a replacement
became ready in 12 seconds in this test. A separate rollout restart passed.
With the model scaled to zero, the gateway returned 200 for health, 503 for
readiness, and 502 for generation. Restoring the model made the gateway
ready again. The [kind runbook](README.md#run-cpu-inference-in-kind) has
the commands to reproduce the deployment and recovery checks.

## Step 09 — Watch the gateway with Prometheus and Grafana

**What we built.** The gateway exposes counters, a latency histogram, and
gauges at `/metrics`. Prometheus visits that endpoint every five seconds
and stores samples. Grafana queries Prometheus and draws the
[dashboard](infra/grafana/definitions/quantserve.json). Compose and kind
share the same scrape and provisioning files.

**Why.** A counter tracks a total that rises until the process restarts.
Prometheus uses changes in request counts to estimate request rate and
the fraction of server errors. A histogram counts requests in timing
buckets. Grafana estimates P50 and P95 latency from those buckets.
A gauge can rise or fall, so it fits the number of requests in flight
and backend readiness. The gateway's bounded scrape-time probe lets
readiness change even when nobody is sending generation requests.

Metric labels use the method, the route template, and the HTTP status.
These have few possible values, which limits the number of time series.
Each prompt and request ID is unique and would create too many series.
The kind metrics Service keeps scraping a running gateway during a model
outage, including when that gateway is excluded from inference traffic.

**Verification.** In Compose, eight successful generation requests took
the Prometheus counter from 0 to 8. It sampled up to four requests in flight.
Grafana returned data for all five panel queries from that run.
The kind run also recorded eight successful requests and sampled four in
flight. Grafana returned values for all five panels through its data source
API. During a controlled llama.cpp outage, the scrape target remained UP
while the readiness gauge fell to zero. Restoring the model made the
gateway ready again.

## Step 10 — Run regression checks automatically

**What we built.** [GitHub Actions](.github/workflows/ci.yml) runs the same
checks when code is proposed in a pull request or pushed to `main`. One
job checks Python and runs tests. A second job validates deployment files,
builds the gateway container, and starts it briefly to check its health.

**Why.** CI means continuous integration. It gives changes a repeatable
check before we rely on them. An HTTP stub gives the gateway predictable
responses and can simulate a timeout or upstream error. That makes failure
tests fast. The CI container starts without model weights and should
report that it is healthy but unready. The real CPU smoke test still runs
locally because it checks the actual model, network, and deployment.

The workflow uses read-only repository access. It caches pip downloads,
builds the gateway image on the runner, and leaves the raw experiment
results on Drive. Notebook outputs are cleared so a Git checkout stores
the cells without embedding results or logs.
