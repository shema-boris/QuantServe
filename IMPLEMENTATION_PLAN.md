QuantServe — Codex implementation plan
This file is the source of truth for building QuantServe in VS Code + WSL2. Read AGENTS.md first. One step per Codex session or request; do not skip a gate. Checkboxes are to be checked only after actual verification. Last updated: 2026-11-21.
0. Scope, environments, and invariants
Research track (Colab GPU): Qwen/Qwen2.5-1.5B-Instruct, exact revision recorded; vLLM FP16; custom GPTQ W4A16 (4-bit weights, 16-bit activations) via LLM Compressor; comparable GPU benchmarks and ARC-Easy; optional WikiText perplexity. T4 and A100 experiments are distinct strata, never pooled.

Engineering track (Windows laptop with WSL2, no NVIDIA GPU): one FastAPI API gateway, llama.cpp CPU server with Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf, Docker Compose, kind, Prometheus, Grafana, GitHub Actions. Use an HTTP mock only in unit/CI tests. Local CPU model is not our custom GPU GPTQ model; never compare these as a before/after.

No public Colab access: run vLLM and gateway within the same Colab runtime and load-test loopback directly. Results saved to persistent Drive or equivalent; all experiment scripts versioned in the repository.

API contract (do not change without versioning):
- POST /v1/generate request { "prompt": "Explain a CPU cache", "max_tokens": 128, "temperature": 0.0 }; validate nonempty prompt, max_tokens reasonable range, temperature finite 0..2. Return { "text": "...", "model": "...", "usage": { "prompt_tokens": 0, "completion_tokens": 0 } } with actual backend usage if returned; do not invent counts.
- GET /healthz indicates the gateway process is alive, independent of model availability.
- GET /readyz checks the configured backend is reachable and ready. Return 503 if unavailable.
- GET /metrics provides Prometheus-formatted metrics. healthz and metrics should not pollute inference request metrics.
- Gateway sends POST {BACKEND_BASE_URL}/v1/chat/completions using configurable BACKEND_MODEL, parses choices[0].message.content and usage, handles 4xx/5xx, connection failures, timeouts and malformed backend responses. No model weights inside the gateway. BACKEND_API_KEY optional.
- Plan HTTP statuses: invalid request 422; unavailable/unhealthy upstream 502 or 503; upstream timeout 504; optional locally enforced overload 429 in stretch task. Log a request ID and metadata, not prompt content.
Desired repository layout (create gradually, not all as empty placeholders):
quantserve/
  AGENTS.md  IMPLEMENTATION_PLAN.md  README.md  pyproject.toml
  .gitignore  .gitattributes  .env.example
  src/quantserve/
    __init__.py
    api/{__init__.py,main.py,schemas.py,settings.py,backend.py,metrics.py}
    gpu/{__init__.py,server.py,quantize.py,bench.py,accuracy.py,analyze.py,metadata.py}
  configs/{baseline.yaml,gptq.yaml,benchmark.yaml}
  colab/{01_baseline.ipynb,02_quantize.ipynb,03_benchmark.ipynb}
  docker/{Dockerfile.api,compose.yaml}
  infra/{kind/,k8s/,prometheus/,grafana/}
  scripts/{download_cpu_model.py,deploy-local.sh,smoke_test.py}
  tests/{test_api.py,test_backend.py,test_settings.py,test_metrics.py,test_gpu_config.py}
  .github/workflows/ci.yml
  results/  models/  logs/   # git-ignored, except optional .gitkeep
  reports/{results.md,plots/}
Rules for dependency versions
Gateway environment: Python 3.11 and gateway/dev packages. Colab GPU environment: use whatever Python/PyTorch/CUDA/vLLM/LLM Compressor set is verified compatible with assigned GPU. Do not install giant CUDA dependencies locally. Pin after verifying working installs, then record versions in experiment manifests; test that GGUF server tags actually exist before pinning image digests.
Step 00 — Windows / WSL2 / VS Code sanity check
Do yourself first (outside Codex): In an Administrator PowerShell, use wsl --install -d Ubuntu if Ubuntu/WSL2 is not already present; reboot if required. Install Docker Desktop and enable Settings → Resources → WSL Integration for Ubuntu. Install VS Code with WSL extension and Codex extension. Open Ubuntu, work under ~/projects/quantserve (not /mnt/c/...).

Ubuntu terminal:
sudo apt update
sudo apt install -y git curl build-essential python3 python3-venv python3-pip
mkdir -p ~/projects/quantserve && cd ~/projects/quantserve
code .
git --version && python3 --version && docker version && docker compose version
You should see a reachable Docker server, not just the client. If docker cannot reach the daemon, fix Docker Desktop WSL integration before proceeding. Don't install vLLM or CUDA on Windows/WSL.

Ask Codex:
Inspect the system and repository read-only. Verify Python, Git, Docker/Compose availability and current directory. Report exact versions, missing prerequisites and necessary manual Windows/WSL setup. Do not generate project code yet, install system packages, or assume Docker is functional if the daemon is inaccessible.

Gate 00: [x] WSL2 Ubuntu, Python, Git, VS Code WSL, Docker daemon and Compose verified.
Step 01 — Initialize repository, packaging, and tests
Ask Codex:
Read AGENTS.md and IMPLEMENTATION_PLAN.md. Implement Step 01 only. Set up installable Python 3.11 project using src/quantserve, pyproject.toml, runtime dependencies (fastapi, uvicorn, httpx, pydantic-settings, prometheus-client) and dev dependencies (pytest, pytest-asyncio, ruff, respx or equivalent). Create .gitignore (exclude .venv, .env, models, checkpoints, results, logs, notebook outputs), .env.example (no credentials), .gitattributes LF for shell scripts, a minimal README, src/quantserve/__init__.py, and one simple automated smoke test that imports the package. Define command entry points only when they are implemented. Do not add quantization code, Docker, GPU logic or Kubernetes. Run the tests and lint; report evidence.

Verification:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
Gate 01: [x] Package installs; unit test passes; lint passes; only planned files were created.
Step 02 — Build FastAPI gateway and backend adapter
Ask Codex:
Implement Step 02 only. Build the API contract at the top of this plan using FastAPI and Pydantic. Provide Settings for BACKEND_BASE_URL, BACKEND_MODEL, BACKEND_API_KEY, connect/read/write timeouts, and other required config. Use an app-lifespan-managed httpx.AsyncClient (pooled, nonblocking), a small backend adapter for OpenAI-compatible chat completions and a strict response parser. Implement /v1/generate, /healthz, /readyz, /metrics. Ensure /readyz really checks upstream readiness and does not return 200 because the gateway is alive. Map upstream timeouts, 5xx/connection issues, and invalid JSON into documented error responses; don't expose secrets or prompts in logs. Tests must use an HTTP stub and assert success, validation 422, timeout 504, upstream failure, malformed response, readiness, and simple metrics output. No model download, no Docker, no GPU code. Run pytest and Ruff.

Verification:
python -m pytest -q
python -m ruff check .
python -m uvicorn quantserve.api.main:app --host 127.0.0.1 --port 8000
# In second terminal:
curl -i http://127.0.0.1:8000/healthz
curl -i http://127.0.0.1:8000/readyz
Before a backend starts, expected /healthz=200 and /readyz=503. Implement meaningful low-cardinality request histograms/counters; metrics can be refined in Step 09.

Gate 02: [x] Request/response contract and negative-path tests pass; health/readiness semantics correct; no synchronous backend HTTP calls.
Step 03 — Run real CPU inference with llama.cpp and Docker Compose
Ask Codex:
Implement Step 03 only. Add scripts/download_cpu_model.py using Hugging Face Hub to download the exact official Qwen/Qwen2.5-0.5B-Instruct-GGUF file qwen2.5-0.5b-instruct-q4_k_m.gguf to local git-ignored models/. Implement Dockerfile for FastAPI and docker/compose.yaml with gateway and ghcr.io/ggml-org/llama.cpp:server CPU container. Mount the GGUF read-only. Choose a valid tested llama-server command for the pinned image, exposing port 8080 inside Compose, binding host safely. Configure BACKEND_BASE_URL=http://llama-cpp:8080, match the actual backend model ID (query /v1/models if needed), and ensure startup waits for model load. Set conservative threads/context and enough time for CPU generation. Add scripts/smoke_test.py that calls /healthz, /readyz, and /v1/generate and prints model output; it MUST fail if model output is absent. Document downloads, RAM needs, commands, teardown, expected output, and how to diagnose slow startup. Do not introduce GPU quantization or Kubernetes yet. Run available build/compose tests; be honest if unavailable.

Operator commands (adjust -f and service names to the implementation):
python scripts/download_cpu_model.py

docker compose -f docker/compose.yaml up --build -d

docker compose -f docker/compose.yaml ps

docker compose -f docker/compose.yaml logs --tail=100 llama-cpp

python scripts/smoke_test.py --url http://127.0.0.1:8000

# cleanup:
docker compose -f docker/compose.yaml down
Gate 03: [x] API actually returns generated text from llama.cpp (not a mock); no model weights in the gateway image; local image startup and teardown documented.
Step 04 — Colab: real FP16 vLLM serving, thin notebook
Ask Codex (in VS Code):
Implement Step 04 only. Add src/quantserve/gpu/server.py with a reusable CLI to launch vllm serve using subprocess.Popen in the background. Pass model, served-model-name, dtype, host, port, context length and logs via validated args/config. Poll vLLM /health (or verified readiness endpoint) until ready, with timeout and clear process/log failure messages; always terminate the child process on cleanup. Add an opt-in --dry-run command builder test runnable without GPU. Add a thin Colab notebook that clones/updates repo, installs pinned compatible GPU deps as verified on Colab, runs the CLI, then calls a local API smoke test. Avoid long-running blocking shell cells. Keep all substantive logic in Python modules. Document that GPU installs and successful inference must be executed by me in Colab; do not claim they work merely from local tests.

Colab operator checklist:
1. Open colab/01_baseline.ipynb, enable GPU runtime, inspect !nvidia-smi and !python --version.
2. Clone repo and check out a known commit. Install GPU-specific requirements using a version combination actually supported by the assigned runtime; restart runtime if the wheel requires it.
3. Launch baseline model Qwen/Qwen2.5-1.5B-Instruct in FP16, --max-model-len 2048, served model ID quantserve on port 8001; keep logs.
4. Probe http://127.0.0.1:8001/health and /v1/models; make an actual chat-completion request.
5. Start gateway on port 8000 with BACKEND_BASE_URL=http://127.0.0.1:8001; send /v1/generate to gateway, compare backend output and contract.
6. Record GPU name, device memory, CUDA, torch/vLLM versions, code commit and model revision. Save smoke output outside Git.
Gate 04: [x] Real FP16 response direct from vLLM and via gateway on Colab; server starts without blocking the notebook; process cleaned up; metadata captured.
Step 05 — Colab: custom GPTQ W4A16 checkpoint
Ask Codex:
Implement Step 05 only. Create configs/gptq.yaml and src/quantserve/gpu/quantize.py CLI. Use LLM Compressor's supported oneshot GPTQ flow and GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]) or the equivalent API in our verified pinned release. Use 128 fixed-seed calibration samples and 512-token context initially, applying Qwen's chat template; keep validation/evaluation samples distinct. Implement checkpoint output directory validation, metadata manifest, resumption/overwrite safeguards, and clear out-of-memory failure guidance. Add lightweight config/CLI tests locally, no actual quantization in CI. The Colab notebook only calls the script. After quantization, the operator must start the actual new checkpoint in vLLM and smoke-test it via /v1/chat/completions. Do not mark done just because files were saved.

Gate 05: [x] Custom GPTQ checkpoint written, reloaded in vLLM and generated valid text; quantization metadata, checkpoint size and exact file path captured. If T4 is insufficient, record blocker and assess calibration reductions instead of silently substituting an off-the-shelf checkpoint.
Step 06 — Paired GPU inference benchmarks
Ask Codex:
Implement Step 06 only. Create a YAML experiment matrix and src/quantserve/gpu/bench.py orchestration CLI that invokes the installed version's vllm bench serve CLI with correct flags. Include model variants fp16,`gptq`; input/output token profiles 64/32, 128/128, 512/256; max concurrency 1,2,4,8 where feasible; at least three repetitions; 100 requests for initial smoke and 200+ per full benchmark where practical. Include warmup and an optional request-rate saturation sweep. Save raw benchmark JSON and a metadata sidecar for every run; unique filenames include gpu type, model variant, lengths, concurrency, repetition, timestamp or run ID. No automatic cross-GPU aggregation, no overwrite, resumable runs and immediate persistent sync after each completed run. Use the same serving engine settings/revision for both variants; stop/restart vLLM and clear GPU between variants. Add separate tests for config expansion, filenames, resume behavior, metadata and parsing on sample fake CLI output. Document how to benchmark vLLM directly and separately the FastAPI gateway overhead within the same Colab runtime. Use actual flags from vllm bench serve --help.

Benchmark control: Same GPU, tokenizer, model revision, context, vLLM version, prompt source, decoding settings, warming procedure. --request-rate inf with --max-concurrency characterizes saturated throughput; finite --request-rate describes an offered-load experiment (record achieved rates and whether requests queued). For stable fixed output lengths verify EOS-handling flags. Do not use CPU data to calculate GPU speedup. Avoid P99 significance claims with small samples.

Measure: throughput (requests/s, output tokens/s), TTFT, TPOT, P50/P95 latency, completed/error counts, idle loaded VRAM and sampled peak VRAM under workload. Record memory sampling frequency and time boundaries. Do not describe checkpoint-size reduction as VRAM reduction.

Example results location:
results/t4/gptq/in128_out128/c4/repeat02_20261121T230000Z/benchmark.json + metadata.json + logs. Save to Drive after every successful run.

Gate 06: [ ] Paired FP16/GPTQ workloads on same Colab GPU; metrics and metadata saved without overwrites; at least three repeats of selected configurations; scripts resume successfully after simulated interruption.
Step 07 — Accuracy evaluation and statistical reporting
Ask Codex:
Implement Step 07 only. Add src/quantserve/gpu/accuracy.py to run lm-evaluation-harness on FP16 and custom GPTQ variants using a backend that provides the required log-likelihood scoring (not just chat completion). Primary metric ARC-Easy accuracy (report task version, few-shot configuration, aggregation type); optional WikiText perplexity, clearly labeled as a different quality metric. For iteration allow a fixed-seed development subset, but final analysis must disclose subset size and sampling. Make evaluation settings identical across model variants. Save unedited raw outputs and metadata. Add analyze.py to generate CSV and plots with median, dispersion/ranges, throughput comparisons and accuracy difference in percentage points; separate GPU types. Unit-test analysis with small synthetic fixtures, not fabricated empirical results. No GSM8K required for MVP.

Gate 07: [ ] ARC-Easy results for both variants on a matched setup; output quality comparison and labeled plots generated from actual saved experiment files; GPU types kept separate.
Step 08 — kind Kubernetes: deploy gateway + real CPU server
Ask Codex:
Implement Step 08 only. Add a minimal single-node kind cluster and Kubernetes manifests for both gateway and CPU llama.cpp backend. The CPU model must truly generate text inside the cluster; do not replace it with a mock. Since kind nodes run in Docker, provide a robust infra/kind/cluster-template.yaml and script that resolves an absolute WSL models/ path and mounts it into the kind node using extraMounts, then mounts the node path into the llama.cpp Pod via read-only hostPath. Use conservative CPU/RAM resource requests/limits, readiness and liveness probes with suitable startup time for model loading; separate Service resources and config for API and backend. Gateway BACKEND_BASE_URL should point to the backend's Kubernetes Service DNS name. Build the gateway image, load it into kind using kind load docker-image, deploy, kubectl rollout status, port-forward the API, and run the real model smoke test. Include documented cleanup and graceful behavior when the model path is absent. Keep the replica count at 1 initially; only test 2 API replicas if available resources permit, without doubling the model server.

Suggested commands (script should implement the details):
./scripts/deploy-local.sh
kubectl get pods,svc
kubectl port-forward svc/quantserve-gateway 8000:8000
# second shell:
python scripts/smoke_test.py --url http://127.0.0.1:8000
kubectl logs deployment/quantserve-gateway --tail=100
Reliability tests: delete a gateway pod and measure replacement; deliberately make backend unavailable and verify gateway readiness/error behavior; test rollout (with conservative resource settings). Avoid claiming zero downtime without proving it. Never mount models from a Windows /mnt/c path when the WSL repository is in ~/.

Gate 08: [ ] Both Pods are real and ready; generated text returned through Kubernetes Service; gateway pod replacement and backend unavailability demonstrated.
Step 09 — Metrics, Prometheus, Grafana
Ask Codex:
Implement Step 09 only. Finalize low-cardinality Prometheus metrics in FastAPI: request count by method/route/status, duration histogram with useful bucket boundaries for CPU inference, in-flight requests, backend failures and timeouts. Exclude raw prompts, per-request IDs and response bodies from labels/logs. Supply a working Prometheus scrape configuration and provisioned Grafana datasource/dashboard. First make observability work with Docker Compose, then bring the monitoring stack into kind (or document an explicitly connected Compose monitoring plane if there is a substantive reason). Dashboard: request rate, P50/P95 gateway latency derived from histogram buckets, 5xx fraction, backend readiness and in-flight requests. Run load and show real changing metrics; no illustrative values in final report. Store dashboard JSON and provisioning files in git.

Gate 09: [ ] Prometheus target is UP, metrics change under real requests, Grafana panels show observed values, configuration reproducible from repository.
Step 10 — GitHub Actions, regression tests, and hygiene
Ask Codex:
Implement Step 10 only. Create .github/workflows/ci.yml for pull requests and pushes: Python install, Ruff, pytest, coverage/reporting if useful, lightweight HTTP-stub integration, Docker API-image build, manifests/config validation, and optional lightweight kind smoke tests using a test double. GPU experiments and full local llama.cpp CPU model download must not be required in hosted CI. Pin action major versions and minimize token permissions. Add dependency caching where safe, timeout limits, and do not publish image or results unless explicitly requested. Provide a manual operator workflow for real CPU backend smoke testing on local WSL, and describe the distinction between CI tests and full deployment tests. Inspect CI output; report actual pass/fail.

Gate 10: [ ] CI workflow runs successfully on the GitHub repository; local lint/tests and Docker build pass; test coverage of failure cases remains intact.
Step 11 — Technical report and release demonstration
Ask Codex:
Implement Step 11 only. From actual stored results, produce reports/results.md and plots: experimental design; GPU and package versions; baseline vs GPTQ paired tables for memory/TTFT/TPOT/P50/P95/throughput and ARC-Easy accuracy; charts of concurrency vs throughput and P95 latency; interpretation of any unexpected regressions; limitations. Document separate local CPU serving results and Kubernetes reliability experiments without comparing them as GPU quantization wins. Update README with architecture, quickstart, Colab steps, local kind deployment, benchmark reproduction, known limitations and a short reproducible demo script. Never fabricate any measurement: leave as TODO if missing.

Gate 11: [ ] A teammate can follow README on a similar setup; final plots trace to raw results; GPU findings are hardware-stratified; local CPU deployment demonstrated; limitations honestly documented.
Optional Step 12 — Admission control and saturation experiments (stretch)
Ask Codex:
Implement only if Steps 00–11 are verified. Add an explicit configurable max in-flight inference limit to gateway with bounded acquisition (or immediate 429/503; document policy). With CPU model under increasing offered load, measure successful requests/sec, P95 latency, timeouts, explicit rejections and recovery from backend kill. Compare same load before/after policy without hiding rejected requests. Add tests for concurrency limits and semaphore release on errors/cancellation. Do not conflate a higher success rate with a greater total admitted throughput.

Gate 12: [ ] Controlled saturation experiment reported with success/failure metrics and a documented policy tradeoff.
Suggested workflow for Codex in VS Code
1. Open the repository in a WSL VS Code window and place AGENTS.md and IMPLEMENTATION_PLAN.md at repository root.
2. Start a new Codex task with: Read AGENTS.md and IMPLEMENTATION_PLAN.md. Implement Step 01 only. Follow its acceptance criteria. Do not implement other steps. Run all applicable tests and report results.
3. Inspect the diff. Execute the verification commands personally, especially Docker, Colab, kind and Grafana where the agent may lack access.
4. Commit only once the step is validated: git add ... && git commit -m "feat: ...".
5. For the next step, ask the analogous prompt referencing the next number. For failed steps, say: The current step failed with this exact output: <log>. Diagnose root cause; fix only this step; add regression test; rerun relevant checks.
6. Never tell Codex to "finish the whole project" in one pass. Keep each milestone demonstrably working.
Primary references (check documentation of the pinned version)
- vLLM GPU support: https://docs.vllm.ai/en/latest/getting_started/installation/gpu/
- vLLM benchmark CLI: https://docs.vllm.ai/en/latest/benchmarking/cli/
- LLM Compressor GPTQ oneshot: https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/oneshot/
- llama.cpp server & Docker: https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
- Official CPU GGUF model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF
- kind: https://kind.sigs.k8s.io/
- Codex repo guidance: https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex