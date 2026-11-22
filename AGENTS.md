QuantServe repository instructions for Codex
Mission
Build QuantServe: a reproducible small-LLM inference, GPTQ quantization, benchmarking, and observable local deployment project. Follow IMPLEMENTATION_PLAN.md in order. Complete one numbered step per request. Do not implement later steps without explicit instruction.
Environment and non-negotiable architectural boundaries
- Developer machine: Windows + WSL2 (Ubuntu), VS Code opened in WSL, Docker Desktop with WSL integration, no NVIDIA GPU.
- GPU experiments: Google Colab T4 or A100; Qwen/Qwen2.5-1.5B-Instruct; FP16 baseline vs our own GPTQ W4A16 (INT4 weights); vLLM. T4/A100 measurements are never pooled.
- Local inference: llama.cpp HTTP server on CPU with Qwen/Qwen2.5-0.5B-Instruct-GGUF Q4_K_M. This is not the custom GPTQ model. Serve it with Docker Compose, then deploy it behind the same gateway inside kind.
- API: FastAPI is a thin HTTP gateway over an OpenAI-compatible /v1/chat/completions backend; it must not load model weights itself. Backend address, backend model ID, credentials and timeouts come from environment/configuration.
- Local mock HTTP backend is for automated tests only, never for performance claims or the final live local demo.
- No direct public laptop-to-Colab endpoint is needed. On Colab, run vLLM and the gateway in the same runtime and benchmark them locally.
Development conventions
- Target a stable Python release supported by required packages (begin with Python 3.11 for the gateway); isolate GPU dependencies from API dependencies. Verify actual compatibility before pinning versions.
- Write normal Python modules/scripts; Colab notebooks only install dependencies, clone/sync the repository, and call scripts.
- Keep configurations versioned, large model weights and secrets out of git. Use .env.example, .gitignore, .gitattributes (LF for *.sh).
- Use type hints; Pydantic validation; httpx.AsyncClient with connection pooling; careful timeout/error mapping; asyncio concurrency safety. No synchronous requests on the FastAPI event loop.
- Prometheus labels must be low-cardinality. Never log raw prompts, secrets, user identifiers, or model outputs by default.
- Healthy API process (/healthz) and ready backend (/readyz) are different states. /metrics exposes HTTP/Prometheus metrics. /v1/generate is the stable public JSON contract.
- Prefer a reusable backend adapter over separate gateway logic for vLLM and llama.cpp. Discover backend's actual model ID from /v1/models if necessary, or set explicitly.
- Avoid brittle CLI assumptions: inspect --help for the versions actually installed, especially vLLM, LLM Compressor, and llama.cpp. Never invent flags or dependency version combinations.
- Use pytest, ruff, and httpx/ASGI transport for local tests. Tests must not download models or require a GPU. Include backend-HTTP-stub integration tests and failure-path tests.
Experiment integrity
- FP16 and INT4 must use the same base model revision, tokenizer, inference engine version, GPU type, prompt dataset, input/output budgets, decoding settings, workload and warmup.
- Do not compare CPU and GPU inference numbers as a quantization speedup; do not compare T4 runs with A100 runs as if hardware matched.
- Persist each benchmark run promptly to a unique result path: model variant + GPU + workload + concurrency/request-rate + repetition + timestamp/run ID. Record metadata and logs. Never overwrite successful runs; support resume.
- Distinguish checkpoint size, idle loaded GPU memory, and peak VRAM during serving. GPU memory sampler must be documented as sampled or exact and have unambiguous measurement boundaries.
- Quantization success requires reloading the new checkpoint in vLLM and generating a valid response, not just writing a directory.
- Never fabricate measurements, claims, screenshots, performance improvements or test results. Label missing values TBD.
Work protocol for every request
1. Read AGENTS.md, IMPLEMENTATION_PLAN.md, and relevant existing code.
2. Summarize the goal and files to edit, then implement only the requested step.
3. Add tests; execute relevant available commands. Do not claim a GPU, WSL, Docker, or Kubernetes command passed unless you actually ran it.
4. Report: changed files, commands executed, pass/fail results, limitations, exact manual verification commands, and any updates needed in the plan.
5. Mark step complete in IMPLEMENTATION_PLAN.md only if its stated acceptance conditions were verified; otherwise leave it incomplete and describe the blocker.
6. Do not replace failing tests with weaker tests or unrelated mocks; fix underlying issues where possible.
Definition of done
A complete project includes: functional FP16 and custom GPTQ vLLM serving, paired GPU benchmarks and quality evaluation, functional real CPU llama.cpp serving locally, both gateway and CPU model deployed in kind, metrics/dashboards, CI, a reproducible report, and a documented limitations section.