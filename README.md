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
