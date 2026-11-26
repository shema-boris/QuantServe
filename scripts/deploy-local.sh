#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cluster=quantserve
model=qwen2.5-0.5b-instruct-q4_k_m.gguf
models_dir="${QUANTSERVE_MODELS_DIR:-$root/models}"

if [[ ! -d "$models_dir" ]]; then
    printf 'Model directory missing: %s\nRun python scripts/download_cpu_model.py first.\n' "$models_dir" >&2
    exit 1
fi
models_dir="$(cd "$models_dir" && pwd -P)"
case "$models_dir" in
    /mnt/[a-zA-Z]|/mnt/[a-zA-Z]/*)
        printf 'Use a model directory on the WSL Linux filesystem: %s\n' "$models_dir" >&2
        exit 1 ;;
esac
if [[ ! -f "$models_dir/$model" || ! -r "$models_dir/$model" || ! -s "$models_dir/$model" ]]; then
    printf 'Missing, empty, or unreadable model: %s\nRun python scripts/download_cpu_model.py first.\n' "$models_dir/$model" >&2
    exit 1
fi
for tool in docker kind kubectl python3; do
    command -v "$tool" >/dev/null || { printf 'Required command missing: %s\n' "$tool" >&2; exit 1; }
done
docker info >/dev/null

mkdir -p "$root/logs"
kubeconfig="$root/logs/kind-kubeconfig"
umask 077
tmp="$(mktemp -d)"
trap 'rm -f -- "$tmp/cluster.yaml" "$tmp/kubeconfig"; rmdir -- "$tmp"' EXIT

if ! kind get clusters | grep -Fxq "$cluster"; then
    python3 - "$root/infra/kind/cluster-template.yaml" "$models_dir" > "$tmp/cluster.yaml" <<'PY'
import json
import sys
from pathlib import Path

template = Path(sys.argv[1]).read_text()
print(template.replace("__MODELS_PATH_JSON__", json.dumps(sys.argv[2])), end="")
PY
    kind create cluster --name "$cluster" --config "$tmp/cluster.yaml" \
        --kubeconfig "$tmp/kubeconfig" --wait 180s
fi

node="${cluster}-control-plane"
host_digest="$(sha256sum "$models_dir/$model")"
if ! node_digest="$(docker exec "$node" sha256sum "/quantserve-models/$model")" ||
   [[ "${host_digest%% *}" != "${node_digest%% *}" ]]; then
    printf 'Cluster %s does not expose the selected model. Recreate it with the intended models directory.\n' "$cluster" >&2
    exit 1
fi
kind get kubeconfig --name "$cluster" > "$tmp/kubeconfig"
install -m 600 "$tmp/kubeconfig" "$kubeconfig"
kube=(kubectl --kubeconfig "$kubeconfig")
image="quantserve-gateway:local-$(date -u +%Y%m%dT%H%M%SZ)-$$"

docker build -t "$image" -f "$root/docker/Dockerfile.api" "$root"
kind load docker-image "$image" --name "$cluster"
"${kube[@]}" apply -f "$root/infra/k8s/services.yaml" -f "$root/infra/k8s/llama-cpp.yaml"
"${kube[@]}" set image --local -f "$root/infra/k8s/gateway.yaml" "gateway=$image" -o yaml |
    "${kube[@]}" apply -f -
"${kube[@]}" rollout status deployment/quantserve-llama-cpp --timeout=360s
"${kube[@]}" rollout status deployment/quantserve-gateway --timeout=180s
"${kube[@]}" get pods,services
printf '\nForward the service: kubectl --kubeconfig %q port-forward service/quantserve-gateway 8000:8000\n' "$kubeconfig"
