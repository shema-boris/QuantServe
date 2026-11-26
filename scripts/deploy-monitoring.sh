#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
config="$root/logs/kind-kubeconfig"
if [[ ! -r "$config" ]]; then
    printf 'Run scripts/deploy-local.sh before deploying monitoring.\n' >&2
    exit 1
fi
kube=(kubectl --kubeconfig "$config")
"${kube[@]}" create configmap quantserve-prometheus \
    --from-file=prometheus.yml="$root/infra/prometheus/prometheus.yaml" \
    --dry-run=client -o yaml | "${kube[@]}" apply -f -
"${kube[@]}" create configmap quantserve-grafana \
    --from-file="$root/infra/grafana/datasources/prometheus.yaml" \
    --from-file="$root/infra/grafana/dashboards/provider.yaml" \
    --from-file="$root/infra/grafana/definitions/quantserve.json" \
    --dry-run=client -o yaml | "${kube[@]}" apply -f -
"${kube[@]}" apply -f "$root/infra/k8s/monitoring/stack.yaml"
"${kube[@]}" rollout restart deployment/quantserve-prometheus deployment/quantserve-grafana
"${kube[@]}" rollout status deployment/quantserve-prometheus --timeout=240s
"${kube[@]}" rollout status deployment/quantserve-grafana --timeout=240s
