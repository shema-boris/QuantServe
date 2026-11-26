import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_deploy_fails_early_without_the_cpu_model(tmp_path: Path) -> None:
    finished = subprocess.run(
        ["bash", str(ROOT / "scripts/deploy-local.sh")],
        env={**os.environ, "QUANTSERVE_MODELS_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert finished.returncode == 1
    assert "Missing, empty, or unreadable model" in finished.stderr
    assert "scripts/download_cpu_model.py" in finished.stderr


def test_kind_mount_and_gateway_probes_match() -> None:
    cluster = yaml.safe_load((ROOT / "infra/kind/cluster-template.yaml").read_text())
    gateway = yaml.safe_load((ROOT / "infra/k8s/gateway.yaml").read_text())
    backend = yaml.safe_load((ROOT / "infra/k8s/llama-cpp.yaml").read_text())
    config = gateway["spec"]["template"]["spec"]["containers"][0]
    assert config["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert config["readinessProbe"]["httpGet"]["path"] == "/readyz"

    node_mount = cluster["nodes"][0]["extraMounts"][0]
    backend_spec = backend["spec"]["template"]["spec"]
    assert node_mount["readOnly"]
    assert backend_spec["containers"][0]["volumeMounts"][0]["readOnly"]
    assert Path(backend_spec["volumes"][0]["hostPath"]["path"]).parent == Path(
        node_mount["containerPath"]
    )
