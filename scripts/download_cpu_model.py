"""Download the official Qwen Q4_K_M model to the repository's models directory."""

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
FILENAME = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
REVISION = "6dd44a1"


def main() -> None:
    models_dir = Path(__file__).resolve().parents[1] / "models"
    path = hf_hub_download(
        repo_id=REPO_ID, filename=FILENAME, revision=REVISION, local_dir=models_dir
    )
    print(path)


if __name__ == "__main__":
    main()
