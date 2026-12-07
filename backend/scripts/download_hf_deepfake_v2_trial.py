"""Download the pinned Hugging Face detector files for local extension trials."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REPO_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
REVISION = "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093"
MODEL_SHA256 = "88ac0939285009e3700cfc9b9a0912b14b092d200ef0df86efe4f2cf190ea4de"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "moduleDeepfake" / "weights" / "hf_deepfake_v2_trial"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Local model directory (weights are excluded from Git).")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=str(output),
        allow_patterns=list(FILES),
    )

    missing = [name for name in FILES if not (output / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Hugging Face snapshot is incomplete: {missing}")
    actual_sha256 = sha256(output / "model.safetensors")
    if actual_sha256 != MODEL_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 does not match the pinned model revision: "
            f"expected {MODEL_SHA256}, got {actual_sha256}"
        )

    provenance = {
        "repository": REPO_ID,
        "revision": REVISION,
        "license": "apache-2.0",
        "architecture": "ViT-Base/16 image classification",
        "input_size": [224, 224],
        "labels": {"0": "Realism", "1": "Deepfake"},
        "model_file": "model.safetensors",
        "model_sha256": actual_sha256,
        "evaluation_status": "EXTERNAL_EXPERIMENT_ONLY_UNVALIDATED",
        "grad_cam_available": False,
    }
    (output / "local_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Downloaded and verified {REPO_ID}@{REVISION}")
    print(f"Model directory: {output}")
    print(f"model.safetensors SHA-256: {actual_sha256}")
    print("Trial status: external experiment only; this does not replace the thesis DINOv2 model.")


if __name__ == "__main__":
    main()
