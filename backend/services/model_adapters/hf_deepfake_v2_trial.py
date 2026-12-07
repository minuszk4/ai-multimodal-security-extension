"""Local-only Hugging Face ViT trial adapter; never selected unless configured."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


MODEL_REPO = "prithivMLmods/Deep-Fake-Detector-v2-Model"
MODEL_REVISION = "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093"


class HFDeepfakeV2TrialAdapter:
    """Experimental adapter for testing the ViT checkpoint through the extension API."""

    def __init__(
        self,
        model_dir: str | Path,
        model_name: str = "hf_deepfake_v2_trial",
        model_version: str | None = None,
        threshold: float = 0.5,
        max_faces: int = 10,
        batch_size: int = 4,
        cpu_threads: int = 4,
    ) -> None:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.model_name = model_name
        self.model_version = model_version or f"hf-vit-base-patch16-224-trial@{MODEL_REVISION[:7]}"
        self.threshold = float(threshold)
        self.max_faces = max(1, min(int(max_faces), 10))
        self.batch_size = max(1, int(batch_size))
        self.cpu_threads = max(1, int(cpu_threads))
        self._torch = None
        self._processor = None
        self._model = None
        self._device = None
        self._fake_id: int | None = None
        self._labels: dict[int, str] = {}
        self._error: str | None = None

    def _load_model(self) -> ModelInfo:
        if self._model is not None:
            return self._model_info()
        required = (self.model_dir / "config.json", self.model_dir / "preprocessor_config.json",
                    self.model_dir / "model.safetensors")
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self._error = "Local Hugging Face files are missing: " + ", ".join(missing)
            return ModelInfo(configured=False, loaded=False, version=self.model_version, error=self._error)
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            torch.set_num_threads(self.cpu_threads)
            self._torch = torch
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._processor = AutoImageProcessor.from_pretrained(
                str(self.model_dir), local_files_only=True, trust_remote_code=False,
            )
            self._model = AutoModelForImageClassification.from_pretrained(
                str(self.model_dir), local_files_only=True, use_safetensors=True,
                trust_remote_code=False,
            ).to(self._device).eval()
            raw_labels = self._model.config.id2label
            self._labels = {int(index): str(label) for index, label in raw_labels.items()}
            fake_ids = [index for index, label in self._labels.items()
                        if any(word in label.casefold() for word in ("fake", "manipulated", "synthetic"))]
            if len(fake_ids) != 1:
                raise ValueError(f"Expected one fake class in id2label, got {self._labels}")
            self._fake_id = fake_ids[0]
            self._error = None
            return self._model_info()
        except Exception as exc:
            self._processor = self._model = self._torch = None
            self._device = None
            self._error = f"Hugging Face ViT trial model could not be loaded: {str(exc)[:240]}"
            return ModelInfo(configured=True, loaded=False, version=self.model_version, error=self._error)

    def _model_info(self) -> ModelInfo:
        return ModelInfo(
            configured=True,
            loaded=self._model is not None,
            version=self.model_version,
            error=self._error,
            model_details=[{
                "runtime": "PyTorch Transformers",
                "repository": MODEL_REPO,
                "revision": MODEL_REVISION,
                "local_only": True,
                "artifact": str(self.model_dir / "model.safetensors"),
                "architecture": "ViT-Base/16",
                "input_size": [224, 224],
                "labels": self._labels,
                "fake_label_id": self._fake_id,
                "device": str(self._device) if self._device is not None else None,
                "threshold": self.threshold,
                "threshold_status": "UNVALIDATED_TRIAL_THRESHOLD",
                "grad_cam_available": False,
            }],
        )

    def load_model(self) -> ModelInfo:
        return self._load_model()

    def validate_model(self) -> ModelInfo:
        return self._load_model()

    def get_model_info(self) -> ModelInfo:
        return self._load_model()

    def predict(self, image: Any) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self._load_model()
        if not info.loaded:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR if info.configured else PipelineStatus.MODEL_NOT_CONFIGURED,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={"model_version": self.model_version, "model": info.model_dump(mode="json")},
            )

        try:
            from PIL import Image
            from services.face_detector import detect_and_crop_faces

            faces = detect_and_crop_faces(image, crop_size=380, max_faces=self.max_faces)
            if not faces:
                return NormalizedPrediction(
                    status=PipelineStatus.NO_DATA,
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                    metadata={"model_version": self.model_version, "face_detected": False,
                              "no_data_reason": "RetinaFace did not find a usable face."},
                )

            rows: list[dict[str, Any]] = []
            max_fake_score = -1.0
            representative: dict[str, Any] | None = None
            with self._torch.inference_mode():
                for offset in range(0, len(faces), self.batch_size):
                    batch = faces[offset:offset + self.batch_size]
                    pil_images = [Image.fromarray(crop.astype(np.uint8), mode="RGB") for crop, _ in batch]
                    inputs = self._processor(images=pil_images, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(self._device)
                    logits = self._model(pixel_values=pixel_values).logits
                    probabilities = self._torch.softmax(logits, dim=-1).cpu().numpy()
                    for (crop, bbox), probability in zip(batch, probabilities):
                        fake_score = float(probability[self._fake_id])
                        row = {
                            "face_index": len(rows) + 1,
                            "face_bbox": list(map(int, bbox)),
                            "deepfake_score": round(fake_score * 100.0, 1),
                            "classification": "DEEPFAKE" if fake_score >= self.threshold else "AUTHENTIC",
                            "grad_cam_available": False,
                        }
                        rows.append(row)
                        if fake_score > max_fake_score:
                            max_fake_score = fake_score
                            representative = row

            assert representative is not None
            score = float(representative["deepfake_score"])
            is_fake = max_fake_score >= self.threshold
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification="DEEPFAKE" if is_fake else "AUTHENTIC",
                score=score,
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={
                    "model_version": self.model_version,
                    "inference_runtime": "PyTorch Transformers",
                    "device": str(self._device),
                    "input_size": [224, 224],
                    "face_detected": True,
                    "face_count": len(rows),
                    "face_bbox": representative["face_bbox"],
                    "face_findings": rows,
                    "grad_cam_available": False,
                    "threshold": self.threshold,
                    "threshold_status": "UNVALIDATED_TRIAL_THRESHOLD",
                    "score_note": "Softmax score is uncalibrated and is not a probability of deception.",
                },
                explanation=[{
                    "name": "Hugging Face ViT experimental output",
                    "evidence": ["Grad-CAM is unavailable for this trial adapter; the displayed score is the model softmax output."],
                    "method": "Classifier output",
                    "contribution_scale": "uncalibrated_model_score",
                }],
                explanation_method="Classifier output (Grad-CAM unavailable)",
            )
        except Exception as exc:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={"model_version": self.model_version},
                explanation=[{"code": "INFERENCE_ERROR", "message": str(exc)[:240]}],
            )
