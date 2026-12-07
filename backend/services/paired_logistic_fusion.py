"""Calibrated late fusion for paired Deepfake and Phishing model outputs.

The strategy is opt-in. It refuses branch types/model versions that differ from
the paired validation artifact and refuses artifacts that have not passed the
training script's held-out checks and explicit promotion step.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from config import get_settings
from schemas.explanations import BranchScore, ExplanationItem, FusionStrategyResult
from schemas.model import ScoreType


class PairedLogisticFusionStrategy:
    name = "paired_logistic_platt_v1"

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        self.artifact_path = Path(artifact_path or get_settings().fusion_artifact_path).expanduser().resolve()
        if not self.artifact_path.is_file():
            raise FileNotFoundError(f"Paired fusion artifact is missing: {self.artifact_path}")
        self.artifact: dict[str, Any] = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        self._validate_artifact()

    def _validate_artifact(self) -> None:
        artifact = self.artifact
        if artifact.get("schema_version") != 1 or artifact.get("strategy") != self.name:
            raise ValueError("Paired fusion artifact schema or strategy does not match this runtime.")
        if artifact.get("validation_status") != "VALIDATED":
            raise ValueError("Paired fusion artifact is not promoted as VALIDATED.")
        if not str(artifact.get("validation_dataset", "")).strip():
            raise ValueError("Paired fusion artifact has no validation dataset identifier.")
        if artifact.get("calibration_method") != "Platt scaling on group-disjoint calibration split":
            raise ValueError("Paired fusion artifact has an unsupported calibration method.")
        if artifact.get("calibration_population", {}).get("sampling") != "representative":
            raise ValueError("Paired fusion artifact lacks a representative calibration cohort.")
        test = artifact.get("test_metrics")
        if not isinstance(test, dict) or int(test.get("n", 0)) < 1:
            raise ValueError("Paired fusion artifact has no held-out test metrics.")
        if not test.get("group_disjoint"):
            raise ValueError("Paired fusion artifact does not attest group-disjoint evaluation.")
        gates = artifact.get("promotion_gates", {})
        if not gates.get("requested") or not gates.get("passed"):
            raise ValueError("Paired fusion artifact has not passed the explicit promotion gates.")
        try:
            min_auc = float(gates["min_test_roc_auc"])
            max_fpr = float(gates["max_test_fpr"])
            test_auc = float(test["roc_auc"])
            test_fpr = float(test["fpr"])
            test_fpr_upper_95 = float(test["group_fpr_upper_95"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Paired fusion artifact is missing held-out promotion metrics.") from error
        if not (math.isfinite(min_auc) and math.isfinite(max_fpr) and math.isfinite(test_auc)
                and math.isfinite(test_fpr) and math.isfinite(test_fpr_upper_95)
                and 0 <= test_fpr <= 1 and 0 <= test_fpr_upper_95 <= max_fpr <= 1
                and test_auc >= min_auc):
            raise ValueError("Paired fusion held-out test metrics do not satisfy the promotion gates.")
        versions = artifact.get("expected_model_versions", {})
        if not all(str(versions.get(key, "")).strip() for key in ("deepfake", "phishing")):
            raise ValueError("Paired fusion artifact must bind both branch model versions.")
        score_types = artifact.get("expected_score_types", {})
        if not all(str(score_types.get(key, "")).strip() for key in ("deepfake", "phishing")):
            raise ValueError("Paired fusion artifact must bind both branch score types.")
        model = artifact.get("logistic_model", {})
        coefficients = model.get("coefficients")
        if not isinstance(coefficients, list) or len(coefficients) != 2:
            raise ValueError("Paired fusion logistic model must contain two coefficients.")
        calibration = artifact.get("platt_calibrator", {})
        values = [model.get("intercept"), *coefficients,
                  calibration.get("intercept"), calibration.get("slope"),
                  artifact.get("threshold")]
        if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in values):
            raise ValueError("Paired fusion artifact contains a non-finite model parameter.")
        if not 0.0 <= float(artifact["threshold"]) <= 1.0:
            raise ValueError("Paired fusion threshold must be within [0, 1].")
        if float(calibration["slope"]) <= 0.0:
            raise ValueError("Paired fusion calibration slope must be positive.")

    @staticmethod
    def _sigmoid(value: float) -> float:
        value = max(-60.0, min(60.0, value))
        return 1.0 / (1.0 + math.exp(-value))

    def combine(self, deepfake: BranchScore, phishing: BranchScore) -> FusionStrategyResult:
        expected_versions = self.artifact["expected_model_versions"]
        expected_types = self.artifact["expected_score_types"]
        for branch, score in (("deepfake", deepfake), ("phishing", phishing)):
            if score.branch != branch:
                raise ValueError(f"Expected {branch} branch score.")
            if score.model_version != expected_versions[branch]:
                raise ValueError(f"{branch} model version differs from the paired calibration artifact.")
            if score.score_type != expected_types[branch]:
                raise ValueError(f"{branch} score type differs from the paired calibration artifact.")
            if not math.isfinite(score.score) or not 0.0 <= score.score <= 100.0:
                raise ValueError(f"{branch} score is outside the supported range.")

        if deepfake.score_type != ScoreType.MODEL_SCORE_UNCALIBRATED.value:
            raise ValueError("This artifact expects the DINOv2 branch's uncalibrated 0–100 score.")
        if phishing.score_type != ScoreType.CALIBRATED_PROBABILITY.value:
            raise ValueError("This artifact expects the Phishing branch's calibrated probability score.")

        features = [deepfake.score / 100.0, phishing.score / 100.0]
        model = self.artifact["logistic_model"]
        raw_logit = float(model["intercept"]) + sum(
            float(coefficient) * value for coefficient, value in zip(model["coefficients"], features)
        )
        platt = self.artifact["platt_calibrator"]
        probability = self._sigmoid(float(platt["intercept"]) + float(platt["slope"]) * raw_logit)
        threshold = float(self.artifact["threshold"])
        level = "warning" if probability >= threshold else "low"
        score = round(probability * 100.0, 2)
        explanations = [
            ExplanationItem(
                id="fusion_deepfake_score", name="Điểm nhánh Deepfake", category="deepfake",
                severity="high" if deepfake.score >= 50 else "low",
                source="PAIRED_LOGISTIC_FUSION", explanation_type="fusion_input",
                feature_value=round(deepfake.score, 2),
                contribution=round(float(model["coefficients"][0]) * features[0], 6),
                contribution_scale="pre_calibration_logit",
                evidence=[f"DINOv2 + block-DCT trả điểm {deepfake.score:.2f}/100 ({deepfake.score_type})."],
            ),
            ExplanationItem(
                id="fusion_phishing_score", name="Điểm nhánh Phishing", category="phishing",
                severity="high" if phishing.score >= 50 else "low",
                source="PAIRED_LOGISTIC_FUSION", explanation_type="fusion_input",
                feature_value=round(phishing.score, 2),
                contribution=round(float(model["coefficients"][1]) * features[1], 6),
                contribution_scale="pre_calibration_logit",
                evidence=[f"Phishing trả xác suất đã hiệu chuẩn {phishing.score:.2f}/100."],
            ),
        ]
        return FusionStrategyResult(
            score=score,
            score_type=ScoreType.CALIBRATED_PROBABILITY,
            risk_level=level,
            strategy=self.name,
            validation_status="VALIDATED",
            validation_dataset=self.artifact["validation_dataset"],
            calibration_method=self.artifact["calibration_method"],
            explanation=explanations,
            recommendations=[
                "Đánh giá riêng bằng chứng của từng nhánh trước khi xử lý nội dung hoặc cung cấp thông tin cá nhân."
            ],
        )
