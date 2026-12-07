"""Fit and evaluate a paired-score logistic fusion model.

The input CSV must contain out-of-fold train predictions and group-disjoint
calibration/test predictions from both branches. The artifact remains
READY_FOR_REVIEW unless explicit promotion gates pass.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BACKEND = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = BACKEND.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

REQUIRED_COLUMNS = {
    "sample_id", "group_id", "split", "media_count", "deepfake_score", "deepfake_score_type",
    "deepfake_model_version", "phishing_score", "phishing_score_type",
    "phishing_model_version", "page_label", "media_label", "label",
}
SPLITS = ("train", "calibration", "selection", "test")
FUSION_NAME = "paired_logistic_platt_v1"
CALIBRATION_METHOD = "Platt scaling on group-disjoint calibration split"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path, min_per_split: int) -> tuple[dict[str, list[dict]], dict[str, str], str]:
    path = path.expanduser().resolve()
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Paired predictions CSV is empty.")

    by_split = {split: [] for split in SPLITS}
    sample_ids: set[str] = set()
    group_splits: dict[str, set[str]] = {}
    deepfake_versions: set[str] = set()
    phishing_versions: set[str] = set()
    deepfake_types: set[str] = set()
    phishing_types: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        sample_id, group_id = row["sample_id"].strip(), row["group_id"].strip()
        split = row["split"].strip().casefold()
        if not sample_id or not group_id or split not in by_split:
            raise ValueError(f"Invalid sample_id, group_id, or split on CSV row {line_number}.")
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id {sample_id!r}.")
        sample_ids.add(sample_id)
        group_splits.setdefault(group_id, set()).add(split)
        try:
            df_score = float(row["deepfake_score"])
            ph_score = float(row["phishing_score"])
            media_count = int(row["media_count"])
            page_label = int(row["page_label"])
            media_label = int(row["media_label"])
            label = int(row["label"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid score or label on CSV row {line_number}.") from error
        if any(not math.isfinite(value) or not 0 <= value <= 100 for value in (df_score, ph_score)):
            raise ValueError(f"Scores must be finite values in [0,100] on CSV row {line_number}.")
        if label not in (0, 1):
            raise ValueError(f"label must be 0 or 1 on CSV row {line_number}.")
        if page_label not in (0, 1) or media_label not in (0, 1):
            raise ValueError(f"page_label and media_label must be binary on CSV row {line_number}.")
        if label != int(bool(page_label or media_label)):
            raise ValueError(f"label must equal page_label OR media_label on CSV row {line_number}.")
        if not 1 <= media_count <= 10:
            raise ValueError(f"media_count must be in [1,10] on CSV row {line_number}.")
        deepfake_versions.add(row["deepfake_model_version"].strip())
        phishing_versions.add(row["phishing_model_version"].strip())
        deepfake_types.add(row["deepfake_score_type"].strip())
        phishing_types.add(row["phishing_score_type"].strip())
        by_split[split].append({
            "sample_id": sample_id, "group_id": group_id, "deepfake_score": df_score,
            "phishing_score": ph_score, "page_label": page_label,
            "media_label": media_label, "media_count": media_count, "label": label,
        })

    overlap = {group: names for group, names in group_splits.items() if len(names) > 1}
    if overlap:
        example = next(iter(overlap.items()))
        raise ValueError(f"group_id leaks across splits (example {example[0]!r}: {sorted(example[1])}).")
    if any(len(by_split[split]) < min_per_split for split in SPLITS):
        counts = {split: len(values) for split, values in by_split.items()}
        raise ValueError(f"Each split needs at least {min_per_split} rows; got {counts}.")
    for split, values in by_split.items():
        if {item["label"] for item in values} != {0, 1}:
            raise ValueError(f"Split {split!r} must contain both labels.")
        # If the positive class contains only one threat type, two-branch fusion
        # cannot be distinguished from a single-branch classifier.
        quadrants = {(item["page_label"], item["media_label"]) for item in values}
        if quadrants != {(0, 0), (0, 1), (1, 0), (1, 1)}:
            raise ValueError(f"Split {split!r} must cover all four page/media label combinations.")
    if len(deepfake_versions) != 1 or "" in deepfake_versions:
        raise ValueError("The CSV must use exactly one non-empty Deepfake model version.")
    if len(phishing_versions) != 1 or "" in phishing_versions:
        raise ValueError("The CSV must use exactly one non-empty Phishing model version.")
    if deepfake_types != {"MODEL_SCORE_UNCALIBRATED"}:
        raise ValueError("This fusion model expects DINOv2 MODEL_SCORE_UNCALIBRATED inputs.")
    if phishing_types != {"CALIBRATED_PROBABILITY"}:
        raise ValueError("This fusion model expects calibrated Phishing probability inputs.")

    versions = {"deepfake": next(iter(deepfake_versions)), "phishing": next(iter(phishing_versions))}
    score_types = {
        "deepfake": "MODEL_SCORE_UNCALIBRATED",
        "phishing": "CALIBRATED_PROBABILITY",
    }
    return by_split, versions | {"deepfake_score_type": score_types["deepfake"],
                               "phishing_score_type": score_types["phishing"]}, sha256_file(path)


def arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[item["deepfake_score"] / 100.0, item["phishing_score"] / 100.0]
                    for item in rows], dtype=np.float64)
    y = np.asarray([item["label"] for item in rows], dtype=np.int64)
    return x, y


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray, target_fpr: float) -> float:
    negatives = max(1, int(np.sum(labels == 0)))
    candidates = sorted({0.0, 1.0, *(float(value) for value in probabilities)})
    eligible: list[tuple[float, float]] = []
    for threshold in candidates:
        predicted = probabilities >= threshold
        false_positive_rate = float(np.sum(predicted & (labels == 0))) / negatives
        true_positive_rate = float(np.sum(predicted & (labels == 1))) / max(1, int(np.sum(labels == 1)))
        if false_positive_rate <= target_fpr:
            eligible.append((true_positive_rate, threshold))
    return max(eligible, key=lambda item: (item[0], item[1]))[1]


def score_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    negatives = int(tn + fp)
    fpr_upper_95 = 1.0 if fp == negatives else float(beta.ppf(0.95, fp + 1, tn))
    return {
        "n": int(len(labels)),
        "real": int(np.sum(labels == 0)),
        "risk": int(np.sum(labels == 1)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "threshold": float(threshold),
        "accuracy": float(np.mean(predicted == labels)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "fpr": float(fp / max(1, tn + fp)),
        "fpr_upper_95": fpr_upper_95,
        "tpr": float(tp / max(1, tp + fn)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "group_disjoint": True,
    }


def comparison_metrics(rows: list[dict], probabilities: np.ndarray, threshold: float) -> dict:
    labels = np.asarray([item["label"] for item in rows], dtype=np.int64)
    metrics = score_metrics(labels, probabilities, threshold)
    branch_scores = {
        "deepfake_only": np.asarray([item["deepfake_score"] / 100 for item in rows]),
        "phishing_only": np.asarray([item["phishing_score"] / 100 for item in rows]),
        "score_max": np.asarray([max(item["deepfake_score"], item["phishing_score"]) / 100 for item in rows]),
    }
    metrics["baseline_roc_auc"] = {
        name: float(roc_auc_score(labels, scores)) for name, scores in branch_scores.items()
    }
    negative_group_alerts: dict[str, bool] = {}
    for row, probability in zip(rows, probabilities):
        if row["label"] == 0:
            group = row["group_id"]
            negative_group_alerts[group] = negative_group_alerts.get(group, False) or bool(probability >= threshold)
    negative_groups = len(negative_group_alerts)
    false_positive_groups = sum(negative_group_alerts.values())
    metrics["negative_groups"] = negative_groups
    metrics["false_positive_groups"] = false_positive_groups
    metrics["group_fpr"] = false_positive_groups / negative_groups
    metrics["group_fpr_upper_95"] = (1.0 if false_positive_groups == negative_groups else
                                     float(beta.ppf(0.95, false_positive_groups + 1,
                                                    negative_groups - false_positive_groups)))
    metrics["label_quadrants"] = {}
    for page_label in (0, 1):
        for media_label in (0, 1):
            indexes = [i for i, item in enumerate(rows)
                       if (item["page_label"], item["media_label"]) == (page_label, media_label)]
            cell = probabilities[indexes]
            metrics["label_quadrants"][f"{page_label}{media_label}"] = {
                "n": len(indexes),
                "mean_score": float(np.mean(cell)),
                "alert_rate": float(np.mean(cell >= threshold)),
            }
    metrics["media_count_strata"] = {}
    for name, lower, upper in (("1", 1, 1), ("2-3", 2, 3), ("4-10", 4, 10)):
        indexes = [i for i, item in enumerate(rows) if lower <= item["media_count"] <= upper]
        if not indexes:
            continue
        subset_labels = labels[indexes]
        metrics["media_count_strata"][name] = {
            "n": len(indexes),
            "roc_auc": float(roc_auc_score(subset_labels, probabilities[indexes]))
            if len(set(subset_labels.tolist())) == 2 else None,
        }
    return metrics


def train(args) -> dict:
    csv_path = args.predictions.expanduser().resolve()
    by_split, identity, csv_sha = load_rows(csv_path, args.min_per_split)
    x_train, y_train = arrays(by_split["train"])
    x_cal, y_cal = arrays(by_split["calibration"])
    x_selection, y_selection = arrays(by_split["selection"])
    x_test, y_test = arrays(by_split["test"])

    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)
    calibration_logits = model.decision_function(x_cal).reshape(-1, 1)
    platt = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    platt.fit(calibration_logits, y_cal)
    slope = float(platt.coef_[0, 0])
    if not math.isfinite(slope) or slope <= 0:
        raise ValueError("Platt scaling learned a non-positive slope; fusion is not safe to promote.")

    selection_probabilities = platt.predict_proba(model.decision_function(x_selection).reshape(-1, 1))[:, 1]
    threshold = choose_threshold(y_selection, selection_probabilities, args.target_fpr)
    test_logits = model.decision_function(x_test).reshape(-1, 1)
    test_probabilities = platt.predict_proba(test_logits)[:, 1]
    calibration_metrics = score_metrics(y_cal, platt.predict_proba(calibration_logits)[:, 1], threshold)
    selection_metrics = comparison_metrics(by_split["selection"], selection_probabilities, threshold)
    test_metrics = comparison_metrics(by_split["test"], test_probabilities, threshold)
    test_metrics["group_disjoint"] = True

    promoted = (
        args.promote
        and args.calibration_sampling == "representative"
        and test_metrics["roc_auc"] >= args.min_test_roc_auc
        and test_metrics["group_fpr_upper_95"] <= args.max_test_fpr
    )
    artifact = {
        "schema_version": 1,
        "strategy": FUSION_NAME,
        "validation_status": "VALIDATED" if promoted else "READY_FOR_REVIEW",
        "validation_dataset": args.dataset_id,
        "calibration_method": CALIBRATION_METHOD,
        "calibration_population": {
            "sampling": args.calibration_sampling,
            "meaning": "probability for the declared calibration cohort, not an unconditional web-wide rate",
        },
        "expected_model_versions": {
            "deepfake": identity["deepfake"], "phishing": identity["phishing"],
        },
        "expected_score_types": {
            "deepfake": identity["deepfake_score_type"],
            "phishing": identity["phishing_score_type"],
        },
        "logistic_model": {
            "intercept": float(model.intercept_[0]),
            "coefficients": [float(value) for value in model.coef_[0]],
        },
        "platt_calibrator": {"intercept": float(platt.intercept_[0]), "slope": slope},
        "threshold": float(threshold),
        "threshold_policy": {"target_selection_fpr": args.target_fpr, "selection": "maximum selection TPR under target FPR"},
        "training_data": {
            "file_name": csv_path.name,
            "sha256": csv_sha,
            "counts": {split: len(rows) for split, rows in by_split.items()},
            "unique_groups": {split: len({row["group_id"] for row in rows}) for split, rows in by_split.items()},
            "group_disjoint": True,
            "train_scores_must_be_out_of_fold": True,
            "target_definition": "label = page_label OR media_label; media_label covers selected media only",
            "media_aggregation": "maximum score over selected images, one to ten images",
        },
        "calibration_metrics": calibration_metrics,
        "selection_metrics": selection_metrics,
        "test_metrics": test_metrics,
        "promotion_gates": {
            "requested": bool(args.promote),
            "passed": bool(args.calibration_sampling == "representative"
                            and test_metrics["roc_auc"] >= args.min_test_roc_auc
                            and test_metrics["group_fpr_upper_95"] <= args.max_test_fpr),
            "min_test_roc_auc": args.min_test_roc_auc,
            "max_test_fpr": args.max_test_fpr,
            "fpr_gate_metric": "one-sided exact 95% upper bound on negative group alert rate",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    temporary.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    temporary.replace(output)
    artifact["artifact_path"] = str(output)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="CSV matching backend/data/paired_fusion_template.csv")
    parser.add_argument("--dataset-id", required=True, help="Name/version of the paired dataset")
    parser.add_argument("--output", type=Path, default=BACKEND / "models" / "fusion" / "paired_fusion.json")
    parser.add_argument("--target-fpr", type=float, default=0.05, help="Maximum page-level FPR on the selection split")
    parser.add_argument("--min-per-split", type=int, default=50)
    parser.add_argument("--min-test-roc-auc", type=float, default=0.80)
    parser.add_argument("--max-test-fpr", type=float, default=0.05)
    parser.add_argument("--calibration-sampling", choices=("representative", "case_control", "unknown"),
                        default="unknown", help="How the calibration cohort was sampled")
    parser.add_argument("--promote", action="store_true", help="Mark VALIDATED only if test gates pass; otherwise artifact stays locked")
    args = parser.parse_args()
    if not 0 < args.target_fpr < 1 or not 0 <= args.min_test_roc_auc <= 1 or not 0 <= args.max_test_fpr <= 1:
        parser.error("FPR and ROC-AUC settings must be probabilities in [0,1], with target-fpr strictly between 0 and 1.")
    result = train(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
