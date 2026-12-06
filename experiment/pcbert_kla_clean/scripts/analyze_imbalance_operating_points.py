"""Evaluate fixed top-K rankings, validation-selected thresholds, and score calibration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 123, 777, 2025, 3407)
MODELS = ("selected_site_input", "jointly_simplified", "transkla")
TOP_K = (25, 50, 100)
PRECISION_TARGETS = (0.80, 0.90)
MIN_VALIDATION_CALLS = 30


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def site_keys(rows: list[dict[str, str]]) -> list[tuple[str, int, int]]:
    return [(row["accession"], int(row["position_1based"]), int(row["label"]))
            for row in rows]


def read_scores(path: Path, expected: list[tuple[str, int, int]]) -> np.ndarray:
    rows = read_csv(path)
    if site_keys(rows) != expected or len(set(expected)) != len(expected):
        raise ValueError(f"Prediction site list differs from manifest: {path}")
    scores = np.array([float(row["score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"Invalid scores: {path}")
    return scores


def precision_recall_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> dict:
    if k > len(labels):
        raise ValueError("K exceeds cohort size")
    # Stable input order resolves tied scores without consulting labels.
    chosen = np.argsort(-scores, kind="stable")[:k]
    true_positive = int(labels[chosen].sum())
    return {"k": k, "true_positives": true_positive,
            "precision": true_positive / k,
            "recall": true_positive / int(labels.sum())}


def choose_threshold(labels: np.ndarray, scores: np.ndarray, target: float,
                     min_calls: int = MIN_VALIDATION_CALLS) -> dict | None:
    if not 0 < target <= 1 or len(labels) != len(scores):
        raise ValueError("Invalid threshold-selection input")
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), len(scores) - 1]
    calls = ends + 1
    positives = np.cumsum(ordered_labels)[ends]
    eligible = (calls >= min_calls) & (positives / calls >= target)
    if not eligible.any():
        return None
    candidates = np.flatnonzero(eligible)
    best = max(candidates, key=lambda index: (int(positives[index]), int(calls[index])))
    return {"threshold": float(ordered_scores[ends[best]]),
            "validation_calls": int(calls[best]),
            "validation_precision": float(positives[best] / calls[best]),
            "validation_recall": float(positives[best] / int(labels.sum()))}


def apply_threshold(labels: np.ndarray, scores: np.ndarray, selected: dict | None) -> dict | None:
    if selected is None:
        return None
    called = scores >= selected["threshold"]
    calls = int(called.sum())
    true_positive = int(labels[called].sum())
    return {**selected, "test_calls": calls, "test_true_positives": true_positive,
            "test_precision": true_positive / calls if calls else None,
            "test_recall": true_positive / int(labels.sum())}


def calibration(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> dict:
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("Invalid calibration input")
    bin_index = np.minimum((scores * bins).astype(int), bins - 1)
    details = []
    ece = 0.0
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        mean_score = float(scores[mask].mean()) if count else None
        observed = float(labels[mask].mean()) if count else None
        if count:
            ece += count / len(labels) * abs(mean_score - observed)
        details.append({"lower": index / bins, "upper": (index + 1) / bins,
                        "count": count, "mean_score": mean_score,
                        "observed_positive_fraction": observed})
    return {"brier": float(np.mean((scores - labels) ** 2)),
            "ece_10_equal_width": ece, "mean_score": float(scores.mean()),
            "observed_prevalence": float(labels.mean()), "bins": details}


def validation_path(args: argparse.Namespace, name: str, seed: int) -> Path:
    if name == "transkla":
        return args.transkla_root / f"seed_{seed}" / "validation_predictions.csv"
    folder = {"selected_site_input": "no_multiscale_convolutions",
              "jointly_simplified": "jointly_simplified"}[name]
    return args.ablation_root / folder / f"seed_{seed}" / "validation_predictions.csv"


def check_report(path: Path, rows: list[dict[str, str]], manifest_hash: str | None) -> dict:
    report = json.loads((path / "summary.json").read_text())
    if (report["seeds"] != list(SEEDS) or report["decision_threshold"] != 0.5 or
            report.get("rows", report.get("test_rows")) != len(rows) or
            (manifest_hash is not None and
             report.get("external_manifest_sha256") != manifest_hash)):
        raise ValueError(f"Saved prediction metadata mismatch: {path}")
    return report


def run(args: argparse.Namespace) -> dict:
    if args.output.exists():
        raise FileExistsError(args.output)
    clear_audit = json.loads(args.clear_lock.read_text())
    clear_manifest = args.clear_lock.with_name("model_manifest.csv")
    if sha256(clear_manifest) != clear_audit["output_sha256"][clear_manifest.name]:
        raise ValueError("CLEAR manifest hash mismatch")
    clear_rows = read_csv(clear_manifest)
    validation = [row for row in clear_rows if row["partition"] == "validation"]
    clear_test = [row for row in clear_rows if row["partition"] == "internal_test"]
    if (len(validation) != clear_audit["partitions"]["validation"]["rows"] or
            len(clear_test) != clear_audit["partitions"]["internal_test"]["rows"]):
        raise ValueError("CLEAR partition counts mismatch")
    external_audit = json.loads(args.external_audit.read_text())
    external_rows = {}
    for name, filename in (("kladb_1to5", "study_external_1to5.csv"),
                           ("kladb_full", "study_external_full.csv")):
        path = args.external_audit.with_name(filename)
        if sha256(path) != external_audit["output_sha256"][filename]:
            raise ValueError(f"External manifest hash mismatch: {path}")
        external_rows[name] = read_csv(path)
    cohorts = {"clear_heldout": (clear_test, args.clear_predictions, None),
               "kladb_1to5": (external_rows["kladb_1to5"], args.sample_predictions,
                               external_audit["output_sha256"]["study_external_1to5.csv"]),
               "kladb_full": (external_rows["kladb_full"], args.full_predictions,
                              external_audit["output_sha256"]["study_external_full.csv"])}
    for rows, root, manifest_hash in cohorts.values():
        check_report(root, rows, manifest_hash)
    val_keys = site_keys(validation)
    val_labels = np.array([key[2] for key in val_keys], dtype=int)
    results = {}
    for cohort, (rows, root, _) in cohorts.items():
        keys = site_keys(rows)
        labels = np.array([key[2] for key in keys], dtype=int)
        cohort_result = {"rows": len(rows), "positives": int(labels.sum()),
                         "prevalence": float(labels.mean()), "models": {}}
        for name in MODELS:
            runs = {}
            for seed in SEEDS:
                val_scores = read_scores(validation_path(args, name, seed), val_keys)
                scores = read_scores(root / f"{name}_seed_{seed}.csv", keys)
                thresholds = {str(int(target * 100)): apply_threshold(
                    labels, scores, choose_threshold(val_labels, val_scores, target))
                    for target in PRECISION_TARGETS}
                runs[str(seed)] = {"top_k": {str(k): precision_recall_at_k(labels, scores, k)
                                                  for k in TOP_K},
                                   "validation_selected_thresholds": thresholds,
                                   "calibration": calibration(labels, scores)}
            cohort_result["models"][name] = runs
        results[cohort] = cohort_result
    report = {"protocol": "Frozen scores; no test-label-based threshold selection or calibration fitting",
              "seeds": list(SEEDS), "models": list(MODELS), "top_k": list(TOP_K),
              "precision_targets": list(PRECISION_TARGETS),
              "minimum_validation_calls": MIN_VALIDATION_CALLS,
              "calibration_bins": "ten fixed equal-width bins on [0,1]",
              "clear_lock_sha256": sha256(args.clear_lock),
              "external_audit_sha256": sha256(args.external_audit),
              "cohorts": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clear-lock", "external-audit", "clear-predictions", "sample-predictions",
                 "full-predictions", "ablation-root", "transkla-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
