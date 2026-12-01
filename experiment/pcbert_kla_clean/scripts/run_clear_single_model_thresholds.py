"""Train-only grouped threshold calibration for single ESM2-context and TransKla models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model  # noqa: E402
from pcbert_kla_clean.positional_plm_global import (  # noqa: E402
    PLMGlobalMultiscalePositionalBranch,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from pcbert_kla_clean.threshold_selection import mcc_threshold  # noqa: E402
from run_clear_positional_plm_global_single import (  # noqa: E402
    MODEL_REVISION, extract_protein_bank,
)
from run_transkla_clear import (  # noqa: E402
    AUTHOR_COMMIT, AUTHOR_SOURCE_SHA256, load_author, load_lock,
)
from run_transkla_clear_ensemble import fit as fit_transkla  # noqa: E402


METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")


def read_validation_predictions(path: Path, expected_rows) -> np.ndarray:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Unexpected prediction columns: {path}")
        rows = list(reader)
    if len(rows) != len(expected_rows):
        raise ValueError(f"Validation prediction count differs: {path}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, expected) in enumerate(zip(rows, expected_rows)):
        if ((row["accession"], int(row["position_1based"]), int(row["label"])) !=
                (expected.name, expected.position, expected.label)):
            raise ValueError(f"Validation prediction identity differs at row {index}: {path}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid validation scores: {path}")
    return scores


def verify_report(path: Path, seed: int, lock_hash: str, proteome_hash: str,
                  train_count: int, validation_count: int) -> dict:
    report = json.loads(path.read_text())
    if (report["seed"] != seed or report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["training_rows"] != train_count or
            report["validation_rows"] != validation_count or
            report["decision_threshold"] != 0.5 or
            report["ensemble_size"] != 1 or report["heldout_test_scored"]):
        raise ValueError(f"Existing single-model report does not match: {path}")
    return report


def calibrate_plm(args, split, train_count, labels, groups, proteins, device,
                  output_dir: Path) -> tuple[np.ndarray, list[dict]]:
    local_tokens = sequence_tokens(split.sequences)
    bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    oof = np.full(train_count, np.nan, dtype=np.float64)
    folds = grouped_splits(labels[:train_count], groups, args.seed)
    reports = []
    for fold_number, (outer_train, held_idx) in enumerate(folds, 1):
        inner_train_local, inner_stop_local = grouped_splits(
            labels[outer_train], groups[outer_train], args.seed + fold_number,
        )[0]
        inner_train = outer_train[inner_train_local]
        inner_stop = outer_train[inner_stop_local]
        training_seed = args.seed + 100 * fold_number + 1
        print(f"ESM2 context fold {fold_number}/5: selecting epoch", flush=True)
        epoch, inner_ap = fit_model(
            local_tokens, split.records, bank, labels, inner_train, inner_stop,
            device, training_seed, 30, 5, selection_idx=inner_stop,
            model_factory=PLMGlobalMultiscalePositionalBranch,
        )
        print(f"ESM2 context fold {fold_number}/5: generating held-out scores", flush=True)
        oof[held_idx] = fit_model(
            local_tokens, split.records, bank, labels, outer_train, held_idx,
            device, training_seed, 30, 5, fixed_epochs=epoch,
            model_factory=PLMGlobalMultiscalePositionalBranch,
        )
        reports.append({"fold": fold_number, "selected_epoch": epoch,
                        "inner_auprc": inner_ap, "heldout_rows": len(held_idx)})
        print(json.dumps(reports[-1]), flush=True)
    if not np.isfinite(oof).all():
        raise FloatingPointError("Incomplete ESM2-context out-of-fold predictions")
    np.savez_compressed(output_dir / "esm2_oof_scores.npz", scores=oof,
                        labels=labels[:train_count], groups=groups)
    del bank
    return oof, reports


def calibrate_transkla(args, labels, groups, train_rows, proteins, device,
                       output_dir: Path) -> tuple[np.ndarray, list[dict]]:
    author = load_author(args.author_source)
    oof = np.full(len(train_rows), np.nan, dtype=np.float64)
    folds = grouped_splits(labels, groups, args.seed)
    reports = []
    for fold_number, (outer_train, held_idx) in enumerate(folds, 1):
        inner_train_local, inner_stop_local = grouped_splits(
            labels[outer_train], groups[outer_train], args.seed + fold_number,
        )[0]
        inner_train = outer_train[inner_train_local]
        inner_stop = outer_train[inner_stop_local]
        training_seed = args.seed + 100 * fold_number + 1
        fold_dir = output_dir / f"transkla_fold_{fold_number}"
        print(f"TransKla fold {fold_number}/5: selecting epoch", flush=True)
        epoch, inner_ap = fit_transkla(
            author, proteins, [train_rows[int(i)] for i in inner_train],
            [train_rows[int(i)] for i in inner_stop], fold_dir / "selection",
            device, training_seed, 30, 5, 32, 4, min_delta=0.0,
        )
        print(f"TransKla fold {fold_number}/5: generating held-out scores", flush=True)
        oof[held_idx] = fit_transkla(
            author, proteins, [train_rows[int(i)] for i in outer_train],
            [train_rows[int(i)] for i in held_idx], fold_dir / "refit",
            device, training_seed, 30, 5, 32, 4, fixed_epochs=epoch,
        )
        reports.append({"fold": fold_number, "selected_epoch": epoch,
                        "inner_auprc": inner_ap, "heldout_rows": len(held_idx)})
        print(json.dumps(reports[-1]), flush=True)
    if not np.isfinite(oof).all():
        raise FloatingPointError("Incomplete TransKla out-of-fold predictions")
    np.savez_compressed(output_dir / "transkla_oof_scores.npz", scores=oof,
                        labels=labels, groups=groups)
    return oof, reports


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if args.seed != 42:
        raise ValueError("This exploratory run is predeclared for seed 42")
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    proteins = load_verified_proteins(args.proteome, split.records)
    partitions, transkla_proteins, manifest_hash = load_lock(args.lock, args.proteome)
    train_rows, validation_rows = partitions["train"], partitions["validation"]
    if (len(train_rows) != train_count or len(validation_rows) != len(validation_idx) or
            not np.array_equal(labels[:train_count],
                               [int(row["label"]) for row in train_rows]) or
            not np.array_equal(groups,
                               [row["homology_group"] for row in train_rows])):
        raise ValueError("The model training partitions are not identical")
    if not all((record.name, record.position, record.label) ==
               (row["accession"], int(row["position_1based"]), int(row["label"]))
               for record, row in zip(split.records, train_rows + validation_rows)):
        raise ValueError("The model site manifests are not aligned")
    report_paths = {"esm2_context": args.esm2_report, "transkla": args.transkla_report}
    existing = {
        name: verify_report(path, args.seed, lock_hash, proteome_hash,
                            train_count, len(validation_idx))
        for name, path in report_paths.items()
    }
    if (existing["esm2_context"]["esm2_revision"] != MODEL_REVISION or
            existing["transkla"]["author_commit"] != AUTHOR_COMMIT or
            existing["transkla"]["author_source_sha256"] != AUTHOR_SOURCE_SHA256):
        raise ValueError("Saved model versions differ from calibration versions")
    prediction_paths = {
        name: path.with_name("validation_predictions.csv")
        for name, path in report_paths.items()
    }
    validation_scores = {
        name: read_validation_predictions(path, split.records[validation_idx[0]:])
        for name, path in prediction_paths.items()
    }
    for name, scores in validation_scores.items():
        recomputed = compute_binary_metrics(labels[validation_idx], scores, 0.5)
        reported = existing[name]["validation_metrics"]
        if any(abs(recomputed[metric] - reported[metric]) > 1e-9 for metric in METRICS):
            raise ValueError(f"Saved validation scores do not reproduce {name} report")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    esm2_oof, esm2_folds = calibrate_plm(
        args, split, train_count, labels, groups, proteins, device, args.output_dir,
    )
    transkla_oof, transkla_folds = calibrate_transkla(
        args, labels[:train_count], groups, train_rows, transkla_proteins,
        device, args.output_dir,
    )
    result = {
        "seed": args.seed, "selection_metric": "MCC", "threshold_source": "protein-grouped five-fold out-of-fold training predictions",
        "final_predictors": "one independently refitted network per architecture",
        "lock_sha256": lock_hash, "manifest_sha256": manifest_hash,
        "proteome_sha256": proteome_hash, "heldout_test_scored": False,
        "training_rows": train_count, "validation_rows": len(validation_idx),
        "models": {}, "wall_seconds": time.monotonic() - started,
    }
    for name, oof, fold_reports in (
        ("esm2_context", esm2_oof, esm2_folds),
        ("transkla", transkla_oof, transkla_folds),
    ):
        threshold, oof_mcc = mcc_threshold(labels[:train_count], oof)
        scores = validation_scores[name]
        selected_metrics = compute_binary_metrics(labels[validation_idx], scores, threshold)
        fixed_metrics = compute_binary_metrics(labels[validation_idx], scores, 0.5)
        for metric in ("AUPRC", "AUC"):
            if selected_metrics[metric] != fixed_metrics[metric]:
                raise AssertionError("Threshold changed ranking metrics")
        result["models"][name] = {
            "threshold": threshold, "oof_mcc_at_selected_threshold": oof_mcc,
            "validation_fixed_0_5": fixed_metrics,
            "validation_train_selected_threshold": selected_metrics,
            "folds": fold_reports,
            "saved_single_model_report_sha256": sha256(report_paths[name]),
            "saved_single_model_predictions_sha256": sha256(prediction_paths[name]),
        }
    result["validation_esm2_minus_transkla"] = {
        metric: {
            "fixed_0_5": (result["models"]["esm2_context"]["validation_fixed_0_5"][metric] -
                          result["models"]["transkla"]["validation_fixed_0_5"][metric]),
            "train_selected_threshold": (
                result["models"]["esm2_context"]["validation_train_selected_threshold"][metric] -
                result["models"]["transkla"]["validation_train_selected_threshold"][metric]
            ),
        }
        for metric in METRICS
    }
    result["wall_seconds"] = time.monotonic() - started
    (args.output_dir / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--author-source", type=Path, required=True)
    parser.add_argument("--esm2-report", type=Path, required=True)
    parser.add_argument("--transkla-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
