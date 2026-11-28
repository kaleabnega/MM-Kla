"""Five single-model TransKla runs matched to the positional development protocol."""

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

from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits  # noqa: E402
from run_transkla_clear import (  # noqa: E402
    AUTHOR_COMMIT, AUTHOR_SOURCE_SHA256, load_author, load_lock, sha256,
    write_predictions,
)
from run_transkla_clear_ensemble import fit  # noqa: E402


SEEDS = (42, 123, 777, 2025, 3407)
METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")


def summarize(rows: list[dict]) -> dict:
    if len(rows) != len(SEEDS):
        raise ValueError("Expected one result per predefined seed")
    return {
        metric: {
            "mean": float(np.mean([row[metric] for row in rows])),
            "std": float(np.std([row[metric] for row in rows], ddof=1)),
        }
        for metric in METRICS
    }


def read_controls(root: Path, lock_hash: str, proteome_hash: str,
                  train_rows: int, validation_rows: int) -> dict[int, dict]:
    controls = {}
    for seed in SEEDS:
        path = root / f"seed_{seed}" / "multiscale_local" / "report.json"
        report = json.loads(path.read_text())
        if (report["seed"] != seed or report["ensemble_size"] != 1 or
                report["heldout_test_scored"] or report["lock_sha256"] != lock_hash or
                report["proteome_sha256"] != proteome_hash or
                report["training_rows"] != train_rows or
                report["validation_rows"] != validation_rows or
                report["decision_threshold"] != 0.5 or
                not all(metric in report["validation_metrics"] for metric in METRICS)):
            raise ValueError(f"Control report is not matched: {path}")
        controls[seed] = report["validation_metrics"]
    return controls


def run(args) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    author = load_author(args.author_source)
    partitions, proteins, manifest_hash = load_lock(args.lock, args.proteome)
    train_rows, validation_rows = partitions["train"], partitions["validation"]
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    controls = read_controls(args.control_root, lock_hash, proteome_hash,
                             len(train_rows), len(validation_rows))
    labels = np.asarray([int(row["label"]) for row in train_rows])
    groups = np.asarray([row["homology_group"] for row in train_rows])
    validation_labels = np.asarray([int(row["label"]) for row in validation_rows])
    args.output_root.mkdir(parents=True, exist_ok=False)
    results = []
    started = time.monotonic()
    for seed in SEEDS:
        train_idx, selection_idx = grouped_splits(labels, groups, seed)[0]
        if set(groups[train_idx]) & set(groups[selection_idx]):
            raise ValueError("Inner selection groups overlap training groups")
        training_seed = seed + 101
        seed_dir = args.output_root / f"seed_{seed}"
        print(f"Seed {seed}: selecting epoch on {len(selection_idx)} inner rows", flush=True)
        epoch, selection_ap = fit(
            author, proteins, [train_rows[int(i)] for i in train_idx],
            [train_rows[int(i)] for i in selection_idx], seed_dir / "selection",
            device, training_seed, 30, 5, 32, 4, min_delta=0.0,
        )
        print(f"Seed {seed}: refitting full training set for {epoch} epochs", flush=True)
        scores = fit(
            author, proteins, train_rows, validation_rows, seed_dir / "refit",
            device, training_seed, 30, 5, 32, 4, fixed_epochs=epoch,
        )
        metrics = compute_binary_metrics(validation_labels, scores, 0.5)
        write_predictions(seed_dir / "validation_predictions.csv", validation_rows, scores)
        report = {
            "model": "single TransKla, matched inner-selection and full-training refit",
            "seed": seed, "training_seed": training_seed,
            "author_commit": AUTHOR_COMMIT,
            "author_source_sha256": AUTHOR_SOURCE_SHA256,
            "lock_sha256": lock_hash, "manifest_sha256": manifest_hash,
            "proteome_sha256": proteome_hash,
            "training_rows": len(train_rows), "selection_train_rows": len(train_idx),
            "selection_rows": len(selection_idx), "validation_rows": len(validation_rows),
            "selected_epoch": epoch, "selection_auprc": selection_ap,
            "validation_metrics": metrics, "decision_threshold": 0.5,
            "ensemble_size": 1, "heldout_test_scored": False,
            "epochs_cap": 30, "patience": 5, "selection_min_delta": 0.0,
            "training": "author AdamW/EMA/warmup-cosine/augmentation; fixed-epoch refit",
        }
        (seed_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        results.append(report)
        print(f"Seed {seed} validation metrics: {metrics}", flush=True)

    with (args.output_root / "individual_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "architecture", "selected_epoch", *METRICS))
        writer.writeheader()
        for seed in SEEDS:
            control = controls[seed]
            transkla = next(row for row in results if row["seed"] == seed)
            writer.writerow({"seed": seed, "architecture": "multiscale_local",
                             "selected_epoch": "existing control",
                             **{metric: control[metric] for metric in METRICS}})
            writer.writerow({"seed": seed, "architecture": "transkla_single_matched",
                             "selected_epoch": transkla["selected_epoch"],
                             **{metric: transkla["validation_metrics"][metric]
                                for metric in METRICS}})
    control_rows = [controls[seed] for seed in SEEDS]
    transkla_rows = [report["validation_metrics"] for report in results]
    differences = [
        {metric: control[metric] - transkla[metric] for metric in METRICS}
        for control, transkla in zip(control_rows, transkla_rows)
    ]
    summary = {
        "seeds": list(SEEDS), "lock_sha256": lock_hash,
        "proteome_sha256": proteome_hash, "heldout_test_scored": False,
        "protocol": "one network per seed; inner grouped AUPRC epoch selection; full-training refit; validation threshold 0.5",
        "comparison": "multiscale minus TransKla, paired by seed; architecture-specific training recipes",
        "multiscale_local": summarize(control_rows),
        "transkla_single_matched": summarize(transkla_rows),
        "paired_differences": summarize(differences),
        "wall_seconds": time.monotonic() - started,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-source", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
