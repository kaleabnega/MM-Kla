"""Five-seed single-model site-skip comparison with saved matched TransKla runs."""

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
from pcbert_kla_clean.positional_plm_site_skip import PLMSiteSkipPositionalBranch  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_positional_plm_global_single import (  # noqa: E402
    METRICS, MODEL_REVISION, extract_protein_bank,
)
from run_transkla_clear import AUTHOR_COMMIT, AUTHOR_SOURCE_SHA256  # noqa: E402


SEEDS = (42, 123, 777, 2025, 3407)


def write_predictions(path: Path, records, indices, scores) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for index, score in zip(indices, scores):
            record = records[int(index)]
            writer.writerow((record.name, record.position, record.label, float(score)))


def verify_saved_run(path: Path, seed: int, architecture: str, lock_hash: str,
                     proteome_hash: str, train_count: int, validation_records,
                     validation_labels: np.ndarray) -> dict:
    report = json.loads(path.read_text())
    if (report["seed"] != seed or report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["training_rows"] != train_count or
            report["validation_rows"] != len(validation_records) or
            report["ensemble_size"] != 1 or report["decision_threshold"] != 0.5 or
            report["heldout_test_scored"] or report["selected_epoch"] < 1):
        raise ValueError(f"Saved run does not match the locked single-model protocol: {path}")
    if architecture == "site_skip":
        if ("site skip" not in report["model"] or
                report["esm2_revision"] != MODEL_REVISION):
            raise ValueError(f"Wrong site-skip architecture or ESM2 revision: {path}")
    elif architecture == "transkla":
        if (report["author_commit"] != AUTHOR_COMMIT or
                report["author_source_sha256"] != AUTHOR_SOURCE_SHA256 or
                report["epochs_cap"] != 30 or report["patience"] != 5 or
                report["selection_min_delta"] != 0.0):
            raise ValueError(f"Wrong TransKla protocol: {path}")
    else:
        raise ValueError(f"Unexpected architecture: {architecture}")
    with path.with_name("validation_predictions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Unexpected prediction columns: {path}")
        rows = list(reader)
    if len(rows) != len(validation_records):
        raise ValueError(f"Wrong validation prediction count: {path}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, record) in enumerate(zip(rows, validation_records)):
        identity = (row["accession"], int(row["position_1based"]), int(row["label"]))
        if identity != (record.name, record.position, record.label):
            raise ValueError(f"Prediction identity mismatch at row {index}: {path}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid prediction scores: {path}")
    recomputed = compute_binary_metrics(validation_labels, scores, 0.5)
    if any(abs(recomputed[metric] - report["validation_metrics"][metric]) > 1e-9
           for metric in METRICS):
        raise ValueError(f"Saved predictions do not reproduce reported metrics: {path}")
    return report


def summarize(rows: list[dict]) -> dict:
    if len(rows) != len(SEEDS):
        raise ValueError("Expected five predefined runs")
    return {
        metric: {
            "mean": float(np.mean([row[metric] for row in rows])),
            "std": float(np.std([row[metric] for row in rows], ddof=1)),
        }
        for metric in METRICS
    }


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    validation_records = [split.records[int(i)] for i in validation_idx]
    validation_labels = labels[validation_idx]
    transkla_reports = {
        seed: verify_saved_run(args.transkla_root / f"seed_{seed}" / "report.json",
                               seed, "transkla", lock_hash, proteome_hash,
                               train_count, validation_records, validation_labels)
        for seed in SEEDS
    }
    site_reports = {
        42: verify_saved_run(args.site_seed42_report, 42, "site_skip",
                             lock_hash, proteome_hash, train_count,
                             validation_records, validation_labels),
    }
    args.output_root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = sequence_tokens(split.sequences)
    bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    for seed in SEEDS[1:]:
        train_idx, selection_idx = grouped_splits(labels[:train_count], groups, seed)[0]
        if set(groups[train_idx]) & set(groups[selection_idx]):
            raise ValueError(f"Selection groups overlap training groups for seed {seed}")
        training_seed = seed + 101
        seed_dir = args.output_root / f"seed_{seed}"
        seed_dir.mkdir()
        print(f"Site-skip seed {seed}: selecting epoch", flush=True)
        epoch, selection_ap = fit_model(
            local_tokens, split.records, bank, labels, train_idx, selection_idx,
            device, training_seed, 30, 5, selection_idx=selection_idx,
            model_factory=PLMSiteSkipPositionalBranch,
        )
        print(f"Site-skip seed {seed}: refitting {train_count} training rows", flush=True)
        scores = fit_model(
            local_tokens, split.records, bank, labels, np.arange(train_count),
            validation_idx, device, training_seed, 30, 5, fixed_epochs=epoch,
            checkpoint_path=seed_dir / "model.pt",
            model_factory=PLMSiteSkipPositionalBranch,
        )
        if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
            raise FloatingPointError(f"Invalid site-skip scores for seed {seed}")
        write_predictions(seed_dir / "validation_predictions.csv",
                          split.records, validation_idx, scores)
        report = {
            "model": "single multiscale positional predictor with full-protein ESM2 and site skip",
            "seed": seed, "training_seed": training_seed,
            "esm2_model": "facebook/esm2_t30_150M_UR50D",
            "esm2_revision": MODEL_REVISION,
            "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
            "training_rows": train_count, "selection_train_rows": len(train_idx),
            "selection_rows": len(selection_idx), "validation_rows": len(validation_idx),
            "selected_epoch": epoch, "selection_auprc": selection_ap,
            "validation_metrics": compute_binary_metrics(validation_labels, scores, 0.5),
            "decision_threshold": 0.5, "ensemble_size": 1,
            "heldout_test_scored": False,
        }
        (seed_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        site_reports[seed] = verify_saved_run(
            seed_dir / "report.json", seed, "site_skip", lock_hash, proteome_hash,
            train_count, validation_records, validation_labels,
        )
        print(f"Site-skip seed {seed} metrics: {report['validation_metrics']}", flush=True)
    with (args.output_root / "individual_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "architecture", "selected_epoch", *METRICS))
        writer.writeheader()
        for seed in SEEDS:
            for architecture, report in (("site_skip", site_reports[seed]),
                                         ("transkla", transkla_reports[seed])):
                writer.writerow({"seed": seed, "architecture": architecture,
                                 "selected_epoch": report["selected_epoch"],
                                 **{metric: report["validation_metrics"][metric]
                                    for metric in METRICS}})
    site_rows = [site_reports[seed]["validation_metrics"] for seed in SEEDS]
    transkla_rows = [transkla_reports[seed]["validation_metrics"] for seed in SEEDS]
    differences = [
        {metric: site[metric] - transkla[metric] for metric in METRICS}
        for site, transkla in zip(site_rows, transkla_rows)
    ]
    summary = {
        "seeds": list(SEEDS), "lock_sha256": lock_hash,
        "proteome_sha256": proteome_hash, "heldout_test_scored": False,
        "protocol": "single network per seed; grouped inner AUPRC epoch selection; full-training refit; validation threshold 0.5",
        "site_skip_seed_42_report_sha256": sha256(args.site_seed42_report),
        "site_skip": summarize(site_rows), "transkla": summarize(transkla_rows),
        "paired_site_skip_minus_transkla": summarize(differences),
        "wall_seconds": time.monotonic() - started,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--site-seed42-report", type=Path, required=True)
    parser.add_argument("--transkla-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
