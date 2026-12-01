"""Seed-42 validation pilot: direct candidate-site ESM2 state in the classifier."""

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


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if args.seed != 42:
        raise ValueError("This exploratory pilot is predeclared for seed 42")
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    control = json.loads(args.control_report.read_text())
    if (control["seed"] != args.seed or control["lock_sha256"] != lock_hash or
            control["proteome_sha256"] != proteome_hash or
            control["esm2_revision"] != MODEL_REVISION or
            control["ensemble_size"] != 1 or control["decision_threshold"] != 0.5 or
            control["heldout_test_scored"] or control["selected_epoch"] < 1):
        raise ValueError("Existing single-model control differs from this pilot")
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    if (control["training_rows"] != train_count or
            control["validation_rows"] != len(validation_idx)):
        raise ValueError("Control partition sizes differ")
    train_idx, selection_idx = grouped_splits(labels[:train_count], groups, args.seed)[0]
    if set(groups[train_idx]) & set(groups[selection_idx]):
        raise ValueError("Epoch-selection groups overlap training groups")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = sequence_tokens(split.sequences)
    bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    training_seed = args.seed + 101
    selected_epoch, selection_auprc = fit_model(
        local_tokens, split.records, bank, labels, train_idx, selection_idx,
        device, training_seed, 30, 5, selection_idx=selection_idx,
        model_factory=PLMSiteSkipPositionalBranch,
    )
    print(f"Selected epoch {selected_epoch}; refitting on {train_count} training rows",
          flush=True)
    scores = fit_model(
        local_tokens, split.records, bank, labels, np.arange(train_count),
        validation_idx, device, training_seed, 30, 5, fixed_epochs=selected_epoch,
        checkpoint_path=args.output_dir / "model.pt",
        model_factory=PLMSiteSkipPositionalBranch,
    )
    if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
        raise FloatingPointError("Invalid validation predictions")
    metrics = compute_binary_metrics(labels[validation_idx], scores, 0.5)
    with (args.output_dir / "validation_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for index, score in zip(validation_idx, scores):
            record = split.records[int(index)]
            writer.writerow((record.name, record.position, record.label, float(score)))
    report = {
        "model": "single multiscale positional predictor with full-protein ESM2 and site skip",
        "seed": args.seed, "training_seed": training_seed,
        "esm2_model": control["esm2_model"], "esm2_revision": MODEL_REVISION,
        "change": "project the candidate lysine ESM2 state directly into the existing classifier",
        "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
        "control_report_sha256": sha256(args.control_report),
        "training_rows": train_count, "selection_train_rows": len(train_idx),
        "selection_rows": len(selection_idx), "validation_rows": len(validation_idx),
        "selected_epoch": selected_epoch, "selection_auprc": selection_auprc,
        "validation_metrics": metrics, "decision_threshold": 0.5,
        "ensemble_size": 1, "heldout_test_scored": False,
        "wall_seconds": time.monotonic() - started,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    comparison = {
        "control": "single full-protein ESM2 context", "candidate": "direct ESM2 site input",
        "seed": args.seed, "split": "validation", "heldout_test_scored": False,
        "threshold": 0.5,
        "metrics": {
            metric: {
                "control": control["validation_metrics"][metric],
                "candidate": metrics[metric],
                "candidate_minus_control": metrics[metric] - control["validation_metrics"][metric],
            }
            for metric in METRICS
        },
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--control-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
