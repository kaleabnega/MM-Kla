"""Five-seed local-only control matched to the selected no-convolution model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import LocalOnlyNoConvolutions  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups, sequence_tokens  # noqa: E402
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402


def run(args) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    proteins = load_verified_proteins(args.proteome, split.records)
    empty_bank = {accession: torch.zeros((len(sequence), 1), dtype=torch.float16)
                  for accession, sequence in proteins.items()}
    local_tokens = sequence_tokens(split.sequences)
    args.output_root.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        train_idx, selection_idx = grouped_splits(labels[:train_count], groups, seed)[0]
        if set(groups[train_idx]) & set(groups[selection_idx]):
            raise ValueError("Protein groups cross inner train/selection")
        seed_dir = args.output_root / f"seed_{seed}"
        seed_dir.mkdir()
        epoch, selection_ap = fit_model(
            local_tokens, split.records, empty_bank, labels, train_idx, selection_idx,
            device, seed + 101, 30, 5, selection_idx=selection_idx,
            model_factory=LocalOnlyNoConvolutions,
        )
        scores = fit_model(
            local_tokens, split.records, empty_bank, labels, np.arange(train_count),
            validation_idx, device, seed + 101, 30, 5, fixed_epochs=epoch,
            checkpoint_path=seed_dir / "model.pt", model_factory=LocalOnlyNoConvolutions,
        )
        if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
            raise FloatingPointError(f"Invalid local-only scores for seed {seed}")
        with (seed_dir / "validation_predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("accession", "position_1based", "label", "score"))
            for index, score in zip(validation_idx, scores):
                record = split.records[int(index)]
                writer.writerow((record.name, record.position, record.label, float(score)))
        report = {
            "model": "local-only no-convolution positional control",
            "seed": seed, "training_seed": seed + 101,
            "lock_sha256": sha256(args.lock), "proteome_sha256": sha256(args.proteome),
            "training_rows": train_count, "selection_train_rows": len(train_idx),
            "selection_rows": len(selection_idx), "validation_rows": len(validation_idx),
            "selected_epoch": epoch, "selection_auprc": selection_ap,
            "validation_metrics": compute_binary_metrics(labels[validation_idx], scores, 0.5),
            "decision_threshold": 0.5, "ensemble_size": 1, "heldout_test_scored": False,
        }
        (seed_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"seed": seed, "validation_metrics": report["validation_metrics"]}),
              flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
