"""One-seed validation test of trainable ESM2 local inputs for the positional model."""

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
from transformers import AutoTokenizer  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import (  # noqa: E402
    fit_model, protein_tokens,
)
from pcbert_kla_clean.positional_plm_lora_local import (  # noqa: E402
    MODEL_NAME, MODEL_REVISION, TrainablePLMMultiscalePositionalBranch,
    load_lora_backbone, make_optimizer,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups  # noqa: E402


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BFloat16 support is required for this pilot")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    split, validation_idx, _ = load_clear_lactyl(args.clear_lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.clear_lock, split, train_count)
    train_idx, select_idx = grouped_splits(labels[:train_count], groups, args.seed)[0]
    if set(groups[train_idx]) & set(groups[select_idx]):
        raise ValueError("Epoch-selection groups overlap training groups")
    proteins = load_verified_proteins(args.proteome, split.records)
    protein_bank = {name: protein_tokens(sequence) for name, sequence in proteins.items()}
    if args.checkpoint_snapshot.name != MODEL_REVISION:
        raise ValueError("ESM2 checkpoint revision is not pinned")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_snapshot, local_files_only=True)
    development_end = int(validation_idx[-1]) + 1
    if not np.array_equal(validation_idx, np.arange(train_count, development_end)):
        raise ValueError("Expected contiguous training and validation rows")
    local_tokens = tokenizer(list(split.sequences[:development_end]),
                             add_special_tokens=True, return_tensors="pt")["input_ids"]
    if local_tokens.shape != (development_end, 53):
        raise ValueError("ESM2 tokenization must align one token per site-window residue")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    parameter_counts = {}

    def model_factory():
        model = TrainablePLMMultiscalePositionalBranch(
            load_lora_backbone(args.checkpoint_snapshot))
        if not parameter_counts:
            parameter_counts["total_parameters"] = sum(
                parameter.numel() for parameter in model.parameters())
            parameter_counts["trainable_parameters"] = sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad)
        return model
    training_seed = args.seed + 101
    selected_epoch, selection_auprc = fit_model(
        local_tokens, split.records, protein_bank, labels, train_idx, select_idx,
        device, training_seed, 30, 5, selection_idx=select_idx,
        model_factory=model_factory, optimizer_factory=make_optimizer,
    )
    print(f"Selected epoch {selected_epoch}; refitting on {train_count} training rows",
          flush=True)
    scores = fit_model(
        local_tokens, split.records, protein_bank, labels, np.arange(train_count),
        validation_idx, device, training_seed, 30, 5, fixed_epochs=selected_epoch,
        checkpoint_path=args.output_dir / "model.pt", model_factory=model_factory,
        optimizer_factory=make_optimizer,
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
        "model": "single multiscale positional predictor, LoRA-tuned ESM2 residue inputs",
        "seed": args.seed, "training_seed": training_seed,
        "esm2_model": MODEL_NAME, "esm2_revision": MODEL_REVISION,
        "local_context": "51-residue site window",
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.1,
                 "targets": ["query", "value"], "learning_rate": 1e-4},
        "predictor_learning_rate": 1e-3,
        **parameter_counts,
        "lock_sha256": sha256(args.clear_lock),
        "proteome_sha256": sha256(args.proteome),
        "training_rows": train_count, "selection_train_rows": len(train_idx),
        "selection_rows": len(select_idx), "validation_rows": len(validation_idx),
        "selected_epoch": selected_epoch, "selection_auprc": selection_auprc,
        "validation_metrics": metrics, "decision_threshold": 0.5,
        "ensemble_size": 1, "heldout_test_scored": False,
        "wall_seconds": time.monotonic() - start,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear-lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
