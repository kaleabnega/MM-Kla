"""Profile the validation-selected single predictor on locked development data."""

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
from pcbert_kla_clean.positional_order_context_development import (  # noqa: E402
    fit_model, predict_scores,
)
from pcbert_kla_clean.positional_plm_site_ablations import (  # noqa: E402
    SelectedSiteInputPositionalBranch,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_positional_plm_global_single import (  # noqa: E402
    MODEL_REVISION, extract_protein_bank,
)
from run_clear_positional_plm_site_ablations import verify_report  # noqa: E402


SEED = 42
GIB = 1024 ** 3


def measure(device: torch.device, operation):
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    start = time.monotonic()
    result = operation()
    torch.cuda.synchronize(device)
    return result, {
        "wall_seconds": time.monotonic() - start,
        "baseline_allocated_gib": baseline / GIB,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
    }


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Profiling requires a Slurm-allocated CUDA GPU")
    if args.snapshot.name != MODEL_REVISION or not (args.snapshot / "model.safetensors").is_file():
        raise ValueError("The pinned ESM2 checkpoint is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    validation_records = [split.records[int(index)] for index in validation_idx]
    reference = verify_report(
        args.reference_report, SEED, "no_multiscale_convolutions",
        lock_hash, proteome_hash, train_count, validation_records,
        labels[validation_idx],
    )
    checkpoint = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["selected_epoch"] != reference["selected_epoch"]:
        raise ValueError("Saved checkpoint and validation report disagree on selected epoch")
    local_tokens = sequence_tokens(split.sequences[:int(validation_idx[-1]) + 1])
    development_records = list(split.records[:train_count]) + validation_records
    proteins = load_verified_proteins(args.proteome, development_records)
    data_prep_seconds = time.monotonic() - start

    model = SelectedSiteInputPositionalBranch()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    predictor_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_profile = {}
    print(f"Encoding {len(proteins)} development proteins", flush=True)
    bank, extraction = measure(
        device, lambda: extract_protein_bank(proteins, args.snapshot, device,
                                             profile=backbone_profile),
    )
    print(f"Embedding extraction: {extraction['wall_seconds']:.1f} s", flush=True)
    local_indices, selection_indices = grouped_splits(labels[:train_count], groups, SEED)[0]
    if set(groups[local_indices]) & set(groups[selection_indices]):
        raise ValueError("Selection groups overlap training groups")

    training_seed = SEED + 101
    (replayed_epoch, replayed_ap), selection = measure(
        device,
        lambda: fit_model(
            local_tokens, split.records, bank, labels, local_indices,
            selection_indices, device, training_seed, 30, 5,
            selection_idx=selection_indices,
            model_factory=SelectedSiteInputPositionalBranch,
        ),
    )
    print(f"Inner selection: {selection['wall_seconds']:.1f} s", flush=True)
    _, refit = measure(
        device,
        lambda: fit_model(
            local_tokens, split.records, bank, labels, np.arange(train_count),
            np.empty(0, dtype=np.int64), device, training_seed, 30, 5,
            fixed_epochs=reference["selected_epoch"],
            checkpoint_path=args.output_dir / "profile_refit_model.pt",
            model_factory=SelectedSiteInputPositionalBranch,
        ),
    )
    print(f"Full-training refit: {refit['wall_seconds']:.1f} s", flush=True)
    validation_names = {record.name for record in validation_records}
    validation_proteins = {name: sequence for name, sequence in proteins.items()
                           if name in validation_names}
    validation_bank, validation_extraction = measure(
        device,
        lambda: extract_protein_bank(validation_proteins, args.snapshot, device),
    )
    print(f"Uncached validation embedding extraction: "
          f"{validation_extraction['wall_seconds']:.1f} s", flush=True)
    model = model.to(device).eval()
    inference_runs = []
    scores = None
    for _ in range(3):
        scores, timing = measure(
            device,
            lambda: predict_scores(model, local_tokens, split.records, validation_bank,
                                   validation_idx, device),
        )
        inference_runs.append(timing)
    with args.reference_report.with_name("validation_predictions.csv").open(newline="") as handle:
        saved_scores = np.asarray([float(row["score"]) for row in csv.DictReader(handle)])
    max_difference = float(np.max(np.abs(scores - saved_scores)))
    if not np.isfinite(scores).all() or max_difference > 1e-3:
        raise ValueError("Saved model inference does not reproduce validation predictions")
    metrics = compute_binary_metrics(labels[validation_idx], scores, 0.5)
    report = {
        "model": "selected single ESM2 site-input positional predictor without multiscale convolutions",
        "seed": SEED,
        "split": "training and validation only",
        "heldout_test_scored": False,
        "lock_sha256": lock_hash,
        "proteome_sha256": proteome_hash,
        "esm2_revision": MODEL_REVISION,
        "reference_report_sha256": sha256(args.reference_report),
        "reference_checkpoint_sha256": sha256(args.reference_checkpoint),
        "training_rows": train_count,
        "validation_rows": len(validation_idx),
        "development_proteins_encoded": len(proteins),
        "development_residues_encoded": sum(len(states) for states in bank.values()),
        "cached_embedding_bytes_cpu": sum(states.numel() * states.element_size()
                                          for states in bank.values()),
        "selected_epoch": reference["selected_epoch"],
        "replayed_selected_epoch": replayed_epoch,
        "replayed_selection_auprc": replayed_ap,
        "parameters": {
            "predictor_total": predictor_parameters,
            "predictor_trainable": trainable_parameters,
            "esm2_total": backbone_profile["backbone_parameters"],
            "esm2_trainable": backbone_profile["backbone_trainable_parameters"],
            "combined_total": predictor_parameters + backbone_profile["backbone_parameters"],
        },
        "gpu": {
            "name": torch.cuda.get_device_name(device),
            "total_memory_gib": torch.cuda.get_device_properties(device).total_memory / GIB,
        },
        "data_preparation_seconds": data_prep_seconds,
        "embedding_extraction": extraction,
        "inner_selection": selection,
        "full_training_refit": refit,
        "uncached_validation_embedding_extraction": validation_extraction,
        "training_pipeline_seconds_excluding_embedding_extraction": (
            selection["wall_seconds"] + refit["wall_seconds"]
        ),
        "validation_inference": {
            "runs": inference_runs,
            "median_seconds": float(np.median([item["wall_seconds"]
                                                for item in inference_runs])),
            "uncached_end_to_end_seconds": float(
                validation_extraction["wall_seconds"] +
                np.median([item["wall_seconds"] for item in inference_runs])
            ),
            "sites_per_second": float(len(validation_idx) /
                                      np.median([item["wall_seconds"]
                                                 for item in inference_runs])),
        },
        "validation_metrics_replayed": metrics,
        "max_absolute_score_difference_from_saved_predictions": max_difference,
        "overall_wall_seconds": time.monotonic() - start,
    }
    (args.output_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
