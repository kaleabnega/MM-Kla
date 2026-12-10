"""Matched resource profile of SiteContext-Kla and its two path-only controls."""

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
from pcbert_kla_clean.positional_mean_context_ablations import ESM2Only  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model, predict_scores  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import LocalOnlyNoConvolutions  # noqa: E402
from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_mean_context_ablation_task import verify_task_report  # noqa: E402
from run_clear_positional_plm_global_single import MODEL_REVISION, extract_protein_bank  # noqa: E402
from run_clear_positional_plm_site_ablations import verify_report  # noqa: E402
from run_clear_selected_site_followup_ablations import verify_local_only  # noqa: E402


SEED = 42
GIB = 1024 ** 3
FACTORIES = {
    "sitecontext_kla": MeanProteinContext,
    "local_only": LocalOnlyNoConvolutions,
    "esm2_only": ESM2Only,
}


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


def archived_scores(path: Path) -> np.ndarray:
    with path.open(newline="") as handle:
        return np.asarray([float(row["score"]) for row in csv.DictReader(handle)])


def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Profiling requires a Slurm GPU compute allocation")
    if args.snapshot.name != MODEL_REVISION or not (args.snapshot / "model.safetensors").is_file():
        raise ValueError("Pinned frozen ESM2 checkpoint is unavailable")

    started = time.monotonic()
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    development, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = development.labels.astype(int)
    groups = read_training_groups(args.lock, development, train_count)
    validation_records = [development.records[int(i)] for i in validation_idx]
    validation_labels = labels[validation_idx]
    references = {
        "sitecontext_kla": args.sitecontext_root / f"seed_{SEED}",
        "local_only": args.local_root / f"seed_{SEED}",
        "esm2_only": args.esm2_root / f"seed_{SEED}",
    }
    reports = {
        "sitecontext_kla": verify_report(
            references["sitecontext_kla"] / "report.json", SEED, "mean_protein_context",
            lock_hash, proteome_hash, train_count, validation_records, validation_labels,
        ),
        "local_only": verify_local_only(
            references["local_only"] / "report.json", SEED, lock_hash,
            proteome_hash, train_count, validation_records, validation_labels,
        ),
        "esm2_only": verify_task_report(
            references["esm2_only"] / "report.json", SEED, "esm2_only", lock_hash,
            proteome_hash, train_count, validation_records, validation_labels,
        ),
    }
    if any(report["training_seed"] != SEED + 101 for report in reports.values()):
        raise ValueError("Reference models have different training initialization")

    proteins = load_verified_proteins(args.proteome, development.records)
    local_tokens = sequence_tokens(development.sequences)
    empty_bank = {name: torch.zeros((len(sequence), 1), dtype=torch.float16)
                  for name, sequence in proteins.items()}
    selected_train, selection_idx = grouped_splits(labels[:train_count], groups, SEED)[0]
    if set(groups[selected_train]) & set(groups[selection_idx]):
        raise ValueError("Inner selection shares a protein group with training")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    backbone_profile = {}
    bank, development_extraction = measure(
        device, lambda: extract_protein_bank(
            proteins, args.snapshot, device, profile=backbone_profile,
        ),
    )
    validation_names = {record.name for record in validation_records}
    validation_proteins = {name: seq for name, seq in proteins.items()
                           if name in validation_names}
    validation_bank, validation_extraction = measure(
        device, lambda: extract_protein_bank(validation_proteins, args.snapshot, device),
    )
    empty_validation_bank = {name: empty_bank[name] for name in validation_names}
    results = {}
    for name, factory in FACTORIES.items():
        reference = reports[name]
        saved = references[name]
        feature_bank = empty_bank if name == "local_only" else bank
        inference_bank = empty_validation_bank if name == "local_only" else validation_bank
        model = factory()
        predictor_total = sum(p.numel() for p in model.parameters())
        predictor_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        checkpoint = torch.load(saved / "model.pt", map_location="cpu", weights_only=True)
        if checkpoint["selected_epoch"] != reference["selected_epoch"]:
            raise ValueError(f"Saved selected epoch differs for {name}")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)

        print(f"{name}: replaying grouped epoch selection", flush=True)
        (replayed_epoch, replayed_ap), selection = measure(
            device, lambda: fit_model(
                local_tokens, development.records, feature_bank, labels,
                selected_train, selection_idx, device, SEED + 101, 30, 5,
                selection_idx=selection_idx, model_factory=factory,
            ),
        )
        if replayed_epoch != reference["selected_epoch"]:
            raise ValueError(f"Epoch selection did not reproduce for {name}")
        print(f"{name}: profiling full-training refit", flush=True)
        _, refit = measure(
            device, lambda: fit_model(
                local_tokens, development.records, feature_bank, labels,
                np.arange(train_count), np.empty(0, dtype=np.int64),
                device, SEED + 101, 30, 5,
                fixed_epochs=reference["selected_epoch"], model_factory=factory,
            ),
        )

        model = model.to(device).eval()
        predict = lambda: predict_scores(
            model, local_tokens, development.records, inference_bank,
            validation_idx, device,
        )
        predict()
        inference_runs = []
        for _ in range(5):
            scores, timing = measure(device, predict)
            inference_runs.append(timing)
        saved_scores = archived_scores(saved / "validation_predictions.csv")
        difference = float(np.max(np.abs(scores - saved_scores)))
        if len(scores) != len(validation_idx) or not np.isfinite(scores).all() or difference > 1e-4:
            raise ValueError(f"Saved checkpoint prediction replay failed for {name}")
        metrics = compute_binary_metrics(validation_labels, scores, 0.5)
        if abs(metrics["AUPRC"] - reference["validation_metrics"]["AUPRC"]) > 1e-4:
            raise ValueError(f"Saved checkpoint validation metrics changed for {name}")
        median_inference = float(np.median([run["wall_seconds"] for run in inference_runs]))
        extraction = None if name == "local_only" else development_extraction
        uncached = None if name == "local_only" else validation_extraction
        stage_peaks = [selection, refit, *inference_runs]
        if extraction is not None:
            stage_peaks.extend((extraction, uncached))
        results[name] = {
            "reference_report_sha256": sha256(saved / "report.json"),
            "reference_checkpoint_sha256": sha256(saved / "model.pt"),
            "selected_epoch": reference["selected_epoch"],
            "replayed_selection_auprc": replayed_ap,
            "predictor_parameters_total": predictor_total,
            "predictor_parameters_trainable": predictor_trainable,
            "frozen_esm2_parameters": 0 if name == "local_only" else backbone_profile["backbone_parameters"],
            "development_embedding_extraction": extraction,
            "inner_selection": selection,
            "full_training_refit": refit,
            "training_pipeline_seconds": selection["wall_seconds"] + refit["wall_seconds"] + (
                0 if extraction is None else extraction["wall_seconds"]
            ),
            "validation_inference_cached_runs": inference_runs,
            "validation_inference_cached_median_seconds": median_inference,
            "validation_embedding_extraction": uncached,
            "validation_inference_uncached_seconds": median_inference + (
                0 if uncached is None else uncached["wall_seconds"]
            ),
            "peak_gpu_allocated_gib": max(stage["peak_allocated_gib"] for stage in stage_peaks),
            "peak_gpu_reserved_gib": max(stage["peak_reserved_gib"] for stage in stage_peaks),
            "validation_metrics_replayed": metrics,
            "max_absolute_score_difference": difference,
        }
        (args.output_dir / f"{name}.json").write_text(json.dumps(results[name], indent=2) + "\n")
        print(f"{name}: profile complete", flush=True)
        del model
        torch.cuda.empty_cache()

    report = {
        "comparison": "SiteContext-Kla versus local-only and ESM2-only controls",
        "seed": SEED,
        "split": "locked training and validation only",
        "heldout_test_scored": False,
        "lock_sha256": lock_hash,
        "proteome_sha256": proteome_hash,
        "esm2_revision": MODEL_REVISION,
        "gpu": {
            "name": torch.cuda.get_device_name(device),
            "total_memory_gib": torch.cuda.get_device_properties(device).total_memory / GIB,
        },
        "backbone_trainable_parameters": backbone_profile["backbone_trainable_parameters"],
        "training_rows": train_count,
        "validation_rows": len(validation_idx),
        "development_proteins_encoded": len(proteins),
        "validation_proteins_encoded": len(validation_proteins),
        "cached_embedding_bytes_cpu": sum(t.numel() * t.element_size() for t in bank.values()),
        "notes": "One matched seed; sequential profiles on one GPU. Frozen ESM2 extraction is shared by the two ESM2-based models and charged to each end-to-end total; local-only has no ESM2 extraction. Inference uses the saved checkpoints, five timed repeats after one warm-up.",
        "models": results,
        "overall_wall_seconds": time.monotonic() - started,
    }
    (args.output_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sitecontext-root", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--esm2-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
