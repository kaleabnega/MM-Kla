"""Run one five-seed masked-mean context ablation on locked validation data."""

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
from pcbert_kla_clean.positional_mean_context_ablations import FACTORIES as MEAN_FACTORIES  # noqa: E402
from pcbert_kla_clean.positional_local_core_ablations import (  # noqa: E402
    FACTORIES as LOCAL_FACTORIES, transform_local_tokens,
)
from pcbert_kla_clean.positional_protein_core_ablations import FACTORIES as PROTEIN_FACTORIES  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_positional_plm_global_single import (  # noqa: E402
    METRICS, MODEL_REVISION, extract_protein_bank,
)
from run_clear_positional_plm_site_ablations import (  # noqa: E402
    summarize, verify_report, write_predictions,
)
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402
from run_clear_selected_site_followup_ablations import (  # noqa: E402
    report_paths, verify_local_only,
)

FACTORIES = {**MEAN_FACTORIES, **LOCAL_FACTORIES, **PROTEIN_FACTORIES}


def run(args) -> dict:
    if args.variant not in FACTORIES:
        raise ValueError(f"Unknown variant: {args.variant}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, train_count)
    validation_records = [split.records[int(index)] for index in validation_idx]
    validation_labels = labels[validation_idx]
    baseline_paths = report_paths(args.baseline_root)
    local_paths = report_paths(args.local_only_root)
    baseline = {
        seed: verify_report(path, seed, "mean_protein_context",
                            lock_hash, proteome_hash, train_count,
                            validation_records, validation_labels)
        for seed, path in baseline_paths.items()
    }
    local_only = {
        seed: verify_local_only(path, seed, lock_hash, proteome_hash,
                                train_count, validation_records, validation_labels)
        for seed, path in local_paths.items()
    }
    if any(report["training_seed"] != seed + 101 for seed, report in baseline.items()):
        raise ValueError("Baseline training seeds differ from matched protocol")

    variant_root = args.output_root / args.variant
    variant_root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = transform_local_tokens(sequence_tokens(split.sequences), args.variant)
    bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    factory = FACTORIES[args.variant]
    reports = {}
    for seed in SEEDS:
        train_idx, selection_idx = grouped_splits(labels[:train_count], groups, seed)[0]
        if set(groups[train_idx]) & set(groups[selection_idx]):
            raise ValueError(f"Grouped selection overlaps training for {args.variant}, seed {seed}")
        seed_dir = variant_root / f"seed_{seed}"
        seed_dir.mkdir()
        print(f"{args.variant} seed {seed}: selecting epoch", flush=True)
        epoch, selection_ap = fit_model(
            local_tokens, split.records, bank, labels, train_idx, selection_idx,
            device, seed + 101, 30, 5, selection_idx=selection_idx,
            model_factory=factory,
        )
        print(f"{args.variant} seed {seed}: refitting full training set", flush=True)
        scores = fit_model(
            local_tokens, split.records, bank, labels, np.arange(train_count),
            validation_idx, device, seed + 101, 30, 5, fixed_epochs=epoch,
            checkpoint_path=seed_dir / "model.pt", model_factory=factory,
        )
        if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
            raise FloatingPointError(f"Invalid scores for {args.variant}, seed {seed}")
        write_predictions(seed_dir / "validation_predictions.csv",
                          split.records, validation_idx, scores)
        report = {
            "model": f"ablation {args.variant} of masked-mean ESM2 context model",
            "seed": seed, "training_seed": seed + 101,
            "esm2_revision": MODEL_REVISION,
            "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
            "training_rows": train_count, "selection_train_rows": len(train_idx),
            "selection_rows": len(selection_idx), "validation_rows": len(validation_idx),
            "selected_epoch": epoch, "selection_auprc": selection_ap,
            "validation_metrics": compute_binary_metrics(validation_labels, scores, 0.5),
            "decision_threshold": 0.5, "ensemble_size": 1,
            "heldout_test_scored": False,
        }
        path = seed_dir / "report.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        reports[seed] = verify_task_report(
            path, seed, args.variant, lock_hash, proteome_hash,
            train_count, validation_records, validation_labels,
        )
        print(f"{args.variant} seed {seed}: {report['validation_metrics']}", flush=True)

    with (variant_root / "individual_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "variant", "selected_epoch", *METRICS))
        writer.writeheader()
        for seed in SEEDS:
            for name, report in (("masked_mean_context", baseline[seed]),
                                 ("local_only_no_convolutions", local_only[seed]),
                                 (args.variant, reports[seed])):
                writer.writerow({"seed": seed, "variant": name,
                                 "selected_epoch": report["selected_epoch"],
                                 **{key: report["validation_metrics"][key] for key in METRICS}})
    baseline_rows = [baseline[seed]["validation_metrics"] for seed in SEEDS]
    variant_rows = [reports[seed]["validation_metrics"] for seed in SEEDS]
    summary = {
        "variant": args.variant, "seeds": list(SEEDS),
        "split": "validation", "heldout_test_scored": False,
        "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
        "protocol": "single network per seed; inner protein-grouped AUPRC epoch selection; full-training refit; fixed 0.5 threshold",
        "local_input_transform": args.variant if args.variant in {
            "masked_local_flanks", "shuffled_local_flanks"} else "none",
        "trainable_parameters": sum(p.numel() for p in factory().parameters()),
        "metrics": {
            "masked_mean_context": summarize(baseline_rows),
            "local_only_no_convolutions": summarize(
                [local_only[seed]["validation_metrics"] for seed in SEEDS]),
            args.variant: summarize(variant_rows),
        },
        "paired_baseline_minus_variant": summarize([
            {key: reference[key] - candidate[key] for key in METRICS}
            for reference, candidate in zip(baseline_rows, variant_rows)
        ]),
        "baseline_report_sha256": {str(seed): sha256(path)
                                   for seed, path in baseline_paths.items()},
        "local_only_report_sha256": {str(seed): sha256(path)
                                     for seed, path in local_paths.items()},
        "wall_seconds": time.monotonic() - started,
    }
    (variant_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def verify_task_report(path: Path, seed: int, variant: str, lock_hash: str,
                       proteome_hash: str, train_count: int, records, labels: np.ndarray) -> dict:
    report = json.loads(path.read_text())
    if (report["model"] != f"ablation {variant} of masked-mean ESM2 context model" or
            report["seed"] != seed or report["training_seed"] != seed + 101 or
            report["esm2_revision"] != MODEL_REVISION or
            report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["training_rows"] != train_count or
            report["validation_rows"] != len(records) or
            report["decision_threshold"] != 0.5 or
            report["ensemble_size"] != 1 or report["heldout_test_scored"] or
            report["selected_epoch"] < 1):
        raise ValueError(f"Task report differs from matched protocol: {path}")
    with path.with_name("validation_predictions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Wrong prediction columns: {path}")
        rows = list(reader)
    if len(rows) != len(records):
        raise ValueError(f"Validation row count differs: {path}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, record) in enumerate(zip(rows, records)):
        if ((row["accession"], int(row["position_1based"]), int(row["label"])) !=
                (record.name, record.position, record.label)):
            raise ValueError(f"Validation identity differs at {index}: {path}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid validation scores: {path}")
    metrics = compute_binary_metrics(labels, scores, 0.5)
    if any(abs(metrics[key] - report["validation_metrics"][key]) > 1e-9
           for key in METRICS):
        raise ValueError(f"Saved predictions cannot reproduce metrics: {path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(FACTORIES), required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--local-only-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
