"""Five-seed follow-up ablations on locked CLEAR-Lactyl validation data."""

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
from pcbert_kla_clean.positional_selected_followup_ablations import FACTORIES  # noqa: E402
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


def report_paths(root: Path) -> dict[int, Path]:
    return {seed: root / f"seed_{seed}" / "report.json" for seed in SEEDS}


def verify_local_only(path: Path, seed: int, lock_hash: str, proteome_hash: str,
                      train_count: int, records, labels: np.ndarray) -> dict:
    report = json.loads(path.read_text())
    if (report["model"] != "local-only no-convolution positional control" or
            report["seed"] != seed or report["training_seed"] != seed + 101 or
            report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["training_rows"] != train_count or
            report["validation_rows"] != len(records) or
            report["decision_threshold"] != 0.5 or
            report["ensemble_size"] != 1 or report["heldout_test_scored"] or
            report["selected_epoch"] < 1):
        raise ValueError(f"Local-only report differs from the matched protocol: {path}")
    with path.with_name("validation_predictions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Wrong local-only prediction columns: {path}")
        rows = list(reader)
    if len(rows) != len(records):
        raise ValueError(f"Local-only validation row count differs: {path}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, record) in enumerate(zip(rows, records)):
        if ((row["accession"], int(row["position_1based"]), int(row["label"])) !=
                (record.name, record.position, record.label)):
            raise ValueError(f"Local-only validation identity differs at {index}: {path}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid local-only validation scores: {path}")
    metrics = compute_binary_metrics(labels, scores, 0.5)
    if any(abs(metrics[key] - report["validation_metrics"][key]) > 1e-9
           for key in METRICS):
        raise ValueError(f"Local-only validation metrics cannot be reproduced: {path}")
    return report


def run(args) -> dict:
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
    selected_paths = report_paths(args.selected_root)
    local_paths = report_paths(args.local_only_root)
    selected = {
        seed: verify_report(path, seed, "no_multiscale_convolutions",
                            lock_hash, proteome_hash, train_count,
                            validation_records, validation_labels)
        for seed, path in selected_paths.items()
    }
    local_only = {
        seed: verify_local_only(path, seed, lock_hash, proteome_hash,
                                train_count, validation_records, validation_labels)
        for seed, path in local_paths.items()
    }
    if any(report["training_seed"] != seed + 101 for seed, report in selected.items()):
        raise ValueError("Selected model training seeds differ from matched protocol")

    args.output_root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = sequence_tokens(split.sequences)
    bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    reports = {name: {} for name in FACTORIES}
    for variant, factory in FACTORIES.items():
        for seed in SEEDS:
            train_idx, selection_idx = grouped_splits(labels[:train_count], groups, seed)[0]
            if set(groups[train_idx]) & set(groups[selection_idx]):
                raise ValueError(f"Grouped selection overlaps training for {variant}, seed {seed}")
            training_seed = seed + 101
            seed_dir = args.output_root / variant / f"seed_{seed}"
            seed_dir.mkdir(parents=True)
            print(f"{variant} seed {seed}: selecting epoch", flush=True)
            epoch, selection_ap = fit_model(
                local_tokens, split.records, bank, labels, train_idx, selection_idx,
                device, training_seed, 30, 5, selection_idx=selection_idx,
                model_factory=factory,
            )
            print(f"{variant} seed {seed}: refitting full training set", flush=True)
            scores = fit_model(
                local_tokens, split.records, bank, labels, np.arange(train_count),
                validation_idx, device, training_seed, 30, 5, fixed_epochs=epoch,
                checkpoint_path=seed_dir / "model.pt", model_factory=factory,
            )
            if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
                raise FloatingPointError(f"Invalid scores for {variant}, seed {seed}")
            write_predictions(seed_dir / "validation_predictions.csv",
                              split.records, validation_idx, scores)
            report = {
                "model": f"ablation {variant} of single ESM2 site-input model",
                "seed": seed, "training_seed": training_seed,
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
            reports[variant][seed] = verify_report(
                path, seed, variant, lock_hash, proteome_hash,
                train_count, validation_records, validation_labels,
            )
            print(f"{variant} seed {seed}: {report['validation_metrics']}", flush=True)

    all_reports = {"selected_site_input": selected,
                   "local_only_no_convolutions": local_only, **reports}
    with (args.output_root / "individual_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "variant", "selected_epoch", *METRICS))
        writer.writeheader()
        for seed in SEEDS:
            for variant, seed_reports in all_reports.items():
                report = seed_reports[seed]
                writer.writerow({"seed": seed, "variant": variant,
                                 "selected_epoch": report["selected_epoch"],
                                 **{metric: report["validation_metrics"][metric]
                                    for metric in METRICS}})

    selected_rows = [selected[seed]["validation_metrics"] for seed in SEEDS]
    summary = {
        "seeds": list(SEEDS), "split": "validation", "heldout_test_scored": False,
        "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
        "protocol": "single network per seed; inner protein-grouped AUPRC epoch selection; full-training refit; fixed 0.5 threshold",
        "new_training_runs": len(FACTORIES) * len(SEEDS),
        "reused_local_only_runs": len(SEEDS),
        "variant_trainable_parameters": {
            name: sum(parameter.numel() for parameter in factory().parameters())
            for name, factory in FACTORIES.items()
        },
        "metrics": {}, "paired_selected_minus_ablation": {},
        "selected_report_sha256": {str(seed): sha256(path)
                                   for seed, path in selected_paths.items()},
        "local_only_report_sha256": {str(seed): sha256(path)
                                     for seed, path in local_paths.items()},
        "wall_seconds": time.monotonic() - started,
    }
    for variant, seed_reports in all_reports.items():
        rows = [seed_reports[seed]["validation_metrics"] for seed in SEEDS]
        summary["metrics"][variant] = summarize(rows)
        if variant != "selected_site_input":
            summary["paired_selected_minus_ablation"][variant] = summarize([
                {metric: reference[metric] - candidate[metric] for metric in METRICS}
                for reference, candidate in zip(selected_rows, rows)
            ])
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--selected-root", type=Path, required=True)
    parser.add_argument("--local-only-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
