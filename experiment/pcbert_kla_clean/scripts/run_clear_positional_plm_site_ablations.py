"""Five-seed validation ablations for the single ESM2 site-input predictor."""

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
from pcbert_kla_clean.positional_plm_global import PLMGlobalMultiscalePositionalBranch  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import (  # noqa: E402
    JointlySimplifiedSiteInput, NoESM2Context, NoGlobalAttention,
    NoMultiscaleConvolutions,
)
from pcbert_kla_clean.positional_plm_site_skip import PLMSiteSkipPositionalBranch  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_positional_plm_global_single import (  # noqa: E402
    METRICS, MODEL_REVISION, extract_protein_bank,
)
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402


FACTORIES = {
    "full_site_input": PLMSiteSkipPositionalBranch,
    "no_site_input": PLMGlobalMultiscalePositionalBranch,
    "no_global_attention": NoGlobalAttention,
    "no_esm2_context": NoESM2Context,
    "no_multiscale_convolutions": NoMultiscaleConvolutions,
    "jointly_simplified": JointlySimplifiedSiteInput,
}
ABLATED = tuple(name for name in FACTORIES if name != "full_site_input")
EXISTING_MODELS = {
    "full_site_input": "single multiscale positional predictor with full-protein ESM2 and site skip",
    "no_site_input": "single multiscale positional predictor with frozen full-protein ESM2 context",
}


def verify_report(path: Path, seed: int, variant: str, lock_hash: str,
                  proteome_hash: str, train_count: int, validation_records,
                  validation_labels: np.ndarray) -> dict:
    report = json.loads(path.read_text())
    expected_model = (EXISTING_MODELS[variant] if variant in EXISTING_MODELS and
                      (variant == "full_site_input" or seed == 42)
                      else f"ablation {variant} of single ESM2 site-input model")
    expected_revision = None if variant == "no_esm2_context" else MODEL_REVISION
    if (report["model"] != expected_model or report["seed"] != seed or
            report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["training_rows"] != train_count or
            report["validation_rows"] != len(validation_records) or
            report["decision_threshold"] != 0.5 or
            report["ensemble_size"] != 1 or report["heldout_test_scored"] or
            report["selected_epoch"] < 1 or
            report["esm2_revision"] != expected_revision):
        raise ValueError(f"Saved ablation does not match protocol: {path}")
    predictions = path.with_name("validation_predictions.csv")
    with predictions.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Wrong validation prediction columns: {predictions}")
        rows = list(reader)
    if len(rows) != len(validation_records):
        raise ValueError(f"Wrong validation prediction count: {predictions}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, record) in enumerate(zip(rows, validation_records)):
        if ((row["accession"], int(row["position_1based"]), int(row["label"])) !=
                (record.name, record.position, record.label)):
            raise ValueError(f"Validation site identity differs at row {index}: {predictions}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid validation scores: {predictions}")
    recomputed = compute_binary_metrics(validation_labels, scores, 0.5)
    if any(abs(recomputed[metric] - report["validation_metrics"][metric]) > 1e-9
           for metric in METRICS):
        raise ValueError(f"Saved predictions do not reproduce metrics: {path}")
    return report


def write_predictions(path: Path, records, indices, scores) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for index, score in zip(indices, scores):
            record = records[int(index)]
            writer.writerow((record.name, record.position, record.label, float(score)))


def summarize(rows: list[dict]) -> dict:
    if len(rows) != len(SEEDS):
        raise ValueError("Expected exactly five predefined seed runs")
    return {
        metric: {"mean": float(np.mean([row[metric] for row in rows])),
                 "std": float(np.std([row[metric] for row in rows], ddof=1))}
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
    report_paths = {
        "full_site_input": {
            42: args.full_seed42_report,
            **{seed: args.full_other_root / f"seed_{seed}" / "report.json"
               for seed in SEEDS[1:]},
        },
        "no_site_input": {42: args.no_site_seed42_report},
    }
    reports = {name: {} for name in FACTORIES}
    for variant, seed_paths in report_paths.items():
        for seed, path in seed_paths.items():
            reports[variant][seed] = verify_report(
                path, seed, variant, lock_hash, proteome_hash, train_count,
                validation_records, validation_labels,
            )

    args.output_root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = sequence_tokens(split.sequences)
    esm_bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    empty_bank = {name: torch.zeros((len(sequence), 1), dtype=torch.float16)
                  for name, sequence in proteins.items()}

    for variant in ABLATED:
        factory = FACTORIES[variant]
        for seed in SEEDS:
            if seed in reports[variant]:
                continue
            train_idx, selection_idx = grouped_splits(labels[:train_count], groups, seed)[0]
            if set(groups[train_idx]) & set(groups[selection_idx]):
                raise ValueError(f"Grouped selection overlaps training for {variant}, seed {seed}")
            training_seed = seed + 101
            bank = empty_bank if variant == "no_esm2_context" else esm_bank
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
                "esm2_revision": None if variant == "no_esm2_context" else MODEL_REVISION,
                "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
                "training_rows": train_count, "selection_train_rows": len(train_idx),
                "selection_rows": len(selection_idx), "validation_rows": len(validation_idx),
                "selected_epoch": epoch, "selection_auprc": selection_ap,
                "validation_metrics": compute_binary_metrics(validation_labels, scores, 0.5),
                "decision_threshold": 0.5, "ensemble_size": 1,
                "heldout_test_scored": False,
            }
            report_path = seed_dir / "report.json"
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            reports[variant][seed] = verify_report(
                report_path, seed, variant, lock_hash, proteome_hash,
                train_count, validation_records, validation_labels,
            )
            print(f"{variant} seed {seed}: {report['validation_metrics']}", flush=True)

    with (args.output_root / "individual_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "variant", "selected_epoch", *METRICS))
        writer.writeheader()
        for seed in SEEDS:
            for variant in FACTORIES:
                report = reports[variant][seed]
                writer.writerow({"seed": seed, "variant": variant,
                                 "selected_epoch": report["selected_epoch"],
                                 **{metric: report["validation_metrics"][metric]
                                    for metric in METRICS}})
    full = [reports["full_site_input"][seed]["validation_metrics"] for seed in SEEDS]
    summary = {
        "seeds": list(SEEDS), "split": "validation", "heldout_test_scored": False,
        "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
        "protocol": "single network per seed; inner protein-grouped AUPRC epoch selection; full-training refit; fixed 0.5 threshold",
        "variant_trainable_parameters": {
            name: sum(parameter.numel() for parameter in factory().parameters())
            for name, factory in FACTORIES.items()
        },
        "metrics": {}, "paired_full_minus_ablation": {},
        "preexisting_reports_sha256": {
            name: {str(seed): sha256(path) for seed, path in paths.items()}
            for name, paths in report_paths.items()
        },
        "wall_seconds": time.monotonic() - started,
    }
    for variant in FACTORIES:
        rows = [reports[variant][seed]["validation_metrics"] for seed in SEEDS]
        summary["metrics"][variant] = summarize(rows)
        if variant != "full_site_input":
            summary["paired_full_minus_ablation"][variant] = summarize([
                {metric: reference[metric] - candidate[metric] for metric in METRICS}
                for reference, candidate in zip(full, rows)
            ])
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--full-seed42-report", type=Path, required=True)
    parser.add_argument("--full-other-root", type=Path, required=True)
    parser.add_argument("--no-site-seed42-report", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
