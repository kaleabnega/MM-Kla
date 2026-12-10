"""Five-seed validation controls that re-encode cropped ESM2 site inputs."""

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
from pcbert_kla_clean.positional_cropped_esm2 import crop_sites, extract_cropped_bank  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import NoMultiscaleConvolutions  # noqa: E402
from pcbert_kla_clean.positional_protein_core_ablations import (  # noqa: E402
    DirectESM2SiteOnly, MeanWithoutSiteOrMarker,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)
from run_clear_positional_plm_global_single import METRICS, MODEL_REVISION  # noqa: E402
from run_clear_positional_plm_site_ablations import summarize, write_predictions  # noqa: E402
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402


CONFIGS = {
    "window51_full_attention": (25, NoMultiscaleConvolutions, "selected"),
    "window257_full_attention": (128, NoMultiscaleConvolutions, "selected"),
    "window51_site_only": (25, DirectESM2SiteOnly, "site_only"),
    "window51_mean_only": (25, MeanWithoutSiteOrMarker, "mean_only"),
}
MODE_VARIANTS = {
    "window51": ("window51_full_attention", "window51_site_only", "window51_mean_only"),
    "window257": ("window257_full_attention",),
}


def verify_reference(root: Path, seed: int, lock_hash: str, proteome_hash: str,
                     training_rows: int, validation_records, labels: np.ndarray) -> dict:
    path = root / f"seed_{seed}" / "report.json"
    report = json.loads(path.read_text())
    if (report["seed"] != seed or report["training_seed"] != seed + 101 or
            report["lock_sha256"] != lock_hash or
            report["proteome_sha256"] != proteome_hash or
            report["esm2_revision"] != MODEL_REVISION or
            report["training_rows"] != training_rows or
            report["validation_rows"] != len(validation_records) or
            report["ensemble_size"] != 1 or report["decision_threshold"] != 0.5 or
            report["heldout_test_scored"]):
        raise ValueError(f"Reference protocol differs: {path}")
    with path.with_name("validation_predictions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based", "label", "score"]:
            raise ValueError(f"Reference prediction format differs: {path}")
        rows = list(reader)
    if len(rows) != len(validation_records):
        raise ValueError(f"Reference prediction count differs: {path}")
    scores = np.empty(len(rows), dtype=np.float64)
    for index, (row, record) in enumerate(zip(rows, validation_records)):
        if (row["accession"], int(row["position_1based"]), int(row["label"])) != (
                record.name, record.position, record.label):
            raise ValueError(f"Reference site differs at row {index}: {path}")
        scores[index] = float(row["score"])
    if not np.isfinite(scores).all():
        raise ValueError(f"Invalid reference scores: {path}")
    metrics = compute_binary_metrics(labels, scores, 0.5)
    if any(abs(metrics[name] - report["validation_metrics"][name]) > 1e-9
           for name in METRICS):
        raise ValueError(f"Reference metrics do not reproduce: {path}")
    return report


def run(args) -> None:
    variants = MODE_VARIANTS[args.mode]
    radius = CONFIGS[variants[0]][0]
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Cropped ESM2 extraction must run on a CUDA compute node")
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    split, validation_idx, _ = load_clear_lactyl(args.lock, add_cksaap=False)
    training_rows = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.lock, split, training_rows)
    validation_records = [split.records[int(index)] for index in validation_idx]
    validation_labels = labels[validation_idx]
    roots = {
        "selected": args.selected_root,
        "site_only": args.site_only_root,
        "mean_only": args.mean_only_root,
    }
    references = {
        variant: {
            seed: verify_reference(roots[CONFIGS[variant][2]], seed, lock_hash,
                                   proteome_hash, training_rows,
                                   validation_records, validation_labels)
            for seed in SEEDS
        }
        for variant in variants
    }
    if any((args.output_root / variant).exists() for variant in variants):
        raise FileExistsError("One or more cropped-ESM2 result directories already exist")
    proteins = load_verified_proteins(args.proteome, split.records)
    cropped_records, crops = crop_sites(split.records, proteins, radius)
    local_tokens = sequence_tokens(split.sequences)
    started = time.monotonic()
    bank = extract_cropped_bank(crops, args.checkpoint_snapshot, device,
                                batch_size=32 if radius == 25 else 8)
    if set(bank) != set(crops) or any(len(bank[record.name]) < record.position
                                     for record in cropped_records):
        raise ValueError("Cropped ESM2 bank is incomplete")
    extraction_seconds = time.monotonic() - started
    args.output_root.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        variant_radius, factory, reference_kind = CONFIGS[variant]
        if variant_radius != radius:
            raise ValueError("Mode and variant crop lengths disagree")
        result_dir = args.output_root / variant
        result_dir.mkdir(exist_ok=False)
        report_rows = []
        reference_rows = []
        for seed in SEEDS:
            train_idx, select_idx = grouped_splits(labels[:training_rows], groups, seed)[0]
            if set(groups[train_idx]) & set(groups[select_idx]):
                raise ValueError("Selection groups cross training groups")
            seed_dir = result_dir / f"seed_{seed}"
            seed_dir.mkdir()
            print(f"{variant} seed {seed}: selecting epoch", flush=True)
            epoch, selection_ap = fit_model(
                local_tokens, cropped_records, bank, labels, train_idx, select_idx,
                device, seed + 101, 30, 5, selection_idx=select_idx,
                model_factory=factory,
            )
            print(f"{variant} seed {seed}: refitting full training", flush=True)
            scores = fit_model(
                local_tokens, cropped_records, bank, labels, np.arange(training_rows),
                validation_idx, device, seed + 101, 30, 5, fixed_epochs=epoch,
                checkpoint_path=seed_dir / "model.pt", model_factory=factory,
            )
            if len(scores) != len(validation_idx) or not np.isfinite(scores).all():
                raise FloatingPointError(f"Invalid scores for {variant}, seed {seed}")
            write_predictions(seed_dir / "validation_predictions.csv",
                              split.records, validation_idx, scores)
            metrics = compute_binary_metrics(validation_labels, scores, 0.5)
            report = {
                "variant": variant, "seed": seed, "training_seed": seed + 101,
                "esm2_revision": MODEL_REVISION, "esm2_input_radius": radius,
                "esm2_reencoded_on_crop": True,
                "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
                "training_rows": training_rows, "validation_rows": len(validation_idx),
                "selected_epoch": epoch, "selection_auprc": selection_ap,
                "validation_metrics": metrics, "decision_threshold": 0.5,
                "ensemble_size": 1, "heldout_test_scored": False,
            }
            (seed_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            report_rows.append(metrics)
            reference_rows.append(references[variant][seed]["validation_metrics"])
            print(f"{variant} seed {seed}: {metrics}", flush=True)
        summary = {
            "variant": variant, "reference_kind": reference_kind,
            "seeds": list(SEEDS), "split": "validation", "heldout_test_scored": False,
            "esm2_reencoded_on_crop": True, "esm2_input_radius": radius,
            "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
            "protocol": "single network per seed; inner protein-grouped AUPRC epoch selection; full-training refit; fixed 0.5 threshold",
            "trainable_parameters": sum(p.numel() for p in factory().parameters()),
            "extraction_seconds": extraction_seconds,
            "metrics": {"cropped": summarize(report_rows),
                        "matched_full_protein": summarize(reference_rows)},
            "paired_full_minus_cropped": summarize([
                {name: reference[name] - candidate[name] for name in METRICS}
                for reference, candidate in zip(reference_rows, report_rows)
            ]),
        }
        (result_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODE_VARIANTS, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--selected-root", type=Path, required=True)
    parser.add_argument("--site-only-root", type=Path, required=True)
    parser.add_argument("--mean-only-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
