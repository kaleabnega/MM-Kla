"""Score the frozen five-seed SiteContext-Kla checkpoints on a locked cohort."""

from __future__ import annotations

import argparse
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
from pcbert_kla_clean.positional_order_context_development import predict_scores  # noqa: E402
from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import sequence_tokens  # noqa: E402
from evaluate_clear_kladb_external import load_external  # noqa: E402
from evaluate_r2_five_seeds import METRICS, save_scores, verify_predictions  # noqa: E402
from run_clear_positional_plm_global_single import MODEL_REVISION, extract_protein_bank  # noqa: E402
from run_clear_positional_plm_site_ablations import summarize, verify_report  # noqa: E402
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402


def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Inference requires a Slurm GPU compute allocation")

    development, validation_idx, heldout = load_clear_lactyl(args.lock, add_cksaap=False)
    validation = [development.records[int(index)] for index in validation_idx]
    if args.cohort == "clear_heldout":
        test = heldout
        proteins = load_verified_proteins(args.clear_proteome, validation + test.records)
        test_manifest = args.lock.with_name("model_manifest.csv")
    else:
        manifest = args.external_dir / (
            "study_external_1to5.csv" if args.cohort == "kladb_1to5"
            else "study_external_full.csv"
        )
        _, test = load_external(manifest, args.external_dir / "audit.json", args.lock)
        clear_proteins = load_verified_proteins(args.clear_proteome, validation)
        external_proteins = load_verified_proteins(args.external_proteome, test.records)
        if clear_proteins.keys() & external_proteins.keys():
            raise ValueError("External proteins overlap CLEAR validation")
        proteins = {**clear_proteins, **external_proteins}
        test_manifest = manifest

    records = validation + test.records
    tokens = sequence_tokens([record.sequence for record in records])
    bank = extract_protein_bank(proteins, args.snapshot, device)
    val_indices = np.arange(len(validation))
    test_indices = np.arange(len(validation), len(records))
    train_count = int(validation_idx[0])
    lock_hash = sha256(args.lock)
    proteome_hash = sha256(args.clear_proteome)
    results = {}
    args.output_root.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        saved = args.checkpoint_root / f"seed_{seed}"
        report = verify_report(
            saved / "report.json", seed, "mean_protein_context", lock_hash,
            proteome_hash, train_count, validation, development.labels[validation_idx],
        )
        if report["training_seed"] != seed + 101:
            raise ValueError(f"Training initialization differs for seed {seed}")
        checkpoint_path = saved / "model.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["selected_epoch"] != report["selected_epoch"]:
            raise ValueError(f"Selected epoch differs for seed {seed}")
        model = MeanProteinContext().to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        val_scores = predict_scores(model, tokens, records, bank, val_indices, device)
        verify_predictions(saved / "validation_predictions.csv", validation, val_scores)
        val_metrics = compute_binary_metrics(development.labels[validation_idx], val_scores, 0.5)
        if any(abs(val_metrics[metric] - report["validation_metrics"][metric]) > 1e-4
               for metric in METRICS):
            raise ValueError(f"Checkpoint validation replay differs for seed {seed}")
        scores = predict_scores(model, tokens, records, bank, test_indices, device)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Nonfinite test scores for seed {seed}")
        save_scores(args.output_root / f"sitecontext_kla_seed_{seed}.csv", test.records, scores)
        metrics = compute_binary_metrics(test.labels, scores, 0.5)
        results[str(seed)] = {
            "metrics": metrics,
            "checkpoint_sha256": sha256(checkpoint_path),
            "development_report": str(saved / "report.json"),
        }
        print(f"{args.cohort} seed {seed}: {metrics}", flush=True)
        del model
        torch.cuda.empty_cache()

    summary = {
        "model": "SiteContext-Kla",
        "architecture": "mean_protein_context",
        "cohort": args.cohort,
        "test_manifest": str(test_manifest),
        "test_manifest_sha256": sha256(test_manifest),
        "lock_sha256": lock_hash,
        "clear_proteome_sha256": proteome_hash,
        "esm2_revision": MODEL_REVISION,
        "test_rows": len(test.records),
        "test_positives": int(test.labels.sum()),
        "threshold": 0.5,
        "ensemble_size_per_seed": 1,
        "individual_runs": results,
        "mean_and_sample_sd": summarize([results[str(seed)]["metrics"] for seed in SEEDS]),
    }
    (args.output_root / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True,
                        choices=("clear_heldout", "kladb_1to5", "kladb_full"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--clear-proteome", type=Path, required=True)
    parser.add_argument("--external-proteome", type=Path, required=True)
    parser.add_argument("--external-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
