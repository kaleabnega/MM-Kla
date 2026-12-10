"""One-seed validation test of frozen full-protein ESM2 residue context."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import fit_model  # noqa: E402
from pcbert_kla_clean.positional_plm_global import (  # noqa: E402
    PLMGlobalMultiscalePositionalBranch,
)
from pcbert_kla_clean.positional_plm_local import stitch_embeddings  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import (  # noqa: E402
    grouped_splits, read_training_groups, sequence_tokens,
)


MODEL_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"
METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")


def extract_protein_bank(proteins: dict[str, str], snapshot: Path,
                         device: torch.device,
                         profile: dict | None = None) -> dict[str, torch.Tensor]:
    if snapshot.name != MODEL_REVISION or not (snapshot / "model.safetensors").is_file():
        raise ValueError("Expected the pinned, locally cached ESM2-150M snapshot")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    backbone = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                         use_safetensors=True).to(device).eval()
    backbone.requires_grad_(False)
    if backbone.config.hidden_size != 640:
        raise ValueError("Unexpected ESM2 embedding width")
    if profile is not None:
        profile["backbone_parameters"] = sum(p.numel() for p in backbone.parameters())
        profile["backbone_trainable_parameters"] = sum(
            p.numel() for p in backbone.parameters() if p.requires_grad
        )

    def encode_chunk(chunk: str) -> torch.Tensor:
        token_ids = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if token_ids.shape != (1, len(chunk) + 2):
            raise ValueError("Tokenization does not align with residue positions")
        autocast = (torch.autocast(device_type="cuda", dtype=torch.float16)
                    if device.type == "cuda" else nullcontext())
        with torch.inference_mode(), autocast:
            states = backbone(input_ids=token_ids.to(device)).last_hidden_state[0, 1:-1]
        return states.detach().to(dtype=torch.float16, device="cpu")

    bank = {}
    for count, (accession, sequence) in enumerate(proteins.items(), 1):
        bank[accession] = stitch_embeddings(sequence, encode_chunk, 640)
        if count % 100 == 0 or count == len(proteins):
            print(f"Encoded proteins: {count}/{len(proteins)}", flush=True)
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bank


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    control = json.loads(args.control_report.read_text())
    if ("multiscale" not in control["model"] or
            control["seed"] != args.seed or
            control["lock_sha256"] != sha256(args.clear_lock) or
            control["proteome_sha256"] != sha256(args.proteome) or
            control["decision_threshold"] != 0.5 or
            control["ensemble_size"] != 1 or control["heldout_test_scored"]):
        raise ValueError("Control report does not match the locked validation pilot")

    split, validation_idx, _ = load_clear_lactyl(args.clear_lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(int)
    groups = read_training_groups(args.clear_lock, split, train_count)
    train_idx, select_idx = grouped_splits(labels[:train_count], groups, args.seed)[0]
    if set(groups[train_idx]) & set(groups[select_idx]):
        raise ValueError("Epoch-selection groups overlap training groups")
    proteins = load_verified_proteins(args.proteome, split.records)
    local_tokens = sequence_tokens(split.sequences)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(f"Extracting frozen ESM2 states for {len(proteins)} development proteins", flush=True)
    protein_bank = extract_protein_bank(proteins, args.checkpoint_snapshot, device)
    print(f"ESM2 extraction seconds: {time.monotonic() - start:.1f}", flush=True)
    protein_count = len(protein_bank)
    total_residues = sum(len(states) for states in protein_bank.values())
    longest_protein = max(len(states) for states in protein_bank.values())

    training_seed = args.seed + 101
    selected_epoch, selection_auprc = fit_model(
        local_tokens, split.records, protein_bank, labels, train_idx, select_idx,
        device, training_seed, 30, 5, selection_idx=select_idx,
        model_factory=PLMGlobalMultiscalePositionalBranch,
    )
    print(f"Selected epoch {selected_epoch}; refitting on {train_count} training rows",
          flush=True)
    scores = fit_model(
        local_tokens, split.records, protein_bank, labels, np.arange(train_count),
        validation_idx, device, training_seed, 30, 5, fixed_epochs=selected_epoch,
        checkpoint_path=args.output_dir / "model.pt",
        model_factory=PLMGlobalMultiscalePositionalBranch,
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
        "model": "single multiscale positional predictor with frozen full-protein ESM2 context",
        "seed": args.seed, "training_seed": training_seed,
        "esm2_model": "facebook/esm2_t30_150M_UR50D", "esm2_revision": MODEL_REVISION,
        "context": "all contextual residue states; 1000-residue chunks with 100-residue overlap",
        "context_proteins": protein_count, "context_residues": total_residues,
        "longest_protein_residues": longest_protein,
        "lock_sha256": sha256(args.clear_lock), "proteome_sha256": sha256(args.proteome),
        "training_rows": train_count, "selection_train_rows": len(train_idx),
        "selection_rows": len(select_idx), "validation_rows": len(validation_idx),
        "selected_epoch": selected_epoch, "selection_auprc": selection_auprc,
        "validation_metrics": metrics, "decision_threshold": 0.5,
        "ensemble_size": 1, "heldout_test_scored": False,
        "wall_seconds": time.monotonic() - start,
    }
    if (control["training_rows"] != report["training_rows"] or
            control["validation_rows"] != report["validation_rows"]):
        raise ValueError("Control and candidate partitions differ")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    comparison = {
        "control": "multiscale_local", "candidate": "full_protein_esm2_context",
        "seed": args.seed, "split": "validation", "heldout_test_scored": False,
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
    parser.add_argument("--clear-lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--checkpoint-snapshot", type=Path, required=True)
    parser.add_argument("--control-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
