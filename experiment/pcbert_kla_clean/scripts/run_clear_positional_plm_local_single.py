"""One-seed validation test of frozen ESM2 local inputs for the positional model."""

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
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import (  # noqa: E402
    fit_model, protein_tokens,
)
from pcbert_kla_clean.positional_plm_local import (  # noqa: E402
    PLMLocalOrderContextPositionalBranch, site_features, stitch_embeddings,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups  # noqa: E402


MODEL_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"


def extract_features(records, proteins, snapshot: Path, device: torch.device):
    if snapshot.name != MODEL_REVISION or not (snapshot / "model.safetensors").is_file():
        raise ValueError("Expected the pinned, locally cached ESM2-150M snapshot")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    backbone = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                         use_safetensors=True).to(device).eval()
    backbone.requires_grad_(False)
    embedding_dim = backbone.config.hidden_size
    if embedding_dim != 640:
        raise ValueError(f"Unexpected ESM2 embedding width: {embedding_dim}")

    def encode_chunk(chunk: str) -> torch.Tensor:
        token_ids = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if token_ids.shape != (1, len(chunk) + 2):
            raise ValueError("Tokenization no longer aligns one token per protein residue")
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            output = backbone(input_ids=token_ids.to(device)).last_hidden_state[0, 1:-1]
        return output.detach().to(dtype=torch.float16, device="cpu")

    completed = 0

    def encode_protein(sequence: str) -> torch.Tensor:
        nonlocal completed
        result = stitch_embeddings(sequence, encode_chunk, embedding_dim)
        completed += 1
        if completed % 100 == 0 or completed == len(proteins):
            print(f"Encoded proteins: {completed}/{len(proteins)}", flush=True)
        return result

    features = site_features(records, proteins, encode_protein, embedding_dim)
    del backbone
    torch.cuda.empty_cache()
    return features, embedding_dim


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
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
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(f"Extracting frozen ESM2 embeddings for {len(proteins)} development proteins", flush=True)
    local_features, embedding_dim = extract_features(split.records, proteins,
                                                      args.checkpoint_snapshot, device)
    print(f"ESM2 extraction seconds: {time.monotonic() - start:.1f}", flush=True)
    model_factory = lambda: PLMLocalOrderContextPositionalBranch(embedding_dim)
    training_seed = args.seed + 101
    selected_epoch, selection_auprc = fit_model(
        local_features, split.records, protein_bank, labels, train_idx, select_idx,
        device, training_seed, 30, 5, selection_idx=select_idx,
        model_factory=model_factory,
    )
    print(f"Selected epoch {selected_epoch}; refitting on {train_count} training rows", flush=True)
    scores = fit_model(
        local_features, split.records, protein_bank, labels, np.arange(train_count),
        validation_idx, device, training_seed, 30, 5, fixed_epochs=selected_epoch,
        checkpoint_path=args.output_dir / "model.pt", model_factory=model_factory,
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
        "model": "single multiscale positional predictor, frozen ESM2 residue inputs",
        "seed": args.seed, "training_seed": training_seed,
        "esm2_model": "facebook/esm2_t30_150M_UR50D",
        "esm2_revision": MODEL_REVISION,
        "local_context": "full protein, chunks of 1000 with 100-residue overlap; central-chunk stitching",
        "lock_sha256": sha256(args.clear_lock), "proteome_sha256": sha256(args.proteome),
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
