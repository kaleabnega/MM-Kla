"""Train one AttentionKla network per seed on the locked CLEAR-Lactyl split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from pcbert_kla_clean.attentionkla_development import (  # noqa: E402
    AUTHOR_SOURCE_COMMIT, BASE_MODEL, BASE_REVISION, EFFECTIVE_BATCH, EVAL_BATCH,
    LEARNING_RATE, LORA_ALPHA, LORA_DROPOUT, LORA_RANK, MAX_LENGTH, MICROBATCH,
    build_model, positive_probabilities, predict_logits, validate_tokenized_windows,
)
from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups  # noqa: E402
from pcbert_kla_clean.utils import set_seed  # noqa: E402


def fit_epochs(model, indices, labels, ids, mask, device, epochs, seed):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * math.ceil(len(indices) / EFFECTIVE_BATCH))
    loader = DataLoader(TensorDataset(torch.as_tensor(indices)), batch_size=EFFECTIVE_BATCH,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for (batch_indices,) in loader:
            optimizer.zero_grad(set_to_none=True)
            for micro in batch_indices.split(MICROBATCH):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids[micro].to(device),
                                   attention_mask=mask[micro].to(device)).logits
                    targets = torch.as_tensor(labels[micro.tolist()], device=device)
                    loss = nn.functional.cross_entropy(logits.float(), targets,
                                                       reduction="sum")
                (loss / len(batch_indices)).backward()
                total_loss += float(loss.detach())
            optimizer.step()
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": total_loss / len(indices)})
        print(f"AttentionKla single refit epoch={epoch} loss={history[-1]['train_loss']:.5f}",
              flush=True)
    return history


def select_epoch(train_idx, stop_idx, labels, ids, mask, device, seed, max_epochs, patience):
    set_seed(seed)
    model = build_model(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs * math.ceil(len(train_idx) / EFFECTIVE_BATCH))
    loader = DataLoader(TensorDataset(torch.as_tensor(train_idx)),
                        batch_size=EFFECTIVE_BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_epoch, best_auprc, stale = 0, -1.0, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for (batch_indices,) in loader:
            optimizer.zero_grad(set_to_none=True)
            for micro in batch_indices.split(MICROBATCH):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids[micro].to(device),
                                   attention_mask=mask[micro].to(device)).logits
                    targets = torch.as_tensor(labels[micro.tolist()], device=device)
                    loss = nn.functional.cross_entropy(logits.float(), targets,
                                                       reduction="sum")
                (loss / len(batch_indices)).backward()
                total_loss += float(loss.detach())
            optimizer.step()
            scheduler.step()
        scores = positive_probabilities(predict_logits(model, ids, mask, stop_idx, device))
        auprc = float(average_precision_score(labels[stop_idx], scores))
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_idx),
                        "selection_auprc": auprc})
        print(f"AttentionKla single selection epoch={epoch} AUPRC={auprc:.5f}", flush=True)
        if auprc > best_auprc:
            best_epoch, best_auprc, stale = epoch, auprc, 0
        else:
            stale += 1
        if stale >= patience:
            break
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    if best_epoch < 1:
        raise RuntimeError("No AttentionKla epoch selected")
    return best_epoch, best_auprc, history


def run(lock: Path, output_dir: Path, device: torch.device, seed: int,
        max_epochs: int, patience: int) -> dict:
    if device.type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA compute node required")
    if seed < 0 or max_epochs < 1 or patience < 1:
        raise ValueError("Invalid training configuration")
    from transformers import AutoTokenizer

    split, validation_idx, _ = load_clear_lactyl(lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    labels = split.labels.astype(np.int64)
    groups = read_training_groups(lock, split, train_count)
    train_idx, stop_idx = grouped_splits(labels[:train_count], groups, seed)[0]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                                               local_files_only=True)
    encoded = tokenizer(split.sequences, padding="max_length", truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    validate_tokenized_windows(tokenizer, split.sequences, ids, mask)
    output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    start = time.monotonic()
    selected_epoch, selection_auprc, selection_history = select_epoch(
        train_idx, stop_idx, labels, ids, mask, device, seed, max_epochs, patience)
    refit_seed = seed + 1000
    set_seed(refit_seed)
    model = build_model(device)
    refit_history = fit_epochs(model, np.arange(train_count), labels, ids, mask,
                               device, selected_epoch, refit_seed)
    model.save_pretrained(output_dir / "adapter")
    scores = positive_probabilities(predict_logits(model, ids, mask, validation_idx, device))
    metrics = compute_binary_metrics(labels[validation_idx], scores, 0.5)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite AttentionKla validation scores")
    with (output_dir / "validation_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for index, score in zip(validation_idx, scores):
            record = split.records[int(index)]
            writer.writerow((record.name, record.position, record.label, float(score)))
    report = {
        "model": "AttentionKla single-network architecture retrained on locked CLEAR-Lactyl",
        "author_source_commit": AUTHOR_SOURCE_COMMIT,
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "lock_sha256": sha256(lock), "seed": seed,
        "training_rows": train_count, "validation_rows": len(validation_idx),
        "selection_training_rows": len(train_idx), "selection_rows": len(stop_idx),
        "selected_epoch": selected_epoch, "selection_auprc": selection_auprc,
        "selection_history": selection_history, "refit_history": refit_history,
        "decision_threshold": 0.5, "ensemble_size": 1, "heldout_test_scored": False,
        "protocol": "inner protein-grouped AUPRC selection; one full-training refit network",
        "max_length": MAX_LENGTH, "effective_batch": EFFECTIVE_BATCH,
        "microbatch": MICROBATCH, "eval_batch": EVAL_BATCH,
        "learning_rate": LEARNING_RATE, "optimizer": "AdamW", "scheduler": "cosine",
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT, "lora_targets": ["query", "key", "value"],
        "max_epochs": max_epochs, "patience": patience,
        "validation_metrics": metrics, "wall_seconds": time.monotonic() - start,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    del model
    torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.lock, args.output_dir, torch.device(args.device), args.seed,
                         args.epochs, args.patience), indent=2), flush=True)


if __name__ == "__main__":
    main()
