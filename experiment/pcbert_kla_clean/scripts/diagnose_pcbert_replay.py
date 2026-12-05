"""Diagnose validation-score differences for a saved CLEAR-Lactyl PCBert checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from torch import nn  # noqa: E402

from pcbert_kla_clean.backbones import load_tokenizer  # noqa: E402
from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.datasets import make_loader  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.training import build_model, predict  # noqa: E402


def compare(reference: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> dict:
    difference = np.abs(scores - reference)
    changed = np.flatnonzero((scores >= 0.5) != (reference >= 0.5))
    return {
        "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "p99_absolute_difference": float(np.quantile(difference, 0.99)),
        "threshold_flip_indices": changed.tolist(),
        "threshold_flip_scores": [
            {"reference": float(reference[i]), "replay": float(scores[i]),
             "label": int(labels[i])} for i in changed
        ],
        "metrics": {key: float(value) for key, value in
                    compute_binary_metrics(labels, scores).items()},
    }


def run(args) -> dict:
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic must run on a Slurm GPU compute node")
    saved = args.saved
    config = json.loads((saved / "run_config.json").read_text())
    if (config["architecture"] != "baseline" or config["seed"] != 42 or
            config["training_rows"] != 20599 or config["validation_rows"] != 2944):
        raise ValueError("Unexpected saved run configuration")
    development, indices, _ = load_clear_lactyl(args.lock)
    scaler = joblib.load(saved / "feature_scaler_development.joblib")
    original_style = np.zeros_like(development.features, dtype=np.float32)
    train_indices = np.setdiff1d(np.arange(len(development.records)), indices)
    original_style[train_indices] = scaler.transform(development.features[train_indices])
    original_style[indices] = scaler.transform(development.features[indices])
    replay_style = scaler.transform(development.features).astype(np.float32)
    feature_difference = float(np.max(np.abs(original_style[indices] - replay_style[indices])))
    tokenizer = load_tokenizer(config["model_name"], None)
    model = build_model(Namespace(**config), development.features.shape[1], device)
    model.load_state_dict(torch.load(saved / "baseline_development.pt",
                                     map_location=device, weights_only=True), strict=True)
    with (saved / "validation_predictions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(indices) or any(
            row["name"] != development.records[int(i)].name or
            int(row["position"]) != development.records[int(i)].position or
            row["sequence"] != development.records[int(i)].sequence or
            int(row["true_label"]) != development.records[int(i)].label
            for row, i in zip(rows, indices)):
        raise ValueError("Archived validation sites do not match the locked split")
    reference = np.asarray([float(row["score"]) for row in rows])
    labels = development.labels[indices].astype(int)

    def score(features: np.ndarray, batch_size: int) -> np.ndarray:
        loader = make_loader(development, indices, features, tokenizer, batch_size,
                             False, config["max_length"], "protbert_spaced")
        _, observed_labels, values = predict(model, loader, nn.BCELoss(), device)
        if not np.array_equal(observed_labels.astype(int), labels):
            raise ValueError("Validation labels or order changed")
        return values

    default_first = score(original_style, 4)
    default_second = score(original_style, 4)
    replay = score(replay_style, 4)
    initial_tf32 = {
        "matmul": torch.backends.cuda.matmul.allow_tf32,
        "cudnn": torch.backends.cudnn.allow_tf32,
    }
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tf32_disabled = score(original_style, 4)
    report = {
        "training_commit": args.training_commit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "initial_tf32": initial_tf32,
        "validation_rows": len(indices),
        "feature_max_absolute_difference": feature_difference,
        "repeated_inference_max_absolute_difference": float(
            np.max(np.abs(default_first - default_second))),
        "feature_path_max_absolute_difference": float(
            np.max(np.abs(default_first - replay))),
        "archived": {key: float(value) for key, value in
                     compute_binary_metrics(labels, reference).items()},
        "default": compare(reference, default_first, labels),
        "tf32_disabled": compare(reference, tf32_disabled, labels),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
