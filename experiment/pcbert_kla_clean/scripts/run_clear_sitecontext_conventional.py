"""Feature-only controls aligned with SiteContext-Kla on CLEAR-Lactyl."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.features import AMINO_ACIDS  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups  # noqa: E402


ESM2_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"
ESM2_DEFINITION = (
    "full-protein candidate-site state, 51-residue state mean, full-protein state mean"
)
CLASSIFIERS = ("logistic_regression", "hist_gradient_boosting")
AA_INDEX = {amino_acid: index for index, amino_acid in enumerate(AMINO_ACIDS)}


def load_esm2_cache(path: Path, lock_hash: str, proteome_hash: str,
                    rows: int) -> np.ndarray:
    metadata = json.loads(path.with_suffix(".json").read_text())
    expected = {
        "lock_sha256": lock_hash,
        "rows": rows,
        "proteome_sha256": proteome_hash,
        "backbone": "facebook/esm2_t30_150M_UR50D",
        "revision": ESM2_REVISION,
        "definition": ESM2_DEFINITION,
    }
    if metadata != expected:
        raise ValueError("Frozen ESM2 cache provenance does not match locked inputs")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (rows, 1920) or values.dtype != np.float32:
        raise ValueError("Frozen ESM2 cache has unexpected shape or dtype")
    if not np.isfinite(values).all():
        raise ValueError("Frozen ESM2 cache contains nonfinite values")
    return values


def encode_local_windows(records) -> np.ndarray:
    width = 51 * len(AMINO_ACIDS)
    features = np.zeros((len(records), width), dtype=np.float32)
    for row_index, record in enumerate(records):
        sequence = record.sequence
        if len(sequence) != 51 or sequence[25] != "K" or set(sequence) - AA_INDEX.keys():
            raise ValueError(f"Invalid site-centered local window at row {row_index}")
        columns = [position * len(AMINO_ACIDS) + AA_INDEX[residue]
                   for position, residue in enumerate(sequence)]
        features[row_index, columns] = 1.0
    return features


def assemble_features(esm2: np.ndarray, local: np.ndarray) -> np.ndarray:
    if (esm2.ndim != 2 or esm2.shape[1] != 1920 or local.ndim != 2 or
            local.shape != (len(esm2), 51 * len(AMINO_ACIDS))):
        raise ValueError("Site, protein, and local features are misaligned")
    # The cached middle block is a local ESM2 mean, not an input to this control.
    features = np.concatenate((esm2[:, :640], esm2[:, 1280:1920], local), axis=1)
    if not np.isfinite(features).all():
        raise ValueError("Conventional baseline contains nonfinite features")
    return features


def make_classifier(name: str, setting: float | int, seed: int = 42):
    if name == "logistic_regression":
        transformer = ColumnTransformer(
            [("esm2", StandardScaler(), slice(0, 1280)),
             ("window", "passthrough", slice(1280, 2300))],
            remainder="drop", sparse_threshold=0,
        )
        return make_pipeline(transformer, LogisticRegression(
            C=float(setting), solver="lbfgs", max_iter=1000,
        ))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=int(setting), learning_rate=0.05,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )
    raise ValueError(name)


def settings_for(name: str) -> tuple[float | int, ...]:
    if name == "logistic_regression":
        return (0.01, 0.1, 1.0)
    if name == "hist_gradient_boosting":
        return (15, 31)
    raise ValueError(name)


def select_and_fit(name: str, features: np.ndarray, labels: np.ndarray,
                   training_count: int, folds) -> tuple[object, float | int, list[dict]]:
    if not 0 < training_count < len(features) or len(features) != len(labels):
        raise ValueError("Invalid training boundary")
    selection = []
    for setting in settings_for(name):
        fold_scores = []
        for train_idx, select_idx in folds:
            if (np.any(train_idx >= training_count) or
                    np.any(select_idx >= training_count)):
                raise ValueError("Model selection includes non-training rows")
            model = make_classifier(name, setting)
            model.fit(features[train_idx], labels[train_idx])
            scores = model.predict_proba(features[select_idx])[:, 1]
            fold_scores.append(float(average_precision_score(labels[select_idx], scores)))
        selection.append({"setting": setting, "fold_auprc": fold_scores,
                          "mean_auprc": float(np.mean(fold_scores))})
    selected = max(selection, key=lambda entry: entry["mean_auprc"])["setting"]
    model = make_classifier(name, selected)
    model.fit(features[:training_count], labels[:training_count])
    return model, selected, selection


def save_scores(path: Path, records, scores: np.ndarray) -> None:
    if len(records) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid prediction scores or site count")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for record, score in zip(records, scores):
            writer.writerow((record.name, record.position, record.label, float(score)))


def run(args: argparse.Namespace) -> dict:
    if args.output_root.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_root}")
    development, validation_idx, heldout = load_clear_lactyl(args.lock)
    records = development.records + heldout.records
    labels = np.concatenate((development.labels, heldout.labels)).astype(int)
    training_count = int(validation_idx[0])
    validation_end = len(development.records)
    groups = read_training_groups(args.lock, development, training_count)
    folds = grouped_splits(labels[:training_count], groups, seed=42)
    lock_hash = sha256(args.lock)
    proteome_hash = sha256(args.proteome)
    esm2 = load_esm2_cache(args.esm2_cache, lock_hash, proteome_hash, len(records))
    features = assemble_features(esm2, encode_local_windows(records))

    args.output_root.mkdir(parents=True)
    results_dir = args.output_root / "models"
    results_dir.mkdir()
    report = {
        "protocol": "SiteContext-Kla-aligned frozen-feature conventional baselines",
        "lock_sha256": lock_hash,
        "manifest_sha256": sha256(args.lock.with_name("model_manifest.csv")),
        "proteome_sha256": proteome_hash,
        "esm2_cache_sha256": sha256(args.esm2_cache),
        "esm2_revision": ESM2_REVISION,
        "features": {
            "width": int(features.shape[1]),
            "candidate_site_esm2": [0, 640],
            "full_protein_esm2_mean": [640, 1280],
            "ordered_local_one_hot": [1280, int(features.shape[1])],
            "amino_acid_order": AMINO_ACIDS,
            "window_positions": "-25 to +25, central lysine at position 0",
        },
        "training_rows": training_count,
        "validation_rows": len(validation_idx),
        "heldout_rows": len(heldout.records),
        "selection": "five seed-42 stratified protein-grouped folds of training only; mean AUPRC",
        "refit": "all training rows only; validation and held-out labels not used for fitting or selection",
        "threshold": 0.5,
        "classifiers": {},
    }
    for name in CLASSIFIERS:
        print(f"Selecting and fitting {name}", flush=True)
        started = time.monotonic()
        model, setting, selection = select_and_fit(
            name, features, labels, training_count, folds,
        )
        validation_scores = model.predict_proba(features[validation_idx])[:, 1]
        heldout_scores = model.predict_proba(features[validation_end:])[:, 1]
        save_scores(results_dir / f"{name}_validation.csv",
                    development.records[training_count:], validation_scores)
        save_scores(results_dir / f"{name}_heldout.csv", heldout.records, heldout_scores)
        joblib.dump(model, results_dir / f"{name}.joblib")
        report["classifiers"][name] = {
            "selected_setting": setting,
            "selection_grid": selection,
            "fit_and_score_seconds": time.monotonic() - started,
            "validation_metrics": compute_binary_metrics(
                labels[validation_idx], validation_scores, 0.5),
            "heldout_metrics": compute_binary_metrics(
                heldout.labels, heldout_scores, 0.5),
        }
        (args.output_root / "progress.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--esm2-cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
