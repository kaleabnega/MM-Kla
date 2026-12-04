"""Frozen-embedding conventional baselines on the locked CLEAR-Lactyl split."""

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
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import grouped_splits, read_training_groups  # noqa: E402
from run_clear_positional_plm_global_single import (  # noqa: E402
    MODEL_REVISION as ESM2_REVISION, extract_protein_bank,
)


PROTBERT_REVISION = "7a894481acdc12202f0a415dd567f6cfdb698908"
FEATURE_SETS = (
    "esm2_site_window_global", "protbert_mean", "descriptors_cksaap",
    "protbert_descriptors", "protbert_cksaap", "protbert_all",
)
CLASSIFIERS = ("logistic_regression", "hist_gradient_boosting")
METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")


def records_in_order(development, test):
    return development.records + test.records


def save_scores(path: Path, records, scores: np.ndarray) -> None:
    if len(records) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores or site count")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for record, score in zip(records, scores):
            writer.writerow((record.name, record.position, record.label, float(score)))


def cached_array(path: Path, metadata: dict, extractor) -> np.ndarray:
    manifest = path.with_suffix(".json")
    if path.is_file() and manifest.is_file():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError(f"Cached feature provenance differs: {path}")
        array = np.load(path, mmap_mode="r")
        if array.shape[0] != metadata["rows"] or not np.isfinite(array).all():
            raise ValueError(f"Cached features are invalid: {path}")
        print(f"Reusing cached {path.name}: {array.shape}", flush=True)
        return array
    if path.exists() or manifest.exists():
        raise ValueError(f"Incomplete feature cache requires manual audit: {path}")
    array = np.asarray(extractor(), dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != metadata["rows"] or not np.isfinite(array).all():
        raise ValueError(f"Extracted features are invalid: {path}")
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {path.name}: {array.shape}", flush=True)
    return np.load(path, mmap_mode="r")


def esm2_site_window_global(records, proteome: Path, snapshot: Path,
                            device: torch.device) -> np.ndarray:
    proteins = load_verified_proteins(proteome, records)
    bank = extract_protein_bank(proteins, snapshot, device)
    features = np.empty((len(records), 1920), dtype=np.float32)
    global_means = {accession: states.float().mean(dim=0).numpy()
                    for accession, states in bank.items()}
    for index, record in enumerate(records):
        states = bank[record.name]
        site = record.position - 1
        if site < 25 or site + 26 > len(states):
            raise ValueError("Candidate window extends beyond verified protein")
        features[index, :640] = states[site].float().numpy()
        features[index, 640:1280] = states[site - 25:site + 26].float().mean(dim=0).numpy()
        features[index, 1280:] = global_means[record.name]
    del bank
    return features


def protbert_mean(records, snapshot: Path, device: torch.device,
                  batch_size: int) -> np.ndarray:
    from transformers import BertModel, BertTokenizer

    if snapshot.name != PROTBERT_REVISION or not (snapshot / "pytorch_model.bin").is_file():
        raise ValueError("Expected pinned, complete ProtBERT snapshot")
    tokenizer = BertTokenizer.from_pretrained(
        snapshot, local_files_only=True, do_lower_case=False,
    )
    backbone = BertModel.from_pretrained(snapshot, local_files_only=True,
                                         dtype=torch.float16).to(device).eval()
    backbone.requires_grad_(False)
    width = backbone.config.hidden_size
    if width != 1024 or backbone.config.num_hidden_layers != 30:
        raise ValueError("Unexpected ProtBERT embedding width")
    features = np.empty((len(records), width), dtype=np.float32)
    lysine_id = tokenizer.convert_tokens_to_ids("K")
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        encoded = tokenizer([" ".join(record.sequence) for record in batch],
                            padding=True, truncation=False, return_tensors="pt")
        ids = encoded["input_ids"]
        if ids.shape[1] != 53 or not torch.all(ids[:, 26] == lysine_id):
            raise ValueError("ProtBERT token alignment differs from 51-residue windows")
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            states = backbone(input_ids=ids.to(device),
                              attention_mask=encoded["attention_mask"].to(device)).last_hidden_state
        features[start:start + len(batch)] = states[:, 1:52].float().mean(dim=1).cpu().numpy()
        if (start // batch_size + 1) % 100 == 0 or start + len(batch) == len(records):
            print(f"ProtBERT windows: {start + len(batch)}/{len(records)}", flush=True)
    del backbone
    torch.cuda.empty_cache()
    return features


def assemble_features(esm2: np.ndarray, protbert: np.ndarray,
                      handcrafted: np.ndarray) -> dict[str, np.ndarray]:
    if handcrafted.shape[1] != 1627 or len(esm2) != len(protbert) or len(esm2) != len(handcrafted):
        raise ValueError("Feature families are misaligned")
    descriptors = handcrafted[:, :27]
    cksaap = handcrafted[:, 27:]
    arrays = {
        "esm2_site_window_global": esm2,
        "protbert_mean": protbert,
        "descriptors_cksaap": handcrafted,
        "protbert_descriptors": np.concatenate((protbert, descriptors), axis=1),
        "protbert_cksaap": np.concatenate((protbert, cksaap), axis=1),
        "protbert_all": np.concatenate((protbert, handcrafted), axis=1),
    }
    if tuple(arrays) != FEATURE_SETS:
        raise AssertionError("Unregistered feature set")
    return arrays


def make_classifier(name: str, setting: float | int):
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=float(setting), solver="lbfgs", max_iter=500))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=int(setting), learning_rate=0.05,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        )
    raise ValueError(name)


def settings_for(name: str) -> tuple[float | int, ...]:
    return (0.01, 0.1, 1.0) if name == "logistic_regression" else (15, 31)


def select_and_fit(name: str, features: np.ndarray, labels: np.ndarray,
                   train_idx: np.ndarray, select_idx: np.ndarray, train_count: int):
    selected, best_ap, grid = None, -1.0, []
    for setting in settings_for(name):
        model = make_classifier(name, setting)
        model.fit(features[train_idx], labels[train_idx])
        scores = model.predict_proba(features[select_idx])[:, 1]
        auprc = float(average_precision_score(labels[select_idx], scores))
        grid.append({"setting": setting, "inner_selection_auprc": auprc})
        if auprc > best_ap:
            selected, best_ap = setting, auprc
    if selected is None:
        raise RuntimeError("No conventional model selected")
    model = make_classifier(name, selected)
    model.fit(features[:train_count], labels[:train_count])
    return model, selected, grid


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This feature extraction requires a Slurm CUDA compute node")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    cache = args.output_root / "feature_cache"
    cache.mkdir(exist_ok=True)
    development, validation_idx, test = load_clear_lactyl(args.lock, add_cksaap=True)
    records = records_in_order(development, test)
    labels = np.concatenate((development.labels, test.labels)).astype(int)
    train_count = int(validation_idx[0])
    validation_end = len(development.records)
    groups = read_training_groups(args.lock, development, train_count)
    train_idx, select_idx = grouped_splits(labels[:train_count], groups, seed=42)[0]
    lock_hash, proteome_hash = sha256(args.lock), sha256(args.proteome)
    common = {"lock_sha256": lock_hash, "rows": len(records)}
    esm2 = cached_array(cache / "esm2_site_window_global.npy",
                        {**common, "proteome_sha256": proteome_hash,
                         "backbone": "facebook/esm2_t30_150M_UR50D",
                         "revision": ESM2_REVISION,
                         "definition": "full-protein candidate-site state, 51-residue state mean, full-protein state mean"},
                        lambda: esm2_site_window_global(records, args.proteome,
                                                         args.esm2_snapshot, device))
    protbert = cached_array(cache / "protbert_mean.npy",
                            {**common, "backbone": "Rostlab/prot_bert",
                             "revision": PROTBERT_REVISION,
                             "definition": "frozen 30-layer 51-residue window mean, special tokens excluded"},
                            lambda: protbert_mean(records, args.protbert_snapshot,
                                                  device, args.batch_size))
    handcrafted = np.concatenate((development.features, test.features)).astype(np.float32)
    if not np.isfinite(handcrafted).all():
        raise ValueError("Nonfinite handcrafted features")
    feature_sets = assemble_features(esm2, protbert, handcrafted)
    report = {
        "lock_sha256": lock_hash, "proteome_sha256": proteome_hash,
        "train_rows": train_count, "validation_rows": len(validation_idx),
        "test_rows": len(test.records), "inner_train_rows": len(train_idx),
        "inner_selection_rows": len(select_idx),
        "selection_protocol": "first of five seed-42 stratified protein-grouped training folds; AUPRC",
        "threshold": 0.5, "frozen_backbones": True, "heldout_test_scored": False,
        "esm2_revision": ESM2_REVISION, "protbert_revision": PROTBERT_REVISION,
        "feature_sets": {name: int(values.shape[1]) for name, values in feature_sets.items()},
        "classifiers": {},
    }
    results_dir = args.output_root / "models"
    results_dir.mkdir(exist_ok=True)
    for feature_name, values in feature_sets.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite input: {feature_name}")
        features = np.asarray(values, dtype=np.float32)
        for classifier_name in CLASSIFIERS:
            name = f"{classifier_name}__{feature_name}"
            print(f"Fitting {name}", flush=True)
            started = time.monotonic()
            model, selected, grid = select_and_fit(
                classifier_name, features, labels, train_idx, select_idx, train_count)
            validation_scores = model.predict_proba(features[validation_idx])[:, 1]
            save_scores(results_dir / f"{name}_validation.csv",
                        development.records[train_count:], validation_scores)
            report["classifiers"][name] = {
                "feature_set": feature_name, "classifier": classifier_name,
                "selected_setting": selected, "inner_grid": grid,
                "validation_metrics": compute_binary_metrics(
                    labels[validation_idx], validation_scores, 0.5),
                "fit_seconds": time.monotonic() - started,
            }
            joblib.dump(model, results_dir / f"{name}.joblib")
            (args.output_root / "development_report.json").write_text(
                json.dumps(report, indent=2) + "\n")
    if len(report["classifiers"]) != len(FEATURE_SETS) * len(CLASSIFIERS):
        raise RuntimeError("Incomplete development comparison")
    for feature_name, values in feature_sets.items():
        features = np.asarray(values, dtype=np.float32)
        for classifier_name in CLASSIFIERS:
            name = f"{classifier_name}__{feature_name}"
            model = joblib.load(results_dir / f"{name}.joblib")
            scores = model.predict_proba(features[validation_end:])[:, 1]
            save_scores(results_dir / f"{name}_heldout.csv", test.records, scores)
            report["classifiers"][name]["heldout_metrics"] = compute_binary_metrics(
                test.labels, scores, 0.5)
    report["heldout_test_scored"] = True
    (args.output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: value["heldout_metrics"] for name, value in report["classifiers"].items()},
                     indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--esm2-snapshot", type=Path, required=True)
    parser.add_argument("--protbert-snapshot", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
