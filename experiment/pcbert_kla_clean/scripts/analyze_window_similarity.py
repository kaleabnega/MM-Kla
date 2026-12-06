"""Measure train-to-test window similarity and stratify frozen predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

AA = "ACDEFGHIKLMNPQRSTVWY"
BANDS = (("<30%", 0.0, 0.30), ("30-<50%", 0.30, 0.50),
         ("50-<70%", 0.50, 0.70), (">=70%", 0.70, 1.01))
COMPARATOR_FILENAMES = {
    "pcbert_kla": "pcbert_kla", "deepkla": "deepkla_aligned",
    "hybridkla": "hybridkla_aligned",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def key(row: dict[str, str]) -> tuple[str, int, int]:
    return row["accession"], int(row["position_1based"]), int(row["label"])


def encode(windows: list[str]) -> np.ndarray:
    mapping = {aa: index for index, aa in enumerate(AA)}
    if not windows:
        raise ValueError("No windows to compare")
    result = np.empty((len(windows), 51), dtype=np.int64)
    for index, window in enumerate(windows):
        if len(window) != 51 or window[25] != "K" or set(window) - set(AA):
            raise ValueError(f"Invalid 51-residue window at row {index}")
        result[index] = [mapping[aa] for aa in window]
    return result


def shifted_slices(shift: int) -> tuple[slice, slice, int]:
    length = 51 - abs(shift)
    return slice(max(0, shift), max(0, shift) + length), \
        slice(max(0, -shift), max(0, -shift) + length), length


def score_similarity(train_tokens: np.ndarray, query_tokens: np.ndarray,
                     device: torch.device, chunk_size: int = 256) -> dict[str, np.ndarray]:
    """Exhaustive 51-aa centered and >=41-aa shifted ungapped identities."""
    if train_tokens.ndim != 2 or query_tokens.ndim != 2 or train_tokens.shape[1] != 51 \
            or query_tokens.shape[1] != 51 or len(train_tokens) == 0:
        raise ValueError("Expected nonempty 51-residue token matrices")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    train = F.one_hot(torch.as_tensor(train_tokens, device=device), 20).to(dtype)
    queries = F.one_hot(torch.as_tensor(query_tokens, device=device), 20).to(dtype)
    count = len(query_tokens)
    aligned_matches = np.empty(count, dtype=np.int16)
    aligned_index = np.empty(count, dtype=np.int32)
    local_identity = np.empty(count, dtype=np.float32)
    local_matches = np.empty(count, dtype=np.int16)
    local_overlap = np.empty(count, dtype=np.int16)
    local_index = np.empty(count, dtype=np.int32)
    local_shift = np.empty(count, dtype=np.int8)
    shifts = [0] + [signed * offset for offset in range(1, 11) for signed in (-1, 1)]
    with torch.inference_mode():
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            batch = queries[start:stop]
            best = torch.full((stop - start,), -1.0, device=device)
            for shift in shifts:
                query_slice, train_slice, overlap = shifted_slices(shift)
                q = batch[:, query_slice, :].reshape(stop - start, -1)
                t = train[:, train_slice, :].reshape(len(train_tokens), -1)
                matches, indices = (q @ t.T).max(dim=1)
                fraction = matches.float() / overlap
                update = fraction > best
                best = torch.where(update, fraction, best)
                selection = slice(start, stop)
                mask = update.cpu().numpy()
                if shift == 0:
                    aligned_matches[selection] = matches.cpu().numpy().astype(np.int16)
                    aligned_index[selection] = indices.cpu().numpy().astype(np.int32)
                local_identity[selection][mask] = fraction.cpu().numpy()[mask]
                local_matches[selection][mask] = matches.cpu().numpy()[mask].astype(np.int16)
                local_overlap[selection][mask] = overlap
                local_index[selection][mask] = indices.cpu().numpy()[mask].astype(np.int32)
                local_shift[selection][mask] = shift
            print(f"Scored window similarities: {stop}/{count}", flush=True)
    if ((aligned_matches < 1) | (aligned_matches > 51)).any() or \
            ((local_identity < 0) | (local_identity > 1)).any():
        raise ValueError("Out-of-range similarity score")
    return {
        "aligned_matches": aligned_matches, "aligned_index": aligned_index,
        "local_identity": local_identity, "local_matches": local_matches,
        "local_overlap": local_overlap, "local_index": local_index,
        "local_shift": local_shift,
    }


def verify_similarity(train: np.ndarray, queries: np.ndarray, result: dict[str, np.ndarray]) -> None:
    indices = np.linspace(0, len(queries) - 1, min(5, len(queries)), dtype=int)
    for index in indices:
        centered = (train == queries[index]).sum(axis=1)
        if int(centered.max()) != result["aligned_matches"][index]:
            raise ValueError("GPU centered similarity disagrees with exhaustive CPU check")
        best = 0.0
        for shift in range(-10, 11):
            query_slice, train_slice, overlap = shifted_slices(shift)
            matches = (train[:, train_slice] == queries[index, query_slice]).sum(axis=1)
            best = max(best, float(matches.max()) / overlap)
        if abs(best - float(result["local_identity"][index])) > 1e-6:
            raise ValueError("GPU shifted similarity disagrees with exhaustive CPU check")


def write_similarity(path: Path, rows: list[dict[str, str]], train: list[dict[str, str]],
                     values: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "homology_group",
                         "max_centered_identity", "centered_train_accession",
                         "centered_train_position_1based", "max_local_identity",
                         "local_matches", "local_overlap", "local_shift",
                         "local_train_accession", "local_train_position_1based"))
        for index, row in enumerate(rows):
            aligned = train[int(values["aligned_index"][index])]
            local = train[int(values["local_index"][index])]
            writer.writerow((row["accession"], row["position_1based"], row["label"],
                             row["homology_group"],
                             float(values["aligned_matches"][index]) / 51,
                             aligned["accession"], aligned["position_1based"],
                             float(values["local_identity"][index]),
                             int(values["local_matches"][index]),
                             int(values["local_overlap"][index]),
                             int(values["local_shift"][index]),
                             local["accession"], local["position_1based"]))


def prediction_path(root: Path, name: str, seed: int) -> Path:
    if name in COMPARATOR_FILENAMES:
        return root / f"comparators_seed_{seed}" / f"{COMPARATOR_FILENAMES[name]}_predictions.csv"
    return root / f"{name}_seed_{seed}.csv"


def analyze_predictions(root: Path, rows: list[dict[str, str]],
                        local_identity: np.ndarray, output: Path,
                        expected_manifest_hash: str | None = None) -> dict:
    from pcbert_kla_clean.metrics import compute_binary_metrics

    report = json.loads((root / "summary.json").read_text())
    if (report.get("rows", report.get("test_rows")) != len(rows) or
            (expected_manifest_hash is not None and
             report.get("external_manifest_sha256") != expected_manifest_hash)):
        raise ValueError(f"Prediction report does not match the site manifest: {root}")
    seeds = report["seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5 or report["decision_threshold"] != 0.5:
        raise ValueError(f"Unexpected seeds or threshold: {root}")
    expected = [key(row) for row in rows]
    labels = np.array([item[2] for item in expected], dtype=np.int64)
    bands = {}
    for name, low, high in BANDS:
        mask = (local_identity >= low) & (local_identity < high)
        y = labels[mask]
        bands[name] = {
            "rows": int(mask.sum()), "positives": int(y.sum()),
            "putative_negatives": int((y == 0).sum()),
            "prevalence": float(y.mean()) if len(y) else None,
            "identity_range": [low, high], "models": {},
        }
    for name in report["summary"]:
        for seed in seeds:
            path = prediction_path(root, name, seed)
            prediction_rows = read_rows(path)
            if [key(row) for row in prediction_rows] != expected:
                raise ValueError(f"Prediction sites differ from manifest: {path}")
            scores = np.array([float(row["score"]) for row in prediction_rows])
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError(f"Invalid saved scores: {path}")
            for band, low, high in BANDS:
                mask = (local_identity >= low) & (local_identity < high)
                y = labels[mask]
                metrics = (compute_binary_metrics(y, scores[mask], 0.5)
                           if len(np.unique(y)) == 2 else None)
                bands[band]["models"].setdefault(name, {})[str(seed)] = metrics
    for band in bands.values():
        for name, runs in band["models"].items():
            valid = [value for value in runs.values() if value is not None]
            band["models"][name] = {
                "individual": runs,
                "mean": ({metric: float(np.mean([run[metric] for run in valid]))
                          for metric in valid[0]} if valid else None),
                "std": ({metric: float(np.std([run[metric] for run in valid], ddof=1))
                         for metric in valid[0]} if len(valid) > 1 else None),
            }
    output.write_text(json.dumps({"prediction_root": str(root), "seeds": seeds,
                                  "decision_threshold": 0.5, "bands": bands}, indent=2) + "\n")
    return bands


def run(args) -> None:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    audit = json.loads(args.clear_lock.read_text())
    manifest = args.clear_lock.with_name("model_manifest.csv")
    if sha256(manifest) != audit["output_sha256"][manifest.name]:
        raise ValueError("CLEAR-Lactyl manifest checksum mismatch")
    clear_rows = read_rows(manifest)
    train = [row for row in clear_rows if row["partition"] == "train"]
    clear_test = [row for row in clear_rows if row["partition"] == "internal_test"]
    if (len(train) != audit["partitions"]["train"]["rows"] or
            len(clear_test) != audit["partitions"]["internal_test"]["rows"]):
        raise ValueError("CLEAR split counts differ from audit")
    external_audit = json.loads(args.external_audit.read_text())
    external_full_path = args.external_audit.with_name("study_external_full.csv")
    external_sample_path = args.external_audit.with_name("study_external_1to5.csv")
    for path in (external_full_path, external_sample_path):
        if sha256(path) != external_audit["output_sha256"][path.name]:
            raise ValueError(f"External manifest checksum mismatch: {path}")
    external_full = read_rows(external_full_path)
    external_sample = read_rows(external_sample_path)
    full_indices = {key(row): index for index, row in enumerate(external_full)}
    if len(full_indices) != len(external_full):
        raise ValueError("Duplicate external full-cohort sites")
    sample_indices = [full_indices[key(row)] for row in external_sample]
    train_accessions = {row["accession"] for row in train}
    train_windows = {row["window_51aa"] for row in train}
    for cohort in (clear_test, external_full):
        if any(row["accession"] in train_accessions or row["window_51aa"] in train_windows
               for row in cohort):
            raise ValueError("Train-to-test exact accession or window overlap")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Window similarity analysis requires a Slurm GPU compute node")
    args.output_dir.mkdir(parents=True)
    train_tokens = encode([row["window_51aa"] for row in train])
    results = {}
    for cohort_name, rows in (("clear_heldout", clear_test),
                              ("kladb_study_full", external_full)):
        query_tokens = encode([row["window_51aa"] for row in rows])
        values = score_similarity(train_tokens, query_tokens, device)
        verify_similarity(train_tokens, query_tokens, values)
        if (values["aligned_matches"] == 51).any():
            raise ValueError("Exact 51-residue train-to-test window overlap")
        write_similarity(args.output_dir / f"{cohort_name}_similarity.csv", rows, train, values)
        results[cohort_name] = values
    sampled = {name: array[sample_indices] for name, array in results["kladb_study_full"].items()}
    write_similarity(args.output_dir / "kladb_study_1to5_similarity.csv",
                     external_sample, train, sampled)
    cohorts = (
        ("clear_heldout", clear_test, args.clear_predictions, None),
        ("kladb_study_full", external_full, args.external_full_predictions,
         sha256(external_full_path)),
        ("kladb_study_1to5", external_sample, args.external_sample_predictions,
         sha256(external_sample_path)),
    )
    for name, rows, root, digest in cohorts:
        values = sampled if name == "kladb_study_1to5" else results[name]
        bands = analyze_predictions(root, rows, values["local_identity"],
                                    args.output_dir / f"{name}_stratified.json", digest)
        print(f"{name}: " + ", ".join(
            f"{band}={result['rows']} ({result['positives']} positive)"
            for band, result in bands.items()), flush=True)
    (args.output_dir / "provenance.json").write_text(json.dumps({
        "method": "Exhaustive maximum amino-acid identity among all 20599 training windows",
        "centered": "51 aligned residues around the candidate lysine",
        "local": "Best ungapped identity over shifts -10..10 with at least 41 overlapping residues",
        "strata": [list(band) for band in BANDS],
        "clear_lock_sha256": sha256(args.clear_lock),
        "clear_manifest_sha256": sha256(manifest),
        "external_audit_sha256": sha256(args.external_audit),
        "external_full_sha256": sha256(external_full_path),
        "external_1to5_sha256": sha256(external_sample_path),
        "prediction_roots": {name: str(root) for name, _, root, _ in cohorts},
        "threshold": 0.5,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clear-lock", "external-audit", "clear-predictions",
                 "external-full-predictions", "external-sample-predictions", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
