"""Build score-independent KlaDB evaluation cohorts disjoint from CLEAR-Lactyl."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


KEYS = ("accession", "position_1based", "window_51aa", "label")
PARTITIONS = ("train", "validation", "internal_test", "external_test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        required = set(KEYS) | {"homology_group", "partition"}
        if not required.issubset(columns):
            raise ValueError(f"Missing manifest columns in {path}: {required - set(columns)}")
        rows = list(reader)
    if not rows or any(row["label"] not in {"0", "1"} for row in rows):
        raise ValueError(f"Empty manifest or invalid label in {path}")
    return rows, columns


def qualifying_kladb_accessions(
    kladb_to_clear: Path, clear_to_kladb: Path,
    kladb_accessions: set[str], clear_accessions: set[str],
) -> tuple[set[str], dict[str, int]]:
    qualifying: set[str] = set()
    counts: dict[str, int] = {}
    for path, reverse in ((kladb_to_clear, False), (clear_to_kladb, True)):
        count = 0
        with path.open(newline="") as handle:
            for fields in csv.reader(handle, delimiter="\t"):
                if len(fields) != 5:
                    raise ValueError(f"Malformed MMseqs2 hit in {path}: {fields}")
                left, right = (fields[1], fields[0]) if reverse else (fields[0], fields[1])
                # Search FASTAs include candidates later excluded by the locked splits.
                if left not in kladb_accessions or right not in clear_accessions:
                    continue
                identity, query_coverage, target_coverage = map(float, fields[2:])
                if identity >= 30 and query_coverage >= 0.8 and target_coverage >= 0.8:
                    qualifying.add(left)
                    count += 1
        counts[path.name] = count
    return qualifying, counts


def ordered_sample(rows: list[dict[str, str]], negative_ratio: int, seed: int) -> list[dict[str, str]]:
    positives = [row for row in rows if row["label"] == "1"]
    negatives = [row for row in rows if row["label"] == "0"]
    target = negative_ratio * len(positives)
    if not positives or len(negatives) < target:
        raise ValueError(f"Need {target} negatives for {len(positives)} positives; found {len(negatives)}")

    def rank(row: dict[str, str]) -> tuple[str, str, str]:
        identity = "\t".join(row[field] for field in KEYS[:3])
        digest = hashlib.sha256(f"{seed}\t{identity}".encode("ascii")).hexdigest()
        return digest, row["accession"], row["position_1based"]

    selected = positives + sorted(negatives, key=rank)[:target]
    return sorted(selected, key=lambda row: (row["accession"], int(row["position_1based"])))


def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts(rows: list[dict[str, str]]) -> dict[str, int]:
    labels = Counter(row["label"] for row in rows)
    return {
        "rows": len(rows), "positives": labels["1"], "putative_negatives": labels["0"],
        "proteins": len({row["accession"] for row in rows}),
        "homology_groups": len({row["homology_group"] for row in rows}),
    }


def build(
    clear_manifest: Path, kladb_manifest: Path, kladb_to_clear: Path,
    clear_to_kladb: Path, output_dir: Path, *, negative_ratio: int = 5, seed: int = 42,
) -> dict[str, object]:
    if negative_ratio < 1:
        raise ValueError("Negative ratio must be positive")
    clear, _ = read_manifest(clear_manifest)
    kladb, columns = read_manifest(kladb_manifest)
    if {row["partition"] for row in kladb} != set(PARTITIONS):
        raise ValueError("KlaDB manifest does not have the four locked partitions")
    clear_accessions = {row["accession"] for row in clear}
    kladb_accessions = {row["accession"] for row in kladb}
    cross_hits, hit_counts = qualifying_kladb_accessions(
        kladb_to_clear, clear_to_kladb, kladb_accessions, clear_accessions,
    )
    shared_accessions = clear_accessions & kladb_accessions
    clear_windows = {row["window_51aa"] for row in clear}
    exact_window_accessions = {row["accession"] for row in kladb if row["window_51aa"] in clear_windows}
    excluded_accessions = cross_hits | shared_accessions | exact_window_accessions
    excluded_groups = {row["homology_group"] for row in kladb if row["accession"] in excluded_accessions}
    retained = [row for row in kladb if row["homology_group"] not in excluded_groups]
    residual_windows = {row["window_51aa"] for row in retained} & clear_windows
    if residual_windows or {row["accession"] for row in retained} & clear_accessions:
        raise ValueError("Cross-dataset exact overlap remains after homology-group filtering")

    study = [row for row in retained if row["partition"] == "external_test"]
    selected_study = ordered_sample(study, negative_ratio, seed)
    selected_pooled = ordered_sample(retained, negative_ratio, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "study_external_full.csv": study,
        "study_external_1to5.csv": selected_study,
        "pooled_exploratory_full.csv": retained,
        "pooled_exploratory_1to5.csv": selected_pooled,
    }
    for name, rows in files.items():
        write_csv(output_dir / name, rows, columns)
    report: dict[str, object] = {
        "protocol": "CLEAR-disjoint KlaDB human evaluation, no model-score-based selection",
        "negative_definition": "Unreported lysines; putative negatives, not confirmed non-Kla",
        "homology_filter": "Bidirectional MMseqs2 >=30% identity, >=80% coverage of both full proteins, E<=0.001; exclude entire KlaDB homology group if any member hits any CLEAR protein",
        "cross_dataset_hit_counts": hit_counts,
        "shared_accessions": len(shared_accessions),
        "exact_window_overlap_accessions": len(exact_window_accessions),
        "cross_hit_accessions": len(cross_hits),
        "excluded_kladb_homology_groups": len(excluded_groups),
        "residual_exact_windows": len(residual_windows),
        "negative_to_positive_ratio": negative_ratio,
        "negative_sample_seed": seed,
        "sample_rule": "Keep all eligible positives; rank eligible negatives by SHA-256(seed, accession, position, window), then take ratio times positive count",
        "source_partition_counts_before_filter": {
            partition: counts([row for row in kladb if row["partition"] == partition])
            for partition in PARTITIONS
        },
        "source_partition_counts_after_filter": {
            partition: counts([row for row in retained if row["partition"] == partition])
            for partition in PARTITIONS
        },
        "cohorts": {name: counts(rows) for name, rows in files.items()},
        "interpretation": {
            "study_external": "Original KlaDB study-held-out partition only; separately collected evidence relative to KlaDB development, but not proven independent of CLEAR curation or earlier project exploration",
            "pooled_exploratory": "Includes KlaDB training, validation, internal test, and external test; not a study-held-out or untouched external test",
        },
        "input_sha256": {
            "clear_manifest": sha256(clear_manifest),
            "kladb_manifest": sha256(kladb_manifest),
            "kladb_to_clear_hits": sha256(kladb_to_clear),
            "clear_to_kladb_hits": sha256(clear_to_kladb),
        },
        "output_sha256": {name: sha256(output_dir / name) for name in files},
    }
    (output_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear-manifest", type=Path, required=True)
    parser.add_argument("--kladb-manifest", type=Path, required=True)
    parser.add_argument("--kladb-to-clear", type=Path, required=True)
    parser.add_argument("--clear-to-kladb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = build(
        args.clear_manifest, args.kladb_manifest, args.kladb_to_clear,
        args.clear_to_kladb, args.output_dir,
        negative_ratio=args.negative_ratio, seed=args.seed,
    )
    print(json.dumps(report["cohorts"], indent=2))


if __name__ == "__main__":
    main()
