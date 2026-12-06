"""Export the locked CLEAR-Lactyl protein-group partition assignments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(lock: Path, output: Path) -> None:
    audit = json.loads(lock.read_text())
    manifest = lock.with_name("model_manifest.csv")
    if sha256(manifest) != audit["output_sha256"][manifest.name]:
        raise ValueError("Locked model manifest checksum mismatch")
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    proteins: dict[str, dict] = {}
    group_partition: dict[str, str] = {}
    partition_counts = defaultdict(lambda: [0, 0])
    for row in rows:
        accession, group, partition = (row[name] for name in
                                       ("accession", "homology_group", "partition"))
        if partition not in {"train", "validation", "internal_test"} or row["label"] not in {"0", "1"}:
            raise ValueError("Invalid locked row")
        if group_partition.setdefault(group, partition) != partition:
            raise ValueError("Homology group crosses partitions")
        current = proteins.setdefault(accession, {
            "accession": accession, "homology_group": group, "partition": partition,
            "sites": 0, "positives": 0, "putative_negatives": 0,
        })
        if current["homology_group"] != group or current["partition"] != partition:
            raise ValueError("Protein crosses groups or partitions")
        current["sites"] += 1
        current["positives" if row["label"] == "1" else "putative_negatives"] += 1
        partition_counts[partition][0] += 1
        partition_counts[partition][1] += int(row["label"])
    for partition, expected in audit["partitions"].items():
        if (partition_counts[partition] != [expected["rows"], expected["positives"]] or
                len({item["homology_group"] for item in proteins.values()
                     if item["partition"] == partition}) != expected["homology_groups"]):
            raise ValueError(f"Locked partition count mismatch: {partition}")
    if output.exists():
        raise FileExistsError(output)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("accession", "homology_group", "partition",
                                                    "sites", "positives", "putative_negatives"))
        writer.writeheader()
        writer.writerows(sorted(proteins.values(), key=lambda item: item["accession"]))
    print(f"Exported {len(proteins)} proteins and {len(group_partition)} groups to {output}")
    print(f"SHA-256: {sha256(output)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.lock, args.output)


if __name__ == "__main__":
    main()
