from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from build_clear_kladb_evaluation import build  # noqa: E402


COLUMNS = ("accession", "position_1based", "window_51aa", "label", "homology_group", "partition")


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


class ClearKladbEvaluationTests(unittest.TestCase):
    def test_filters_complete_groups_and_samples_without_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            clear_path, kladb_path = base / "clear.csv", base / "kladb.csv"
            forward, reverse = base / "k2c.tsv", base / "c2k.tsv"
            clear = [dict(zip(COLUMNS, ("C1", "1", "WC1", "1", "C1", "train")))]
            kladb = []
            for partition in ("train", "validation", "internal_test", "external_test"):
                accession = partition.upper()
                for site in range(7):
                    kladb.append(dict(zip(COLUMNS, (
                        accession, str(site + 1), f"W{accession}{site}",
                        "1" if site == 0 else "0", accession, partition,
                    ))))
            kladb.extend([
                dict(zip(COLUMNS, ("X", "1", "WX", "1", "G", "external_test"))),
                dict(zip(COLUMNS, ("Y", "1", "WY", "0", "G", "external_test"))),
                dict(zip(COLUMNS, ("Z", "1", "WC1", "0", "Z", "external_test"))),
            ])
            write_rows(clear_path, clear)
            write_rows(kladb_path, kladb)
            forward.write_text("X\tC1\t100\t1\t1\n")
            reverse.write_text("C1\tX\t100\t1\t1\n")
            output = base / "out"
            audit = build(clear_path, kladb_path, forward, reverse, output, seed=42)
            self.assertEqual(audit["excluded_kladb_homology_groups"], 2)
            self.assertEqual(audit["exact_window_overlap_accessions"], 1)
            self.assertEqual(audit["cohorts"]["study_external_1to5.csv"]["positives"], 1)
            self.assertEqual(audit["cohorts"]["study_external_1to5.csv"]["putative_negatives"], 5)
            self.assertEqual(audit["cohorts"]["pooled_exploratory_1to5.csv"]["rows"], 24)
            with (output / "study_external_1to5.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["accession"] for row in rows}, {"EXTERNAL_TEST"})
            self.assertEqual(json.loads((output / "audit.json").read_text())["negative_sample_seed"], 42)
            first = (output / "study_external_1to5.csv").read_bytes()
            build(clear_path, kladb_path, forward, reverse, output, seed=42)
            self.assertEqual((output / "study_external_1to5.csv").read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
