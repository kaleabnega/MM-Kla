"""Input-contract tests for standalone SiteContext-Kla inference."""

from __future__ import annotations

import importlib.util
import csv
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "predict_sitecontext_kla.py"
SPEC = importlib.util.spec_from_file_location("predict_sitecontext_kla", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class InputTests(unittest.TestCase):
    def test_example_inputs(self):
        examples = SCRIPT.parents[1] / "examples"
        proteins = MODULE.read_proteins(examples / "proteins.fasta")
        sites = MODULE.read_sites(examples / "sites.csv", proteins)
        self.assertEqual([(site.name, site.position) for site in sites],
                         [("O75531", 32), ("O75531", 54)])
        self.assertTrue(all(site.sequence[25] == "K" for site in sites))
        with (examples / "example_output.csv").open(newline="") as handle:
            output = list(csv.DictReader(handle))
        self.assertEqual([(row["accession"], int(row["position_1based"])) for row in output],
                         [(site.name, site.position) for site in sites])
        with (examples / "reference_scores_seed_42.csv").open(newline="") as handle:
            reference = list(csv.DictReader(handle))
        self.assertTrue(all(abs(float(actual["score"]) - float(saved["score"])) < 1e-3
                            for actual, saved in zip(output, reference)))

    def test_rejects_missing_protein_and_non_lysine(self):
        examples = SCRIPT.parents[1] / "examples"
        proteins = MODULE.read_proteins(examples / "proteins.fasta")
        with tempfile.TemporaryDirectory() as directory:
            sites = Path(directory) / "sites.csv"
            sites.write_text("accession,position_1based\nUNKNOWN,32\n")
            with self.assertRaisesRegex(ValueError, "Missing protein"):
                MODULE.read_sites(sites, proteins)
            sites.write_text("accession,position_1based\nO75531,34\n")
            with self.assertRaisesRegex(ValueError, "central lysine"):
                MODULE.read_sites(sites, proteins)

    def test_rejects_duplicate_sites_and_short_flanks(self):
        examples = SCRIPT.parents[1] / "examples"
        proteins = MODULE.read_proteins(examples / "proteins.fasta")
        with tempfile.TemporaryDirectory() as directory:
            sites = Path(directory) / "sites.csv"
            sites.write_text("accession,position_1based\nO75531,32\nO75531,32\n")
            with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
                MODULE.read_sites(sites, proteins)
            sites.write_text("accession,position_1based\nO75531,6\n")
            with self.assertRaisesRegex(ValueError, "complete 51-residue"):
                MODULE.read_sites(sites, proteins)


if __name__ == "__main__":
    unittest.main()
