import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pcbert_kla_clean.structure_audit import (
    audit,
    coordinate_site_audit,
    load_proteins,
    matched_models,
    sample_sites,
    select_site_model,
    verify_sites,
)


class StructureAuditTests(unittest.TestCase):
    def test_reference_window_and_fasta(self):
        sequence = "A" * 25 + "K" + "R" * 25
        with tempfile.TemporaryDirectory() as directory:
            fasta = Path(directory) / "proteins.fasta"
            fasta.write_text(f">sp|P12345|TEST\n{sequence}\n")
            proteins = load_proteins(fasta, {"P12345"})
            self.assertEqual(proteins, {"P12345": sequence})
            rows = [{"accession": "P12345", "position_1based": "26", "window_51aa": sequence}]
            verify_sites(rows, proteins)
            rows[0]["window_51aa"] = "A" * 51
            with self.assertRaises(ValueError):
                verify_sites(rows, proteins)

    def test_fragment_selection_requires_exact_reference_sequence(self):
        sequence = "A" * 50 + "K" + "R" * 49
        models = [
            {"providerId": "GDM", "uniprotAccession": "P12345", "sequenceStart": 1,
             "sequenceEnd": 60, "sequence": sequence[:60], "globalMetricValue": 80},
            {"providerId": "GDM", "uniprotAccession": "P12345", "sequenceStart": 41,
             "sequenceEnd": 100, "sequence": sequence[40:], "globalMetricValue": 75},
            {"providerId": "GDM", "uniprotAccession": "P12345", "sequenceStart": 1,
             "sequenceEnd": 100, "sequence": "X" * 100, "globalMetricValue": 99},
        ]
        matched = matched_models("P12345", sequence, models)
        self.assertEqual(len(matched), 2)
        self.assertEqual(select_site_model(51, matched)["sequenceStart"], 41)
        self.assertIsNone(select_site_model(101, matched))

    def test_coordinate_confidence_and_nonlocal_contact(self):
        def atom(number, x, confidence):
            return (f"ATOM   {number:4d}  CA  ALA A{number:4d}    "
                    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{confidence:6.2f}"
                    "           C\n")
        pdb = (atom(1, 0, 90) + atom(2, 1, 90) + atom(28, 5, 80) +
               atom(29, 6, 40) + "END\n").encode()
        model = {"sequenceStart": 1}
        result = coordinate_site_audit(1, model, pdb)
        self.assertEqual(result["site_plddt"], 90)
        self.assertEqual(result["confident_nonlocal_contacts"], 1)
        result = coordinate_site_audit(29, model, pdb)
        self.assertFalse(result["confident_site"])
        self.assertEqual(result["confident_nonlocal_contacts"], 0)

    def test_sample_has_unique_proteins(self):
        covered = [({"partition": "train", "label": "1", "accession": "P1"}, {}),
                   ({"partition": "train", "label": "0", "accession": "P1"}, {}),
                   ({"partition": "validation", "label": "0", "accession": "P2"}, {})]
        selected = sample_sites(covered, 3)
        self.assertEqual(len(selected), 2)
        self.assertEqual(len({row["accession"] for row, _ in selected}), 2)

    def test_audit_reports_coverage_without_network(self):
        sequence = "A" * 25 + "K" + "R" * 25
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            manifest.write_text(
                "accession,position_1based,window_51aa,label,partition\n"
                f"P12345,26,{sequence},1,validation\n"
            )
            proteome = root / "proteins.fasta"
            proteome.write_text(f">sp|P12345|TEST\n{sequence}\n")
            model = {"providerId": "GDM", "uniprotAccession": "P12345",
                     "sequenceStart": 1, "sequenceEnd": 51, "sequence": sequence,
                     "modelEntityId": "AF-P12345-F1"}
            with patch("pcbert_kla_clean.structure_audit.get_models", return_value=[model]):
                report = audit(manifest, proteome, root / "out", coordinate_sample=0)
            self.assertEqual(report["matched_proteins"], 1)
            self.assertEqual(report["coverage"], [
                {"partition": "validation", "label": "1", "status": "covered", "count": 1}
            ])
            self.assertTrue((root / "out" / "report.json").is_file())


if __name__ == "__main__":
    unittest.main()
