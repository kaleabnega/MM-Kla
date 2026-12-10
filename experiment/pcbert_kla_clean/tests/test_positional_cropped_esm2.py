import unittest

from pcbert_kla_clean.data import KlaRecord
from pcbert_kla_clean.positional_cropped_esm2 import crop_sites


class CroppedESM2Tests(unittest.TestCase):
    def setUp(self):
        self.protein = "A" * 40 + "K" + "C" * 200 + "K" + "D" * 40
        self.records = [
            KlaRecord("P1", 41, 1, self.protein[15:66]),
            KlaRecord("P1", 242, 0, self.protein[216:267]),
        ]

    def test_site_specific_51_residue_crops(self):
        records, crops = crop_sites(self.records, {"P1": self.protein}, 25)
        self.assertEqual([len(crops[record.name]) for record in records], [51, 51])
        self.assertEqual([record.position for record in records], [26, 26])
        self.assertEqual([record.label for record in records], [1, 0])
        self.assertEqual([crops[record.name] for record in records],
                         [record.sequence for record in records])

    def test_257_crop_clamps_to_protein_ends(self):
        records, crops = crop_sites(self.records, {"P1": self.protein}, 128)
        self.assertEqual(records[0].position, 41)
        self.assertEqual(records[1].position, 129)
        self.assertEqual(len(crops[records[0].name]), 169)
        self.assertEqual(len(crops[records[1].name]), 169)

    def test_rejects_mismatched_window_and_unplanned_radius(self):
        bad = KlaRecord("P1", 41, 1, "K" * 51)
        with self.assertRaisesRegex(ValueError, "differ"):
            crop_sites([bad], {"P1": self.protein}, 25)
        with self.assertRaisesRegex(ValueError, "prespecified"):
            crop_sites(self.records, {"P1": self.protein}, 40)


if __name__ == "__main__":
    unittest.main()
