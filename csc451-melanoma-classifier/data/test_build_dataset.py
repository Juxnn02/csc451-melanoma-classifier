import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

import build_dataset as build


class BuildDatasetTests(unittest.TestCase):
    def test_end_to_end_on_a_tiny_local_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "archive"
            source.mkdir()
            rows = []
            rng = np.random.default_rng(0)
            terms = [term for terms in build.CLASS_TERMS.values() for term in sorted(terms)[:1]]
            for index in range(110):
                isic_id = f"ISIC_{index:07d}"
                pixels = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
                if index == 105:  # a re-upload of image 0 under a new lesion: a near-duplicate
                    pixels = np.asarray(Image.open(source / "ISIC_0000000.jpg"))
                Image.fromarray(pixels).save(source / f"{isic_id}.jpg")
                rows.append({
                    "isic_id": isic_id, "image_type": "dermoscopic", "diagnosis_3": terms[index % 5],
                    "diagnosis_1": "x", "diagnosis_2": "x", "diagnosis_4": None,
                    "diagnosis_confirm_type": "histopathology", "lesion_id": f"IL_{index}",
                    "patient_id": f"IP_{index // 2}" if index < 40 else None,
                    "copyright_license": "CC-BY", "attribution": "Test",
                })
            rows.append({**rows[1], "isic_id": "ISIC_0000099", "image_type": "clinical"})
            snapshot = root / "snapshot.parquet"
            pd.DataFrame(rows).to_parquet(snapshot)

            with patch.object(build, "IMAGE_URL", source.as_uri() + "/{}.jpg"), \
                    patch.object(build, "PER_CLASS", 30):
                report = build.build(root / "out", str(snapshot))

            steps = report["cleaning_steps"]
            self.assertEqual(steps["archive snapshot rows"], 111)
            self.assertEqual(steps["dermoscopic images"], 110)
            self.assertEqual(steps["near-duplicates removed (dHash)"], 109)
            reviewed = pd.read_csv(root / "out" / "reviewed.csv")
            self.assertEqual(len(reviewed), 109)
            self.assertEqual(reviewed.groupby("group_id").split.nunique().max(), 1)
            self.assertTrue(all((root / "out" / path).is_file() for path in reviewed.relative_path))
            with Image.open(root / "out" / reviewed.relative_path[0]) as image:
                self.assertEqual(min(image.size), build.SHORT_SIDE)
            self.assertEqual(len(list((root / "out" / "images").glob("*.jpg"))), 109)
            self.assertEqual(len(pd.read_csv(root / "out" / "label-review-100.csv")), 100)
            json.loads((root / "out" / "cleaning-report.json").read_text())


class FreshTopUpTests(unittest.TestCase):
    def test_tops_up_with_new_patients_and_lesions_only(self):
        from fetch_fresh import unused_archive

        meta = pd.DataFrame({
            "isic_id": [f"I{i}" for i in range(8)], "image_type": "dermoscopic",
            "diagnosis_confirm_type": "histopathology", "copyright_license": "CC-BY", "attribution": "x",
            "lesion_id": ["L0", "L1", "L2", "L3", "L4", "L4", "L6", "L7"],
            "diagnosis_4": [None] * 7 + ["Squamous cell carcinoma, Invasive, Keratoacanthoma-type"],
            "patient_id": ["P0", "P1", "P1", None, None, None, "P9", None],
            "diagnosis_3": ["Melanoma, NOS"] * 3 + ["Nevus", "Melanoma Invasive", "Melanoma Invasive", "Nevus",
                                                    "Squamous cell carcinoma, NOS"]})
        picked = unused_archive(meta, {"I0"}, {"P9"}, set(), pd.Series({"Benign melanocytic nevus": 1}), 2)
        # I0 used, I2 shares patient P1, I5 shares lesion L4, I6 has a used patient, I7 is keratoacanthoma-type.
        self.assertEqual(sorted(picked.isic_id), ["I1", "I3", "I4"])


class LabelAuditTests(unittest.TestCase):
    def test_live_audit_flags_a_relabelled_record(self):
        from label_agreement import live_audit

        sheet = pd.DataFrame({"isic_id": ["A", "B"], "diagnosis_3": ["Nevus", "Melanoma, NOS"]})
        live = {"A": "Nevus", "B": "Melanoma in situ"}
        report = live_audit(sheet, get=lambda url: {"metadata": {
            "clinical": {"diagnosis_3": live[url.rstrip("/").split("/")[-1]], "diagnosis_confirm_type": "histopathology"},
            "acquisition": {"image_type": "dermoscopic"}}})
        self.assertEqual(report["class_agreement"], 0.5)
        self.assertEqual(report["changed"], ["B"])
        self.assertEqual(report["still_histopathology"], 1.0)


if __name__ == "__main__":
    unittest.main()
