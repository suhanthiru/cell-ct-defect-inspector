import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from cell_ct.benchmark import count_matches
from cell_ct.inspection import dimensions, equivalent_diameter, quality_gate, segment, validate_image
from cell_ct.learning import UNet, windows
from cell_ct.phantoms import DEMO_CASES, build_plan, coordinates, load_manifest, render, save_dataset, verify_plan
from cell_ct.server import create_app, decode_volume

ROOT = Path(__file__).resolve().parents[1]


class PhantomTests(unittest.TestCase):
    def test_split_is_declared_before_sampling(self):
        plan = build_plan("study", 43117)
        self.assertEqual(sum(item.split == "train" for item in plan), 120)
        self.assertEqual(sum(item.split == "test" for item in plan), 96)
        self.assertEqual(len({item.seed for item in plan}), len(plan))
        self.assertTrue(all(item.split == "test" for item in plan if item.geometry == "eccentric"))
        self.assertTrue(all(item.split == "test" for item in plan if item.artifact == "stress"))

    def test_leak_guard_catches_a_different_id_with_the_same_geometry(self):
        plan = build_plan("smoke", 43117)
        planted = replace(plan[0], id="unseen-filename", split="test")
        with self.assertRaisesRegex(ValueError, "geometry seed repeated"):
            verify_plan([*plan, planted])

    def test_leak_guard_catches_artifact_family_leakage(self):
        plan = build_plan("smoke", 43117)
        planted = replace(plan[0], artifact="stress")
        with self.assertRaisesRegex(ValueError, "Held-out"):
            verify_plan([planted, *plan[1:]])

    def test_seed_reproduces_scan_and_metadata(self):
        case = build_plan("smoke", 43117)[3]
        a, b = render(case), render(case)
        np.testing.assert_array_equal(a.image, b.image)
        np.testing.assert_array_equal(a.labels, b.labels)
        self.assertEqual(a.truth, b.truth)
        self.assertGreater(np.count_nonzero(a.labels), 0)

    def test_written_manifest_rejects_planted_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = save_dataset(root, "smoke", 43117)
            manifest = root / "manifest.json"
            original = manifest.read_bytes()
            save_dataset(root, "smoke", 43117)
            self.assertEqual(original, manifest.read_bytes())
            self.assertEqual(load_manifest(root)["seed"], first["seed"])
            changed = json.loads(original)
            changed["cases"][0]["geometry"] = "eccentric"
            manifest.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                load_manifest(root)


class InspectionTests(unittest.TestCase):
    def test_radial_measurements_use_anisotropic_spacing(self):
        shape, spacing = (24, 64, 52), (0.50, 0.19, 0.25)
        z, y, x = coordinates(shape, spacing)
        radius = np.hypot(y - 0.11, x + 0.16)
        body = (radius < 5.5) & (np.abs(z) < 4.8)
        image = np.where(body, np.where(radius > 4.55, 1.21, 0.56), 0.025).astype(np.float32)
        result = dimensions(image, spacing)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["outer_equivalent_diameter_mm"], 11.0, delta=0.12)
        self.assertAlmostEqual(result["radial_shell_thickness_mm"], 0.95, delta=0.12)
        wrong_result = dimensions(image, (0.50, 0.25, 0.25))
        self.assertNotAlmostEqual(wrong_result["outer_equivalent_diameter_mm"], 11.0, delta=0.65)

    def test_defect_volume_uses_all_three_spacings(self):
        expected = (6 * (8 * 0.5 * 0.2 * 0.3) / np.pi) ** (1 / 3)
        self.assertAlmostEqual(equivalent_diameter(8, (0.5, 0.2, 0.3)), expected)

    def test_low_quality_scan_is_rejected(self):
        for case in ("healthy", "defective"):
            self.assertEqual(quality_gate(render(DEMO_CASES[case]).image)["status"], "pass")
        poor = quality_gate(render(DEMO_CASES["poor"]).image)
        self.assertEqual(poor["status"], "review")
        self.assertTrue(poor["reasons"])

    def test_matching_does_not_credit_a_merged_prediction_twice(self):
        truth = np.zeros((5, 7, 9), dtype=np.int32)
        truth[1:4, 2:5, 1:3] = 1
        truth[1:4, 2:5, 5:8] = 2
        pred = np.zeros_like(truth)
        pred[1:4, 2:5, 1:8] = 1
        pred[0, 0, 0] = 2
        outcome = count_matches(truth, pred)
        self.assertEqual(outcome["truth_count"], 2)
        self.assertEqual(outcome["predicted_count"], 2)
        self.assertEqual((outcome["tp"], outcome["fp"]), (1, 1))

    def test_component_filter_is_physical(self):
        score = np.zeros((5, 5, 5))
        score[1:3, 1:3, 1:3] = 0.88
        self.assertEqual(segment(score, (0.5, 0.2, 0.2), 0.50, 0.15).max(), 1)
        self.assertEqual(segment(score, (0.5, 0.1, 0.1), 0.50, 0.15).max(), 0)

    def test_model_returns_a_center_slice_for_each_window(self):
        torch.set_num_threads(2)
        scan = render(DEMO_CASES["defective"])
        sample = windows(scan.image)
        self.assertEqual(sample.shape, (24, 5, 56, 56))
        np.testing.assert_array_equal(sample[0][0], sample[0][2])
        logits = UNet()(torch.from_numpy(sample[:3]))
        self.assertEqual(logits.shape, (3, 1, 56, 56))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(ROOT / "evidence" / "study"))

    def test_fixture_is_rendered_by_both_detectors(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/fixtures").json()), 3)
        for method in ("classical", "classical-recall", "unet"):
            report = self.client.get(f"/api/cases/defective/overview?method={method}").json()
            self.assertEqual(report["truth_count"], 2)
            self.assertEqual(report["quality"]["status"], "pass")
            self.assertIsNotNone(report["dimensions"])
            for axis in ("axial", "coronal", "sagittal"):
                image = self.client.get(f"/api/cases/defective/slice/{axis}/10?layer=truth&method={method}")
                self.assertEqual(image.headers["content-type"], "image/png")
                with Image.open(io.BytesIO(image.content)) as decoded:
                    self.assertEqual(decoded.format, "PNG")

    def test_poor_fixture_has_no_measurements_or_reported_indications(self):
        result = self.client.get("/api/cases/poor/overview").json()
        self.assertEqual(result["decision"], "Review acquisition")
        self.assertIsNone(result["dimensions"])
        self.assertEqual(result["indications"], [])

    def test_upload_round_trip_and_range_validation(self):
        scan = render(DEMO_CASES["healthy"])
        fixture = io.BytesIO()
        np.savez_compressed(fixture, image=scan.image, spacing=np.array(scan.spacing))
        upload = self.client.post("/api/inspect", files={"file": ("volume.npz", fixture.getvalue())})
        self.assertEqual(upload.status_code, 200)
        uploaded = upload.json()["id"]
        self.assertFalse(self.client.get(f"/api/cases/{uploaded}/overview").json()["truth_available"])
        self.assertEqual(self.client.get(f"/api/cases/{uploaded}/slice/axial/24").status_code, 400)
        self.assertEqual(self.client.post("/api/inspect", files={"file": ("bad", b"bad")}).status_code, 400)

    def test_rejects_nonfinite_input_and_bad_spacing_without_inference(self):
        with self.assertRaises(ValueError):
            validate_image(np.full((8, 8, 8), np.nan), (1, 1, 1))
        archive = io.BytesIO()
        np.savez(archive, image=np.zeros((8, 8, 8), dtype=np.float32), spacing=np.array([1., 1., 0.]))
        with self.assertRaisesRegex(ValueError, "spacings"):
            decode_volume(archive.getvalue())


if __name__ == "__main__":
    unittest.main()
