import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from cell_ct.inspection import quality_gate
from cell_ct.phantoms import coordinates
from cell_ct.projection_ct import backproject, forward_project, make_geometry, render_projection
from cell_ct.projection_protocol import DEMO_PROJECTIONS, projection_plan, verify_projection_plan
from cell_ct.qualification import error_half_width, evaluate


class ProjectionTests(unittest.TestCase):
    def test_cylinder_center_line_has_analytic_integral(self):
        shape, spacing = (63, 67), (0.22, 0.18)
        y, x = coordinates(shape, spacing)
        mu = (np.hypot(y, x) < 4.0).astype(np.float32)[None] * 0.10
        geometry = make_geometry(shape, spacing, 64)
        rays = forward_project(mu, spacing, geometry)
        self.assertAlmostEqual(float(np.median(rays[0, :, int(geometry.center)])), 0.80, delta=0.035)
        self.assertLess(float(np.max(rays[0, :, 0])), 1e-5)

    def test_filtered_backprojection_recovers_anisotropic_disk_scale(self):
        shape, spacing = (63, 67), (0.22, 0.18)
        y, x = coordinates(shape, spacing)
        radius = np.hypot(y, x)
        attenuation = (radius < 4.0).astype(np.float32)[None] * 0.10
        geometry = make_geometry(shape, spacing, 64)
        image = backproject(forward_project(attenuation, spacing, geometry), geometry, shape, spacing)[0]
        self.assertLess(float(np.mean(np.abs(image[radius < 3] - 0.10))), 0.006)
        self.assertLess(float(np.mean(np.abs(image[radius > 5]))), 0.01)

    def test_independent_photons_leave_phantom_and_acquisition_configuration_unchanged(self):
        case = DEMO_PROJECTIONS["projection"]
        primary = render_projection(case)
        repeat = render_projection(case, exposure_seed=12065)
        self.assertEqual(primary.truth, repeat.truth)
        np.testing.assert_array_equal(primary.labels, repeat.labels)
        np.testing.assert_array_equal(primary.image, render_projection(case).image)
        self.assertGreater(float(np.max(np.abs(primary.image - repeat.image))), 0.0)

    def test_poor_projection_fails_the_acquisition_gate(self):
        for case, status in (("projection", "pass"), ("projection-poor", "review")):
            scan = render_projection(DEMO_PROJECTIONS[case])
            self.assertEqual(quality_gate(scan.image)["status"], status)

    def test_projection_plan_separates_checkpoint_calibration_and_test(self):
        plan = projection_plan()
        self.assertEqual({name: sum(case.split == name for case in plan)
                          for name in ("train", "validation", "calibration", "test")},
                         {"train": 120, "validation": 42, "calibration": 64, "test": 96})
        duplicate = replace(plan[-1], id="planted-scan", seed=plan[0].seed)
        with self.assertRaisesRegex(ValueError, "repeated"):
            verify_projection_plan([*plan[:-1], duplicate], "plan")
        with self.assertRaisesRegex(ValueError, "phases"):
            verify_projection_plan(plan, "development")
        with self.assertRaisesRegex(ValueError, "leaked"):
            verify_projection_plan([replace(plan[0], artifact="projection-sparse"), *plan[1:]], "plan")

    def test_locked_checkpoint_is_required_before_any_test_acquisition(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            data = path / "test"
            with self.assertRaises(FileNotFoundError):
                evaluate(data, path, path, 2)
            self.assertFalse(data.exists())
            (path / "model.pt").write_bytes(b"changed")
            (path / "calibration.json").write_text("{}")
            (path / "freeze.json").write_text(json.dumps({
                "schema": 2, "new_weights_sha256": "original", "legacy_weights_sha256": "original",
                "legacy_calibration_sha256": "original",
            }))
            with self.assertRaisesRegex(ValueError, "changed after the freeze"):
                evaluate(data, path, path, 2)
            self.assertFalse(data.exists())

    def test_finite_sample_interval_uses_the_correct_order_statistic(self):
        self.assertEqual(error_half_width(list(range(1, 20))), 18)
        with self.assertRaisesRegex(ValueError, "Too few"):
            error_half_width([0.08, 0.12])


if __name__ == "__main__":
    unittest.main()
