import unittest

import numpy as np

from cell_ct.public_xct import MeasurementHold, measure_barrel


def fixture(outer=55.0, inner=50.0, center=(71.2, 68.6)):
    y, x = np.indices((144, 144))
    radius = np.hypot(y - center[0], x - center[1])
    distance_from_interface = np.minimum(radius - inner, outer - radius)
    return np.clip(100 + 120 * distance_from_interface, 0, 200).astype(np.float32)


class PublicXCTTests(unittest.TestCase):
    def test_fractional_center_and_spacing(self):
        result = measure_barrel(fixture(), 0.034)
        self.assertGreaterEqual(result.ray_coverage, 0.99)
        self.assertAlmostEqual(result.radial_outer_mm, 3.74, delta=0.01)
        self.assertAlmostEqual(result.radial_wall_median_mm, 0.17, delta=0.01)
        self.assertAlmostEqual(result.radial_outer_mm, result.area_outer_mm, delta=0.01)

    def test_section_without_cavity_is_held(self):
        with self.assertRaisesRegex(MeasurementHold, "closed thin-walled barrel"):
            measure_barrel(fixture(inner=0.0), 0.034)

    def test_clipped_can_is_held(self):
        with self.assertRaisesRegex(MeasurementHold, "touches the image frame"):
            measure_barrel(fixture(center=(40, 70)), 0.034)

    def test_invalid_spacing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "spacing"):
            measure_barrel(fixture(), float("nan"))


if __name__ == "__main__":
    unittest.main()
