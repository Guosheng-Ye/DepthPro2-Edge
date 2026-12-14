import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.score import compare, meters, summarize
from research.plot import prediction_files
from research.tum import match, SIZE


class BenchmarkTest(unittest.TestCase):
    def test_plot_uses_available_results_and_distinguishes_simulation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "No predictions"):
                prediction_files(root, "000014")
            for name in ("float", "hbm", "bpu"):
                (root / name).mkdir()
                (root / name / "000014.bin").touch()
                panels = prediction_files(root, "000014")
                self.assertEqual(len(panels), len(list(root.iterdir())))
            self.assertIn("simulation", panels[1][0])
            self.assertIn("S100P", panels[0][0])
            self.assertEqual(prediction_files(root, "000014", ["float"]), panels[2:])

    def test_unique_pairs_and_gap(self):
        # Two RGBs compete for the first depth. The last RGB is too far from a match.
        rgb, depth = [0, 0.004, 1, 2, 3], [0.003, 1.005, 1.992, 3.020]
        self.assertEqual(match(rgb, depth, 3), [(1, 0), (2, 1), (3, 2)])
        self.assertEqual(match(rgb, depth, 2), [(1, 0), (3, 2)])

    def test_inverse_units(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "input.bin"
            raw = np.full(SIZE[::-1], 420 / (512 * 2), dtype="<f4")
            raw[0, 0] = 0
            raw.tofile(path)
            z = meters(path)
            self.assertEqual(z[0, 0], 0)
            self.assertEqual(z[0, 1], 2)

    def test_sensor_and_reference_masks_are_independent(self):
        row = compare(np.array([0, 2.5, 3, 4]), np.array([6, 0, 2, 4]), np.array([1, 2, 0, 8]))
        self.assertEqual((row["pixels"], row["invalid"]), (2, 1))
        self.assertEqual(row["abs_rel"], 0.625)
        self.assertAlmostEqual(row["rmse_m"], np.sqrt(0.625))
        self.assertEqual(row["delta1"], 0)  # exactly 1.25 is outside
        self.assertEqual(row["fp32_med_rel"], 0.25)

    def test_frame_aggregation(self):
        rows = [compare(np.full(n, z), np.ones(n), np.ones(n)) for n, z in [(1, 1), (1, 1), (8, 4)]]
        summary = summarize(rows)
        self.assertEqual(summary["pixels"], 10)
        self.assertEqual(summary["abs_rel"], 1)
        self.assertEqual(summary["fp32_med_rel"], 0)


if __name__ == "__main__":
    unittest.main()
