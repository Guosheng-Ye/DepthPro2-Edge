"""Tests need neither a checkpoint nor a hardware SDK."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from common.export_utils import Calibration, export_parser


class CalibrationTest(unittest.TestCase):
    def test_export_paths(self):
        parser = export_parser("test")
        base = ["--calib", "data", "--out", "out"]
        args = parser.parse_args(base)
        self.assertEqual(args.upstream, Path("third_party/ml-depth-pro-2"))
        self.assertEqual(args.checkpoint, Path("models/depthpro2-s-bgcc6f8bg3.pt"))
        args = parser.parse_args(base + ["--upstream", "../src", "--checkpoint", "other.pt"])
        self.assertEqual((args.upstream, args.checkpoint), (Path("../src"), Path("other.pt")))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.x = np.zeros((1, 3, 32, 64), np.float32)

    def test_sorted_repeatable_and_streamed(self):
        np.save(self.folder / "b.npy", self.x + 2)
        np.save(self.folder / "a.npy", self.x + 1)
        frames = Calibration(self.folder)
        for _ in range(2):
            self.assertEqual([float(x.mean()) for x in frames], [1, 2])
        np.save(self.folder / "b.npy", self.x[:, :, :, :32])
        with self.assertRaisesRegex(ValueError, "b.npy"):
            list(frames)

    def test_bad_calibration(self):
        with self.assertRaisesRegex(ValueError, "No calibration"):
            Calibration(self.folder)
        for x in (self.x.astype("float64"), self.x + np.nan, self.x[..., :31], self.x[0]):
            np.save(self.folder / "bad.npy", x)
            with self.assertRaisesRegex(ValueError, "bad.npy"):
                Calibration(self.folder)
