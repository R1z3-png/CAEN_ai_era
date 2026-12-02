import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

spec = importlib.util.spec_from_file_location("en_calibration", Path(__file__).resolve().parents[1] / "scripts/calibration/en calibration.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


class CalibrationFilenameTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def write_input(self, folder, detector, filename="edges.json"):
        channels = np.asarray(calibration.en_mean) / 2 + np.linspace(0, .1, len(calibration.en_mean))**2
        peaks = [{"channel": float(channel), "channel_std_error": .5,
                  "processing": {"N_CHANNELS": 4096,
                                 "charge_to_channel": {"Q_min": 0, "Q_max": 10000}}}
                 for channel in channels]
        payload = {"schema_version": 2, "source": "207Bi + PuBe", "peaks": peaks}
        if detector is not None:
            payload["detector"] = detector
        path = Path(folder) / filename
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_explicit_detector_and_saved_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            names = []
            for detector in ["EJ276", "PSGN-9"]:
                path = self.write_input(folder, detector)
                _, output, result = calibration.calibrate_file(path, confirm_source=lambda *args: True)
                self.assertTrue(output.name.startswith(f"energy_calibration_{detector}_207Bi_PuBe_"))
                self.assertEqual(output.parent, path.parent)
                saved = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(saved, result)
                self.assertEqual(saved["detector"], detector)
                self.assertIn("covariance", saved)
                self.assertIn("chi2", saved)
                names.append(output.name)
            self.assertNotEqual(*names)

    def test_legacy_source_identifier_and_explicit_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_input(folder, None, "compton_edges_PSGN_9_207Bi_20261113T061331_452081Z.json")
            _, output, result = calibration.calibrate_file(path, detector="PSGN/9", confirm_source=lambda *args: True)
            self.assertTrue(output.name.startswith("energy_calibration_PSGN_9_PSGN_9_207Bi_"))
            self.assertEqual(result["source"], "PSGN_9_207Bi")
            self.assertEqual(result["detector"], "PSGN/9")
