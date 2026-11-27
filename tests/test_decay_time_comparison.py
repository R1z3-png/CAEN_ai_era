"""Проверки численного tau, статистики среднего и формата CSV."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import t


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnostics/decay_time_comparison.py"
spec = importlib.util.spec_from_file_location("decay_time_comparison", SCRIPT)
decay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decay)


class DecayTimeTests(unittest.TestCase):
    def test_exponential_with_delayed_peak(self):
        # Настоящее время спада 30 нс, шаг 0.25 нс; максимум не в начале записи.
        signal = np.r_[np.zeros(20), 7 * np.exp(-np.arange(1000) * 0.25 / 30)]
        tau, reason = decay.decay_time(signal, 0.25)
        self.assertIsNone(reason)
        self.assertAlmostEqual(tau, 30, places=10)

    def test_first_crossing_interpolation(self):
        # Повторный пик после пересечения не должен менять результат.
        target = 10 / np.e
        tau, reason = decay.decay_time([0, 10, 6, 2, 9, 0], 2)
        self.assertIsNone(reason)
        self.assertAlmostEqual(tau, 2 * (1 + (6 - target) / 4))

    def test_student_interval_and_sample_std(self):
        signals = [[1, 1 / np.e, 0], [1, 0.8, 1 / np.e],
                   [1, 0.9, 0.8, 1 / np.e]]
        result = decay.analyze_signals(signals, 2)
        self.assertAlmostEqual(result['mean_ns'], 4)
        self.assertAlmostEqual(result['std_ns'], 2)
        self.assertAlmostEqual(result['ci95_half_width_ns'], t.ppf(.975, 2) * 2 / np.sqrt(3))

    def test_unmeasurable_events_and_insufficient_sample(self):
        result = decay.analyze_signals([[0, 0], [1, 0.9], [np.nan, 1]], 2)
        self.assertEqual(result['count'], 0)
        self.assertEqual(sum(result['rejected'].values()), 3)
        self.assertIsNone(result['mean_ns'])
        result = decay.analyze_signals([[1, 0]], 2)
        self.assertIsNone(result['std_ns'])
        self.assertIsNone(result['ci95_half_width_ns'])

    def test_csv_first_thousand_and_metadata_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'signals.csv'
            row = [0, 1, 1 / np.e, 0, 1500, 0.6]
            data = np.tile(row, (1001, 1))
            data[1000, :4] = [0, 1, 0.9, 0.8]
            np.savetxt(path, data, delimiter=';')
            signals = decay.load_signals(path)
            self.assertEqual(signals.shape, (1000, 4))
            self.assertAlmostEqual(decay.analyze_signals(signals, 2)['mean_ns'], 2)
            np.savetxt(path, data[:3, :4], delimiter=';')
            self.assertEqual(decay.load_signals(path, 0).shape, (3, 4))

    def test_invalid_time_step(self):
        for dt in (0, -2, np.nan, np.inf):
            with self.assertRaises(ValueError):
                decay.analyze_signals([[1, 0]], dt)


if __name__ == '__main__':
    unittest.main()
