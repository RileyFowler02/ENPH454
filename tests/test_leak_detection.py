import unittest

import numpy as np

from src.leak_detection import analyze_leak


class TestLeakDetection(unittest.TestCase):
    def test_analysis_frequency_retains_fixed_lower_bound(self):
        sampling_rate_hz = 10_000.0
        time_s = np.arange(4096) / sampling_rate_hz
        signal = np.sin(2 * np.pi * 500 * time_s) + np.sin(
            2 * np.pi * 2000 * time_s
        )

        result = analyze_leak(
            signal,
            signal,
            sampling_rate_hz,
            frequency_threshold_hz=100.0,
        )
        selected = result.frequency_hz[result.leak_band]
        self.assertGreater(len(selected), 0)
        self.assertTrue(np.all(selected >= 1400.0))


if __name__ == "__main__":
    unittest.main()
