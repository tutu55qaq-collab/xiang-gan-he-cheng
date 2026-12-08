import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from coherent.acquisition import Acquisition
from coherent.calibration import Coordinates, calibrate, fit_fringe
from coherent.controller import Strategy, finish_period, run_loop
from coherent.diagnostic import diagnose, select_guard
from coherent.simulator import SimDevice


class Suite(unittest.TestCase):
    def test_pacing_waits_for_early_cycle_but_never_delays_an_overrun(self):
        with (
            patch("coherent.controller.perf_counter_ns", side_effect=[100_000, 666_667]),
            patch("coherent.controller.sleep") as sleep,
        ):
            self.assertEqual(finish_period(0, 666_667), 666_667)
            sleep.assert_not_called()
        with (
            patch("coherent.controller.perf_counter_ns", return_value=800_000),
            patch("coherent.controller.sleep") as sleep,
        ):
            self.assertEqual(finish_period(0, 666_667), 800_000)
            sleep.assert_not_called()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.dev = SimDevice(240000, 2)
        self.acq = Acquisition(self.dev, 240000, 40, 12)
        self.all = list(range(10))

    def test_backlog_and_channels(self):
        self.dev.produced += 400
        v = np.full(10, 0.25)
        reading = self.acq.measure(v)
        self.assertGreaterEqual(reading.discarded, 400)
        self.assertEqual(reading.first, reading.fence + 40)
        self.assertEqual(self.dev.position(), reading.stop)
        self.assertAlmostEqual(reading.values[0], self.dev.power(v), places=2)
        self.assertAlmostEqual(reading.values[1], 1, places=2)
        self.assertFalse(np.isclose(*reading.values))

    def test_counter_jump_rejected(self):
        pos = self.dev.position
        self.dev.position = lambda: pos() + (1 if pos() else 0)
        with self.assertRaisesRegex(RuntimeError, "jumped"):
            self.acq.measure(np.zeros(10))

    def test_invalid_command_never_written(self):
        for bad in [np.full(10, 8.1), np.ones(9), np.full(10, np.nan)]:
            with self.assertRaises(ValueError):
                self.acq.measure(bad)
        self.assertEqual(self.dev.acquired(), 0)

    def test_partial_read_rejected(self):
        self.dev.read = lambda n: np.zeros((2, n - 1))
        with self.assertRaises(RuntimeError):
            self.acq.measure(np.zeros(10))

    def test_finite_read(self):
        self.dev.mode = "finite"
        m = self.acq.measure(np.full(10, 0.1))
        self.assertEqual((m.fence, m.first, m.stop), (0, 40, 52))
        self.assertAlmostEqual(m.values[0], self.dev.target, places=2)

    def test_diagnostic_detects_unsettled_and_flat(self):
        self.acq.set_guard(0)
        self.acq.window = 1
        self.assertEqual(diagnose(self.acq, 0, self.path)["result"], "fail")
        self.dev.power = lambda v: 1.0
        self.assertEqual(diagnose(self.acq, 0, self.path)["result"], "inconclusive")

    def test_automatic_window_all_active(self):
        result = select_guard(self.acq, [0, 3, 6], self.path, 0.15)
        chosen = result["selected_guard"]
        good = [r["channel"] for r in result["tests"] if r["guard"] == chosen and r["result"] == "pass"]
        self.assertEqual(good, [0, 3, 6])
        self.assertLess(chosen + self.acq.window, 100)

    def test_uncalibrated_limits(self):
        c = Coordinates([0, 3], 8)
        x, wraps = c.bound(np.array([9.0, -10.0]), 0.1)
        np.testing.assert_allclose(x, [7.9, -7.9])
        self.assertEqual(wraps, 0)
        self.assertEqual(np.flatnonzero(c.volts(x)).tolist(), [0, 3])

    def test_voltage_loop_and_loss(self):
        self.check_loop(Coordinates(self.all, 8))

    def test_legacy_minimum_detects_a_rising_dark_port(self):
        state = Strategy(minimize=True)
        for _ in range(8):
            state.observe(0.01)
        self.assertEqual(state.name, "track")
        state.observe(0.2)
        state.observe(0.2)
        self.assertEqual(state.name, "reacquire")

    def check_loop(self, coords):
        _, result = run_loop(self.acq, coords, 1800, self.path, 42, 16, 900)
        self.assertEqual(
            [s for _, s in result["transitions"]], ["capture", "track", "reacquire", "track"]
        )
        self.assertGreater(result["last_center_V"], 0.97 * np.sum(self.dev.inputs**2))
        with (self.path / "control.csv").open() as h:
            rows = list(csv.DictReader(h))
        self.assertEqual(len(rows), 1800)
        self.assertTrue(all(int(r["plus_stop"]) <= int(r["minus_fence"]) for r in rows))
        self.assertEqual(sum(bool(r["J0_V"]) for r in rows), result["center_samples"])

    def test_calibrated_phase_loop_and_wrap(self):
        report = calibrate(self.acq, self.all, self.path, "simulation")
        c = Coordinates(self.all, 8, report)
        for i in self.all:
            ratio = report["channels"][str(i)]["period_V"] / self.dev.periods[i]
            self.assertAlmostEqual(ratio, 1, delta=0.01)
        original = c.high - 0.035
        shifted, wraps = c.bound(original, 0.1)
        self.assertEqual(wraps, 10)
        np.testing.assert_allclose(original - shifted, 2 * np.pi)
        self.assertAlmostEqual(
            self.dev.power(c.volts(shifted)), self.dev.power(c.volts(original)), delta=0.03
        )
        with self.assertRaises(ValueError):
            Coordinates(self.all, 8, report, source="hardware")
        del report["channels"]["3"]
        with self.assertRaises(ValueError):
            Coordinates(self.all, 8, report)
        self.dev = SimDevice(240000, 2)
        self.acq = Acquisition(self.dev, 240000, 40, 12)
        self.check_loop(c)

    def test_weak_fringe_no_profile(self):
        self.dev.power = lambda v: 0.1
        with self.assertRaises(ValueError):
            calibrate(self.acq, [2], self.path, "simulation")
        self.assertTrue((self.path / "scan.csv").exists())
        self.assertIn("2", json.loads((self.path / "report.json").read_text())["failures"])
        self.assertFalse((self.path / "calibration.json").exists())

    def test_nonperiodic_scan_rejected(self):
        v = np.linspace(-8, 8, 161)
        with self.assertRaises(ValueError):
            fit_fringe(v, 0.3 + 0.02 * v)
