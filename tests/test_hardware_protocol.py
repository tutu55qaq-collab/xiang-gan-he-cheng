"""Run the real adapter against a fake SDK with the local vendor wrapper's signatures."""

import ctypes
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from coherent.acquisition import Acquisition
from coherent.hardware import ArtDevice


class FakeTask:
    def __init__(self, name, lab):
        self.lab = lab
        self.name = name
        self._handle = 123
        self.ai_channels = self.ao_channels = self.timing = self.in_stream = self
        self.cursor = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lab.events.append(("close", self.name))

    def add_ai_voltage_chan(self, name):
        self.lab.events.append(("AI", name))

    def add_ao_voltage_chan(self, name):
        self.lab.events.append(("AO", name))

    def cfg_samp_clk_timing(
        self, source="", rate=1000, active_edge=None, sample_mode=None, samps_per_chan=1000
    ):
        assert source == "" and rate == 240000
        self.lab.events.append(("clock", sample_mode, samps_per_chan))

    def start(self):
        self.lab.events.append(("start", self.name))

    def stop(self):
        self.lab.events.append(("stop", self.name))

    def curr_read_pos(self):
        if self.lab.no_counters:
            raise RuntimeError("counters unavailable")
        return self.cursor

    def total_sampper_chan_acquired(self):
        return self.cursor + 5

    def read(self, number_of_samples_per_channel, timeout):
        n = number_of_samples_per_channel
        self.cursor += n
        self.lab.events.append(("read", n))
        return [[1.0] * n, [2.0] * n]


class Protocol(TestCase):
    def setUp(self):
        self.events = []
        self.no_counters = False

        def task(name):
            instance = FakeTask(name, self)
            if name == "ai":
                self.ai = instance
            return instance

        sdk = NS(Task=task)

        def analog_read(handle, block, n, timeout):
            block[:] = self.ai.read(n, timeout)
            return n

        def native(handle, n, start, timeout, layout, buf, count, reserved):
            self.assertEqual((handle, n, start, layout, buf.shape), (123, 1, True, 0, (10,)))
            self.events.append(("write", tuple(buf)))
            ctypes.cast(count, ctypes.POINTER(ctypes.c_int))[0] = 1
            return 0

        native.argtypes = None
        constants = NS(
            AcquisitionType=NS(CONTINUOUS=1, FINITE=2),
            FillMode=NS(GROUP_BY_CHANNEL=NS(value=0)),
            OverwriteMode=NS(DO_NOT_OVERWRITE_UNREAD_SAMPLES=3),
        )
        lib = NS(
            lib_importer=NS(task_handle=ctypes.c_void_p, windll=NS(ArtDAQ_WriteAnalogF64=native)),
            c_bool32=ctypes.c_int,
            wrapped_ndpointer=lambda **kw: ctypes.c_void_p,
        )
        patcher = patch.dict(
            "sys.modules",
            {
                "artdaq.constants": constants,
                "artdaq._lib": lib,
                "artdaq._task_modules.read_functions": NS(_read_analog_f_64=analog_read),
                "artdaq.errors": NS(check_for_error=lambda e: None),
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        loader = patch("coherent.hardware.load_sdk", return_value=sdk)
        loader.start()
        self.addCleanup(loader.stop)

    def test_continuous_protocol_and_cleanup(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with ArtDevice(240000, 2, "auto", 52) as dev:
                self.assertEqual(dev.mode, "continuous")
                val = Acquisition(dev, 240000, 40, 12).measure(np.full(10, 0.1))
                np.testing.assert_allclose(val.values, [1.0, 2.0])
                self.assertEqual(val.discarded, 5)
                raise RuntimeError("interrupted")
        self.assertIn(("AI", "Dev1/ai0:1"), self.events)
        self.assertIn(("AO", "Dev2/ao0:9"), self.events)
        self.assertEqual(self.events[-3:], [("write", (0.0,) * 10), ("close", "ao"), ("close", "ai")])

    def test_auto_fallback_starts_adc_after_ao(self):
        self.no_counters = True
        with ArtDevice(240000, 2, "auto", 52) as dev:
            self.assertEqual(dev.mode, "finite")
            Acquisition(dev, 240000, 40, 12).measure(np.full(10, 0.1))
            self.assertEqual(
                self.events[-4:], [("write", (0.1,) * 10), ("start", "ai"), ("read", 52), ("stop", "ai")]
            )
            self.assertIn(("clock", 2, 52), self.events)
