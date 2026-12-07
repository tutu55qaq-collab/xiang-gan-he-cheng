import ctypes as C
import unittest
from unittest.mock import patch

import numpy as np

from coherent.acquisition import Acquisition
from coherent.native_driver import NativeDevice


class DriverCall:
    """Marshal calls across an actual ctypes callback without loading a physical driver."""

    def __init__(self, implementation):
        self.implementation = implementation

    def __call__(self, *args):
        callback = C.CFUNCTYPE(self.restype, *self.argtypes)(self.implementation)
        return callback(*args)


class PortableDriverTest(unittest.TestCase):
    def test_dll_protocol(self):
        events = []
        cursor = 0

        def create(name, result):
            result[0] = 1 if name == b"ai" else 2
            return 0

        def write(handle, count, start, timeout, layout, buf, written, reserved):
            data = C.cast(buf, C.POINTER(C.c_double))
            events.append(("write", handle, tuple(data[:10])))
            written[0] = count
            return 0

        def read(handle, count, timeout, layout, buf, size, received, reserved):
            nonlocal cursor
            data = C.cast(buf, C.POINTER(C.c_double))
            for i in range(size):
                data[i] = i // count + 1
            cursor += count
            received[0] = count
            return 0

        def counter(value, pointer):
            pointer[0] = value
            return 0

        class DLL:
            def __getattr__(self, name):
                impl = {
                    "ArtDAQ_CreateTask": create,
                    "ArtDAQ_WriteAnalogF64": write,
                    "ArtDAQ_ReadAnalogF64": read,
                    "ArtDAQ_GetReadCurrReadPos": lambda h, p: counter(cursor, p),
                    "ArtDAQ_GetReadTotalSampPerChanAcquired": lambda h, p: counter(cursor + 4, p),
                }.get(name, lambda *args: events.append((name, *args)) or 0)
                return DriverCall(impl)

        with patch("coherent.native_driver.C.WinDLL", return_value=DLL(), create=True):
            with NativeDevice(240000, 2, "auto", 12) as dev:
                self.assertEqual(dev.mode, "continuous")
                value = Acquisition(dev, 240000, 4, 8).measure(np.full(10, 0.25))
                np.testing.assert_equal(value.values, [1, 2])
                self.assertEqual(value.discarded, 4)
            self.assertIn(("write", 2, (0.25,) * 10), events)
            self.assertEqual(
                events[-3:],
                [("write", 2, (0.0,) * 10), ("ArtDAQ_ClearTask", 2), ("ArtDAQ_ClearTask", 1)],
            )
            self.assertIn(
                ("ArtDAQ_CreateAIVoltageChan", 1, b"Dev1/ai0:1", b"", -1, -10.0, 10.0, 10348, b""),
                events,
            )
            self.assertIn(
                ("ArtDAQ_CreateAOVoltageChan", 2, b"Dev2/ao0:9", b"", -10.0, 10.0, 10348, b""), events
            )
