"""The existing Windows ArtDAQ two-device protocol, loaded only for bench runs."""

import ctypes
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def load_sdk():
    # Prefer the wrapper supplied with this experiment, also when cloned beside slm.
    root = Path(__file__).resolve().parents[1]
    for path in (root / "slm", root.parent / "slm", root, root.parent):
        if (path / "artdaq" / "task.py").is_file():
            sys.path.insert(0, str(path))
            break
    import artdaq

    return artdaq


class ArtDevice:
    def __init__(self, rate, channels, mode, n, sdk=None):
        self.rate, self.channels, self.mode, self.n = rate, channels, mode, n
        self.stack = ExitStack()
        self.started = False
        self.sdk = sdk

    def connect(self):
        sdk = self.sdk or load_sdk()
        from artdaq._lib import c_bool32, lib_importer, wrapped_ndpointer
        from artdaq._task_modules.read_functions import _read_analog_f_64
        from artdaq.constants import FillMode
        from artdaq.errors import check_for_error

        self.ai = self.stack.enter_context(sdk.Task("ai"))
        self.ao = self.stack.enter_context(sdk.Task("ao"))
        self.ai.ai_channels.add_ai_voltage_chan("Dev1/ai0" if self.channels == 1 else "Dev1/ai0:1")
        self.ao.ao_channels.add_ao_voltage_chan("Dev2/ao0:9")
        self.buf = np.zeros(10, dtype=np.float64)
        self.written = ctypes.c_int()
        self.call = lib_importer.windll.ArtDAQ_WriteAnalogF64
        self.call.argtypes = [
            lib_importer.task_handle,
            ctypes.c_int,
            c_bool32,
            ctypes.c_double,
            ctypes.c_int,
            wrapped_ndpointer(dtype=np.float64, flags=("C", "W")),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(c_bool32),
        ]
        self.layout = FillMode.GROUP_BY_CHANNEL.value
        self.check = check_for_error
        self.read_analog = _read_analog_f_64
        self.ao_handle = self.ao._handle
        self.ai_handle = self.ai._handle

    def clock(self, continuous, count):
        from artdaq.constants import AcquisitionType

        mode = AcquisitionType.CONTINUOUS if continuous else AcquisitionType.FINITE
        self.ai.timing.cfg_samp_clk_timing(rate=self.rate, sample_mode=mode, samps_per_chan=count)

    def protect(self):
        from artdaq.constants import OverwriteMode

        self.ai.in_stream.over_write = OverwriteMode.DO_NOT_OVERWRITE_UNREAD_SAMPLES

    def start_ai(self):
        self.ai.start()

    def stop_ai(self):
        self.ai.stop()

    def __enter__(self):
        try:
            self.connect()
            if self.mode != "finite":
                self.clock(True, self.rate)
                try:
                    self.protect()
                    self.start_ai()
                    self.started = True
                    pos = self.position()
                    self.read(1)
                    if self.position() != pos + 1 or self.acquired() < pos + 1:
                        raise RuntimeError("driver cursor units cannot be verified")
                except Exception as error:
                    if self.mode != "auto":
                        raise
                    print("AI 计数器自检未通过，改用每次写出后启动有限采集：", error)
                    if self.started:
                        self.stop_ai()
                    self.started = False
                    self.mode = "finite"
                else:
                    self.mode = "continuous"
            if self.mode == "finite":
                self.set_window(self.n)
            return self
        except BaseException:
            self.stack.close()
            raise

    def write(self, voltages):
        np.copyto(self.buf, voltages)
        self.written.value = 0
        self.check(
            self.call(
                self.ao_handle, 1, True, 2.0, self.layout, self.buf, ctypes.byref(self.written), None
            )
        )
        if self.written.value != 1:
            raise RuntimeError("AO write did not complete on all channels")

    def acquired(self):
        return self.ai.in_stream.total_sampper_chan_acquired()

    def position(self):
        return self.ai.in_stream.curr_read_pos()

    def read(self, n):
        block = np.empty((self.channels, n), dtype=np.float64)
        count = self.read_analog(self.ai_handle, block, n, 2.0)
        if count != n:
            raise RuntimeError(f"AI short read: {count}, requested {n} per channel")
        return block

    def finite_read(self, n):
        self.start_ai()
        try:
            return self.read(n)
        finally:
            self.stop_ai()

    def set_window(self, count):
        if self.mode == "finite":
            self.clock(False, count)

    def __exit__(self, *exc):
        try:
            self.write(np.zeros(10))
        finally:
            self.stack.close()


def hardware_device(rate, channels, mode, n):
    try:
        sdk = load_sdk()
    except ModuleNotFoundError as error:
        if error.name != "artdaq":
            raise
        from .native_driver import NativeDevice

        return NativeDevice(rate, channels, mode, n)
    return ArtDevice(rate, channels, mode, n, sdk=sdk)
