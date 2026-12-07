"""Minimal Windows driver binding used when the optional artdaq Python SDK is absent."""

import ctypes as C
import warnings

import numpy as np

from .hardware import ArtDevice


class NativeDevice(ArtDevice):
    def bind(self, name, *types):
        func = getattr(self.dll, "ArtDAQ_" + name)
        func.argtypes = types
        func.restype = C.c_int32
        return func

    def check(self, status):
        if status < 0:
            raise RuntimeError(f"ArtDAQ 设备驱动返回错误码 {status}")
        if status > 0:
            warnings.warn(f"ArtDAQ 设备驱动返回提示码 {status}", RuntimeWarning)

    def connect(self):
        try:
            self.dll = C.WinDLL("Art_DAQ.dll")
        except OSError as error:
            raise RuntimeError(
                "无法加载 64 位 Art_DAQ.dll，请在装有原 ArtDAQ 驱动的实验电脑上运行实机模式。"
            ) from error
        handle, integer, text = C.c_void_p, C.c_int32, C.c_char_p
        real, uint = C.c_double, C.c_uint32
        count_ptr = C.POINTER(integer)
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        create = self.bind("CreateTask", text, C.POINTER(handle))
        clear = self.bind("ClearTask", handle)

        def task(name):
            pointer = handle()
            self.check(create(name, C.byref(pointer)))
            self.stack.callback(lambda: self.check(clear(pointer)))
            return pointer

        self.ai_handle = task(b"ai")
        self.ao_handle = task(b"ao")
        input_name = b"Dev1/ai0" if self.channels == 1 else b"Dev1/ai0:1"
        ai = self.bind("CreateAIVoltageChan", handle, text, text, integer, real, real, integer, text)
        ao = self.bind("CreateAOVoltageChan", handle, text, text, real, real, integer, text)
        volts, default_terminal = 10348, -1
        self.check(ai(self.ai_handle, input_name, b"", default_terminal, -10, 10, volts, b""))
        self.check(ao(self.ao_handle, b"Dev2/ao0:9", b"", -10, 10, volts, b""))
        self.check(
            self.bind("SetAOTermCfg", handle, text, integer)(
                self.ao_handle, b"Dev2/ao0:9", default_terminal
            )
        )
        self.set_clock = self.bind("CfgSampClkTiming", handle, text, real, integer, integer, integer)
        self.start = self.bind("StartTask", handle)
        self.stop = self.bind("StopTask", handle)
        self.call = self.bind(
            "WriteAnalogF64", handle, integer, uint, real, integer, array, count_ptr, C.c_void_p
        )
        self.receive = self.bind(
            "ReadAnalogF64", handle, integer, real, uint, array, uint, count_ptr, C.c_void_p
        )
        self.buf = np.zeros(10, dtype=np.float64)
        self.written = integer()
        self.layout = 0  # group by channel

    def clock(self, continuous, count):
        rising, finite, continuous_mode = 10280, 10178, 10123
        self.check(
            self.set_clock(
                self.ai_handle, b"", self.rate, rising, continuous_mode if continuous else finite, count
            )
        )

    def protect(self):
        # Resolve these optional functions inside the existing finite-mode fallback.
        protect = self.bind("SetReadOverWrite", C.c_void_p, C.c_int32)
        self.check(protect(self.ai_handle, 10159))
        counter = C.POINTER(C.c_uint64)
        self.get_position = self.bind("GetReadCurrReadPos", C.c_void_p, counter)
        self.get_acquired = self.bind("GetReadTotalSampPerChanAcquired", C.c_void_p, counter)

    def counter(self, func):
        value = C.c_uint64()
        self.check(func(self.ai_handle, C.byref(value)))
        return value.value

    def acquired(self):
        return self.counter(self.get_acquired)

    def position(self):
        return self.counter(self.get_position)

    def start_ai(self):
        self.check(self.start(self.ai_handle))

    def stop_ai(self):
        self.check(self.stop(self.ai_handle))

    def read_analog(self, handle, block, n, timeout):
        read = C.c_int32()
        self.check(self.receive(handle, n, timeout, self.layout, block, block.size, C.byref(read), None))
        return read.value
