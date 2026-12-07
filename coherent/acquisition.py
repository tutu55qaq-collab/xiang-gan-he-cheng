"""One voltage command and one attributable photodetector sample window."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np


@dataclass
class Reading:
    values: np.ndarray
    fence: int
    first: int
    stop: int
    discarded: int
    command_ns: int
    ready_ns: int
    block: np.ndarray


class Acquisition:
    def __init__(self, device, rate, guard, window, limit=8.0):
        self.device = device
        self.rate = rate
        self.guard = guard
        self.window = window
        self.limit = limit
        if rate <= 0 or guard < 0 or window < 1 or guard + window > rate:
            raise ValueError("Invalid sample rate or acquisition window")

    def set_guard(self, count):
        if count < 0 or count + self.window > self.rate:
            raise ValueError("invalid settling interval")
        self.device.set_window(count + self.window)
        self.guard = count

    def measure(self, voltages):
        voltages = np.asarray(voltages, dtype=float)
        if (
            voltages.shape != (10,)
            or not np.isfinite(voltages).all()
            or np.any(abs(voltages) > self.limit + 1e-10)
        ):
            raise ValueError("AO command outside the configured range")
        command_ns = perf_counter_ns()
        self.device.write(voltages)
        n = self.guard + self.window
        if self.device.mode == "finite":
            block = self.device.finite_read(n)
            fence = 0  # local index within this newly started task
            dropped = 0
        else:
            fence = self.device.acquired()
            cursor = self.device.position()
            dropped = fence - cursor
            if dropped < 0 or dropped > self.rate:
                raise RuntimeError(f"Unusable AI counters: acquired={fence}, read={cursor}")
            block = self.device.read(dropped + n)[:, dropped:]
            if self.device.position() != fence + n:
                raise RuntimeError("AI read cursor jumped; discarding this measurement")
        if block.shape != (self.device.channels, n) or not np.isfinite(block).all():
            raise RuntimeError("Incomplete or non-finite AI block")
        return Reading(
            block[:, self.guard :].mean(axis=1),
            fence,
            fence + self.guard,
            fence + n,
            dropped,
            command_ns,
            perf_counter_ns(),
            block,
        )
