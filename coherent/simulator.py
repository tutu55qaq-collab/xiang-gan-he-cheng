"""An unequal-amplitude, six-input tree. The controller has no access to its state."""

import numpy as np


class SimDevice:
    def __init__(self, rate, channels, seed=42, mode="continuous", noise=0.001):
        self.rate, self.channels = rate, channels
        self.mode = "finite" if mode == "finite" else "continuous"
        self.rng = np.random.default_rng(seed)
        self.periods = np.linspace(2.6, 4.0, 10)
        self.offsets = self.rng.uniform(-2.5, 2.5, 10)
        self.inputs = np.sqrt([1.0, 0.8, 1.1, 1.2, 0.9, 1.0])
        self.old = self.target = self.power(np.zeros(10))
        self.cursor = self.produced = self.switch = 0
        self.noise = noise

    def power(self, v):
        phases = 2 * np.pi * v / self.periods + self.offsets
        a, b, c, d, e, f = self.inputs

        def combine(x, y, i):
            alpha, beta = phases[2 * i : 2 * i + 2]
            return np.exp(0.5j * beta) * (
                np.exp(1j * alpha) * np.cos(beta / 2) * x + np.sin(beta / 2) * y
            )

        left = combine(combine(a, b, 0), combine(c, d, 1), 3)
        return abs(combine(left, combine(e, f, 2), 4)) ** 2

    def disturb(self):
        self.offsets += np.array([1.4, -2.4, 0.9, 1.7, -2.0, 1.2, 2.4, -1.8, 2.7, 1.8])

    def response(self, indices):
        # USB/actuator delay plus a first-order optical settling transient.
        age = np.maximum(indices - self.switch - 4, 0)
        return self.target + (self.old - self.target) * np.exp(-age / 5)

    def write(self, v):
        self.produced += int(self.rng.integers(2, 13))
        self.old = float(self.response(self.produced))
        self.switch = self.produced
        self.target = self.power(v)

    def acquired(self):
        return self.produced

    def position(self):
        return self.cursor

    def read(self, n):
        indices = np.arange(self.cursor, self.cursor + n)
        pd = self.response(indices) + self.rng.normal(0, self.noise, n)
        self.cursor += n
        self.produced = max(self.produced, self.cursor)
        if self.channels == 1:
            return pd[None, :]
        return np.vstack([pd, 1.0 + self.rng.normal(0, self.noise, n)])

    def finite_read(self, n):
        self.cursor = self.produced
        return self.read(n)

    def set_window(self, count):
        pass  # Each simulated acquisition accepts its requested sample count.

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.write(np.zeros(10))
