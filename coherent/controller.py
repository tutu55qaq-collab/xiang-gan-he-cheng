"""Two-sided SPGD in volts or calibrated radians, with three feedback strategies."""

import csv
from collections import deque
from time import perf_counter_ns, sleep

import numpy as np


class Strategy:
    def __init__(self, minimize=False):
        self.minimize = minimize
        self.name = "capture"
        self.recent = deque(maxlen=8)
        self.reference = 0.0
        self.dips = 0

    def observe(self, power):
        self.recent.append(power)
        if self.name == "track":
            if self.minimize:
                lost = power > self.reference + 0.22 * max(abs(self.reference), 0.02)
            else:
                lost = power < 0.78 * self.reference
            self.dips = self.dips + 1 if lost else 0
            if self.dips >= 2:
                self.name = "reacquire"
                self.recent.clear()
                self.dips = 0
            else:
                smoothed = 0.9 * self.reference + 0.1 * power
                if self.minimize:
                    self.reference = min(
                        self.reference + 0.002 * max(abs(self.reference), 0.02), smoothed
                    )
                else:
                    self.reference = max(0.998 * self.reference, smoothed)
        elif len(self.recent) == self.recent.maxlen:
            window = np.asarray(self.recent)
            level = max(abs(window.mean()), 0.02) if self.minimize else window.mean()
            if level > 0 and np.ptp(window) < 0.045 * level:
                self.reference = float(window.mean())
                self.name = "track"

    def parameters(self, phase):
        # (symmetric probe size, normalized gradient gain, max update per actuator)
        if phase:
            return {
                "capture": (0.14, 0.25, 0.15),
                "track": (0.05, 0.10, 0.045),
                "reacquire": (0.18, 0.28, 0.18),
            }[self.name]
        return {
            "capture": (0.055, 0.055, 0.07),
            "track": (0.025, 0.024, 0.025),
            "reacquire": (0.080, 0.068, 0.085),
        }[self.name]


def finish_period(start_ns, period_ns):
    """Pace from this iteration's real start. Late cycles never trigger catch-up bursts."""
    now = perf_counter_ns()
    remaining = start_ns + period_ns - now
    # A sub-millisecond Windows sleep can outlast the entire 1.5 kHz period.
    if remaining > 2_000_000:
        sleep((remaining - 1_000_000) / 1e9)
    while now < start_ns + period_ns:
        now = perf_counter_ns()
    return now


def run_loop(
    acq,
    coords,
    iterations,
    path,
    seed,
    interval,
    disturb_at=None,
    initial=None,
    capture_settings=None,
    *,
    target_hz=0.0,
):
    center = np.zeros(len(coords.active)) if initial is None else np.asarray(initial, dtype=float).copy()
    if (
        center.shape != coords.low.shape
        or not np.isfinite(center).all()
        or np.any(center < coords.low)
        or np.any(center > coords.high)
    ):
        raise ValueError("initial coordinates outside range")
    rng = np.random.default_rng(seed)
    direction = np.sign(capture_settings[1]) if capture_settings is not None else 1
    state = Strategy(minimize=direction < 0)
    fields = [
        "iteration",
        "strategy",
        "probe",
        "gain",
        "J_plus_V",
        "J_minus_V",
        "J0_V",
        "reference_V",
        "wraps",
        "plus_fence",
        "plus_first",
        "plus_stop",
        "minus_fence",
        "minus_first",
        "minus_stop",
        "discarded",
        "plus_command_ns",
        "plus_ready_ns",
        "minus_command_ns",
        "minus_ready_ns",
        "J0_ready_ns",
        "center_first",
        "center_stop",
    ]
    group = [f"ao{i}" for i in coords.active]
    fields += (
        ["plus_" + k + "_V" for k in group]
        + ["minus_" + k + "_V" for k in group]
        + ["center_" + k + "_V" for k in group]
    )
    probes, centers, transitions = [], [], [(0, "capture")]
    cycle_us = np.empty(iterations)
    period_ns = round(1e9 / target_hz) if target_hz else 0

    def settle_wrap(v):
        old_guard = acq.guard
        acq.set_guard(min(acq.rate - acq.window, max(old_guard, int(0.003 * acq.rate))))
        try:
            acq.measure(v)
        finally:
            acq.set_guard(old_guard)

    with (path / "control.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for step in range(iterations):
            loop_start = perf_counter_ns()
            if step == disturb_at:
                acq.device.disturb()
            mode = state.name
            d, gain, cap = state.parameters(coords.phase)
            if mode == "capture" and capture_settings is not None:
                d, gain = capture_settings
            else:
                gain *= direction
            center, wraps = coords.bound(center, d)
            if wraps:
                settle_wrap(coords.volts(center))
            sign = rng.choice([-1.0, 1.0], size=len(center))
            plus_v, minus_v = coords.volts(center + d * sign), coords.volts(center - d * sign)
            plus = acq.measure(plus_v)
            minus = acq.measure(minus_v)
            p, m = plus.values[0], minus.values[0]
            scale = max((abs(p) + abs(m)) / 2, 0.02)
            gradient = sign * ((p - m) / (2 * d * scale))
            center, extra = coords.bound(center + np.clip(gain * gradient, -cap, cap), d)
            center_v = coords.volts(center)
            if extra:
                settle_wrap(center_v)
            j0 = aux = timestamp = first = stop = ""
            if step % interval == 0 or step == iterations - 1 or extra or wraps:
                reading = acq.measure(center_v)
                j0 = float(reading.values[0])
                if len(reading.values) > 1:
                    aux = reading.values[1]
                timestamp, first, stop = reading.ready_ns, reading.first, reading.stop
                centers.append(j0)
                state.observe(j0)
                if state.name != mode:
                    transitions.append((step + 1, state.name))
            writer.writerow(
                [
                    step,
                    mode,
                    d,
                    gain,
                    p,
                    m,
                    j0,
                    aux,
                    wraps + extra,
                    plus.fence,
                    plus.first,
                    plus.stop,
                    minus.fence,
                    minus.first,
                    minus.stop,
                    plus.discarded + minus.discarded,
                    plus.command_ns,
                    plus.ready_ns,
                    minus.command_ns,
                    minus.ready_ns,
                    timestamp,
                    first,
                    stop,
                    *plus_v[coords.active],
                    *minus_v[coords.active],
                    *center_v[coords.active],
                ]
            )
            probes.append(m)
            cycle_us[step] = (finish_period(loop_start, period_ns) - loop_start) / 1000
    tail = np.asarray(centers[len(centers) // 2 :])
    mean = float(tail.mean())
    summary = dict(
        first_center_V=centers[0],
        last_center_V=centers[-1],
        center_samples=len(centers),
        mean_last_half_center_V=mean,
        si_last_half_center=(
            float(tail.var() / mean**2) if len(tail) > 1 and abs(mean) > 1e-12 else None
        ),
        transitions=transitions,
        cycle_us_p50=float(np.median(cycle_us)),
        cycle_us_p95=float(np.quantile(cycle_us, 0.95)),
    )
    return np.asarray(probes), summary
