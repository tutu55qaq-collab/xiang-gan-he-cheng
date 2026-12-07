"""Independent static fringe calibration. Only accepted scans produce a control profile."""

import csv
import json

import numpy as np

TAU = 2 * np.pi


def fit_fringe(v, y):
    # A linear-frequency search avoids guessing peaks from noisy individual samples.
    span = np.ptp(v)
    best = None
    for cycles in np.linspace(1.5, min(20, (len(v) - 1) / 8), 600):
        k = TAU * cycles / span
        design = np.column_stack((np.ones_like(v), np.cos(k * v), np.sin(k * v)))
        terms = np.linalg.lstsq(design, y, rcond=None)[0]
        error = np.mean((design @ terms - y) ** 2)
        if best is None or error < best[0]:
            best = error, k, terms
    error, k, (offset, a, b) = best
    amp = np.hypot(a, b)
    quality = 1 - error / max(np.var(y), 1e-16)
    contrast = amp / max(abs(offset), amp, 1e-12)
    if quality < 0.97 or contrast < 0.035 or amp < 1e-5:
        raise ValueError(f"weak or distorted fringe: R2={quality:.3f}, contrast={contrast:.3f}")
    expected = k * v - np.arctan2(b, a)
    principal = np.arccos(np.clip((y - offset) / amp, -1, 1))
    branches = np.vstack([principal, -principal])
    branches += TAU * np.round((expected - branches) / TAU)
    phase = branches[np.argmin(abs(branches - expected), axis=0), np.arange(len(v))]
    if np.any(np.diff(phase) < -0.08):
        raise ValueError("phase curve reverses direction")
    return phase, TAU / k, float(quality), float(contrast)


def calibrate(acq, active, path, source, points=161):
    if points < 49:
        raise ValueError("calibration requires at least 49 points")
    limit = acq.limit
    v = np.linspace(-limit, limit, points)
    report = dict(
        version=1, source=source, ao="Dev2/ao0:9", ai="Dev1/ai0", limit=limit, channels={}, failures={}
    )
    with (path / "scan.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ao", "sweep", "volts", "pd_V", "first_sample", "stop_sample"])
        for i in active:
            fits = []
            command = np.zeros(10)
            try:
                for label, sweep in (("up", v), ("down", v[::-1])):
                    power = []
                    for value in sweep:
                        command[i] = value
                        m = acq.measure(command)
                        power.append(m.values[0])
                        writer.writerow([i, label, value, power[-1], m.first, m.stop])
                    fits.append(fit_fringe(v, np.array(power if label == "up" else power[::-1])))
                up, down = fits
                down_phase = down[0] + TAU * np.round(np.median(up[0] - down[0]) / TAU)
                hysteresis = float(np.max(abs(up[0] - down_phase)))
                if hysteresis > 0.35 or abs(up[1] / down[1] - 1) > 0.04:
                    raise ValueError(f"forward/reverse disagreement: {hysteresis:.3f} rad")
                phase = (up[0] + down_phase) / 2
                phase -= np.interp(0, v, phase)
                # Remove duplicate phase knots at fringe extrema.
                keep = np.r_[True, np.diff(np.maximum.accumulate(phase)) > 1e-7]
                report["channels"][str(i)] = dict(
                    volts=v[keep].tolist(),
                    radians=phase[keep].tolist(),
                    period_V=float((up[1] + down[1]) / 2),
                    max_hysteresis_rad=hysteresis,
                    min_R2=min(up[2], down[2]),
                    min_contrast=min(up[3], down[3]),
                )
            except ValueError as error:
                report["failures"][str(i)] = str(error)
            finally:
                acq.device.write(np.zeros(10))
                handle.flush()
    (path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["failures"]:
        raise ValueError(
            f"Calibration rejected channels {report['failures']}; see scan.csv and report.json"
        )
    (path / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class Coordinates:
    def __init__(self, active, limit, profile=None, source="simulation"):
        self.active = np.array(active, dtype=int)
        self.phase = profile is not None
        self.curves = []
        if self.phase:
            if (
                profile.get("source") != source
                or profile.get("version") != 1
                or profile.get("ao") != "Dev2/ao0:9"
                or profile.get("ai") != "Dev1/ai0"
                or profile.get("failures")
                or not np.isclose(profile["limit"], limit)
            ):
                raise ValueError("Calibration equipment, backend, range or quality mismatch")
        for i in self.active:
            if self.phase:
                if str(i) not in profile["channels"]:
                    raise ValueError(f"AO{i} missing from calibration")
                record = profile["channels"][str(i)]
                x = np.asarray(record["radians"], dtype=float)
                v = np.asarray(record["volts"], dtype=float)
                if (
                    x.ndim != 1
                    or x.shape != v.shape
                    or x.size < 3
                    or not np.isfinite([x, v]).all()
                    or np.any(np.diff(x) <= 0)
                    or np.any(np.diff(v) <= 0)
                    or np.max(abs(v)) > limit + 1e-9
                    or x[0] >= 0
                    or x[-1] <= 0
                    or np.ptp(x) < TAU + 0.5
                ):
                    raise ValueError(f"Invalid phase table for AO{i}")
            else:
                v = x = np.array([-limit, limit])
            self.curves.append((x, v))
        self.low = np.array([x[0] for x, _ in self.curves])
        self.high = np.array([x[-1] for x, _ in self.curves])

    def bound(self, center, margin):
        lo, hi = self.low + margin, self.high - margin
        if np.any(lo >= hi):
            raise ValueError("probe exceeds available command range")
        out = center.copy()
        wraps = 0
        if self.phase:
            below, above = out < lo, out > hi
            out[below] += TAU * np.ceil((lo[below] - out[below]) / TAU)
            out[above] -= TAU * np.ceil((out[above] - hi[above]) / TAU)
            wraps = int(np.count_nonzero(below | above))
        return np.clip(out, lo, hi), wraps

    def volts(self, x):
        if np.any(x < self.low - 1e-10) or np.any(x > self.high + 1e-10):
            raise ValueError("coordinate outside calibrated range")
        command = np.zeros(10)
        command[self.active] = [np.interp(q, axis, v) for q, (axis, v) in zip(x, self.curves)]
        return command
