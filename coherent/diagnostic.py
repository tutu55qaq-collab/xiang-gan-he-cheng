"""Compare short-window responses with long-settled reference levels."""

import csv

import numpy as np


def diagnose(acq, channel, path, delta=0.15, repeats=32):
    rng = np.random.default_rng(17)
    command = np.zeros(10)
    levels = {-1: [], 1: []}
    trials = []
    with (path / "diagnostic.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.writer(h)
        writer.writerow(
            [
                "stage",
                "trial",
                "sign",
                "fence",
                "first",
                "stop",
                "discarded",
                "command_ns",
                "ready_ns",
                "pd_V",
                "block_ai0_V_in_time_order",
            ]
        )

        def sample(stage, idx, sign):
            command[channel] = sign * delta
            m = acq.measure(command)
            writer.writerow(
                [
                    stage,
                    idx,
                    sign,
                    m.fence,
                    m.first,
                    m.stop,
                    m.discarded,
                    m.command_ns,
                    m.ready_ns,
                    m.values[0],
                    " ".join(f"{p:.7g}" for p in m.block[0]),
                ]
            )
            return float(m.values[0])

        guard = acq.guard
        acq.set_guard(min(acq.rate - acq.window, max(guard, int(0.003 * acq.rate))))
        try:
            for sign in (-1, 1):
                for j in range(12):
                    p = sample("anchor", j, sign)
                    if j >= 4:
                        levels[sign].append(p)
        finally:
            acq.set_guard(guard)
        for j, sign in enumerate(rng.choice([-1, 1], repeats)):
            # Force each scored target to follow the opposite command.
            sample("opposite", j, -sign)
            trials.append((sign, sample("trial", j, sign)))
    low, high = (np.mean(levels[s]) for s in (-1, 1))
    noise = max(np.std(levels[-1]), np.std(levels[1]), 1e-6)
    gap = abs(high - low)
    if gap < 8 * noise:
        return dict(
            result="inconclusive",
            reason="two settled optical levels are indistinguishable",
            level_gap_V=gap,
            anchor_noise_V=noise,
        )
    relative_errors = [abs(p - (high if s == 1 else low)) / gap for s, p in trials]
    q95 = float(np.quantile(relative_errors, 0.95))
    return dict(
        result="pass" if q95 < 0.2 else "fail",
        trials=repeats,
        level_gap_V=gap,
        anchor_noise_V=noise,
        normalized_error_p95=q95,
    )


def select_guard(acq, active, path, amplitude):
    """Use the shortest tested guard that resolves every active channel at zero bias."""
    trials = []
    original = acq.guard
    for guard in sorted({12, 24, 40, original, 160, 480}):
        if guard + acq.window > acq.rate:
            continue
        acq.set_guard(guard)
        for i in active:
            folder = path / f"timing-{guard}-ao{i}"
            folder.mkdir()
            result = diagnose(acq, i, folder, amplitude)
            trials.append(dict(guard=guard, channel=i, **result))
            if result["result"] != "pass":
                break
        else:
            return dict(selected_guard=guard, tests=trials)
    acq.set_guard(original)
    raise ValueError(
        f"No common optical window verified; see {path}. Try run with an explicit --guard for a separate bench trial."
    )
