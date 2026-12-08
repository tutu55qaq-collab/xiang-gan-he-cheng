import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .acquisition import Acquisition
from .calibration import Coordinates, calibrate
from .controller import run_loop
from .diagnostic import diagnose, select_guard
from .hardware import hardware_device
from .simulator import SimDevice


def parser():
    p = argparse.ArgumentParser(description="相干合成：ArtDAQ 实验、标定与离线仿真")
    p.add_argument("action", choices=["run", "calibrate", "diagnose"])
    p.add_argument("--sim", action="store_true", help="使用六路光场仿真，无硬件访问")
    p.add_argument("--active", default="0,1,2,3,4,5,6,7,8,9", help="启用的 AO 编号")
    p.add_argument("--calibration", type=Path, help="独立标定得到的 calibration.json")
    p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--sample-rate", type=int, default=240000)
    p.add_argument("--target-hz", type=float, help="闭环目标轮数/秒，默认 1500；0 表示不限速")
    p.add_argument("--guard", type=int, help="每个命令之后丢弃的建立期样本数")
    p.add_argument("--auto-window", action="store_true", help="启动前自动对各有效 AO 试验采样窗口")
    p.add_argument("--window", type=int, default=20, help="每通道用于平均的点数")
    p.add_argument("--sampling", choices=["auto", "finite", "continuous"], default="auto")
    p.add_argument("--dual-pd", action="store_true")
    p.add_argument("--limit", type=float, default=8.0, help="允许的对称 AO 电压绝对值，上限 8 V")
    p.add_argument("--center-every", type=int, default=16)
    p.add_argument("--points", type=int, default=161, help="静态标定每方向点数")
    p.add_argument("--step-volts", type=float, default=0.15, help="时序诊断在零点两侧的命令幅度")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disturb-at", type=int, help="仿真中注入相位跳变的迭代编号")
    p.add_argument("--out", type=Path, default=Path("runs"))
    return p


def execute(args, initial=None, compatibility=None):
    active = [int(x) for x in args.active.split(",")]
    if not active or len(active) != len(set(active)) or min(active) < 0 or max(active) > 9:
        raise ValueError("active must contain unique AO indices in 0..9")
    if not 0 < args.limit <= 8 or args.iterations < 1 or args.center_every < 1:
        raise ValueError("incorrect limit, iterations or center-every")
    target_hz = args.target_hz
    if args.action == "run" and target_hz is None:
        target_hz = 1500.0
    if target_hz is not None and (args.action != "run" or not math.isfinite(target_hz) or target_hz < 0):
        raise ValueError("--target-hz must be finite and nonnegative and is only available with run")
    default_guard = {"run": 40, "calibrate": 480, "diagnose": 80}
    guard = args.guard if args.guard is not None else default_guard[args.action]
    if args.window < 1 or guard < 0 or guard + args.window > args.sample_rate:
        raise ValueError("invalid sample window")
    if args.disturb_at is not None and (
        not args.sim or args.action != "run" or not 0 <= args.disturb_at < args.iterations
    ):
        raise ValueError("disturb-at is only available inside a simulated control run")
    if args.auto_window and args.action != "run":
        raise ValueError("auto-window applies to run")
    if (args.action == "diagnose" or args.auto_window) and not 0 < args.step_volts <= args.limit:
        raise ValueError("diagnostic amplitude exceeds the voltage range")
    if args.action == "calibrate" and not 49 <= args.points <= 4097:
        raise ValueError("calibration points must be in [49,4097]")
    source = "simulation" if args.sim else "hardware"
    profile = None
    if args.calibration:
        if args.action != "run":
            raise ValueError("calibration profile is only used with run")
        profile = json.loads(args.calibration.read_text(encoding="utf-8"))
    coords = Coordinates(active, args.limit, profile, source)
    settings = None
    if compatibility is not None:
        lower, upper, d, gain = compatibility
        if not (
            -args.limit <= lower < upper <= args.limit
            and 0 < 2 * d < upper - lower
            and np.isfinite(gain)
        ):
            raise ValueError("invalid legacy controller parameters")
        coords.low[:] = lower
        coords.high[:] = upper
        settings = d, gain
    path = args.out / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + args.action + "-" + uuid4().hex[:8]
    )
    path.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        vars(args),
        guard=guard,
        target_hz=target_hz,
        source=source,
        coordinate="radians" if profile else "volts",
        active_channels=active,
        status="running",
        input_range_V=[-args.limit, args.limit],
    )
    if profile:
        (path / "used-calibration.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")

    def save():
        temp = path / "run.tmp"
        temp.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str, allow_nan=False),
            encoding="utf-8",
        )
        temp.replace(path / "run.json")

    save()
    print("运行记录", path.resolve(), flush=True)
    channels = 2 if args.dual_pd else 1
    device = (
        SimDevice(args.sample_rate, channels, args.seed, args.sampling)
        if args.sim
        else hardware_device(args.sample_rate, channels, args.sampling, guard + args.window)
    )
    history = None
    try:
        with device:
            metadata["sampling_used"] = device.mode
            acq = Acquisition(device, args.sample_rate, guard, args.window, args.limit)
            if args.auto_window:
                metadata["timing_test"] = select_guard(acq, active, path, args.step_volts)
                metadata["guard"] = acq.guard
                save()
            start = perf_counter()
            if args.action == "calibrate":
                result = calibrate(acq, active, path, source, args.points)
                summary = dict(accepted_channels=list(result["channels"]))
            elif args.action == "diagnose":
                summary = diagnose(acq, active[0], path, args.step_volts)
            else:
                print(f"SPGD 目标 {target_hz:g} Hz（0 表示不限速），ADC {args.sample_rate} 点/秒")
                history, summary = run_loop(
                    acq,
                    coords,
                    args.iterations,
                    path,
                    args.seed,
                    args.center_every,
                    args.disturb_at,
                    initial,
                    settings,
                    target_hz=target_hz,
                )
            elapsed = perf_counter() - start
            if args.action == "run":
                summary["host_iterations_per_s"] = args.iterations / elapsed
            summary["elapsed_s"] = elapsed
            metadata["summary"] = summary
        metadata["status"] = "completed"
        if args.action == "run":
            try:
                from .results import plot_run

                plot_run(path, summary)
            except (ImportError, OSError, ValueError) as error:
                metadata["plot_error"] = str(error)
                print("控制数据已保存，绘图失败：", error)
    except BaseException as error:
        metadata.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error)
        )
        raise
    finally:
        save()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return history, summary, path


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print("1. SPGD 算法优化（现有 ArtDAQ，免标定自适应）")
        if input("请输入选项：").strip() != "1":
            return 0
        argv = ["run"]
    args = parser().parse_args(argv)
    _, summary, _ = execute(args)
    return 2 if summary.get("result") in ("fail", "inconclusive") else 0
