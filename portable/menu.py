"""Entry point for an unpacked Windows distribution."""

from coherent.cli import main


def choose():
    print("相干合成  |  Windows 64 位便携版")
    print("1  离线仿真（演示相位突变后重新捕获，不访问硬件）")
    print("2  实机运行免标定自适应 SPGD（目标 1.5 kHz）")
    print("3  实机独立标定（默认十路，每路在 ±8 V 内扫描）")
    print("4  实机加载已有标定文件，运行相位域 SPGD")
    print("5  实机自动试验采样窗口并运行")
    print("0  退出")
    options = {
        "1": ["run", "--sim", "--dual-pd", "--iterations", "1800", "--disturb-at", "900"],
        "2": ["run"],
        "3": ["calibrate"],
        "4": ["run"],
        "5": ["run", "--auto-window"],
    }
    choice = input("选择编号：").strip()
    if choice == "0":
        return 0
    if choice not in options:
        print("没有这个编号。")
        return 1
    args = options[choice]
    if choice == "4":
        path = input("将 calibration.json 拖到这里或粘贴完整路径，然后回车：").strip().strip('"')
        args += ["--calibration", path]
    return main(args)


if __name__ == "__main__":
    raise SystemExit(choose())
