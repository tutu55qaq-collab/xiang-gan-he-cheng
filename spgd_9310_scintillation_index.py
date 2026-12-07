"""Windows 实验入口；直接运行保留原菜单中的选项 1。"""

import numpy as np

from coherent.cli import execute, main, parser


def calculate_scintillation_index(power):
    values = np.asarray(power, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size or values.mean() == 0:
        return np.nan
    return float(values.var() / values.mean() ** 2)


def spgd_pzt_algorithm(
    num_pzt,
    initial_voltages,
    num_iterations,
    learning_rate,
    perturbation_size,
    min_voltage=-8.0,
    max_voltage=8.0,
):
    """原函数调用入口，返回每轮负扰动的读数，单位为 V。"""
    if not 1 <= num_pzt <= 10:
        raise ValueError("num_pzt must be between 1 and 10")
    args = parser().parse_args(
        ["run", "--active", ",".join(map(str, range(num_pzt))), "--iterations", str(num_iterations)]
    )
    history, _, _ = execute(
        args,
        initial=initial_voltages,
        compatibility=(min_voltage, max_voltage, perturbation_size, learning_rate),
    )
    return history


def example_usage():
    return execute(parser().parse_args(["run"]))[0]


if __name__ == "__main__":
    raise SystemExit(main())
