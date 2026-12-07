#静态扰动变量，最大频率700hz
import numpy as np
import time
import ctypes
from typing import Tuple, Optional
import matplotlib.pyplot as plt
import artdaq
from artdaq.constants import AcquisitionType, FillMode
from artdaq.errors import check_for_error
from artdaq._lib import lib_importer, c_bool32, wrapped_ndpointer

#算法循环理论最大速率可以达到1350Hz
sample_rate = 240000  # 采样频率
spc = 50  # 每通道读取样本数
nospc = 100  # 每次读取的样本数
task_ai = artdaq.Task("ai")
task_ai.ai_channels.add_ai_voltage_chan("Dev1/ai0")
task_ai.timing.cfg_samp_clk_timing(rate=sample_rate, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=spc)

task_ao = artdaq.Task("ao")
task_ao.ao_channels.add_ao_voltage_chan("Dev2/ao0:9")

def _make_fast_write ( task_ao, num_channels ):
    # 1) 预获取 C 函数指针并设好 argtypes（只做一次，跳过循环内的锁检查）
    cfunc = lib_importer.windll.ArtDAQ_WriteAnalogF64
    cfunc.argtypes = [
        lib_importer.task_handle, ctypes.c_int, c_bool32,
        ctypes.c_double, ctypes.c_int,
        wrapped_ndpointer(dtype=np.float64, flags=('C', 'W')),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(c_bool32),
    ]
    handle = task_ao._handle
    samps_written = ctypes.c_int()  # 复用同一个 ctypes 对象
    data_layout_val = FillMode.GROUP_BY_CHANNEL.value
    timeout = 10.0
    # 2) 预分配 C-contiguous float64 缓冲区，避免每次 asarray
    buf = np.empty(num_channels, dtype=np.float64)
    def fast_write ( voltages ):
        np.copyto(buf, voltages)  # 原地拷贝，不重新分配
        err = cfunc(handle, 1, True, timeout, data_layout_val,
                    buf, ctypes.byref(samps_written), None)
        check_for_error(err)
        return samps_written.value

    return fast_write

def apply_voltage_limit(voltage, min_v: float = -8.0, max_v: float = 8.0):
    """
    将电压值限制在指定范围内，超出范围时反向调整
    支持单个值和数组输入

    规则:
    - 当电压超过max_v时，从max_v开始反向减少
    - 当电压小于min_v时，从min_v开始反向增大

    示例:
    - 输入6V → 输出4V (5 - (6-5) = 4)
    - 输入-1V → 输出1V (0 + 1 = 1)
    - 输入7V → 输出3V (5 - (7-5) = 3)
    - 输入-2V → 输出2V (0 + 2 = 2)

    参数:
    ----------
    voltage : float or np.ndarray
        原始电压值或电压数组
    min_v : float
        最小电压值
    max_v : float
        最大电压值

    返回:
    -------
    limited_voltage : float or np.ndarray
        限制在指定范围内的电压值或电压数组
    """
    voltage_range = max_v - min_v

    # 处理数组输入
    if isinstance(voltage, np.ndarray):
        limited_voltage = np.zeros_like(voltage)
        for i in range(len(voltage)):
            v = voltage[i]
            if v > max_v:
                # 超过最大值，反向减少
                excess = v - max_v
                cycles = excess // voltage_range
                remainder = excess % voltage_range
                if cycles % 2 == 0:
                    # 偶数个周期，从最大值开始减少
                    limited_voltage[i] = max_v - remainder
                else:
                    # 奇数个周期，从最小值开始增加
                    limited_voltage[i] = min_v + remainder
            elif v < min_v:
                # 小于最小值，反向增大
                deficit = min_v - v
                cycles = deficit // voltage_range
                remainder = deficit % voltage_range
                if cycles % 2 == 0:
                    # 偶数个周期，从最小值开始增加
                    limited_voltage[i] = min_v + remainder
                else:
                    # 奇数个周期，从最大值开始减少
                    limited_voltage[i] = max_v - remainder
            else:
                # 在范围内，直接返回
                limited_voltage[i] = v
        # 确保结果在范围内（安全检查）
        limited_voltage = np.clip(limited_voltage, min_v, max_v)
        return limited_voltage
    else:
        # 处理单个值输入
        if voltage > max_v:
            # 超过最大值，反向减少
            excess = voltage - max_v
            cycles = excess // voltage_range
            remainder = excess % voltage_range
            if cycles % 2 == 0:
                # 偶数个周期，从最大值开始减少
                limited_voltage = max_v - remainder
            else:
                # 奇数个周期，从最小值开始增加
                limited_voltage = min_v + remainder
        elif voltage < min_v:
            # 小于最小值，反向增大
            deficit = min_v - voltage
            cycles = deficit // voltage_range
            remainder = deficit % voltage_range
            if cycles % 2 == 0:
                # 偶数个周期，从最小值开始增加
                limited_voltage = min_v + remainder
            else:
                # 奇数个周期，从最大值开始减少
                limited_voltage = max_v - remainder
        else:
            # 在范围内，直接返回
            limited_voltage = voltage
        # 确保结果在范围内（安全检查）
        limited_voltage = np.clip(limited_voltage, min_v, max_v)
        return limited_voltage


def calculate_scintillation_index(power: np.ndarray) -> float:
    """计算闪烁指数 SI = Var(P) / <P>²，忽略 NaN 和 Inf。"""
    power = np.asarray(power, dtype=float)
    valid_power = power[np.isfinite(power)]

    if valid_power.size == 0:
        return np.nan

    mean_power = np.mean(valid_power)
    if mean_power == 0:
        return np.nan

    return float(np.var(valid_power) / (mean_power ** 2))


def spgd_pzt_algorithm(
        num_pzt: int,
        initial_voltages: np.ndarray,
        num_iterations: int,
        learning_rate: float,
        perturbation_size: float,
        min_voltage: float = 0.0,
        max_voltage: float = 5.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用SPGD算法控制PZT（压电陶瓷）

    参数:
    ----------
    num_pzt : int
        PZT数量
    initial_voltages : np.ndarray
        初始电压值
    num_iterations : int
        迭代次数
    learning_rate : float
        学习率
    perturbation_size : float
        扰动幅度
    output_channels : list
        输出通道列表，如['ao0', 'ao1']
    min_voltage : float
        最小输出电压
    max_voltage : float
        最大输出电压

    返回:
    ----------
    optimal_voltages : np.ndarray
        优化后的电压值
    performance_history : np.ndarray
        性能历史记录
    """
    global nospc
    global task_ai, task_ao

    # 第三步 开始AI采集任务


    # 初始化电压
    current_voltages = initial_voltages.copy()
    performance_history = np.zeros(num_iterations)

    print(f"开始SPGD算法优化：{num_pzt}个PZT，{num_iterations}次迭代")
    print(f"学习率: {learning_rate:.4f}, 扰动幅度: {perturbation_size:.4f}")
    print(f"电压范围: {min_voltage:.2f}V - {max_voltage:.2f}V")
    print(f"使用硬件采集设备: Dev1/ai0")
    print(f"每次读取样本数: {nospc}")

    # 初始化输出电压
    fast_write = _make_fast_write(task_ao, num_pzt) # 初始化电压
    fast_write(current_voltages)
    task_ai.start()
    algorithm_start_time = time.time()  # 记录算法开始时间

    # SPGD主循环
    for iter_idx in range(num_iterations):
        # task_ai.read(number_of_samples_per_channel=200)
        # 参数为0.5的伯努利分布：20%概率取+1，80%概率取-1
        prob_positive = 0.5
        random_values = np.random.rand(num_pzt)  # 生成0-1之间的随机数
        perturbation_vector = np.where(random_values < prob_positive, 1, -1) * perturbation_size

        # 施加正扰动并测量功率
        voltages_plus = current_voltages + perturbation_vector
        voltages_plus = apply_voltage_limit(voltages_plus)

        # 输出正扰动电压
        fast_write(voltages_plus)


        # 测量功率
        J_plus = np.mean(task_ai.read(number_of_samples_per_channel=nospc)[-20:])


        # 施加负扰动并测量功率
        voltages_minus = current_voltages - perturbation_vector
        voltages_minus = apply_voltage_limit(voltages_minus)

        # 输出负扰动电压
        fast_write(voltages_minus)

        # 测量功率
        J_minus = np.mean(task_ai.read(number_of_samples_per_channel=nospc)[-20:])

        # 计算性能指标变化量
        delta_J = (J_plus - J_minus)

        # 更新电压
        current_voltages = current_voltages + learning_rate * delta_J * perturbation_vector

        # 应用电压限制
        current_voltages = apply_voltage_limit(current_voltages)

        # 输出更新后的电压
        #fast_write(current_voltages)

        # 记录当前性能
        #current_performance = J_plus


        performance_history[iter_idx] = J_minus

        #optimal_voltages = current_voltages

    # 显示最终结果

    algorithm_end_time = time.time()
    task_ai.stop()
    task_ai.close()
    task_ao.stop()
    task_ao.close()
    fps = num_iterations / (algorithm_end_time - algorithm_start_time)
    print(f"平均帧率: {fps:.2f} Hz")

    power_after_5000 = performance_history[2000:]
    mean_power = np.mean(power_after_5000)
    scintillation_index = calculate_scintillation_index(power_after_5000)
    print(f"5000次迭代后的功率均值: {mean_power:.6f}")
    print(f"5000次迭代后的闪烁指数 SI = Var(P) / <P>²: {scintillation_index:.6f}")

    # 绘制收敛曲线
    plot_convergence(performance_history, num_iterations, mean_power, scintillation_index)

    return performance_history


def plot_convergence(performance_history: np.ndarray, num_iterations: int,
                     mean_power: float = None, scintillation_index: float = None) -> None:
    """
    绘制算法收敛曲线并保存数据和图片，不弹出显示窗口。
    """

    performance_history = np.asarray(performance_history, dtype=float)

    # 保存 CSV 数据
    csv_filename = "spgd_pzt_performance.csv"

    np.savetxt(
        csv_filename,
        performance_history,
        delimiter=',',
        header='power',
        comments='',
        fmt='%.6f'
    )

    print(f"✓ CSV格式数据已保存到: {csv_filename}")

    # 检查数据
    print("\n数据检查:")
    print(f"performance_history 长度: {len(performance_history)}")
    print(f"num_iterations: {num_iterations}")
    print(f"NaN 数量: {np.isnan(performance_history).sum()}")
    print(f"Inf 数量: {np.isinf(performance_history).sum()}")

    # 去除 nan 和 inf
    valid_mask = np.isfinite(performance_history)
    valid_data = performance_history[valid_mask]

    if len(valid_data) == 0:
        print("错误：performance_history 中没有有效数据，无法绘图")
        return

    print("\n数据统计信息:")
    print(f"最大值: {np.max(valid_data):.6f}")
    print(f"最小值: {np.min(valid_data):.6f}")
    print(f"平均值: {np.mean(valid_data):.6f}")
    print(f"标准差: {np.std(valid_data):.6f}")

    # 构造 x 轴
    x_all = np.arange(1, len(performance_history) + 1)
    x_valid = x_all[valid_mask]

    png_filename = "spgd_pzt_convergence1.png"

    try:
        plt.figure(figsize=(10, 6))

        plt.plot(
            x_valid,
            valid_data,
            'b-',
            linewidth=1.5,
            label='Performance'
        )

        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Voltage / Power', fontsize=12)
        plt.title('SPGD PZT Optimization Convergence', fontsize=14)
        plt.grid(True, alpha=0.3)

        # 在右上角标注功率均值和闪烁指数
        if mean_power is not None or scintillation_index is not None:
            info_lines = []
            if mean_power is not None:
                info_lines.append(f'<P> = {mean_power:.6f}')
            if scintillation_index is not None:
                info_lines.append(f'SI  = {scintillation_index:.6f}')
            info_text = '\n'.join(info_lines)
            plt.text(0.98, 0.97, info_text, transform=plt.gca().transAxes,
                     fontsize=11, verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8))

        plt.legend()

        y_min = -0.5
        y_max = 3.5
        y_margin = (y_max - y_min) * 0.1
        plt.ylim(y_min - y_margin, y_max + y_margin)

        plt.tight_layout()

        # 只保存一次
        plt.savefig(
            png_filename,
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()

        print(f"✓ 收敛曲线图片已保存到: {png_filename}")

    except Exception as e:
        plt.close()
        print(f"绘图保存失败: {e}")

def example_usage():
    """
    使用示例
    """
    # 设置随机种子以便复现结果
    np.random.seed(42)

    # 首先测试硬件连接
    # if not test_hardware_connection():
    #     print("警告: 硬件连接测试失败，算法将使用模拟值运行")

    # 参数设置
    num_pzt = 10
    initial_voltages = np.full(num_pzt, 0)  # 初始电压设为中间值
    num_iterations = 20000  # 减少迭代次数以便快速测试
    learning_rate = 0.4
    perturbation_size = 0.03

    print(f"\nSPGD PZT算法参数:")
    print(f"PZT数量: {num_pzt}")
    print(f"迭代次数: {num_iterations}")
    print(f"学习率: {learning_rate:.4f}")
    print(f"扰动幅度: {perturbation_size:.4f}")
    print(f"初始电压: {initial_voltages}")

    # 运行SPGD算法
    print("\n开始SPGD PZT优化...")
    start_time = time.time()

    performance_history = spgd_pzt_algorithm(
        num_pzt, initial_voltages, num_iterations, learning_rate, perturbation_size
    )

    elapsed_time = time.time() - start_time

    print(f"\n优化总耗时: {elapsed_time:.2f}秒")
    print(f"平均每次迭代耗时: {elapsed_time / num_iterations:.6f}秒")

    return performance_history





if __name__ == "__main__":
    # 运行示例
    try:
        # 询问用户要运行什么测试
        print("请选择要运行的测试:")
        print("1. SPGD算法优化")
        choice = input("请输入选项 (1/2): ")

        if choice == "1":
            # 运行SPGD算法
            performance_history = example_usage()

            # 显示电压分布
            # try:
            #     plt.figure(figsize=(12, 4))
            #
            #     # 子图1: 电压分布
            #     plt.subplot(1, 2, 1)
            #     plt.bar(range(1, len(optimal_voltages) + 1), optimal_voltages)
            #     plt.xlabel('PZT编号')
            #     plt.ylabel('电压(V)')
            #     plt.title('优化后电压分布')
            #     plt.ylim(0, 10)
            #     plt.grid(True, alpha=0.3)
            #
            #     # 子图2: 收敛曲线
            #     plt.subplot(1, 2, 2)
            #     plt.plot(range(1, len(performance_history) + 1), performance_history, 'b-', linewidth=1.5)
            #     plt.xlabel('迭代次数')
            #     plt.ylabel('功率')
            #     plt.title('收敛曲线')
            #     plt.grid(True, alpha=0.3)
            #
            #     plt.tight_layout()
            #     png_filename = "spgd_pzt_convergence2.png"
            #     # 保存为 PNG，不弹窗
            #     plt.savefig(png_filename, dpi=300, bbox_inches='tight')
            #     plt.close()
            # except Exception as e:
            #     print(f"绘图失败: {e}")
        else:
            print("无效选项，程序退出")

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序运行错误: {e}")

