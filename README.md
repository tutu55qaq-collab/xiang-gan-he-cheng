# 相干合成

用实验室原有的 ArtDAQ 采集卡、输出卡、光电探测器和 PZT 做相干合束。第一步可以直接运行免标定控制，观察新算法在原光路上的表现。有条件安排电压扫描时，再使用独立标定程序，把控制量从伏特换成弧度。两条路径使用相同的采样、记录和状态切换逻辑。

## 下载后直接运行（Windows x64）

下载便携 ZIP，完整解压后双击 **启动.cmd**。选 **1** 跑离线演示，选 **2** 在原实验电脑上运行免标定自适应 SPGD。包内已包含 Python、NumPy、绘图依赖和中文说明。实机模式直接调用原实验电脑已安装的 64 位 ArtDAQ 驱动，无需另装 Python 封装。结果保存在解压目录的 `runs` 下。[下载 Windows 便携版](https://github.com/tutu55qaq-collab/xiang-gan-he-cheng/releases/download/v1.1.0/Coherent-SPGD-v1.1.0-Windows-x64.zip)

## 从源码在原实验电脑上开始

使用原实验程序所用的 Windows Python 环境，在包含 `spgd_9310_scintillation_index.py` 的**新版仓库目录**运行：

~~~powershell
python spgd_9310_scintillation_index.py run --iterations 3000
~~~

这条命令会驱动硬件。它从零附近开始，读取 `Dev1/ai0`，同时向 `Dev2/ao0:9` 写出十个电压。控制目标是提高 ai0 的探测电压。程序采用原脚本实际使用的 ±8 V AO 命令范围，默认全部十路有效。正常结束或按 Ctrl+C 时，程序尝试向十路写 0 V 再关闭任务。原来习惯双击或直接运行脚本的用户，仍可从菜单选 **1** 开始默认的 20000 轮实验。

当前项目目录下的 `slm/artdaq` 会自动找到。新克隆也可放在已有 `slm` 文件夹旁边，或使用原来已经能导入 `artdaq` 的 Python 环境。实机还需要原实验电脑的 ArtDAQ 原生驱动。仅在 Python 环境缺少依赖时运行 `python -m pip install -r requirements.txt`。厂商的驱动、SDK 和实验室原始数据由原实验环境提供。仓库中第一条提交保留了原版 9310 脚本，可用于历史对照。

**默认接线假设**沿用原单通道脚本。ai0 的读数越高应代表目标端口越亮。如果 ai0 只接多级网络的最终暗端口，降低该端口漏光也无法单独证明目标端口增亮。程序不根据一个电压读数猜测探测器的接法。实际只接六个执行器时，用 `--active` 指定真实编号，例如接在 ao0 至 ao5 才使用 `--active 0,1,2,3,4,5`。所有十路仍一起写出，未启用路保持 0 V。若该次实验允许的命令电压较低，可以用 `--limit` 收窄范围。

## 五个常用操作

| 想做什么 | 如何运行 |
|---|---|
| 在普通电脑上试一遍 | `python spgd_9310_scintillation_index.py run --sim --iterations 1800 --disturb-at 900` |
| 直接在原设备上试算法 | `python spgd_9310_scintillation_index.py run --iterations 3000` |
| 查一个通道的读数是否来得及建立 | `python spgd_9310_scintillation_index.py diagnose --active 0 --guard 40 --window 12` |
| 启动前自动试短窗口，再闭环 | `python spgd_9310_scintillation_index.py run --auto-window --iterations 3000` |
| 单独测电压与相位的关系 | `python spgd_9310_scintillation_index.py calibrate --out calibration-runs` |

用上一次成功的实机标定启动相位域控制，可在 PowerShell 中运行：

~~~powershell
$profile = Get-ChildItem calibration-runs -Recurse -Filter calibration.json |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python spgd_9310_scintillation_index.py run --calibration "$($profile.FullName)" --iterations 3000
~~~

`calibration-runs` 应用于同一接线、同一电压范围的实机标定。更换驱动器增益、重接 PZT、改变允许电压或发现条纹明显漂移后应重新标定。实验目录若同时保存多个接线方案，请直接给出对应文件路径。仿真产生的标定文件带有来源标记，实机命令会拒绝加载。

## 1.2 kHz 能解决到什么程度

原程序以每秒 240000 点连续采样，一轮正、负扰动各消耗 100 点，仅这项开销就把速率限制在 1200 轮/秒。新版允许更改窗口，并在每次 AO 写入返回后，通过采样计数排除缓冲区中已有的数据。计数器自检失败时，默认模式会改用写完 AO 才启动的有限采集。

直接运行时，SPGD 默认目标是 **1500 轮/秒**（周期约 667 微秒），ADC 采样率为 240 kSa/s。每次探测等待 40 点，再平均 20 点，为软件操作及中心测量留出时间。每轮提前完成会等到目标周期，超时会按实际速度继续。可用 `--target-hz 0` 取消限速，或用 `--target-hz 1200` 改变目标。窗口是否适合实际 PZT 可用 `diagnose` 或 `--auto-window` 验证。运行后在 `run.json` 查看 `target_hz` 和实测的 `summary.host_iterations_per_s`，再用中心功率曲线检查锁相质量。

## 结果在哪里

每次运行都会打印一个唯一的输出目录。先看 `run.json` 中的运行状态、实际采样模式和摘要，再看 `convergence.png` 和 `control.csv`。曲线使用撤掉正负扰动后重新测得的中心电压读数。双 PD 接好后加 `--dual-pd`，ai0 继续控制，ai1 同窗口记录。所有探测器读数单位都是伏特。比较光功率和光学增益时还需使用实验中的暗电平、响应系数和分光比。

下图来自六路光场仿真。第 900 轮改变了相位，最终反馈下降，控制器进入重捕，随后重新进入稳定跟踪。图中参考 PD 是仿真的独立监测信号。

![六路仿真中，反馈读数在相位跳变后恢复，参考探测器维持在约一伏](docs/phase-recovery.png)

## 详细说明

- [原程序逐项错误分析、硬件协议、采样时序与速率核算](docs/采样与修复说明.md)
- [免标定和相位域算法、三种状态、标定步骤及参数](docs/控制与标定手册.md)
- [复现实验、仿真验证结果、实机验收与记录字段](docs/验证与实验记录.md)

本阶段的控制器只使用反馈读数和可选的单通道相位表。树形 MZI 的各级端口识别、逐节点模型求解和确定性初始化属于下一阶段。当前“初始捕获”由随机扰动搜索完成。
