# BCI 实时闭环控制系统 v2.0

基于脑机接口（BCI）的实时闭环游戏调控实验平台。通过检测受试者的脑状态指标，在不同游戏参数下进行脑状态模型拟合，得到最优脑状态区间，然后通过闭环算法将实际脑状态与期望最优状态进行实时控制，输出游戏参数调节指令以维持最优脑状态。

## 核心特性

- **三进程高并发架构**：LSL采集进程 → DSP算法进程 → UI渲染进程，严格分离，互不阻塞
- **插件式设计**：空间滤波器、特征提取器、拟合模型、控制器均可运行时动态切换
- **实时预处理管线**：带状态IIR高通滤波（跨chunk无缝衔接）+ 空间滤波 + 伪迹ZOH抑制
- **双特征引擎**：Welch PSD（关卡式游戏）+ Hilbert瞬时能量（动态连续游戏）
- **5种拟合模型**：偏正态分布、Sigmoid、指数衰减、高斯分布、线性
- **4种闭环控制器**：PID（增量/位置式）、离散PID、模糊逻辑、贝叶斯优化
- **在线自适应学习**：EMA平滑 + 滑动窗口 + 周期性重拟合 → 动态更新Target State
- **高性能可视化**：PyQtGraph + 降采样 + 环形缓冲区，4个实时图表同步渲染

## 快速开始

### 环境要求
- Python 3.10+
- Windows / Linux (含 WSL2)
- actiCHamp-Plus 放大器（或使用模拟模式调试）

### 安装
```bash
pip install -r requirements.txt
```

### 运行
```bash
# 模拟模式（无需硬件，使用虚拟EEG信号调试）
python main.py --sim

# 真实LSL模式（连接actiCHamp-Plus放大器）
python main.py

# 仅UI模式（不启动后端进程）
python main.py --sim --no-dsp
```

### 打包为exe
```bash
python build/build_exe.py           # 单文件exe
python build/build_exe.py --onedir  # 目录模式（启动更快）
```

## 项目结构

```
bci_closed_loop_AgentTeam/
├── main.py                    # 主入口（3进程启动器）
├── config.py                  # 全局配置（7个dataclass子系统）
├── requirements.txt
├── core/                      # 基础层
│   ├── ring_buffer.py         #   线程安全环形缓冲区
│   ├── ipc.py                 #   进程间通信（7Queue + SharedMemory）
│   └── plugin_base.py         #   插件架构（4ABC + PluginRegistry）
├── acquisition/               # 采集层
│   └── lsl_receiver.py        #   LSL数据接收 + 模拟信号发生器
├── dsp/                       # 算法层
│   ├── preprocessing.py       #   预处理管线（HP → Spatial → Artifact）
│   ├── feature_extractor.py   #   特征提取（Welch PSD + Hilbert）
│   ├── calibration.py         #   标定状态机 + 5种拟合模型
│   ├── optimizer.py           #   最优状态 + EMA在线学习
│   ├── controller.py          #   4种控制器 + TCP发送 + 闭环引擎
│   └── dsp_process.py         #   DSP进程完整闭环主循环
├── ui/                        # 可视化层
│   ├── worker.py              #   QThread IPC数据接收
│   ├── plots.py               #   4个PyQtGraph实时图表
│   ├── control_panel.py       #   5个控制面板区域
│   └── main_window.py         #   主窗口
├── tests/                     # 测试（11个测试组全部通过）
└── build/
    └── build_exe.py           #   PyInstaller打包脚本
```

## 系统架构

```
┌──────────────┐    IPC(ShM+Q)    ┌──────────────┐    IPC(Queue)    ┌──────────────┐
│ Process 1    │ ───────────────► │ Process 2    │ ──────────────► │ Process 3    │
│ LSL 数据采集 │                  │ DSP 算法控制 │                  │ UI 渲染主进程│
│              │                  │              │                  │              │
│ pylsl读取    │                  │ 预处理管线   │                  │ PyQt6        │
│ 模拟信号生成 │                  │ 环形缓冲区   │                  │ PyQtGraph    │
│ SharedMemory │                  │ 特征提取     │                  │ QThread接收  │
│ 写入         │                  │ 标定/拟合    │                  │ pyqtSignal   │
│              │                  │ 闭环控制     │                  │ 安全渲染     │
│              │                  │ TCP下发      │                  │              │
└──────────────┘                  └──────────────┘                  └──────────────┘
```

## 测试

```bash
python -m tests.test_core              # 基础模块（RingBuffer/IPC/Plugin）
python -m tests.test_acquisition_dsp   # 算法模块（预处理/特征/标定/控制器）
python -m tests.test_integration       # 集成测试（模拟完整闭环）
```

全部 11 个测试组通过。

## 文档

- [设计方案](docs/design_plan.md) — 架构设计、模块划分、数据流设计
- [技术实现方案](docs/technical_implementation.md) — 关键技术细节、算法原理、代码说明
- [使用说明](docs/user_manual.md) — 详细操作指南

## 许可证

MIT License
