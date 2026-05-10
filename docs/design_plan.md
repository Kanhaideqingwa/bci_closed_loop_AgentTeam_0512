# BCI 实时闭环控制系统 — 设计方案

## 1. 项目背景与目标

### 1.1 应用场景

本系统是一个闭环脑机接口（Closed-loop BCI）游戏调控实验平台。核心目标是：

1. **检测**受试者在游戏过程中的实时脑状态指标（专注度、脑负荷、放松度、疲劳度等）
2. **拟合**不同游戏参数（难度）下的脑状态模型曲线
3. **确定**最优脑状态区间（Target State）
4. **闭环调控**：通过PID/模糊/贝叶斯等算法，将实际脑状态与最优状态的误差转换为游戏参数调节量，通过TCP实时下发

### 1.2 硬件环境

- **放大器**：actiCHamp-Plus (Brain Products)
- **电极**：32导联EEG帽
- **数据传输**：LSL (Lab Streaming Layer) 协议
- **运行环境**：Windows 10/11 或 Linux (含WSL2)，Python 3.10+

## 2. 系统总体架构

### 2.1 三进程架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        System Architecture                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐     IPC(SharedMemory+Queue)                 │
│  │ Process 1:      │ ──────────────────────►                     │
│  │ LSL 数据采集    │                                            │
│  │                 │     ┌──────────────────────┐               │
│  │ pylsl 接收chunk │     │ Process 2:           │               │
│  │ 50ms批次        │     │ DSP 算法与控制       │               │
│  │ 模拟信号发生器  │     │                      │               │
│  └─────────────────┘     │ RingBuffer → HP →    │  IPC(Queue)   │
│                          │ Spatial → Artifact   │ ────────────► │
│                          │ → Feature → Fit      │               │
│                          │ → Controller → TCP   │  ┌──────────────────┐
│                          └──────────────────────┘  │ Process 3:       │
│                                                    │ UI 渲染主进程    │
│                          TCP(控制量下发)            │                  │
│                          ────────────────────────► │ QThread 接收     │
│                          游戏引擎/外部系统         │ pyqtSignal 转发  │
│                                                    │ PyQtGraph 渲染   │
│                                                    └──────────────────┘
└─────────────────────────────────────────────────┘
```

**进程隔离原则**：
- 每个进程独立运行，通过 `multiprocessing.Queue` + `shared_memory` 通信
- 高频EEG数据走SharedMemory（避免pickle序列化瓶颈）
- 低频控制/状态消息走Queue
- 任何进程崩溃不影响其他进程

### 2.2 数据流设计

```
LSL流 ──► [chunk采集] ──ShM──► [预处理] ──► [RingBuffer]
                                                  │
                                                  ▼
                           ┌──── [特征提取(并行)] ◄── 滑动窗口数据
                           │         │
                           │         ├── Welch PSD → 频带能量
                           │         └── Hilbert → 瞬时能量
                           │                    │
                           ▼                    ▼
                      [标定状态机]         [脑状态特征值]
                           │                    │
                           ▼                    ▼
                      [曲线拟合]           [闭环控制器]
                      [最优状态]               │
                           │              error = target - actual
                           ▼                    │
                      [Target State] ◄─────────┘
                           │
                           ▼
                      [在线学习 EMA] ──► 周期性重拟合
```

### 2.3 插件架构

```
                    ┌─────────────────────┐
                    │   PluginRegistry    │  (全局单例)
                    │                     │
                    │  spatial_filter ────┼── CAR, Laplacian, None
                    │  feature_extractor ─┼── Welch_PSD, Hilbert
                    │  fitting_model ─────┼── skew_normal, sigmoid,
                    │                     │   exponential, gaussian,
                    │                     │   linear
                    │  controller ────────┼── PID, DiscretePID,
                    │                     │   Fuzzy, Bayesian
                    └─────────────────────┘
```

每个插件类型有统一抽象基类（ABC），通过 `@register_plugin` 装饰器自动注册。UI通过下拉框动态切换，DSP进程接收指令后热替换。

## 3. 模块详细设计

### 3.1 数据采集模块 (acquisition/)

**LSLReceiver**：
- 通过 `pylsl.resolve_streams()` 搜索LSL流，支持子串模糊匹配
- 使用 `StreamInlet.pull_chunk()` 按批次拉取数据（~50ms/批）
- 断流自动重连（间隔可配置）
- 解析LSL XML描述获取通道标签

**SimulatedLSLReceiver**：
- 生成模拟EEG信号（α 10Hz + β 20Hz + θ 6Hz + 粉红噪声）
- 通道间具有空间分布差异（模拟前额叶/枕叶差异）
- 用于无硬件环境下的系统调试

### 3.2 预处理管线 (dsp/preprocessing.py)

处理顺序（不可变）：

```
原始EEG chunk (n_channels, n_samples)
    │
    ▼
[1. IIR高通滤波 (0.5Hz)]
    - scipy.signal.sosfilt + zi状态传递
    - 消除基线漂移和chunk边缘阶跃伪影
    │
    ▼
[2. 空间滤波 (插件式)]
    - CAR: 减去全通道均值
    - Laplacian: 减去相邻电极均值
    - None: 透传
    │
    ▼
[3. 伪迹抑制 (阈值+ZOH)]
    - |signal| > ±100μV → 判定为伪迹
    - Zero-order hold: 保持上一有效周期特征
    - hold_duration 超时后强制放行
    │
    ▼
干净EEG → RingBuffer
```

### 3.3 特征提取引擎 (dsp/feature_extractor.py)

**WelchPSDExtractor**（关卡式游戏）：
- 对长周期缓存数据进行Welch PSD估计
- 提取5频带（δ/θ/α/β/γ）绝对/相对能量
- 复合指标：专注度(β/(θ+α))、脑负荷(θ/α)、放松度(α/β)、疲劳度((θ+δ)/(α+β))

**HilbertExtractor**（动态连续游戏）：
- 带通分频 → Hilbert变换 → 解析信号包络
- 更高的时间分辨率，适合实时连续反馈
- 滑窗重叠策略避免chunk边缘Gibbs效应

**FeatureExtractionScheduler**：
- `ThreadPoolExecutor` 并行调度多个特征提取器
- UI可通过复选框动态注册/注销计算任务

### 3.4 标定与拟合 (dsp/calibration.py)

**标定范式**：

```
静息态(5分钟) → [Lv1(2min任务+1min休息)] → ... → [LvN(2min任务)]
采集 N+1 个散点 (X=难度, Y=特征均值)
```

**5种拟合模型**：

| 模型 | 公式 | 适用场景 | 最优状态定义 |
|------|------|---------|-------------|
| SkewNormal | `A×skewnorm.pdf(x,a,loc,scale)+offset` | 脑负荷非对称曲线 | 峰值偏移 |
| Sigmoid | `A/(1+exp(-k(x-x0)))+offset` | 注意力-难度S型 | 拐点处y值 |
| Exponential | `A×exp(-λx)+offset` | 疲劳衰减曲线 | 初始值 |
| Gaussian | `A×exp(-(x-μ)²/2σ²)+offset` | 局部最优工作点 | 峰值处y值 |
| Linear | `ax+b` | 简单线性关系 | 中点预测 |

鲁棒性保障：
- `scipy.optimize.curve_fit` + 合理参数边界
- 异常捕获 → 回退默认参数
- R²评估拟合优度

### 3.5 最优状态与在线学习 (dsp/optimizer.py)

**基线映射**：
- 标定完成后 → `set_baseline()` → 计算初始Target State

**在线学习**：
- 持续收集 (难度, 脑状态) 样本
- EMA平滑：`y_ema = α×y_new + (1-α)×y_ema`
- 滑动窗口缓存最新N个样本
- 每2分钟触发背景重拟合 → 动态更新Target State
- 追踪Target State漂移历史

### 3.6 闭环控制器 (dsp/controller.py)

| 控制器 | 原理 | 适用场景 |
|--------|------|---------|
| **PID** | u=Kp×e+Ki×∫e+Kd×de/dt | 通用连续调控 |
| **DiscretePID** | PID输出量化为离散等级 | 关卡式游戏 |
| **Fuzzy** | Mamdani推理+重心法去模糊化 | 模拟专家介入 |
| **Bayesian** | GP代理模型+UCB采集函数 | 长周期回合制 |

PID特性：
- 增量式/位置式双模式
- Anti-windup积分限幅
- 输出死区（|error|<deadband时不输出）
- 运行时Kp/Ki/Kd可调

### 3.7 UI可视化 (ui/)

**上半部分 Monitor（4个PyQtGraph图表）**：

1. **EEG瀑布流**：多通道波形，纵向偏移展开，环形缓冲+自动降采样
2. **脑状态曲线**：实时特征值波动 + 期望脑状态水平参考线（InfiniteLine）
3. **拟合曲线图**：标定散点 + 拟合曲线 + 最优状态竖线 + R²标注
4. **控制状态图**：TCP控制输出时序曲线

**下半部分 Control Panel（5个功能区）**：
1. 插件调度（4个下拉框）
2. 脑指标勾选（专注度/脑负荷/放松度/疲劳度）
3. PID参数调优（伪迹阈值 + Kp/Ki/Kd滑块）
4. 标定模式（难度等级/模型/范围/启停）
5. 闭环调控（启停按钮，红/绿状态）

## 4. 关键设计决策

### 4.1 为什么用SharedMemory而不是Queue传EEG数据？

- EEG chunk典型大小：32ch × 50samples × 8bytes = 12.8KB
- `multiprocessing.Queue` 使用pickle序列化，高频传输时成为瓶颈
- `shared_memory` 零拷贝，发送方写、接收方读，无序列化开销
- 但需手动管理生命周期（`_shm_pool` 持有引用）

### 4.2 为什么预处理滤波器要维护zi状态？

- IIR滤波器的输出依赖于历史输入
- 若不传递zi，每个chunk独立滤波，chunk边界产生阶跃伪影
- 维护zi实现跨chunk的无缝衔接

### 4.3 为什么伪迹拒绝用ZOH而不是ICA？

- ICA计算复杂度高（O(n³)），实时系统中会导致计算超时
- ZOH简单高效，满足实时性要求
- 设定hold_duration上限防止长时间无输出

## 5. 性能指标

| 指标 | 目标 | 实际 |
|------|------|------|
| 数据采集延迟 | < 50ms | ~50ms（chunk批次） |
| 预处理延迟 | < 5ms | ~2ms（32ch×50samples） |
| 特征提取延迟 | < 20ms | ~15ms（Welch PSD并行） |
| 控制频率 | 10Hz | 10Hz |
| UI刷新率 | 20fps | 20fps（降采样） |
| 环形缓冲区容量 | 10s | 10000 样本 |
