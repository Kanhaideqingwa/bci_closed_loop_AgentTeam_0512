# BCI 实时闭环控制系统 — 技术实现方案

## 1. 技术栈

| 类别 | 技术选型 | 版本 | 用途 |
|------|---------|------|------|
| 语言 | Python | 3.10+ | 主语言 |
| 科学计算 | NumPy, SciPy | 1.24+, 1.10+ | 矩阵运算、信号处理、优化拟合 |
| 机器学习 | scikit-learn | 1.3+ | 可选：GP实现辅助 |
| 数据流 | pylsl | 1.16+ | LSL协议接收EEG数据 |
| UI框架 | PyQt6 | 6.5+ | 桌面应用主框架 |
| 图表 | PyQtGraph | 0.13+ | 高频实时波形渲染 |
| 打包 | PyInstaller | 6.0+ | 单文件exe分发 |

## 2. 进程间通信实现

### 2.1 IPCMessageBus设计

```python
class IPCMessageBus:
    def __init__(self, max_queue_size=256):
        self.eeg_queue: Queue       # LSL → DSP (共享内存路径)
        self.eeg_vis_queue: Queue   # DSP → UI (预处理后EEG)
        self.feature_queue: Queue   # DSP → UI (特征结果)
        self.fit_queue: Queue       # DSP → UI (拟合结果)
        self.control_queue: Queue   # DSP → UI (控制输出)
        self.command_queue: Queue   # UI → DSP (控制指令)
        self.status_queue: Queue    # 双向 (状态更新)
        self._shm_pool: dict        # 共享内存对象持有池
```

### 2.2 共享内存数据路径

```
发送方 (LSL进程):
  1. create_eeg_shm(chunk) → (shm_name, shm_object)
  2. 将 shm_object 存入 IPCMessageBus._shm_pool
  3. 发送 Message(metadata={shm_name, shape, dtype}) 到 eeg_queue

接收方 (DSP进程):
  1. 从 eeg_queue 接收 Message
  2. open_eeg_shm(shm_name, shape) → np.ndarray (数据副本)
  3. release_shm(shm_name) → close() + unlink()
```

### 2.3 消息类型体系

```python
@dataclass
class Message:           # 通用容器 {msg_type, timestamp, payload, metadata}
@dataclass
class EEGChunk:          # {n_channels, n_samples, sample_rate, shm_name, ...}
@dataclass
class FeatureResult:     # {features: Dict, raw_metrics: Dict}
@dataclass
class CalibrationPoint:  # {difficulty, feature_mean, level}
@dataclass
class FitResult:         # {model_name, params, r_squared, x_curve, y_curve, optimal_state}
@dataclass
class ControlOutput:     # {control_value, error, target_state, actual_state, pid_components}
@dataclass
class UICommand:         # {command, params}
@dataclass
class StatusUpdate:      # {component, status, message, progress}
```

## 3. 关键技术实现

### 3.1 带状态IIR高通滤波

**问题**：IIR滤波器对每个chunk独立滤波时，chunk边界处的初始条件为零，导致信号不连续（阶跃伪影）。

**解决方案**：使用 `scipy.signal.sosfilt` 的 `zi` 参数。

```python
class StatefulHighpassFilter:
    def __init__(self, cutoff, sample_rate, order=4):
        self._sos = butter(order, cutoff/nyquist, 'high', output='sos')
        self._zi = np.zeros((n_channels, n_sections, 2))

    def apply(self, chunk):
        output = np.zeros_like(chunk)
        for ch in range(n_channels):
            output[ch], self._zi[ch] = sosfilt(self._sos, chunk[ch], zi=self._zi[ch])
        return output
```

**效果**：
- 单chunk：DC衰减99%+
- 多chunk连续：DC衰减99.6%（zi传递无伪影）

### 3.2 环形缓冲区实现

```python
class RingBuffer:
    def __init__(self, maxlen, n_channels):
        self._buffer = deque(maxlen=maxlen)   # 自动淘汰旧数据
        self._lock = threading.Lock()          # 线程安全

    def extend(self, chunk):
        # 自动适配 (n_channels, n_samples) ↔ (n_samples, n_channels)
        with self._lock:
            for row in chunk_t:
                self._buffer.append(row.copy())

    def get_data(self):
        with self._lock:
            return np.array(self._buffer, dtype=np.float64)
```

**设计要点**：
- `deque(maxlen=N)` 实现O(1)追加和自动滑动淘汰
- `threading.Lock` 保护多线程并发访问
- 形状自动推断：匹配 `n_channels` 维度

### 3.3 Welch PSD特征提取

```python
def compute(self, data_buffer):
    # data_buffer: (n_samples, n_channels)
    for ch in range(n_channels):
        freqs, psd = welch(data_buffer[:, ch], fs=sample_rate,
                           nperseg=1024, noverlap=512)
        for band_name, (f_low, f_high) in freq_bands.items():
            mask = (freqs >= f_low) & (freqs <= f_high)
            band_power = np.trapezoid(psd[mask], freqs[mask])

    # 复合指标
    features["专注度"] = beta_rel / (theta_rel + alpha_rel)
    features["脑负荷"] = theta_rel / alpha_rel
    features["放松度"] = alpha_rel / beta_rel
    features["疲劳度"] = (theta_rel + delta_rel) / (alpha_rel + beta_rel)
```

### 3.4 Hilbert瞬时能量

```python
def compute(self, data_buffer):
    representative = np.mean(data_buffer, axis=1)  # 全通道均值

    for band_name, bp_filter in bandpass_filters.items():
        filtered = bp_filter.apply(representative)   # 带通分频(维持zi)
        analytic = hilbert(filtered)                  # Hilbert变换
        envelope = np.abs(analytic)                   # 瞬时包络
        envelope = uniform_filter1d(envelope, size=50) # 平滑

        # 取最近250ms包络均值
        band_power = np.mean(envelope[-recent_len:])
```

### 3.5 曲线拟合鲁棒性

```python
def fit(self, x, y):
    # 1. 根据数据范围设定合理参数边界
    bounds = (
        [0.0, -10.0, x_min - margin, scale_min, y_min - margin],
        [y_range*5, 10.0, x_max + margin, scale_max, y_max + margin],
    )
    # 2. 基于数据统计的合理初始值
    p0 = [y_range*0.8, 0.0, np.median(x), x_range*0.15, np.min(y)]

    try:
        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=10000)
    except (RuntimeError, ValueError):
        return _empty_result(x, y)  # 回退默认值

    # 3. 评估拟合质量
    r2 = _compute_r_squared(y, y_pred)
```

### 3.6 PID控制器（增量式）

```python
def _step_incremental(self, error, dt):
    # P项: Kp × (e(t) - e(t-1))
    p_term = self.kp * (error - self._prev_error)

    # I项: Ki × e(t) × dt
    self._integral += error * dt
    self._integral = clip(self._integral, -anti_windup, anti_windup)
    i_term = self.ki * error * dt

    # D项: Kd × (e(t) - 2×e(t-1) + e(t-2)) / dt
    d_term = self.kd * (error - 2*self._prev_error + self._prev2_error) / dt

    delta_u = p_term + i_term + d_term
    self._last_output += delta_u
    return delta_u
```

### 3.7 模糊控制器

```
输入: 误差 e (精确值)
  │
  ▼ 模糊化 (三角形隶属度)
  {NB:0.0, NM:0.0, NS:0.2, ZO:0.8, PS:0.0, PM:0.0, PB:0.0}
  │
  ▼ 规则推理 (Mamdani最小法)
  NS(0.2)→PS, ZO(0.8)→ZO  →  {PS:0.2, ZO:0.8}
  │
  ▼ 去模糊化 (重心法)
  u = Σ(μ_i × c_i) / Σ(μ_i)
  │
  ▼ 输出: 控制量 u (精确值)
```

### 3.8 贝叶斯优化器

```python
def step(self, error, dt):
    # 1. 更新目标函数值 y = |error|
    self._y[-1] = abs(error)

    # 2. GP代理模型预测
    x_train = np.array(self._X).reshape(-1, 1)
    mu, sigma = self._gp_predict(x_train, y_train, x_candidates)

    # 3. UCB采集函数 (平衡探索与利用)
    ucb = mu + self.kappa * sigma

    # 4. 选择最大化UCB的点
    new_x = x_candidates[np.argmax(ucb)]
    return new_x
```

### 3.9 UI线程安全

```
┌─────────────────────────────┐
│ DataReceiverWorker (QThread) │  ← 后台线程
│ 轮询 IPC Queue              │
│ 收到数据 → emit signal      │
└──────────┬──────────────────┘
           │ pyqtSignal (线程安全)
           ▼
┌─────────────────────────────┐
│ MainWindow (主线程)          │  ← UI线程
│ 槽函数接收信号              │
│ 更新 PyQtGraph PlotItem     │
└─────────────────────────────┘

严禁在子线程直接操作UI组件！
```

## 4. 线程与进程模型

```
主进程 (main.py)
├── LSL采集进程 (Process)        → lsl_acquisition_process()
│   └── 持续拉取EEG chunk → SharedMemory
├── DSP算法进程 (Process)        → dsp_algorithm_process()
│   ├── 主循环 (50Hz+)
│   ├── 特征提取线程池 (ThreadPoolExecutor, 2-4 workers)
│   └── 控制循环 (10Hz)
└── UI主线程 (当前进程)
    ├── QThread (DataReceiverWorker)
    │   └── 轮询 Queue → emit signal
    └── 主事件循环 (QApplication.exec)
```

## 5. 性能优化策略

| 优化点 | 策略 | 效果 |
|--------|------|------|
| EEG传输 | SharedMemory替代Queue pickle | 消除序列化瓶颈 |
| 波形渲染 | PyQtGraph自动降采样 | 20fps稳定 |
| 特征提取 | ThreadPoolExecutor并行 | 多指标同时计算 |
| 环形缓冲 | deque(maxlen) + np预分配 | O(1)追加 |
| 预处理 | SOS形式滤波器 | 数值稳定性 |
| UI响应 | QThread + pyqtSignal | 永不卡顿 |
| 内存管理 | 环形缓冲固定容量 + ShM即时释放 | 无内存泄漏 |

## 6. 配置体系

```
SystemConfig (顶层聚合)
├── LSLConfig           # 流名称、采样率、通道数、重连间隔
├── PreprocessConfig    # 高通截止、空间滤波类型、伪迹阈值
├── FeatureConfig       # Welch参数、频带定义、Hilbert滑窗
├── CalibrationConfig   # 静息时长、难度等级、拟合模型
├── OnlineLearningConfig # 窗口大小、EMA系数、重拟合间隔
├── ControllerConfig    # 控制频率、TCP地址、PID参数、模糊/贝叶斯配置
└── UIConfig            # 刷新率、显示时长、通道偏移、颜色方案
```
