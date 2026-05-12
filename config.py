"""
全局配置参数 —— 集中管理所有可调参数，方便统一修改与序列化。

所有配置项通过 dataclass 组织，支持：
  - 类型安全与 IDE 自动补全
  - 嵌套配置聚合为 SystemConfig 顶层单例
  - 通过 global_config 全局访问
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ═══════════════════════════════════════════════════════════════
# 各子系统配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class LSLConfig:
    """LSL 数据流接收配置"""
    stream_name: str = "actiCHamp 5002 25040553"         # 目标 LSL 流名称（支持子串模糊匹配）
    stream_type: str = "EEG"                    # 流类型
    buffer_duration_s: float = 10.0             # 环形缓冲区长度（秒）
    chunk_timeout_s: float = 0.1                # 拉取 chunk 的超时 (s)
    max_chunk_size: int = 512                   # 单批最大采样点数
    reconnect_interval_s: float = 2.0           # 断流后重连间隔 (s)
    channel_count: int = 32                     # 预期通道数
    sample_rate: float = 500.0                 # 预期采样率 (Hz)
    # 跨网段 / 虚拟网卡鲁棒性
    network_interface: str = ""                 # 指定网络接口（空=自动）
    resolve_timeout_s: float = 5.0              # 流解析超时
    protocol: str = "tcp"                       # LSL 传输协议 (tcp / udp)


@dataclass
class PreprocessConfig:
    """预处理管线配置"""
    # —— IIR 高通滤波 ——
    highpass_cutoff: float = 0.5                # 高通滤波器截止频率 (Hz)
    iir_order: int = 4                          # IIR 滤波器阶数

    # —— 空间滤波 ——
    spatial_filter: str = "CAR"                 # 默认空间滤波器 ("CAR", "Laplacian", "None")
    laplacian_neighbors: Dict[int, List[int]] = field(default_factory=dict)  # 电极拓扑映射

    # —— 伪迹拒绝 ——
    artifact_threshold_uv: float = 100.0        # 伪迹电压阈值 (μV)
    artifact_rejection: bool = True             # 是否启用伪迹拒绝
    artifact_hold_duration: int = 3             # 伪迹后的保持周期数（Zero-order hold）


@dataclass
class FeatureConfig:
    """特征提取配置"""
    # —— Welch PSD 参数 ——
    welch_nperseg: int = 1024                   # Welch 分段长度
    welch_noverlap: int = 512                   # Welch 重叠点数

    # —— 频带定义 (Hz) ——
    freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45),
        "total": (1, 40),
    })

    # —— Hilbert 滑窗参数 ——
    hilbert_window_s: float = 2.0               # Hilbert 滑窗长度 (秒)
    hilbert_overlap_s: float = 0.5              # Hilbert 滑窗重叠 (秒)
    hilbert_freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "total": (1, 40),
    })

    # —— 并行调度 ——
    max_workers: int = 4                        # 特征提取线程池大小

    # —— UI 可选特征 ——
    enabled_features: List[str] = field(default_factory=lambda: [
        "专注度", "脑负荷", "放松度", "疲劳度"
    ])


@dataclass
class CalibrationConfig:
    """标定实验配置"""
    # —— 范式流程 ——
    rest_duration_s: float = 300.0              # 静息态时长（默认 5 分钟）
    task_levels: int = 6                        # 难度等级数量
    task_duration_s: float = 120.0              # 每个任务时长（默认 2 分钟）
    rest_between_s: float = 60.0                # 任务间休息（默认 1 分钟）
    difficulty_range: Tuple[float, float] = (1.0, 100.0)  # 难度范围

    # —— 拟合模型 ——
    model_type: str = "skew_normal"             # 默认拟合模型

    # —— 在线学习 ——
    enable_online_learning: bool = True         # 是否启用在线学习


@dataclass
class OnlineLearningConfig:
    """在线学习配置（独立 dataclass，供 OptimalStateManager 使用）"""
    window_size: int = 120                      # 滑动窗口样本数
    ema_alpha: float = 0.05                     # EMA 平滑系数
    refit_interval_s: float = 120.0             # 重拟合间隔（默认 2 分钟）
    enable_online_learning: bool = True         # 是否启用在线学习


@dataclass
class ControllerConfig:
    """闭环控制器配置"""
    control_rate_hz: float = 10.0               # 控制频率 (Hz)

    # —— TCP 输出 ——
    tcp_host: str = "127.0.0.1"                 # TCP 目标地址
    tcp_port: int = 12345                       # TCP 目标端口
    tcp_reconnect: bool = True                  # TCP 断连自动重试

    # —— PID 参数 ——
    pid_kp: float = 0.5
    pid_ki: float = 0.05
    pid_kd: float = 0.1
    pid_anti_windup: float = 5.0                # 积分限幅
    pid_deadband: float = 0.01                  # 输出死区
    pid_incremental: bool = True                # True=增量式, False=位置式

    # —— 离散 PID ——
    discrete_pid_levels: int = 10               # 离散化等级数

    # —— 模糊控制器 ——
    fuzzy_error_range: Tuple[float, float] = (-1.0, 1.0)      # 误差归一化范围
    fuzzy_output_range: Tuple[float, float] = (-10.0, 10.0)   # 输出范围
    fuzzy_n_membership: int = 7                 # 隶属度函数数量 (NB,NM,NS,ZO,PS,PM,PB)

    # —— 贝叶斯优化 ——
    bayesian_n_iter: int = 20                   # 每轮优化迭代次数
    bayesian_kappa: float = 2.576               # UCB 探索参数
    bayesian_n_init: int = 5                    # 初始随机采样点数


@dataclass
class UIConfig:
    """UI 可视化配置"""
    # —— 渲染 ——
    plot_update_interval_ms: int = 50           # 绘图刷新间隔 (ms)
    waveform_display_s: float = 10.0             # 波形图显示时长 (秒)
    enable_antialiasing: bool = False           # 抗锯齿（高频渲染建议关闭）
    enable_downsampling: bool = True            # 启用 PyQtGraph 降采样
    downsampling_method: str = "peak"           # 降采样方法 (peak / mean / subpixel)

    # —— 布局 ——
    channel_display_count: int = 32             # 瀑布图显示通道数
    channel_offset_uv: float = 800.0             # 通道纵向偏移量 (μV)

    # —— 样式 ——
    bg_color: str = "#1a1a2e"                   # 背景色
    grid_color: str = "#2a2a3e"                 # 网格色
    signal_color: str = "#00ff88"               # 信号线色
    target_line_color: str = "#ff6b6b"          # 目标参考线色


@dataclass
class SystemConfig:
    """系统顶层配置聚合 —— 全局单例配置入口"""
    lsl: LSLConfig = field(default_factory=LSLConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    online_learning: OnlineLearningConfig = field(default_factory=OnlineLearningConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    # —— 全局 EEG 缩放因子（actiChamp 以 μV 输出时为 1.0） ——
    eeg_scale_factor: float = 1.0

    # —— 调试 / 模拟 ——
    simulation_mode: bool = False               # True=使用模拟数据调试，无需真实放大器
    log_level: str = "INFO"                     # 日志级别


# ═══════════════════════════════════════════════════════════════
# 全局配置单例
# ═══════════════════════════════════════════════════════════════

global_config = SystemConfig()


def reset_config():
    """重置全局配置为默认值。"""
    global global_config
    global_config = SystemConfig()
