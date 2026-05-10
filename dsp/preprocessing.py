
"""
模块 1-B：实时预处理管线。

严格按顺序执行的预处理步骤：
  1. 去直流 + 0.5 Hz 高通滤波（带状态 IIR SOS，消除 chunk 边缘阶跃伪影）
  2. 空间滤波（插件式：CAR / Laplacian / None）
  3. 极简伪迹抑制（电压绝对阈值 + Zero-order hold 平滑过渡）

核心设计：
  - 每个步骤维护内部状态 (zi)，实现跨 chunk 的无缝衔接
  - 空间滤波器通过 PluginRegistry 动态切换
  - 伪迹拒绝触发 ZOH：保持上一有效周期的特征值和控制量
"""

import numpy as np
from scipy.signal import butter, sosfilt
from typing import Optional, Dict, List, Tuple
import logging

from core.plugin_base import SpatialFilter, register_plugin, plugin_registry
from config import PreprocessConfig

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 1. 高通滤波器（带状态 IIR SOS）
# ═══════════════════════════════════════════════════════════════

class StatefulHighpassFilter:
    """
    带状态的高通 IIR 滤波器（SOS 形式）。

    使用 scipy.signal.sosfilt 的 zi 参数维护跨 chunk 滤波状态，
    消除 chunk 边界处的阶跃伪影和不连续。

    Examples
    --------
    >>> hp = StatefulHighpassFilter(cutoff=0.5, sample_rate=1000.0)
    >>> chunk1 = hp.apply(raw_chunk_1)  # chunk 间无伪影
    >>> chunk2 = hp.apply(raw_chunk_2)  # zi 自动延续
    """

    def __init__(self, cutoff: float, sample_rate: float, order: int = 4):
        self.cutoff = cutoff
        self.sample_rate = sample_rate
        self.order = order
        self._sos: Optional[np.ndarray] = None           # (n_sections, 6)
        self._zi: Optional[np.ndarray] = None             # (n_channels, n_sections, 2)
        self._n_channels: int = 0

    def _design_filter(self, n_channels: int) -> None:
        """设计 IIR 高通滤波器（SOS 形式，数值稳定性优于 ba 形式）。"""
        nyquist = self.sample_rate / 2.0
        normalized_cutoff = self.cutoff / nyquist
        if not (0 < normalized_cutoff < 1):
            raise ValueError(
                f"归一化截止频率无效: {normalized_cutoff:.4f}。"
                f"cutoff={self.cutoff} Hz, nyquist={nyquist} Hz"
            )
        self._sos = butter(
            self.order,
            normalized_cutoff,
            btype="high",
            analog=False,
            output="sos",
        )
        n_sections = self._sos.shape[0]
        self._zi = np.zeros((n_channels, n_sections, 2))
        self._n_channels = n_channels
        logger.info(
            f"高通滤波器: 截止={self.cutoff} Hz, 阶数={self.order}, "
            f"通道数={n_channels}, SOS段={n_sections}"
        )

    def reset(self) -> None:
        """重置所有通道的滤波器状态。"""
        if self._zi is not None:
            self._zi.fill(0.0)

    def apply(self, chunk: np.ndarray) -> np.ndarray:
        """
        对数据块应用高通滤波。

        Parameters
        ----------
        chunk : np.ndarray, shape (n_channels, n_samples)

        Returns
        -------
        filtered : np.ndarray, shape (n_channels, n_samples)
        """
        n_channels, n_samples = chunk.shape
        if self._sos is None or n_channels != self._n_channels:
            self._design_filter(n_channels)

        output = np.zeros_like(chunk)
        for ch in range(n_channels):
            output[ch], self._zi[ch] = sosfilt(
                self._sos, chunk[ch], zi=self._zi[ch]
            )
        return output


# ═══════════════════════════════════════════════════════════════
# 2. 空间滤波器（插件式）
# ═══════════════════════════════════════════════════════════════

@register_plugin("spatial_filter", "CAR")
class CARFilter(SpatialFilter):
    """
    公共平均参考 (Common Average Reference)。

    每个通道减去所有通道的瞬时均值，消除共模噪声。
    对全脑均匀分布的噪声抑制效果好，计算复杂度 O(n_channels × n_samples)。
    """

    def __init__(self, n_channels: int = 32, sample_rate: float = 1000.0, **kwargs):
        super().__init__(n_channels, sample_rate)

    def apply(self, data: np.ndarray) -> np.ndarray:
        global_mean = np.mean(data, axis=0, keepdims=True)  # (1, n_samples)
        return data - global_mean

    def reset(self):
        pass

    @property
    def name(self) -> str:
        return "CAR"


@register_plugin("spatial_filter", "Laplacian")
class LaplacianFilter(SpatialFilter):
    """
    Laplacian 空间滤波。

    每个电极信号减去其相邻电极的均值，增强局部神经活动。
    需要电极拓扑映射 (neighbors): Dict[electrode_index, List[neighbor_indices]]。

    若未提供映射，自动使用 4 邻域（前后各 ±1, ±2）。
    """

    def __init__(self, n_channels: int = 32, sample_rate: float = 1000.0,
                 neighbors: Optional[Dict[int, List[int]]] = None, **kwargs):
        super().__init__(n_channels, sample_rate)
        self._neighbors = neighbors or {}
        self._has_custom_neighbors = neighbors is not None

    def apply(self, data: np.ndarray) -> np.ndarray:
        n_channels, n_samples = data.shape
        output = np.zeros_like(data)

        for ch in range(n_channels):
            if ch in self._neighbors:
                nb_indices = self._neighbors[ch]
            elif not self._has_custom_neighbors:
                # 默认 4 邻域
                nb_indices = [ch - 2, ch - 1, ch + 1, ch + 2]
                nb_indices = [i for i in nb_indices if 0 <= i < n_channels]
            else:
                output[ch] = data[ch]
                continue

            if nb_indices:
                neighbor_mean = np.mean(data[nb_indices], axis=0)
                output[ch] = data[ch] - neighbor_mean
            else:
                output[ch] = data[ch]

        return output

    def reset(self):
        pass

    def update_neighbors(self, neighbors: Dict[int, List[int]]):
        """运行时更新电极拓扑映射。"""
        self._neighbors = neighbors
        self._has_custom_neighbors = True

    @property
    def name(self) -> str:
        return "Laplacian"


@register_plugin("spatial_filter", "None")
class NoSpatialFilter(SpatialFilter):
    """无空间滤波 —— 透传原始数据。"""

    def __init__(self, n_channels: int = 32, sample_rate: float = 1000.0, **kwargs):
        super().__init__(n_channels, sample_rate)

    def apply(self, data: np.ndarray) -> np.ndarray:
        return data

    def reset(self):
        pass

    @property
    def name(self) -> str:
        return "None"


# ═══════════════════════════════════════════════════════════════
# 3. 伪迹抑制（电压阈值 + Zero-order hold）
# ═══════════════════════════════════════════════════════════════

class ArtifactRejector:
    """
    基于电压绝对阈值的极简伪迹抑制。

    逻辑：
      若当前 chunk 内任一目标通道信号绝对值超过阈值（如 ±100 μV），
      判定为伪迹污染（眼电 / 肌电），丢弃该 chunk 的特征更新，
      算法控制量维持上一个有效周期的状态（Zero-order hold 平滑过渡）。

    优势：避免引入 ICA 等复杂算法导致的实时计算超时。
    """

    def __init__(self, threshold_uv: float = 100.0,
                 target_channels: Optional[List[int]] = None,
                 hold_duration: int = 3):
        """
        Parameters
        ----------
        threshold_uv : float
            电压绝对阈值 (μV)。
        target_channels : List[int] | None
            需要检查的目标通道索引。None = 检查全部通道。
        hold_duration : int
            ZOH 保持的最大周期数（超过后强制更新，防止长时间无输出）。
        """
        self.threshold_uv = threshold_uv
        self.target_channels = target_channels
        self.hold_duration = hold_duration

        # ——— ZOH 状态 ———
        self._last_valid_data: Optional[np.ndarray] = None
        self._last_valid_features: Optional[Dict[str, float]] = None
        self._consecutive_rejects: int = 0

    def check(self, data: np.ndarray) -> bool:
        """
        检查当前数据块是否包含伪迹。

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)

        Returns
        -------
        is_clean : bool
            True = 数据干净可用。
        """
        channels = (
            self.target_channels
            if self.target_channels is not None
            else list(range(data.shape[0]))
        )
        for ch in channels:
            if ch < data.shape[0]:
                if np.any(np.abs(data[ch]) > self.threshold_uv):
                    self._consecutive_rejects += 1
                    return False
        self._consecutive_rejects = 0
        return True

    def should_hold(self) -> bool:
        """
        返回是否应继续 ZOH（超过 hold_duration 则强制放行）。

        Returns
        -------
        hold : bool
            True = 应使用上一周期有效值。
        """
        if self._consecutive_rejects > 0 and self._consecutive_rejects <= self.hold_duration:
            return True
        return False

    def hold_data(self, data: np.ndarray) -> None:
        """保存当前有效数据（用于后续 ZOH）。"""
        self._last_valid_data = data.copy()

    def hold_features(self, features: Dict[str, float]) -> None:
        """保存当前有效特征。"""
        self._last_valid_features = features.copy() if features else None

    def get_last_valid_data(self) -> Optional[np.ndarray]:
        return self._last_valid_data

    def get_last_valid_features(self) -> Optional[Dict[str, float]]:
        return self._last_valid_features

    def reset(self) -> None:
        """重置伪迹拒绝器状态。"""
        self._consecutive_rejects = 0


# ═══════════════════════════════════════════════════════════════
# 预处理管线整合
# ═══════════════════════════════════════════════════════════════

class PreprocessingPipeline:
    """
    实时预处理管线 —— 按顺序串联所有预处理步骤。

    使用流程:
        pipeline = PreprocessingPipeline(config, sample_rate)
        while running:
            clean_data, is_clean = pipeline.process(raw_chunk)
            if not is_clean:
                continue  # ZOH: 使用上一周期特征和控制量

    管线顺序（不可变）:
        1. IIR 高通滤波 → 消除基线漂移
        2. 空间滤波 (CAR/Laplacian/None) → 提升信噪比
        3. 伪迹检测 → 标记污染，触发 ZOH
    """

    def __init__(self, config: PreprocessConfig, sample_rate: float = 1000.0,
                 n_channels: int = 32):
        self.config = config
        self.sample_rate = sample_rate
        self.n_channels = n_channels

        # 步骤 1: 带状态高通滤波
        self.highpass = StatefulHighpassFilter(
            cutoff=config.highpass_cutoff,
            sample_rate=sample_rate,
            order=config.iir_order,
        )

        # 步骤 2: 空间滤波器（通过注册表初始化）
        self._spatial_filter: Optional[SpatialFilter] = None
        self._spatial_filter_name: str = ""
        self._init_spatial_filter()

        # 步骤 3: 伪迹抑制
        self.artifact_rejector = ArtifactRejector(
            threshold_uv=config.artifact_threshold_uv,
            hold_duration=config.artifact_hold_duration,
        ) if config.artifact_rejection else None

    def _init_spatial_filter(self) -> None:
        """从配置初始化空间滤波器。"""
        filter_name = self.config.spatial_filter
        if not filter_name or filter_name == "None":
            self._spatial_filter = None
            self._spatial_filter_name = "None"
            return
        try:
            self._spatial_filter = plugin_registry.create(
                "spatial_filter", filter_name,
                n_channels=self.n_channels,
                sample_rate=self.sample_rate,
                neighbors=self.config.laplacian_neighbors,
            )
            self._spatial_filter_name = filter_name
        except KeyError:
            logger.warning(f"未找到空间滤波器 '{filter_name}'，使用 None。")
            self._spatial_filter = None
            self._spatial_filter_name = "None"

    def set_spatial_filter(self, filter_name: str, **kwargs) -> None:
        """
        运行时动态切换空间滤波器。

        Parameters
        ----------
        filter_name : str
            插件注册表中的滤波器名称 ("CAR", "Laplacian", "None")。
        **kwargs
            传递给滤波器构造函数的额外参数。
        """
        if not filter_name or filter_name == "None":
            self._spatial_filter = None
            self._spatial_filter_name = "None"
            logger.info("空间滤波器已关闭。")
            return
        try:
            self._spatial_filter = plugin_registry.create(
                "spatial_filter", filter_name,
                n_channels=self.n_channels,
                sample_rate=self.sample_rate,
                **kwargs,
            )
            self._spatial_filter_name = filter_name
            logger.info(f"空间滤波器已切换为: {filter_name}")
        except Exception as e:
            logger.error(f"切换空间滤波器失败: {e}")

    def set_artifact_threshold(self, threshold_uv: float) -> None:
        """运行时调整伪迹阈值。"""
        self.config.artifact_threshold_uv = threshold_uv
        if self.artifact_rejector is not None:
            self.artifact_rejector.threshold_uv = threshold_uv

    def process(self, chunk: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        对单个 EEG 数据块执行完整预处理管线。

        Parameters
        ----------
        chunk : np.ndarray, shape (n_channels, n_samples)
            原始 EEG 数据块。

        Returns
        -------
        processed : np.ndarray, shape (n_channels, n_samples)
            预处理后的 EEG 数据。
        is_clean : bool
            True = 数据无伪迹污染，可放心用于特征计算。
            False = 检测到伪迹，应使用 ZOH。
        """
        # ——— 步骤 1: IIR 高通滤波 ———
        data = self.highpass.apply(chunk)

        # ——— 步骤 2: 空间滤波 ———
        if self._spatial_filter is not None:
            data = self._spatial_filter.apply(data)

        # ——— 步骤 3: 伪迹检测 ———
        is_clean = True
        if self.artifact_rejector is not None:
            is_clean = self.artifact_rejector.check(data)
            if is_clean:
                self.artifact_rejector.hold_data(data)
            # 若 should_hold() 为 True，则上层应使用 ZOH

        return data, is_clean

    def reset(self) -> None:
        """重置管线所有内部状态（滤波器状态、伪迹拒绝器）。"""
        self.highpass.reset()
        if self._spatial_filter is not None:
            self._spatial_filter.reset()
        if self.artifact_rejector is not None:
            self.artifact_rejector.reset()

    @property
    def spatial_filter_name(self) -> str:
        return self._spatial_filter_name
