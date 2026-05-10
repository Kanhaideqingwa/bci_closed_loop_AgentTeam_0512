
"""
模块 2：脑状态特征提取引擎（插件式）。

包含：
  - FeatureExtractor 基类（core.plugin_base）
  - WelchPSDExtractor : Welch 方法 PSD 频带能量提取（关卡式游戏）
  - HilbertExtractor : Hilbert 变换瞬时相对能量提取（动态连续游戏）
  - 复合指标计算（专注度、脑负荷、放松度、疲劳度）
  - FeatureExtractionScheduler : ThreadPoolExecutor 并行调度器

设计要点：
  - 每个提取器独立注册到 PluginRegistry，UI 可动态勾选
  - 提取器内部使用带状态滤波器，消除 chunk 边缘 Gibbs 效应
  - 并行调度器在 DSP 进程内多线程执行，不阻塞 UI
"""

import numpy as np
from scipy.signal import welch, hilbert, butter, sosfilt
from scipy.ndimage import uniform_filter1d
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any
import logging
import threading

from core.plugin_base import FeatureExtractor, register_plugin
from config import FeatureConfig

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 带状态带通滤波器（Hilbert 管线用）
# ═══════════════════════════════════════════════════════════════

class StatefulBandpassFilter:
    """
    带状态的带通 IIR 滤波器（SOS 形式）。

    用于 Hilbert 变换前的频带分离，维护跨 chunk 的 zi 状态，
    避免在 chunk 边界产生 Gibbs 振荡。
    """

    def __init__(self, lowcut: float, highcut: float, sample_rate: float,
                 order: int = 4):
        self.lowcut = lowcut
        self.highcut = highcut
        self.sample_rate = sample_rate
        self.order = order
        self._sos: Optional[np.ndarray] = None  # (n_sections, 6)
        self._zi: Optional[np.ndarray] = None   # (n_sections, 2)
        self._design()

    def _design(self) -> None:
        nyquist = self.sample_rate / 2.0
        low = max(self.lowcut / nyquist, 0.001)
        high = min(self.highcut / nyquist, 0.999)
        self._sos = butter(self.order, [low, high], btype="band", output="sos")
        n_sections = self._sos.shape[0]
        self._zi = np.zeros((n_sections, 2))

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """对 1D 信号应用带通滤波，自动维护 zi 状态。"""
        filtered, self._zi = sosfilt(self._sos, signal, zi=self._zi)
        return filtered

    def reset(self) -> None:
        """重置滤波器状态。"""
        if self._zi is not None:
            self._zi.fill(0.0)


# ═══════════════════════════════════════════════════════════════
# 特征提取器实现
# ═══════════════════════════════════════════════════════════════

@register_plugin("feature_extractor", "Welch_PSD")
class WelchPSDExtractor(FeatureExtractor):
    """
    基于 Welch 方法的功率谱密度估计 —— 适合关卡式游戏。

    对长周期缓存数据进行 PSD 估计，提取各频带的绝对/相对能量。
    计算多个复合指标：专注度、脑负荷等。
    """

    def __init__(self, sample_rate: float = 1000.0,
                 freq_bands: Optional[Dict[str, Tuple[float, float]]] = None,
                 nperseg: int = 1024, noverlap: int = 512, **kwargs):
        super().__init__(sample_rate, **kwargs)
        self.freq_bands = freq_bands or {
            "delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
            "beta": (13, 30), "gamma": (30, 45), "total": (1, 40),
        }
        self.nperseg = nperseg
        self.noverlap = noverlap

    @property
    def name(self) -> str:
        return "Welch_PSD"

    @property
    def feature_names(self) -> List[str]:
        return ["专注度", "脑负荷", "放松度", "疲劳度"]

    def compute(self, data_buffer: np.ndarray) -> Dict[str, float]:
        """
        从数据缓冲区计算频带能量特征。

        Parameters
        ----------
        data_buffer : np.ndarray, shape (n_samples, n_channels)

        Returns
        -------
        features : Dict[str, float]
            各频带绝对/相对能量 + 复合指标。
        """
        n_samples, n_channels = data_buffer.shape

        if n_samples < self.nperseg:
            logger.debug(
                f"数据长度 ({n_samples}) 不足 Welch nperseg ({self.nperseg})，跳过计算"
            )
            return {}

        effective_nperseg = min(self.nperseg, n_samples)
        effective_noverlap = min(self.noverlap, effective_nperseg // 2)

        features = {}

        # 跨通道累积频带能量
        channel_band_powers: Dict[str, List[float]] = {
            band: [] for band in self.freq_bands
        }
        channel_total_powers: List[float] = []

        for ch in range(n_channels):
            signal = data_buffer[:, ch]
            freqs, psd = welch(
                signal, fs=self.sample_rate,
                nperseg=effective_nperseg,
                noverlap=effective_noverlap,
            )

            for band_name, (f_low, f_high) in self.freq_bands.items():
                mask = (freqs >= f_low) & (freqs <= f_high)
                if mask.any():
                    band_power = np.trapezoid(psd[mask], freqs[mask])
                    channel_band_powers[band_name].append(band_power)

            total_mask = (freqs >= 1) & (freqs <= 40)
            if total_mask.any():
                channel_total_powers.append(
                    np.trapezoid(psd[total_mask], freqs[total_mask])
                )

        # 跨通道均值
        for band_name, powers in channel_band_powers.items():
            if powers:
                features[f"{band_name}_abs"] = float(np.mean(powers))

        if channel_total_powers:
            mean_total = float(np.mean(channel_total_powers))
            features["total_power"] = max(mean_total, 1e-12)

            # 相对能量
            for band_name in self.freq_bands:
                abs_key = f"{band_name}_abs"
                if abs_key in features:
                    features[f"{band_name}_rel"] = (
                        features[abs_key] / features["total_power"]
                    )

        # ——— 复合脑状态指标 ———
        alpha_rel = features.get("alpha_rel", 0.0)
        beta_rel = features.get("beta_rel", 0.0)
        theta_rel = features.get("theta_rel", 0.0)
        delta_rel = features.get("delta_rel", 0.0)
        gamma_rel = features.get("gamma_rel", 0.0)

        eps = 1e-9

        # 专注度 (Attention): β / (θ + α)
        features["专注度"] = float(beta_rel / max(theta_rel + alpha_rel, eps))
        # 脑负荷 (Cognitive Load): θ / α —— θ↑表示认知负荷增加
        features["脑负荷"] = float(theta_rel / max(alpha_rel, eps))
        # 放松度 (Relaxation): α / β —— α↑表示放松
        features["放松度"] = float(alpha_rel / max(beta_rel, eps))
        # 疲劳度 (Fatigue): (θ + δ) / (α + β) —— 慢波占比↑表示疲劳
        features["疲劳度"] = float((theta_rel + delta_rel) / max(alpha_rel + beta_rel, eps))
        # α/β 比值
        features["alpha_beta_ratio"] = features["放松度"]
        # θ/β 比值（ADHD 常用指标）
        features["theta_beta_ratio"] = float(theta_rel / max(beta_rel, eps))

        return features

    def reset(self):
        pass


@register_plugin("feature_extractor", "Hilbert_Instantaneous")
class HilbertExtractor(FeatureExtractor):
    """
    基于 Hilbert 变换的瞬时相对能量提取 —— 适合动态连续游戏。

    滑窗重叠策略：
      1. 取包含当前 chunk 在内的长历史滑窗数据
      2. 带通分频（Theta, Alpha, Beta, Total Power 1-40Hz）
      3. 每频带进行 Hilbert 变换 → 解析信号 → 包络
      4. 包络平滑后取最近一段的均值作为瞬时能量

    优势：比 Welch 方法具有更高的时间分辨率，适合实时连续反馈。
    """

    def __init__(self, sample_rate: float = 1000.0,
                 freq_bands: Optional[Dict[str, Tuple[float, float]]] = None,
                 smooth_window: int = 50,
                 envelope_recent_s: float = 0.25,  # 取最近 250ms 包络均值
                 **kwargs):
        super().__init__(sample_rate, **kwargs)
        self.freq_bands = freq_bands or {
            "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "total": (1, 40),
        }
        self.smooth_window = smooth_window
        self.envelope_recent_s = envelope_recent_s

        # 每个频带一个独立的带通滤波器
        self._bp_filters: Dict[str, StatefulBandpassFilter] = {}
        self._init_filters()

    @property
    def name(self) -> str:
        return "Hilbert_Instantaneous"

    @property
    def feature_names(self) -> List[str]:
        return ["专注度", "脑负荷", "放松度", "疲劳度"]

    def _init_filters(self) -> None:
        for band_name, (low, high) in self.freq_bands.items():
            self._bp_filters[band_name] = StatefulBandpassFilter(
                low, high, self.sample_rate
            )

    def compute(self, data_buffer: np.ndarray) -> Dict[str, float]:
        """
        使用 Hilbert 变换计算瞬时相对能量。

        Parameters
        ----------
        data_buffer : np.ndarray, shape (n_samples, n_channels)

        Returns
        -------
        features : Dict[str, float]
            各频带瞬时能量、相对能量 + 复合指标。
        """
        n_samples, n_channels = data_buffer.shape

        if n_samples < 10:
            return {}

        # 使用全通道均值作为代表性信号
        representative = np.mean(data_buffer, axis=1)  # (n_samples,)

        band_envelopes: Dict[str, float] = {}
        recent_len = min(
            n_samples,
            int(self.sample_rate * self.envelope_recent_s)
        )
        recent_len = max(recent_len, 1)

        for band_name, bp_filter in self._bp_filters.items():
            # 带通滤波
            filtered = bp_filter.apply(representative)
            # Hilbert 变换 → 解析信号 → 包络
            analytic = hilbert(filtered)
            envelope = np.abs(analytic)

            # 平滑包络（减少高频波动）
            if len(envelope) > self.smooth_window:
                envelope = uniform_filter1d(
                    envelope.astype(np.float64),
                    size=self.smooth_window
                )

            # 取最近一段的均值作为当前瞬时能量
            band_envelopes[band_name] = float(
                np.mean(envelope[-recent_len:])
            )

        features = {}
        for band_name, power in band_envelopes.items():
            features[f"{band_name}_power"] = power

        # 相对能量
        total = band_envelopes.get("total", 1e-12)
        if total > 1e-9:
            for band_name in self.freq_bands:
                if band_name != "total":
                    features[f"{band_name}_rel"] = (
                        band_envelopes.get(band_name, 0.0) / total
                    )

        # ——— 复合指标 ———
        alpha_rel = features.get("alpha_rel", 0.0)
        beta_rel = features.get("beta_rel", 0.0)
        theta_rel = features.get("theta_rel", 0.0)
        eps = 1e-9

        features["专注度"] = float(beta_rel / max(theta_rel + alpha_rel, eps))
        features["脑负荷"] = float(theta_rel / max(alpha_rel, eps))
        features["放松度"] = float(alpha_rel / max(beta_rel, eps))
        # 疲劳度: 缺少 delta 时用 theta/alpha 近似
        features["疲劳度"] = float(theta_rel / max(alpha_rel + beta_rel, eps))
        features["alpha_beta_ratio"] = features["放松度"]
        features["theta_beta_ratio"] = float(theta_rel / max(beta_rel, eps))

        return features

    def reset(self) -> None:
        for bp in self._bp_filters.values():
            bp.reset()


# ═══════════════════════════════════════════════════════════════
# 并行特征提取调度器
# ═══════════════════════════════════════════════════════════════

class FeatureExtractionScheduler:
    """
    使用 ThreadPoolExecutor 并行调度多个特征提取任务。

    UI 端可通过勾选框动态注册 / 注销计算任务。
    每个提取器的 compute() 在独立线程中执行，结果合并后统一输出。
    """

    def __init__(self, max_workers: int = 4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._active_extractors: Dict[str, FeatureExtractor] = {}
        self._lock = threading.Lock()

    def register(self, name: str, extractor: FeatureExtractor) -> None:
        """注册一个特征提取器。"""
        with self._lock:
            self._active_extractors[name] = extractor
            logger.info(f"注册特征提取器: '{name}' (类型: {extractor.name})")

    def unregister(self, name: str) -> None:
        """注销一个特征提取器。"""
        with self._lock:
            removed = self._active_extractors.pop(name, None)
            if removed:
                logger.info(f"注销特征提取器: '{name}'")
                removed.reset()

    def list_active(self) -> List[str]:
        """列出当前活跃的提取器名称集合。"""
        with self._lock:
            return list(self._active_extractors.keys())

    def is_active(self, name: str) -> bool:
        """检查指定名称的提取器是否已注册。"""
        with self._lock:
            return name in self._active_extractors

    def compute_all(self, data_buffer: np.ndarray,
                    sample_rate: float) -> Dict[str, Dict[str, float]]:
        """
        并行计算所有已注册提取器的特征。

        Parameters
        ----------
        data_buffer : np.ndarray, shape (n_samples, n_channels)
        sample_rate : float

        Returns
        -------
        results : Dict[str, Dict[str, float]]
            提取器注册名 → 特征字典。
        """
        with self._lock:
            extractors = list(self._active_extractors.items())

        if not extractors:
            return {}

        futures = {}
        for reg_name, extractor in extractors:
            future = self._executor.submit(
                extractor.compute, data_buffer
            )
            futures[future] = reg_name

        results = {}
        for future in as_completed(futures):
            reg_name = futures[future]
            try:
                results[reg_name] = future.result(timeout=5.0)
            except Exception as e:
                logger.error(f"特征提取器 '{reg_name}' 执行异常: {type(e).__name__}: {e}")
                results[reg_name] = {}

        return results

    def shutdown(self) -> None:
        """关闭线程池，等待所有任务完成。"""
        self._executor.shutdown(wait=True, cancel_futures=True)
        logger.info("特征提取调度器已关闭。")
