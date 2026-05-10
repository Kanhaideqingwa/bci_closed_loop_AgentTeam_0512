"""
基于 collections.deque（设定 maxlen）的线程安全环形缓冲区。

用于维护 EEG 数据的滑动历史窗口，支持：
  - O(1) 追加与自动淘汰
  - 多线程安全访问
  - 高效的 NumPy 数组导出
  - 灵活的形状适配（自动处理 (n_channels, n_samples) ↔ (n_samples, n_channels)）

使用场景：
  - 预处理管线中的滑动窗口缓存
  - 特征提取前的历史数据维护
  - 实时波形渲染的显示缓冲区
"""

import threading
import numpy as np
from collections import deque
from typing import Optional, Union


class RingBuffer:
    """
    线程安全的环形缓冲区。

    内部使用带 maxlen 的 deque 实现自动滑动淘汰；
    通过 threading.Lock 保证多线程环境下的数据一致性。

    Examples
    --------
    >>> buf = RingBuffer(maxlen=5000, n_channels=32)
    >>> buf.extend(chunk)  # chunk shape: (32, 100) 或 (100, 32)
    >>> data = buf.get_data()  # → (n_samples, 32)
    >>> recent = buf.get_recent(1000)  # 最近 1000 个样本
    """

    def __init__(self, maxlen: int, n_channels: int = 32):
        """
        Parameters
        ----------
        maxlen : int
            最大保留的样本数（超过后自动丢弃最旧数据）。
            建议值 = sample_rate × buffer_duration_s（如 1000Hz × 10s = 10000）。
        n_channels : int
            EEG 通道数，用于形状推断和数据导出。
        """
        if maxlen < 1:
            raise ValueError(f"maxlen 必须为正整数，实际传入: {maxlen}")
        if n_channels < 1:
            raise ValueError(f"n_channels 必须为正整数，实际传入: {n_channels}")

        self._maxlen = maxlen
        self._n_channels = n_channels
        self._buffer: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

        # —— 用于 get_data() 时预分配数组的缓存（减少内存分配开销） ——
        self._cached_array: Optional[np.ndarray] = None
        self._cache_version: int = 0  # 版本号，数据变更时递增

    # ═══════════════════════════════════════════════════════════
    # 基本属性
    # ═══════════════════════════════════════════════════════════

    def __len__(self) -> int:
        """当前缓冲区中的样本数。"""
        return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"RingBuffer(n_samples={len(self)}, maxlen={self._maxlen}, "
            f"n_channels={self._n_channels}, is_full={self.is_full})"
        )

    @property
    def maxlen(self) -> int:
        return self._maxlen

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def is_full(self) -> bool:
        """缓冲区是否已满（达到 maxlen）。"""
        return len(self._buffer) >= self._maxlen

    @property
    def is_empty(self) -> bool:
        """缓冲区是否为空。"""
        return len(self._buffer) == 0

    @property
    def duration(self) -> float:
        """
        缓冲区当前覆盖的时间跨度（秒）。

        需要外部设置 sample_rate 后才有效，否则返回样本数。
        由调用方负责维护 sample_rate 属性。
        """
        return len(self._buffer) / getattr(self, 'sample_rate', 1.0)

    # ═══════════════════════════════════════════════════════════
    # 数据写入
    # ═══════════════════════════════════════════════════════════

    def append(self, sample: np.ndarray):
        """
        追加单一样本（1D 数组，shape=(n_channels,)）。

        Parameters
        ----------
        sample : np.ndarray, shape (n_channels,)
            单个时间点的 EEG 采样值。
        """
        if sample.ndim != 1 or sample.shape[0] != self._n_channels:
            raise ValueError(
                f"样本形状必须为 ({self._n_channels},)，实际传入: {sample.shape}"
            )
        with self._lock:
            self._buffer.append(sample.copy())
            self._cache_version += 1

    def extend(self, chunk: np.ndarray):
        """
        批量追加数据块。

        支持两种输入形状，内部统一转换为 (n_channels, n_samples) →
        逐列追加 (每列为一个 n_channels 样本)。

        Parameters
        ----------
        chunk : np.ndarray
            - shape (n_channels, n_samples)：每列为一个样本点
            - shape (n_samples, n_channels)：每行为一个样本点
            当 n_channels == n_samples 时，默认视为 (n_channels, n_samples)。
        """
        if chunk.ndim != 2:
            raise ValueError(f"chunk 必须为 2D 数组，实际传入: {chunk.ndim}D")

        # ——— 形状推断：优先匹配 n_channels ———
        if chunk.shape[0] == self._n_channels:
            # (n_channels, n_samples)
            n_samples = chunk.shape[1]
            chunk_t = chunk.T  # → (n_samples, n_channels)
        elif chunk.shape[1] == self._n_channels:
            # (n_samples, n_channels)
            n_samples = chunk.shape[0]
            chunk_t = chunk
        else:
            raise ValueError(
                f"chunk 形状 {chunk.shape} 与 n_channels={self._n_channels} 不匹配"
            )

        with self._lock:
            for i in range(n_samples):
                self._buffer.append(chunk_t[i].copy())
            self._cache_version += 1

    # ═══════════════════════════════════════════════════════════
    # 数据读取
    # ═══════════════════════════════════════════════════════════

    def get_data(self, copy: bool = True) -> np.ndarray:
        """
        获取缓冲区全部数据的 NumPy 数组。

        Parameters
        ----------
        copy : bool
            是否返回副本（默认 True）。设为 False 可复用内部缓存数组，
            但下一轮 get_data(new_copy=False) 会覆盖其内容。

        Returns
        -------
        data : np.ndarray, shape (n_samples, n_channels)
            按时间排列的 EEG 数据矩阵。空缓冲区返回 shape=(0, n_channels)。
        """
        with self._lock:
            n = len(self._buffer)
            if n == 0:
                return np.empty((0, self._n_channels))
            arr = np.array(self._buffer, dtype=np.float64)
        if copy:
            return arr.copy()
        return arr

    def get_data_by_channel(self, copy: bool = True) -> np.ndarray:
        """
        获取缓冲区全部数据，返回 (n_channels, n_samples) 形状。

        适用于按通道索引操作的场景（如空间滤波）。

        Returns
        -------
        data : np.ndarray, shape (n_channels, n_samples)
        """
        data = self.get_data(copy=False)  # (n_samples, n_channels)
        result = data.T  # → (n_channels, n_samples)
        if copy:
            return result.copy()
        return result

    def get_recent(self, n_samples: int, copy: bool = True) -> np.ndarray:
        """
        获取最近 n_samples 个样本。

        Parameters
        ----------
        n_samples : int
            需要获取的样本数。若超过缓冲区实际长度，返回全部数据。
        copy : bool

        Returns
        -------
        data : np.ndarray, shape (min(n_samples, len), n_channels)
        """
        if n_samples <= 0:
            return np.empty((0, self._n_channels))
        with self._lock:
            items = list(self._buffer)[-n_samples:]
        if len(items) == 0:
            return np.empty((0, self._n_channels))
        arr = np.array(items, dtype=np.float64)
        if copy:
            return arr.copy()
        return arr

    def get_window(self, start: int, end: Optional[int] = None,
                   copy: bool = True) -> np.ndarray:
        """
        获取指定区间的数据切片。

        Parameters
        ----------
        start : int
            起始索引（支持负索引，如 -1000 表示最近 1000 个样本的起点）。
        end : int, optional
            结束索引（不含），默认到末尾。

        Returns
        -------
        data : np.ndarray, shape (n_samples_in_window, n_channels)
        """
        with self._lock:
            items = list(self._buffer)
        if end is None:
            items = items[start:]
        else:
            items = items[start:end]
        if len(items) == 0:
            return np.empty((0, self._n_channels))
        arr = np.array(items, dtype=np.float64)
        if copy:
            return arr.copy()
        return arr

    # ═══════════════════════════════════════════════════════════
    # 状态管理
    # ═══════════════════════════════════════════════════════════

    def clear(self):
        """清空缓冲区，重置缓存版本。"""
        with self._lock:
            self._buffer.clear()
            self._cache_version += 1

    def snapshot(self) -> "RingBuffer":
        """
        创建当前缓冲区数据的深度快照（独立副本）。

        Returns
        -------
        snapshot : RingBuffer
            包含当前数据副本的新 RingBuffer 实例。
        """
        new_buf = RingBuffer(maxlen=self._maxlen, n_channels=self._n_channels)
        with self._lock:
            data = self.get_data(copy=True)
        if len(data) > 0:
            new_buf.extend(data)
        return new_buf


class MultiChannelRingBuffer:
    """
    多通道独立环形缓冲区组。

    为每个通道维护独立的 RingBuffer，适用于需要按通道独立操作
    （如逐通道伪迹检测、通道级滑动统计）的场景。

    内部维护一个全局 RingBuffer 用于统一导出，同时支持通道级细粒度访问。
    """

    def __init__(self, maxlen: int, n_channels: int = 32):
        self._maxlen = maxlen
        self._n_channels = n_channels
        self._global = RingBuffer(maxlen=maxlen, n_channels=n_channels)
        # 通道级视图：每个通道一个独立的 RingBuffer（与全局同步）
        self._channels = [
            RingBuffer(maxlen=maxlen, n_channels=1) for _ in range(n_channels)
        ]

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def __len__(self) -> int:
        return len(self._global)

    def extend(self, chunk: np.ndarray):
        """追加数据块，同步更新全局缓冲区和各通道缓冲区。"""
        self._global.extend(chunk)

        # ——— 形状适配 ———
        if chunk.shape[1] == self._n_channels:
            chunk_t = chunk  # (n_samples, n_channels)
        else:
            chunk_t = chunk.T  # (n_channels, n_samples) → (n_samples, n_channels)

        for ch in range(self._n_channels):
            ch_data = chunk_t[:, ch:ch + 1]  # (n_samples, 1)
            self._channels[ch].extend(ch_data)

    def get_channel_data(self, ch: int, copy: bool = True) -> np.ndarray:
        """获取指定通道的全部数据。"""
        return self._channels[ch].get_data(copy=copy)

    def get_data(self, copy: bool = True) -> np.ndarray:
        """获取全局缓冲区数据 (n_samples, n_channels)。"""
        return self._global.get_data(copy=copy)

    def clear(self):
        self._global.clear()
        for ch_buf in self._channels:
            ch_buf.clear()
