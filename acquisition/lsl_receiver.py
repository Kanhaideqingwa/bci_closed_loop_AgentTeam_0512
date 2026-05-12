
"""
模块 1-A：实时 LSL 数据流获取进程。

功能：
  - 搜索并连接到指定名称的 LSL 流（支持子串模糊匹配）
  - 按 chunk 接收 EEG 数据（~50ms 批次）
  - 跨网段 / 虚拟网卡下的鲁棒流解析
  - 自动断流重连
  - 模拟信号模式（无硬件时用于调试）
  - 通过 IPC SharedMemory + Queue 将原始数据发送给 DSP 进程

进程模型：运行在独立的 multiprocessing.Process 中，
  与 DSP 进程通过 IPCMessageBus.eeg_queue 通信。
"""

import time
import logging
import signal
import numpy as np
from typing import Optional, List
from multiprocessing import Process

from core.ipc import EEGChunk, IPCMessageBus, Message, MsgType
from core.ring_buffer import RingBuffer
from config import LSLConfig

logger = logging.getLogger("LSL-Proc")


# ═══════════════════════════════════════════════════════════════
# LSL 数据接收器
# ═══════════════════════════════════════════════════════════════

class LSLReceiver:
    """
    LSL 数据接收器 —— 运行在 LSL 采集进程中。

    负责：
      1. 解析并定位目标 LSL 流（支持子串模糊匹配）
      2. 持续拉取 chunk 数据（每 ~50ms 一批）
      3. 断流自动重连
      4. 将原始 EEG chunk 发往 DSP 进程（通过 SharedMemory）
    """

    def __init__(self, config: LSLConfig, ipc_bus: IPCMessageBus):
        self.config = config
        self.ipc_bus = ipc_bus
        self._inlet = None          # pylsl.StreamInlet
        self._stream_info = None    # pylsl.StreamInfo
        self._running = False
        self._channel_labels: List[str] = []
        self._sample_count: int = 0        # 累计接收样本数

    def _resolve_stream(self) -> bool:
        """
        解析 LSL 流 —— 按名称子串匹配提高跨网段 / 虚拟网卡下的鲁棒性。

        Returns
        -------
        success : bool
        """
        try:
            from pylsl import resolve_streams, StreamInlet

            streams = resolve_streams(wait_time=self.config.resolve_timeout_s)
            target = None

            # 子串匹配（大小写不敏感）
            for s in streams:
                s_name = s.name().lower()
                target_name = self.config.stream_name.lower()
                s_type = s.type().lower()
                target_type = self.config.stream_type.lower()

                if target_name in s_name and target_type in s_type:
                    target = s
                    break

            # 若严格匹配失败，尝试仅按名称匹配
            if target is None:
                for s in streams:
                    if self.config.stream_name.lower() in s.name().lower():
                        target = s
                        logger.warning(
                            f"仅通过名称子串匹配到流 '{s.name()}'（类型不匹配），"
                            f"实际类型: {s.type()}"
                        )
                        break

            if target is None:
                available_names = [s.name() for s in streams]
                logger.warning(
                    f"未找到匹配的 LSL 流（名称: '{self.config.stream_name}'），"
                    f"可用流: {available_names}"
                )
                return False

            # 创建 inlet
            inlet_kwargs = {
                "max_chunklen": self.config.max_chunk_size,
            }
            # 跨网段连接时指定超时
            if self.config.network_interface:
                inlet_kwargs["max_buflen"] = 360  # 增大缓冲区

            self._inlet = StreamInlet(target, **inlet_kwargs)
            self._stream_info = target

            # 读取真实通道数和采样率
            ch = target.channel_count()
            if ch > 0:
                self.config.channel_count = ch
            sr = target.nominal_srate()
            if sr > 0:
                self.config.sample_rate = sr

            # 解析通道标签
            self._channel_labels = self._parse_channel_labels(target)

            logger.info(
                f"已连接 LSL 流: '{target.name()}', "
                f"通道数={self.config.channel_count}, "
                f"采样率={self.config.sample_rate:.1f} Hz, "
                f"类型={target.type()}"
            )
            return True

        except ImportError:
            logger.error("pylsl 未安装，无法连接 LSL 流。请执行: pip install pylsl")
            return False
        except Exception as e:
            logger.error(f"解析 LSL 流异常: {type(e).__name__}: {e}")
            return False

    def _parse_channel_labels(self, stream_info) -> List[str]:
        """从 LSL StreamInfo 的 XML 描述中解析通道标签。"""
        labels = []
        try:
            ch_obj = stream_info.desc().child("channels").child("channel")
            for i in range(self.config.channel_count):
                label = ch_obj.child_value("label")
                if not label:
                    label = f"Ch{i + 1}"
                labels.append(label)
                ch_obj = ch_obj.next_sibling()
                if ch_obj is None or ch_obj.name() == "":
                    break
        except Exception:
            labels = [f"Ch{i + 1}" for i in range(self.config.channel_count)]

        return labels

    def run(self):
        """
        主循环 —— 在独立进程中持续运行。

        循环体：
          1. 检查退出信号（SHUTDOWN 哨兵）
          2. 确保 LSL 流已连接
          3. 拉取 chunk
          4. 发送给 DSP 进程（SharedMemory 路径）
        """
        self._running = True
        logger.info("LSL 数据采集进程启动。")

        while self._running:
            # ——— 步骤 1: 检查退出信号 ———
            shutdown = self.ipc_bus.try_recv(self.ipc_bus.command_queue)
            if shutdown is not None:
                if shutdown.msg_type == MsgType.SHUTDOWN:
                    logger.info("收到 SHUTDOWN 哨兵，停止采集。")
                    break

            # ——— 步骤 2: 确保 LSL 流连接 ———
            if self._inlet is None:
                logger.info(
                    f"尝试连接 LSL 流（{self.config.reconnect_interval_s}s 间隔）..."
                )
                if not self._resolve_stream():
                    time.sleep(self.config.reconnect_interval_s)
                    continue

            # ——— 步骤 3: 拉取 chunk ———
            try:
                chunk_data, timestamps = self._inlet.pull_chunk(
                    timeout=self.config.chunk_timeout_s,
                    max_samples=self.config.max_chunk_size,
                )
            except Exception as e:
                # pylsl.LostError 等
                logger.warning(f"拉取 chunk 失败: {type(e).__name__}: {e}，将尝试重连。")
                self._inlet = None
                continue

            if chunk_data is None or len(chunk_data) == 0:
                continue

            # ——— 步骤 4: 格式转换 & 发送 ———
            # chunk_data 格式: list of float samples, shape~(n_channels, n_samples)
            data = np.array(chunk_data, dtype=np.float64)
            if data.ndim == 1:
                data = data.reshape(1, -1)

            n_samples = data.shape[1] if data.shape[0] == self.config.channel_count else data.shape[0]
            self._sample_count += n_samples

            # 构造元信息并通过 SharedMemory 发送
            eeg_chunk = EEGChunk(
                n_channels=self.config.channel_count,
                n_samples=n_samples,
                sample_rate=self.config.sample_rate,
                channel_labels=self._channel_labels,
            )
            try:
                self.ipc_bus.send_eeg(eeg_chunk, data, use_shm=True)
            except Exception:
                logger.warning("DSP 队列已满，丢弃当前 chunk（防止背压阻塞采集端）。")

        # ——— 清理 ———
        self.stop()

    def stop(self):
        """停止采集并清理资源。"""
        self._running = False
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception:
                pass
            self._inlet = None
        logger.info(f"LSL 采集进程已停止（累计接收 {self._sample_count} 样本）。")


# ═══════════════════════════════════════════════════════════════
# 模拟 LSL 信号发生器（无硬件调试用）
# ═══════════════════════════════════════════════════════════════

class SimulatedLSLReceiver:
    """
    模拟 LSL 数据源 —— 用于无硬件环境下的系统调试。

    生成模拟 EEG 信号：
      - 每个通道包含 10Hz α 节律 + 20Hz β 节律 + 高斯噪声
      - 可通过 modulation 参数模拟不同脑状态的信号特征
    """

    def __init__(self, config: LSLConfig, ipc_bus: IPCMessageBus):
        self.config = config
        self.ipc_bus = ipc_bus
        self._running = False
        self._sample_count = 0
        self._channel_labels = [f"SimCh{i+1}" for i in range(config.channel_count)]

        # 模拟 EEG 参数
        self._time_idx = 0
        self._noise_level = 1.0

    def _generate_chunk(self, n_samples: int) -> np.ndarray:
        """
        生成模拟 EEG chunk。

        信号组成：
          - α 节律 (10Hz) —— 闭眼放松时增强
          - β 节律 (20Hz) —— 专注时增强
          - θ 节律 (6Hz)  —— 疲劳
          - 1/f 粉红噪声

        Returns
        -------
        data : np.ndarray, shape (n_channels, n_samples)
        """
        n_channels = self.config.channel_count
        sample_rate = self.config.sample_rate
        t = np.arange(self._time_idx, self._time_idx + n_samples) / sample_rate
        t = t.reshape(1, -1)  # (1, n_samples)

        # 各通道具有不同的α/β/θ权重模拟空间分布
        data = np.zeros((n_channels, n_samples))

        for ch in range(n_channels):
            # 通道权重：模拟前额叶 α 弱 β 强，枕叶 α 强
            ch_weight_alpha = 0.5 + 1.5 * (ch / n_channels)  # 枕叶α强
            ch_weight_beta = 1.5 - 1.0 * (ch / n_channels)   # 前额叶β强
            ch_weight_theta = 0.3 + 0.5 * np.sin(ch / 3.0)   # 随机分布

            signal_ch = (
                ch_weight_alpha * 15.0 * np.sin(2 * np.pi * 10.0 * t) +
                ch_weight_beta * 8.0 * np.sin(2 * np.pi * 20.0 * t) +
                ch_weight_theta * 10.0 * np.sin(2 * np.pi * 6.0 * t) +
                self._noise_level * 5.0 * np.random.randn(1, n_samples)
            )
            data[ch] = signal_ch.flatten()

        self._time_idx += n_samples
        return data

    def run(self):
        """模拟采集主循环。"""
        self._running = True
        logger.info("模拟 LSL 数据采集进程启动。")
        logger.info(f"通道数={self.config.channel_count}, 采样率={self.config.sample_rate} Hz")

        dt = 1.0 / self.config.sample_rate

        while self._running:
            # 检查退出信号
            shutdown = self.ipc_bus.try_recv(self.ipc_bus.command_queue)
            if shutdown is not None and shutdown.msg_type == MsgType.SHUTDOWN:
                logger.info("收到 SHUTDOWN 哨兵，停止模拟采集。")
                break

            # 生成模拟数据（~50ms batch）
            n_samples = int(self.config.sample_rate * 0.05)  # 50ms
            data = self._generate_chunk(n_samples)

            eeg_chunk = EEGChunk(
                n_channels=self.config.channel_count,
                n_samples=n_samples,
                sample_rate=self.config.sample_rate,
                channel_labels=self._channel_labels,
            )
            # self.ipc_bus.send_eeg(eeg_chunk, data, use_shm=True)
            self.ipc_bus.send_eeg(eeg_chunk, data, use_shm=False)
            self._sample_count += n_samples

            # 模拟实时采集间隔
            time.sleep(0.05)

        logger.info(f"模拟 LSL 采集进程已停止（累计生成 {self._sample_count} 样本）。")


# ═══════════════════════════════════════════════════════════════
# 进程入口函数
# ═══════════════════════════════════════════════════════════════

def lsl_acquisition_process(config: LSLConfig, ipc_bus: IPCMessageBus,
                             simulation: bool = False):
    """
    LSL 数据采集进程的入口函数。

    在独立的 multiprocessing.Process 中调用此函数。

    Parameters
    ----------
    config : LSLConfig
        LSL 配置。
    ipc_bus : IPCMessageBus
        IPC 总线（Queue 可在进程间共享）。
    simulation : bool
        True 表示使用模拟数据源（无硬件调试）。
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    logging.basicConfig(
        level=logging.INFO,
        format="[LSL-Proc] %(asctime)s %(levelname)s: %(message)s",
    )

    if simulation:
        receiver = SimulatedLSLReceiver(config, ipc_bus)
    else:
        receiver = LSLReceiver(config, ipc_bus)

    try:
        receiver.run()
    except KeyboardInterrupt:
        pass
    except Exception:
        logger.exception("LSL 进程异常退出。")
    finally:
        receiver.stop()


def start_lsl_process(config: LSLConfig, ipc_bus: IPCMessageBus,
                      simulation: bool = False) -> Process:
    """
    启动 LSL 采集进程并返回 Process 对象。

    Returns
    -------
    process : multiprocessing.Process
    """
    p = Process(
        target=lsl_acquisition_process,
        args=(config, ipc_bus, simulation),
        name="LSL-Acq-Proc",
        daemon=True,
    )
    p.start()
    logger.info(f"LSL 采集进程已启动 (PID={p.pid}, simulation={simulation})。")
    return p
