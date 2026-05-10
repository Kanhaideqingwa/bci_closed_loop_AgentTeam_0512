
"""
UI Worker —— QThread 子类，负责在后台线程中接收 IPC Queue 数据，
并通过 pyqtSignal 安全转发给主 UI 线程渲染。

严格遵循 Qt 线程安全原则：永不从子线程直接操作 UI 组件。

信号说明：
  - eeg_data_ready(np.ndarray)   : 预处理后 EEG 数据 (n_channels, n_samples)
  - feature_data_ready(dict)      : 特征计算结果 {特征名: 特征值}
  - fit_result_ready(object)      : FitResult 或 dict
  - control_data_ready(object)    : ControlOutput 或 dict
  - status_update(str)            : 状态更新消息
"""

import time
import logging
import numpy as np
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal

from core.ipc import (
    IPCMessageBus, Message, MsgType,
    FeatureResult, FitResult, ControlOutput, StatusUpdate,
)

logger = logging.getLogger(__name__)


class DataReceiverWorker(QThread):
    """
    后台数据接收线程 —— 轮询 IPC Queue 并发射 Qt 信号。

    Usage:
        worker = DataReceiverWorker(ipc_bus)
        worker.eeg_data_ready.connect(ui.on_eeg_data)
        worker.start()
    """

    # ——— 信号定义 ———
    eeg_data_ready = pyqtSignal(object)        # np.ndarray
    feature_data_ready = pyqtSignal(object)    # dict
    fit_result_ready = pyqtSignal(object)      # FitResult
    control_data_ready = pyqtSignal(object)    # ControlOutput
    status_update = pyqtSignal(str)            # 状态文本
    error_occurred = pyqtSignal(str)           # 错误消息

    def __init__(self, ipc_bus: IPCMessageBus, poll_interval_ms: int = 10):
        super().__init__()
        self.ipc_bus = ipc_bus
        self.poll_interval = poll_interval_ms / 1000.0
        self._running = False

    def run(self):
        """主轮询循环。"""
        self._running = True
        logger.info("UI 数据接收线程启动。")

        while self._running:
            drained = False

            # ——— EEG 可视化数据 ———
            drained |= self._drain_queue(
                self.ipc_bus.eeg_vis_queue,
                self._handle_eeg_data,
            )

            # ——— 特征数据 ———
            drained |= self._drain_queue(
                self.ipc_bus.feature_queue,
                self._handle_feature_data,
            )

            # ——— 拟合结果 ———
            drained |= self._drain_queue(
                self.ipc_bus.fit_queue,
                self._handle_fit_result,
            )

            # ——— 控制输出 ———
            drained |= self._drain_queue(
                self.ipc_bus.control_queue,
                self._handle_control_data,
            )

            # ——— 状态更新 ———
            drained |= self._drain_queue(
                self.ipc_bus.status_queue,
                self._handle_status,
            )

            if not drained:
                time.sleep(self.poll_interval)

        logger.info("UI 数据接收线程停止。")

    def _drain_queue(self, queue, handler) -> bool:
        """排空指定队列，调用 handler 处理每条消息。返回是否处理了至少一条。"""
        count = 0
        while True:
            msg = self.ipc_bus.try_recv(queue, timeout=0.001)
            if msg is None:
                break
            if isinstance(msg, Message) and msg.msg_type == MsgType.SHUTDOWN:
                self._running = False
                return True
            try:
                handler(msg)
            except Exception:
                logger.exception("Worker 处理消息异常")
            count += 1
        return count > 0

    def _handle_eeg_data(self, msg: Message):
        """处理 EEG 可视化数据（Message.payload 为 np.ndarray）。"""
        if isinstance(msg.payload, np.ndarray):
            self.eeg_data_ready.emit(msg.payload)
        elif isinstance(msg, np.ndarray):
            self.eeg_data_ready.emit(msg)

    def _handle_feature_data(self, msg: Message):
        """处理特征数据（Message.payload 为 FeatureResult）。"""
        payload = msg.payload
        if isinstance(payload, FeatureResult):
            self.feature_data_ready.emit(payload.features)
        elif isinstance(payload, dict):
            self.feature_data_ready.emit(payload)
        elif isinstance(msg, dict):
            self.feature_data_ready.emit(msg)

    def _handle_fit_result(self, msg: Message):
        """处理拟合结果（Message.payload 为 FitResult）。"""
        payload = msg.payload
        if isinstance(payload, FitResult):
            self.fit_result_ready.emit(payload)
        elif isinstance(payload, dict):
            self.fit_result_ready.emit(payload)
        elif isinstance(msg, FitResult):
            self.fit_result_ready.emit(msg)

    def _handle_control_data(self, msg: Message):
        """处理控制输出（Message.payload 为 ControlOutput）。"""
        payload = msg.payload
        if isinstance(payload, ControlOutput):
            self.control_data_ready.emit(payload)
        elif isinstance(payload, dict):
            self.control_data_ready.emit(payload)
        elif isinstance(msg, ControlOutput):
            self.control_data_ready.emit(msg)

    def _handle_status(self, msg: Message):
        """处理状态更新（Message.payload 为 StatusUpdate 或 str）。"""
        payload = msg.payload
        if isinstance(payload, StatusUpdate):
            self.status_update.emit(payload.message)
        elif isinstance(payload, str):
            self.status_update.emit(payload)
        else:
            self.status_update.emit(str(payload))

    def stop(self):
        """停止线程。"""
        self._running = False
