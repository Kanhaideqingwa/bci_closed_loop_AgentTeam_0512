"""
进程间通信 (IPC) 消息定义、共享内存与队列封装。

三个独立进程：
  1. LSL 数据采集进程 → 通过 Queue / SharedMemory 发送原始 EEG chunk
  2. DSP 算法进程 ← 接收 chunk → 处理后通过 Queue 发送可视化数据 & 控制指令
  3. UI 主进程 ← 通过 QThread + pyqtSignal 接收数据渲染

消息命名规范：
  - MSG_EEG_CHUNK      : 原始 EEG 数据块
  - MSG_FEATURE         : 特征计算结果
  - MSG_FIT_RESULT      : 拟合结果
  - MSG_CONTROL         : 控制器输出
  - MSG_UI_CMD          : UI 控制指令
  - MSG_STATUS          : 状态更新
  - MSG_SHUTDOWN        : 进程退出哨兵

高频数据（EEG chunk）走 SharedMemory 以减少序列化开销；
低频控制/状态消息走 multiprocessing.Queue。
"""

from multiprocessing import Queue, shared_memory
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import numpy as np
import time
import struct
import threading


# ═══════════════════════════════════════════════════════════════
# 消息类型常量
# ═══════════════════════════════════════════════════════════════

class MsgType:
    """消息类型标签常量"""
    EEG_CHUNK = "eeg_chunk"
    FEATURE = "feature"
    FIT_RESULT = "fit_result"
    CONTROL = "control"
    UI_CMD = "ui_command"
    STATUS = "status"
    SHUTDOWN = "shutdown"
    CALIBRATION_POINT = "calibration_point"


# ═══════════════════════════════════════════════════════════════
# 消息数据结构定义
# ═══════════════════════════════════════════════════════════════

@dataclass
class Message:
    """
    通用消息基类。

    所有 IPC 消息的统一容器，通过 msg_type 区分消息种类。
    高频大数据走 SharedMemory（payload 存共享内存引用信息），
    低频小数据直接走 Queue（payload 存实际数据）。
    """
    msg_type: str
    timestamp: float = field(default_factory=time.time)
    payload: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EEGChunk:
    """
    EEG 数据块消息 —— 从 LSL 进程发往 DSP 进程。

    携带原始 EEG chunk 的元信息；实际数据通过 SharedMemory 传递
    以避免 multiprocessing.Queue 的 pickle 序列化瓶颈。
    """
    n_channels: int
    n_samples: int
    sample_rate: float = 1000.0
    timestamp: float = field(default_factory=time.time)
    channel_labels: List[str] = field(default_factory=list)
    # —— SharedMemory 相关 ——
    shm_name: Optional[str] = None          # 共享内存名称
    shm_dtype: str = "float32"              # 数据类型
    shm_shape: tuple = ()                   # 数据形状 (n_channels, n_samples)

    def get_meta_dict(self) -> dict:
        """导出为字典（用于放入 Message.metadata）。"""
        return {
            "n_channels": self.n_channels,
            "n_samples": self.n_samples,
            "sample_rate": self.sample_rate,
            "shm_name": self.shm_name,
            "shm_dtype": self.shm_dtype,
            "shm_shape": self.shm_shape,
        }


@dataclass
class FeatureResult:
    """特征计算结果 —— 从 DSP 进程发往 UI 进程"""
    features: Dict[str, float]              # {"专注度": 0.8, "脑负荷": 0.45, ...}
    timestamp: float = field(default_factory=time.time)
    raw_metrics: Optional[Dict[str, Any]] = None  # 用于绘图的中间数据（如频带功率数组）


@dataclass
class CalibrationPoint:
    """标定数据点"""
    difficulty: float                       # X: 难度参数
    feature_mean: float                     # Y: 脑特征均值
    level: int                              # 标定等级编号 (0=静息, 1-N=难度等级)
    timestamp: float = field(default_factory=time.time)


@dataclass
class FitResult:
    """
    曲线拟合结果 —— 从 DSP 进程发往 UI 进程。

    包含拟合曲线数据用于 UI 绘制，以及最优脑状态值用于闭环控制。
    """
    model_name: str                         # 拟合模型名称
    params: Dict[str, Any]                  # 拟合参数 (模型特定)
    r_squared: float                        # 拟合优度 R²
    x_curve: np.ndarray                     # 拟合曲线 X 坐标（用于绘图）
    y_curve: np.ndarray                     # 拟合曲线 Y 坐标（用于绘图）
    scatter_x: np.ndarray                   # 标定散点 X
    scatter_y: np.ndarray                   # 标定散点 Y
    optimal_state: float                    # 最优脑状态值（Target State）
    optimal_difficulty: float               # 最优脑状态对应的难度
    timestamp: float = field(default_factory=time.time)


@dataclass
class ControlOutput:
    """
    控制器输出 —— 从 DSP 进程发往 UI 进程，并下发给 TCP 发送器。

    包含当前控制周期的全部状态，UI 据此绘制控制阶梯曲线。
    """
    control_value: float                    # 当前控制输出量（如 Δdifficulty）
    error: float                            # 当前误差 e_t
    target_state: float                     # 期望脑状态
    actual_state: float                     # 实际脑状态
    controller_name: str                    # 控制器类型
    pid_components: Optional[Dict[str, float]] = None  # PID 各分量 (P/I/D)
    timestamp: float = field(default_factory=time.time)


@dataclass
class UICommand:
    """
    UI 下发给 DSP 进程的控制指令。

    用于运行时动态切换插件、启停标定、调节参数等。
    """
    command: str                            # 指令名
    params: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class StatusUpdate:
    """系统状态更新消息"""
    component: str                          # 组件名 ("lsl", "dsp", "ui", "tcp")
    status: str                             # 状态 ("running", "stopped", "error", "calibrating", ...)
    message: str = ""                       # 附加描述
    progress: float = 0.0                   # 进度 (0.0 ~ 1.0)，用于标定进度条
    timestamp: float = field(default_factory=time.time)


# ═══════════════════════════════════════════════════════════════
# 共享内存辅助函数
# ═══════════════════════════════════════════════════════════════

# 每个缓冲区约 32ch × 50samples × 4bytes(float32) = 6.4KB，远小于系统限制
SHM_SIZE_LIMIT = 256 * 1024 * 1024  # 256 MiB 上限


def create_eeg_shm(chunk: np.ndarray):
    """
    将 EEG chunk 写入共享内存，返回 (shm_name, shm_object)。

    调用方必须持有返回的 SharedMemory 对象以维持其生命周期，
    直到接收方完成读取。使用完毕后调用 release_eeg_shm() 销毁。

    Parameters
    ----------
    chunk : np.ndarray, shape (n_channels, n_samples)
        EEG 数据块。

    Returns
    -------
    shm_name : str
        共享内存名称。
    shm : SharedMemory
        共享内存对象（必须由调用方保持引用）。
    """
    data = np.ascontiguousarray(chunk, dtype=np.float32)
    nbytes = data.nbytes
    if nbytes > SHM_SIZE_LIMIT:
        raise ValueError(f"chunk 大小 {nbytes} 字节超过限制 {SHM_SIZE_LIMIT}")

    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    dst = np.ndarray(data.shape, dtype=data.dtype, buffer=shm.buf)
    dst[:] = data[:]
    return shm.name, shm


def open_eeg_shm(shm_name: str, shape: tuple, dtype: str = "float32") -> np.ndarray:
    """
    从共享内存读取 EEG chunk，返回数据副本。

    读取完成后共享内存块仍存在（由发送方负责释放），
    本函数仅复制数据并关闭本地映射。

    Parameters
    ----------
    shm_name : str
        共享内存名称。
    shape : tuple
        数据形状 (n_channels, n_samples)。
    dtype : str
        数据类型。

    Returns
    -------
    data : np.ndarray
        EEG 数据副本。
    """
    shm = shared_memory.SharedMemory(name=shm_name)
    arr = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
    result = arr.copy()  # 复制到本地进程内存
    shm.close()
    return result


def release_eeg_shm(shm):
    """
    释放共享内存块。

    参数接受 SharedMemory 对象或名称字符串。
    自动 close() + unlink() 销毁共享内存块。

    Parameters
    ----------
    shm : SharedMemory 或 str
        要释放的共享内存对象或名称。
    """
    if isinstance(shm, str):
        try:
            shm_obj = shared_memory.SharedMemory(name=shm)
            shm_obj.close()
            shm_obj.unlink()
        except FileNotFoundError:
            pass
    else:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════
# 进程间 Queue 封装 —— IPCMessageBus
# ═══════════════════════════════════════════════════════════════

class IPCMessageBus:
    """
    集中管理三个进程间的所有 IPC 通道。

    ┌──────────────┐    eeg_queue     ┌──────────────┐
    │  LSL 进程    │ ───────────────► │  DSP 进程    │
    └──────────────┘                  └──────┬───────┘
                                       │ feature_queue
                                       │ fit_queue
                                       │ control_queue
                                       │ eeg_vis_queue
                                       ▼
                                 ┌──────────────┐
                                 │  UI 主进程   │
                                 └──────┬───────┘
                                   command_queue
                                       │
                                       ▼
                                 ┌──────────────┐
                                 │  DSP 进程    │
                                 └──────────────┘

    设计原则：
      - 高频 EEG 数据走 SharedMemory + Queue（元信息），避免 pickle 开销
      - 特征/拟合/控制数据直接走 Queue（数据量小，序列化开销可忽略）
      - 所有队列设定合理 maxsize 防止内存溢出
    """

    def __init__(self, max_queue_size: int = 256):
        """
        Parameters
        ----------
        max_queue_size : int
            各 Queue 的最大容量。超过后 put() 将阻塞，
            直到消费者取出数据。对实时系统这是背压机制。
        """
        # ——— LSL → DSP：原始 EEG 数据块 ———
        self.eeg_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— DSP → UI：预处理后 EEG（用于瀑布图可视化） ———
        self.eeg_vis_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— DSP → UI：特征计算结果 ———
        self.feature_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— DSP → UI：标定拟合结果 ———
        self.fit_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— DSP → UI：控制输出（用于控制曲线图 & TCP 下发） ———
        self.control_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— UI → DSP：控制指令（切换插件、启停标定等） ———
        self.command_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— 双向：状态更新 ———
        self.status_queue: Queue = Queue(maxsize=max_queue_size)

        # ——— 已分配的共享内存对象列表（持有引用防止 GC 回收） ———
        self._shm_pool: dict = {}  # shm_name → SharedMemory
        self._shm_lock = threading.Lock()

    # ═══════════════════════════════════════════════════════════
    # 便捷发送方法（各进程调用）
    # ═══════════════════════════════════════════════════════════

    def __getstate__(self):
        """
        自定义序列化规则：在发送给子进程前，剔除无法 pickle 的对象。
        """
        state = self.__dict__.copy()
        # 移除不可序列化的线程锁和本地缓存池
        if '_shm_lock' in state:
            del state['_shm_lock']
        if '_shm_pool' in state:
            del state['_shm_pool']
        return state

    def __setstate__(self, state):
        """
        自定义反序列化规则：在子进程中收到对象后，重新初始化这些本地属性。
        """
        self.__dict__.update(state)
        import threading
        self._shm_lock = threading.Lock()
        self._shm_pool = {}

    def send_eeg(self, chunk: EEGChunk, data: Optional[np.ndarray] = None,
                 use_shm: bool = True):
        """
        LSL 进程 → DSP 进程：发送 EEG 数据块。

        高频数据使用 SharedMemory 避免序列化瓶颈；
        若 use_shm=False 则直接将数据放入 payload。

        Parameters
        ----------
        chunk : EEGChunk
            EEG chunk 元信息。
        data : np.ndarray, optional
            EEG 原始数据 (n_channels, n_samples)。若 use_shm=True 必须提供。
        use_shm : bool
            是否使用共享内存传输。
        """
        if use_shm and data is not None:
            shm_name, shm = create_eeg_shm(data)
            chunk.shm_name = shm_name
            chunk.shm_shape = data.shape
            # chunk.shm_dtype = str(data.dtype)
            chunk.shm_dtype = "float32"
            with self._shm_lock:
                self._shm_pool[shm_name] = shm

        msg = Message(
            msg_type=MsgType.EEG_CHUNK,
            payload=data if not use_shm else None,
            metadata=chunk.get_meta_dict(),
        )
        self.eeg_queue.put(msg)

    def send_eeg_vis(self, data: np.ndarray, channel_labels: Optional[List[str]] = None):
        """
        DSP 进程 → UI 进程：发送预处理后 EEG 数据用于可视化。

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)
            预处理后的 EEG 数据。
        channel_labels : list, optional
            通道标签。
        """
        msg = Message(
            msg_type=MsgType.EEG_CHUNK,
            payload=data,
            metadata={"channel_labels": channel_labels or []},
        )
        self.eeg_vis_queue.put(msg)

    def send_feature(self, result: FeatureResult):
        """DSP 进程 → UI 进程：发送特征计算结果。"""
        msg = Message(msg_type=MsgType.FEATURE, payload=result)
        self.feature_queue.put(msg)

    def send_fit_result(self, result: FitResult):
        """DSP 进程 → UI 进程：发送拟合结果。"""
        msg = Message(msg_type=MsgType.FIT_RESULT, payload=result)
        self.fit_queue.put(msg)

    def send_control(self, output: ControlOutput):
        """DSP 进程 → UI 进程：发送控制输出。"""
        msg = Message(msg_type=MsgType.CONTROL, payload=output)
        self.control_queue.put(msg)

    def send_command(self, cmd: UICommand):
        """UI 进程 → DSP 进程：发送控制指令。"""
        msg = Message(msg_type=MsgType.UI_CMD, payload=cmd)
        self.command_queue.put(msg)

    def send_status(self, update: StatusUpdate):
        """任意进程 → 任意进程：发送状态更新。"""
        msg = Message(msg_type=MsgType.STATUS, payload=update)
        self.status_queue.put(msg)

    # ═══════════════════════════════════════════════════════════
    # 非阻塞接收
    # ═══════════════════════════════════════════════════════════

    def try_recv(self, queue: Queue, timeout: float = 0.001):
        """
        非阻塞尝试从队列获取消息。

        Returns
        -------
        msg : Message or None
            若有消息则返回，否则返回 None。
        """
        try:
            return queue.get(timeout=timeout)
        except Exception:
            return None

    # ═══════════════════════════════════════════════════════════
    # 关闭 / 清理
    # ═══════════════════════════════════════════════════════════

    def close_all(self, timeout: float = 2.0):
        """
        优雅关闭所有 IPC 通道。

        1. 向各队列发送 SHUTDOWN 哨兵，通知子进程退出
        2. 清理所有已分配的共享内存
        """
        shutdown_msg = Message(msg_type=MsgType.SHUTDOWN)

        queues = [
            self.eeg_queue, self.eeg_vis_queue,
            self.feature_queue, self.fit_queue,
            self.control_queue, self.command_queue,
            self.status_queue,
        ]

        for q in queues:
            try:
                q.put_nowait(shutdown_msg)
            except Exception:
                pass

        # 清理共享内存
        with self._shm_lock:
            for shm_name, shm in self._shm_pool.items():
                release_eeg_shm(shm)
            self._shm_pool.clear()

    def release_shm(self, shm_name: str):
        """
        读取完成后释放单个共享内存块。
        DSP 进程在成功读取 EEG 数据后应调用此方法。
        """
        with self._shm_lock:
            shm = self._shm_pool.pop(shm_name, None)
        if shm is not None:
            release_eeg_shm(shm)

    def force_cleanup_shm(self):
        """强制清理所有已知共享内存（进程崩溃恢复时使用）。"""
        with self._shm_lock:
            for shm_name, shm in list(self._shm_pool.items()):
                release_eeg_shm(shm)
            self._shm_pool.clear()
