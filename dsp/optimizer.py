
"""
模块 4：最优脑状态设定与模型自适应更新。

功能：
  1. 基准映射：根据标定曲线计算"期望脑状态 (Target State)"
  2. 在线学习：滑动窗口 + EMA → 周期性重拟合 → 动态更新 Target State

核心流程：
  Offline: 标定散点 → fit → baseline Target State
  Online:  实时样本 → EMA 平滑 → 滑动窗口 → 每2分钟 refit → 更新 Target State
"""

import numpy as np
import time
import logging
import threading
from collections import deque
from typing import Dict, Any, Optional, Callable, List

from core.plugin_base import FittingModel, plugin_registry
from config import OnlineLearningConfig

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 在线学习器
# ═══════════════════════════════════════════════════════════════

class OnlineLearner:
    """
    在线学习管理器 —— 滑动窗口 + EMA 策略。

    机制：
      1. 维护定长滑动窗口 (maxlen=window_size)，存放 (X, Y) 样本
      2. Y 值先经 EMA 平滑再入窗口，抑制单点噪声
      3. 每 refit_interval_s 触发一次重拟合
      4. 重拟合后通知回调（如 UI 更新拟合曲线）
    """

    def __init__(self, config: OnlineLearningConfig, model: FittingModel):
        self.config = config
        self.model = model
        self._samples_x: deque[float] = deque(maxlen=config.window_size)
        self._samples_y: deque[float] = deque(maxlen=config.window_size)
        self._ema_y: Optional[float] = None         # 当前 EMA 值
        self._lock = threading.Lock()
        self._last_fit_time: float = 0.0
        self._current_params: Dict[str, Any] = {}
        self._current_optimal: float = 50.0
        self._callbacks: List[Callable] = []
        self._fit_count: int = 0

    def add_sample(self, x: float, y: float):
        """
        添加新的 (X=难度, Y=脑状态) 样本。

        Y 值经 EMA 平滑后入窗口。
        """
        with self._lock:
            if self._ema_y is None:
                self._ema_y = y
            else:
                alpha = self.config.ema_alpha
                self._ema_y = alpha * y + (1.0 - alpha) * self._ema_y

            self._samples_x.append(x)
            self._samples_y.append(self._ema_y)

    def should_refit(self) -> bool:
        """判断是否满足重拟合条件。"""
        if not self.config.enable_online_learning:
            return False
        if len(self._samples_x) < 3:
            return False
        elapsed = time.time() - self._last_fit_time
        return elapsed >= self.config.refit_interval_s

    def refit(self) -> Optional[Dict[str, Any]]:
        """
        使用当前窗口样本触发重拟合。

        Returns
        -------
        result : Dict or None
        """
        with self._lock:
            if len(self._samples_x) < 3:
                return None
            x = np.array(self._samples_x, dtype=np.float64)
            y = np.array(self._samples_y, dtype=np.float64)

        logger.info(f"在线重拟合 #{self._fit_count + 1}: {len(x)} 个样本")
        result = self.model.fit(x, y)

        if result.get("r_squared", -1.0) >= 0.0:
            self._current_params = result["params"]
            self._current_optimal = result["optimal_state"]
            self._last_fit_time = time.time()
            self._fit_count += 1

            # 通知所有回调
            for cb in self._callbacks:
                try:
                    cb(result)
                except Exception:
                    logger.exception("在线学习回调异常")
        else:
            logger.warning("在线重拟合 R² < 0，保留上一轮参数。")

        return result

    def get_current_params(self) -> Dict[str, Any]:
        return self._current_params.copy()

    def get_optimal_state(self) -> float:
        return self._current_optimal

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples_x)

    @property
    def fit_count(self) -> int:
        return self._fit_count

    def register_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """注册重拟合完成回调。"""
        self._callbacks.append(callback)

    def get_window_data(self) -> tuple:
        """获取当前窗口数据 (用于调试/可视化)。"""
        with self._lock:
            return (
                np.array(self._samples_x, dtype=np.float64),
                np.array(self._samples_y, dtype=np.float64),
            )

    def reset(self):
        with self._lock:
            self._samples_x.clear()
            self._samples_y.clear()
            self._ema_y = None
            self._current_params = {}
            self._current_optimal = 50.0
            self._fit_count = 0
        logger.info("在线学习器已重置。")


# ═══════════════════════════════════════════════════════════════
# 最优脑状态管理器
# ═══════════════════════════════════════════════════════════════

class OptimalStateManager:
    """
    最优脑状态管理器。

    统一管理离线基线映射与在线自适应更新，对外提供单一接口：
      get_target_state() → 总是返回最新的 Target State。

    工作流:
      标定完成 → set_baseline(fit_result)
      闭环运行 → add_online_sample(difficulty, brain_state)
               → update()  (每周期调用，内部判断是否触发 refit)
               → get_target_state()  (控制误差计算用)
    """

    def __init__(self, online_config: OnlineLearningConfig):
        self._online_config = online_config
        self._baseline_target: Optional[float] = None
        self._current_target: float = 50.0
        self._model: Optional[FittingModel] = None
        self._online_learner: Optional[OnlineLearner] = None
        self._lock = threading.Lock()
        self._target_history: deque[tuple] = deque(maxlen=100)  # (ts, value)

    # ——— 离线基线 ———

    def set_baseline(self, fit_result: Dict[str, Any], model: FittingModel):
        """
        标定完成后设置基线 Target State。

        Parameters
        ----------
        fit_result : Dict
            离线拟合结果。
        model : FittingModel
            使用的拟合模型实例。
        """
        with self._lock:
            self._baseline_target = fit_result.get("optimal_state", 50.0)
            self._current_target = self._baseline_target
            self._model = model

            # 初始化在线学习器
            self._online_learner = OnlineLearner(self._online_config, model)

            # 将离线标定点注入作为初始窗口样本
            scatter_x = fit_result.get("scatter_x", np.array([]))
            scatter_y = fit_result.get("scatter_y", np.array([]))
            for x, y in zip(scatter_x, scatter_y):
                self._online_learner.add_sample(float(x), float(y))

            self._record_target()
            logger.info(
                f"基线 Target State: {self._baseline_target:.4f} "
                f"(模型: {model.name})"
            )

    # ——— 在线更新 ———

    def add_online_sample(self, difficulty: float, brain_state: float):
        """闭环运行中添加实时 (难度, 脑状态) 样本。"""
        if self._online_learner is not None:
            self._online_learner.add_sample(difficulty, brain_state)

    def update(self) -> Optional[Dict[str, Any]]:
        """
        检查并触发在线重拟合，更新 Target State。

        Returns
        -------
        result : Dict or None
            重拟合结果；若本次未触发则返回 None。
        """
        if self._online_learner is None:
            return None
        if not self._online_learner.should_refit():
            return None

        result = self._online_learner.refit()
        if result is not None:
            with self._lock:
                old_target = self._current_target
                self._current_target = result.get("optimal_state", self._current_target)
            self._record_target()
            delta = self._current_target - old_target
            logger.info(
                f"Target State 更新: {old_target:.4f} → {self._current_target:.4f} "
                f"(Δ={delta:+.4f})"
            )
        return result

    def force_refit(self) -> Optional[Dict[str, Any]]:
        """手动触发重拟合（忽略时间间隔限制）。"""
        if self._online_learner is None:
            return None
        result = self._online_learner.refit()
        if result is not None:
            with self._lock:
                self._current_target = result.get("optimal_state", self._current_target)
            self._record_target()
        return result

    # ——— 查询 ———

    def get_target_state(self) -> float:
        """获取当前有效的 Target State。"""
        with self._lock:
            return self._current_target

    def get_baseline_target(self) -> Optional[float]:
        """获取离线标定的基线 Target State。"""
        return self._baseline_target

    def get_target_drift(self) -> float:
        """
        获取 Target State 相对于基线的漂移量。

        Returns
        -------
        drift : float
            当前 Target - 基线 Target。
        """
        if self._baseline_target is None:
            return 0.0
        return self._current_target - self._baseline_target

    def get_target_history(self) -> List[tuple]:
        """获取 Target State 历史记录 [(timestamp, value), ...]."""
        return list(self._target_history)

    @property
    def online_sample_count(self) -> int:
        if self._online_learner is not None:
            return self._online_learner.sample_count
        return 0

    def _record_target(self):
        self._target_history.append((time.time(), self._current_target))

    # ——— 重置 ———

    def reset(self):
        with self._lock:
            self._baseline_target = None
            self._current_target = 50.0
            if self._online_learner is not None:
                self._online_learner.reset()
            self._online_learner = None
            self._model = None
            self._target_history.clear()
        logger.info("最优状态管理器已重置。")
