
"""
模块 3：标定实验状态机与曲线模型拟合（插件式）。

标定范式：
  静息态 (5分钟) → 6个难度等级 × [任务(2分钟) + 休息(1分钟)]
  最终提取 7 个基准散点 (X=难度, Y=脑特征均值)

拟合模型插件（5种）：
  - SkewNormal : 偏正态分布 — 适合脑负荷非对称曲线
  - Sigmoid    : S型曲线 — 适合注意力-难度关系
  - Exponential : 指数衰减 — 适合疲劳曲线
  - Gaussian   : 高斯分布 — 适合局部最优工作点
  - Linear     : 线性下降 — 适合简单线性关系

拟合鲁棒性：
  - scipy.optimize.curve_fit + 合理参数边界 (bounds)
  - 异常捕获，避免 7 点过拟合或算法发散
  - R² 评估拟合优度
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import skewnorm
import logging
from enum import Enum, auto
from typing import Dict, Any, Optional, List, Tuple

from core.plugin_base import FittingModel, register_plugin, plugin_registry
from core.ipc import CalibrationPoint, FitResult

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 标定实验状态机
# ═══════════════════════════════════════════════════════════════

class CalibrationPhase(Enum):
    """标定实验阶段"""
    IDLE = auto()             # 未启动
    RESTING = auto()          # 静息态采集
    TASK_RUNNING = auto()     # 任务执行中
    REST_BETWEEN = auto()     # 任务间休息
    COMPLETED = auto()        # 标定完成


class CalibrationStateMachine:
    """
    自动化标定实验状态机。

    范式流程：
      [静息态 5min] → [Lv1(2min) → 休息(1min)] → ... → [LvN(2min)]
      采集 N+1 个散点 (含静息基线点)。

    Usage:
        sm = CalibrationStateMachine(config)
        sm.start()
        while not sm.is_completed():
            msg = sm.tick(dt, current_feature)
            if msg:
                print(msg)
    """

    def __init__(self, rest_duration: float = 300.0,
                 task_levels: int = 6,
                 task_duration: float = 120.0,
                 rest_between: float = 60.0,
                 difficulty_range: Tuple[float, float] = (1.0, 100.0)):
        self.rest_duration = rest_duration
        self.task_levels = task_levels
        self.task_duration = task_duration
        self.rest_between = rest_between
        self.difficulty_range = difficulty_range

        self.phase: CalibrationPhase = CalibrationPhase.IDLE
        self.current_level: int = 0           # 当前难度等级 (0=静息, 1~N)
        self.phase_elapsed: float = 0.0       # 当前阶段已用时间 (秒)
        self.collected_points: List[CalibrationPoint] = []

        # 难度等级列表（在范围内均匀分布）
        self.difficulty_levels = np.linspace(
            difficulty_range[0], difficulty_range[1], task_levels
        )
        self._feature_accumulator: List[float] = []   # 当前阶段特征累积
        self._status_callback: Optional[callable] = None

    @property
    def progress(self) -> float:
        """标定整体进度 (0.0 ~ 1.0)。"""
        if self.phase == CalibrationPhase.IDLE:
            return 0.0
        if self.phase == CalibrationPhase.COMPLETED:
            return 1.0

        total_duration = (
            self.rest_duration +
            self.task_levels * (self.task_duration + self.rest_between)
        )
        elapsed_total = self.phase_elapsed
        if self.phase == CalibrationPhase.RESTING:
            pass  # elapsed = phase_elapsed
        else:
            elapsed_total += self.rest_duration
            completed_levels = self.current_level - 1
            elapsed_total += completed_levels * (self.task_duration + self.rest_between)
            if self.phase == CalibrationPhase.REST_BETWEEN:
                elapsed_total += self.task_duration

        return min(elapsed_total / max(total_duration, 1.0), 1.0)

    def set_status_callback(self, cb: callable):
        """设置状态更新回调。"""
        self._status_callback = cb

    def start(self):
        """启动标定实验 → 进入静息态。"""
        self.phase = CalibrationPhase.RESTING
        self.phase_elapsed = 0.0
        self.current_level = 0
        self.collected_points.clear()
        self._feature_accumulator.clear()
        logger.info("标定实验启动: 进入静息态。")

    def tick(self, dt: float, current_feature_value: float) -> Optional[str]:
        """
        状态机更新（每控制周期调用一次）。

        Parameters
        ----------
        dt : float
            距上次更新的时间间隔 (秒)。
        current_feature_value : float
            当前脑特征值（用于累积平均）。

        Returns
        -------
        status_message : str or None
            UI 状态栏消息。
        """
        if self.phase in (CalibrationPhase.IDLE, CalibrationPhase.COMPLETED):
            return None

        self.phase_elapsed += dt
        self._feature_accumulator.append(current_feature_value)

        if self.phase == CalibrationPhase.RESTING:
            return self._handle_resting()

        elif self.phase == CalibrationPhase.TASK_RUNNING:
            return self._handle_task()

        elif self.phase == CalibrationPhase.REST_BETWEEN:
            return self._handle_rest_between()

        return None

    def _handle_resting(self) -> Optional[str]:
        """处理静息态阶段。"""
        if self.phase_elapsed >= self.rest_duration:
            mean_feature = float(np.mean(self._feature_accumulator)) if self._feature_accumulator else 0.0
            self._record_point(difficulty=0.0, value=mean_feature, level=0)
            self._start_next_task()
            msg = "静息基线已记录，开始难度等级 1。"
            if self._status_callback:
                self._status_callback(self.phase, 1, msg)
            return msg
        return None

    def _handle_task(self) -> Optional[str]:
        """处理任务执行阶段。"""
        if self.phase_elapsed >= self.task_duration:
            mean_feature = float(np.mean(self._feature_accumulator)) if self._feature_accumulator else 0.0
            difficulty = self.difficulty_levels[self.current_level - 1]
            self._record_point(difficulty=difficulty, value=mean_feature, level=self.current_level)

            logger.info(
                f"难度等级 {self.current_level} 完成 "
                f"(难度={difficulty:.1f}, 特征均值={mean_feature:.4f})"
            )

            if self.current_level >= self.task_levels:
                self.phase = CalibrationPhase.COMPLETED
                msg = "全部标定实验完成！请进行模型拟合。"
                if self._status_callback:
                    self._status_callback(self.phase, self.current_level, msg)
                return msg
            else:
                self.phase = CalibrationPhase.REST_BETWEEN
                self.phase_elapsed = 0.0
                self._feature_accumulator.clear()
                msg = f"等级 {self.current_level} 完成，进入休息阶段。"
                if self._status_callback:
                    self._status_callback(self.phase, self.current_level, msg)
                return msg
        return None

    def _handle_rest_between(self) -> Optional[str]:
        """处理任务间休息阶段。"""
        if self.phase_elapsed >= self.rest_between:
            self._start_next_task()
            msg = f"休息结束，开始难度等级 {self.current_level}。"
            if self._status_callback:
                self._status_callback(self.phase, self.current_level, msg)
            return msg
        return None

    def _start_next_task(self):
        self.current_level += 1
        self.phase = CalibrationPhase.TASK_RUNNING
        self.phase_elapsed = 0.0
        self._feature_accumulator.clear()

    def _record_point(self, difficulty: float, value: float, level: int):
        self.collected_points.append(CalibrationPoint(
            difficulty=difficulty,
            feature_mean=value,
            level=level,
        ))

    def get_points_for_fitting(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取用于拟合的 (X, Y) 数组。"""
        if not self.collected_points:
            return np.array([]), np.array([])
        x = np.array([p.difficulty for p in self.collected_points])
        y = np.array([p.feature_mean for p in self.collected_points])
        return x, y

    def is_completed(self) -> bool:
        return self.phase == CalibrationPhase.COMPLETED

    def reset(self):
        self.phase = CalibrationPhase.IDLE
        self.phase_elapsed = 0.0
        self.current_level = 0
        self.collected_points.clear()
        self._feature_accumulator.clear()


# ═══════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════

def _compute_r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算拟合优度 R² = 1 - SSR / SST。"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _make_x_curve(x: np.ndarray, n_points: int = 200) -> np.ndarray:
    """生成平滑曲线的 X 坐标。"""
    if len(x) < 2:
        return np.linspace(0, 100, n_points)
    margin = (np.max(x) - np.min(x)) * 0.1
    return np.linspace(np.min(x) - margin, np.max(x) + margin, n_points)


# ═══════════════════════════════════════════════════════════════
# 拟合模型插件 (5 种)
# ═══════════════════════════════════════════════════════════════

# ------------------- 1. 偏正态分布 -------------------

@register_plugin("fitting_model", "skew_normal")
class SkewNormalModel(FittingModel):
    """
    偏正态分布拟合 —— 适用于脑负荷曲线的非对称形态。

    模型: y = amplitude * skewnorm.pdf(x, skewness, loc, scale) + offset
    """

    @property
    def name(self) -> str:
        return "skew_normal"

    @staticmethod
    def _func(x, amplitude, skewness, loc, scale, offset):
        return amplitude * skewnorm.pdf(x, skewness, loc, scale) + offset

    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) < 3:
            return self._empty(x, y)

        x_range = np.max(x) - np.min(x)
        y_range = np.max(y) - np.min(y)
        x_margin = max(x_range * 0.1, 0.1)
        y_margin = max(y_range * 0.2, 0.1)
        scale_min = max(x_range * 0.01, 0.5)

        bounds = (
            [0.0, -10.0, np.min(x) - x_margin, scale_min, np.min(y) - y_margin],
            [y_range * 5.0, 10.0, np.max(x) + x_range * 0.5, x_range * 0.5, np.max(y) + y_margin],
        )
        p0 = [y_range * 0.8, 0.0, np.median(x), x_range * 0.15, np.min(y)]

        try:
            popt, _ = curve_fit(self._func, x, y, p0=p0, bounds=bounds, maxfev=10000)
        except (RuntimeError, ValueError) as e:
            logger.warning(f"SkewNormal 拟合不收敛: {e}")
            return self._empty(x, y)

        return self._build_result(x, y, popt, ["amplitude", "skewness", "location", "scale", "offset"])

    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = params or self._last_params
        return self._func(x, p["amplitude"], p["skewness"], p["location"], p["scale"], p["offset"])

    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """
        最优状态 = 峰值偏移
        Target = MAX_Y - 0.1 × (MAX_Y - BASE_Y)
        """
        p = params or self._last_params
        x_curve = np.linspace(
            p["location"] - p["scale"] * 3,
            p["location"] + p["scale"] * 3,
            500,
        )
        y_curve = self._func(x_curve, p["amplitude"], p["skewness"],
                             p["location"], p["scale"], p["offset"])
        max_y = float(np.max(y_curve))
        base_y = float(y_curve[0])
        return max_y - 0.1 * (max_y - base_y)

    def _build_result(self, x, y, popt, param_names):
        params_dict = dict(zip(param_names, popt))
        y_pred = self._func(x, *popt)
        r2 = _compute_r_squared(y, y_pred)
        x_curve = _make_x_curve(x)
        y_curve = self._func(x_curve, *popt)
        optimal = self.compute_optimal(params_dict)
        self._last_params = params_dict
        return {
            "params": params_dict, "r_squared": r2,
            "curve_x": x_curve, "curve_y": y_curve,
            "scatter_x": x, "scatter_y": y,
            "optimal_state": optimal,
        }

    def _empty(self, x, y=None):
        return {
            "params": {"amplitude": 1, "skewness": 0, "location": 50, "scale": 15, "offset": 0},
            "r_squared": 0.0,
            "curve_x": np.linspace(0, 100, 200), "curve_y": np.zeros(200),
            "scatter_x": x, "scatter_y": y if y is not None else np.zeros_like(x),
            "optimal_state": 50.0,
        }


# ------------------- 2. Sigmoid -------------------

@register_plugin("fitting_model", "sigmoid")
class SigmoidModel(FittingModel):
    """
    Sigmoid 拟合 —— 适合注意力-难度间的 S 型饱和关系。

    模型: y = A / (1 + exp(-k × (x - x0))) + offset
    """

    @property
    def name(self) -> str:
        return "sigmoid"

    @staticmethod
    def _func(x, A, k, x0, offset):
        return A / (1.0 + np.exp(-k * (x - x0))) + offset

    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) < 3:
            return self._empty(x, y)

        y_range = max(np.max(y) - np.min(y), 0.1)
        x_span = np.max(x) - np.min(x)
        bounds = (
            [-y_range * 3, -0.5, np.min(x) - x_span * 0.5, np.min(y) - y_range],
            [y_range * 3, 0.5, np.max(x) + x_span * 0.5, np.max(y) + y_range],
        )
        # 判断趋势：Y 随 X 上升还是下降
        dir_sign = 1 if (y[-1] >= y[0]) else -1
        p0 = [dir_sign * y_range, 0.05, np.median(x), np.min(y)]

        try:
            popt, _ = curve_fit(self._func, x, y, p0=p0, bounds=bounds, maxfev=10000)
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Sigmoid 拟合不收敛: {e}")
            return self._empty(x, y)

        return self._build_result(x, y, popt, ["A", "k", "x0", "offset"])

    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = params or self._last_params
        return self._func(x, p["A"], p["k"], p["x0"], p["offset"])

    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """Sigmoid 拐点 (导数最大处) = x0，拐点处 y = A/2 + offset。"""
        p = params or self._last_params
        return p["A"] / 2.0 + p["offset"]

    def _build_result(self, x, y, popt, param_names):
        params_dict = dict(zip(param_names, popt))
        y_pred = self._func(x, *popt)
        r2 = _compute_r_squared(y, y_pred)
        x_curve = _make_x_curve(x)
        y_curve = self._func(x_curve, *popt)
        optimal = self.compute_optimal(params_dict)
        self._last_params = params_dict
        return {
            "params": params_dict, "r_squared": r2,
            "curve_x": x_curve, "curve_y": y_curve,
            "scatter_x": x, "scatter_y": y,
            "optimal_state": optimal,
        }

    def _empty(self, x, y=None):
        return {
            "params": {"A": 1, "k": 0.05, "x0": 50, "offset": 0},
            "r_squared": 0.0,
            "curve_x": np.linspace(0, 100, 200), "curve_y": np.zeros(200),
            "scatter_x": x, "scatter_y": y if y is not None else np.zeros_like(x),
            "optimal_state": 0.5,
        }


# ------------------- 3. 指数衰减 -------------------

@register_plugin("fitting_model", "exponential")
class ExponentialDecayModel(FittingModel):
    """
    指数衰减拟合 —— 适合疲劳/适应曲线。

    模型: y = A × exp(-λ × x) + offset
    """

    @property
    def name(self) -> str:
        return "exponential"

    @staticmethod
    def _func(x, A, lam, offset):
        return A * np.exp(-lam * x) + offset

    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) < 3:
            return self._empty(x, y)

        y_range = max(np.max(y) - np.min(y), 0.1)
        bounds = (
            [-y_range * 3, 1e-6, np.min(y) - y_range],
            [y_range * 3, 0.5, np.max(y) + y_range],
        )
        a0 = y_range if (y[-1] < y[0]) else -y_range
        p0 = [a0, 0.02, np.mean(y)]

        try:
            popt, _ = curve_fit(self._func, x, y, p0=p0, bounds=bounds, maxfev=10000)
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Exponential 拟合不收敛: {e}")
            return self._empty(x, y)

        return self._build_result(x, y, popt, ["A", "lambda", "offset"])

    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = params or self._last_params
        return self._func(x, p["A"], p["lambda"], p["offset"])

    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """衰减模型：初始值为最优（x 最小时 y 最大）。"""
        p = params or self._last_params
        return p.get("A", 1.0) + p.get("offset", 0.0)

    def _build_result(self, x, y, popt, param_names):
        params_dict = dict(zip(param_names, popt))
        y_pred = self._func(x, *popt)
        r2 = _compute_r_squared(y, y_pred)
        x_curve = _make_x_curve(x)
        y_curve = self._func(x_curve, *popt)
        optimal = self.compute_optimal(params_dict)
        self._last_params = params_dict
        return {
            "params": params_dict, "r_squared": r2,
            "curve_x": x_curve, "curve_y": y_curve,
            "scatter_x": x, "scatter_y": y,
            "optimal_state": optimal,
        }

    def _empty(self, x, y=None):
        return {
            "params": {"A": 1, "lambda": 0.01, "offset": 0},
            "r_squared": 0.0,
            "curve_x": np.linspace(0, 100, 200), "curve_y": np.zeros(200),
            "scatter_x": x, "scatter_y": y if y is not None else np.zeros_like(x),
            "optimal_state": 1.0,
        }


# ------------------- 4. 高斯分布 -------------------

@register_plugin("fitting_model", "gaussian")
class GaussianModel(FittingModel):
    """
    高斯分布拟合 —— 适合存在局部最优工作点的脑状态曲线。

    模型: y = A × exp(-(x - mu)² / (2 × sigma²)) + offset
    """

    @property
    def name(self) -> str:
        return "gaussian"

    @staticmethod
    def _func(x, A, mu, sigma, offset):
        return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + offset

    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) < 3:
            return self._empty(x, y)

        y_range = max(np.max(y) - np.min(y), 0.1)
        x_span = max(np.max(x) - np.min(x), 1.0)
        sigma_min = max(x_span * 0.03, 0.5)
        bounds = (
            [-y_range * 3, np.min(x) - x_span * 0.2, sigma_min, np.min(y) - y_range],
            [y_range * 3, np.max(x) + x_span * 0.2, x_span * 0.6, np.max(y) + y_range],
        )
        p0 = [y_range, np.median(x), x_span * 0.2, np.min(y)]

        try:
            popt, _ = curve_fit(self._func, x, y, p0=p0, bounds=bounds, maxfev=10000)
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Gaussian 拟合不收敛: {e}")
            return self._empty(x, y)

        return self._build_result(x, y, popt, ["A", "mu", "sigma", "offset"])

    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = params or self._last_params
        return self._func(x, p["A"], p["mu"], p["sigma"], p["offset"])

    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """高斯峰值处 = mu 处 y = A + offset。"""
        p = params or self._last_params
        return p.get("A", 1.0) + p.get("offset", 0.0)

    def _build_result(self, x, y, popt, param_names):
        params_dict = dict(zip(param_names, popt))
        y_pred = self._func(x, *popt)
        r2 = _compute_r_squared(y, y_pred)
        x_curve = _make_x_curve(x)
        y_curve = self._func(x_curve, *popt)
        optimal = self.compute_optimal(params_dict)
        self._last_params = params_dict
        return {
            "params": params_dict, "r_squared": r2,
            "curve_x": x_curve, "curve_y": y_curve,
            "scatter_x": x, "scatter_y": y,
            "optimal_state": optimal,
        }

    def _empty(self, x, y=None):
        return {
            "params": {"A": 1, "mu": 50, "sigma": 15, "offset": 0},
            "r_squared": 0.0,
            "curve_x": np.linspace(0, 100, 200), "curve_y": np.zeros(200),
            "scatter_x": x, "scatter_y": y if y is not None else np.zeros_like(x),
            "optimal_state": 1.0,
        }


# ------------------- 5. 线性 -------------------

@register_plugin("fitting_model", "linear")
class LinearModel(FittingModel):
    """
    线性模型 —— y = a × x + b。

    适用于脑状态与难度之间需要线性映射的简单场景。
    """

    @property
    def name(self) -> str:
        return "linear"

    @staticmethod
    def _func(x, a, b):
        return a * x + b

    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) < 2:
            return self._empty(x, y)

        # 先用 polyfit 得到初值
        a0, b0 = np.polyfit(x, y, 1)
        bounds = ([-np.inf, -np.inf], [np.inf, np.inf])
        p0 = [a0, b0]

        try:
            popt, _ = curve_fit(self._func, x, y, p0=p0, bounds=bounds, maxfev=10000)
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Linear 拟合不收敛: {e}")
            return self._empty(x, y)

        return self._build_result(x, y, popt, ["a", "b"])

    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = params or self._last_params
        return self._func(x, p["a"], p["b"])

    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """线性模型无极值，返回中点预测值。"""
        p = params or self._last_params
        return self._func(50.0, p["a"], p["b"])

    def _build_result(self, x, y, popt, param_names):
        params_dict = dict(zip(param_names, popt))
        y_pred = self._func(x, *popt)
        r2 = _compute_r_squared(y, y_pred)
        x_curve = _make_x_curve(x)
        y_curve = self._func(x_curve, *popt)
        optimal = self.compute_optimal(params_dict)
        self._last_params = params_dict
        return {
            "params": params_dict, "r_squared": r2,
            "curve_x": x_curve, "curve_y": y_curve,
            "scatter_x": x, "scatter_y": y,
            "optimal_state": optimal,
        }

    def _empty(self, x, y=None):
        return {
            "params": {"a": 0, "b": 0},
            "r_squared": 0.0,
            "curve_x": np.linspace(0, 100, 200), "curve_y": np.zeros(200),
            "scatter_x": x, "scatter_y": y if y is not None else np.zeros_like(x),
            "optimal_state": 0.0,
        }


# ═══════════════════════════════════════════════════════════════
# 拟合执行器
# ═══════════════════════════════════════════════════════════════

def run_fitting(model_name: str, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """
    使用指定模型对标定数据进行拟合。

    Parameters
    ----------
    model_name : str
        注册的拟合模型名称 (skew_normal / sigmoid / exponential / gaussian / linear)。
    x, y : np.ndarray
        标定散点坐标。

    Returns
    -------
    result : Dict[str, Any]
        拟合结果字典。
    """
    model = plugin_registry.create("fitting_model", model_name)
    logger.info(f"执行拟合: model={model_name}, n_points={len(x)}")
    return model.fit(x, y)


def build_fit_result(model_name: str, fit_data: Dict[str, Any]) -> FitResult:
    """
    将原始拟合结果字典转换为 FitResult 消息对象。

    Parameters
    ----------
    model_name : str
    fit_data : Dict

    Returns
    -------
    FitResult
    """
    return FitResult(
        model_name=model_name,
        params=fit_data.get("params", {}),
        r_squared=fit_data.get("r_squared", 0.0),
        x_curve=fit_data.get("curve_x", np.array([])),
        y_curve=fit_data.get("curve_y", np.array([])),
        scatter_x=fit_data.get("scatter_x", np.array([])),
        scatter_y=fit_data.get("scatter_y", np.array([])),
        optimal_state=fit_data.get("optimal_state", 50.0),
        optimal_difficulty=50.0,
    )
