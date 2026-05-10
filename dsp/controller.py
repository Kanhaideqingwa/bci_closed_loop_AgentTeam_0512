
"""
模块 5：闭环控制算法引擎（插件式）。

控制器插件（4种）：
  - PIDController        : 位置式/增量式 PID（Anti-windup + 死区）
  - DiscretePIDController : 离散化 PID（关卡式游戏）
  - BayesianOptimizer    : 贝叶斯优化（长周期多参数回合制）
  - FuzzyController      : 模糊逻辑控制（Mamdani 推理 + 重心法去模糊化）

辅助模块：
  - TCPSender            : 非阻塞 TCP 指令下发
  - ClosedLoopEngine     : 闭环控制引擎（整合控制器+TCP+在线学习）
"""

import numpy as np
from scipy.special import expit
import logging
import socket
import threading
import time
from typing import Dict, List, Tuple, Optional

from core.plugin_base import Controller, register_plugin, plugin_registry
from core.ipc import ControlOutput

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 1. PID 控制器（位置式/增量式 + Anti-windup + 死区）
# ═══════════════════════════════════════════════════════════════

@register_plugin("controller", "PID")
class PIDController(Controller):
    """
    标准 PID 控制器。

    支持两种模式：
      - 位置式: u(t) = Kp×e(t) + Ki×∫e(t)dt + Kd×de(t)/dt
      - 增量式: Δu(t) = Kp×(e(t)-e(t-1)) + Ki×e(t)×dt + Kd×(e(t)-2e(t-1)+e(t-2))/dt

    特性：
      - 积分限幅 (Anti-windup)：防止积分饱和
      - 输出死区：|error| < deadband 时不输出
      - 输出限幅：output_limit 限制控制量范围
    """

    def __init__(self, control_rate: float = 10.0,
                 kp: float = 0.5, ki: float = 0.05, kd: float = 0.1,
                 anti_windup: float = 5.0, deadband: float = 0.01,
                 output_limit: Tuple[float, float] = (-10.0, 10.0),
                 incremental: bool = True, **kwargs):
        super().__init__(control_rate, **kwargs)
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.anti_windup = anti_windup
        self.deadband = deadband
        self.output_limit = output_limit
        self.incremental = incremental

        # 内部状态
        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._prev2_error: float = 0.0   # 用于增量式
        self._last_output: float = 0.0    # 用于增量式
        self._initialized: bool = False

    @property
    def name(self) -> str:
        return "PID"

    def set_params(self, kp: float = None, ki: float = None, kd: float = None):
        """运行时动态调节 PID 参数。"""
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        logger.info(f"PID 参数更新: Kp={self.kp}, Ki={self.ki}, Kd={self.kd}")

    def get_components(self) -> Dict[str, float]:
        """返回上一次计算的 P/I/D 分量（用于 UI 显示）。"""
        return {
            "p_term": self._last_p,
            "i_term": self._last_i,
            "d_term": self._last_d,
            "integral": self._integral,
        }

    def step(self, error: float, dt: Optional[float] = None) -> float:
        if dt is None:
            dt = self.dt_default
        if dt <= 0:
            return 0.0

        # 死区检查
        if abs(error) < self.deadband:
            self._step_count += 1
            return 0.0 if self.incremental else self._last_output

        if self.incremental:
            u = self._step_incremental(error, dt)
        else:
            u = self._step_positional(error, dt)

        self._prev2_error = self._prev_error
        self._prev_error = error
        self._step_count += 1
        return u

    def _step_positional(self, error: float, dt: float) -> float:
        """位置式 PID。"""
        self._last_p = self.kp * error

        self._integral += error * dt
        self._integral = np.clip(self._integral, -self.anti_windup, self.anti_windup)
        self._last_i = self.ki * self._integral

        if not self._initialized:
            self._last_d = 0.0
            self._initialized = True
        else:
            self._last_d = self.kd * (error - self._prev_error) / dt

        u = self._last_p + self._last_i + self._last_d
        u = np.clip(u, self.output_limit[0], self.output_limit[1])
        self._last_output = float(u)
        return self._last_output

    def _step_incremental(self, error: float, dt: float) -> float:
        """增量式 PID。"""
        self._last_p = self.kp * (error - self._prev_error)

        self._integral += error * dt
        self._integral = np.clip(self._integral, -self.anti_windup, self.anti_windup)
        self._last_i = self.ki * error * dt

        if not self._initialized:
            self._last_d = 0.0
            self._initialized = True
        else:
            self._last_d = self.kd * (error - 2 * self._prev_error + self._prev2_error) / dt

        delta_u = self._last_p + self._last_i + self._last_d
        delta_u = np.clip(delta_u, self.output_limit[0], self.output_limit[1])
        self._last_output += delta_u
        return float(delta_u)

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev2_error = 0.0
        self._last_output = 0.0
        self._initialized = False
        self._last_p = self._last_i = self._last_d = 0.0
        self._step_count = 0


# ═══════════════════════════════════════════════════════════════
# 2. 离散 PID 控制器（关卡式游戏）
# ═══════════════════════════════════════════════════════════════

@register_plugin("controller", "DiscretePID")
class DiscretePIDController(Controller):
    """
    离散 PID 控制器 —— 将连续控制量量化到有限离散等级。

    适用于关卡式游戏：输出为离散难度跳变值。
    例: num_levels=10 → 输出在 {-5, -4, ..., 0, ..., +4, +5} 之间。
    """

    def __init__(self, control_rate: float = 10.0,
                 kp: float = 0.5, ki: float = 0.05, kd: float = 0.1,
                 anti_windup: float = 5.0, deadband: float = 0.01,
                 num_levels: int = 10, output_step: float = 1.0, **kwargs):
        super().__init__(control_rate, **kwargs)
        self._inner_pid = PIDController(
            control_rate=control_rate,
            kp=kp, ki=ki, kd=kd,
            anti_windup=anti_windup, deadband=deadband,
            output_limit=(-num_levels * output_step / 2, num_levels * output_step / 2),
            incremental=True,
        )
        self.num_levels = num_levels
        self.output_step = output_step

    @property
    def name(self) -> str:
        return "DiscretePID"

    def set_params(self, kp=None, ki=None, kd=None):
        self._inner_pid.set_params(kp, ki, kd)

    def step(self, error: float, dt: Optional[float] = None) -> float:
        if dt is None:
            dt = self.dt_default
        continuous = self._inner_pid.step(error, dt)
        # 量化: 四舍五入到最近的 step
        discrete = self.output_step * round(continuous / self.output_step)
        half_range = self.num_levels * self.output_step / 2
        discrete = np.clip(discrete, -half_range, half_range)
        self._step_count += 1
        return float(discrete)

    def reset(self):
        self._inner_pid.reset()
        self._step_count = 0


# ═══════════════════════════════════════════════════════════════
# 3. 贝叶斯优化器
# ═══════════════════════════════════════════════════════════════

@register_plugin("controller", "Bayesian")
class BayesianOptimizer(Controller):
    """
    基于高斯过程的贝叶斯优化器。

    适用于长周期、多参数游戏的回合制难度寻优。
    使用 RBF 核 + UCB 采集函数，在探索 (Exploration) 与利用 (Exploitation) 间平衡。

    优化目标: 最小化 |error| = |target - actual|
    """

    def __init__(self, control_rate: float = 10.0,
                 param_bounds: Tuple[float, float] = (1.0, 100.0),
                 n_iter: int = 20, kappa: float = 2.576,
                 length_scale: float = 15.0, noise: float = 1e-3, **kwargs):
        super().__init__(control_rate, **kwargs)
        self.param_bounds = param_bounds
        self.n_iter = n_iter
        self.kappa = kappa
        self.length_scale = length_scale
        self.noise = noise

        # GP 训练数据
        self._X: List[float] = []
        self._y: List[float] = []
        self._best_x: Optional[float] = None
        self._best_y: Optional[float] = None
        self._last_suggestion: Optional[float] = None

    @property
    def name(self) -> str:
        return "Bayesian"

    def _rbf_kernel(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        """RBF (Squared Exponential) 核。"""
        # x1: (n1,), x2: (n2,) → result: (n1, n2)
        x1 = np.atleast_1d(x1).flatten()
        x2 = np.atleast_1d(x2).flatten()
        sq_dist = (x1[:, np.newaxis] - x2[np.newaxis, :]) ** 2
        return np.exp(-0.5 * sq_dist / (self.length_scale ** 2))

    def _gp_predict(self, x_train: np.ndarray, y_train: np.ndarray,
                    x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """高斯过程预测 → (mean, std)。"""
        x_train = np.atleast_1d(x_train).flatten()
        x_test = np.atleast_1d(x_test).flatten()
        n_train = len(x_train)

        K = self._rbf_kernel(x_train, x_train) + self.noise * np.eye(n_train)
        K_s = self._rbf_kernel(x_train, x_test)   # (n_train, n_test)
        K_ss = self._rbf_kernel(x_test, x_test) + self.noise * np.eye(len(x_test))

        try:
            K_inv = np.linalg.solve(K, np.eye(n_train))
            mu = K_s.T @ K_inv @ y_train
            sigma_sq = np.diag(K_ss - K_s.T @ K_inv @ K_s)
            sigma = np.sqrt(np.maximum(sigma_sq, 1e-12))
        except np.linalg.LinAlgError:
            mu = np.zeros(len(x_test))
            sigma = np.ones(len(x_test)) * self.param_bounds[1] * 0.5

        return mu, sigma

    def _acquisition_ucb(self, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """UCB: μ + κ×σ —— 最大化以平衡探索与利用。"""
        return mu + self.kappa * sigma

    def step(self, error: float, dt: Optional[float] = None) -> float:
        """
        贝叶斯优化单步。

        参数 error 应为目标函数值（我们想最小化 |error|）。
        返回值为建议的难度值（绝对量，非 Δ）。

        Returns
        -------
        suggested_difficulty : float
        """
        # 更新前一次的 y（目标函数值 = |error|）
        if len(self._X) > 0 and self._y:
            self._y[-1] = abs(error)

        self._step_count += 1

        if len(self._X) < 3:
            # 初始随机探索
            new_x = float(np.random.uniform(self.param_bounds[0], self.param_bounds[1]))
        else:
            x_train = np.array(self._X, dtype=np.float64).reshape(-1, 1)
            y_train = np.array(self._y, dtype=np.float64)

            # 候选点
            n_candidates = 200
            x_candidates = np.linspace(
                self.param_bounds[0], self.param_bounds[1], n_candidates
            ).reshape(-1, 1)

            mu, sigma = self._gp_predict(x_train, y_train, x_candidates)
            ucb = self._acquisition_ucb(mu, sigma)
            new_x = float(x_candidates.flatten()[np.argmax(ucb)])

            # 记录历史最佳
            best_idx = np.argmin(y_train)
            self._best_x = float(x_train.flatten()[best_idx])
            self._best_y = float(y_train.flatten()[best_idx])

        self._X.append(new_x)
        self._y.append(0.0)  # 占位，下一次 step 时更新
        self._last_suggestion = new_x
        return new_x

    def get_best(self) -> Tuple[Optional[float], Optional[float]]:
        """返回 (最佳参数, 最佳目标值)。"""
        if self._X and self._y:
            best_idx = np.argmin(self._y)
            return self._X[best_idx], self._y[best_idx]
        return self._best_x, self._best_y

    def reset(self):
        self._X.clear()
        self._y.clear()
        self._best_x = None
        self._best_y = None
        self._last_suggestion = None
        self._step_count = 0


# ═══════════════════════════════════════════════════════════════
# 4. 模糊逻辑控制器
# ═══════════════════════════════════════════════════════════════

@register_plugin("controller", "Fuzzy")
class FuzzyController(Controller):
    """
    基于 Mamdani 推理的模糊逻辑控制器。

    模糊集: NB, NM, NS, ZO, PS, PM, PB (7 级)
    隶属度函数: 对称三角形
    去模糊化: 重心法 (Center of Gravity)

    规则表 (反向调节 → 误差正大则大幅降难度):
      NB→PB, NM→PM, NS→PS, ZO→ZO, PS→NS, PM→NM, PB→NB
    """

    FUZZY_SETS = ["NB", "NM", "NS", "ZO", "PS", "PM", "PB"]
    N_SETS = 7

    def __init__(self, control_rate: float = 10.0,
                 error_range: Tuple[float, float] = (-1.0, 1.0),
                 output_range: Tuple[float, float] = (-10.0, 10.0),
                 rules: Optional[Dict[str, str]] = None, **kwargs):
        super().__init__(control_rate, **kwargs)
        self.error_range = error_range
        self.output_range = output_range

        # 隶属度函数中心点
        self._error_centers = np.linspace(error_range[0], error_range[1], self.N_SETS)
        self._output_centers = np.linspace(output_range[0], output_range[1], self.N_SETS)

        # 模糊规则（默认反向调节）
        self.rules = rules or {
            "NB": "PB", "NM": "PM", "NS": "PS",
            "ZO": "ZO", "PS": "NS", "PM": "NM", "PB": "NB",
        }

    @property
    def name(self) -> str:
        return "Fuzzy"

    @staticmethod
    def _triangular(x: float, center: float, width: float) -> float:
        """三角形隶属度。"""
        return max(0.0, 1.0 - abs(x - center) / (width / 2.0))

    def _fuzzify(self, value: float, centers: np.ndarray) -> Dict[str, float]:
        """精确值 → 模糊隶属度集合。"""
        width = centers[1] - centers[0]
        return {
            label: self._triangular(value, centers[i], width)
            for i, label in enumerate(self.FUZZY_SETS)
        }

    def _defuzzify(self, memberships: Dict[str, float],
                   centers: np.ndarray) -> float:
        """重心法 (CoG) 去模糊化。"""
        numerator = sum(
            mu * centers[i]
            for i, label in enumerate(self.FUZZY_SETS)
            for mu in [memberships.get(label, 0.0)]
        )
        denominator = sum(memberships.values())
        return float(numerator / denominator) if denominator > 1e-12 else 0.0

    def step(self, error: float, dt: Optional[float] = None) -> float:
        """
        模糊推理:
          1. 模糊化误差
          2. Mamdani 最小推理
          3. 重心法去模糊化
        """
        # 1. 模糊化
        err_memberships = self._fuzzify(error, self._error_centers)

        # 2. 规则推理 (max-min composition)
        out_memberships = {label: 0.0 for label in self.FUZZY_SETS}
        for err_label, err_mu in err_memberships.items():
            if err_mu > 0:
                out_label = self.rules.get(err_label, "ZO")
                out_memberships[out_label] = max(out_memberships[out_label], err_mu)

        # 3. 去模糊化
        u = self._defuzzify(out_memberships, self._output_centers)
        self._step_count += 1
        return float(u)

    def reset(self):
        self._step_count = 0


# ═══════════════════════════════════════════════════════════════
# TCP 指令发送器
# ═══════════════════════════════════════════════════════════════

class TCPSender:
    """
    非阻塞 TCP 指令发送器。

    将控制量以文本协议下发到游戏引擎或外部系统。
    协议格式: "<value>\n" （换行分隔的浮点数字符串）

    特性：
      - 惰性连接（首次 send 时建立）
      - 自动重连（连接断开后下次 send 自动重建）
      - 非阻塞（send 失败静默丢弃，不阻塞控制循环）
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 12345,
                 reconnect: bool = True, timeout: float = 0.05):
        self.host = host
        self.port = port
        self.reconnect = reconnect
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._send_count: int = 0
        self._fail_count: int = 0

    @property
    def connected(self) -> bool:
        return self._sock is not None

    @property
    def stats(self) -> Dict[str, int]:
        return {"sent": self._send_count, "failed": self._fail_count}

    def _connect(self) -> bool:
        """惰性连接。"""
        if self._sock is not None:
            return True
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            self._sock.connect((self.host, self.port))
            logger.info(f"TCP 已连接 {self.host}:{self.port}")
            return True
        except (ConnectionRefusedError, OSError, socket.timeout) as e:
            self._sock = None
            logger.debug(f"TCP 连接未就绪 ({type(e).__name__})，下次重试。")
            return False

    def send(self, value: float):
        """
        非阻塞发送控制量。

        发送失败不抛异常，仅增加 fail_count。
        """
        with self._lock:
            if not self.reconnect and self._sock is None:
                return
            if not self._connect():
                self._fail_count += 1
                return
            try:
                msg = f"{value:.6f}\n".encode("utf-8")
                self._sock.sendall(msg)
                self._send_count += 1
            except (BrokenPipeError, ConnectionResetError, OSError):
                self._sock = None
                self._fail_count += 1

    def close(self):
        """关闭 TCP 连接。"""
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
        logger.info("TCP 连接已关闭。")


# ═══════════════════════════════════════════════════════════════
# 闭环控制引擎
# ═══════════════════════════════════════════════════════════════

class ClosedLoopEngine:
    """
    闭环控制引擎 —— 整合控制器 + TCP 下发 + 在线学习。

    以固定频率 (control_rate_hz) 运行控制循环：
      error = target_state - actual_state
      delta = controller.step(error, dt)
      difficulty += delta
      tcp_sender.send(difficulty)
      online_learner.add_sample(difficulty, actual_state)
    """

    def __init__(self, controller: Controller, tcp_sender: TCPSender,
                 optimal_manager,
                 control_rate_hz: float = 10.0,
                 difficulty_range: Tuple[float, float] = (1.0, 100.0)):
        self.controller = controller
        self.tcp_sender = tcp_sender
        self.optimal_manager = optimal_manager
        self.control_interval = 1.0 / control_rate_hz if control_rate_hz > 0 else 0.1
        self.difficulty_range = difficulty_range

        self._current_difficulty: float = 50.0
        self._last_control_time: float = 0.0
        self._enabled: bool = False
        self._lock = threading.Lock()

        # 控制历史（用于 UI 绘制阶梯曲线）
        self._history: List[ControlOutput] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def current_difficulty(self) -> float:
        with self._lock:
            return self._current_difficulty

    def enable(self):
        with self._lock:
            self._enabled = True
            self.controller.reset()
            self._last_control_time = time.time()
        logger.info("闭环控制已启用。")

    def disable(self):
        with self._lock:
            self._enabled = False
        logger.info("闭环控制已禁用。")

    def set_difficulty(self, difficulty: float):
        """外部同步当前游戏难度。"""
        with self._lock:
            self._current_difficulty = np.clip(
                difficulty, self.difficulty_range[0], self.difficulty_range[1]
            )

    def step(self, actual_brain_state: float) -> Optional[ControlOutput]:
        """
        闭环控制步进 —— 每控制周期调用。

        Parameters
        ----------
        actual_brain_state : float
            当前实际脑状态特征值。

        Returns
        -------
        ControlOutput or None
            若有控制输出则返回 ControlOutput，否则返回 None。
        """
        if not self._enabled:
            return None

        now = time.time()
        dt = now - self._last_control_time
        if dt < self.control_interval:
            return None

        self._last_control_time = now

        # 计算误差
        target = self.optimal_manager.get_target_state()
        error = target - actual_brain_state

        # 控制器输出 (Δ 变化量)
        delta = self.controller.step(error, self.control_interval)

        # 更新难度
        with self._lock:
            self._current_difficulty = np.clip(
                self._current_difficulty + delta,
                self.difficulty_range[0],
                self.difficulty_range[1],
            )
            new_diff = self._current_difficulty

        # TCP 下发
        self.tcp_sender.send(new_diff)

        # 在线学习样本
        self.optimal_manager.add_online_sample(new_diff, actual_brain_state)

        # 构造输出消息
        pid_components = None
        if hasattr(self.controller, "get_components"):
            pid_components = self.controller.get_components()

        ctrl_out = ControlOutput(
            control_value=delta,
            error=error,
            target_state=target,
            actual_state=actual_brain_state,
            controller_name=self.controller.name,
            pid_components=pid_components,
        )
        self._history.append(ctrl_out)
        return ctrl_out

    def get_status(self) -> dict:
        return {
            "difficulty": self._current_difficulty,
            "target_state": self.optimal_manager.get_target_state(),
            "enabled": self._enabled,
            "controller": self.controller.name,
        }

    def get_history(self, n: int = 100) -> List[ControlOutput]:
        return self._history[-n:]
