"""
插件式架构基类 —— 所有可插拔模块的抽象基类与注册机制。

插件类别：
  - spatial_filter      : 空间滤波器（CAR / Laplacian）
  - feature_extractor   : 特征提取器（Welch PSD / Hilbert 频带能量）
  - fitting_model       : 曲线拟合模型（Skew-normal / Sigmoid / Gaussian / Exponential / Linear）
  - controller          : 闭环控制器（PID / DiscretePID / Fuzzy / Bayesian）

特性：
  - 全局插件注册表 (PluginRegistry)，支持运行时按名称动态创建插件实例
  - @register_plugin 装饰器实现声明式注册
  - 统一的接口规范，新增插件只需继承基类并注册
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Type, Optional, List
import numpy as np


# ═══════════════════════════════════════════════════════════════
# 插件注册表（线程安全单例）
# ═══════════════════════════════════════════════════════════════

class PluginRegistry:
    """
    插件注册中心 —— 全局单例。

    管理四类插件的注册、查询与实例化。
    线程安全：通过类级别锁保护 _registry 的写操作。
    """

    _instance: Optional["PluginRegistry"] = None
    _lock = None

    def __new__(cls):
        if cls._instance is None:
            import threading
            cls._lock = threading.Lock()
            cls._instance = super().__new__(cls)
            cls._instance._registry: Dict[str, Dict[str, Type]] = {
                "spatial_filter": {},
                "feature_extractor": {},
                "fitting_model": {},
                "controller": {},
            }
        return cls._instance

    def register(self, category: str, name: str, plugin_cls: Type):
        """
        注册一个插件类。

        Parameters
        ----------
        category : str
            插件类别，必须是 spatial_filter / feature_extractor /
            fitting_model / controller 之一。
        name : str
            插件显示名称（如 "CAR", "PID", "SkewNormal"）。
        plugin_cls : Type
            插件类（必须继承对应的抽象基类）。
        """
        if category not in self._registry:
            raise ValueError(
                f"未知的插件类别 '{category}'，"
                f"有效类别: {list(self._registry.keys())}"
            )
        with self._lock:
            self._registry[category][name] = plugin_cls

    def get(self, category: str, name: str) -> Optional[Type]:
        """获取已注册的插件类。"""
        return self._registry.get(category, {}).get(name)

    def create(self, category: str, name: str, **kwargs) -> Any:
        """
        创建插件实例。

        Parameters
        ----------
        category : str
            插件类别。
        name : str
            插件名称。
        **kwargs
            传递给插件构造函数的参数。

        Returns
        -------
        instance : 插件实例
        """
        cls = self.get(category, name)
        if cls is None:
            available = list(self._registry.get(category, {}).keys())
            raise KeyError(
                f"未找到插件 '{category}/{name}'。"
                f"可用: {available}"
            )
        return cls(**kwargs)

    def list_plugins(self, category: str) -> Dict[str, Type]:
        """列出某类别下所有已注册的插件。"""
        return self._registry.get(category, {}).copy()

    def list_categories(self) -> List[str]:
        """列出所有插件类别。"""
        return list(self._registry.keys())

    def plugin_names(self, category: str) -> List[str]:
        """列出某类别下所有已注册插件的名称列表。"""
        return list(self._registry.get(category, {}).keys())

    def unregister(self, category: str, name: str):
        """注销插件（用于动态卸载）。"""
        with self._lock:
            self._registry.get(category, {}).pop(name, None)


# 全局注册表单例
plugin_registry = PluginRegistry()


# ═══════════════════════════════════════════════════════════════
# 抽象基类定义
# ═══════════════════════════════════════════════════════════════

class SpatialFilter(ABC):
    """
    空间滤波器基类。

    对 shape=(n_channels, n_samples) 的 EEG 数据应用空间滤波。
    实现类需处理 chunk 边缘的连续性 —— 空间滤波器通常无时序状态，
    但若实现带状态滤波器（如自适应滤波），需实现 reset()。
    """

    def __init__(self, n_channels: int, sample_rate: float = 1000.0):
        self.n_channels = n_channels
        self.sample_rate = sample_rate

    @abstractmethod
    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        对输入数据应用空间滤波。

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)
            输入 EEG 数据。

        Returns
        -------
        filtered : np.ndarray, shape (n_channels, n_samples)
            滤波后数据。
        """
        ...

    def reset(self):
        """重置滤波器内部状态（默认无操作）。"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """返回滤波器名称。"""
        ...


class FeatureExtractor(ABC):
    """
    脑状态特征提取器基类。

    从滑动窗口数据缓冲区计算脑状态特征。
    每个提取器可以计算一个或多个特征指标（如专注度、脑负荷等）。

    设计要点：
      - compute() 接收 (n_samples, n_channels) 数组，返回 {特征名: 值} 字典
      - 通过 name 属性标识提取器类型
      - split_bands() 返回该提取器贡献的频带标签列表（用于 UI 动态勾选）
    """

    def __init__(self, sample_rate: float = 1000.0, **kwargs):
        self.sample_rate = sample_rate
        self._extra_config = kwargs

    @abstractmethod
    def compute(self, data_buffer: np.ndarray) -> Dict[str, float]:
        """
        从数据缓冲区计算特征指标。

        Parameters
        ----------
        data_buffer : np.ndarray, shape (n_samples, n_channels)
            滑动窗口内的 EEG 数据。

        Returns
        -------
        features : Dict[str, float]
            特征名 → 特征值（如 {"专注度": 0.75, "脑负荷": 0.42}）。
        """
        ...

    def reset(self):
        """重置提取器内部状态（默认无操作）。"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """返回提取器名称（如 "PSD_Welch", "Hilbert_Bandpower"）。"""
        ...

    @property
    def feature_names(self) -> List[str]:
        """
        返回该提取器产出的特征名称列表。
        子类可重写以声明产出哪些指标。
        """
        return ["默认指标"]


class FittingModel(ABC):
    """
    曲线拟合模型基类。

    用于标定实验中，对 (难度, 脑特征均值) 散点进行曲线拟合，
    并输出最优脑状态区间。

    拟合流程：
      1. fit(x, y)       → 输出 params, R², 拟合曲线
      2. predict(x_new)   → 预测新难度对应的脑状态
      3. compute_optimal() → 计算最优脑状态值（Target State）
    """

    def __init__(self, **kwargs):
        self._last_params: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        对散点数据进行曲线拟合。

        Parameters
        ----------
        x : np.ndarray, shape (n,)
            自变量（难度/时间参数）。
        y : np.ndarray, shape (n,)
            因变量（脑特征均值）。

        Returns
        -------
        result : Dict[str, Any]
            {
                "params": Dict[str, float],   # 拟合参数
                "r_squared": float,            # 拟合优度 R²
                "x_curve": np.ndarray,         # 平滑曲线 X
                "y_curve": np.ndarray,         # 平滑曲线 Y
                "optimal_state": float,        # 最优脑状态值
            }
        """
        ...

    @abstractmethod
    def predict(self, x: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        根据拟合参数预测 y 值。

        Parameters
        ----------
        x : np.ndarray, shape (n,)
            自变量。
        params : Dict, optional
            拟合参数，默认使用最后一次 fit() 的结果。

        Returns
        -------
        y_pred : np.ndarray, shape (n,)
            预测值。
        """
        ...

    @abstractmethod
    def compute_optimal(self, params: Optional[Dict[str, Any]] = None) -> float:
        """
        根据拟合参数计算最优脑状态值（Target State）。

        不同模型的最优状态定义不同：
          - 偏正态分布 → 峰值偏移
          - Sigmoid → 拐点
          - 高斯分布 → 峰值
          - 指数衰减 → 起始值附近
          - 线性 → 中点或端点

        Returns
        -------
        optimal_state : float
            期望脑状态特征值。
        """
        ...

    @property
    def last_params(self) -> Dict[str, Any]:
        return self._last_params.copy()

    @property
    @abstractmethod
    def name(self) -> str:
        """返回模型名称。"""
        ...


class Controller(ABC):
    """
    闭环控制器基类。

    接收误差信号 e_t = target - actual，按固定控制频率输出调节量。
    控制器内部需维护历史状态（如 PID 的积分项、模糊控制的历史误差）。

    使用模式：
      controller.reset()
      for each control cycle:
          error = target_state - actual_state
          delta = controller.step(error, dt)
          # 将 delta 通过 TCP 下发给游戏引擎
    """

    def __init__(self, control_rate: float = 10.0, **kwargs):
        """
        Parameters
        ----------
        control_rate : float
            控制频率 (Hz)。
        """
        self.control_rate = control_rate
        self.dt_default = 1.0 / control_rate if control_rate > 0 else 0.1
        self._step_count: int = 0

    @abstractmethod
    def step(self, error: float, dt: Optional[float] = None) -> float:
        """
        单步控制计算。

        Parameters
        ----------
        error : float
            当前误差 (target - actual)。
        dt : float, optional
            距上次控制的时间间隔 (秒)，默认使用 1/control_rate。

        Returns
        -------
        control_output : float
            控制调节量（如难度调整 Δ，正值表示提高难度）。
        """
        ...

    @abstractmethod
    def reset(self):
        """重置控制器内部状态（积分项、历史缓存等）。"""
        ...

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    @abstractmethod
    def name(self) -> str:
        """返回控制器名称。"""
        ...


# ═══════════════════════════════════════════════════════════════
# 自动注册装饰器
# ═══════════════════════════════════════════════════════════════

def register_plugin(category: str, name: str):
    """
    装饰器：将类自动注册到插件注册表中。

    Examples
    --------
    >>> @register_plugin("spatial_filter", "CAR")
    ... class CARFilter(SpatialFilter):
    ...     def apply(self, data): ...
    ...     @property
    ...     def name(self): return "CAR"
    """
    def decorator(cls):
        plugin_registry.register(category, name, cls)
        return cls
    return decorator
