
"""
前端可视化面板 —— 上半部分 Monitor（PyQtGraph 高频渲染）。

四个动态图表：
  1. EEGWaterfallPlot  : 多通道 EEG 实时瀑布流波形（通道纵向偏移展开）
  2. BrainStatePlot    : 实时脑状态指标波动曲线（叠加目标参考线）
  3. FitCurvePlot      : 标定拟合曲线图（散点 + 拟合线 + 最优标注）
  4. ControlStatePlot  : TCP 闭环控制量实时阶梯曲线

高频渲染优化：
  - 关闭自动抗锯齿 (pg.setConfigOptions(antialias=False))
  - setDownsampling 自动降采样
  - 环形缓冲区 + 预分配数组
"""

import numpy as np
import pyqtgraph as pg
from typing import Optional, Dict, List

from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import Qt

# 全局渲染配置
pg.setConfigOptions(antialias=False)

# 通道颜色表
CHANNEL_COLORS = [
    (100, 180, 255), (255, 150, 100), (100, 255, 150),
    (255, 200, 80),  (180, 130, 255), (80, 220, 220),
    (255, 120, 180), (150, 200, 100), (200, 180, 255),
    (120, 255, 200), (255, 220, 100), (100, 200, 255),
]

FEATURE_COLORS = {
    "专注度": (255, 200, 50),
    "脑负荷": (255, 100, 100),
    "放松度": (100, 200, 255),
    "疲劳度": (200, 150, 255),
}


# ═══════════════════════════════════════════════════════════════
# 图表 1: EEG 瀑布流波形
# ═══════════════════════════════════════════════════════════════

class EEGWaterfallPlot(QWidget):
    """
    多通道 EEG 实时瀑布流波形。

    通道纵向偏移展开，默认显示最近 5 秒数据。
    使用环形缓冲区 + PyQtGraph 自动降采样优化高频渲染。
    """

    def __init__(self, n_channels: int = 32, display_duration_s: float = 5.0,
                 sample_rate: float = 1000.0, channel_offset: float = 50.0,
                 display_channels: int = 8, parent=None):
        super().__init__(parent)
        self.n_channels = n_channels
        self.display_duration_s = display_duration_s
        self.sample_rate = sample_rate
        self.channel_offset = channel_offset
        self.display_channels = min(display_channels, n_channels)
        self.max_points = int(display_duration_s * sample_rate)

        # 环形缓冲区
        self._buffers = [np.zeros(self.max_points) for _ in range(self.display_channels)]
        self._write_pos: int = 0
        self._curves: List[pg.PlotDataItem] = []
        self._time_axis = np.linspace(0, display_duration_s, self.max_points)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("left", "电压 (μV)")
        self.plot_widget.setLabel("bottom", "时间 (s)")
        self.plot_widget.setTitle("多通道 EEG 瀑布流")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
        self.plot_widget.setAntialiasing(False)
        self.plot_widget.setYRange(
            -self.channel_offset * self.display_channels * 0.6,
            self.channel_offset * self.display_channels * 1.2
        )
        self.plot_widget.setXRange(0, self.display_duration_s)

        for ch in range(self.display_channels):
            color = CHANNEL_COLORS[ch % len(CHANNEL_COLORS)]
            curve = self.plot_widget.plot(
                pen=pg.mkPen(color=color, width=1),
                name=f"Ch{ch + 1}",
            )
            curve.setDownsampling(ds=4, auto=True, method="peak")
            self._curves.append(curve)

        layout.addWidget(self.plot_widget)

    def update_data(self, chunk: np.ndarray):
        """接收 EEG chunk 并更新波形。

        Parameters
        ----------
        chunk : np.ndarray, shape (n_channels, n_samples)
        """
        if chunk is None or chunk.size == 0:
            return

        n_samples = chunk.shape[1] if chunk.ndim == 2 else len(chunk)
        n_ch = min(chunk.shape[0] if chunk.ndim == 2 else 1, self.display_channels)

        for ch in range(n_ch):
            buf = self._buffers[ch]
            indices = (self._write_pos + np.arange(n_samples)) % self.max_points
            buf[indices] = chunk[ch, :n_samples]

        self._write_pos = (self._write_pos + n_samples) % self.max_points

        # 更新每条曲线（环形重组使数据按时间顺序排列）
        for ch in range(n_ch):
            buf = self._buffers[ch]
            if self._write_pos == 0:
                ordered = buf
            else:
                ordered = np.concatenate([buf[self._write_pos:], buf[:self._write_pos]])
            offset = (self.display_channels - 1 - ch) * self.channel_offset
            self._curves[ch].setData(self._time_axis, ordered + offset)

    def clear(self):
        for buf in self._buffers:
            buf.fill(0.0)
        self._write_pos = 0


# ═══════════════════════════════════════════════════════════════
# 图表 2: 脑状态指标曲线
# ═══════════════════════════════════════════════════════════════

class BrainStatePlot(QWidget):
    """
    实时脑状态指标波动曲线。

    支持多条特征曲线同时显示，叠加期望脑状态水平参考线 (InfiniteLine)。
    """

    def __init__(self, display_duration_s: float = 30.0, max_points: int = 600, parent=None):
        super().__init__(parent)
        self.max_points = max_points

        self._timestamps = np.zeros(max_points)
        self._curves: Dict[str, tuple] = {}  # name → (buffer, pg.PlotDataItem)
        self._write_pos: int = 0

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("left", "特征值")
        self.plot_widget.setLabel("bottom", "时间 (s)")
        self.plot_widget.setTitle("实时脑状态指标")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
        self.plot_widget.setAntialiasing(False)
        self.plot_widget.addLegend(offset=(5, 5))
        self.plot_widget.setYRange(0, 2)

        # 期望脑状态水平参考线
        self.target_line = pg.InfiniteLine(
            pos=0.5, angle=0,
            pen=pg.mkPen(color=(255, 100, 100), width=2, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.addItem(self.target_line)

        layout.addWidget(self.plot_widget)

    def register_feature(self, name: str, color: tuple = None):
        """注册新的特征曲线。"""
        if name in self._curves:
            return
        if color is None:
            color = FEATURE_COLORS.get(name, (180, 180, 180))
        buf = np.zeros(self.max_points)
        curve = self.plot_widget.plot(
            pen=pg.mkPen(color=color, width=2), name=name,
        )
        curve.setDownsampling(ds=2, auto=True, method="mean")
        self._curves[name] = (buf, curve)

    def unregister_feature(self, name: str):
        if name in self._curves:
            _, curve = self._curves.pop(name)
            self.plot_widget.removeItem(curve)

    def update_features(self, features: Dict[str, float], timestamp: float = None):
        """
        更新所有特征值。

        Parameters
        ----------
        features : Dict[str, float]
        timestamp : float
        """
        if timestamp is None:
            timestamp = self._write_pos

        idx = self._write_pos % self.max_points
        self._timestamps[idx] = timestamp

        for name, value in features.items():
            if not isinstance(value, (int, float)):
                continue
            if name not in self._curves:
                self.register_feature(name)
            buf, curve = self._curves[name]
            buf[idx] = float(value)

            # 重建时间排序的曲线
            if self._write_pos < self.max_points:
                x = self._timestamps[:self._write_pos + 1]
                y = buf[:self._write_pos + 1]
            else:
                order = np.argsort(self._timestamps)
                x = self._timestamps[order]
                y = buf[order]
            curve.setData(x, y)

        self._write_pos += 1

    def set_target_state(self, value: float):
        """更新期望脑状态参考线。"""
        self.target_line.setPos(value)

    def clear(self):
        for buf, _ in self._curves.values():
            buf.fill(0.0)
        self._write_pos = 0


# ═══════════════════════════════════════════════════════════════
# 图表 3: 标定拟合曲线
# ═══════════════════════════════════════════════════════════════

class FitCurvePlot(QWidget):
    """
    标定拟合曲线展示 —— 散点 + 拟合曲线 + 最优状态标注。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("left", "脑特征值")
        self.plot_widget.setLabel("bottom", "难度等级")
        self.plot_widget.setTitle("标定拟合曲线")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
        self.plot_widget.setAntialiasing(False)

        # 散点
        self.scatter = pg.ScatterPlotItem(size=12, brush=pg.mkBrush(255, 200, 50))
        self.plot_widget.addItem(self.scatter)

        # 拟合曲线
        self.fit_curve = self.plot_widget.plot(
            pen=pg.mkPen(color=(100, 200, 255), width=2)
        )

        # 最优状态竖线
        self.optimal_line = pg.InfiniteLine(
            pos=50, angle=90,
            pen=pg.mkPen(color=(255, 100, 100), width=2, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.addItem(self.optimal_line)

        # R² 标注
        self.r2_label = pg.TextItem("R² = --", color=(200, 200, 200), anchor=(1, 1))
        self.plot_widget.addItem(self.r2_label)

        layout.addWidget(self.plot_widget)

    def update_fit(self, fit_result):
        """更新拟合曲线显示。

        Parameters
        ----------
        fit_result : FitResult or dict
        """
        if fit_result is None:
            return

        # 兼容 FitResult 和 dict
        if hasattr(fit_result, "scatter_x"):
            sx, sy = fit_result.scatter_x, fit_result.scatter_y
            cx, cy = fit_result.x_curve, fit_result.y_curve
            r2 = fit_result.r_squared
            opt = fit_result.optimal_state
            model = getattr(fit_result, "model_name", "?")
        elif isinstance(fit_result, dict):
            sx = fit_result.get("scatter_x", np.array([]))
            sy = fit_result.get("scatter_y", np.array([]))
            cx = fit_result.get("curve_x", np.array([]))
            cy = fit_result.get("curve_y", np.array([]))
            r2 = fit_result.get("r_squared", 0.0)
            opt = fit_result.get("optimal_state", 50.0)
            model = fit_result.get("model_name", fit_result.get("model_type", "?"))
        else:
            return

        if len(sx) > 0:
            spots = [{"pos": (float(x), float(y)), "data": 1} for x, y in zip(sx, sy)]
            self.scatter.setData(spots)

        if len(cx) > 0:
            self.fit_curve.setData(cx, cy)

        self.optimal_line.setPos(opt)
        self.r2_label.setText(f"R2 = {r2:.4f}\n{model}")

        # 定位标签到右上角
        vb = self.plot_widget.getViewBox()
        rng = vb.viewRange()
        if rng[0][1] > rng[0][0]:
            self.r2_label.setPos(rng[0][1] * 0.98, rng[1][1] * 0.95)


# ═══════════════════════════════════════════════════════════════
# 图表 4: 控制输出阶梯曲线
# ═══════════════════════════════════════════════════════════════

class ControlStatePlot(QWidget):
    """
    TCP 闭环控制量实时阶梯曲线。

    使用 stepMode=True 绘制阶梯线，直观展示控制输出的时序变化。
    """

    def __init__(self, display_duration_s: float = 60.0, max_points: int = 600, parent=None):
        super().__init__(parent)
        self.max_points = max_points

        self._timestamps = np.zeros(max_points)
        self._values = np.zeros(max_points)
        self._write_pos: int = 0

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("left", "控制量 / 难度")
        self.plot_widget.setLabel("bottom", "时间 (s)")
        self.plot_widget.setTitle("TCP 闭环控制输出")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
        self.plot_widget.setAntialiasing(False)

        self.curve = self.plot_widget.plot(
            pen=pg.mkPen(color=(255, 180, 50), width=2),
        )
        self.curve.setDownsampling(ds=2, auto=True, method="peak")

        layout.addWidget(self.plot_widget)

    def update_value(self, control_value: float, error: float = None,
                     timestamp: float = None):
        """添加新的控制数据点。"""
        if timestamp is None:
            timestamp = self._write_pos

        idx = self._write_pos % self.max_points
        self._timestamps[idx] = timestamp
        self._values[idx] = control_value
        self._write_pos += 1

        if self._write_pos <= self.max_points:
            x, y = self._timestamps[:self._write_pos], self._values[:self._write_pos]
        else:
            order = np.argsort(self._timestamps)
            x, y = self._timestamps[order], self._values[order]

        self.curve.setData(x, y)

    def clear(self):
        self._values.fill(0.0)
        self._write_pos = 0
