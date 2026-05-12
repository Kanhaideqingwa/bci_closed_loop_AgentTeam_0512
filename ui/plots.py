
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
from PyQt6.QtCore import Qt, QTimer

# ==================== 终极性能优化全局配置 ====================
pg.setConfigOptions(antialias=False)       # 必须关闭抗锯齿
pg.setConfigOptions(useOpenGL=True)        # 强制开启 OpenGL 显卡硬件加速！
# ==============================================================

# 全局渲染配置
pg.setConfigOptions(antialias=False)
pg.setConfigOption('background', 'w')  # 新增：将所有图表背景改为白色
pg.setConfigOption('foreground', 'k')  # 新增：将所有坐标轴、标签改为黑色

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
# 图表 1: EEG 瀑布流波形 (极限优化版扫屏模式)
# ═══════════════════════════════════════════════════════════════
from PyQt6.QtCore import QTimer


class EEGWaterfallPlot(QWidget):
    """
    多通道 EEG 实时瀑布流波形 (扫屏模式/Sweep Mode)。
    使用无 NaN 双曲线分段渲染法，完美解决 PyQtGraph 渲染海量数据的性能瓶颈。
    """

    def __init__(self, n_channels: int = 32, display_duration_s: float = 10.0,
                 sample_rate: float = 1000.0, channel_offset: float = 50.0,
                 display_channels: int = 8, parent=None):
        super().__init__(parent)
        self.n_channels = n_channels
        self.display_duration_s = display_duration_s
        self.sample_rate = sample_rate
        self.channel_offset = channel_offset
        self.display_channels = min(display_channels, n_channels)
        self.max_points = int(display_duration_s * sample_rate)

        # 核心缓存：纯干净的 numpy 数组 (不能有 NaN)
        self._buffers = [np.zeros(self.max_points) for _ in range(self.display_channels)]
        self._sweep_pos: int = 0
        self._time_axis = np.linspace(0, display_duration_s, self.max_points)

        # 将每个通道拆分为左右两条独立的曲线
        self._curves_left: List[pg.PlotDataItem] = []
        self._curves_right: List[pg.PlotDataItem] = []

        self._sweep_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(color=(255, 50, 50, 150), width=2))

        self._setup_ui()

        # UI 刷新定时器 (解耦数据接收与渲染)
        self._need_redraw = False
        self.render_timer = QTimer()
        self.render_timer.timeout.connect(self._render_plots)
        self.render_timer.start(100)  # 50ms = 20FPS 足够丝滑且不卡顿

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setTitle("多通道 EEG 扫屏瀑布流")
        self.plot_widget.setLabel("bottom", "时间 (s)")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.2)

        # 视图锁定
        self.plot_widget.setYRange(-self.channel_offset, self.channel_offset * self.display_channels, padding=0)
        self.plot_widget.getViewBox().setMouseEnabled(x=True, y=False)
        self.plot_widget.getViewBox().enableAutoRange(y=False, x=False)
        self.plot_widget.setXRange(0, self.display_duration_s, padding=0)

        y_ticks = []
        for ch in range(self.display_channels):
            offset = (self.display_channels - 1 - ch) * self.channel_offset
            y_ticks.append((offset, f"Ch{ch + 1}"))

            color = CHANNEL_COLORS[ch % len(CHANNEL_COLORS)]
            pen = pg.mkPen(color=color, width=1)

            # ====== 核心修改 1：彻底删除 setDownsampling ======
            curve_l = self.plot_widget.plot(pen=pen)
            self._curves_left.append(curve_l)

            curve_r = self.plot_widget.plot(pen=pen)
            self._curves_right.append(curve_r)
            # ===================================================

        self.plot_widget.getAxis('left').setTicks([y_ticks])
        self.plot_widget.addItem(self._sweep_line)
        layout.addWidget(self.plot_widget)

    # def _setup_ui(self):
    #     layout = QVBoxLayout(self)
    #     layout.setContentsMargins(0, 0, 0, 0)
    #
    #     self.plot_widget = pg.PlotWidget()
    #     self.plot_widget.setTitle("多通道 EEG 扫屏瀑布流")
    #     self.plot_widget.setLabel("bottom", "时间 (s)")
    #     self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
    #     self.plot_widget.setAntialiasing(False)
    #
    #     # 视图锁定
    #     self.plot_widget.setYRange(-self.channel_offset, self.channel_offset * self.display_channels, padding=0)
    #     self.plot_widget.getViewBox().setMouseEnabled(x=True, y=False)
    #     self.plot_widget.getViewBox().enableAutoRange(y=False, x=False)
    #     self.plot_widget.setXRange(0, self.display_duration_s, padding=0)
    #
    #     y_ticks = []
    #     for ch in range(self.display_channels):
    #         offset = (self.display_channels - 1 - ch) * self.channel_offset
    #         y_ticks.append((offset, f"Ch{ch + 1}"))
    #
    #         color = CHANNEL_COLORS[ch % len(CHANNEL_COLORS)]
    #         pen = pg.mkPen(color=color, width=1)
    #
    #         # 左侧曲线（扫描线走过的新数据）
    #         curve_l = self.plot_widget.plot(pen=pen)
    #         curve_l.setDownsampling(ds=10, auto=True, method="peak")  # 降采样率提高到10，大幅省显卡
    #         self._curves_left.append(curve_l)
    #
    #         # 右侧曲线（扫描线还没覆盖的旧数据）
    #         curve_r = self.plot_widget.plot(pen=pen)
    #         curve_r.setDownsampling(ds=10, auto=True, method="peak")
    #         self._curves_right.append(curve_r)
    #
    #     self.plot_widget.getAxis('left').setTicks([y_ticks])
    #     self.plot_widget.addItem(self._sweep_line)
    #     layout.addWidget(self.plot_widget)

    def update_data(self, chunk: np.ndarray):
        """只更新底层数组，极速返回，绝不画图"""
        if chunk is None or chunk.size == 0:
            return

        n_samples = chunk.shape[1] if chunk.ndim == 2 else len(chunk)
        n_ch = min(chunk.shape[0] if chunk.ndim == 2 else 1, self.display_channels)

        for ch in range(n_ch):
            buf = self._buffers[ch]
            start_idx = self._sweep_pos
            end_idx = start_idx + n_samples

            if end_idx <= self.max_points:
                buf[start_idx:end_idx] = chunk[ch, :n_samples]
            else:
                part1 = self.max_points - start_idx
                part2 = n_samples - part1
                buf[start_idx:] = chunk[ch, :part1]
                buf[:part2] = chunk[ch, part1:n_samples]

        self._sweep_pos = (self._sweep_pos + n_samples) % self.max_points
        self._need_redraw = True

    def _render_plots(self):
        """定时器触发：网格锁定式双曲线切片，消除历史数据跳动并彻底解放 CPU"""
        if not self._need_redraw:
            return
        self._need_redraw = False

        current_time = self._sweep_pos / self.sample_rate
        self._sweep_line.setPos(current_time)

        # 100ms 视觉断层间隙
        gap = int(self.sample_rate * 0.1)

        # ==================== 核心性能提升与防抖优化 ====================
        # 假设你已经将采样率降到了 500Hz，这里 step=5 意味着屏幕上每秒画 100 个点，足够平滑
        step = 5

        # 1. 【防抖关键】先对时间轴进行绝对固定的降采样
        time_dec = self._time_axis[::step]

        # 2. 将扫描线位置换算到降采样后的索引坐标系中
        sweep_pos_dec = self._sweep_pos // step
        gap_dec = gap // step

        for ch in range(self.display_channels):
            # 3. 【防抖关键】先对当前通道的整个数组进行固定网格降采样
            buf_dec = self._buffers[ch][::step]
            offset = (self.display_channels - 1 - ch) * self.channel_offset

            # 4. 在降采样后的数组上，瞬间切出左侧和右侧
            # 左侧曲线（新数据）
            if sweep_pos_dec > 0:
                self._curves_left[ch].setData(
                    time_dec[:sweep_pos_dec],
                    buf_dec[:sweep_pos_dec] + offset
                )

            # 右侧曲线（旧数据，绝对静止不再跳动）
            right_start_dec = sweep_pos_dec + gap_dec
            if right_start_dec < len(buf_dec):
                self._curves_right[ch].setData(
                    time_dec[right_start_dec:],
                    buf_dec[right_start_dec:] + offset
                )
            else:
                self._curves_right[ch].setData([], [])
        # ================================================================

    # def _render_plots(self):
    #     """定时器触发：利用双曲线切片避开 NaN 的性能深渊"""
    #     if not self._need_redraw:
    #         return
    #     self._need_redraw = False
    #
    #     current_time = self._sweep_pos / self.sample_rate
    #     self._sweep_line.setPos(current_time)
    #
    #     gap = int(self.sample_rate * 0.1)  # 100ms 视觉断层间隙
    #
    #     for ch in range(self.display_channels):
    #         buf = self._buffers[ch]
    #         offset = (self.display_channels - 1 - ch) * self.channel_offset
    #
    #         # 1. 瞬间切片并渲染左侧新数据
    #         if self._sweep_pos > 0:
    #             self._curves_left[ch].setData(
    #                 self._time_axis[:self._sweep_pos],
    #                 buf[:self._sweep_pos] + offset
    #             )
    #
    #         # 2. 瞬间切片并渲染右侧旧数据 (跳过 gap 形成缺口)
    #         right_start = self._sweep_pos + gap
    #         if right_start < self.max_points:
    #             self._curves_right[ch].setData(
    #                 self._time_axis[right_start:],
    #                 buf[right_start:] + offset
    #             )
    #         else:
    #             self._curves_right[ch].setData([], [])

    def clear(self):
        for buf in self._buffers:
            buf.fill(0.0)
        self._sweep_pos = 0
        self._sweep_line.setPos(0)

# # ═══════════════════════════════════════════════════════════════
# # 图表 1: EEG 瀑布流波形
# # ═══════════════════════════════════════════════════════════════
#
# class EEGWaterfallPlot(QWidget):
#     """
#     多通道 EEG 实时瀑布流波形。
#
#     通道纵向偏移展开，默认显示最近 5 秒数据。
#     使用环形缓冲区 + PyQtGraph 自动降采样优化高频渲染。
#     """
#
#     def __init__(self, n_channels: int = 32, display_duration_s: float = 5.0,
#                  sample_rate: float = 1000.0, channel_offset: float = 50.0,
#                  display_channels: int = 8, parent=None):
#         super().__init__(parent)
#         self.n_channels = n_channels
#         self.display_duration_s = display_duration_s
#         self.sample_rate = sample_rate
#         self.channel_offset = channel_offset
#         self.display_channels = min(display_channels, n_channels)
#         self.max_points = int(display_duration_s * sample_rate)
#
#         # 环形缓冲区
#         self._buffers = [np.zeros(self.max_points) for _ in range(self.display_channels)]
#         self._write_pos: int = 0
#         self._curves: List[pg.PlotDataItem] = []
#         self._time_axis = np.linspace(0, display_duration_s, self.max_points)
#
#         self._setup_ui()
#
#     def _setup_ui(self):
#         layout = QVBoxLayout(self)
#         layout.setContentsMargins(0, 0, 0, 0)
#
#         self.plot_widget = pg.PlotWidget()
#
#         # ==================== 新增：自定义 Y 轴通道名称刻度 ====================
#         # 注释掉原有的电压标签
#         # self.plot_widget.setLabel("left", "电压 (μV)")
#
#         # 计算每个通道在 Y 轴上的确切坐标位置
#         y_ticks = []
#         for ch in range(self.display_channels):
#             # 这里的坐标计算公式与 update_data 中的偏移公式完全保持一致
#             offset = (self.display_channels - 1 - ch) * self.channel_offset
#             y_ticks.append((offset, f"Ch{ch + 1}"))
#
#         # 强制将左侧 Y 轴的刻度替换为我们生成的通道名称
#         self.plot_widget.getAxis('left').setTicks([y_ticks])
#         # ======================================================================
#
#         self.plot_widget.setLabel("bottom", "时间 (s)")
#         self.plot_widget.setTitle("多通道 EEG 瀑布流")
#         self.plot_widget.showGrid(x=True, y=True, alpha=0.2)
#         self.plot_widget.setAntialiasing(False)
#         # self.plot_widget.setYRange(
#         #     -self.channel_offset * self.display_channels * 0.6,
#         #     self.channel_offset * self.display_channels * 1.2
#         # )
#
#         # ==================== 新增：精准锁定 Y 轴范围并禁止缩放 ====================
#         # 1. 紧凑设置 Y 轴边界（最下方留出 1 个通道的空白，最上方留出 1 个通道的空白）
#         self.plot_widget.setYRange(
#             -self.channel_offset * 1.0,
#             self.channel_offset * self.display_channels,
#             padding=0
#         )
#
#         # 2. 禁止 Y 轴的鼠标滚轮缩放和拖拽，保证通道永远对齐你添加的 Ch1-Ch32 标签
#         # （x=True 表示依然允许左右拖动查看历史波形）
#         self.plot_widget.getViewBox().setMouseEnabled(x=True, y=False)
#
#         # 3. 强制关闭 Y 轴自动缩放（防止刚佩戴脑电帽时的大信号把坐标轴撑爆）
#         self.plot_widget.getViewBox().enableAutoRange(y=False)
#         # =========================================================================
#
#         self.plot_widget.setXRange(0, self.display_duration_s)
#
#         for ch in range(self.display_channels):
#             color = CHANNEL_COLORS[ch % len(CHANNEL_COLORS)]
#             curve = self.plot_widget.plot(
#                 pen=pg.mkPen(color=color, width=1),
#                 name=f"Ch{ch + 1}",
#             )
#             curve.setDownsampling(ds=4, auto=True, method="peak")
#             self._curves.append(curve)
#
#         layout.addWidget(self.plot_widget)
#
#     def update_data(self, chunk: np.ndarray):
#         """接收 EEG chunk 并更新波形。
#
#         Parameters
#         ----------
#         chunk : np.ndarray, shape (n_channels, n_samples)
#         """
#         if chunk is None or chunk.size == 0:
#             return
#
#         n_samples = chunk.shape[1] if chunk.ndim == 2 else len(chunk)
#         n_ch = min(chunk.shape[0] if chunk.ndim == 2 else 1, self.display_channels)
#
#         for ch in range(n_ch):
#             buf = self._buffers[ch]
#             indices = (self._write_pos + np.arange(n_samples)) % self.max_points
#             buf[indices] = chunk[ch, :n_samples]
#
#         self._write_pos = (self._write_pos + n_samples) % self.max_points
#
#         # 更新每条曲线（环形重组使数据按时间顺序排列）
#         for ch in range(n_ch):
#             buf = self._buffers[ch]
#             if self._write_pos == 0:
#                 ordered = buf
#             else:
#                 ordered = np.concatenate([buf[self._write_pos:], buf[:self._write_pos]])
#             offset = (self.display_channels - 1 - ch) * self.channel_offset
#             self._curves[ch].setData(self._time_axis, ordered + offset)
#
#     def clear(self):
#         for buf in self._buffers:
#             buf.fill(0.0)
#         self._write_pos = 0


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
