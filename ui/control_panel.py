
"""
前端可视化面板 —— 下半部分 Control Panel。

五个功能区：
  1. PluginSelector        : 下拉框组合（空间滤波器、特征算法、控制器、拟合模型）
  2. FeatureCheckboxPanel  : 脑指标并行计算勾选框
  3. PIDTuningPanel        : 伪迹阈值输入框 + Kp/Ki/Kd 实时滑块
  4. CalibrationPanel      : 标定实验参数设定与启停
  5. ClosedLoopControlPanel: 闭环调控启停
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QSlider,
    QPushButton,
)
from PyQt6.QtCore import Qt, pyqtSignal
from typing import Dict, List

from core.plugin_base import plugin_registry


# ═══════════════════════════════════════════════════════════════
# 1. 插件调度区
# ═══════════════════════════════════════════════════════════════

class PluginSelector(QGroupBox):
    """插件选择下拉框 —— 四选一组合。"""

    spatial_filter_changed = pyqtSignal(str)
    feature_extractor_changed = pyqtSignal(str)
    controller_changed = pyqtSignal(str)
    fitting_model_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__("插件调度", parent)
        self._setup_ui()
        self._populate()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        configs = [
            ("空间滤波器:", "cmb_spatial", self.spatial_filter_changed),
            ("特征算法:", "cmb_feature", self.feature_extractor_changed),
            ("闭环控制器:", "cmb_controller", self.controller_changed),
            ("拟合模型:", "cmb_model", self.fitting_model_changed),
        ]
        for label, attr, signal in configs:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            cmb = QComboBox()
            cmb.currentTextChanged.connect(signal.emit)
            setattr(self, attr, cmb)
            row.addWidget(cmb, 1)
            layout.addLayout(row)

    def _populate(self):
        """从 PluginRegistry 填充下拉框。"""
        self.cmb_spatial.addItem("(无)", "")
        for name in plugin_registry.list_plugins("spatial_filter"):
            self.cmb_spatial.addItem(name, name)

        for name in plugin_registry.list_plugins("feature_extractor"):
            self.cmb_feature.addItem(name, name)

        for name in plugin_registry.list_plugins("controller"):
            self.cmb_controller.addItem(name, name)

        for name in plugin_registry.list_plugins("fitting_model"):
            self.cmb_model.addItem(name, name)

    def get_selected(self) -> Dict[str, str]:
        return {
            "spatial": self.cmb_spatial.currentData() or "",
            "feature": self.cmb_feature.currentData() or "",
            "controller": self.cmb_controller.currentData() or "",
            "model": self.cmb_model.currentData() or "",
        }


# ═══════════════════════════════════════════════════════════════
# 2. 脑指标并行计算勾选
# ═══════════════════════════════════════════════════════════════

class FeatureCheckboxPanel(QGroupBox):
    """脑指标勾选 —— 动态注册/注销特征提取任务。"""

    feature_toggled = pyqtSignal(str, bool)  # name, checked

    FEATURE_LABELS = [
        ("专注度", "专注度"),
        ("脑负荷", "脑负荷"),
        ("放松度", "放松度"),
        ("疲劳度", "疲劳度"),
    ]

    def __init__(self, parent=None):
        super().__init__("脑指标并行计算", parent)
        self._checkboxes: Dict[str, QCheckBox] = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        for label, key in self.FEATURE_LABELS:
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.toggled.connect(lambda checked, k=key: self.feature_toggled.emit(k, checked))
            self._checkboxes[key] = cb
            layout.addWidget(cb)

    def get_active(self) -> List[str]:
        return [k for k, cb in self._checkboxes.items() if cb.isChecked()]


# ═══════════════════════════════════════════════════════════════
# 3. PID 参数调优
# ═══════════════════════════════════════════════════════════════

class PIDTuningPanel(QGroupBox):
    """伪迹阈值 + Kp/Ki/Kd 实时调节。"""

    kp_changed = pyqtSignal(float)
    ki_changed = pyqtSignal(float)
    kd_changed = pyqtSignal(float)
    artifact_threshold_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__("参数调优", parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # 伪迹阈值
        row = QHBoxLayout()
        row.addWidget(QLabel("伪迹阈值 (uV):"))
        self.spin_artifact = QDoubleSpinBox()
        self.spin_artifact.setRange(10, 1000)
        self.spin_artifact.setValue(100)
        self.spin_artifact.setSingleStep(10)
        self.spin_artifact.valueChanged.connect(self.artifact_threshold_changed.emit)
        row.addWidget(self.spin_artifact)
        layout.addLayout(row)

        # PID 滑块
        self._sliders: Dict[str, tuple] = {}
        for label, attr, vmin, vmax, default, step in [
            ("Kp", "kp", 0.0, 5.0, 0.5, 0.01),
            ("Ki", "ki", 0.0, 1.0, 0.05, 0.001),
            ("Kd", "kd", 0.0, 2.0, 0.1, 0.001),
        ]:
            self._add_pid_row(layout, label, attr, vmin, vmax, default, step)

    def _add_pid_row(self, layout, label, attr, vmin, vmax, default, step):
        row = QHBoxLayout()
        row.addWidget(QLabel(f"{label}:"))

        n_steps = int((vmax - vmin) / step)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, n_steps)
        slider.setValue(int((default - vmin) / step))

        spin = QDoubleSpinBox()
        spin.setRange(vmin, vmax)
        spin.setValue(default)
        spin.setSingleStep(step)
        spin.setDecimals(4)

        # 双向绑定滑块 ↔ 输入框
        slider.valueChanged.connect(lambda v: spin.setValue(v * step + vmin))
        spin.valueChanged.connect(lambda v: slider.setValue(int((v - vmin) / step)))

        signal = getattr(self, f"{attr}_changed")
        spin.valueChanged.connect(lambda v: signal.emit(v))

        row.addWidget(slider, 1)
        row.addWidget(spin)
        layout.addLayout(row)

    def set_pid_values(self, kp=None, ki=None, kd=None):
        """程序化设置 PID 值（用于恢复配置）。"""
        # 简化为直接发射信号，由 DSP 进程处理
        if kp is not None:
            self.kp_changed.emit(kp)
        if ki is not None:
            self.ki_changed.emit(ki)
        if kd is not None:
            self.kd_changed.emit(kd)


# ═══════════════════════════════════════════════════════════════
# 4. 标定模式控制
# ═══════════════════════════════════════════════════════════════

class CalibrationPanel(QGroupBox):
    """标定实验参数设定与启停。"""

    start_calibration = pyqtSignal(dict)
    stop_calibration = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("标定实验", parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # 难度等级数
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("难度等级数:"))
        self.spin_levels = QSpinBox()
        self.spin_levels.setRange(2, 20)
        self.spin_levels.setValue(6)
        row1.addWidget(self.spin_levels)
        layout.addLayout(row1)

        # 脑状态模型
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("脑状态模型:"))
        self.cmb_model = QComboBox()
        for name in plugin_registry.list_plugins("fitting_model"):
            self.cmb_model.addItem(name, name)
        row2.addWidget(self.cmb_model, 1)
        layout.addLayout(row2)

        # 难度范围
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("难度:"))
        self.spin_min = QSpinBox()
        self.spin_min.setRange(1, 100)
        self.spin_min.setValue(1)
        row3.addWidget(self.spin_min)
        row3.addWidget(QLabel("–"))
        self.spin_max = QSpinBox()
        self.spin_max.setRange(1, 100)
        self.spin_max.setValue(100)
        row3.addWidget(self.spin_max)
        layout.addLayout(row3)

        # 按钮
        row4 = QHBoxLayout()
        self.btn_start = QPushButton("开始标定")
        self.btn_start.setStyleSheet(
            "background-color: #27ae60; color: white; font-weight: bold;"
        )
        self.btn_start.clicked.connect(self._emit_start)
        row4.addWidget(self.btn_start)

        self.btn_stop = QPushButton("停止标定")
        self.btn_stop.clicked.connect(self.stop_calibration.emit)
        row4.addWidget(self.btn_stop)
        layout.addLayout(row4)

        # 状态
        self.lbl_status = QLabel("状态: 空闲")
        self.lbl_status.setStyleSheet("color: #888;")
        layout.addWidget(self.lbl_status)

    def _emit_start(self):
        params = {
            "task_levels": self.spin_levels.value(),
            "difficulty_min": self.spin_min.value(),
            "difficulty_max": self.spin_max.value(),
            "model_type": self.cmb_model.currentData() or "skew_normal",
        }
        self.start_calibration.emit(params)

    def set_status(self, text: str):
        self.lbl_status.setText(f"状态: {text}")


# ═══════════════════════════════════════════════════════════════
# 5. 闭环调控
# ═══════════════════════════════════════════════════════════════

class ClosedLoopControlPanel(QGroupBox):
    """闭环控制启停按钮。"""

    start_closed_loop = pyqtSignal()
    stop_closed_loop = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("闭环调控", parent)
        self._running = False
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        self.btn_toggle = QPushButton("启动闭环模式")
        self.btn_toggle.setMinimumHeight(40)
        self.btn_toggle.setStyleSheet(
            "font-size: 14px; font-weight: bold; "
            "background-color: #e74c3c; color: white;"
        )
        self.btn_toggle.clicked.connect(self._toggle)
        layout.addWidget(self.btn_toggle)

        self.lbl_status = QLabel("闭环状态: 已停止")
        self.lbl_status.setStyleSheet("color: #e74c3c; font-weight: bold;")
        layout.addWidget(self.lbl_status)

    def _toggle(self):
        self._running = not self._running
        if self._running:
            self.btn_toggle.setText("停止闭环模式")
            self.btn_toggle.setStyleSheet(
                "font-size: 14px; font-weight: bold; "
                "background-color: #2ecc71; color: white;"
            )
            self.lbl_status.setText("闭环状态: 运行中")
            self.lbl_status.setStyleSheet("color: #2ecc71; font-weight: bold;")
            self.start_closed_loop.emit()
        else:
            self.btn_toggle.setText("启动闭环模式")
            self.btn_toggle.setStyleSheet(
                "font-size: 14px; font-weight: bold; "
                "background-color: #e74c3c; color: white;"
            )
            self.lbl_status.setText("闭环状态: 已停止")
            self.lbl_status.setStyleSheet("color: #e74c3c; font-weight: bold;")
            self.stop_closed_loop.emit()
