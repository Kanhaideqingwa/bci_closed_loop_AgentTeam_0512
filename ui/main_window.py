
"""
模块 6：前端可视化主窗口 —— PyQt6 + PyQtGraph。

布局：
┌──────────────────────────────────────────────────────────────┐
│  Monitor (上半部分, 3:1)                                       │
│ ┌──────────┬──────────┬──────────┬──────────┐                │
│ │ EEG 瀑布流│ 脑状态曲线│ 拟合曲线  │ 控制状态 │                │
│ └──────────┴──────────┴──────────┴──────────┘                │
├──────────────────────────────────────────────────────────────┤
│  Control Panel (下半部分, 1:1)                                 │
│ ┌─────────┬─────────┬─────────┬──────────┬──────────┐        │
│ │插件调度  │指标勾选  │PID调优  │标定模式   │闭环控制  │        │
│ └─────────┴─────────┴─────────┴──────────┴──────────┘        │
└──────────────────────────────────────────────────────────────┘
"""

import sys
import time
import logging
import numpy as np

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QStatusBar, QLabel, QMessageBox, QApplication,
    QGroupBox, QRadioButton, QComboBox, QPushButton,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPalette, QColor, QAction

from ui.plots import EEGWaterfallPlot, BrainStatePlot, FitCurvePlot, ControlStatePlot
from ui.control_panel import (
    PluginSelector, FeatureCheckboxPanel, PIDTuningPanel,
    CalibrationPanel, ClosedLoopControlPanel,
)
from ui.worker import DataReceiverWorker
from core.ipc import IPCMessageBus, UICommand
from config import SystemConfig

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """
    BCI 闭环控制主窗口。

    职责：
      1. 创建 4 个 PyQtGraph 实时图表
      2. 管理 5 个控制面板区域
      3. 启动 DataReceiverWorker 接收 DSP 进程数据
      4. 通过 pyqtSignal 安全渲染
    """

    def __init__(self, ipc_bus: IPCMessageBus, config: SystemConfig = None):
        super().__init__()
        self.ipc_bus = ipc_bus
        self.config = config or SystemConfig()

        self.setWindowTitle("BCI 实时闭环控制系统 Dashboard")
        self.setMinimumSize(1600, 900)

        self._setup_ui()
        self._setup_worker()
        self._connect_signals()
        self._create_menu()

        self.statusBar().showMessage("系统就绪 — 等待 LSL 数据流...", 5000)

    # ═══════════════════════════════════════════════════════════
    # UI 构建
    # ═══════════════════════════════════════════════════════════

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # —— Monitor ———
        monitor = QSplitter(Qt.Orientation.Horizontal)

        self.eeg_plot = EEGWaterfallPlot(
            n_channels=self.config.lsl.channel_count,
            display_duration_s=self.config.ui.waveform_display_s,
            sample_rate=self.config.lsl.sample_rate,
            channel_offset=self.config.ui.channel_offset_uv,
            display_channels=self.config.ui.channel_display_count,
        )
        monitor.addWidget(self.eeg_plot)

        self.brain_state_plot = BrainStatePlot(display_duration_s=30.0)
        monitor.addWidget(self.brain_state_plot)

        self.fit_plot = FitCurvePlot()
        monitor.addWidget(self.fit_plot)

        self.control_plot = ControlStatePlot(display_duration_s=60.0)
        monitor.addWidget(self.control_plot)

        monitor.setSizes([400, 400, 400, 400])
        main_layout.addWidget(monitor, 3)

        # ==================== 新增：系统启动与模式选择面板 ====================
        self.startup_group = QGroupBox("系统启动与模式选择")
        startup_layout = QVBoxLayout()

        self.radio_level = QRadioButton("关卡式游戏")
        self.radio_dynamic = QRadioButton("动态连续游戏")
        self.radio_dynamic.setChecked(True)

        self.combo_level_games = QComboBox()
        self.combo_level_games.addItems(["麻将匹配", "记忆翻牌", "迷宫解谜"])
        self.combo_level_games.setEnabled(False)

        self.combo_dynamic_games = QComboBox()
        self.combo_dynamic_games.addItems(["赛车", "无尽跑酷"])

        self.radio_level.toggled.connect(lambda: self.combo_level_games.setEnabled(self.radio_level.isChecked()))
        self.radio_dynamic.toggled.connect(lambda: self.combo_dynamic_games.setEnabled(self.radio_dynamic.isChecked()))

        self.btn_start_system = QPushButton("🚀 开启系统")
        self.btn_start_system.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.btn_start_system.clicked.connect(self._on_start_system_clicked)

        mode_layout1 = QHBoxLayout()
        mode_layout1.addWidget(self.radio_level)
        mode_layout1.addWidget(self.combo_level_games)
        mode_layout2 = QHBoxLayout()
        mode_layout2.addWidget(self.radio_dynamic)
        mode_layout2.addWidget(self.combo_dynamic_games)

        startup_layout.addLayout(mode_layout1)
        startup_layout.addLayout(mode_layout2)
        startup_layout.addWidget(self.btn_start_system)
        self.startup_group.setLayout(startup_layout)

        main_layout.addWidget(self.startup_group, 0)
        # ====================================================================

        # —— Control Panel ———
        ctrl_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.plugin_selector = PluginSelector()
        ctrl_splitter.addWidget(self.plugin_selector)

        self.feature_checkboxes = FeatureCheckboxPanel()
        ctrl_splitter.addWidget(self.feature_checkboxes)

        self.pid_tuning = PIDTuningPanel()
        ctrl_splitter.addWidget(self.pid_tuning)

        self.calibration_panel = CalibrationPanel()
        ctrl_splitter.addWidget(self.calibration_panel)

        self.closed_loop_panel = ClosedLoopControlPanel()
        ctrl_splitter.addWidget(self.closed_loop_panel)

        ctrl_splitter.setSizes([220, 200, 280, 250, 200])
        main_layout.addWidget(ctrl_splitter, 1)

        # ====== 新增：初始状态下冻结按钮 ======
        self.calibration_panel.btn_start.setEnabled(False)
        self.calibration_panel.btn_stop.setEnabled(False)
        self.closed_loop_panel.btn_toggle.setEnabled(False)
        # ======================================

        self._apply_dark_theme()

    # def _apply_dark_theme(self):
    #     """深色主题。"""
    #     p = QPalette()
    #     p.setColor(QPalette.ColorRole.Window, QColor(28, 28, 35))
    #     p.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
    #     p.setColor(QPalette.ColorRole.Base, QColor(38, 38, 48))
    #     p.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
    #     p.setColor(QPalette.ColorRole.Button, QColor(48, 48, 58))
    #     p.setColor(QPalette.ColorRole.ButtonText, QColor(220, 220, 220))
    #     p.setColor(QPalette.ColorRole.Highlight, QColor(60, 140, 220))
    #     self.setPalette(p)

    def _apply_dark_theme(self):
        """将主题修改为浅色（白底黑字）。"""
        p = QPalette()
        # 整体窗口背景设为白色
        p.setColor(QPalette.ColorRole.Window, QColor(255, 255, 255))
        # 整体字体颜色设为黑色
        p.setColor(QPalette.ColorRole.WindowText, QColor(0, 0, 0))
        # 输入框、下拉框等组件的背景设为纯白或浅灰
        p.setColor(QPalette.ColorRole.Base, QColor(245, 245, 245))
        # 输入框、下拉框等组件内的字体设为黑色
        p.setColor(QPalette.ColorRole.Text, QColor(0, 0, 0))
        # 按钮背景设为浅灰
        p.setColor(QPalette.ColorRole.Button, QColor(240, 240, 240))
        # 按钮字体设为黑色
        p.setColor(QPalette.ColorRole.ButtonText, QColor(0, 0, 0))
        # 选中高亮颜色（可保持默认蓝色）
        p.setColor(QPalette.ColorRole.Highlight, QColor(60, 140, 220))
        self.setPalette(p)

    def _create_menu(self):
        """创建菜单栏。"""
        bar = self.menuBar()

        file_menu = bar.addMenu("文件")
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = bar.addMenu("视图")
        reset_action = QAction("重置图表", self)
        reset_action.triggered.connect(self._reset_all_plots)
        view_menu.addAction(reset_action)

    # ====== 新增：处理启动系统按钮点击 ======
    def _on_start_system_clicked(self):
        if self.radio_level.isChecked():
            game_mode = "level"
            game_name = self.combo_level_games.currentText()
        else:
            game_mode = "dynamic"
            game_name = self.combo_dynamic_games.currentText()

        self._send_cmd("start_system", {"game_mode": game_mode, "game_name": game_name})

        self.btn_start_system.setText("✅ 系统已运行中...")
        self.btn_start_system.setEnabled(False)
        self.radio_level.setEnabled(False)
        self.radio_dynamic.setEnabled(False)

        # 解锁下方高级按钮
        self.calibration_panel.btn_start.setEnabled(True)
        self.calibration_panel.btn_stop.setEnabled(True)
        self.closed_loop_panel.btn_toggle.setEnabled(True)
    # ========================================

    # ═══════════════════════════════════════════════════════════
    # Worker 线程
    # ═══════════════════════════════════════════════════════════

    def _setup_worker(self):
        self.worker = DataReceiverWorker(self.ipc_bus, poll_interval_ms=10)
        self.worker.start()

    # ═══════════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════════

    def _connect_signals(self):
        w = self.worker

        # Worker → UI
        w.eeg_data_ready.connect(self._on_eeg)
        w.feature_data_ready.connect(self._on_features)
        w.fit_result_ready.connect(self._on_fit)
        w.control_data_ready.connect(self._on_control)
        w.status_update.connect(self._on_status)

        # 插件切换
        self.plugin_selector.spatial_filter_changed.connect(
            lambda v: self._send_cmd("set_spatial_filter", {"type": v}))
        self.plugin_selector.feature_extractor_changed.connect(
            lambda v: self._send_cmd("set_feature_extractor", {"type": v}))
        self.plugin_selector.controller_changed.connect(
            lambda v: self._send_cmd("set_controller", {"type": v}))
        self.plugin_selector.fitting_model_changed.connect(
            lambda v: self._send_cmd("set_fitting_model", {"type": v}))

        # PID
        self.pid_tuning.kp_changed.connect(
            lambda v: self._send_cmd("set_pid", {"kp": v}))
        self.pid_tuning.ki_changed.connect(
            lambda v: self._send_cmd("set_pid", {"ki": v}))
        self.pid_tuning.kd_changed.connect(
            lambda v: self._send_cmd("set_pid", {"kd": v}))
        self.pid_tuning.artifact_threshold_changed.connect(
            lambda v: self._send_cmd("set_artifact_threshold", {"threshold": v}))

        # 标定
        self.calibration_panel.start_calibration.connect(
            lambda p: self._send_cmd("start_calibration", p))
        self.calibration_panel.stop_calibration.connect(
            lambda: self._send_cmd("stop_calibration", {}))

        # 闭环
        self.closed_loop_panel.start_closed_loop.connect(
            lambda: self._send_cmd("start_closed_loop", {}))
        self.closed_loop_panel.stop_closed_loop.connect(
            lambda: self._send_cmd("stop_closed_loop", {}))

    # ═══════════════════════════════════════════════════════════
    # 数据更新槽函数
    # ═══════════════════════════════════════════════════════════

    def _on_eeg(self, data):
        try:
            self.eeg_plot.update_data(data)
        except Exception:
            logger.exception("EEG 波形更新异常")

    def _on_features(self, features: dict):
        try:
            if features:
                # 只选择关注的特征（专注度、脑负荷、放松度、疲劳度）
                filtered = {}
                for k, v in features.items():
                    for key in ("专注度", "脑负荷", "放松度", "疲劳度"):
                        if key in k:
                            filtered[k] = v
                            break
                self.brain_state_plot.update_features(
                    filtered or features, timestamp=time.time()
                )
        except Exception:
            logger.exception("特征更新异常")

    def _on_fit(self, fit_result):
        try:
            self.fit_plot.update_fit(fit_result)
            # 同步更新脑状态目标参考线
            if hasattr(fit_result, "optimal_state"):
                self.brain_state_plot.set_target_state(fit_result.optimal_state)
            elif isinstance(fit_result, dict):
                opt = fit_result.get("optimal_state")
                if opt is not None:
                    self.brain_state_plot.set_target_state(opt)
        except Exception:
            logger.exception("拟合曲线更新异常")

    def _on_control(self, ctrl):
        try:
            if hasattr(ctrl, "control_value"):
                self.control_plot.update_value(
                    ctrl.control_value,
                    error=getattr(ctrl, "error", 0.0),
                    timestamp=getattr(ctrl, "timestamp", time.time()),
                )
            elif isinstance(ctrl, dict):
                self.control_plot.update_value(
                    ctrl.get("control_value", 0.0),
                    timestamp=ctrl.get("timestamp", time.time()),
                )
        except Exception:
            logger.exception("控制曲线更新异常")

    def _on_status(self, text: str):
        self.statusBar().showMessage(text, 5000)
        self.calibration_panel.set_status(text)

    # ═══════════════════════════════════════════════════════════
    # 指令发送
    # ═══════════════════════════════════════════════════════════

    def _send_cmd(self, command: str, params: dict):
        """通过 command_queue 向 DSP 进程发送指令。"""
        try:
            self.ipc_bus.send_command(UICommand(command=command, params=params))
        except Exception:
            logger.warning(f"发送指令失败: {command}")

    def _reset_all_plots(self):
        self.eeg_plot.clear()
        self.brain_state_plot.clear()
        self.control_plot.clear()

    # ═══════════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════════

    def closeEvent(self, event):
        """窗口关闭时优雅退出所有子系统。"""
        logger.info("主窗口关闭，停止 Worker 和子进程...")
        self.worker.stop()
        self.worker.wait(3000)

        try:
            self._send_cmd("SHUTDOWN", {})
        except Exception:
            pass

        event.accept()


# ═══════════════════════════════════════════════════════════════
# UI 进程入口
# ═══════════════════════════════════════════════════════════════

def run_ui(ipc_bus: IPCMessageBus, config: SystemConfig = None):
    """
    启动 PyQt6 主 UI 进程。

    此函数在 multiprocessing 主进程中运行（UI 渲染主进程）。
    """
    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    logging.basicConfig(
        level=logging.INFO,
        format="[UI-Proc] %(asctime)s %(levelname)s: %(message)s",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("BCI-ClosedLoop-Dashboard")

    window = MainWindow(ipc_bus, config)
    window.show()

    logger.info("PyQt6 主窗口已启动。")
    sys.exit(app.exec())
