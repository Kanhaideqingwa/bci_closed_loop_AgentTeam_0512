
"""
DSP 算法与控制进程 —— 运行在第二个独立进程中。

职责：
  1. 从 IPC Queue + SharedMemory 接收原始 EEG chunk
  2. 执行实时预处理管线（高通 → 空间滤波 → 伪迹检测）
  3. 维护环形缓冲区 (RingBuffer)
  4. 并行特征提取（Welch PSD + Hilbert）
  5. 标定实验状态机驱动
  6. 模型拟合 & 在线学习
  7. 闭环控制 (PID / DiscretePID / Fuzzy / Bayesian)
  8. 将可视化数据通过 IPC Queue 发送给 UI 进程
  9. TCP 下发控制指令
"""

import time
import signal
import logging
import numpy as np
from typing import Optional, Dict, Any
from multiprocessing import Process

from core.ring_buffer import RingBuffer
from core.ipc import (
    IPCMessageBus, EEGChunk, FeatureResult, FitResult,
    ControlOutput, UICommand, Message, MsgType,
    open_eeg_shm, StatusUpdate,
)
from core.plugin_base import plugin_registry, FeatureExtractor, Controller, FittingModel
from dsp.preprocessing import PreprocessingPipeline
from dsp.feature_extractor import FeatureExtractionScheduler
from dsp.calibration import (
    CalibrationStateMachine, run_fitting, build_fit_result,
    SkewNormalModel, SigmoidModel, ExponentialDecayModel,
    GaussianModel, LinearModel,
)
from dsp.optimizer import OptimalStateManager
from dsp.controller import (
    PIDController, DiscretePIDController, BayesianOptimizer,
    FuzzyController, TCPSender, ClosedLoopEngine,
)
from config import SystemConfig

logger = logging.getLogger("DSP-Proc")


class DSPProcess:
    """
    DSP 算法与控制进程主类。

    核心循环以固定频率运行，执行完整的：
      接收 EEG → 预处理 → 特征提取 → 标定/控制 → 结果发送 闭环。
    """

    def __init__(self, config: SystemConfig, ipc_bus: IPCMessageBus):
        self.config = config
        self.ipc_bus = ipc_bus

        # —— 环形缓冲区 ——
        buffer_len = int(config.lsl.buffer_duration_s * config.lsl.sample_rate)
        self.ring_buffer = RingBuffer(
            maxlen=max(buffer_len, 1000),
            n_channels=config.lsl.channel_count,
        )

        # —— 预处理管线 ——
        self.preprocess = PreprocessingPipeline(
            config=config.preprocess,
            sample_rate=config.lsl.sample_rate,
            n_channels=config.lsl.channel_count,
        )

        # —— 特征提取调度器 ——
        self.feature_scheduler = FeatureExtractionScheduler(
            max_workers=config.feature.max_workers,
        )
        self._init_feature_extractors()

        # —— 标定状态机 ——
        self.calibration_sm = CalibrationStateMachine(
            rest_duration=config.calibration.rest_duration_s,
            task_levels=config.calibration.task_levels,
            task_duration=config.calibration.task_duration_s,
            rest_between=config.calibration.rest_between_s,
            difficulty_range=config.calibration.difficulty_range,
        )

        # —— 拟合模型 ——
        self.current_model: FittingModel = self._init_model()

        # —— 最优状态管理器 ——
        self.optimal_manager = OptimalStateManager(config.online_learning)

        # —— 控制器 ——
        self.current_controller: Controller = self._init_controller()

        # —— TCP 发送器 ——
        self.tcp_sender = TCPSender(
            host=config.controller.tcp_host,
            port=config.controller.tcp_port,
            reconnect=config.controller.tcp_reconnect,
        )

        # —— 闭环引擎 ——
        self.engine = ClosedLoopEngine(
            controller=self.current_controller,
            tcp_sender=self.tcp_sender,
            optimal_manager=self.optimal_manager,
            control_rate_hz=config.controller.control_rate_hz,
            difficulty_range=config.calibration.difficulty_range,
        )

        # —— 状态变量 ——
        self._running = False
        self._last_loop_time = time.time()
        self._primary_feature: float = 0.5
        self._last_features: Dict[str, float] = {}

        # ====== 新增：系统启动与游戏状态变量 ======
        self.system_active = False
        self.game_mode = "dynamic"
        self.game_name = ""
        self.level_states_buffer = []
        # ==========================================

        # ZOH 伪迹保持
        self._zoh_features: Optional[Dict[str, float]] = None

    # ═══════════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════════

    def _init_feature_extractors(self):
        """注册默认特征提取器。"""
        for reg_name, cls_name in [("Welch_PSD", "Welch_PSD"), ("Hilbert", "Hilbert_Instantaneous")]:
            cls = plugin_registry.get("feature_extractor", cls_name)
            if cls:
                self.feature_scheduler.register(
                    reg_name,
                    cls(sample_rate=self.config.lsl.sample_rate)
                )

    def _init_model(self) -> FittingModel:
        """从配置初始化拟合模型。"""
        model_name = self.config.calibration.model_type
        try:
            return plugin_registry.create("fitting_model", model_name)
        except KeyError:
            logger.warning(f"未找到拟合模型 '{model_name}'，使用 skew_normal。")
            return SkewNormalModel()

    def _init_controller(self) -> Controller:
        """从配置初始化控制器。"""
        ctrl_cfg = self.config.controller
        try:
            return plugin_registry.create("controller", "PID",
                control_rate=ctrl_cfg.control_rate_hz,
                kp=ctrl_cfg.pid_kp, ki=ctrl_cfg.pid_ki, kd=ctrl_cfg.pid_kd,
                anti_windup=ctrl_cfg.pid_anti_windup,
                deadband=ctrl_cfg.pid_deadband,
                incremental=ctrl_cfg.pid_incremental,
            )
        except KeyError:
            logger.warning("未找到 PID 控制器，使用默认参数。")
            return PIDController(control_rate=ctrl_cfg.control_rate_hz)

    # ═══════════════════════════════════════════════════════════
    # 主循环
    # ═══════════════════════════════════════════════════════════

    def run(self):
        """DSP 主处理循环。"""
        self._running = True
        logger.info("DSP 算法进程启动。")

        while self._running:
            loop_start = time.time()

            # 1. 处理 UI 指令
            self._process_commands()

            # 2. 接收并预处理 EEG 数据
            self._receive_and_preprocess()

            # 3. 特征提取 + 标定/控制
            self._process_dsp_cycle()

            # 4. 在线学习更新检查
            self._check_online_learning()

            # 动态调节循环频率（不低于 50Hz，不高于控制频率的 2 倍）
            elapsed = time.time() - loop_start
            max_rate = max(self.config.controller.control_rate_hz * 2, 50.0)
            sleep_time = max(0.0, 1.0 / max_rate - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

        self.stop()

    # ═══════════════════════════════════════════════════════════
    # UI 指令处理
    # ═══════════════════════════════════════════════════════════

    def _process_commands(self):
        """处理来自 UI 进程的控制指令。"""
        while True:
            cmd_msg = self.ipc_bus.try_recv(self.ipc_bus.command_queue)
            if cmd_msg is None:
                break
            if cmd_msg.msg_type == MsgType.SHUTDOWN:
                self._running = False
                return
            if not isinstance(cmd_msg.payload, UICommand):
                continue

            cmd = cmd_msg.payload
            self._handle_command(cmd.command, cmd.params)

    def _handle_command(self, command: str, params: dict):
        """分发 UI 指令到对应的处理器。"""
        logger.debug(f"UI 指令: {command} {params}")

        handlers = {
            # ====== 新增两行启动与结算指令 ======
            "start_system": lambda: self._on_start_system(params),
            "level_end": lambda: self._on_level_end(params),
            # ==================================
            "SHUTDOWN":              lambda: setattr(self, '_running', False),
            "set_spatial_filter":    lambda: self.preprocess.set_spatial_filter(params.get("type", "")),
            "set_controller":        lambda: self._switch_controller(params.get("type", "PID")),
            "set_fitting_model":     lambda: self._switch_model(params.get("type", "skew_normal")),
            "set_pid":               lambda: self._update_pid(params),
            "set_artifact_threshold": lambda: self.preprocess.set_artifact_threshold(params.get("threshold", 100.0)),
            "register_feature":      lambda: self._register_feature(params.get("type", "")),
            "unregister_feature":    lambda: self.feature_scheduler.unregister(params.get("type", "")),
            "start_calibration":     lambda: self._start_calibration(params),
            "stop_calibration":      lambda: self.calibration_sm.reset(),
            "start_closed_loop":     lambda: self.engine.enable(),
            "stop_closed_loop":      lambda: self.engine.disable(),
            "force_refit":           lambda: self.optimal_manager.force_refit(),
        }

        handler = handlers.get(command)
        if handler:
            try:
                handler()
            except Exception:
                logger.exception(f"处理指令 '{command}' 异常")

    # ====== 新增：处理系统开启与关卡结束 ======
    def _on_start_system(self, params: dict):
        self.system_active = True
        self.game_mode = params.get("game_mode", "dynamic")
        self.game_name = params.get("game_name", "")
        self.level_states_buffer.clear()
        logger.info(f"系统闸门已开启！当前模式: {self.game_mode}, 游戏: {self.game_name}")

    def _on_level_end(self, params: dict):
        if self.game_mode == "level" and len(self.level_states_buffer) > 0:
            level_mean_state = sum(self.level_states_buffer) / len(self.level_states_buffer)
            logger.info(f"关卡结束！收集 {len(self.level_states_buffer)} 个点，平均脑状态: {level_mean_state:.3f}")
            if self.engine.enabled:
                ctrl_out = self.engine.step(level_mean_state)
                if ctrl_out is not None:
                    try:
                        self.ipc_bus.send_control(ctrl_out)
                    except Exception:
                        pass
            self.level_states_buffer.clear()
    # ==========================================

    def _switch_controller(self, ctrl_type: str):
        try:
            ctrl_cfg = self.config.controller
            self.current_controller = plugin_registry.create("controller", ctrl_type,
                control_rate=ctrl_cfg.control_rate_hz,
                kp=ctrl_cfg.pid_kp, ki=ctrl_cfg.pid_ki, kd=ctrl_cfg.pid_kd,
                anti_windup=ctrl_cfg.pid_anti_windup,
                deadband=ctrl_cfg.pid_deadband,
                incremental=ctrl_cfg.pid_incremental,
                num_levels=ctrl_cfg.discrete_pid_levels,
                error_range=ctrl_cfg.fuzzy_error_range,
                output_range=ctrl_cfg.fuzzy_output_range,
            )
            self.engine.controller = self.current_controller
            self.current_controller.reset()
            logger.info(f"控制器已切换为: {ctrl_type}")
        except Exception as e:
            logger.error(f"切换控制器失败: {e}")

    def _switch_model(self, model_type: str):
        try:
            self.current_model = plugin_registry.create("fitting_model", model_type)
            logger.info(f"拟合模型已切换为: {model_type}")
        except Exception as e:
            logger.error(f"切换模型失败: {e}")

    def _update_pid(self, params: dict):
        if hasattr(self.current_controller, "set_params"):
            self.current_controller.set_params(
                kp=params.get("kp"), ki=params.get("ki"), kd=params.get("kd"),
            )

    def _register_feature(self, feat_type: str):
        cls = plugin_registry.get("feature_extractor", feat_type)
        if cls:
            self.feature_scheduler.register(
                feat_type,
                cls(sample_rate=self.config.lsl.sample_rate)
            )

    # ═══════════════════════════════════════════════════════════
    # EEG 接收 + 预处理
    # ═══════════════════════════════════════════════════════════

    def _receive_and_preprocess(self):
        """从 IPC 接收原始 EEG → 预处理 → 入环形缓冲区。"""
        chunk_count = 0
        while True:
            msg = self.ipc_bus.try_recv(self.ipc_bus.eeg_queue)
            if msg is None:
                break
            if msg.msg_type == MsgType.SHUTDOWN:
                self._running = False
                return

            # 从 SharedMemory 读取实际 EEG 数据
            shm_name = msg.metadata.get("shm_name")
            if shm_name:
                shape = msg.metadata.get("shm_shape", ())
                dtype = msg.metadata.get("shm_dtype", "float64")
                if shape:
                    try:
                        raw_data = open_eeg_shm(shm_name, shape=shape, dtype=dtype)
                    except Exception as e:
                        logger.warning(f"读取 SharedMemory 失败: {e}")
                        continue
                    finally:
                        # 释放共享内存
                        self.ipc_bus.release_shm(shm_name)
                else:
                    continue
            elif msg.payload is not None:
                raw_data = msg.payload
            else:
                continue

            # ====== 新增：闸门未开启时，不处理数据 ======
            if not self.system_active:
                continue
            # ============================================

            # 预处理
            try:
                processed, is_clean = self.preprocess.process(raw_data)
            except Exception:
                logger.exception("预处理异常")
                continue

            # 伪迹处理
            if not is_clean:
                if self.preprocess.artifact_rejector:
                    if self.preprocess.artifact_rejector.should_hold():
                        continue  # ZOH: 保持上一周期
                else:
                    continue

            # 入环形缓冲区
            self.ring_buffer.extend(processed)
            chunk_count += 1

            # 发送预处理后 EEG 到 UI（用于瀑布图）
            try:
                self.ipc_bus.send_eeg_vis(processed)
            except Exception:
                pass

    # ═══════════════════════════════════════════════════════════
    # DSP 核心处理
    # ═══════════════════════════════════════════════════════════

    def _process_dsp_cycle(self):
        """执行特征提取 + 标定/控制。"""
        if len(self.ring_buffer) < 100:
            return

        buffer_data = self.ring_buffer.get_data(copy=False)
        sample_rate = self.config.lsl.sample_rate

        # ==================== 新增的 4s 截取逻辑 ====================
        # 计算 4 秒钟对应的采样点数 (例如 4s * 2000Hz = 8000 个点)
        calc_window_s = 4.0
        n_points = int(calc_window_s * sample_rate)

        # 保护机制：如果当前缓冲区里还没攒够 4s 的数据，就拿现有的全部；如果攒够了，就只切出最右侧（最新）的 4s
        if buffer_data.shape[1] > n_points:
            window_data = buffer_data[:, -n_points:]
        else:
            window_data = buffer_data
        # ==========================================================

        # —— 并行特征提取 ——
        # all_features = self.feature_scheduler.compute_all(buffer_data, sample_rate)
        all_features = self.feature_scheduler.compute_all(window_data, sample_rate)
        if not all_features:
            return

        # 聚合特征
        aggregated = {}
        for extractor_name, features in all_features.items():
            for k, v in features.items():
                aggregated[f"{extractor_name}/{k}"] = v
        self._last_features = aggregated

        # 发送特征到 UI
        try:
            self.ipc_bus.send_feature(FeatureResult(
                features=aggregated,
                raw_metrics={"buffer_len": len(self.ring_buffer)},
            ))
        except Exception:
            pass

        # 选取主特征值（优先级: 专注度 > brain_load > alpha_beta_ratio）
        primary = (
            aggregated.get("Welch_PSD/专注度") or
            aggregated.get("Hilbert_Instantaneous/专注度") or
            aggregated.get("Welch_PSD/alpha_beta_ratio") or
            0.5
        )
        self._primary_feature = float(primary)

        # —— 标定实验驱动 ——
        if (self.calibration_sm.phase.value > 0 and
                not self.calibration_sm.is_completed()):
            dt = time.time() - self._last_loop_time
            status = self.calibration_sm.tick(dt, self._primary_feature)
            if status:
                self.ipc_bus.send_status(StatusUpdate(
                    component="calibration",
                    status="running",
                    message=status,
                    progress=self.calibration_sm.progress,
                ))

            if self.calibration_sm.is_completed():
                self._on_calibration_complete()

        # ================= 修改后的闭环控制逻辑 =================
        if self.engine.enabled:
            if self.game_mode == "dynamic":
                # 动态连续游戏：直接计算并下发
                ctrl_out = self.engine.step(self._primary_feature)
                if ctrl_out is not None:
                    try:
                        self.ipc_bus.send_control(ctrl_out)
                    except Exception:
                        pass
            elif self.game_mode == "level":
                # 关卡式游戏：静默收集，不下发
                self.level_states_buffer.append(self._primary_feature)
        # ========================================================

        # # —— 闭环控制 ——
        # if self.engine.enabled:
        #     ctrl_out = self.engine.step(self._primary_feature)
        #     if ctrl_out is not None:
        #         try:
        #             self.ipc_bus.send_control(ctrl_out)
        #         except Exception:
        #             pass

    # ═══════════════════════════════════════════════════════════
    # 标定完成 & 在线学习
    # ═══════════════════════════════════════════════════════════

    def _on_calibration_complete(self):
        """标定完成后的拟合流程。"""
        x, y = self.calibration_sm.get_points_for_fitting()
        if len(x) < 3:
            logger.warning("标定点不足，无法拟合。")
            return

        logger.info(f"执行标定拟合: model={self.current_model.name}, n={len(x)}")
        result = self.current_model.fit(x, y)
        self.optimal_manager.set_baseline(result, self.current_model)

        # 发送拟合结果到 UI
        fit_msg = build_fit_result(self.current_model.name, result)
        try:
            self.ipc_bus.send_fit_result(fit_msg)
        except Exception:
            pass

        logger.info(f"标定拟合完成: R2={result.get('r_squared', 0):.3f}, "
                    f"最优状态={result.get('optimal_state', 50):.3f}")

    def _check_online_learning(self):
        """检查并触发在线模型重拟合。"""
        result = self.optimal_manager.update()
        if result is not None:
            fit_msg = build_fit_result(self.current_model.name, result)
            try:
                self.ipc_bus.send_fit_result(fit_msg)
            except Exception:
                pass
            logger.info(
                f"在线重拟合完成: Target={self.optimal_manager.get_target_state():.4f}"
            )

    # ═══════════════════════════════════════════════════════════
    # 启动 / 停止
    # ═══════════════════════════════════════════════════════════

    def _start_calibration(self, params: dict):
        """根据 UI 参数配置并启动标定。"""
        self.calibration_sm.task_levels = params.get("task_levels", 6)
        diff_min = params.get("difficulty_min", 1)
        diff_max = params.get("difficulty_max", 100)
        self.calibration_sm.difficulty_range = (diff_min, diff_max)
        self.calibration_sm.difficulty_levels = np.linspace(diff_min, diff_max,
                                                            self.calibration_sm.task_levels)

        # 更新拟合模型
        model_type = params.get("model_type", "skew_normal")
        self._switch_model(model_type)

        self.calibration_sm.start()
        logger.info(f"标定已启动: {self.calibration_sm.task_levels} 等级, "
                    f"难度 [{diff_min}, {diff_max}], 模型={model_type}")

    def stop(self):
        """停止 DSP 进程，清理资源。"""
        self._running = False
        self.tcp_sender.close()
        self.feature_scheduler.shutdown()
        logger.info("DSP 算法进程已停止。")


# ═══════════════════════════════════════════════════════════════
# 进程入口函数
# ═══════════════════════════════════════════════════════════════

def dsp_algorithm_process(config: SystemConfig, ipc_bus: IPCMessageBus,
                           simulation: bool = False):
    """
    DSP 算法进程的入口函数 —— 在独立的 multiprocessing.Process 中调用。

    Parameters
    ----------
    config : SystemConfig
    ipc_bus : IPCMessageBus
    simulation : bool
        保留参数，用于将来扩展模拟模式。
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="[DSP-Proc] %(asctime)s %(levelname)s: %(message)s",
    )

    dsp = DSPProcess(config, ipc_bus)
    try:
        dsp.run()
    except KeyboardInterrupt:
        pass
    except Exception:
        logger.exception("DSP 进程异常退出。")
    finally:
        dsp.stop()


def start_dsp_process(config: SystemConfig, ipc_bus: IPCMessageBus) -> Process:
    """启动 DSP 算法进程并返回 Process 对象。"""
    p = Process(
        target=dsp_algorithm_process,
        args=(config, ipc_bus),
        name="DSP-Alg-Proc",
        daemon=True,
    )
    p.start()
    logger.info(f"DSP 算法进程已启动 (PID={p.pid})。")
    return p
