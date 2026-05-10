
"""
集成测试 —— 模拟完整闭环运行流程。

使用 SimulatedLSLReceiver 生成虚拟 EEG 信号，
启动 DSP 进程进行预处理→特征提取→标定→闭环控制，
验证三进程 IPC 数据流的正确性。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import logging
import numpy as np
import threading
import multiprocessing as mp

logging.basicConfig(level=logging.WARNING)


def test_simulated_pipeline():
    """
    模拟完整数据流管线（单进程模式）：
    SimulatedLSL → Preprocess → RingBuffer → FeatureExtract → Controller
    """
    from config import SystemConfig, LSLConfig, PreprocessConfig
    from core.ring_buffer import RingBuffer
    from core.ipc import IPCMessageBus
    from acquisition.lsl_receiver import SimulatedLSLReceiver
    from dsp.preprocessing import PreprocessingPipeline
    from dsp.feature_extractor import FeatureExtractionScheduler, WelchPSDExtractor

    config = SystemConfig()
    config.lsl.channel_count = 8
    config.lsl.sample_rate = 250.0
    config.simulation_mode = True

    bus = IPCMessageBus(max_queue_size=64)

    # 模拟采集
    sim = SimulatedLSLReceiver(config.lsl, bus)

    # 预处理
    pipeline = PreprocessingPipeline(config.preprocess, sample_rate=250.0, n_channels=8)

    # 环形缓冲区
    buf = RingBuffer(maxlen=int(250 * 5), n_channels=8)

    # 特征提取
    scheduler = FeatureExtractionScheduler(max_workers=2)
    scheduler.register("welch", WelchPSDExtractor(sample_rate=250.0, nperseg=128, noverlap=64))

    # 运行模拟采集线程（生成 ~1 秒数据）
    from core.ipc import EEGChunk as EEGChunkMsg

    def run_sim():
        sim._running = True
        for _ in range(20):  # 1秒 @ 50ms/batch
            n_samples = int(250 * 0.05)
            data = sim._generate_chunk(n_samples)
            chunk_msg = EEGChunkMsg(n_channels=8, n_samples=n_samples)
            bus.send_eeg(chunk_msg, data, use_shm=True)
            time.sleep(0.05)
        sim._running = False

    sim_thread = threading.Thread(target=run_sim)
    sim_thread.start()
    sim_thread.join(timeout=5)
    time.sleep(0.1)  # 确保消息已写入Queue

    # 处理接收到的数据
    processed_count = 0
    feature_count = 0
    while True:
        msg = bus.try_recv(bus.eeg_queue)
        if msg is None:
            break
        shm_name = msg.metadata.get("shm_name")
        if shm_name:
            from core.ipc import open_eeg_shm
            data = open_eeg_shm(shm_name, shape=msg.metadata["shm_shape"])
            bus.release_shm(shm_name)

            processed, is_clean = pipeline.process(data)
            buf.extend(processed)
            processed_count += 1

            if len(buf) >= 128:
                features = scheduler.compute_all(buf.get_data(), 250.0)
                if features:
                    feature_count += 1

    assert processed_count > 0, "No data processed"
    assert len(buf) > 0, "RingBuffer empty"
    assert feature_count > 0, "No features computed"

    scheduler.shutdown()
    bus.close_all()

    print(f"  [PASS] Integration: {processed_count} chunks processed, "
          f"{len(buf)} samples buffered, {feature_count} feature cycles")


def test_full_dsp_process():
    """
    测试 DSPProcess 的初始化和基本运行（不依赖真实 LSL）。
    """
    from config import SystemConfig
    from core.ipc import IPCMessageBus
    from dsp.dsp_process import DSPProcess

    config = SystemConfig()
    config.lsl.channel_count = 8
    config.lsl.sample_rate = 250.0

    bus = IPCMessageBus(max_queue_size=64)
    dsp = DSPProcess(config, bus)

    # 验证初始化
    assert dsp.ring_buffer.maxlen > 0
    assert dsp.preprocess is not None
    assert dsp.feature_scheduler is not None
    assert dsp.calibration_sm is not None
    assert dsp.current_model is not None
    assert dsp.current_controller is not None
    assert dsp.engine is not None
    assert not dsp.engine.enabled

    dsp.stop()
    bus.close_all()

    print("  [PASS] DSPProcess: all subsystems initialized correctly")


def test_ipc_flow():
    """
    测试 IPC 三进程消息流（单线程模拟）。
    """
    from core.ipc import (
        IPCMessageBus, FeatureResult, FitResult, ControlOutput, StatusUpdate,
    )
    from config import SystemConfig

    config = SystemConfig()
    bus = IPCMessageBus(max_queue_size=64)

    # 模拟 DSP 发送特征
    features = {"专注度": 0.75, "脑负荷": 0.42}
    bus.send_feature(FeatureResult(features=features))

    msg = bus.feature_queue.get(timeout=1.0)
    assert msg.payload.features["专注度"] == 0.75

    # 模拟标定完成后的拟合结果
    x = np.linspace(0, 100, 200)
    y = 0.3 + 0.5 * np.exp(-0.5 * ((x - 50) / 20) ** 2)
    fit = FitResult(
        model_name="gaussian", params={}, r_squared=0.92,
        x_curve=x, y_curve=y,
        scatter_x=np.array([0, 50, 100]),
        scatter_y=np.array([0.3, 0.8, 0.35]),
        optimal_state=0.78, optimal_difficulty=50.0,
    )
    bus.send_fit_result(fit)

    msg = bus.fit_queue.get(timeout=1.0)
    assert msg.payload.r_squared == 0.92

    # 模拟控制输出
    ctrl = ControlOutput(
        control_value=2.5, error=0.05,
        target_state=0.78, actual_state=0.73,
        controller_name="PID",
    )
    bus.send_control(ctrl)

    msg = bus.control_queue.get(timeout=1.0)
    assert msg.payload.control_value == 2.5
    assert msg.payload.controller_name == "PID"

    # 模拟状态更新
    bus.send_status(StatusUpdate(component="dsp", status="running", message="OK"))
    msg = bus.status_queue.get(timeout=1.0)
    assert msg.payload.message == "OK"

    bus.close_all()
    print("  [PASS] IPC flow: feature + fit + control + status all delivered")


if __name__ == "__main__":
    print("=== test_integration ===")
    test_simulated_pipeline()
    test_full_dsp_process()
    test_ipc_flow()
    print("=== test_integration: ALL PASSED ===\n")
