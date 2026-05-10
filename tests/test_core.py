
"""
core 模块测试 —— RingBuffer, IPCMessageBus, PluginRegistry。

使用虚拟信号验证基础模块的正确性。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)


def test_ring_buffer():
    """测试环形缓冲区基本操作。"""
    from core.ring_buffer import RingBuffer, MultiChannelRingBuffer

    # RingBuffer
    rb = RingBuffer(maxlen=1000, n_channels=32)
    assert len(rb) == 0
    assert rb.is_empty
    assert not rb.is_full

    chunk = np.random.randn(32, 50)
    rb.extend(chunk)
    assert len(rb) == 50
    assert rb.get_data().shape == (50, 32)
    assert rb.get_recent(20).shape == (20, 32)
    assert rb.get_data_by_channel().shape == (32, 50)

    # 追加第二个 chunk（验证滑动淘汰）
    chunk2 = np.random.randn(32, 100)
    rb.extend(chunk2)
    assert len(rb) == 150
    assert rb.get_recent(150).shape == (150, 32)

    # 清空
    rb.clear()
    assert len(rb) == 0

    # MultiChannelRingBuffer
    mcb = MultiChannelRingBuffer(maxlen=500, n_channels=8)
    mcb.extend(np.random.randn(8, 30))
    assert mcb.get_data().shape == (30, 8)
    assert mcb.get_channel_data(3).shape == (30, 1)

    print("  [PASS] RingBuffer + MultiChannelRingBuffer")


def test_ipc_messages():
    """测试 IPC 消息数据结构和 MessageBus。"""
    from core.ipc import (
        Message, EEGChunk, FeatureResult, FitResult,
        ControlOutput, UICommand, StatusUpdate, MsgType,
        IPCMessageBus, create_eeg_shm, open_eeg_shm, release_eeg_shm,
    )

    # 消息构造
    msg = Message(msg_type=MsgType.EEG_CHUNK, payload={"test": True})
    assert msg.msg_type == MsgType.EEG_CHUNK

    chunk = EEGChunk(n_channels=32, n_samples=50)
    assert chunk.n_channels == 32

    feat = FeatureResult(features={"attention": 0.75})
    assert feat.features["attention"] == 0.75

    ctrl = ControlOutput(control_value=5.0, error=0.1,
                         target_state=0.6, actual_state=0.5,
                         controller_name="PID")
    assert ctrl.control_value == 5.0

    fit = FitResult(model_name="gaussian", params={}, r_squared=0.95,
                    x_curve=np.array([]), y_curve=np.array([]),
                    scatter_x=np.array([]), scatter_y=np.array([]),
                    optimal_state=0.72, optimal_difficulty=50.0)
    assert fit.r_squared == 0.95

    # IPCMessageBus
    bus = IPCMessageBus(max_queue_size=64)

    # SharedMemory 传输
    raw_data = np.random.randn(32, 50).astype(np.float32)
    eeg_chunk = EEGChunk(n_channels=32, n_samples=50)
    bus.send_eeg(eeg_chunk, raw_data, use_shm=True)

    msg = bus.eeg_queue.get(timeout=2.0)
    shm_name = msg.metadata.get("shm_name")
    assert shm_name is not None

    data = open_eeg_shm(shm_name, shape=(32, 50))
    assert np.allclose(data, raw_data)

    bus.release_shm(shm_name)
    bus.close_all()

    print("  [PASS] IPC Messages + SharedMemory + MessageBus")


def test_plugin_registry():
    """测试插件注册表。"""
    from core.plugin_base import (
        plugin_registry, register_plugin,
        SpatialFilter, FeatureExtractor, FittingModel, Controller,
    )

    # 注册测试插件
    @register_plugin("spatial_filter", "TestFilter")
    class TestSpatial(SpatialFilter):
        def apply(self, data): return data
        @property
        def name(self): return "TestFilter"

    @register_plugin("controller", "TestCtrl")
    class TestCtrl(Controller):
        def step(self, error, dt=None): return 0.0
        def reset(self): pass
        @property
        def name(self): return "TestCtrl"

    # 查询
    assert "TestFilter" in plugin_registry.plugin_names("spatial_filter")
    assert "TestCtrl" in plugin_registry.plugin_names("controller")

    # 实例化
    instance = plugin_registry.create("spatial_filter", "TestFilter", n_channels=8)
    assert instance.name == "TestFilter"

    # 注销
    plugin_registry.unregister("spatial_filter", "TestFilter")
    assert "TestFilter" not in plugin_registry.plugin_names("spatial_filter")

    print("  [PASS] PluginRegistry + register/unregister")


if __name__ == "__main__":
    print("=== test_core ===")
    test_ring_buffer()
    test_ipc_messages()
    test_plugin_registry()
    print("=== test_core: ALL PASSED ===\n")
