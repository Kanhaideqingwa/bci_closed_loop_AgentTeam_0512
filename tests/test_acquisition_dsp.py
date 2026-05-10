
"""
acquisition + dsp 模块测试 —— LSL采集、预处理、特征提取、标定、控制器。

使用虚拟信号验证信号处理管线的正确性。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)


# ═══════════════════════════════════════════════════════════════
# 测试 1: 预处理管线
# ═══════════════════════════════════════════════════════════════

def test_preprocessing():
    """测试高通滤波、空间滤波、伪迹拒绝。"""
    from dsp.preprocessing import (
        StatefulHighpassFilter, CARFilter, LaplacianFilter,
        NoSpatialFilter, ArtifactRejector, PreprocessingPipeline,
    )
    from config import PreprocessConfig

    # 高通滤波: DC去除
    hp = StatefulHighpassFilter(cutoff=0.5, sample_rate=1000.0, order=4)
    t = np.linspace(0, 4, 4000)  # 4秒
    test_signal = 50.0 + 10.0 * np.sin(2 * np.pi * 10.0 * t)
    chunk = np.tile(test_signal, (16, 1))
    filtered = hp.apply(chunk)
    # 后期DC应减少 >90%
    remaining_dc = np.mean(filtered[:, 3000:])
    reduction = (50.0 - abs(remaining_dc)) / 50.0 * 100
    assert reduction > 90, f"DC reduction only {reduction:.1f}%"

    # 跨chunk连续性
    hp2 = StatefulHighpassFilter(cutoff=0.5, sample_rate=1000.0)
    for i in range(4):
        c = 50.0 + 10.0 * np.sin(2 * np.pi * 10.0 * np.linspace(i, i+1, 1000))
        c = np.tile(c, (8, 1))
        out = hp2.apply(c)
    final_mean = np.mean(out[:, -200:])
    assert abs(final_mean) < 2.0

    # CAR 空间滤波
    car = CARFilter(n_channels=32)
    data = np.random.randn(32, 100) + np.arange(32).reshape(-1, 1) * 5.0
    out_car = car.apply(data)
    assert abs(np.mean(out_car)) < 1e-6  # 零均值

    # Laplacian
    lap = LaplacianFilter(n_channels=32)
    out_lap = lap.apply(data)
    assert out_lap.shape == data.shape

    # NoSpatial
    nsf = NoSpatialFilter(n_channels=32)
    assert np.allclose(nsf.apply(data), data)

    # 伪迹拒绝
    ar = ArtifactRejector(threshold_uv=100.0, hold_duration=3)
    clean = np.random.randn(32, 100) * 20.0
    assert ar.check(clean) is True

    dirty = clean.copy()
    dirty[5, 20:30] = 150.0
    assert ar.check(dirty) is False
    assert ar.should_hold() is True

    # ZOH 过期检查
    for _ in range(4):
        ar.check(dirty)
    assert ar.should_hold() is False  # 超过 hold_duration

    # 完整管线
    config = PreprocessConfig(spatial_filter="CAR")
    pipeline = PreprocessingPipeline(config, sample_rate=1000.0, n_channels=32)
    processed, is_clean = pipeline.process(data)
    assert processed.shape == data.shape
    assert is_clean is True

    # 动态切换
    pipeline.set_spatial_filter("Laplacian")
    assert pipeline.spatial_filter_name == "Laplacian"
    pipeline.set_spatial_filter("None")
    assert pipeline.spatial_filter_name == "None"

    print("  [PASS] Preprocessing: HP+zi + CAR/Lap/None + Artifact(ZOH)")


# ═══════════════════════════════════════════════════════════════
# 测试 2: 特征提取
# ═══════════════════════════════════════════════════════════════

def test_feature_extraction():
    """测试 Welch PSD 和 Hilbert 特征提取。"""
    from dsp.feature_extractor import (
        WelchPSDExtractor, HilbertExtractor, FeatureExtractionScheduler,
    )

    # 生成模拟EEG: 强alpha(10Hz) + 中等beta(20Hz)
    t = np.linspace(0, 2, 2000)
    eeg = np.zeros((2000, 32))
    for ch in range(32):
        eeg[:, ch] = (
            15 * np.sin(2 * np.pi * 10 * t) +
            8 * np.sin(2 * np.pi * 20 * t) +
            5 * np.random.randn(2000)
        )

    # Welch PSD
    welch = WelchPSDExtractor(sample_rate=1000.0)
    f = welch.compute(eeg)
    required = ["专注度", "脑负荷", "放松度", "疲劳度", "alpha_rel", "beta_rel"]
    for k in required:
        assert k in f, f"Missing feature: {k}"
    assert f["alpha_rel"] > 0.3  # 10Hz alpha 应占主导

    # Hilbert
    t_long = np.linspace(0, 3, 3000)
    eeg_long = np.zeros((3000, 32))
    for ch in range(32):
        eeg_long[:, ch] = (
            15 * np.sin(2 * np.pi * 10 * t_long) +
            8 * np.sin(2 * np.pi * 20 * t_long) +
            3 * np.random.randn(3000)
        )
    hilbert = HilbertExtractor(sample_rate=1000.0)
    fh = hilbert.compute(eeg_long)
    assert "专注度" in fh

    # 并行调度器
    scheduler = FeatureExtractionScheduler(max_workers=2)
    scheduler.register("welch", welch)
    scheduler.register("hilbert", hilbert)
    assert len(scheduler.list_active()) == 2

    results = scheduler.compute_all(eeg, 1000.0)
    assert "welch" in results and "hilbert" in results

    scheduler.unregister("hilbert")
    assert len(scheduler.list_active()) == 1

    scheduler.shutdown()
    print("  [PASS] Welch PSD + Hilbert + Scheduler")


# ═══════════════════════════════════════════════════════════════
# 测试 3: 标定 + 拟合
# ═══════════════════════════════════════════════════════════════

def test_calibration_and_fitting():
    """测试标定状态机 + 5种拟合模型。"""
    from dsp.calibration import (
        CalibrationStateMachine, CalibrationPhase,
        SkewNormalModel, SigmoidModel, ExponentialDecayModel,
        GaussianModel, LinearModel, run_fitting, build_fit_result,
    )

    # 状态机
    sm = CalibrationStateMachine(
        rest_duration=1.0, task_levels=3,
        task_duration=0.5, rest_between=0.3,
        difficulty_range=(10, 90),
    )
    sm.start()
    assert sm.phase == CalibrationPhase.RESTING

    feat_seq = [0.5, 0.6, 0.45, 0.55, 0.7, 0.65, 0.8, 0.75]
    feat_idx = 0
    for _ in range(30):
        if sm.is_completed():
            break
        sm.tick(0.3, feat_seq[feat_idx % len(feat_seq)])
        feat_idx += 1
    assert sm.is_completed()
    assert len(sm.collected_points) == 4  # 1 rest + 3 levels

    x, y = sm.get_points_for_fitting()
    assert len(x) == 4

    # 5种模型拟合
    x_data = np.array([0, 20, 40, 60, 80, 100], dtype=float)
    y_data = np.array([0.3, 0.55, 0.78, 0.72, 0.50, 0.35])

    models = {
        "skew_normal": SkewNormalModel(),
        "sigmoid": SigmoidModel(),
        "exponential": ExponentialDecayModel(),
        "gaussian": GaussianModel(),
        "linear": LinearModel(),
    }

    best_r2, best_name = -999, ""
    for name, m in models.items():
        r = m.fit(x_data, y_data)
        r2 = r["r_squared"]
        assert "params" in r
        assert "curve_x" in r and "curve_y" in r
        assert "optimal_state" in r
        if r2 > best_r2:
            best_r2, best_name = r2, name
        # 预测
        y_pred = m.predict(x_data)
        assert y_pred.shape == x_data.shape

    assert best_r2 > 0.5  # 至少一个模型应有好的拟合

    # run_fitting + build_fit_result
    result = run_fitting("gaussian", x_data, y_data)
    fit_msg = build_fit_result("gaussian", result)
    assert fit_msg.model_name == "gaussian"
    assert fit_msg.r_squared > 0.5

    print(f"  [PASS] CalibrationSM + 5 models (best: {best_name}, R2={best_r2:.3f})")


# ═══════════════════════════════════════════════════════════════
# 测试 4: 控制器
# ═══════════════════════════════════════════════════════════════

def test_controllers():
    """测试 PID / DiscretePID / Fuzzy / Bayesian 控制器。"""
    from dsp.controller import (
        PIDController, DiscretePIDController,
        BayesianOptimizer, FuzzyController,
    )

    # PID (增量式)
    pid = PIDController(control_rate=10.0, kp=0.5, ki=0.05, kd=0.1, incremental=True)
    errors = [1.0, 0.8, 0.5, 0.3, 0.1, 0.05, 0.02, 0.01]
    outputs = [pid.step(e, 0.1) for e in errors]
    assert abs(outputs[-1]) < 0.5  # 应收敛

    comps = pid.get_components()
    assert "p_term" in comps and "i_term" in comps and "d_term" in comps

    # PID (位置式)
    pid2 = PIDController(control_rate=10.0, kp=0.5, ki=0.05, kd=0.1, incremental=False)
    u = pid2.step(1.0, 0.1)
    assert isinstance(u, float)

    # 动态调参
    pid.set_params(kp=0.8, ki=0.02)
    assert pid.kp == 0.8 and pid.ki == 0.02

    # 死区
    tiny = pid.step(0.001, 0.1)
    assert tiny == 0.0

    # 离散 PID
    dpid = DiscretePIDController(control_rate=10.0, num_levels=10, output_step=1.0)
    out = dpid.step(0.8, 0.1)
    assert out == round(out)  # 必须是整数

    # 模糊控制
    fuzzy = FuzzyController(error_range=(-1.0, 1.0), output_range=(-10.0, 10.0))
    out_pos = fuzzy.step(0.8, 0.1)
    out_neg = fuzzy.step(-0.8, 0.1)
    assert out_pos < 0 and out_neg > 0  # 反向调节

    # 贝叶斯优化
    bayes = BayesianOptimizer(param_bounds=(1.0, 100.0))
    sim_errors = [0.5, 0.3, 0.4, 0.2, 0.15, 0.1]
    suggestions = [bayes.step(e, 0.1) for e in sim_errors]
    for s in suggestions:
        assert 1.0 <= s <= 100.0
    best_x, best_y = bayes.get_best()
    assert best_x is not None

    print("  [PASS] PID(incremental/positional) + Discrete + Fuzzy + Bayesian")


# ═══════════════════════════════════════════════════════════════
# 测试 5: 闭环引擎
# ═══════════════════════════════════════════════════════════════

def test_closed_loop_engine():
    """测试闭环引擎 + TCP发送 + 在线学习集成。"""
    import time
    from dsp.controller import PIDController, TCPSender, ClosedLoopEngine
    from dsp.optimizer import OptimalStateManager
    from dsp.calibration import GaussianModel
    from config import OnlineLearningConfig

    np.random.seed(42)

    # 离线标定
    model = GaussianModel()
    x_data = np.linspace(10, 90, 7)
    y_data = 0.3 + 0.5 * np.exp(-0.5 * ((x_data - 50) / 20) ** 2)
    fit = model.fit(x_data, y_data)

    # 最优状态管理器
    osm = OptimalStateManager(OnlineLearningConfig(
        enable_online_learning=True,
        ema_alpha=0.1,
        refit_interval_s=1.0,
        window_size=20,
    ))
    osm.set_baseline(fit, model)
    baseline = osm.get_target_state()
    assert baseline > 0

    # 闭环引擎
    pid = PIDController(control_rate=10.0, kp=0.5, ki=0.05, kd=0.1)
    tcp = TCPSender(host="127.0.0.1", port=12349)
    engine = ClosedLoopEngine(pid, tcp, osm, control_rate_hz=10.0)

    engine.enable()
    assert engine.enabled

    # 模拟闭环运行（快速连续控制）
    states = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.72]
    for i, s in enumerate(states):
        out = engine.step(s)
        # 添加在线样本
        osm.add_online_sample(50 + i * 2, s)
        time.sleep(0.02)

    status = engine.get_status()
    assert "difficulty" in status

    engine.disable()
    assert not engine.enabled

    tcp.close()
    print(f"  [PASS] ClosedLoopEngine: difficulty={status['difficulty']:.2f}, target={status['target_state']:.4f}")


if __name__ == "__main__":
    print("=== test_acquisition_dsp ===")
    test_preprocessing()
    test_feature_extraction()
    test_calibration_and_fitting()
    test_controllers()
    test_closed_loop_engine()
    print("=== test_acquisition_dsp: ALL PASSED ===\n")
