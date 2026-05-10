
"""
BCI 实时闭环控制系统 —— 主入口。

启动三个独立进程：
  1. LSL 数据采集进程（或模拟信号进程）
  2. DSP 算法与控制进程
  3. UI 渲染主进程（当前进程）

用法：
  python main.py                    # 真实 LSL 模式
  python main.py --sim              # 模拟信号模式（无硬件调试）
  python main.py --sim --no-dsp     # 仅 UI（无后端进程）
"""

import sys
import argparse
import logging
import signal
import time

from config import SystemConfig, global_config
from core.ipc import IPCMessageBus


def parse_args():
    p = argparse.ArgumentParser(description="BCI 实时闭环控制系统")
    p.add_argument("--sim", action="store_true", help="使用模拟 EEG 信号（无需真实放大器）")
    p.add_argument("--no-dsp", action="store_true", help="不启动 DSP 进程（仅 UI）")
    p.add_argument("--log-level", default="INFO", help="日志级别")
    return p.parse_args()


def setup_logging(level: str):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("main")

    logger.info("=" * 50)
    logger.info("BCI 实时闭环控制系统 v2.0 启动")
    logger.info(f"  模拟模式: {args.sim}")
    logger.info(f"  LSL 流: {global_config.lsl.stream_name}")
    logger.info(f"  采样率: {global_config.lsl.sample_rate} Hz")
    logger.info(f"  通道数: {global_config.lsl.channel_count}")
    logger.info("=" * 50)

    # ——— IPC 总线 ———
    ipc_bus = IPCMessageBus(max_queue_size=256)

    # ——— LSL 采集进程 ———
    lsl_proc = None
    if not args.no_dsp:
        from acquisition.lsl_receiver import start_lsl_process
        lsl_proc = start_lsl_process(
            config=global_config.lsl,
            ipc_bus=ipc_bus,
            simulation=args.sim,
        )
        logger.info(f"LSL 采集进程已启动 (PID={lsl_proc.pid})")

        # ——— DSP 算法进程 ———
        from dsp.dsp_process import start_dsp_process
        dsp_proc = start_dsp_process(
            config=global_config,
            ipc_bus=ipc_bus,
        )
        logger.info(f"DSP 算法进程已启动 (PID={dsp_proc.pid})")

    # ——— UI 主进程（当前进程） ———
    try:
        from ui.main_window import run_ui
        run_ui(ipc_bus, global_config)
    except KeyboardInterrupt:
        logger.info("收到退出信号。")
    finally:
        # ——— 清理 ———
        logger.info("正在关闭子系统...")
        ipc_bus.close_all()

        if lsl_proc and lsl_proc.is_alive():
            lsl_proc.join(timeout=3)
        if not args.no_dsp and 'dsp_proc' in dir():
            dsp_proc.join(timeout=3)

        logger.info("系统已停止。")


if __name__ == "__main__":
    main()
