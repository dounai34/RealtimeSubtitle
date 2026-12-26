"""ASR 链路一键诊断：定位「初始化中卡住」到底卡在哪一步。

用法（新开一个 cmd 窗口）：
    cd /d H:\Projects\VibeCodingProjects\RealtimeSubtitle
    .venv\Scripts\python.exe scripts\diag_asr_load.py

依次检查并打印：
  1) HF 环境变量是否生效（离线开关、镜像）
  2) 模型加载（脚本内部强制 HF_HUB_OFFLINE=1，跳过联网校验）
  3) 一次真实推理（顺带验证 CUDA 缺库自动降级 CPU 是否工作）
  4) loopback 捕获 4 秒电平（判断「无声等待」还是「真卡住」）
"""

import os
import sys
import threading
import time
from pathlib import Path

# 必须在 import huggingface_hub / faster_whisper 之前设置（它在 import 时读取）
_hf_offline_before = os.environ.get("HF_HUB_OFFLINE", "(未设置)")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

print("=" * 60)
print("[1/4] 环境检查")
print(f"      HF_HUB_OFFLINE（进入本脚本前）= {_hf_offline_before}")
print(f"      HF_HUB_OFFLINE（本次诊断强制）= {os.environ['HF_HUB_OFFLINE']}")
print(f"      HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
if _hf_offline_before == "(未设置)":
    print("      ※ 上行是“未设置”说明你上次不是用 start.bat 启动的，")
    print("        联网校验没被跳过——这就是卡十几分钟的原因。")

print("[2/4] 加载配置与 ASR 引擎")
from config.settings import load_config  # noqa: E402
from asr import create_asr  # noqa: E402

cfg = load_config()
print(f"      asr.model={cfg.asr.model}  asr.device={cfg.asr.device}")
engine = create_asr(cfg.asr)
engine.warn = lambda msg: print(f"      [引擎告警] {msg}")
print(f"      解析设备：{engine.device} / {engine.compute_type}")

print("[3/4] 用 1.5 秒白噪声做一次真实推理（含 CUDA→CPU 自动降级路径）")
audio = (np.random.randn(24000) * 0.05).astype(np.float32)
try:
    text, lang, elapsed = engine.transcribe(audio, None)
    print(f"      推理完成：耗时 {elapsed:.2f}s（不含首次加载），文本={text!r} 语言={lang}")
    print(f"      实际生效设备：{engine.device} / {engine.compute_type}")
    print("      ✔ ASR 链路正常。若上方显示已降级 CPU，属预期（缺 CUDA 运行库）。")
except Exception as exc:
    print(f"      ✘ 推理异常：{type(exc).__name__}: {exc}")
    print("        请把本脚本完整输出贴给 Claude。")
    sys.exit(1)

print("[4/4] loopback 捕获 4 秒电平测试（判断有没有声音进来）")
try:
    from audio import create_capture  # noqa: E402

    cap = create_capture(cfg.audio.backend)
    print(f"      后端：{cap.describe()}")
    devices = cap.list_loopback_devices()
    print(f"      可捕获输出设备 {len(devices)} 个：")
    for d in devices:
        print(f"        - {d.name}")

    stop = threading.Event()
    peak = {"v": 0.0}

    def on_chunk(samples) -> None:
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size:
            m = float(np.max(np.abs(arr)))
            if m > peak["v"]:
                peak["v"] = m

    threading.Timer(4.0, stop.set).start()
    cap.open_stream(None, on_chunk, stop)  # None = 默认输出设备
    v = peak["v"]
    loud = (v > 100) if v > 1.5 else (v > 0.01)  # int16 与 float 两种量纲
    print(f"      4 秒内峰值幅度 = {v:.4f}")
    if loud:
        print("      ✔ 有声音进入，管线应能分段并触发识别。")
    else:
        print("      ✘ 基本静音！启动后若没播放任何音频，ASR（懒加载）不会加载模型，")
        print("        日志停在「初始化中」属于正常等待。播放有声视频再等 10–30 秒即可。")
except Exception as exc:
    print(f"      ✘ 捕获测试异常：{type(exc).__name__}: {exc}")

print("=" * 60)
print("诊断结束。请把完整输出发给 Claude。")
