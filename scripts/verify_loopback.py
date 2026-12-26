"""WASAPI loopback 捕获验证脚本。

用法：
    python scripts/verify_loopback.py                # 列出设备 + 用默认输出录 5 秒
    python scripts/verify_loopback.py --seconds 8    # 指定录音秒数
    python scripts/verify_loopback.py --device 2     # 按列表序号选择设备

验证点：
1. 能枚举到本机可捕获的输出设备（WASAPI loopback，失败时回退 soundcard）；
2. open_stream 持续回调 16kHz 单声道 float32 数据块；
3. 播放音乐/视频时每秒 RMS 明显大于静音时的 RMS，证明抓到的是系统声音。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio import create_capture


def main() -> int:
    ap = argparse.ArgumentParser(description="验证系统音频 loopback 捕获")
    ap.add_argument("--seconds", type=float, default=5.0, help="录制时长（秒）")
    ap.add_argument("--device", type=int, default=None,
                    help="设备序号（对应列表输出的 #N），缺省用默认输出设备")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    backend = create_capture("auto")
    print(f"[1] 捕获后端：{backend.describe()}")

    devices = backend.list_loopback_devices()
    if not devices:
        print("未发现可捕获的输出设备。请确认系统有声卡且至少有一个输出设备在播放。")
        return 1
    for i, d in enumerate(devices):
        print(f"    #{i} {d.name}  ({d.sample_rate}Hz, backend={d.backend}, id={d.id!r})")

    device_id = None
    if args.device is not None:
        if not 0 <= args.device < len(devices):
            print(f"设备序号超出范围：0..{len(devices) - 1}")
            return 1
        device_id = devices[args.device].id

    print(f"[2] 开始捕获 {args.seconds:.0f} 秒…"
          f"（请现在播放一段音乐或视频）")
    chunks: list[np.ndarray] = []
    stop = threading.Event()
    threading.Timer(args.seconds, stop.set).start()

    def on_chunk(samples: np.ndarray) -> None:
        chunks.append(samples)
        rms = float(np.sqrt(np.mean(np.square(samples))))
        bar = "#" * int(min(rms, 1.0) * 40)
        print(f"    chunk {len(samples) / 16000:.2f}s  RMS={rms:.4f} {bar}")

    try:
        backend.open_stream(device_id, on_chunk, stop)
    except Exception as exc:
        print(f"捕获失败：{exc}")
        return 1

    total = sum(len(c) for c in chunks) / 16000
    if not chunks:
        print("未收到任何音频数据 → 失败")
        return 1
    all_pcm = np.concatenate(chunks)
    overall = float(np.sqrt(np.mean(np.square(all_pcm))))
    print(f"[3] 共收到 {len(chunks)} 块 / {total:.2f}s 音频，整体 RMS={overall:.4f}")
    print("结论：捕获正常。" if overall > 1e-4 else
          "整体 RMS 接近 0 → 疑似静音。请确认播放音量，或检查是否选择了正确的输出设备。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
