"""最小链路验证：音频捕获 → ASR → 控制台打印。

用法：
    python scripts/verify_asr.py                    # 录 8 秒系统声音并转写
    python scripts/verify_asr.py --model tiny       # 指定模型（首次会自动下载）
    python scripts/verify_asr.py --seconds 12       # 指定录制时长

验证点：
1. faster-whisper 能正常加载（首次运行自动下载模型到 HuggingFace 缓存）；
2. 录到的系统声音能被转写成文字并打印识别语言与耗时；
3. 转写耗时 / 音频时长（RTF）< 1.0 说明实时性可行。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from asr import create_asr
from audio import create_capture
from config.settings import ASRConfig


def main() -> int:
    ap = argparse.ArgumentParser(description="音频捕获 → ASR 最小链路")
    ap.add_argument("--seconds", type=float, default=8.0, help="录制时长（秒）")
    ap.add_argument("--model", default="small", help="whisper 模型名")
    ap.add_argument("--language", default="auto", help="源语言，auto 为自动检测")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    backend = create_capture("auto")
    print(f"[1] 捕获后端：{backend.describe()}，请播放一段带语音的视频/音频…")

    chunks: list[np.ndarray] = []
    stop = threading.Event()
    threading.Timer(args.seconds, stop.set).start()
    backend.open_stream(None, chunks.append, stop)
    audio = np.concatenate(chunks)
    print(f"[2] 录得 {len(audio) / 16000:.2f}s 音频，开始加载 ASR（首次运行需下载模型）…")

    engine = create_asr(ASRConfig(model=args.model))
    engine.load()
    print(f"    设备={engine.device} compute_type={engine.compute_type}")

    t0 = time.perf_counter()
    text, lang, elapsed = engine.transcribe(audio, args.language)
    print(f"[3] 识别[{lang}]：{text or '（未识别到语音）'}")
    print(f"    转写耗时 {elapsed:.2f}s（模型调用），加载+总耗时 {time.perf_counter() - t0:.2f}s")
    rtf = elapsed / max(len(audio) / 16000, 1e-6)
    print(f"    RTF（转写/音频时长）= {rtf:.2f}" + ("  ✔ 可实时" if rtf < 1.0 else "  ⚠ 慢于实时，建议换小模型"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
