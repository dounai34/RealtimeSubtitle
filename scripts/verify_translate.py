"""翻译引擎单条文本验证。

用法：
    python scripts/verify_translate.py                          # 默认 argos（离线）
    python scripts/verify_translate.py --engine deepl --key xxx
    python scripts/verify_translate.py --engine openai --key sk-xxx
    python scripts/verify_translate.py --engine baidu --key APPID:APPKEY
    python scripts/verify_translate.py --engine google_free
    python scripts/verify_translate.py --text "Hello world" --tgt ja

验证点：
1. create_translator 工厂按引擎名正确构造实例；
2. validate()（凭据/依赖检查）与 translate() 全链路可用；
3. 长句自动分段 + 译文拼接（CJK 目标语言不加空格）逻辑正确。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from translate import LANG_NAMES, TranslationError
from translate.factory import create_translator
from config.settings import TranslateConfig, BaiduConfig, DeepLConfig, OpenAIConfig


def main() -> int:
    ap = argparse.ArgumentParser(description="翻译引擎验证")
    ap.add_argument("--engine", default="argos",
                    choices=["argos", "deepl", "openai", "baidu", "google_free"])
    ap.add_argument("--key", default="", help="凭据：deepl/openai 为 key，baidu 为 APPID:KEY")
    ap.add_argument("--src", default="en", help="源语言代码")
    ap.add_argument("--tgt", default="zh", help="目标语言代码")
    ap.add_argument("--text",
                    default="Artificial intelligence is changing the way we watch videos. "
                            "Subtitles can now be generated and translated in real time.",
                    help="待翻译文本（超过 segment_chars 会验证分段逻辑）")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    cfg = TranslateConfig(engine=args.engine)
    if args.engine == "deepl":
        cfg.deepl = DeepLConfig(api_key=args.key)
    elif args.engine == "openai":
        cfg.openai = OpenAIConfig(api_key=args.key)
    elif args.engine == "baidu":
        if ":" not in args.key:
            print("baidu 凭据格式：--key APPID:APPKEY")
            return 1
        appid, _, appkey = args.key.partition(":")
        cfg.baidu = BaiduConfig(app_id=appid.strip(), app_key=appkey.strip())

    try:
        tr = create_translator(cfg)
    except Exception as exc:
        print(f"构造翻译器失败：{exc}")
        return 1

    print(f"[1] 引擎：{type(tr).__name__}，"
          f"{LANG_NAMES.get(args.src, args.src)} → {LANG_NAMES.get(args.tgt, args.tgt)}")
    try:
        tr.validate()  # 凭据/依赖预检（argos 会在此预热 torch）
        t0 = time.perf_counter()
        result = tr.translate(args.text, args.src, args.tgt)
        dt = (time.perf_counter() - t0) * 1000
        print(f"[2] 译文：{result}")
        print(f"    耗时 {dt:.0f}ms")
        return 0
    except TranslationError as exc:
        print(f"翻译失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
