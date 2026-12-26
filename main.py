"""实时视频翻译悬浮字幕 - 程序入口。

用法：
    python main.py

首次运行说明：
- faster-whisper 会自动下载所选模型（默认 small，约 460MB，缓存于 HuggingFace 目录）；
- argos 为默认翻译引擎，需先安装语言对，例如：
    argospm install translate-en_zh
- 配置持久化在项目根目录 config.json（可参考 config.example.json）。
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from config.settings import load_config
from ui.main_window import MainWindow


def main() -> int:
    # Windows 控制台默认 GBK：重定向为 UTF-8，print 失败也不致命
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    app = QApplication(sys.argv)
    app.setApplicationName("RealtimeSubtitle")
    app.setQuitOnLastWindowClosed(True)

    cfg = load_config()
    win = MainWindow(cfg)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
