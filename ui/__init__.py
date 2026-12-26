"""UI 包：悬浮字幕窗 + 主控窗口 + 全局热键。"""

from .overlay import SubtitleOverlay
from .hotkeys import HotkeyManager, parse_hotkey
from .main_window import MainWindow

__all__ = ["SubtitleOverlay", "HotkeyManager", "parse_hotkey", "MainWindow"]
