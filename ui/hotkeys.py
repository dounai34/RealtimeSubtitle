"""Windows 全局热键：ctypes RegisterHotKey + 独立消息循环线程。

- "ctrl+alt+t" 这类组合解析为 (修饰键位, 虚拟键码) 后注册；冲突时跳过并返回失败列表。
- 触发通过 Qt 信号送 UI 线程，回调里不要做耗时操作。
- 非 Windows 平台 start() 返回 False，程序其余功能不受影响（README 已注明仅支持 Windows）。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import threading
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, Signal

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODS = {
    "alt": 0x0001, "ctrl": 0x0002, "control": 0x0002,
    "shift": 0x0004, "win": 0x0008,
}
_SPECIAL_VK = {
    "space": 0x20, "enter": 0x0D, "esc": 0x1B, "tab": 0x09,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pgup": 0x21, "pgdn": 0x22,
    **{f"f{i}": 0x70 + i - 1 for i in range(1, 13)},
}


def parse_hotkey(text: str) -> Optional[Tuple[int, int]]:
    """'ctrl+alt+t' → (mods, vk)。非法组合返回 None。"""
    parts = [p.strip().lower() for p in (text or "").split("+") if p.strip()]
    if not parts:
        return None
    mods = 0
    for p in parts[:-1]:
        if p not in _MODS:
            return None
        mods |= _MODS[p]
    key = parts[-1]
    if key in _SPECIAL_VK:
        vk = _SPECIAL_VK[key]
    elif len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    else:
        return None
    return mods, vk


class HotkeyManager(QObject):
    """注册/注销全局热键；触发时发 triggered(动作名) 信号。"""

    triggered = Signal(str)  # 动作名：toggle_run / toggle_overlay / toggle_lock

    def __init__(self, action_hotkeys: Dict[str, str]):
        super().__init__()
        self.action_hotkeys = action_hotkeys  # {"toggle_run": "ctrl+alt+t", ...}
        self._map: Dict[int, str] = {}        # 注册 id → 动作名
        self._thread: Optional[threading.Thread] = None
        self._thread_id = 0

    def start(self) -> List[str]:
        """注册热键并启动消息循环。返回注册失败（冲突/非法）的动作名列表。"""
        if sys.platform != "win32":
            return list(self.action_hotkeys)
        failed: List[str] = []
        next_id = 1
        for action, text in self.action_hotkeys.items():
            parsed = parse_hotkey(text)
            if parsed is None:
                failed.append(action)
                continue
            mods, vk = parsed
            if not ctypes.windll.user32.RegisterHotKey(None, next_id, mods, vk):
                failed.append(action)
                continue
            self._map[next_id] = action
            next_id += 1
        self._thread = threading.Thread(target=self._loop, name="hotkeys", daemon=True)
        self._thread.start()
        return failed

    def stop(self) -> None:
        if sys.platform != "win32":
            return
        for hotkey_id in list(self._map):
            ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
        self._map.clear()
        if self._thread_id:
            ctypes.windll.kernel32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)

    def _loop(self) -> None:
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        msg = wt.MSG()
        # GetMessageW 返回 0（WM_QUIT）或 -1（错误）时退出循环
        while ctypes.windll.user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                action = self._map.get(msg.wParam)
                if action:
                    self.triggered.emit(action)
