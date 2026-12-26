"""音频捕获抽象接口与公共工具。

接口约定：
- list_loopback_devices(): 枚举可用 loopback 设备（供 UI 下拉框）。
- open_stream(device_id, on_chunk, stop_event): 阻塞式捕获循环。
  每收到约 chunk_ms 的音频就回调 on_chunk(np.ndarray float32 16k mono)。
  stop_event 置位后尽快返回；设备拔出等异常抛 CaptureError。

新增后端只需继承 AudioCapture，不改动管线。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

# 16k 单声道是 ASR 标准输入
TARGET_RATE = 16000


class CaptureError(Exception):
    """捕获失败（设备不存在/被拔出/被独占等）。"""


@dataclass
class LoopbackDevice:
    id: str          # 后端自定义字符串 id，用于配置持久化
    name: str        # 显示名
    sample_rate: int
    backend: str     # pyaudiowpatch | soundcard


def to_16k_mono(data: np.ndarray, src_rate: int) -> np.ndarray:
    """任意声道数/采样率的 float32 数组 → 16k 单声道 float32。

    用 numpy 线性插值重采样：ASR 对相位保真要求不高，实现零依赖即可。
    """
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32, copy=False)
    if src_rate == TARGET_RATE or len(data) == 0:
        return data
    n_out = int(round(len(data) * TARGET_RATE / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(data), endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, data).astype(np.float32)


class AudioCapture(ABC):
    backend_name: str = "unknown"
    chunk_ms: int = 100

    @abstractmethod
    def list_loopback_devices(self) -> List[LoopbackDevice]:
        """枚举可捕获的 loopback 设备。"""

    @abstractmethod
    def open_stream(
        self,
        device_id: Optional[str],
        on_chunk: Callable[[np.ndarray], None],
        stop_event,
    ) -> None:
        """阻塞式捕获。device_id=None 表示默认输出设备。"""

    def describe(self) -> str:
        return self.backend_name
