"""soundcard loopback 捕获（备用后端，Windows/macOS 通用）。

依赖：pip install soundcard
在 Windows 上通过 include_loopback=True 把输出设备映射为可录制的输入。
当 pyaudiowpatch 未提供对应 Python 版本的 wheel 时用这个后端。
"""

from __future__ import annotations

import threading
from typing import Callable, List, Optional

import numpy as np

from .base import AudioCapture, CaptureError, LoopbackDevice, to_16k_mono

_WORK_RATE = 48000  # soundcard 录制采样率，统一重采样到 16k


class SoundcardCapture(AudioCapture):
    backend_name = "soundcard"

    def __init__(self, chunk_ms: int = 100):
        self.chunk_ms = chunk_ms

    def _sc(self):
        import soundcard as sc
        return sc

    def list_loopback_devices(self) -> List[LoopbackDevice]:
        sc = self._sc()
        devices: List[LoopbackDevice] = []
        for sp in sc.all_speakers():
            devices.append(
                LoopbackDevice(
                    id=str(sp.id),
                    name=f"[loopback] {sp.name}",
                    sample_rate=_WORK_RATE,
                    backend=self.backend_name,
                )
            )
        return devices

    def _resolve_speaker(self, sc, device_id: Optional[str]):
        try:
            if device_id:
                for sp in sc.all_speakers():
                    if str(sp.id) == str(device_id):
                        return sp
                raise CaptureError(f"未找到 id={device_id} 的输出设备，请刷新设备列表")
            return sc.default_speaker()
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"获取输出设备失败：{exc}") from exc

    def open_stream(
        self,
        device_id: Optional[str],
        on_chunk: Callable[[np.ndarray], None],
        stop_event: threading.Event,
    ) -> None:
        sc = self._sc()
        speaker = self._resolve_speaker(sc, device_id)
        try:
            mic = sc.get_microphone(speaker.id, include_loopback=True)
        except Exception as exc:
            raise CaptureError(f"该设备不支持 loopback 捕获：{exc}") from exc
        if mic is None:
            raise CaptureError(f"未找到 {speaker.name} 的 loopback 录制设备")

        channels = max(1, min(2, int(getattr(mic, "channels", 2) or 2)))
        frames = max(1, int(_WORK_RATE * self.chunk_ms / 1000))
        try:
            with mic.recorder(samplerate=_WORK_RATE, channels=channels,
                              blocksize=frames) as rec:
                while not stop_event.is_set():
                    data = rec.record(numframes=frames)
                    if data is not None and len(data):
                        on_chunk(to_16k_mono(np.asarray(data, dtype=np.float32), _WORK_RATE))
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"音频流读取中断（设备可能已断开）：{exc}") from exc
