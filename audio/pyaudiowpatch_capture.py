"""WASAPI loopback 捕获（Windows 首选后端）。

基于 PyAudioWPatch —— PyAudio 的 WASAPI loopback 分支，无需虚拟声卡驱动。
依赖：pip install pyaudiowpatch
"""

from __future__ import annotations

import threading
from typing import Callable, List, Optional

import numpy as np

from .base import AudioCapture, CaptureError, LoopbackDevice, to_16k_mono


class PyAudioWPatchCapture(AudioCapture):
    backend_name = "pyaudiowpatch"

    def __init__(self, chunk_ms: int = 100):
        self.chunk_ms = chunk_ms

    def _pyaudio(self):
        import pyaudiowpatch as pyaudio  # 延迟导入，未安装时不拖累 soundcard 后端
        return pyaudio

    def list_loopback_devices(self) -> List[LoopbackDevice]:
        pyaudio = self._pyaudio()
        devices: List[LoopbackDevice] = []
        with pyaudio.PyAudio() as p:
            for info in p.get_loopback_device_info_generator():
                devices.append(
                    LoopbackDevice(
                        id=str(info["index"]),
                        name=str(info["name"]).strip(),
                        sample_rate=int(info["defaultSampleRate"]),
                        backend=self.backend_name,
                    )
                )
        return devices

    def _resolve_device(self, p, device_id: Optional[str]) -> dict:
        """返回设备信息 dict。device_id=None 时选默认输出设备对应的 loopback。"""
        pyaudio = self._pyaudio()  # paWASAPI 常量所在模块；open_stream 的局部名传不进来
        if device_id is not None and device_id != "":
            for info in p.get_loopback_device_info_generator():
                if str(info["index"]) == str(device_id):
                    return dict(info)
            raise CaptureError(f"未找到 id={device_id} 的 loopback 设备，请刷新设备列表")
        try:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        except OSError as exc:
            raise CaptureError(f"本机没有可用的 WASAPI 输出设备：{exc}") from exc
        if default_out.get("isLoopbackDevice"):
            return dict(default_out)
        # 默认输出本身不是 loopback，按名字匹配它的 loopback 镜像设备
        for info in p.get_loopback_device_info_generator():
            if default_out["name"] in info["name"]:
                return dict(info)
        raise CaptureError("未能定位默认输出设备的 loopback，请在设备列表中手动选择")

    def open_stream(
        self,
        device_id: Optional[str],
        on_chunk: Callable[[np.ndarray], None],
        stop_event: threading.Event,
    ) -> None:
        pyaudio = self._pyaudio()
        p = pyaudio.PyAudio()
        try:
            device = self._resolve_device(p, device_id)
            rate = int(device["defaultSampleRate"])
            channels = max(1, int(device["maxInputChannels"]))
            frames = max(1, int(rate * self.chunk_ms / 1000))
            try:
                stream = p.open(
                    format=pyaudio.paFloat32,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=int(device["index"]),
                    frames_per_buffer=frames,
                )
            except OSError as exc:
                raise CaptureError(f"打开 loopback 流失败（{device['name']}）：{exc}") from exc

            with stream:
                while not stop_event.is_set():
                    try:
                        data = stream.read(frames, exception_on_overflow=False)
                    except OSError as exc:
                        raise CaptureError(f"音频流读取中断（设备可能已断开）：{exc}") from exc
                    arr = np.frombuffer(data, dtype=np.float32).reshape(-1, channels)
                    if arr.size:
                        on_chunk(to_16k_mono(arr, rate))
        finally:
            p.terminate()
