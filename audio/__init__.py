"""audio 包：系统音频 loopback 捕获 + VAD 分段。"""

from .base import AudioCapture, CaptureError, LoopbackDevice, TARGET_RATE
from .pyaudiowpatch_capture import PyAudioWPatchCapture
from .soundcard_capture import SoundcardCapture
from .chunker import create_segmenter


def create_capture(backend: str) -> AudioCapture:
    """按配置选择捕获后端；auto 时优先 pyaudiowpatch（Windows WASAPI 专用）。"""
    name = (backend or "auto").lower()
    if name == "pyaudiowpatch":
        return PyAudioWPatchCapture()
    if name == "soundcard":
        return SoundcardCapture()
    try:
        return PyAudioWPatchCapture()
    except ImportError:
        return SoundcardCapture()


__all__ = [
    "AudioCapture", "CaptureError", "LoopbackDevice", "TARGET_RATE",
    "PyAudioWPatchCapture", "SoundcardCapture", "create_capture", "create_segmenter",
]
