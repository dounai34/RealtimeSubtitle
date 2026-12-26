"""silero-vad 封装（复用 faster-whisper 内置的 ONNX 模型，零额外依赖）。

faster-whisper 自带 SileroVADModel（onnxruntime），这里只做薄封装：
- load(): 懒加载模型，任何异常都视为"VAD 不可用"，由 chunker 降级。
- prob(frame): 输入恰好 512 个采样（32ms @16k），返回语音概率标量。
  为兼容 faster-whisper 不同版本的调用约定，做 try/except 自适应。
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class VADUnavailable(Exception):
    """silero-vad 模型加载失败（faster-whisper 版本差异/模型下载失败等）。"""


_FRAME = 512


class SileroVAD:
    def __init__(self):
        self._model: Optional[object] = None
        self._batched_call = False  # True: 输入 (1,512)，False: 输入 (512,)

    def load(self) -> None:
        try:
            from faster_whisper.vad import SileroVADModel
        except Exception as exc:
            raise VADUnavailable(f"无法导入 faster_whisper.vad：{exc}") from exc

        # 首选官方加载器 get_vad_model()（faster-whisper 1.x 各版本都有，
        # onnx 模型随包内置无需联网；不同版本构造参数差异大，别手搓 SileroVADModel(...)）
        model = None
        try:
            from faster_whisper.vad import get_vad_model
            model = get_vad_model()
        except Exception:
            model = None
        if model is None:
            try:
                try:
                    model = SileroVADModel()
                except TypeError:
                    model = SileroVADModel(use_v4=True)
            except Exception as exc:
                raise VADUnavailable(f"silero-vad 模型初始化失败：{exc}") from exc
        self._model = model

        # 用一段静音探测调用约定，探测失败 → 视为不可用
        silence = np.zeros(_FRAME, dtype=np.float32)
        try:
            self.prob(silence)
        except Exception as exc:
            raise VADUnavailable(f"silero-vad 调用探测失败：{exc}") from exc

    @property
    def frame_size(self) -> int:
        return _FRAME

    def reset(self) -> None:
        """重置 RNN 内部状态（每段语音结束后调用，防止状态串扰）。"""
        if self._model is None:
            return
        reset = getattr(self._model, "reset_states", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass

    def prob(self, frame: np.ndarray) -> float:
        """输入 (512,) float32，返回该帧语音概率 0~1。"""
        assert self._model is not None
        frame = np.ascontiguousarray(frame, dtype=np.float32)
        if self._batched_call:
            out = self._model(frame[None, :])
        else:
            try:
                out = self._model(frame)
            except Exception:
                self._batched_call = True
                out = self._model(frame[None, :])
        arr = np.asarray(out, dtype=np.float32).ravel()
        if arr.size == 0:
            return 0.0
        return float(arr[0])
