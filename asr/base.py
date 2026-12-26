"""ASR 引擎抽象接口。

接口：load() → transcribe(audio, language) -> (text, detected_lang, 耗时秒)。
新增引擎（如云端 Whisper API）实现本接口并在 faster_whisper_engine.create_asr
的工厂里注册即可，管线无需改动。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


class ASREngine(ABC):
    name: str = "unknown"

    @abstractmethod
    def load(self) -> None:
        """加载模型（耗时操作，应在 ASR 线程内首次调用，UI 不阻塞）。"""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Tuple[str, str, float]:
        """audio: float32 16k mono。
        返回 (识别文本, 语言代码, 转写耗时秒)。language=None 表示自动检测。"""

    def unload(self) -> None:
        """释放资源；默认无操作。"""
