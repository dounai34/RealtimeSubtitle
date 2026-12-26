"""管线中流转的核心数据模型。

数据流向：
    AudioChunk（音频捕获线程产出）
      → SpeechSegment（分块线程按 VAD/定时边界切出）
        → ASRResult（ASR 线程转写结果）
          → SubtitleItem（翻译线程产出，交给 UI 显示）

所有模块只依赖本文件的 dataclass，互不 import 对方实现，保证可插拔。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 管线内部统一采样率：whisper 系列模型要求 16kHz 单声道 float32
TARGET_SAMPLE_RATE = 16000


@dataclass
class AudioChunk:
    """一小段音频（约 chunk_ms 毫秒），已完成重采样为 16k 单声道。"""

    samples: np.ndarray      # float32, shape (n,)
    end_sample: int          # 截至该块的全局累计采样数（16k 基准）


@dataclass
class SpeechSegment:
    """一段完整语音（由 VAD 或定时切分得到），送入 ASR。"""

    audio: np.ndarray        # float32 16k mono
    start_sample: int        # 段起始（16k 基准，全局计数）
    end_sample: int          # 段结束
    captured_at: float = 0.0  # 段完成时的 time.time()，用于端到端延迟统计

    @property
    def duration(self) -> float:
        return len(self.audio) / TARGET_SAMPLE_RATE


@dataclass
class ASRResult:
    """一条转写结果，送入翻译线程。"""

    text: str
    language: str            # whisper 检测/指定的源语言 ISO 639-1 代码
    start_sample: int
    end_sample: int
    audio_duration: float    # 音频时长（秒）
    transcribe_seconds: float  # 本次转写耗时，用于延迟统计
    captured_at: float = 0.0  # 语音段完成时刻 time.time()，用于端到端延迟统计


@dataclass
class SubtitleItem:
    """最终字幕项，经 Qt 信号送 UI 线程显示。"""

    source_text: str
    target_text: str
    language: str
    end_to_end_ms: int = 0   # 语音段完成 → 字幕可显示 的耗时
    translated: bool = True  # 翻译失败降级时为 False（仅显示原文）
