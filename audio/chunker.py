"""语音分段器：把连续的 16k 音频流切成适合 ASR 的"段"。

- VADSegmenter：silero-vad 带滞回的流式状态机。
    开始：概率连续 2 帧（64ms）超阈值；
    结束：静音累计超过 vad_silence_ms，或段长超过 max_segment_seconds。
    显著提升识别连贯性，并让"段"天然接近句子边界。
- FixedSegmenter：VAD 不可用时的降级方案，按固定秒数切段，
    并跳过整段静音，避免无意义空转。

两者接口一致：feed(samples) -> List[SpeechSegment]，flush() -> SpeechSegment|None。
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from config.settings import AudioConfig
from core.models import SpeechSegment, TARGET_SAMPLE_RATE
from .vad import SileroVAD, VADUnavailable

_FRAME = 512                 # 32ms @16k
_START_FRAMES = 2            # 连续 2 帧超阈值判定语音开始（64ms 预卷）
_SILENT_RMS = 0.0015         # 低于此 RMS 视为纯静音


class BaseSegmenter:
    def feed(self, samples: np.ndarray) -> List[SpeechSegment]:
        raise NotImplementedError

    def flush(self) -> Optional[SpeechSegment]:
        return None


class VADSegmenter(BaseSegmenter):
    def __init__(self, cfg: AudioConfig, vad: SileroVAD):
        self.cfg = cfg
        self.vad = vad
        self._rest = np.zeros(0, dtype=np.float32)
        self._pos = 0                 # 全局采样位置（16k）
        self._in_speech = False
        self._speech_run = 0          # 连续语音帧数（未开始时）
        self._silent_run = 0          # 连续静音帧数（段内）
        self._pre = []                # 语音开始前的预卷帧
        self._seg: List[np.ndarray] = []
        self._seg_start = 0

    # -- 内部 --
    def _emit(self, end_pos: int) -> Optional[SpeechSegment]:
        audio = np.concatenate(self._seg) if self._seg else np.zeros(0, np.float32)
        self._seg, self._silent_run = [], 0
        self._in_speech, self._speech_run = False, 0
        self._pre = []
        self.vad.reset()
        if len(audio) / TARGET_SAMPLE_RATE * 1000 < self.cfg.vad_min_speech_ms:
            return None
        return SpeechSegment(
            audio=audio, start_sample=self._seg_start, end_sample=end_pos,
            captured_at=time.time(),
        )

    # -- 对外 --
    def feed(self, samples: np.ndarray) -> List[SpeechSegment]:
        out: List[SpeechSegment] = []
        buf = np.concatenate([self._rest, samples.astype(np.float32, copy=False)])
        while len(buf) >= _FRAME:
            frame, buf = buf[:_FRAME], buf[_FRAME:]
            start = self._pos
            self._pos += _FRAME
            prob = self.vad.prob(frame)

            if self._in_speech:
                self._seg.append(frame)
                if prob < self.cfg.vad_threshold:
                    self._silent_run += 1
                    if self._silent_run * 32 >= self.cfg.vad_silence_ms:
                        seg = self._emit(start)
                        if seg:
                            out.append(seg)
                else:
                    self._silent_run = 0

                if self._in_speech and \
                        (self._pos - self._seg_start) / TARGET_SAMPLE_RATE \
                        >= self.cfg.max_segment_seconds:
                    seg = self._emit(start)  # 超长强制切分，控制单段延迟
                    if seg:
                        out.append(seg)
            else:
                self._pre.append(frame)
                if len(self._pre) > _START_FRAMES * 4:
                    self._pre = self._pre[-_START_FRAMES * 4:]
                if prob >= self.cfg.vad_threshold:
                    self._speech_run += 1
                    if self._speech_run >= _START_FRAMES:
                        self._in_speech = True
                        self._silent_run = 0
                        self._seg_start = start - _FRAME * len(self._pre)
                        self._seg = list(self._pre)
                        self._pre = []
                else:
                    self._speech_run = 0
        self._rest = buf
        return out

    def flush(self) -> Optional[SpeechSegment]:
        if not self._in_speech:
            return None
        return self._emit(self._pos)


class FixedSegmenter(BaseSegmenter):
    """降级方案：定时切段 + 丢弃纯静音段。"""

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._rest = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._need = int(cfg.fallback_chunk_seconds * TARGET_SAMPLE_RATE)
        self._silent_streak = 0

    def feed(self, samples: np.ndarray) -> List[SpeechSegment]:
        out: List[SpeechSegment] = []
        buf = np.concatenate([self._rest, samples.astype(np.float32, copy=False)])
        start = self._pos
        while len(buf) >= self._need:
            chunk, buf = buf[:self._need], buf[self._need:]
            self._pos += self._need
            rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
            if rms < _SILENT_RMS:
                self._silent_streak += 1
                # 连续 20 段全静音（约 24s）说明长时间无人说话，丢弃缓冲防止积压
                if self._silent_streak >= 20:
                    start = self._pos
                    self._silent_streak = 0
                continue
            self._silent_streak = 0
            out.append(SpeechSegment(
                audio=chunk, start_sample=start, end_sample=self._pos,
                captured_at=time.time(),
            ))
            start = self._pos
        self._rest = buf
        self._pos += len(buf)
        return out


def create_segmenter(cfg: AudioConfig) -> tuple[BaseSegmenter, Optional[str]]:
    """工厂：返回 (分段器, 警告信息)。VAD 加载失败自动降级为定时分段。"""
    if cfg.vad_enabled:
        try:
            vad = SileroVAD()
            vad.load()
            return VADSegmenter(cfg, vad), None
        except VADUnavailable as exc:
            return FixedSegmenter(cfg), f"silero-vad 不可用，已降级为定时分段：{exc}"
    return FixedSegmenter(cfg), None
