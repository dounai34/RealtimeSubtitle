"""核心管线：音频捕获 → VAD 分段 → ASR → 翻译 → 字幕。

线程模型（4 个工作线程 + 3 个有界队列，队列满丢最旧，延迟不堆积）：

    [capture]   阻塞读声卡 loopback → q_chunks(maxsize=8)
    [segment]   VAD/定时切段     → q_segments(maxsize=4)
    [asr]       faster-whisper   → q_asr(maxsize=4)
    [translate] 翻译（失败降级原文）→ bridge 信号 → UI 线程

- 线程间用 threading.Event 协作退出；UI 通过 PipelineBridge 的 Qt 信号接收结果，
  信号跨线程自动排队投递，工作线程不接触任何 UI 对象。
- 优雅降级：设备拔出/模型加载失败 → 报错并停管线，不崩溃；
  翻译失败 → 该条字幕降级为仅原文，管线继续。
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

from PySide6.QtCore import QObject, Signal

from asr import create_asr
from asr.base import ASREngine
from audio import create_capture
from audio.base import CaptureError
from audio.chunker import create_segmenter
from config.settings import AppConfig
from translate import TranslationError, Translator, create_translator, split_sentences
from .models import ASRResult, AudioChunk, SpeechSegment, SubtitleItem


# 合并字幕的译文字数上限（约等于字幕窗 2 行的容纳量；VAD 段最长 8s，
# 正常语速一段的译文不会超过它，超出才拆多条）
_SUBTITLE_MAX_CHARS = 60
# 判定"句尾已有标点"的字符集：拼接接缝缺标点时补一个，避免中文句子黏成一团
_PUNCT_TAIL = set("。！？!?；;，,、…：:.\"'）)】]")


def _join_text(pieces: list[str], tgt_lang: str) -> str:
    """拼接多句：CJK 目标语言直接相连，其他语言空格连接；
    接缝处上一句没有句尾标点时补一个（中文"，"、其他", "）。"""
    cjk = (tgt_lang or "").lower().startswith("zh")
    sep = "" if cjk else " "
    filler = "，" if cjk else ", "
    out = ""
    for p in pieces:
        p = (p or "").strip()
        if not p:
            continue
        if out and out[-1] not in _PUNCT_TAIL:
            out += filler
        out = f"{out}{sep}{p}" if sep else f"{out}{p}"
    return out.strip()


def _group_subtitles(pairs: list[tuple[str, str, bool]], tgt_lang: str):
    """把逐句译文按译文字数分组合并：每组一条字幕，返回 [(原句合并, 译文合并, 是否全成功)]。"""
    groups: list[list[tuple[str, str, bool]]] = []
    cur: list[tuple[str, str, bool]] = []
    cur_len = 0
    for p in pairs:
        t = (p[1] or p[0]).strip()
        if cur and cur_len + len(t) > _SUBTITLE_MAX_CHARS:
            groups.append(cur)
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += len(t) + 1
    if cur:
        groups.append(cur)
    return [
        (
            _join_text([p[0] for p in g], tgt_lang="en"),
            _join_text([p[1] for p in g], tgt_lang=tgt_lang),
            all(p[2] for p in g),
        )
        for g in groups
    ]


class PipelineBridge(QObject):
    """工作线程 → UI 线程 的信号桥。所有回调在接收方线程排队执行。"""

    subtitle_ready = Signal(object)   # SubtitleItem：最终字幕
    asr_ready = Signal(object)        # ASRResult：主窗口识别日志
    state_changed = Signal(str)       # "running" | "stopped"
    log_line = Signal(str, str)       # (文本, 级别 info|warn|error)


class Pipeline:
    """一键 start/stop 的翻译管线。单实例；重启即 stop→start。"""

    def __init__(self, cfg: AppConfig, bridge: PipelineBridge):
        self.cfg = cfg
        self.bridge = bridge
        self._running = False
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._capture = None
        self._asr: Optional[ASREngine] = None
        self._translator: Optional[Translator] = None
        self._segmenter = None
        self._q_chunks: Optional[queue.Queue] = None
        self._q_segments: Optional[queue.Queue] = None
        self._q_asr: Optional[queue.Queue] = None
        self._sample_count = 0
        self._last_err_log = 0.0  # 异常日志限流（避免设备异常刷屏）

    # ------------------------------------------------------------------ 启停
    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> bool:
        """启动管线。返回 False 表示启动失败（原因已通过 log_line 上报）。"""
        if self._running:
            return True
        cfg = self.cfg
        self._stop_event = threading.Event()

        # 1) 分段器（VAD 加载失败自动降级定时切段，仅告警不失败）
        try:
            self._segmenter, warn = create_segmenter(cfg.audio)
            if warn:
                self._log(warn, "warn")
        except Exception as exc:  # 分段器整体失败：理论上不会发生，兜底
            self._log(f"分段器初始化失败：{exc}", "error")
            return False

        # 2) 翻译器：配置校验失败则直接启动失败（如 DeepL 没填 key）
        try:
            self._translator = create_translator(cfg.translate)
            if hasattr(self._translator, "set_warn"):  # 包装器可注入日志（opencc 缺失提示）
                self._translator.set_warn(lambda msg: self._log(msg, "warn"))
            status = getattr(self._translator, "status_line", None)
            if callable(status):  # 启动日志亮明简繁转换是否生效
                self._log(status(), "info")
            self._translator.validate()
        except TranslationError as exc:
            self._log(f"翻译引擎不可用：{exc}", "error")
            return False

        # 3) 捕获后端
        try:
            self._capture = create_capture(cfg.audio.backend)
        except Exception as exc:
            self._log(f"音频捕获后端初始化失败：{exc}", "error")
            return False

        # 4) ASR 引擎（模型在 ASR 线程首次转写时加载，不阻塞 UI）
        self._asr = create_asr(cfg.asr)
        if hasattr(self._asr, "warn"):  # 引擎告警（如 CUDA→CPU 降级）直达 UI 日志
            self._asr.warn = lambda msg: self._log(msg, "warn")

        self._q_chunks = queue.Queue(maxsize=8)
        self._q_segments = queue.Queue(maxsize=4)
        self._q_asr = queue.Queue(maxsize=4)
        self._sample_count = 0
        self._threads = [
            threading.Thread(target=self._run_capture, name="capture", daemon=True),
            threading.Thread(target=self._run_segment, name="segment", daemon=True),
            threading.Thread(target=self._run_asr, name="asr", daemon=True),
            threading.Thread(target=self._run_translate, name="translate", daemon=True),
        ]
        self._running = True
        for t in self._threads:
            t.start()
        self.bridge.state_changed.emit("running")
        self._log(
            f"管线已启动：捕获={self._capture.describe()}，"
            f"ASR={self._asr.name}/{cfg.asr.model}（{self._asr.device}），"
            f"翻译={self._translator.name}→{cfg.translate.target_language}",
            "info",
        )
        return True

    def stop(self) -> None:
        """停止管线（UI 线程调用）。模型保留在进程缓存，重启秒级恢复。"""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        self.bridge.state_changed.emit("stopped")
        self._log("管线已停止", "info")

    # ------------------------------------------------------------------ 线程体
    def _run_capture(self) -> None:
        def on_chunk(samples) -> None:
            if self._stop_event.is_set():
                return
            self._sample_count += len(samples)
            self._offer(self._q_chunks, AudioChunk(samples, self._sample_count))

        try:
            self._capture.open_stream(self.cfg.audio.device_id, on_chunk, self._stop_event)
        except CaptureError as exc:
            if not self._stop_event.is_set():
                self._log(f"音频流中断：{exc}", "error")
                self._abandon("音频设备不可用，管线已停止")
        except Exception as exc:
            if not self._stop_event.is_set():
                self._log(f"捕获线程异常：{exc}", "error")
                self._abandon("捕获异常，管线已停止")

    def _run_segment(self) -> None:
        self._drain(self._q_chunks, self._handle_chunk)

    def _run_asr(self) -> None:
        self._drain(self._q_segments, self._handle_segment)

    def _run_translate(self) -> None:
        # argos 首次 import torch 较慢，线程启动即预热，避免首条字幕延迟数秒
        try:
            self._translator.validate()
        except TranslationError as exc:
            self._log(f"翻译引擎运行时校验失败（将仅显示原文）：{exc}", "warn")
        self._drain(self._q_asr, self._handle_asr)

    # ------------------------------------------------------------------ 处理逻辑
    def _handle_chunk(self, chunk: AudioChunk) -> None:
        for seg in self._segmenter.feed(chunk.samples):
            self._offer(self._q_segments, seg)

    def _handle_segment(self, seg: SpeechSegment) -> None:
        lang = None if self.cfg.asr.language == "auto" else self.cfg.asr.language
        text, detected, elapsed = self._asr.transcribe(seg.audio, lang)
        if not text:
            return
        result = ASRResult(
            text=text, language=detected or "unknown",
            start_sample=seg.start_sample, end_sample=seg.end_sample,
            audio_duration=seg.duration, transcribe_seconds=elapsed,
            captured_at=seg.captured_at,
        )
        self.bridge.asr_ready.emit(result)
        self._offer(self._q_asr, result)

    def _handle_asr(self, result: ASRResult) -> None:
        tgt = self.cfg.translate.target_language
        e2e_ms = int((time.time() - result.captured_at) * 1000) if result.captured_at else 0
        # 逐句翻译：argos/在线引擎对长输入会丢词并句（中间分句消失），逐句喂不丢内容；
        # 展示时再把同段句子合并回完整字幕——既防丢句又不至于逐条短句蹦得断断续续
        sentences = split_sentences(result.text)
        if not sentences:
            return
        warned = False
        pairs: list[tuple[str, str, bool]] = []  # (原句, 译文, 是否翻译成功)
        for sent in sentences:
            try:
                translated = self._translator.translate(sent, result.language, tgt)
                pairs.append((sent, translated, True))
            except TranslationError as exc:
                if not warned:  # 同一批句子只报一次，避免刷屏
                    warned = True
                    self._log(f"翻译失败（本条降级显示原文）：{exc}", "warn")
                pairs.append((sent, sent, False))
        for src_text, tgt_text, ok in _group_subtitles(pairs, tgt):
            self.bridge.subtitle_ready.emit(SubtitleItem(
                source_text=src_text, target_text=tgt_text,
                language=result.language, end_to_end_ms=e2e_ms, translated=ok,
            ))

    # ------------------------------------------------------------------ 工具
    def _drain(self, q: queue.Queue, handle) -> None:
        """通用队列消费循环：单条异常只记日志，不中断管线。"""
        while not self._stop_event.is_set():
            try:
                item = q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                handle(item)
            except Exception as exc:
                now = time.time()
                if now - self._last_err_log > 3.0:  # 限流：同类异常 3s 只报一次
                    self._last_err_log = now
                    self._log(
                        f"[{threading.current_thread().name}] {type(exc).__name__}: {exc}",
                        "error",
                    )

    @staticmethod
    def _offer(q: queue.Queue, item) -> None:
        """有界队列投递：满时丢最旧保最新（字幕场景宁可丢历史也不加延迟）。"""
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def _log(self, text: str, level: str = "info") -> None:
        self.bridge.log_line.emit(text, level)

    def _abandon(self, reason: str) -> None:
        """工作线程内不可恢复错误：停管线但不在本线程 join 自己。"""
        self._running = False
        self._stop_event.set()
        self._log(reason, "error")
        self.bridge.state_changed.emit("stopped")
