"""faster-whisper 引擎实现（默认）。

- 设备自动检测：ctranslate2.get_cuda_device_count() > 0 → CUDA float16，
  否则 CPU int8。检测失败自动回退 CPU，不影响运行。
- 运行时兜底：选了 CUDA 但缺 CUDA 12 运行库（cublas64_12.dll / cuDNN）时，
  自动降级 CPU int8 并告警，管线不中断（"降级不崩溃"）。
- 若用 pip 装了 nvidia-cublas-cu12 / nvidia-cudnn-cu12（无需完整 CUDA Toolkit），
  load() 会把它们的 DLL 目录并入 PATH，ctranslate2 即可找到。
- 模型实例按 (model, device, compute_type) 做进程级缓存：
  停止/重启翻译时不必重新加载模型，切换模型才真正重载。
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.settings import ASRConfig
from .base import ASREngine

# 进程级缓存：key = (model, device, compute_type)
_ENGINE_CACHE: Dict[Tuple[str, str, str], "FasterWhisperEngine"] = {}
_CACHE_LOCK = threading.Lock()


def resolve_device(cfg: ASRConfig) -> Tuple[str, str]:
    """返回 (device, compute_type)。"""
    if cfg.device != "auto":
        compute = cfg.compute_type if cfg.compute_type != "auto" else \
            ("float16" if cfg.device == "cuda" else "int8")
        return cfg.device, compute
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", cfg.compute_type if cfg.compute_type != "auto" else "float16"
    except Exception:
        pass  # 没装 ctranslate2 / 无 CUDA 驱动 → CPU
    return "cpu", cfg.compute_type if cfg.compute_type != "auto" else "int8"


def _prepare_cuda_libs() -> List[str]:
    """把 pip 安装的 nvidia-*-cu12 运行库目录并入 PATH（仅 Windows 需要）。

    ctranslate2 用 LoadLibrary 按 PATH 查找 cublas64_12.dll / cuDNN，
    进程内改 os.environ["PATH"] 即可生效，无需安装完整 CUDA Toolkit。
    """
    if sys.platform != "win32":
        return []
    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    added = [str(base / sub / "bin") for sub in ("cublas", "cudnn") if (base / sub / "bin").is_dir()]
    if added:
        os.environ["PATH"] = os.pathsep.join(added + [os.environ.get("PATH", "")])
    return added


def _is_cuda_lib_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "nvrtc"))


class FasterWhisperEngine(ASREngine):
    name = "faster-whisper"

    def __init__(self, cfg: ASRConfig):
        self.cfg = cfg
        self._model = None
        self._loaded = False
        self.device, self.compute_type = resolve_device(cfg)
        self.warn = None  # 可选告警回调：pipeline 会挂上 bridge 日志（UI 可见）

    def _warn(self, msg: str) -> None:
        cb = self.warn
        if callable(cb):
            try:
                cb(msg)
                return
            except Exception:
                pass
        print(f"[asr] {msg}")

    def _build(self, device: str, compute_type: str):
        from faster_whisper import WhisperModel
        return WhisperModel(
            self.cfg.model,
            device=device,
            compute_type=compute_type,
            download_root=self.cfg.download_root or None,
        )

    def load(self) -> None:
        if self._loaded:
            return
        if self.device == "cuda":
            libs = _prepare_cuda_libs()
            if libs:
                self._warn(f"已为 CUDA 注入 pip 库目录：{'; '.join(libs)}")
        try:
            self._model = self._build(self.device, self.compute_type)
        except Exception as exc:
            if self.device != "cuda" or not _is_cuda_lib_error(exc):
                raise
            # 显卡在但 CUDA 12 运行库缺失：降级 CPU int8 继续跑，不中断管线
            self._warn(f"CUDA 不可用（{exc}），已自动降级为 CPU int8 运行")
            self.device, self.compute_type = "cpu", "int8"
            self._model = self._build("cpu", "int8")
        self._loaded = True

    def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Tuple[str, str, float]:
        if not self._loaded:
            self.load()
        try:
            return self._transcribe_once(audio, language)
        except Exception as exc:
            # ctranslate2 的 CUDA 后端是懒加载：cublas 缺失可能到首次推理才抛
            if self.device != "cuda" or not _is_cuda_lib_error(exc):
                raise
            self._warn(f"CUDA 推理失败（{exc}），已自动降级为 CPU int8 重试")
            self.device, self.compute_type = "cpu", "int8"
            self.unload()
            self.load()
            return self._transcribe_once(audio, language)

    def _transcribe_once(self, audio: np.ndarray, language: Optional[str]) -> Tuple[str, str, float]:
        lang = None if (language or "auto") == "auto" else language
        kwargs = dict(
            beam_size=self.cfg.beam_size,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
            without_timestamps=True,   # 字幕场景不需要词级时间戳，省算力
            vad_filter=False,          # 分段已由 audio.chunker 完成
        )
        if self.cfg.initial_prompt:
            kwargs["initial_prompt"] = self.cfg.initial_prompt
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            np.ascontiguousarray(audio, dtype=np.float32), language=lang, **kwargs
        )
        text = "".join(seg.text for seg in segments).strip()
        elapsed = time.perf_counter() - t0
        return text, (getattr(info, "language", None) or "unknown"), elapsed

    def unload(self) -> None:
        self._model = None
        self._loaded = False
        gc.collect()


def create_asr(cfg: ASRConfig) -> ASREngine:
    """工厂：带缓存的 faster-whisper 引擎。接入其他引擎时在此扩展。"""
    engine = FasterWhisperEngine(cfg)
    key = (cfg.model, engine.device, engine.compute_type)
    with _CACHE_LOCK:
        cached = _ENGINE_CACHE.get(key)
        if cached is None:
            _ENGINE_CACHE[key] = engine
            return engine
        return cached
