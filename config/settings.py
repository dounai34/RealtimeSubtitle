"""配置模型与读写。

设计要点：
- 用 pydantic v2 BaseModel 建模（类型校验 + IDE 友好），落盘为 config.json。
- config.json 不进 git（可能含 API key），仓库里提供 config.example.json。
- 所有字段都给默认值：用户删掉 config.json 也能用默认组合开箱即跑。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

# 项目根目录（config 包的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


class AudioConfig(BaseModel):
    """音频捕获与分块配置。"""

    backend: str = "auto"            # auto | pyaudiowpatch | soundcard
    device_id: Optional[str] = None  # None = 默认输出设备的 loopback
    chunk_ms: int = 100              # 捕获块大小（毫秒），100ms 兼顾延迟与开销
    vad_enabled: bool = True         # silero-vad 流式分段；False 则用定时分段降级
    vad_threshold: float = 0.5       # 语音判定阈值（0~1），越高越保守
    vad_silence_ms: int = 900        # 静音多久判定一句话结束（太小会把句中停顿切碎）
    vad_min_speech_ms: int = 450     # 短于此的语音段直接丢弃（太小会放进杂音碎片）
    max_segment_seconds: float = 8.0  # 段最长时长，超长强制切分（控制 ASR 延迟）
    fallback_chunk_seconds: float = 1.2  # 无 VAD 时定时分段周期


class ASRConfig(BaseModel):
    """faster-whisper 配置。"""

    model: str = "small"             # tiny | base | small | medium
    device: str = "auto"             # auto | cpu | cuda
    compute_type: str = "auto"       # auto | float16 | int8 | int8_float16 ...
    language: str = "auto"           # auto = 自动检测；或 zh/en/ja/ko...
    beam_size: int = 1               # 1 = 贪心解码，延迟最低
    condition_on_previous_text: bool = False  # 关闭可减少幻觉复读，且更快
    initial_prompt: str = ""         # 可填领域词表提升专有名词识别
    download_root: Optional[str] = None  # 模型缓存目录，None 用 HF 默认缓存


class DeepLConfig(BaseModel):
    api_key: str = ""                # 免费 key 以 ":fx" 结尾，自动走 api-free


class OpenAIConfig(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"  # 可换成兼容网关
    model: str = "gpt-4o-mini"


class BaiduConfig(BaseModel):
    app_id: str = ""
    app_key: str = ""


class TranslateConfig(BaseModel):
    """翻译配置。"""

    engine: Literal["argos", "deepl", "openai", "baidu", "google_free"] = "argos"
    target_language: str = "zh"      # 目标语言：zh/en/ja/ko/fr/de/es/ru
    segment_chars: int = 300         # 超长文本按标点切段，避免整段等待
    deepl: DeepLConfig = Field(default_factory=DeepLConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    baidu: BaiduConfig = Field(default_factory=BaiduConfig)


class OverlayConfig(BaseModel):
    """悬浮字幕窗样式与行为。"""

    font_family: str = "Microsoft YaHei"
    font_size: int = 24              # 8~80，滚轮缩放
    font_bold: bool = True
    text_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline_width: float = 2.0       # 描边宽度（0 关闭）
    background_alpha: int = 120      # 背景黑底不透明度 0~255（0 = 全透明）
    max_lines: int = 2               # 超出保留最新行
    min_display_seconds: float = 3.0  # 每条字幕最短停留时间；期间新字幕排队（0 = 关闭）
    display_seconds: float = 6.0     # 无新字幕多久后淡出
    max_width_ratio: float = 0.45    # 窗口最大宽度 = 屏幕宽 * 该比例
    mode: Literal["target", "bilingual"] = "bilingual"  # 仅译文 / 原文+译文
    locked: bool = False             # 锁定后不可拖拽
    x: Optional[int] = None          # 持久化位置（None = 屏幕下方居中）
    y: Optional[int] = None


class HotkeyConfig(BaseModel):
    """全局快捷键（Windows RegisterHotKey 实现）。"""

    toggle_run: str = "ctrl+alt+t"     # 开始/停止翻译
    toggle_overlay: str = "ctrl+alt+h"  # 显示/隐藏字幕窗
    toggle_lock: str = "ctrl+alt+l"     # 锁定/解锁字幕窗位置


class UIConfig(BaseModel):
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
    hotkeys: HotkeyConfig = Field(default_factory=HotkeyConfig)
    log_lines: int = 500             # 主窗口日志保留行数


class AppConfig(BaseModel):
    audio: AudioConfig = Field(default_factory=AudioConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    translate: TranslateConfig = Field(default_factory=TranslateConfig)
    ui: UIConfig = Field(default_factory=UIConfig)


def config_path(path: Optional[str] = None) -> Path:
    return Path(path) if path else DEFAULT_CONFIG_PATH


def load_config(path: Optional[str] = None) -> AppConfig:
    """读取配置；文件缺失或字段非法时回退默认值（并尽量保留合法部分）。"""
    p = config_path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text("utf-8"))
            return AppConfig.model_validate(data)
        except Exception as exc:  # 配置损坏不应导致程序起不来
            print(f"[config] 读取 {p} 失败，使用默认配置：{exc}")
    return AppConfig()


def save_config(cfg: AppConfig, path: Optional[str] = None) -> None:
    p = config_path(path)
    try:
        p.write_text(cfg.model_dump_json(indent=2), "utf-8")
    except Exception as exc:
        print(f"[config] 写入 {p} 失败：{exc}")
