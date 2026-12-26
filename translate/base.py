"""翻译器抽象接口与公共工具。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

# UI/日志用的语言全名（同时也是 OpenAI 提示词里的语言名）
LANG_NAMES: Dict[str, str] = {
    "zh": "简体中文", "en": "English", "ja": "日本語", "ko": "한국어",
    "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский",
}


class TranslationError(Exception):
    """翻译失败（配置缺失/网络超时/语言对不支持等）。"""


class Translator(ABC):
    name: str = "unknown"

    @abstractmethod
    def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        """src_lang=None 表示未知源语言（由引擎自行检测或回退）。
        翻译失败抛 TranslationError，由管线降级为仅显示原文。"""

    def validate(self) -> None:
        """启动前校验配置（如 key 是否填写）；不通过抛 TranslationError。"""


_CJK_TARGET = {"zh", "ja", "ko"}  # 中日韩目标语言拼接译文时不加空格


def join_pieces(pieces: List[str], tgt_lang: str) -> str:
    """合并分段译文：CJK 目标语言直接拼接，其他语言用空格连接。"""
    sep = "" if (tgt_lang or "").lower() in _CJK_TARGET else " "
    return sep.join(p.strip() for p in pieces if p and p.strip())


# 句末切分点：句号/叹号/问号/分号/换行，以及逗号（，,、）。
# 半角 . , 后面紧跟字母或数字时不切，保护 "1,000"、"3.5"、"U.S."、"e.g." 不被切碎
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])\s*|(?<=[.,，、])(?![0-9A-Za-z])\s*")

# 半角句点误切回并：whisper 的真句首通常大写；切分后下一段以小写字母开头
# 说明它不是句子开头（"U.S. government"、"e.g. apples"），需并回上一段
_LOWER_START = re.compile(r"[a-z]")


def split_long_text(text: str, max_chars: int = 300) -> List[str]:
    """按标点把长文本切成不超过 max_chars 的小段，支持整段并行/低延迟翻译。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    pieces: List[str] = []
    current = ""
    for part in _SENT_SPLIT.split(text):
        part = part.strip()
        if not part:
            continue
        if len(current) + len(part) + 1 <= max_chars:
            current = f"{current} {part}".strip()
        else:
            if current:
                pieces.append(current)
            # 单句仍然超长：硬切
            while len(part) > max_chars:
                pieces.append(part[:max_chars])
                part = part[max_chars:]
            current = part
    if current:
        pieces.append(current)
    return pieces or [text]


_CJK_JOIN = re.compile(r"[㐀-䶿一-鿿。！？；，、…：]")


def smart_join(a: str, b: str) -> str:
    """拼接两段文本：两侧都是 CJK（含中文标点）时直接相连，否则用空格。"""
    a, b = (a or "").strip(), (b or "").strip()
    if not a:
        return b
    if not b:
        return a
    sep = "" if (_CJK_JOIN.search(a[-1]) and _CJK_JOIN.match(b[0])) else " "
    return f"{a}{sep}{b}"


def split_sentences(text: str, min_chars: int = 2) -> List[str]:
    """把识别文本按句末/逗号标点切成"一句一条字幕"；过短碎片并入相邻句。

    VAD 长段（连续讲话顶到 max_segment_seconds 强制切分时）会含多个句子，
    整段出一条字幕太长读不完；按句切开后由字幕窗排队逐条展示，节奏更均匀。
    逗号也切：whisper 英文输出常用逗号连接多个分句，整串喂给 argos 会
    丢词并句（中间分句直接消失）；切成短句逐条翻译更完整。
    """
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    if len(parts) <= 1:
        return parts or ([text] if text else [])
    # 半角句点误切回并：下一段以小写字母开头说明它不是句子开头
    # （"U.S. government"、"e.g. apples"），whisper 的真句首通常大写
    refined: List[str] = []
    for p in parts:
        if (refined and p and _LOWER_START.match(p[0])
                and refined[-1].rstrip().endswith(".")):
            refined[-1] = f"{refined[-1]} {p}"
        else:
            refined.append(p)
    merged: List[str] = []
    for p in refined:
        if merged and (len(p) < min_chars or len(merged[-1]) < min_chars):
            merged[-1] = smart_join(merged[-1], p)
        else:
            merged.append(p)
    return merged
