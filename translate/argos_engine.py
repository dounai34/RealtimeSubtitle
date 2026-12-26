"""argos-translate 离线翻译引擎（默认方案）。

- 完全本地、免费、不上传任何数据；首次 import 较慢（torch），属正常现象。
- 语言对需要单独安装模型：argospm install translate-en_zh 等。
- 没有直连语言对时自动经英语 pivot（src→en→tgt），与 argos 官方行为一致。
- 代码即数据：语言对缺失时抛 TranslationError 并列出已安装对，UI 可见。
"""

from __future__ import annotations

import threading
from typing import List, Optional

from .base import LANG_NAMES, TranslationError, Translator, join_pieces, split_long_text

_LOCK = threading.Lock()  # argos 内部非严格线程安全，串行化调用


class ArgosTranslator(Translator):
    name = "argos"

    def __init__(self, segment_chars: int = 300):
        self.segment_chars = segment_chars

    def _installed_pairs(self) -> List[str]:
        import argostranslate.translate as at
        langs = at.get_installed_languages()
        pairs = []
        for src in langs:
            for tgt in src.translations_to:
                pairs.append(f"{src.code}->{tgt.code}")
        return pairs

    def validate(self) -> None:
        try:
            import argostranslate.translate  # noqa: F401
        except Exception as exc:
            raise TranslationError(f"argos-translate 未安装或加载失败：{exc}") from exc

    def _find(self, langs, code: str):
        for lang in langs:
            if lang.code == code:
                return lang
        return None

    def _get_translation_fn(self, langs, src_code: str, tgt_code: str):
        src = self._find(langs, src_code)
        tgt = self._find(langs, tgt_code)
        if src is None or tgt is None:
            raise TranslationError(
                f"argos 未安装语言 {src_code} 或 {tgt_code}；"
                f"已安装：{', '.join(l.code for l in langs) or '（无）'}"
            )
        tr = None
        try:
            tr = src.get_translation(tgt)
        except Exception:
            tr = None
        if tr is not None:
            return lambda t: tr.translate(t)

        # 无直连：经英语 pivot
        if src_code != "en" and tgt_code != "en":
            en = self._find(langs, "en")
            if en is not None:
                tr1 = tr2 = None
                try:
                    tr1 = src.get_translation(en)
                    tr2 = en.get_translation(tgt)
                except Exception:
                    pass
                if tr1 is not None and tr2 is not None:
                    return lambda t: tr2.translate(tr1.translate(t))
        raise TranslationError(
            f"argos 缺少 {src_code}→{tgt_code} 模型。"
            f"可执行: argospm install translate-{src_code}_{tgt_code}"
        )

    def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        text = text.strip()
        if not text:
            return ""
        src_code = src_lang if src_lang and src_lang != "auto" else "en"
        if src_code == tgt_lang:
            return text  # 同语言无需翻译
        with _LOCK:
            import argostranslate.translate as at
            langs = at.get_installed_languages()
            fn = self._get_translation_fn(langs, src_code, tgt_lang)
        results = []
        for piece in split_long_text(text, self.segment_chars):
            try:
                results.append(fn(piece))
            except TranslationError:
                raise
            except Exception as exc:
                # argos 内部异常（如 stanza 断句联网失败/SSL 错误）统一包装成
                # TranslationError，管线才能按"本条降级显示原文"处理而不是丢字幕
                raise TranslationError(
                    f"argos 翻译异常：{type(exc).__name__}: {exc}"
                ) from exc
        return join_pieces(results, tgt_lang)

    def describe(self) -> str:
        try:
            return f"argos（已装语言对：{', '.join(self._installed_pairs()) or '无'}）"
        except Exception:
            return "argos（未安装模型）"

    def lang_label(self, code: str) -> str:
        return LANG_NAMES.get(code, code)
