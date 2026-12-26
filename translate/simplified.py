"""中文简体化包装器：把译文统一转成简体。

背景：默认的 argos en→zh 模型（translate-en_zh）训练语料以繁体为主，
输出经常夹带繁体字（如「這個」「名詞」），与"目标语言=简体中文"不符。

方案：包一层 Translator——目标语言以 zh 开头时，用 OpenCC 的 t2s 把
译文繁→简转换一次。对本来就是简体的输出（百度/DeepL/OpenAI）t2s 基本
恒等，统一包装避免各引擎行为不一致。
依赖 opencc-python-reimplemented（纯 Python，无编译）；未安装时跳过
转换、只告警一次，不阻塞字幕。
"""

from __future__ import annotations

from typing import Callable, Optional

from .base import Translator

_converter = None          # OpenCC 实例（懒加载单例）
_opencc_state = "unknown"  # unknown | ok | missing


def _get_converter():
    global _converter, _opencc_state
    if _opencc_state == "ok":
        return _converter
    if _opencc_state == "missing":
        return None
    try:
        from opencc import OpenCC  # opencc-python-reimplemented
        _converter = OpenCC("t2s")
        _opencc_state = "ok"
    except Exception:
        _opencc_state = "missing"
        _converter = None
    return _converter


def opencc_available() -> bool:
    """只探测包是否存在（不实例化、不加载字典，避免阻塞启动）。"""
    try:
        import opencc  # noqa: F401
        return True
    except Exception:
        return False


class SimplifyWrapper(Translator):
    """装饰器：目标语言为中文时，把内层引擎的译文统一转成简体。"""

    def __init__(self, inner: Translator):
        self._inner = inner
        self._warn_fn: Optional[Callable[[str], None]] = None
        self._warned = False

    @property
    def name(self) -> str:  # noqa: D102 透传内层引擎名，日志显示 argos 而非包装器
        return self._inner.name

    def set_warn(self, fn: Callable[[str], None]) -> None:
        """管线启动时注入日志函数，用于 opencc 缺失时提示一次。"""
        self._warn_fn = fn

    def status_line(self) -> str:
        """启动日志用：亮明简繁转换是否生效，用户不用猜。"""
        if opencc_available():
            return "简繁转换：已启用（OpenCC 繁→简）"
        return ("简繁转换：未启用——未安装 opencc-python-reimplemented，"
                "繁体译文将原样显示")

    def __getattr__(self, item):
        # 透传 validate/describe 等给内层引擎；私有属性走正常查找，防递归
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._inner, item)

    def validate(self) -> None:
        self._inner.validate()

    def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        out = self._inner.translate(text, src_lang, tgt_lang)
        if tgt_lang and tgt_lang.lower().startswith("zh") and out:
            cc = _get_converter()
            if cc is not None:
                try:
                    out = cc.convert(out)
                except Exception:
                    pass  # 转换失败宁可直接用原文，也别让字幕消失
            elif not self._warned:
                self._warned = True
                if self._warn_fn is not None:
                    self._warn_fn(
                        "未安装 opencc-python-reimplemented，繁体译文无法自动转简体；"
                        "执行 .venv\\Scripts\\pip install opencc-python-reimplemented "
                        "-i https://pypi.tuna.tsinghua.edu.cn/simple 后重启即可"
                    )
        return out
