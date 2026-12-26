"""翻译器工厂：按 TranslateConfig.engine 创建对应引擎实例。

新增引擎步骤：
1. 实现 translate/base.py 的 Translator 接口（新文件或加入现有文件）；
2. 在本文件 create_translator 里注册分支；
3. 在 config/settings.py 的 TranslateConfig.engine Literal 里加选项。
管线代码只依赖 Translator 接口与工厂，不感知具体引擎。
"""

from __future__ import annotations

from config.settings import TranslateConfig
from .argos_engine import ArgosTranslator
from .base import TranslationError, Translator
from .cloud_api import (
    BaiduTranslator, DeepLTranslator, GoogleFreeTranslator, OpenAITranslator,
)
from .simplified import SimplifyWrapper


def create_translator(cfg: TranslateConfig) -> Translator:
    engine = cfg.engine
    if engine == "argos":
        inner: Translator = ArgosTranslator(cfg.segment_chars)
    elif engine == "deepl":
        inner = DeepLTranslator(cfg.deepl.api_key, cfg.segment_chars)
    elif engine == "openai":
        inner = OpenAITranslator(
            cfg.openai.api_key, cfg.openai.base_url, cfg.openai.model,
            cfg.segment_chars,
        )
    elif engine == "baidu":
        inner = BaiduTranslator(cfg.baidu.app_id, cfg.baidu.app_key, cfg.segment_chars)
    elif engine == "google_free":
        inner = GoogleFreeTranslator(cfg.segment_chars)
    else:
        raise TranslationError(f"未知翻译引擎：{engine}")
    # 目标语言是中文时统一繁→简（argos en→zh 训练语料繁体居多；
    # opencc-python-reimplemented 未安装则包装器自动跳过，不影响运行）
    return SimplifyWrapper(inner)
