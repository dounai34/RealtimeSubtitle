"""云端 / 在线翻译引擎适配（DeepL / OpenAI / 百度 / Google 免费接口）。

- 统一继承 _HTTPTranslator：负责超时、重试、长文切段、异常包装为 TranslationError；
  各子类只需实现 _translate_one(text, src_code, tgt_code)。
- 所有请求 10s 超时、网络错误重试 1 次；失败抛 TranslationError，由管线降级为仅显示原文。
- 语言代码映射表放模块级 LANG_MAP_*，便于维护与 UI 展示。
- Google 免费接口为非官方端点，标注实验性，可能随时间失效（argos/DeepL 为推荐方案）。
"""

from __future__ import annotations

import hashlib
import time
from typing import Dict, List, Optional

import requests

from .base import (
    LANG_NAMES, TranslationError, Translator, join_pieces, split_long_text,
)

_TIMEOUT = 10.0  # 单请求超时（秒）
_RETRIES = 1     # 网络错误重试次数


class _HTTPTranslator(Translator):
    """HTTP 翻译引擎公共骨架：切段 + 重试 + 异常包装。"""

    def __init__(self, segment_chars: int = 300):
        self.segment_chars = segment_chars
        self._session = requests.Session()

    # ---- 子类实现 ----
    def _translate_one(self, text: str, src: Optional[str], tgt: str) -> str:
        raise NotImplementedError

    def validate(self) -> None:
        """默认无需校验；需要 key 的引擎覆写本方法。"""

    def describe(self) -> str:
        return self.name

    # ---- 公共请求逻辑 ----
    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(_RETRIES + 1):
            try:
                resp = self._session.request(method, url, timeout=_TIMEOUT, **kwargs)
                if resp.status_code >= 400:
                    raise TranslationError(
                        f"{self.name} HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                return resp
            except TranslationError:
                raise  # 业务错误不重试
            except Exception as exc:  # 网络错误重试
                last_exc = exc
                time.sleep(0.3 * (attempt + 1))
        raise TranslationError(f"{self.name} 网络请求失败：{last_exc}") from last_exc

    def _get_json(self, url: str, **kwargs) -> Dict:
        return self._request("GET", url, **kwargs).json()

    def _post_json(self, url: str, **kwargs) -> Dict:
        return self._request("POST", url, **kwargs).json()

    # ---- 公共翻译逻辑 ----
    def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        text = text.strip()
        if not text:
            return ""
        src = None if (not src_lang or src_lang == "auto") else src_lang
        if src and src == tgt_lang:
            return text  # 同语言无需翻译
        outs: List[str] = []
        for piece in split_long_text(text, self.segment_chars):
            out = self._translate_one(piece, src, tgt_lang)
            if out and out.strip():
                outs.append(out.strip())
        return join_pieces(outs, tgt_lang)


# ---------------------------------------------------------------------------
# DeepL
# ---------------------------------------------------------------------------
_DEEPL_LANG: Dict[str, str] = {
    "zh": "ZH", "en": "EN-US", "ja": "JA", "ko": "KO",
    "fr": "FR", "de": "DE", "es": "ES", "ru": "RU",
}


class DeepLTranslator(_HTTPTranslator):
    name = "deepl"

    def __init__(self, api_key: str, segment_chars: int = 300):
        super().__init__(segment_chars)
        self.api_key = (api_key or "").strip()
        # 免费 key 以 ":fx" 结尾，走 api-free 域名；正式 key 走 api 域名
        self.host = (
            "https://api-free.deepl.com"
            if self.api_key.endswith(":fx") else "https://api.deepl.com"
        )

    def validate(self) -> None:
        if not self.api_key:
            raise TranslationError(
                "DeepL 未配置 API Key（在 https://www.deepl.com/pro-api 免费申请，"
                "免费 key 以 :fx 结尾）"
            )

    def describe(self) -> str:
        return "DeepL（免费 key 以 :fx 结尾自动走 api-free）"

    def _translate_one(self, text: str, src: Optional[str], tgt: str) -> str:
        code = _DEEPL_LANG.get(tgt)
        if code is None:
            raise TranslationError(
                f"DeepL 暂不支持目标语言 {tgt}（支持：{', '.join(_DEEPL_LANG)}）"
            )
        payload: Dict = {"text": [text], "target_lang": code}
        if src and src in _DEEPL_LANG:
            payload["source_lang"] = _DEEPL_LANG[src]
        data = self._post_json(
            f"{self.host}/v2/translate",
            json=payload,
            headers={"Authorization": f"DeepL-Auth-Key {self.api_key}"},
        )
        items = data.get("translations") or []
        if not items:
            raise TranslationError(f"DeepL 返回为空：{str(data)[:200]}")
        return "".join(item.get("text", "") for item in items)


# ---------------------------------------------------------------------------
# OpenAI（兼容任意 OpenAI 格式网关）
# ---------------------------------------------------------------------------
class OpenAITranslator(_HTTPTranslator):
    name = "openai"

    _SYSTEM = (
        "你是专业的视频字幕翻译器。把用户给出的文本翻译成指定目标语言。"
        "只输出译文本身：不要解释、不要加引号、不要重复原文；"
        "保持口语化、简短，适合做字幕。"
    )

    def __init__(self, api_key: str, base_url: str, model: str,
                 segment_chars: int = 300):
        super().__init__(segment_chars)
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.model = model or "gpt-4o-mini"

    def validate(self) -> None:
        if not self.api_key:
            raise TranslationError("OpenAI 未配置 API Key")

    def describe(self) -> str:
        return f"OpenAI 兼容接口（model={self.model}）"

    def _translate_one(self, text: str, src: Optional[str], tgt: str) -> str:
        tgt_name = LANG_NAMES.get(tgt, tgt)
        lines = [] if src is None else [f"源语言：{LANG_NAMES.get(src, src)}"]
        lines.append(f"目标语言：{tgt_name}")
        lines.append(text)
        data = self._post_json(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": self._SYSTEM},
                    {"role": "user", "content": "\n".join(lines)},
                ],
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception:
            raise TranslationError(f"OpenAI 返回异常：{str(data)[:200]}") from None
        return (content or "").strip()


# ---------------------------------------------------------------------------
# 百度翻译（https://fanyi-api.baidu.com 通用翻译 API）
# ---------------------------------------------------------------------------
_BAIDU_LANG: Dict[str, str] = {
    "zh": "zh", "en": "en", "ja": "jp", "ko": "kor",
    "fr": "fra", "de": "de", "es": "spa", "ru": "ru",
}


class BaiduTranslator(_HTTPTranslator):
    name = "baidu"
    _API = "https://fanyi-api.baidu.com/api/trans/vip/translate"

    def __init__(self, app_id: str, app_key: str, segment_chars: int = 300):
        super().__init__(segment_chars)
        self.app_id = (app_id or "").strip()
        self.app_key = (app_key or "").strip()

    def validate(self) -> None:
        if not self.app_id or not self.app_key:
            raise TranslationError(
                "百度翻译未配置 app_id / app_key"
                "（https://fanyi-api.baidu.com → 管理控制台）"
            )

    def describe(self) -> str:
        return "百度翻译（通用文本翻译 API）"

    def _translate_one(self, text: str, src: Optional[str], tgt: str) -> str:
        code = _BAIDU_LANG.get(tgt)
        if code is None:
            raise TranslationError(
                f"百度翻译暂不支持目标语言 {tgt}（支持：{', '.join(_BAIDU_LANG)}）"
            )
        salt = str(int(time.time() * 1000))
        sign = hashlib.md5(
            f"{self.app_id}{text}{salt}{self.app_key}".encode("utf-8")
        ).hexdigest()
        data = self._get_json(self._API, params={
            "q": text, "from": "auto", "to": code,
            "appid": self.app_id, "salt": salt, "sign": sign,
        })
        if "error_code" in data:
            hint = {"54001": "签名错误", "52003": "密钥无效",
                    "58003": "余额不足"}.get(str(data["error_code"]), "")
            raise TranslationError(
                f"百度翻译错误 {data['error_code']} {data.get('error_msg', '')} {hint}"
            )
        items = data.get("trans_result") or []
        if not items:
            raise TranslationError(f"百度翻译返回为空：{str(data)[:200]}")
        return "".join(item.get("dst", "") for item in items)


# ---------------------------------------------------------------------------
# Google 免费接口（实验性：非官方端点，无需 key，可能失效）
# ---------------------------------------------------------------------------
class GoogleFreeTranslator(_HTTPTranslator):
    name = "google_free"
    _API = "https://translate.googleapis.com/translate_a/single"

    def describe(self) -> str:
        return "Google 免费接口（实验性，非官方，可能失效）"

    def _translate_one(self, text: str, src: Optional[str], tgt: str) -> str:
        data = self._get_json(self._API, params={
            "client": "gtx", "dt": "t",
            "sl": src or "auto", "tl": tgt, "q": text,
        })
        try:
            segments = data[0] or []
        except Exception:
            raise TranslationError(
                f"Google 免费接口返回异常：{str(data)[:200]}"
            ) from None
        return "".join(seg[0] for seg in segments if seg and seg[0])
