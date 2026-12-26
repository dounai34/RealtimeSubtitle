"""config 包：配置模型与 config.json 读写。"""

from .settings import (
    AppConfig,
    AudioConfig,
    ASRConfig,
    TranslateConfig,
    OverlayConfig,
    HotkeyConfig,
    UIConfig,
    load_config,
    save_config,
    config_path,
)

__all__ = [
    "AppConfig", "AudioConfig", "ASRConfig", "TranslateConfig",
    "OverlayConfig", "HotkeyConfig", "UIConfig",
    "load_config", "save_config", "config_path",
]
