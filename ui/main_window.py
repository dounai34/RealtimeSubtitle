"""主控窗口：启停、设备/语言/模型/引擎选择、字幕窗开关、运行日志。

职责边界：本窗口只做参数收集、展示与持久化；识别/翻译运行在 core.Pipeline，
字幕渲染在 ui.SubtitleOverlay。所有跨线程结果经 PipelineBridge 信号到达本窗口。
"""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QPushButton, QVBoxLayout,
    QWidget,
)

from audio import create_capture
from config.settings import AppConfig, save_config
from core.pipeline import Pipeline, PipelineBridge
from translate import LANG_NAMES
from .hotkeys import HotkeyManager
from .overlay import SubtitleOverlay

MODELS = ["tiny", "base", "small", "medium", "large-v3"]

# (引擎 id, 下拉显示名, 凭据输入框提示)
ENGINES = [
    ("argos", "argos 离线翻译（默认）",
     "argos 无需凭据；安装语言对：argospm install translate-en_zh"),
    ("deepl", "DeepL", "DeepL API Key（免费 key 以 :fx 结尾）"),
    ("openai", "OpenAI 兼容接口", "API Key（base_url / model 在 config.json 修改）"),
    ("baidu", "百度翻译", "格式：APP_ID:APP_KEY"),
    ("google_free", "Google 免费（实验性）", "Google 免费接口无需凭据"),
]


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("实时视频翻译字幕")
        self.resize(720, 600)
        self._current_engine = cfg.translate.engine

        self.bridge = PipelineBridge()
        self.pipeline = Pipeline(cfg, self.bridge)
        self.overlay = SubtitleOverlay(cfg.ui.overlay)
        self.overlay.config_changed.connect(self._on_overlay_changed)

        self.hotkeys = HotkeyManager(dict(cfg.ui.hotkeys.model_dump()))
        self.hotkeys.triggered.connect(self._on_hotkey)
        failed = self.hotkeys.start()
        if failed:
            QTimer.singleShot(0, lambda: self._append_log(
                f"部分全局热键注册失败：{', '.join(failed)}"
                "（可能被其他程序占用，可在 config.json 的 ui.hotkeys 里修改）", "warn"))

        self._build_ui()
        self._load_key_for(self._current_engine)
        self._refresh_devices()

        self.bridge.subtitle_ready.connect(self._on_subtitle)
        self.bridge.asr_ready.connect(self._on_asr)
        self.bridge.log_line.connect(self._on_log)
        self.bridge.state_changed.connect(self._on_state)

    # ---------------------------------------------------------------- 界面搭建
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        g1 = QGroupBox("音频捕获（系统声音 loopback）")
        f1 = QFormLayout(g1)
        dev_row = QHBoxLayout()
        self.dev_combo = QComboBox()
        self.dev_combo.setMinimumWidth(380)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self._refresh_devices)
        dev_row.addWidget(self.dev_combo, 1)
        dev_row.addWidget(btn_refresh)
        f1.addRow("Loopback 设备：", dev_row)

        g2 = QGroupBox("识别与翻译")
        f2 = QFormLayout(g2)
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODELS)
        self.src_combo = QComboBox()
        self.src_combo.addItem("自动检测", "auto")
        for code, name in LANG_NAMES.items():
            self.src_combo.addItem(name, code)
        self.tgt_combo = QComboBox()
        for code, name in LANG_NAMES.items():
            self.tgt_combo.addItem(name, code)
        self.engine_combo = QComboBox()
        for eid, label, _ in ENGINES:
            self.engine_combo.addItem(label, eid)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self.key_edit = QLineEdit()
        f2.addRow("Whisper 模型：", self.model_combo)
        f2.addRow("源语言：", self.src_combo)
        f2.addRow("目标语言：", self.tgt_combo)
        f2.addRow("翻译引擎：", self.engine_combo)
        f2.addRow("凭据：", self.key_edit)

        g3 = QGroupBox("字幕窗")
        f3 = QFormLayout(g3)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("原文 + 译文（双语）", "bilingual")
        self.mode_combo.addItem("仅译文", "target")
        self.lock_check = QCheckBox("锁定位置（锁定后不可拖拽/缩放）")
        self.ct_check = QCheckBox("点击穿透（鼠标事件穿过字幕窗）")
        self.lock_check.toggled.connect(self._on_lock_toggled)
        self.ct_check.toggled.connect(self._on_clickthrough_toggled)
        self.min_disp_spin = QDoubleSpinBox()
        self.min_disp_spin.setRange(0.0, 15.0)
        self.min_disp_spin.setSingleStep(0.5)
        self.min_disp_spin.setSuffix(" 秒")
        self.min_disp_spin.setToolTip(
            "每条字幕至少停留的时间，期间新字幕先排队（0 = 关闭排队，来一条顶一条）")
        self.min_disp_spin.setValue(self.cfg.ui.overlay.min_display_seconds)
        self.min_disp_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.ui.overlay, "min_display_seconds", v))
        f3.addRow("显示模式：", self.mode_combo)
        f3.addRow("最短停留：", self.min_disp_spin)
        f3.addRow("", self.lock_check)
        f3.addRow("", self.ct_check)

        g4 = QGroupBox("运行")
        v4 = QHBoxLayout(g4)
        self.run_btn = QPushButton("开始翻译")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.clicked.connect(self._toggle_run)
        self.status_label = QLabel("未运行（Ctrl+Alt+T 开始/停止）")
        v4.addWidget(self.run_btn)
        v4.addWidget(self.status_label, 1)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(max(50, self.cfg.ui.log_lines))

        root.addWidget(g1)
        root.addWidget(g2)
        root.addWidget(g3)
        root.addWidget(g4)
        root.addWidget(QLabel("运行日志："))
        root.addWidget(self.log_view, 1)
        self.setCentralWidget(central)

        self._select(self.model_combo, self.cfg.asr.model)
        self._select(self.src_combo, self.cfg.asr.language)
        self._select(self.tgt_combo, self.cfg.translate.target_language)
        self._select(self.engine_combo, self.cfg.translate.engine)
        self._select(self.mode_combo, self.cfg.ui.overlay.mode)
        self.lock_check.setChecked(self.cfg.ui.overlay.locked)

    @staticmethod
    def _select(combo: QComboBox, data) -> None:
        idx = combo.findData(data)
        if idx < 0:  # 纯 addItems 的下拉框（如 Whisper 模型）没有 data，按显示文本回退匹配
            idx = combo.findText(str(data))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    # ---------------------------------------------------------------- 设备
    def _refresh_devices(self) -> None:
        self.dev_combo.clear()
        self.dev_combo.addItem("默认输出设备（loopback）", None)
        try:
            capture = create_capture(self.cfg.audio.backend)
            devices = capture.list_loopback_devices()
        except Exception as exc:
            self._append_log(f"枚举 loopback 设备失败：{exc}", "error")
            devices = []
        for d in devices:
            self.dev_combo.addItem(f"{d.name}  [{d.backend}]", d.id)
        if self.cfg.audio.device_id is not None:
            self._select(self.dev_combo, self.cfg.audio.device_id)
        if devices:
            self._append_log(f"发现 {len(devices)} 个可捕获的输出设备", "info")

    # ---------------------------------------------------------------- 引擎凭据
    def _on_engine_changed(self) -> None:
        eid = self.engine_combo.currentData()
        if not eid:
            return
        self._save_key_for(self._current_engine)
        self._current_engine = eid
        self._load_key_for(eid)

    def _save_key_for(self, engine: str) -> None:
        text = self.key_edit.text().strip()
        t = self.cfg.translate
        if engine == "deepl":
            t.deepl.api_key = text
        elif engine == "openai":
            t.openai.api_key = text
        elif engine == "baidu" and ":" in text:
            appid, _, appkey = text.partition(":")
            t.baidu.app_id, t.baidu.app_key = appid.strip(), appkey.strip()

    def _load_key_for(self, engine: str) -> None:
        t = self.cfg.translate
        if engine == "deepl":
            self.key_edit.setText(t.deepl.api_key)
        elif engine == "openai":
            self.key_edit.setText(t.openai.api_key)
        elif engine == "baidu":
            self.key_edit.setText(
                f"{t.baidu.app_id}:{t.baidu.app_key}" if t.baidu.app_id else ""
            )
        else:
            self.key_edit.setText("")
        hints = {e[0]: e[2] for e in ENGINES}
        self.key_edit.setPlaceholderText(hints.get(engine, ""))
        self.key_edit.setEnabled(engine not in ("argos", "google_free"))

    # ---------------------------------------------------------------- 运行控制
    def _apply_ui_to_cfg(self) -> None:
        self._save_key_for(self._current_engine)
        cfg = self.cfg
        cfg.audio.device_id = self.dev_combo.currentData()
        cfg.asr.model = self.model_combo.currentText()
        cfg.asr.language = self.src_combo.currentData() or "auto"
        cfg.translate.target_language = self.tgt_combo.currentData() or "zh"
        cfg.translate.engine = self.engine_combo.currentData() or "argos"
        cfg.ui.overlay.mode = self.mode_combo.currentData() or "bilingual"
        cfg.ui.overlay.locked = self.lock_check.isChecked()
        cfg.ui.overlay.min_display_seconds = self.min_disp_spin.value()

    def _toggle_run(self) -> None:
        if self.pipeline.running:
            self.pipeline.stop()
            return
        self._apply_ui_to_cfg()
        self.run_btn.setEnabled(False)  # 防连点；state_changed 回调里恢复
        if not self.pipeline.start():
            self.run_btn.setEnabled(True)
            return
        self._append_log(
            "初始化中：首次运行需下载 whisper 模型，模型加载需几秒到几十秒…", "info")

    def _on_state(self, state: str) -> None:
        if state == "running":
            self.run_btn.setText("停止翻译")
            self.run_btn.setEnabled(True)
            self.status_label.setText("运行中（Ctrl+Alt+T 停止）")
        else:
            self.run_btn.setText("开始翻译")
            self.run_btn.setEnabled(True)
            self.status_label.setText("未运行（Ctrl+Alt+T 开始/停止）")
            self.overlay.clear()

    # ---------------------------------------------------------------- 日志回调
    def _on_subtitle(self, item) -> None:
        self.overlay.show_subtitle(item)
        flag = "" if item.translated else "  ⚠ 翻译失败，本条仅显示原文"
        self._append_log(
            f"字幕[{item.language}] {item.source_text} → {item.target_text}"
            f"  端到端 {item.end_to_end_ms}ms{flag}", "info")

    def _on_asr(self, r) -> None:
        self._append_log(
            f"识别[{r.language}] {r.text}"
            f"（音频 {r.audio_duration:.1f}s / 转写 {r.transcribe_seconds:.2f}s）",
            "info")

    def _on_log(self, text: str, level: str) -> None:
        self._append_log(text, level)

    def _append_log(self, text: str, level: str = "info") -> None:
        ts = time.strftime("%H:%M:%S")
        prefix = {"info": "INFO", "warn": "WARN", "error": "ERR"}.get(level, "INFO")
        self.log_view.appendPlainText(f"[{ts}] {prefix} {text}")

    # ---------------------------------------------------------------- 字幕窗联动
    def _on_overlay_changed(self) -> None:
        # 字幕窗侧改动（拖拽/滚轮/右键菜单）→ 同步本窗口控件并持久化
        for check, value in (
            (self.lock_check, self.cfg.ui.overlay.locked),
            (self.ct_check, self.overlay.is_click_through()),
        ):
            check.blockSignals(True)
            check.setChecked(value)
            check.blockSignals(False)
        save_config(self.cfg)

    def _on_lock_toggled(self, on: bool) -> None:
        self.overlay.set_locked(on)  # 内部 emit config_changed → 同步+持久化

    def _on_clickthrough_toggled(self, on: bool) -> None:
        self.overlay.set_click_through(on)

    # ---------------------------------------------------------------- 热键
    def _on_hotkey(self, action: str) -> None:
        if action == "toggle_run":
            self._toggle_run()
        elif action == "toggle_overlay":
            self.overlay.setVisible(not self.overlay.isVisible())
        elif action == "toggle_lock":
            self.overlay.set_locked(not self.cfg.ui.overlay.locked)
            self._append_log(
                f"字幕窗已{'锁定' if self.cfg.ui.overlay.locked else '解锁'}", "info")

    # ---------------------------------------------------------------- 退出
    def closeEvent(self, event) -> None:  # noqa: N802
        self.pipeline.stop()
        self.overlay.clear()
        self.hotkeys.stop()
        self._save_key_for(self._current_engine)
        save_config(self.cfg)
        event.accept()
