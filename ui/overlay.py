"""悬浮字幕窗（重点模块）。

行为：
- 无边框 + 永久置顶 + 半透明黑底圆角；Qt.Tool + WA_ShowWithoutActivating 不抢焦点，
  游戏全屏时也能浮在其上（独占全屏例外，见 README）。
- 鼠标拖拽移动（locked 时禁止）；位置/样式改动通过 config_changed 信号交主窗口持久化。
- 滚轮调整字号（8~80）；右键菜单：显示模式 / 锁定位置 / 点击穿透 / 隐藏窗口。
- 点击穿透：开启后本窗口不接收任何鼠标事件，需经主窗口复选框或重新启动恢复，
  因此菜单里开启时弹提示。
- 渲染：QTextLayout 按 CJK 任意断行；QPainterPath 黑描边 + 白填充，任何背景下可读。
- 新字幕整条顶入（条与条之间留空），总行数超 max_lines 移除最旧；
  display_seconds 无新字幕自动淡出（QPropertyAnimation）。
- 排队机制：每条字幕至少停留 min_display_seconds 才会被下一条覆盖，
  期间新字幕先入队等待（上限 2 条，积压时把最旧的并入下一条，不丢内容）；
  min_display_seconds=0 关闭排队。
"""

from __future__ import annotations

import time
from collections import deque
from typing import List

from PySide6.QtCore import QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QFont, QFontMetricsF, QPainter, QPainterPath,
    QPen, QTextLayout, QTextOption,
)
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from config.settings import OverlayConfig
from core.models import SubtitleItem
from translate import smart_join

_PAD = 14          # 内边距（像素）
_RADIUS = 12       # 圆角
_MIN_SIZE = (240, 44)
_LINE_SPACING = 1.55   # 行距 = 字体行高 × 此倍数（原 1.3，粗体+黑描边时太挤）
_BLOCK_GAP = 0.65      # 相邻两条字幕之间的额外间隔（× 行高）
_MAX_PENDING = 2       # 排队上限：积压时把最旧的并入下一条（不丢内容，实时性优先）


class SubtitleOverlay(QWidget):
    config_changed = Signal()  # 位置/字号/模式等变化，主窗口负责 save_config

    def __init__(self, cfg: OverlayConfig):
        super().__init__(
            None,
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool,
        )
        self.cfg = cfg
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._blocks: List[List[str]] = []        # 每条字幕的原始行（未 wrap）
        self._render_blocks: List[List[str]] = []  # wrap 后实际绘制的行，按条分组
        self._drag_offset = None
        self._anim: QPropertyAnimation | None = None
        self._pending: deque = deque()       # 排队等待展示的字幕
        self._shown_at: float | None = None  # 最近一条上屏时间（monotonic 秒）
        self._fade_timer = QTimer(self)
        self._fade_timer.setSingleShot(True)
        self._fade_timer.timeout.connect(self._fade_out)
        self._flush_timer = QTimer(self)     # 到点重试展示排队中的字幕
        self._flush_timer.setSingleShot(True)
        self._flush_timer.timeout.connect(self._flush_pending)
        self.resize(*_MIN_SIZE)

    # ------------------------------------------------------------ 字幕内容
    def show_subtitle(self, item: SubtitleItem) -> None:
        """新字幕先入队；上一条没待够最短停留时间时排队等待，不被立刻顶掉。"""
        if len(self._pending) >= _MAX_PENDING:
            # 积压时把最旧的并入它后面一条（相邻短句合成一条），不丢内容
            oldest = self._pending.popleft()
            nxt = self._pending[0]
            nxt.source_text = smart_join(oldest.source_text, nxt.source_text)
            nxt.target_text = smart_join(oldest.target_text, nxt.target_text)
        self._pending.append(item)
        self._flush_pending()

    def _flush_pending(self) -> None:
        while self._pending:
            if self._shown_at is not None:
                wait = self.cfg.min_display_seconds - (time.monotonic() - self._shown_at)
                if wait > 0.05:
                    self._flush_timer.start(int(wait * 1000) + 20)  # 到点再展示下一条
                    return
            self._show_item(self._pending.popleft())
            self._shown_at = time.monotonic()

    def _show_item(self, item: SubtitleItem) -> None:
        cfg = self.cfg
        lines = []
        if cfg.mode == "bilingual":
            lines.append(item.source_text)
        lines.append(item.target_text)
        lines = [x for x in lines if x and x.strip()]
        if lines:
            self._blocks.append(lines)  # 一条字幕一个块，块间绘制时留空
        max_lines = max(1, cfg.max_lines)
        while len(self._blocks) > 1 and sum(len(b) for b in self._blocks) > max_lines:
            self._blocks.pop(0)  # 整条移除最旧字幕
        while self._blocks and sum(len(b) for b in self._blocks) > max_lines:
            self._blocks[0].pop(0)  # 单条超长时裁掉它最旧的行
            if not self._blocks[0]:
                self._blocks.pop(0)
        if self._anim is not None:
            self._anim.stop()
        self.setWindowOpacity(1.0)
        self._refit()
        if not self.isVisible():
            self._restore_position()
            self.show()
        self._fade_timer.start(int(max(1.0, cfg.display_seconds) * 1000))

    def clear(self) -> None:
        self._pending.clear()
        self._shown_at = None
        self._flush_timer.stop()
        self._blocks.clear()
        self._render_blocks.clear()
        self._fade_timer.stop()
        self.hide()

    # ------------------------------------------------------------ 样式开关
    def is_click_through(self) -> bool:
        return bool(self.windowFlags() & Qt.WindowTransparentForInput)

    def set_click_through(self, on: bool) -> None:
        if self.is_click_through() == on:
            return
        visible = self.isVisible()
        self.setWindowFlag(Qt.WindowTransparentForInput, on)
        if visible:
            self.hide()
            self.show()

    def set_locked(self, on: bool) -> None:
        self.cfg.locked = on
        self.config_changed.emit()

    # ------------------------------------------------------------ 布局计算
    def _font(self) -> QFont:
        f = QFont(self.cfg.font_family)
        f.setPointSize(self.cfg.font_size)
        f.setBold(self.cfg.font_bold)
        # 字间留空：黑描边以字形边缘为中心，一半宽度吃进字里，相邻汉字轮廓会粘在一起
        # 注意：PercentageSpacing 的单位是百分数（100=默认不变），不是 1.10 这种小数
        f.setLetterSpacing(QFont.PercentageSpacing, 110)
        return f

    def _wrap(self, text: str, font: QFont, max_w: float) -> List[str]:
        layout = QTextLayout(text, font)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(opt)
        out: List[str] = []
        layout.beginLayout()
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(max_w)
            piece = text[line.textStart():line.textStart() + line.textLength()].strip()
            if piece:
                out.append(piece)
        layout.endLayout()
        return out or ([text] if text.strip() else [])

    def _refit(self) -> None:
        """按内容重新计算窗口尺寸并触发重绘。"""
        font = self._font()
        fm = QFontMetricsF(font)
        screen = self.screen() or QApplication.primaryScreen()
        avail_w = screen.availableGeometry().width() if screen else 1280
        w_max = max(_MIN_SIZE[0], int(avail_w * self.cfg.max_width_ratio))
        self._render_blocks = []
        for block in self._blocks:  # 按条 wrap，保持条边界
            wrapped = []
            for raw in block:
                wrapped.extend(self._wrap(raw, font, w_max - _PAD * 2))
            if wrapped:
                self._render_blocks.append(wrapped)
        flat = [x for b in self._render_blocks for x in b]
        text_w = max(
            (fm.horizontalAdvance(x) for x in flat), default=0.0
        )
        w = min(w_max, int(text_w) + _PAD * 2 + 8)
        line_h = fm.height() * _LINE_SPACING
        gaps = line_h * _BLOCK_GAP * max(0, len(self._render_blocks) - 1)
        h = max(_MIN_SIZE[1], int(_PAD * 2 + line_h * len(flat) + gaps + 6))
        self.resize(w, h)
        self.update()

    def _restore_position(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        g = screen.availableGeometry() if screen else self.geometry()
        if self.cfg.x is None or self.cfg.y is None:
            # 默认：屏幕下方居中
            self.move(
                g.x() + (g.width() - self.width()) // 2,
                g.y() + int(g.height() * 0.78),
            )
        else:
            x = max(g.x(), min(self.cfg.x, g.x() + g.width() - self.width()))
            y = max(g.y(), min(self.cfg.y, g.y() + g.height() - self.height()))
            self.move(x, y)

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        if self.cfg.background_alpha > 0:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, max(0, min(255, self.cfg.background_alpha))))
            p.drawRoundedRect(self.rect(), _RADIUS, _RADIUS)
        if not self._render_blocks:
            return
        font = self._font()
        fm = QFontMetricsF(font)
        line_h = fm.height() * _LINE_SPACING
        outline_w = max(0.0, self.cfg.outline_width)
        y = float(_PAD)
        for i, block in enumerate(self._render_blocks):
            if i > 0:
                y += line_h * _BLOCK_GAP  # 条与条之间留空，避免上下挤成一片
            for line in block:
                baseline = y + fm.ascent()
                path = QPainterPath()
                path.addText(float(_PAD), baseline, font, line)
                if outline_w > 0:
                    p.setPen(QPen(
                        QColor(self.cfg.outline_color), outline_w * 2,
                        Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin,
                    ))
                else:
                    p.setPen(Qt.NoPen)
                p.setBrush(QColor(self.cfg.text_color))
                p.drawPath(path)
                y += line_h

    # ------------------------------------------------------------ 淡出动画
    def _fade_out(self) -> None:
        if not self.isVisible():
            return
        self._anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._anim.setDuration(400)
        self._anim.setStartValue(1.0)
        self._anim.setEndValue(0.0)
        self._anim.finished.connect(self._after_fade)
        self._anim.start()

    def _after_fade(self) -> None:
        self.hide()
        self.setWindowOpacity(1.0)

    def hideEvent(self, event) -> None:  # noqa: N802（Qt 命名）
        self._fade_timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------ 鼠标交互
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and not self.cfg.locked:
            self._drag_offset = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._drag_offset is not None and (e.buttons() & Qt.LeftButton):
            self.move(e.globalPosition().toPoint() - self._drag_offset)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            pos = self.frameGeometry().topLeft()
            self.cfg.x, self.cfg.y = pos.x(), pos.y()
            self.config_changed.emit()
        super().mouseReleaseEvent(e)

    def wheelEvent(self, e) -> None:
        if self.cfg.locked:
            return
        step = 2 if e.angleDelta().y() > 0 else -2
        self.cfg.font_size = max(8, min(80, self.cfg.font_size + step))
        self._refit()
        self.config_changed.emit()

    def contextMenuEvent(self, e) -> None:  # noqa: N802
        cfg = self.cfg
        menu = QMenu(self)

        mode_menu = menu.addMenu("显示模式")
        grp = QActionGroup(mode_menu)
        a_target = QAction("仅译文", mode_menu, checkable=True,
                           checked=(cfg.mode == "target"))
        a_biling = QAction("原文+译文", mode_menu, checkable=True,
                           checked=(cfg.mode == "bilingual"))
        grp.addAction(a_target)
        grp.addAction(a_biling)
        a_target.triggered.connect(lambda: self._set_mode("target"))
        a_biling.triggered.connect(lambda: self._set_mode("bilingual"))
        mode_menu.addAction(a_target)
        mode_menu.addAction(a_biling)

        a_lock = QAction("锁定位置", menu, checkable=True, checked=cfg.locked)
        a_lock.toggled.connect(self.set_locked)
        menu.addAction(a_lock)

        a_ct = QAction("点击穿透", menu, checkable=True,
                       checked=self.is_click_through())
        a_ct.toggled.connect(self._ask_click_through)
        menu.addAction(a_ct)

        menu.addSeparator()
        a_hide = QAction("隐藏字幕窗", menu)
        a_hide.triggered.connect(self.hide)
        menu.addAction(a_hide)

        menu.exec(e.globalPos())

    def _set_mode(self, mode: str) -> None:
        self.cfg.mode = mode
        self._refit()
        self.config_changed.emit()

    def _ask_click_through(self, on: bool) -> None:
        if on:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(
                self, "点击穿透已开启",
                "鼠标事件将穿透字幕窗直达下层窗口。\n"
                "恢复方式：主窗口“点击穿透”复选框取消勾选。",
            )
        self.set_click_through(on)
        self.config_changed.emit()
