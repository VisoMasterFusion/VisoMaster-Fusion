# app/ui/widgets/card_manager.py
from __future__ import annotations

import itertools
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.ui.widgets.sortable_widgets import SortableDataRole, SortableListWidget


class CardLayoutMode(str, Enum):
    """Layout aspect ratio mode for thumbnail cards."""

    WIDESCREEN_16_9 = "16:9"  # For Target Media (videos, photos)
    SQUARE_1_1 = "1:1"  # For Face Panels (input faces)


class CardSizePreset(str, Enum):
    """Supported thumbnail card size presets across media panels."""

    SMALL = "Small"
    MEDIUM = "Medium"
    LARGE = "Large"


@dataclass(frozen=True)
class CardDimensions:
    """Immutable geometry specification for a media card size preset."""

    label: str
    icon_width: int
    icon_height: int
    padding_x: int
    padding_top: int
    text_height: int
    spacing: int = 6

    @property
    def thumb_width(self) -> int:
        return self.icon_width

    @property
    def thumb_height(self) -> int:
        return self.icon_height

    @property
    def icon_qsize(self) -> QtCore.QSize:
        return QtCore.QSize(self.icon_width, self.icon_height)

    @property
    def grid_qsize(self) -> QtCore.QSize:
        width = self.icon_width + (self.padding_x * 2)
        height = self.icon_height + self.padding_top + self.text_height + 6
        return QtCore.QSize(width, height)


# 16:9 Widescreen Presets (Target Media)
WIDESCREEN_16_9_PRESETS: Dict[CardSizePreset, CardDimensions] = {
    CardSizePreset.SMALL: CardDimensions(
        label="Small",
        icon_width=120,
        icon_height=68,
        padding_x=8,
        padding_top=6,
        text_height=34,
        spacing=4,
    ),
    CardSizePreset.MEDIUM: CardDimensions(
        label="Medium",
        icon_width=160,
        icon_height=90,
        padding_x=8,
        padding_top=6,
        text_height=36,
        spacing=6,
    ),
    CardSizePreset.LARGE: CardDimensions(
        label="Large",
        icon_width=224,
        icon_height=126,
        padding_x=10,
        padding_top=8,
        text_height=38,
        spacing=8,
    ),
}

# 1:1 Square Presets (Input Faces)
SQUARE_1_1_PRESETS: Dict[CardSizePreset, CardDimensions] = {
    CardSizePreset.SMALL: CardDimensions(
        label="Small",
        icon_width=64,
        icon_height=64,
        padding_x=6,
        padding_top=6,
        text_height=34,
        spacing=4,
    ),
    CardSizePreset.MEDIUM: CardDimensions(
        label="Medium",
        icon_width=96,
        icon_height=96,
        padding_x=8,
        padding_top=6,
        text_height=36,
        spacing=6,
    ),
    CardSizePreset.LARGE: CardDimensions(
        label="Large",
        icon_width=140,
        icon_height=140,
        padding_x=8,
        padding_top=8,
        text_height=38,
        spacing=8,
    ),
}

# Custom data role storing compressed thumbnail bytes (or raw QPixmap for legacy callers)
RAW_THUMBNAIL_PIXMAP_ROLE: int = int(Qt.ItemDataRole.UserRole) + 50
# Monotonic unique cache key so LRU cache entries never collide after item deletion/reload
RAW_THUMBNAIL_KEY_ROLE: int = int(Qt.ItemDataRole.UserRole) + 51
_THUMBNAIL_KEY_COUNTER = itertools.count(1)


@dataclass(frozen=True)
class CardThemeTokens:
    """Resolved QSS color & border tokens extracted from the active QApplication stylesheet."""

    bg_normal: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#1a1a1a"))
    bg_hover: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#1f1f1f"))
    bg_selected: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#274d57"))
    border_normal: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#363636"))
    border_hover: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#4090a3"))
    border_selected: QtGui.QColor = field(
        default_factory=lambda: QtGui.QColor("#4090a3")
    )
    text_normal: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#f0f0f0"))
    text_selected: QtGui.QColor = field(default_factory=lambda: QtGui.QColor("#ffffff"))
    border_radius: float = 5.0
    border_width_normal: float = 1.0
    border_width_selected: float = 2.0

    @classmethod
    def from_active_theme(
        cls, list_object_name: str = "", theme_name: str = ""
    ) -> "CardThemeTokens":
        """Extract card styling tokens from the active QApplication stylesheet."""
        app = QtWidgets.QApplication.instance()
        qss = app.styleSheet() if isinstance(app, QtWidgets.QApplication) else ""

        is_light = "light" in (theme_name or "").lower()
        if not theme_name and qss:
            # Heuristic when theme name wasn't passed explicitly
            bg_hint = cls._extract_qss_block(
                qss, ("TargetMediaCardButton", "InputFaceCardButton"), pseudo=""
            )
            parsed_bg = (
                cls._parse_prop(bg_hint, "background-color") if bg_hint else None
            )
            if parsed_bg:
                c = QtGui.QColor(parsed_bg)
                if c.isValid() and c.lightness() > 160:
                    is_light = True

        primary = "#0078d4" if is_light else "#4090a3"
        bg_normal = "#f5f5f5" if is_light else "#1a1a1a"
        bg_hover = "#eaeaea" if is_light else "#1f1f1f"
        bg_selected = "#d0e8f8" if is_light else "#274d57"
        border_normal = "#d0d0d0" if is_light else "#363636"
        border_hover = primary
        border_selected = primary
        text_normal = "#1a1a1a" if is_light else "#f0f0f0"
        text_selected = "#000000" if is_light else "#ffffff"
        radius = 5.0
        bw_normal = 1.0
        bw_selected = 2.0

        button_selectors = (
            ("InputFaceCardButton", "TargetMediaCardButton")
            if "face" in list_object_name.lower()
            else ("TargetMediaCardButton", "InputFaceCardButton")
        )

        if qss:
            normal_block = cls._extract_qss_block(qss, button_selectors, pseudo="")
            if normal_block:
                bg_normal = (
                    cls._parse_prop(normal_block, "background-color") or bg_normal
                )
                text_normal = cls._parse_prop(normal_block, "color") or text_normal
                b_w, b_col = cls._parse_border(normal_block)
                if b_col:
                    border_normal = b_col
                if b_w is not None:
                    bw_normal = b_w
                rad = cls._parse_px(normal_block, "border-radius")
                if rad is not None:
                    radius = rad

            hover_block = cls._extract_qss_block(qss, button_selectors, pseudo=":hover")
            if hover_block:
                bg_hover = cls._parse_prop(hover_block, "background-color") or bg_hover
                _, b_col = cls._parse_border(hover_block)
                if b_col:
                    border_hover = b_col

            sel_block = cls._extract_qss_block(qss, button_selectors, pseudo=":checked")
            if sel_block:
                bg_selected = (
                    cls._parse_prop(sel_block, "background-color") or bg_selected
                )
                text_selected = cls._parse_prop(sel_block, "color") or text_selected
                b_w, b_col = cls._parse_border(sel_block)
                if b_col:
                    border_selected = b_col
                if b_w is not None:
                    bw_selected = b_w

        return cls(
            bg_normal=QtGui.QColor(bg_normal),
            bg_hover=QtGui.QColor(bg_hover),
            bg_selected=QtGui.QColor(bg_selected),
            border_normal=QtGui.QColor(border_normal),
            border_hover=QtGui.QColor(border_hover),
            border_selected=QtGui.QColor(border_selected),
            text_normal=QtGui.QColor(text_normal),
            text_selected=QtGui.QColor(text_selected),
            border_radius=radius,
            border_width_normal=bw_normal,
            border_width_selected=bw_selected,
        )

    @staticmethod
    def _extract_qss_block(
        qss: str, selectors: tuple[str, ...], pseudo: str = ""
    ) -> str:
        for raw_sel in selectors:
            if not raw_sel:
                continue
            target = f"{raw_sel}{pseudo}"
            pattern = re.compile(
                r"(?:^|[\s,}])" + re.escape(target) + r"(?=\s*[,{])[^{]*\{([^}]*)\}",
                re.IGNORECASE | re.MULTILINE,
            )
            matched_body = ""
            for match in pattern.finditer(qss):
                matched_body = match.group(1)
            if matched_body:
                return matched_body
        return ""

    @staticmethod
    def _parse_prop(block: str, prop_name: str) -> Optional[str]:
        m = re.search(
            rf"(?:^|;|\s){re.escape(prop_name)}\s*:\s*([^;}}]+)",
            block,
            re.IGNORECASE,
        )
        return m.group(1).strip() if m else None

    @classmethod
    def _parse_px(cls, block: str, prop_name: str) -> Optional[float]:
        val = cls._parse_prop(block, prop_name)
        if not val:
            return None
        m = re.search(r"([0-9.]+)\s*px", val, re.IGNORECASE)
        return float(m.group(1)) if m else None

    @classmethod
    def _parse_border(cls, block: str) -> tuple[Optional[float], Optional[str]]:
        val = cls._parse_prop(block, "border")
        if not val:
            return None, None
        w_match = re.search(r"([0-9.]+)\s*px", val, re.IGNORECASE)
        c_match = re.search(r"(#[0-9a-fA-F]{3,8}|rgba?\([^)]+\))", val)
        width = float(w_match.group(1)) if w_match else None
        color = c_match.group(1) if c_match else None
        return width, color


class MediaCardDelegate(QtWidgets.QStyledItemDelegate):
    """Theme-aware item delegate rendering both independent collapsible folder headers
    (with live loading progress bar) and uniform media/face cards.
    """

    FOLDER_HEADER_HEIGHT: int = 30
    MAX_SCALED_PIXMAP_CACHE: int = 512

    def __init__(
        self,
        dimensions: CardDimensions,
        tokens: CardThemeTokens,
        show_text: bool = True,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._dims = dimensions
        self._tokens = tokens
        self._show_text = show_text
        self._scaled_pixmap_cache: OrderedDict[tuple[int, int, int], QtGui.QPixmap] = (
            OrderedDict()
        )

    def set_dimensions(self, dimensions: CardDimensions) -> None:
        if (
            dimensions.icon_width != self._dims.icon_width
            or dimensions.icon_height != self._dims.icon_height
        ):
            self._scaled_pixmap_cache.clear()
        self._dims = dimensions

    def clear_pixmap_cache(self) -> None:
        self._scaled_pixmap_cache.clear()

    def _get_scaled_pixmap(
        self,
        raw_data,
        icon_w: int,
        icon_h: int,
        thumb_key: Optional[int] = None,
    ) -> Optional[QtGui.QPixmap]:
        """Decodes/scales thumbnail data once and serves repaints from a bounded LRU cache."""
        if isinstance(raw_data, (bytes, bytearray, memoryview, QtCore.QByteArray)):
            key_id = (
                int(thumb_key)
                if isinstance(thumb_key, int) and thumb_key > 0
                else hash((len(raw_data), bytes(raw_data[:64])))
            )
            cache_key = (key_id, icon_w, icon_h)
            cached = self._scaled_pixmap_cache.get(cache_key)
            if cached is not None:
                self._scaled_pixmap_cache.move_to_end(cache_key)
                return cached
            pm = QtGui.QPixmap()
            if not pm.loadFromData(bytes(raw_data)):
                return None
            scaled = (
                pm
                if (pm.width() <= icon_w and pm.height() <= icon_h)
                else pm.scaled(
                    icon_w,
                    icon_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._scaled_pixmap_cache[cache_key] = scaled
            while len(self._scaled_pixmap_cache) > self.MAX_SCALED_PIXMAP_CACHE:
                self._scaled_pixmap_cache.popitem(last=False)
            return scaled

        if isinstance(raw_data, QtGui.QPixmap) and not raw_data.isNull():
            cache_key = (int(raw_data.cacheKey()), icon_w, icon_h)
            cached = self._scaled_pixmap_cache.get(cache_key)
            if cached is not None:
                self._scaled_pixmap_cache.move_to_end(cache_key)
                return cached
            scaled = (
                raw_data
                if (raw_data.width() == icon_w and raw_data.height() == icon_h)
                else raw_data.scaled(
                    icon_w,
                    icon_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._scaled_pixmap_cache[cache_key] = scaled
            while len(self._scaled_pixmap_cache) > self.MAX_SCALED_PIXMAP_CACHE:
                self._scaled_pixmap_cache.popitem(last=False)
            return scaled

        return None

    def set_theme_tokens(self, tokens: CardThemeTokens) -> None:
        self._tokens = tokens

    def set_show_text(self, show_text: bool) -> None:
        self._show_text = show_text

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> QtCore.QSize:
        if bool(index.data(SortableDataRole.IsFolderHeaderRole)):
            parent_widget = self.parent()
            if isinstance(parent_widget, QtWidgets.QAbstractScrollArea):
                vw = parent_widget.viewport().width()
            elif option.widget is not None:
                vw = option.widget.width()
            else:
                vw = 300
            width = max(120, vw - (self._dims.spacing * 2) - 4)
            return QtCore.QSize(width, self.FOLDER_HEADER_HEIGHT)

        if not self._show_text:
            width = self._dims.icon_width + (self._dims.padding_x * 2)
            height = self._dims.icon_height + (self._dims.padding_top * 2)
            return QtCore.QSize(width, height)
        return self._dims.grid_qsize

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        if bool(index.data(SortableDataRole.IsFolderHeaderRole)):
            self._paint_folder_header(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)

        is_checked = bool(index.data(SortableDataRole.CheckedRole))
        is_selected = bool(opt.state & QtWidgets.QStyle.StateFlag.State_Selected)
        is_hovered = bool(opt.state & QtWidgets.QStyle.StateFlag.State_MouseOver)

        # Always paint card box explicitly using CardThemeTokens so themes whose QSS
        # sets `#targetVideosList::item:selected { background: transparent; }` still
        # display crisp rounded cards and clear active/hover/selection borders.
        self._paint_card_box(
            painter,
            opt.rect,
            is_checked=is_checked,
            is_selected=is_selected,
            is_hovered=is_hovered,
        )

        rect = opt.rect.adjusted(2, 2, -2, -2)

        # 2. Draw Thumbnail inside Fixed Box
        icon_w = self._dims.icon_width
        icon_h = self._dims.icon_height
        icon_x = rect.x() + (rect.width() - icon_w) // 2
        icon_y = (
            rect.y() + self._dims.padding_top
            if self._show_text
            else rect.y() + (rect.height() - icon_h) // 2
        )
        icon_rect = QtCore.QRect(icon_x, icon_y, icon_w, icon_h)

        raw_thumb = index.data(RAW_THUMBNAIL_PIXMAP_ROLE)
        thumb_key = index.data(RAW_THUMBNAIL_KEY_ROLE)
        scaled = self._get_scaled_pixmap(raw_thumb, icon_w, icon_h, thumb_key)
        if scaled is None:
            icon = index.data(Qt.ItemDataRole.DecorationRole)
            if isinstance(icon, QtGui.QIcon) and not icon.isNull():
                scaled = self._get_scaled_pixmap(
                    icon.pixmap(icon_w, icon_h), icon_w, icon_h
                )

        if scaled is not None and not scaled.isNull():
            px = icon_rect.x() + (icon_rect.width() - scaled.width()) // 2
            py = icon_rect.y() + (icon_rect.height() - scaled.height()) // 2
            painter.drawPixmap(px, py, scaled)

        # 3. Draw 2-Line Wrapped Text using Theme Colors (only when show_text=True)
        if self._show_text:
            raw_text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if raw_text:
                text_rect = QtCore.QRect(
                    rect.x() + 4,
                    icon_rect.bottom() + 4,
                    rect.width() - 8,
                    max(16, self._dims.text_height - 2),
                )
                text_color = (
                    self._tokens.text_selected
                    if (is_checked or is_selected)
                    else self._tokens.text_normal
                )
                painter.setPen(text_color)

                font = opt.font
                if font.pointSize() > 0:
                    font.setPointSize(max(8, font.pointSize() - 1))
                painter.setFont(font)

                self._draw_two_line_wrapped_text(painter, text_rect, raw_text, font)

        painter.restore()

    def _paint_folder_header(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        is_hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)
        expanded = bool(index.data(SortableDataRole.FolderExpandedRole))
        vis_count = int(index.data(SortableDataRole.FolderVisibleCountRole) or 0)
        tot_count = int(index.data(SortableDataRole.FolderTotalCountRole) or 0)
        raw_progress = index.data(SortableDataRole.FolderProgressRole)
        progress = -1.0 if raw_progress is None else float(raw_progress)
        raw_label = str(index.data(Qt.ItemDataRole.DisplayRole) or "")

        bar_rect = option.rect.adjusted(2, 2, -2, -2)

        t = self._tokens
        bg_color = t.bg_hover if is_hovered else t.bg_normal
        border_color = t.border_hover if is_hovered else t.border_normal

        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(bar_rect), 4.0, 4.0)
        painter.fillPath(path, bg_color)

        # Draw Colored Progress Bar Background when folder is actively loading (0.0 <= progress < 1.0)
        if 0.0 <= progress < 1.0:
            clamped = max(0.0, min(1.0, progress))
            fill_w = int(round(bar_rect.width() * clamped))
            if fill_w > 0:
                painter.save()
                painter.setClipPath(path)
                fill_rect = QtCore.QRect(
                    bar_rect.left(),
                    bar_rect.top(),
                    fill_w,
                    bar_rect.height(),
                )
                prog_color = QtGui.QColor(t.border_selected)
                prog_color.setAlpha(95 if not is_hovered else 120)
                painter.fillRect(fill_rect, prog_color)

                accent_color = QtGui.QColor(t.border_selected)
                accent_color.setAlpha(210)
                painter.fillRect(
                    QtCore.QRect(
                        bar_rect.left(),
                        bar_rect.bottom() - 2,
                        fill_w,
                        2,
                    ),
                    accent_color,
                )
                painter.restore()

        painter.setPen(QtGui.QPen(border_color, 1.0))
        painter.drawPath(path)

        # Draw Expand / Collapse Chevron
        chev_cx = bar_rect.left() + 12
        chev_cy = bar_rect.center().y()
        chev_path = QtGui.QPainterPath()
        if expanded:
            chev_path.moveTo(chev_cx - 4, chev_cy - 2)
            chev_path.lineTo(chev_cx + 4, chev_cy - 2)
            chev_path.lineTo(chev_cx, chev_cy + 3)
        else:
            chev_path.moveTo(chev_cx - 2, chev_cy - 4)
            chev_path.lineTo(chev_cx + 3, chev_cy)
            chev_path.lineTo(chev_cx - 2, chev_cy + 4)
        chev_path.closeSubpath()
        painter.fillPath(chev_path, t.text_normal)

        # Draw Count Badge ("shown / total") on the right
        count_str = f"{vis_count} / {tot_count}"
        badge_font = QtGui.QFont(option.font)
        if badge_font.pointSize() > 0:
            badge_font.setPointSize(max(8, badge_font.pointSize() - 1))
        badge_font.setBold(True)
        badge_fm = QtGui.QFontMetrics(badge_font)
        badge_w = badge_fm.horizontalAdvance(count_str) + 14
        badge_h = min(18, bar_rect.height() - 6)
        badge_rect = QtCore.QRect(
            bar_rect.right() - badge_w - 6,
            bar_rect.center().y() - badge_h // 2,
            badge_w,
            badge_h,
        )

        badge_path = QtGui.QPainterPath()
        badge_path.addRoundedRect(QtCore.QRectF(badge_rect), 3.0, 3.0)
        badge_bg = QtGui.QColor(
            t.border_selected if 0.0 <= progress < 1.0 else t.border_normal
        )
        badge_bg.setAlpha(140 if 0.0 <= progress < 1.0 else 110)
        painter.fillPath(badge_path, badge_bg)

        painter.setFont(badge_font)
        painter.setPen(t.text_selected if 0.0 <= progress < 1.0 else t.text_normal)
        painter.drawText(badge_rect, int(Qt.AlignmentFlag.AlignCenter), count_str)

        # Draw Full Folder Path on the left (middle-elided so root & leaf folder names stay visible)
        title_font = QtGui.QFont(option.font)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(t.text_selected if is_hovered else t.text_normal)

        text_left = chev_cx + 10
        text_right = badge_rect.left() - 8
        if text_right > text_left:
            text_rect = QtCore.QRect(
                text_left,
                bar_rect.top(),
                text_right - text_left,
                bar_rect.height(),
            )
            title_fm = QtGui.QFontMetrics(title_font)
            elided_label = title_fm.elidedText(
                raw_label, Qt.TextElideMode.ElideMiddle, text_rect.width()
            )
            painter.drawText(
                text_rect,
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                elided_label,
            )

        painter.restore()

    def _paint_card_box(
        self,
        painter: QtGui.QPainter,
        item_rect: QtCore.QRect,
        *,
        is_checked: bool,
        is_selected: bool,
        is_hovered: bool,
    ) -> None:
        rect = item_rect.adjusted(1, 1, -1, -1)
        t = self._tokens

        if is_checked:
            bg_color = t.bg_selected
            border_color = t.border_selected
            border_width = t.border_width_selected
        elif is_selected:
            bg_color = QtGui.QColor(
                (t.bg_normal.red() + t.bg_selected.red()) // 2,
                (t.bg_normal.green() + t.bg_selected.green()) // 2,
                (t.bg_normal.blue() + t.bg_selected.blue()) // 2,
            )
            border_color = t.border_selected
            border_width = max(1.5, t.border_width_normal)
        elif is_hovered:
            bg_color = t.bg_hover
            border_color = t.border_hover
            border_width = t.border_width_normal
        else:
            bg_color = t.bg_normal
            border_color = t.border_normal
            border_width = t.border_width_normal

        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(rect), t.border_radius, t.border_radius)
        painter.fillPath(path, bg_color)

        pen = QtGui.QPen(border_color, border_width)
        painter.setPen(pen)
        painter.drawPath(path)

    @staticmethod
    def _draw_two_line_wrapped_text(
        painter: QtGui.QPainter,
        rect: QtCore.QRect,
        text: str,
        font: QtGui.QFont,
    ) -> None:
        fm = QtGui.QFontMetrics(font)
        max_width = max(16, rect.width())
        line_height = fm.lineSpacing()

        clean_text = text.replace("\u200b", "")

        if fm.horizontalAdvance(clean_text) <= max_width:
            painter.drawText(
                rect,
                int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
                clean_text,
            )
            return

        split_idx = 1
        for i in range(1, len(clean_text) + 1):
            if fm.horizontalAdvance(clean_text[:i]) > max_width:
                split_idx = max(1, i - 1)
                break
        else:
            split_idx = len(clean_text)

        line1 = clean_text[:split_idx]
        remainder = clean_text[split_idx:]
        line2 = fm.elidedText(remainder, Qt.TextElideMode.ElideMiddle, max_width)

        line1_rect = QtCore.QRect(rect.x(), rect.y(), rect.width(), line_height)
        line2_rect = QtCore.QRect(
            rect.x(), rect.y() + line_height, rect.width(), line_height
        )

        painter.drawText(
            line1_rect,
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
            line1,
        )
        painter.drawText(
            line2_rect,
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
            line2,
        )


class CardManager(QtCore.QObject):
    """Reusable controller managing grid layout, card size presets, Ctrl+Wheel smooth zoom,
    QSS theme syncing, and thumbnail formatting for any QListWidget / SortableListWidget.
    """

    sizePresetChanged = QtCore.Signal(CardSizePreset)
    dimensionsChanged = QtCore.Signal()

    # Master canvas resolutions for crisp high-DPI thumbnails
    WIDESCREEN_CANVAS: tuple[int, int] = (320, 180)  # 16:9
    SQUARE_CANVAS: tuple[int, int] = (180, 180)  # 1:1

    # Continuous Ctrl+Wheel zoom bounds & step sizes
    WIDESCREEN_MIN_WIDTH: int = 80
    WIDESCREEN_MAX_WIDTH: int = 320
    WIDESCREEN_WHEEL_STEP_PX: float = 12.0

    SQUARE_MIN_WIDTH: int = 48
    SQUARE_MAX_WIDTH: int = 220
    SQUARE_WHEEL_STEP_PX: float = 8.0

    def __init__(
        self,
        list_widget: QtWidgets.QListWidget,
        size_combobox: Optional[QtWidgets.QComboBox] = None,
        *,
        size_combo: Optional[QtWidgets.QComboBox] = None,
        layout_mode: CardLayoutMode = CardLayoutMode.WIDESCREEN_16_9,
        default_preset: CardSizePreset = CardSizePreset.MEDIUM,
        show_text: bool = True,
        enable_wheel_zoom: bool = True,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._list_widget = list_widget
        self._size_combobox = size_combobox if size_combobox is not None else size_combo
        self._layout_mode = layout_mode
        self._current_preset = default_preset
        self._custom_icon_width: Optional[int] = None
        self._wheel_width_f: Optional[float] = None
        self._show_text = show_text
        self._current_theme_name: str = ""

        self._presets = (
            WIDESCREEN_16_9_PRESETS
            if layout_mode == CardLayoutMode.WIDESCREEN_16_9
            else SQUARE_1_1_PRESETS
        )
        self._current_dims: CardDimensions = self._presets[default_preset]

        initial_tokens = CardThemeTokens.from_active_theme(
            self._list_widget.objectName(), self._current_theme_name
        )
        self._delegate = MediaCardDelegate(
            dimensions=self._current_dims,
            tokens=initial_tokens,
            show_text=show_text,
            parent=self._list_widget,
        )

        self._configure_list_widget()
        if self._size_combobox is not None:
            self._configure_combobox(self._size_combobox, default_preset)

        if enable_wheel_zoom:
            self._list_widget.installEventFilter(self)
            self._list_widget.viewport().installEventFilter(self)

        self.apply_size_preset(default_preset)

    def _configure_list_widget(self) -> None:
        lw = self._list_widget
        grouped = isinstance(lw, SortableListWidget) and lw.groupByFolder()
        lw.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        lw.setFlow(QtWidgets.QListView.Flow.LeftToRight)
        lw.setWrapping(True)
        lw.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        lw.setMovement(QtWidgets.QListView.Movement.Static)
        lw.setUniformItemSizes(not grouped)
        lw.setWordWrap(True)
        lw.setTextElideMode(Qt.TextElideMode.ElideRight)
        lw.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lw.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        lw.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lw.setLayoutMode(QtWidgets.QListView.LayoutMode.SinglePass)
        lw.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        lw.setItemDelegate(self._delegate)

    def _configure_combobox(
        self,
        combobox: QtWidgets.QComboBox,
        default_preset: CardSizePreset,
    ) -> None:
        combobox.blockSignals(True)
        combobox.clear()
        for preset in (
            CardSizePreset.SMALL,
            CardSizePreset.MEDIUM,
            CardSizePreset.LARGE,
        ):
            combobox.addItem(preset.value, preset)
        idx = combobox.findText(default_preset.value)
        if idx >= 0:
            combobox.setCurrentIndex(idx)
        combobox.blockSignals(False)
        combobox.currentTextChanged.connect(self.set_size_by_label)
        combobox.activated.connect(self._on_combobox_activated)

    @QtCore.Slot(int)
    def _on_combobox_activated(self, index: int) -> None:
        if self._size_combobox is None or index < 0:
            return
        # `currentTextChanged` already applies preset changes when selecting a
        # different entry. `activated` only needs to reset custom wheel zoom
        # when re-selecting the currently displayed preset.
        if self._custom_icon_width is None:
            return
        preset = self._size_combobox.itemData(index)
        if isinstance(preset, CardSizePreset):
            self.apply_size_preset(preset)
        else:
            self.set_size_by_label(self._size_combobox.itemText(index))

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            event.type() == QtCore.QEvent.Type.Wheel
            and isinstance(event, QtGui.QWheelEvent)
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta:
                current_w = self._current_dims.icon_width
                if (
                    self._wheel_width_f is None
                    or round(self._wheel_width_f) != current_w
                ):
                    self._wheel_width_f = float(current_w)
                if self._layout_mode == CardLayoutMode.WIDESCREEN_16_9:
                    min_w, max_w, step = (
                        self.WIDESCREEN_MIN_WIDTH,
                        self.WIDESCREEN_MAX_WIDTH,
                        self.WIDESCREEN_WHEEL_STEP_PX,
                    )
                else:
                    min_w, max_w, step = (
                        self.SQUARE_MIN_WIDTH,
                        self.SQUARE_MAX_WIDTH,
                        self.SQUARE_WHEEL_STEP_PX,
                    )
                self._wheel_width_f = min(
                    float(max_w),
                    max(float(min_w), self._wheel_width_f + (delta / 120.0) * step),
                )
                new_w = int(round(self._wheel_width_f))
                if new_w != current_w:
                    self.apply_custom_width(new_w)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    @QtCore.Slot(str)
    def refresh_theme(self, theme_name: str = "") -> None:
        if theme_name:
            self._current_theme_name = theme_name
        try:
            list_name = self._list_widget.objectName()
        except RuntimeError:
            return
        tokens = CardThemeTokens.from_active_theme(list_name, self._current_theme_name)
        self._delegate.set_theme_tokens(tokens)
        try:
            self._list_widget.style().unpolish(self._list_widget)
            self._list_widget.style().polish(self._list_widget)
            self._list_widget.viewport().update()
        except RuntimeError:
            pass

    @property
    def current_preset(self) -> CardSizePreset:
        return self._current_preset

    @property
    def preset(self) -> CardSizePreset:
        return self._current_preset

    @property
    def custom_icon_width(self) -> Optional[int]:
        return self._custom_icon_width

    @property
    def custom_width(self) -> Optional[int]:
        return self._custom_icon_width

    @property
    def current_dimensions(self) -> CardDimensions:
        return self._current_dims

    @property
    def thumb_size(self) -> QtCore.QSize:
        return self._current_dims.icon_qsize

    @property
    def padding(self) -> int:
        return self._current_dims.padding_top

    @property
    def card_size(self) -> QtCore.QSize:
        if self._show_text:
            return self._current_dims.grid_qsize
        width = self._current_dims.icon_width + (self._current_dims.padding_x * 2)
        height = self._current_dims.icon_height + (self._current_dims.padding_top * 2)
        return QtCore.QSize(width, height)

    @property
    def layout_mode(self) -> CardLayoutMode:
        return self._layout_mode

    @QtCore.Slot(str)
    def set_size_by_label(self, label: str) -> None:
        try:
            preset = CardSizePreset(label)
        except ValueError:
            preset = CardSizePreset.MEDIUM
        self.apply_size_preset(preset)

    def apply_preset_by_name(self, label: str) -> None:
        self.set_size_by_label(label)

    def _apply_dimensions(self, dims: CardDimensions) -> None:
        self._current_dims = dims
        self._delegate.set_dimensions(dims)
        lw = self._list_widget
        try:
            list_name = lw.objectName()
        except RuntimeError:
            return
        self._delegate.set_theme_tokens(
            CardThemeTokens.from_active_theme(list_name, self._current_theme_name)
        )

        try:
            grouped = isinstance(lw, SortableListWidget) and lw.groupByFolder()
            lw.setSpacing(dims.spacing)
            lw.setIconSize(dims.icon_qsize)

            if grouped:
                lw.setUniformItemSizes(False)
                lw.setGridSize(QtCore.QSize())
            else:
                lw.setUniformItemSizes(True)
                if self._show_text:
                    lw.setGridSize(dims.grid_qsize)
                else:
                    width = dims.icon_width + (dims.padding_x * 2)
                    height = dims.icon_height + (dims.padding_top * 2)
                    lw.setGridSize(QtCore.QSize(width, height))

            lw.scheduleDelayedItemsLayout()
            lw.viewport().update()
        except RuntimeError:
            return
        self.dimensionsChanged.emit()

    def apply_size_preset(self, preset: CardSizePreset) -> None:
        self._current_preset = preset
        self._custom_icon_width = None
        dims = self._presets[preset]
        self._wheel_width_f = float(dims.icon_width)

        if self._size_combobox is not None:
            idx = self._size_combobox.findText(preset.value)
            if idx >= 0 and self._size_combobox.currentIndex() != idx:
                self._size_combobox.blockSignals(True)
                self._size_combobox.setCurrentIndex(idx)
                self._size_combobox.blockSignals(False)

        self._apply_dimensions(dims)
        self.sizePresetChanged.emit(preset)

    def apply_custom_width(self, width_px: int) -> None:
        """Apply continuous Ctrl+Wheel zoom width while preserving aspect ratio."""
        if self._layout_mode == CardLayoutMode.WIDESCREEN_16_9:
            w = max(
                self.WIDESCREEN_MIN_WIDTH, min(self.WIDESCREEN_MAX_WIDTH, int(width_px))
            )
            h = max(45, int(round(w * 9.0 / 16.0)))
            dims = CardDimensions(
                label="Custom",
                icon_width=w,
                icon_height=h,
                padding_x=8 if w < 200 else 10,
                padding_top=6 if w < 200 else 8,
                text_height=36 if self._show_text else 0,
                spacing=4 if w < 140 else (6 if w < 200 else 8),
            )
        else:
            w = max(self.SQUARE_MIN_WIDTH, min(self.SQUARE_MAX_WIDTH, int(width_px)))
            dims = CardDimensions(
                label="Custom",
                icon_width=w,
                icon_height=w,
                padding_x=6 if w < 80 else 8,
                padding_top=6 if w < 80 else 8,
                text_height=36 if self._show_text else 0,
                spacing=4 if w < 80 else 6,
            )

        self._custom_icon_width = w
        self._wheel_width_f = float(w)

        # Keep combobox synced to nearest preset (without re-triggering apply_size_preset)
        nearest_preset = min(
            self._presets.keys(),
            key=lambda p: abs(self._presets[p].icon_width - w),
        )
        self._current_preset = nearest_preset
        if self._size_combobox is not None:
            idx = self._size_combobox.findText(nearest_preset.value)
            if idx >= 0 and self._size_combobox.currentIndex() != idx:
                self._size_combobox.blockSignals(True)
                self._size_combobox.setCurrentIndex(idx)
                self._size_combobox.blockSignals(False)

        self._apply_dimensions(dims)

    @classmethod
    def create_card_pixmap(
        cls,
        raw_pixmap: QtGui.QPixmap,
        layout_mode: CardLayoutMode = CardLayoutMode.WIDESCREEN_16_9,
        crop_to_fill: bool = False,
    ) -> QtGui.QPixmap:
        """Adapts any raw pixmap into a uniform 16:9 or 1:1 master card pixmap."""
        if raw_pixmap.isNull():
            return QtGui.QPixmap()

        canvas_w, canvas_h = (
            cls.WIDESCREEN_CANVAS
            if layout_mode == CardLayoutMode.WIDESCREEN_16_9
            else cls.SQUARE_CANVAS
        )

        if crop_to_fill:
            scale = max(canvas_w / raw_pixmap.width(), canvas_h / raw_pixmap.height())
            scaled_w = max(1, int(round(raw_pixmap.width() * scale)))
            scaled_h = max(1, int(round(raw_pixmap.height() * scale)))

            scaled = raw_pixmap.scaled(
                scaled_w,
                scaled_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

            crop_x = max(0, (scaled.width() - canvas_w) // 2)
            crop_y = max(0, (scaled.height() - canvas_h) // 2)
            return scaled.copy(crop_x, crop_y, canvas_w, canvas_h)
        else:
            canvas = QtGui.QPixmap(canvas_w, canvas_h)
            canvas.fill(Qt.GlobalColor.transparent)

            scaled = raw_pixmap.scaled(
                canvas_w,
                canvas_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

            painter = QtGui.QPainter(canvas)
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            x = (canvas_w - scaled.width()) // 2
            y = (canvas_h - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
            painter.end()
            return canvas

    @classmethod
    def _compress_card_pixmap(
        cls,
        raw_pixmap: QtGui.QPixmap,
        layout_mode: CardLayoutMode = CardLayoutMode.WIDESCREEN_16_9,
        crop_to_fill: bool = False,
    ) -> bytes:
        """Compresses a card thumbnail into compact JPEG/PNG bytes to cap RAM at scale."""
        if raw_pixmap.isNull():
            return b""

        canvas_w, canvas_h = (
            cls.WIDESCREEN_CANVAS
            if layout_mode == CardLayoutMode.WIDESCREEN_16_9
            else cls.SQUARE_CANVAS
        )
        if crop_to_fill:
            target = cls.create_card_pixmap(
                raw_pixmap, layout_mode=layout_mode, crop_to_fill=True
            )
        else:
            # MediaCardDelegate centers the aspect-preserved thumbnail inside icon_rect,
            # so avoid transparent letterboxing when opaque (enables compact JPEG storage).
            if raw_pixmap.width() > canvas_w or raw_pixmap.height() > canvas_h:
                target = raw_pixmap.scaled(
                    canvas_w,
                    canvas_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            else:
                target = raw_pixmap

        qba = QtCore.QByteArray()
        buf = QtCore.QBuffer(qba)
        buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        fmt = "PNG" if target.hasAlphaChannel() else "JPG"
        quality = -1 if fmt == "PNG" else 88
        ok = target.save(buf, fmt, quality)
        buf.close()
        return bytes(qba) if ok and not qba.isEmpty() else b""

    @classmethod
    def prepare_list_item(
        cls,
        item: QtWidgets.QListWidgetItem,
        raw_pixmap: QtGui.QPixmap,
        display_name: Optional[str] = None,
        file_path: Optional[str | Path] = None,
        layout_mode: CardLayoutMode = CardLayoutMode.WIDESCREEN_16_9,
        crop_to_fill: bool = False,
    ) -> None:
        """Attach compressed card thumbnail bytes, clean filename, and tooltip to an item."""
        compressed = cls._compress_card_pixmap(
            raw_pixmap=raw_pixmap,
            layout_mode=layout_mode,
            crop_to_fill=crop_to_fill,
        )
        if compressed:
            item.setData(RAW_THUMBNAIL_PIXMAP_ROLE, compressed)
            item.setData(RAW_THUMBNAIL_KEY_ROLE, next(_THUMBNAIL_KEY_COUNTER))
        else:
            card_pixmap = cls.create_card_pixmap(
                raw_pixmap=raw_pixmap,
                layout_mode=layout_mode,
                crop_to_fill=crop_to_fill,
            )
            item.setData(RAW_THUMBNAIL_PIXMAP_ROLE, card_pixmap)
            item.setData(RAW_THUMBNAIL_KEY_ROLE, None)

        if display_name is None and file_path is not None:
            display_name = Path(file_path).name

        if display_name is not None:
            item.setText(display_name)
            if not item.toolTip():
                item.setToolTip(str(file_path) if file_path else display_name)
