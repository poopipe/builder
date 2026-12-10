"""dock tab resolve, widths, resize, and layout rects for one frame"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from pyray import get_screen_height, get_screen_width

from builder.commands.command_context import CommandContext
from builder.ui.dock import (
    DockPanel,
    RightDockContent,
    available_left_tabs,
    available_right_tabs,
    clamp_dock_width,
    resolve_active_tab,
    update_dock_resize,
    update_tab_bar,
)
from builder.ui.ui_state import UiState
from builder.ui.widgets import LayoutRects, compute_layout


@dataclass
class DockLayoutFrameState:
    """layout and active dock tabs for this frame"""

    layout: LayoutRects
    left_tabs: list[DockPanel]
    right_tabs: list[DockPanel]
    active_left: DockPanel | None
    active_right: DockPanel | None
    modal_open: bool


def update_dock_layout_frame(
    context: CommandContext,
    *,
    show_properties: bool,
    show_modifiers: bool,
) -> DockLayoutFrameState:
    """resolve dock tabs, apply resize, and compute layout rects"""
    ui: UiState = cast(UiState, context.ui)
    right_content: RightDockContent = RightDockContent(
        show_properties=show_properties,
        show_modifiers=show_modifiers,
    )
    left_tabs: list[DockPanel] = available_left_tabs(
        side_panel_open=ui.side_panel_open,
        outliner_open=ui.outliner_open,
    )
    right_tabs: list[DockPanel] = available_right_tabs(
        meshes_panel_open=ui.meshes_panel_open,
        height_layers_panel_open=ui.height_layers_panel_open,
        sculpt_panel_open=ui.sculpt_panel_open,
        content=right_content,
    )
    prefer_right: DockPanel | None = None
    if show_properties:
        prefer_right = DockPanel.properties
    elif show_modifiers:
        prefer_right = DockPanel.modifiers
    resolved_left: DockPanel | None = resolve_active_tab(
        ui.left_dock_tab, left_tabs
    )
    resolved_right: DockPanel | None = resolve_active_tab(
        ui.right_dock_tab, right_tabs, prefer_right
    )
    if resolved_left is not None:
        ui.left_dock_tab = resolved_left
    if resolved_right is not None:
        ui.right_dock_tab = resolved_right
    ui.left_dock_width = clamp_dock_width(ui.left_dock_width)
    ui.right_dock_width = clamp_dock_width(ui.right_dock_width)
    left_width: float = ui.left_dock_width if left_tabs else 0.0
    right_width: float = ui.right_dock_width if right_tabs else 0.0
    layout: LayoutRects = compute_layout(
        get_screen_width(),
        get_screen_height(),
        left_width=left_width,
        right_width=right_width,
    )

    modal_open: bool = (
        ui.file_browser is not None
        or ui.list_picker is not None
        or ui.color_palette is not None
    )
    if not modal_open:
        resized_left: float
        resized_right: float
        resized_left, resized_right = update_dock_resize(
            ui.dock_resize,
            left_dock=layout.left_dock,
            right_dock=layout.right_dock,
            left_width=ui.left_dock_width,
            right_width=ui.right_dock_width,
        )
        if left_tabs:
            ui.left_dock_width = resized_left
        if right_tabs:
            ui.right_dock_width = resized_right
        width_changed: bool = (
            abs(resized_left - left_width) > 0.01
            or abs(resized_right - right_width) > 0.01
        )
        if width_changed:
            left_width = ui.left_dock_width if left_tabs else 0.0
            right_width = ui.right_dock_width if right_tabs else 0.0
            layout = compute_layout(
                get_screen_width(),
                get_screen_height(),
                left_width=left_width,
                right_width=right_width,
            )
        selected_left: DockPanel | None = update_tab_bar(
            layout.left_dock, left_tabs, resolved_left
        )
        selected_right: DockPanel | None = update_tab_bar(
            layout.right_dock, right_tabs, resolved_right
        )
        if selected_left is not None:
            ui.left_dock_tab = selected_left
            resolved_left = selected_left
        if selected_right is not None:
            ui.right_dock_tab = selected_right
            resolved_right = selected_right

    return DockLayoutFrameState(
        layout=layout,
        left_tabs=left_tabs,
        right_tabs=right_tabs,
        active_left=resolved_left,
        active_right=resolved_right,
        modal_open=modal_open,
    )
