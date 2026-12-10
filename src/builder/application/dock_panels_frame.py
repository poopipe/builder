"""left/right dock panel update and draw for one frame"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from pyray import Font

from builder.commands.command_context import CommandContext
from builder.heightfield.regenerate import selected_or_ancestor_heightfield_group
from builder.scene.scene_types import Node
from builder.ui.dock import DockPanel, draw_tab_bar
from builder.ui.dock_handlers import (
    HANDLERS,
    DockPanelHandler,
    DockSelection,
    HeightLayersDraw,
)
from builder.ui.ui_state import UiState
from builder.ui.widgets import LayoutRects


@dataclass
class DockPanelsDrawState:
    """opaque left/right panel draw payloads for this frame"""

    left_panel: DockPanel | None = None
    right_panel: DockPanel | None = None
    left_draw: object | None = None
    right_draw: object | None = None
    heightfield_group: Node | None = None


def update_dock_panels_frame(
    context: CommandContext,
    layout: LayoutRects,
    *,
    modal_open: bool,
    active_left: DockPanel | None,
    active_right: DockPanel | None,
    group: Node | None,
    vector_shape: Node | None,
    vector_layer: Node | None,
    road_sections_layer: Node | None,
) -> DockPanelsDrawState:
    """update active left/right dock panel contents"""
    selection: DockSelection = DockSelection(
        group=group,
        vector_shape=vector_shape,
        vector_layer=vector_layer,
        road_sections_layer=road_sections_layer,
    )
    heightfield_group: Node | None = selected_or_ancestor_heightfield_group(
        context.scene.nodes
    )
    left_draw: object | None = None
    right_draw: object | None = None
    left_handler: DockPanelHandler | None = (
        HANDLERS.get(active_left) if active_left is not None else None
    )
    right_handler: DockPanelHandler | None = (
        HANDLERS.get(active_right) if active_right is not None else None
    )
    if left_handler is not None:
        left_draw = left_handler.update(
            context,
            layout.left_content,
            modal_open=modal_open,
            selection=selection,
            heightfield_group=heightfield_group,
        )
    if right_handler is not None:
        right_draw = right_handler.update(
            context,
            layout.right_content,
            modal_open=modal_open,
            selection=selection,
            heightfield_group=heightfield_group,
        )
        if isinstance(right_draw, HeightLayersDraw):
            heightfield_group = right_draw.heightfield_group
        else:
            heightfield_group = selected_or_ancestor_heightfield_group(
                context.scene.nodes
            )
    else:
        heightfield_group = selected_or_ancestor_heightfield_group(
            context.scene.nodes
        )
    return DockPanelsDrawState(
        left_panel=active_left,
        right_panel=active_right,
        left_draw=left_draw,
        right_draw=right_draw,
        heightfield_group=heightfield_group,
    )


def draw_dock_panels_frame(
    context: CommandContext,
    font: Font,
    layout: LayoutRects,
    *,
    left_tabs: list[DockPanel],
    right_tabs: list[DockPanel],
    active_left: DockPanel | None,
    active_right: DockPanel | None,
    state: DockPanelsDrawState,
) -> None:
    """draw dock tab bars and active panel contents"""
    ui: UiState = cast(UiState, context.ui)
    if left_tabs:
        draw_tab_bar(font, layout.left_dock, left_tabs, active_left)
    if right_tabs:
        draw_tab_bar(font, layout.right_dock, right_tabs, active_right)
    left_handler: DockPanelHandler | None = (
        HANDLERS.get(state.left_panel) if state.left_panel is not None else None
    )
    right_handler: DockPanelHandler | None = (
        HANDLERS.get(state.right_panel) if state.right_panel is not None else None
    )
    if left_handler is not None and state.left_draw is not None:
        left_handler.draw(
            context, font, layout.left_content, ui, state.left_draw
        )
    if right_handler is not None and state.right_draw is not None:
        right_handler.draw(
            context, font, layout.right_content, ui, state.right_draw
        )
