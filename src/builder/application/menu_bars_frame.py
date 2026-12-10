"""top menu bar and snap/zoom/move/view/transform bars for one frame"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from pyray import Font

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import CommandEntry, CommandItem
from builder.commands.file import (
    cmd_about,
    cmd_open,
    cmd_quit,
    cmd_save,
    cmd_save_as,
)
from builder.commands.registry import bind_command_items
from builder.commands.shell import shell_commands
from builder.commands.view import (
    cmd_gizmo_rotate,
    cmd_gizmo_scale,
    cmd_gizmo_translate,
    cmd_toggle_gizmo_space,
)
from builder.ui.move_bar import (
    MoveBarRects,
    clear_move_focus,
    draw_move_bar,
    layout_move_bar,
    update_move_bar,
)
from builder.ui.snap_bar import (
    SnapBarRects,
    clear_snap_focus,
    draw_snap_bar,
    layout_snap_bar,
    update_snap_bar,
)
from builder.ui.theme import (
    ui_button_gap,
    ui_button_height,
    ui_button_min_width,
    ui_font_size,
    ui_pad,
)
from builder.ui.transform_bar import (
    TransformBarRects,
    clear_transform_focus,
    draw_transform_bar,
    layout_transform_bar,
    update_transform_bar,
)
from builder.ui.ui_state import UiState
from builder.ui.view_distance_bar import (
    ViewDistanceBarRects,
    clear_view_distance_focus,
    draw_view_distance_bar,
    layout_view_distance_bar,
    update_view_distance_bar,
)
from builder.ui.widgets import (
    Button,
    LayoutRects,
    draw_menu_bar,
    layout_buttons_horizontal,
    update_buttons,
)
from builder.ui.zoom_bar import (
    ZoomBarRects,
    clear_zoom_focus,
    draw_zoom_bar,
    layout_zoom_bar,
    update_zoom_bar,
)
from builder.view.gizmo_types import GizmoMode

menu_bar_commands: tuple[CommandItem, ...] = (
    CommandEntry(cmd_open, None),
    CommandEntry(cmd_save, None),
    CommandEntry(cmd_save_as, None),
    CommandEntry(cmd_quit, None),
    CommandEntry(cmd_about, None),
    *shell_commands,
    CommandEntry(cmd_gizmo_translate, GizmoMode.translate),
    CommandEntry(cmd_gizmo_rotate, GizmoMode.rotate),
    CommandEntry(cmd_gizmo_scale, GizmoMode.scale),
    CommandEntry(cmd_toggle_gizmo_space, None),
)


@dataclass
class MenuBarsDrawState:
    """menu and tool-bar geometry for drawing this frame"""

    menu_buttons: list[Button] = field(default_factory=list)
    snap_bar: SnapBarRects | None = None
    snap_buttons: list[Button] = field(default_factory=list)
    zoom_bar: ZoomBarRects | None = None
    zoom_buttons: list[Button] = field(default_factory=list)
    move_bar: MoveBarRects | None = None
    move_buttons: list[Button] = field(default_factory=list)
    view_bar: ViewDistanceBarRects | None = None
    view_buttons: list[Button] = field(default_factory=list)
    transform_bar: TransformBarRects | None = None


def update_menu_bars_frame(
    context: CommandContext,
    font: Font,
    layout: LayoutRects,
    *,
    modal_open: bool,
) -> MenuBarsDrawState:
    """layout and update the top menu cluster"""
    ui: UiState = cast(UiState, context.ui)
    menu_buttons: list[Button] = layout_buttons_horizontal(
        font,
        layout.menu,
        bind_command_items(context, menu_bar_commands),
        pad=float(ui_pad),
        gap=float(ui_button_gap),
        button_height=float(ui_button_height),
        min_width=float(ui_button_min_width),
        font_size=float(ui_font_size),
    )
    if not modal_open:
        update_buttons(menu_buttons, layout.menu)

    state: MenuBarsDrawState = MenuBarsDrawState(menu_buttons=menu_buttons)
    if modal_open:
        return state

    menu_right: float = float(ui_pad)
    if menu_buttons:
        last_menu: Button = menu_buttons[-1]
        menu_right = last_menu.rect.x + last_menu.rect.width + float(ui_button_gap)

    state.snap_bar = layout_snap_bar(font, layout.menu, menu_right)
    if state.snap_bar is None:
        clear_snap_focus(ui)
    else:
        state.snap_buttons = update_snap_bar(context.scene.gizmo, ui, state.snap_bar)
        menu_right = (
            state.snap_bar.area.x + state.snap_bar.area.width + float(ui_button_gap)
        )

    state.zoom_bar = layout_zoom_bar(font, layout.menu, menu_right)
    if state.zoom_bar is None:
        clear_zoom_focus(ui)
    else:
        state.zoom_buttons = update_zoom_bar(context.scene.orbit, ui, state.zoom_bar)
        menu_right = (
            state.zoom_bar.area.x + state.zoom_bar.area.width + float(ui_button_gap)
        )

    state.move_bar = layout_move_bar(font, layout.menu, menu_right)
    if state.move_bar is None:
        clear_move_focus(ui)
    else:
        state.move_buttons = update_move_bar(context.scene.orbit, ui, state.move_bar)
        menu_right = (
            state.move_bar.area.x + state.move_bar.area.width + float(ui_button_gap)
        )

    state.view_bar = layout_view_distance_bar(font, layout.menu, menu_right)
    if state.view_bar is None:
        clear_view_distance_focus(ui)
    else:
        state.view_buttons = update_view_distance_bar(
            context.scene.orbit, ui, state.view_bar
        )
        menu_right = (
            state.view_bar.area.x + state.view_bar.area.width + float(ui_button_gap)
        )

    state.transform_bar = layout_transform_bar(
        font,
        layout.menu,
        context.scene.nodes,
        context.scene.gizmo.mode,
        menu_right,
    )
    if state.transform_bar is None:
        clear_transform_focus(ui)
    else:
        update_transform_bar(
            context,
            context.scene.nodes,
            ui,
            context.scene.gizmo.mode,
            context.scene.gizmo.space,
            state.transform_bar,
        )
    return state


def draw_menu_bars_frame(
    context: CommandContext,
    font: Font,
    layout: LayoutRects,
    state: MenuBarsDrawState,
) -> None:
    """draw the top menu cluster"""
    ui: UiState = cast(UiState, context.ui)
    draw_menu_bar(font, layout.menu, state.menu_buttons)
    if state.snap_bar is not None:
        draw_snap_bar(
            font, context.scene.gizmo, ui, state.snap_bar, state.snap_buttons
        )
    if state.transform_bar is not None:
        draw_transform_bar(
            font,
            context.scene.nodes,
            ui,
            context.scene.gizmo.mode,
            context.scene.gizmo.space,
            state.transform_bar,
        )
    if state.zoom_bar is not None:
        draw_zoom_bar(
            font, context.scene.orbit, ui, state.zoom_bar, state.zoom_buttons
        )
    if state.move_bar is not None:
        draw_move_bar(
            font, context.scene.orbit, ui, state.move_bar, state.move_buttons
        )
    if state.view_bar is not None:
        draw_view_distance_bar(
            font, context.scene.orbit, ui, state.view_bar, state.view_buttons
        )
