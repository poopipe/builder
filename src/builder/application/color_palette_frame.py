"""color palette popup update and clear/pick dispatch for one frame"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from pyray import Rectangle, get_screen_height, get_screen_width

from builder.commands.command_context import CommandContext
from builder.ui.color_palette_popup import (
    ColorPaletteCancel,
    ColorPaletteClear,
    ColorPaletteFrameResult,
    ColorPaletteSwatch,
    update_color_palette_popup,
)
from builder.ui.outliner import set_node_color_index
from builder.ui.ui_state import UiState


@dataclass
class ColorPaletteDrawState:
    """geometry for drawing the color palette this frame"""

    swatches: list[ColorPaletteSwatch]
    window: Rectangle | None


def update_color_palette_frame(context: CommandContext) -> ColorPaletteDrawState:
    """run color palette input and dispatch clear/pick"""
    ui: UiState = cast(UiState, context.ui)
    swatches: list[ColorPaletteSwatch] = []
    window: Rectangle | None = None
    if ui.color_palette is None:
        return ColorPaletteDrawState(swatches, window)

    palette_result: ColorPaletteFrameResult
    palette_result, swatches, window = update_color_palette_popup(
        ui.color_palette,
        get_screen_width(),
        get_screen_height(),
    )
    match palette_result:
        case ColorPaletteCancel():
            ui.color_palette = None
        case ColorPaletteClear():
            owner_id: str = ui.color_palette.owner_id
            ui.color_palette = None
            set_node_color_index(context, context.scene.nodes, owner_id, None)
        case int() as chosen_index:
            owner_pick: str = ui.color_palette.owner_id
            ui.color_palette = None
            set_node_color_index(
                context, context.scene.nodes, owner_pick, chosen_index
            )
        case None:
            pass
    return ColorPaletteDrawState(swatches, window)
