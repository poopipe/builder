"""list picker update and purpose dispatch for one frame"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from pyray import Rectangle, get_screen_height, get_screen_width

from builder.commands.command_context import CommandContext
from builder.ui.list_picker import (
    ListPickerCancel,
    ListPickerFrameResult,
    ListPickerPurpose,
    ListPickerRow,
    list_picker_new_item,
    update_list_picker,
)
from builder.ui.road_sections_panel import (
    apply_move_polylines_to_usage,
    apply_road_kit_choice,
    begin_move_usage_name,
)
from builder.ui.ui_state import UiState
from builder.ui.vector_shape_panel import apply_vector_brush_choice
from builder.ui.widgets import Button


@dataclass
class ListPickerDrawState:
    """geometry for drawing the list picker this frame"""

    rows: list[ListPickerRow]
    buttons: list[Button]
    window: Rectangle | None


def update_list_picker_frame(context: CommandContext) -> ListPickerDrawState:
    """run list picker input and dispatch confirmed choices"""
    ui: UiState = cast(UiState, context.ui)
    rows: list[ListPickerRow] = []
    buttons: list[Button] = []
    window: Rectangle | None = None
    if ui.list_picker is None:
        return ListPickerDrawState(rows, buttons, window)

    picker_result: ListPickerFrameResult
    picker_result, rows, buttons, window = update_list_picker(
        ui.list_picker,
        get_screen_width(),
        get_screen_height(),
    )
    match picker_result:
        case ListPickerCancel.cancelled:
            ui.list_picker = None
            ui.status = "Cancelled"
        case str() as chosen:
            purpose_picker: ListPickerPurpose = ui.list_picker.purpose
            target_id: str | None = ui.list_picker.target_id
            ui.list_picker = None
            match purpose_picker:
                case ListPickerPurpose.road_kit:
                    if target_id is None:
                        ui.status = "Kit target missing"
                    else:
                        apply_road_kit_choice(
                            context,
                            context.scene.nodes,
                            ui,
                            target_id,
                            chosen,
                        )
                case ListPickerPurpose.road_move_usage:
                    if target_id is None:
                        ui.status = "Move source missing"
                    elif chosen == list_picker_new_item:
                        begin_move_usage_name(ui, target_id)
                    else:
                        apply_move_polylines_to_usage(
                            context,
                            context.scene.nodes,
                            ui,
                            target_id,
                            chosen,
                        )
                case ListPickerPurpose.vector_brush:
                    if target_id is None:
                        ui.status = "Brush target missing"
                    else:
                        apply_vector_brush_choice(
                            context,
                            context.scene.nodes,
                            context.application.heightmap_catalog,
                            ui,
                            target_id,
                            chosen,
                            heightfield_gpu=context.scene.heightfield_gpu,
                        )
        case None:
            pass
    return ListPickerDrawState(rows, buttons, window)
