"""heightfield Properties panel"""

from __future__ import annotations

from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from typing import Any

from pyray import (
    Font,
    MouseButton,
    Rectangle,
    Vector2,
    get_mouse_position,
    is_mouse_button_pressed,
)

from builder.commands.command_context import CommandContext
from builder.commands.edit import (
    SetHeightfieldRecipe,
    cmd_set_heightfield,
    heightfield_with_albedo,
    heightfield_with_base,
    heightfield_with_edit_layers,
)
from builder.commands.registry import run_command
from builder.heightfield.heightfield_types import HeightEditLayer, Heightfield
from builder.heightfield.heightmap_catalog import HeightmapCatalog, HeightmapId
from builder.scene.scene import Scene
from builder.scene.scene_types import Node
from builder.session_journal import log_exception
from builder.ui.file_browser import (
    FileBrowserPurpose,
    make_heightfield_albedo_browser,
    make_heightmap_browser,
    remembered_browser_directory,
)
from builder.ui.param_ui import (
    EnumControl,
    FloatControl,
    IntControl,
    ParamControl,
    ParamLayout,
    ParamRowRects,
    control_by_key,
    control_key,
    control_step,
    controls_from_params_type,
    draw_properties_panel,
    enum_members,
    format_control,
    layout_params,
    parse_control,
    properties_panel,
    read_control,
    write_control,
)
from builder.ui.text_field import (
    FieldId,
    TextAction,
    begin_edit,
    field_after,
    handle_text_keys,
)
from builder.ui.theme import ui_button_gap, ui_button_height, ui_pad, ui_stepper_width
from builder.ui.ui_state import HeightfieldSizeDraft, UiState
from builder.ui.widgets import Button, is_point_in_rect, update_buttons


def apply_heightfield_control_edit(
    context: CommandContext,
    group_id: str,
    heightfield: Heightfield,
    control: ParamControl,
    value: Any,
) -> None:
    """write one Properties control into the heightfield recipe and regenerate"""
    run_command(
        context,
        cmd_set_heightfield,
        SetHeightfieldRecipe(
            group_id, write_control(heightfield, control, value)
        ),
    )


def try_apply_heightfield_control_edit(
    context: CommandContext,
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
    control: ParamControl,
    value: Any,
) -> None:
    """apply a heightfield edit; surface layout errors in the status line"""
    try:
        apply_heightfield_control_edit(
            context, group_id, heightfield, control, value
        )
    except ValueError as exc:
        log_exception("heightfield edit failed", exc)
        ui.status = str(exc)

def is_heightfield_size_control(control: ParamControl) -> bool:
    """true for size_x / size_z (deferred until Apply size)"""
    match control:
        case FloatControl(name="size_x") | FloatControl(name="size_z"):
            return True
        case _:
            return False


def heightfield_with_size_draft(
    heightfield: Heightfield,
    draft: HeightfieldSizeDraft | None,
    group_id: str,
) -> Heightfield:
    """overlay staged size values for display and editing"""
    if draft is None or draft.group_id != group_id:
        return heightfield
    return replace(
        heightfield,
        size_x=replace(heightfield.size_x, value=draft.size_x),
        size_z=replace(heightfield.size_z, value=draft.size_z),
    )


def stage_heightfield_size(
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
    control: ParamControl,
    value: float,
) -> None:
    """stage a size_x/size_z edit without regenerating tiles"""
    current: Heightfield = heightfield_with_size_draft(
        heightfield, ui.heightfield_size_draft, group_id
    )
    size_x: float = current.size_x.value
    size_z: float = current.size_z.value
    match control:
        case FloatControl(name="size_x"):
            size_x = float(value)
        case FloatControl(name="size_z"):
            size_z = float(value)
        case _:
            raise ValueError("stage_heightfield_size requires size_x or size_z")
    ui.heightfield_size_draft = HeightfieldSizeDraft(
        group_id=group_id,
        size_x=size_x,
        size_z=size_z,
    )


def size_draft_is_dirty(
    heightfield: Heightfield, draft: HeightfieldSizeDraft
) -> bool:
    """true when staged sizes differ from the live recipe"""
    return (
        draft.size_x != heightfield.size_x.value
        or draft.size_z != heightfield.size_z.value
    )


def apply_heightfield_size_draft(
    context: CommandContext,
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
) -> None:
    """commit staged size_x/size_z and regenerate"""
    draft: HeightfieldSizeDraft | None = ui.heightfield_size_draft
    if draft is None or draft.group_id != group_id:
        return
    if not size_draft_is_dirty(heightfield, draft):
        ui.heightfield_size_draft = None
        return
    edited: Heightfield = replace(
        heightfield,
        size_x=replace(heightfield.size_x, value=draft.size_x),
        size_z=replace(heightfield.size_z, value=draft.size_z),
    )
    try:
        run_command(
            context,
            cmd_set_heightfield,
            SetHeightfieldRecipe(group_id, edited),
        )
    except ValueError as exc:
        log_exception("heightfield size apply failed", exc)
        ui.status = str(exc)
        return
    ui.heightfield_size_draft = None

def set_heightfield_edit_layers(
    context: CommandContext,
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
    edit_layers: tuple[HeightEditLayer, ...],
    *,
    restamp: bool = True,
) -> None:
    """replace heightfield edit layers; restamp false skips vector/road rebake"""
    try:
        run_command(
            context,
            cmd_set_heightfield,
            SetHeightfieldRecipe(
                group_id,
                heightfield_with_edit_layers(heightfield, edit_layers),
                restamp_vectors=restamp,
            ),
        )
    except ValueError as exc:
        log_exception("heightfield layer edit failed", exc)
        ui.status = str(exc)


def set_heightfield_base(
    context: CommandContext,
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
    base: HeightmapId | None,
) -> None:
    """replace heightfield base map and regenerate"""
    try:
        run_command(
            context,
            cmd_set_heightfield,
            SetHeightfieldRecipe(
                group_id, heightfield_with_base(heightfield, base)
            ),
        )
    except ValueError as exc:
        log_exception("heightfield base edit failed", exc)
        ui.status = str(exc)


def set_heightfield_albedo(
    context: CommandContext,
    ui: UiState,
    group_id: str,
    heightfield: Heightfield,
    albedo_path: str | None,
) -> None:
    """set or clear the heightfield albedo image path"""
    try:
        run_command(
            context,
            cmd_set_heightfield,
            SetHeightfieldRecipe(
                group_id,
                heightfield_with_albedo(heightfield, albedo_path),
                restamp_vectors=False,
            ),
        )
        ui.status = (
            "Cleared heightfield albedo"
            if albedo_path is None
            else f"Albedo: {Path(albedo_path).name}"
        )
    except ValueError as exc:
        log_exception("heightfield albedo edit failed", exc)
        ui.status = str(exc)


def update_heightfield_panel(
    context: CommandContext,
    catalog: HeightmapCatalog,
    ui: UiState,
    area: Rectangle,
    group: Node,
) -> tuple[list[Button], list[ParamRowRects]]:
    """panel for a heightfield group"""
    heightfield: Heightfield | None = group.heightfield
    if heightfield is None:
        return [], []
    scene: Scene = context.scene.nodes
    display_hf: Heightfield = heightfield_with_size_draft(
        heightfield, ui.heightfield_size_draft, group.id
    )
    controls: tuple[ParamControl, ...] = controls_from_params_type(Heightfield)
    layout: ParamLayout = layout_params(area, controls, display_hf)
    rows: list[ParamRowRects] = list(layout.rows)
    text_keys: list[str] = [
        row.key
        for row in rows
        if not isinstance(control_by_key(controls, row.key), EnumControl)
    ]

    def seed_focus_text(focus_key: str, hf: Heightfield) -> str:
        focus_control: ParamControl = control_by_key(controls, focus_key)
        return format_control(focus_control, read_control(hf, focus_control))

    if ui.focus is not None and ui.focus.panel == properties_panel:
        if ui.focus.owner != group.id:
            ui.clear_focus()
        elif ui.edit is not None:
            action: TextAction = handle_text_keys(ui.edit)
            match action:
                case TextAction.editing:
                    pass
                case TextAction.cancel:
                    ui.clear_focus()
                case TextAction.commit | TextAction.focus_next | TextAction.focus_prev:
                    control: ParamControl = control_by_key(controls, ui.focus.key)
                    parsed: Any | None = parse_control(control, ui.edit.text)
                    if parsed is not None:
                        if is_heightfield_size_control(control):
                            stage_heightfield_size(
                                ui, group.id, heightfield, control, float(parsed)
                            )
                        else:
                            try_apply_heightfield_control_edit(
                                context,
                                ui,
                                group.id,
                                heightfield,
                                control,
                                parsed,
                            )
                    refreshed: Node | None = scene.nodes.get(group.id)
                    if refreshed is not None and refreshed.heightfield is not None:
                        heightfield = refreshed.heightfield
                    display_hf = heightfield_with_size_draft(
                        heightfield, ui.heightfield_size_draft, group.id
                    )
                    next_key: str | None = None
                    if action is TextAction.focus_next:
                        next_key = field_after(text_keys, ui.focus.key, 1)
                    elif action is TextAction.focus_prev:
                        next_key = field_after(text_keys, ui.focus.key, -1)
                    if next_key is None:
                        ui.clear_focus()
                    else:
                        ui.focus = FieldId(
                            panel=properties_panel,
                            key=next_key,
                            owner=group.id,
                        )
                        ui.edit = begin_edit(seed_focus_text(next_key, display_hf))

    mouse: Vector2 = get_mouse_position()
    clicked: bool = is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT)
    buttons: list[Button] = []
    row: ParamRowRects
    for row in rows:
        control = control_by_key(controls, row.key)
        match control:
            case EnumControl() as enum_control:
                if clicked:
                    options: tuple[IntEnum, ...] = enum_members(
                        display_hf, enum_control
                    )
                    option_index: int
                    option_rect: Rectangle
                    for option_index, option_rect in enumerate(row.option_rects):
                        if is_point_in_rect(mouse.x, mouse.y, option_rect):
                            ui.clear_focus()
                            try_apply_heightfield_control_edit(
                                context,
                                ui,
                                group.id,
                                heightfield,
                                enum_control,
                                options[option_index],
                            )
                            break
            case IntControl() | FloatControl() as numeric:
                step: float = control_step(display_hf, numeric)

                def step_minus(
                    c: ParamControl = numeric,
                    s: float = step,
                    hf: Heightfield = heightfield,
                ) -> None:
                    ui.clear_focus()
                    staged: Heightfield = heightfield_with_size_draft(
                        hf, ui.heightfield_size_draft, group.id
                    )
                    current: Any = read_control(staged, c)
                    next_value: float = float(current) - s
                    if is_heightfield_size_control(c):
                        stage_heightfield_size(ui, group.id, hf, c, next_value)
                        return
                    try_apply_heightfield_control_edit(
                        context,
                        ui,
                        group.id,
                        hf,
                        c,
                        next_value,
                    )

                def step_plus(
                    c: ParamControl = numeric,
                    s: float = step,
                    hf: Heightfield = heightfield,
                ) -> None:
                    ui.clear_focus()
                    staged = heightfield_with_size_draft(
                        hf, ui.heightfield_size_draft, group.id
                    )
                    current = read_control(staged, c)
                    next_value = float(current) + s
                    if is_heightfield_size_control(c):
                        stage_heightfield_size(ui, group.id, hf, c, next_value)
                        return
                    try_apply_heightfield_control_edit(
                        context,
                        ui,
                        group.id,
                        hf,
                        c,
                        next_value,
                    )

                buttons.append(
                    Button(label="-", on_click=step_minus, rect=row.minus)
                )
                buttons.append(
                    Button(label="+", on_click=step_plus, rect=row.plus)
                )
                if clicked and is_point_in_rect(mouse.x, mouse.y, row.value):
                    ui.focus = FieldId(
                        panel=properties_panel,
                        key=control_key(control),
                        owner=group.id,
                    )
                    ui.edit = begin_edit(
                        format_control(control, read_control(display_hf, control))
                    )

    y: float = layout.bottom + ui_pad
    x: float = area.x + ui_pad
    inner_w: float = area.width - ui_pad * 2
    row_h: float = float(ui_button_height)
    step_w: float = float(ui_stepper_width)

    draft: HeightfieldSizeDraft | None = ui.heightfield_size_draft
    if (
        draft is not None
        and draft.group_id == group.id
        and size_draft_is_dirty(heightfield, draft)
    ):

        def apply_size(hf: Heightfield = heightfield) -> None:
            ui.clear_focus()
            apply_heightfield_size_draft(context, ui, group.id, hf)

        buttons.append(
            Button(
                label="Apply size",
                on_click=apply_size,
                rect=Rectangle(x, y, inner_w, row_h),
            )
        )
        y += row_h + ui_button_gap

    base_id: HeightmapId | None = heightfield.base
    base_label: str
    if base_id is None:
        base_label = "Base: (none)"
    elif base_id in catalog.entries:
        base_label = f"Base: {catalog.entries[base_id].label}"
    else:
        base_label = f"Base: {base_id.name}"

    def clear_base(hf: Heightfield = heightfield) -> None:
        ui.clear_focus()
        set_heightfield_base(context, ui, group.id, hf, None)

    buttons.append(
        Button(
            label=base_label,
            on_click=lambda: None,
            rect=Rectangle(x, y, inner_w - step_w - ui_button_gap, row_h),
        )
    )
    if base_id is not None:
        buttons.append(
            Button(
                label="x",
                on_click=clear_base,
                rect=Rectangle(x + inner_w - step_w, y, step_w, row_h),
            )
        )
    y += row_h + ui_button_gap

    def open_heightmap_browser() -> None:
        ui.clear_focus()
        ui.heightfield_layer_target = group.id
        ui.heightfield_layer_replace_index = None
        ui.file_browser = make_heightmap_browser(
            remembered_browser_directory(
                ui.browser_directories,
                FileBrowserPurpose.import_heightmap,
                None,
            )
        )
        ui.status = (
            "Set base heightmap…"
            if heightfield.base is None
            else "Add edit layer…"
        )

    buttons.append(
        Button(
            label=(
                "+ Base heightmap (.png/.asc)"
                if heightfield.base is None
                else "+ Edit layer (.png/.asc)"
            ),
            on_click=open_heightmap_browser,
            rect=Rectangle(x, y, inner_w, row_h),
        )
    )
    y += row_h + ui_button_gap

    albedo_label: str
    if heightfield.albedo_path is None:
        albedo_label = "Albedo: (none)"
    else:
        albedo_label = f"Albedo: {Path(heightfield.albedo_path).name}"

    def clear_albedo(hf: Heightfield = heightfield) -> None:
        ui.clear_focus()
        set_heightfield_albedo(context, ui, group.id, hf, None)

    def open_albedo_browser() -> None:
        ui.clear_focus()
        ui.heightfield_layer_target = group.id
        ui.file_browser = make_heightfield_albedo_browser(
            remembered_browser_directory(
                ui.browser_directories,
                FileBrowserPurpose.import_heightfield_albedo,
                None,
            )
        )
        ui.status = "Set heightfield albedo…"

    buttons.append(
        Button(
            label=albedo_label,
            on_click=open_albedo_browser,
            rect=Rectangle(
                x,
                y,
                inner_w - (step_w + ui_button_gap if heightfield.albedo_path else 0.0),
                row_h,
            ),
        )
    )
    if heightfield.albedo_path is not None:
        buttons.append(
            Button(
                label="x",
                on_click=clear_albedo,
                rect=Rectangle(x + inner_w - step_w, y, step_w, row_h),
            )
        )
    update_buttons(buttons, area)
    if clicked and is_point_in_rect(mouse.x, mouse.y, area):
        on_control: bool = any(
            is_point_in_rect(mouse.x, mouse.y, button.rect) for button in buttons
        )
        on_value: bool = any(
            is_point_in_rect(mouse.x, mouse.y, row.value) for row in rows
        )
        if not on_control and not on_value:
            ui.clear_focus()
    return buttons, rows

def draw_heightfield_panel(
    font: Font,
    area: Rectangle,
    ui: UiState,
    group: Node,
    buttons: list[Button],
    rows: list[ParamRowRects],
) -> None:
    """draw heightfield Properties"""
    if group.heightfield is None:
        return
    params: Heightfield = heightfield_with_size_draft(
        group.heightfield, ui.heightfield_size_draft, group.id
    )
    draw_properties_panel(
        font,
        area,
        ui,
        title="Heightfield",
        group_id=group.id,
        params=params,
        controls=controls_from_params_type(Heightfield),
        buttons=buttons,
        rows=rows,
    )
