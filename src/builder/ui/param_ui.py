"""typed Properties controls reflected from params dataclasses"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import IntEnum
from typing import Any, get_type_hints

from pyray import (
    Font,
    Rectangle,
    Vector2,
    draw_rectangle_lines_ex,
    draw_rectangle_rec,
    draw_text_ex,
)

from builder.generators.param_types import (
    BoolParam,
    EnumParam,
    Float3Param,
    FloatParam,
    Int3Param,
    IntParam,
    NameParam,
    clamp_range,
)
from builder.scene.scene_types import Node
from builder.ui.text_field import TextEdit, draw_text_field
from builder.ui.theme import (
    ui_button_gap,
    ui_button_height,
    ui_color_border,
    ui_color_panel,
    ui_color_text,
    ui_font_size,
    ui_pad,
    ui_stepper_width,
)
from builder.ui.ui_state import UiState
from builder.ui.widgets import (
    Button,
    draw_button,
    draw_checkbox_with_label,
    draw_radio_option,
)

# stable focus panel id for Properties tabs (generator + heightfield)
properties_panel: str = "properties"
group_header_height: float = float(ui_button_height)


@dataclass(frozen=True)
class BoolControl:
    name: str


@dataclass(frozen=True)
class IntControl:
    name: str


@dataclass(frozen=True)
class FloatControl:
    name: str


@dataclass(frozen=True)
class EnumControl:
    name: str


@dataclass(frozen=True)
class NameControl:
    name: str


@dataclass(frozen=True)
class Float3ComponentControl:
    name: str
    component: str


@dataclass(frozen=True)
class Int3ComponentControl:
    name: str
    component: str


type ParamControl = (
    BoolControl
    | IntControl
    | FloatControl
    | EnumControl
    | NameControl
    | Float3ComponentControl
    | Int3ComponentControl
)


def field_label(name: str) -> str:
    """turn a snake_case field name into a short ui label"""
    return " ".join(part.capitalize() for part in name.split("_") if part != "")


def control_key(control: ParamControl) -> str:
    """stable focus id for one Properties control"""
    match control:
        case Float3ComponentControl(name=name, component=component) | Int3ComponentControl(
            name=name, component=component
        ):
            return f"{name}.{component}"
        case BoolControl(name=name) | IntControl(name=name) | FloatControl(
            name=name
        ) | EnumControl(name=name) | NameControl(name=name):
            return name


def controls_from_params_type(params_type: type) -> tuple[ParamControl, ...]:
    """reflect a params dataclass into typed Properties controls"""
    hints: dict[str, Any] = get_type_hints(params_type)
    out: list[ParamControl] = []
    for field in fields(params_type):
        annotation: Any = hints[field.name]
        match annotation:
            case _ if annotation is Float3Param:
                component: str
                for component in ("x", "y", "z"):
                    out.append(Float3ComponentControl(field.name, component))
            case _ if annotation is Int3Param:
                for component in ("x", "y", "z"):
                    out.append(Int3ComponentControl(field.name, component))
            case _ if annotation is BoolParam:
                out.append(BoolControl(field.name))
            case _ if annotation is EnumParam:
                out.append(EnumControl(field.name))
            case _ if annotation is NameParam:
                out.append(NameControl(field.name))
            case _ if annotation is IntParam:
                out.append(IntControl(field.name))
            case _ if annotation is FloatParam:
                out.append(FloatControl(field.name))
    return tuple(out)


def control_by_key(
    controls: tuple[ParamControl, ...], key: str
) -> ParamControl:
    """return the control whose focus key matches"""
    control: ParamControl
    for control in controls:
        if control_key(control) == key:
            return control
    raise KeyError(f"unknown Properties control {key!r}")


def vec3_component_label(param: Float3Param | Int3Param, component: str) -> str:
    """component label from a vec3 wrapper"""
    match component:
        case "x":
            return param.label_x
        case "y":
            return param.label_y
        case "z":
            return param.label_z
        case _:
            raise KeyError(component)


def control_label(params: Any, control: ParamControl) -> str:
    """label for a control from its param wrapper"""
    match control:
        case BoolControl(name=name):
            param: BoolParam = getattr(params, name)
            return param.label or field_label(name)
        case IntControl(name=name):
            int_param: IntParam = getattr(params, name)
            return int_param.label or field_label(name)
        case FloatControl(name=name):
            float_param: FloatParam = getattr(params, name)
            return float_param.label or field_label(name)
        case EnumControl(name=name):
            enum_param: EnumParam = getattr(params, name)
            return enum_param.label or field_label(name)
        case NameControl(name=name):
            name_param: NameParam = getattr(params, name)
            return name_param.label or field_label(name)
        case Float3ComponentControl(name=name, component=component):
            float3: Float3Param = getattr(params, name)
            base: str = float3.label or field_label(name)
            return f"{base} {vec3_component_label(float3, component)}"
        case Int3ComponentControl(name=name, component=component):
            int3: Int3Param = getattr(params, name)
            int_base: str = int3.label or field_label(name)
            return f"{int_base} {vec3_component_label(int3, component)}"


def control_step(params: Any, control: ParamControl) -> float:
    """step size for a numeric control"""
    match control:
        case IntControl(name=name):
            return float(getattr(params, name).step)
        case FloatControl(name=name):
            return float(getattr(params, name).step)
        case Float3ComponentControl(name=name) | Int3ComponentControl(name=name):
            return float(getattr(params, name).step)
        case _:
            return 1.0


def read_control(params: Any, control: ParamControl) -> Any:
    """read the live value for one control from params"""
    match control:
        case BoolControl(name=name):
            return bool(getattr(params, name).value)
        case IntControl(name=name):
            return int(getattr(params, name).value)
        case FloatControl(name=name):
            return float(getattr(params, name).value)
        case EnumControl(name=name):
            return getattr(params, name).value
        case NameControl(name=name):
            return str(getattr(params, name).value)
        case Float3ComponentControl(name=name, component=component):
            return float(getattr(getattr(params, name), component))
        case Int3ComponentControl(name=name, component=component):
            return int(getattr(getattr(params, name), component))


def write_control(params: Any, control: ParamControl, value: Any) -> Any:
    """return params with one control written"""
    match control:
        case BoolControl(name=name):
            current_bool: BoolParam = getattr(params, name)
            return replace(
                params, **{name: replace(current_bool, value=bool(value))}
            )
        case IntControl(name=name):
            current_int: IntParam = getattr(params, name)
            return replace(
                params,
                **{
                    name: replace(
                        current_int,
                        value=clamp_range(
                            int(round(float(value))),
                            current_int.minimum,
                            current_int.maximum,
                        ),
                    )
                },
            )
        case FloatControl(name=name):
            current_float: FloatParam = getattr(params, name)
            return replace(
                params,
                **{
                    name: replace(
                        current_float,
                        value=clamp_range(
                            float(value),
                            current_float.minimum,
                            current_float.maximum,
                        ),
                    )
                },
            )
        case EnumControl(name=name):
            current_enum: EnumParam = getattr(params, name)
            enum_type: type[IntEnum] = type(current_enum.value)
            return replace(
                params,
                **{name: replace(current_enum, value=enum_type(int(value)))},
            )
        case NameControl(name=name):
            current_name: NameParam = getattr(params, name)
            return replace(
                params, **{name: replace(current_name, value=str(value))}
            )
        case Float3ComponentControl(name=name, component=component):
            current_float3: Float3Param = getattr(params, name)
            clamped_f: float = clamp_range(
                float(value), current_float3.minimum, current_float3.maximum
            )
            updated_f: Float3Param = replace(
                current_float3, **{component: clamped_f}
            )
            return replace(params, **{name: updated_f})
        case Int3ComponentControl(name=name, component=component):
            current_int3: Int3Param = getattr(params, name)
            clamped_i: int = clamp_range(
                int(round(float(value))),
                current_int3.minimum,
                current_int3.maximum,
            )
            updated_i: Int3Param = replace(
                current_int3, **{component: clamped_i}
            )
            return replace(params, **{name: updated_i})


def format_control(control: ParamControl, value: Any) -> str:
    """format a control value for the Properties text field"""
    match control:
        case BoolControl():
            return "on" if value else "off"
        case IntControl() | Int3ComponentControl():
            return str(int(value))
        case FloatControl() | Float3ComponentControl():
            return f"{float(value):.4g}"
        case EnumControl():
            member: IntEnum = value
            return member.name.capitalize()
        case NameControl():
            name_value: str = str(value)
            if name_value == "":
                return "—"
            return name_value


def parse_control(control: ParamControl, text: str) -> Any | None:
    """parse typed Properties text into a control value, or None if invalid"""
    stripped: str = text.strip()
    if stripped == "":
        return None
    match control:
        case BoolControl() | EnumControl() | NameControl():
            return None
        case IntControl() | Int3ComponentControl():
            try:
                return int(stripped)
            except ValueError:
                return None
        case FloatControl() | Float3ComponentControl():
            try:
                return float(stripped)
            except ValueError:
                return None


def enum_members(params: Any, control: EnumControl) -> tuple[IntEnum, ...]:
    """allowed enum members for an enum control"""
    param: EnumParam = getattr(params, control.name)
    return param.members()


@dataclass(frozen=True)
class ParamRowRects:
    """hit targets for one reflected param row"""

    key: str
    label: Rectangle
    minus: Rectangle
    value: Rectangle
    plus: Rectangle
    option_rects: tuple[Rectangle, ...] = ()


def layout_control_row(
    control: ParamControl,
    params: Any,
    x: float,
    y: float,
    inner_w: float,
) -> tuple[ParamRowRects, float]:
    """place one param row and return it with the y below it"""
    empty: Rectangle = Rectangle(0.0, 0.0, 0.0, 0.0)
    row_key: str = control_key(control)
    match control:
        case BoolControl():
            hit: Rectangle = Rectangle(x, y, inner_w, float(ui_button_height))
            row: ParamRowRects = ParamRowRects(
                key=row_key,
                label=hit,
                minus=empty,
                value=hit,
                plus=empty,
            )
            return row, y + float(ui_button_height) + ui_pad
        case EnumControl() as enum_control:
            options: tuple[IntEnum, ...] = enum_members(params, enum_control)
            enum_label: Rectangle = Rectangle(x, y, inner_w, float(ui_font_size))
            controls_y: float = y + float(ui_font_size) + 4.0
            option_count: int = max(1, len(options))
            option_w: float = (
                inner_w - ui_button_gap * (option_count - 1)
            ) / option_count
            option_rects: tuple[Rectangle, ...] = tuple(
                Rectangle(
                    x + (option_w + ui_button_gap) * index,
                    controls_y,
                    option_w,
                    float(ui_button_height),
                )
                for index in range(len(options))
            )
            row = ParamRowRects(
                key=row_key,
                label=enum_label,
                minus=empty,
                value=empty,
                plus=empty,
                option_rects=option_rects,
            )
            return row, controls_y + float(ui_button_height) + ui_pad
        case (
            IntControl()
            | FloatControl()
            | NameControl()
            | Float3ComponentControl()
            | Int3ComponentControl()
        ):
            label: Rectangle = Rectangle(x, y, inner_w, float(ui_font_size))
            controls_y = y + float(ui_font_size) + 4.0
            minus: Rectangle = Rectangle(
                x, controls_y, float(ui_stepper_width), float(ui_button_height)
            )
            plus: Rectangle = Rectangle(
                x + inner_w - float(ui_stepper_width),
                controls_y,
                float(ui_stepper_width),
                float(ui_button_height),
            )
            value: Rectangle = Rectangle(
                minus.x + minus.width + ui_button_gap,
                controls_y,
                plus.x - (minus.x + minus.width + ui_button_gap * 2),
                float(ui_button_height),
            )
            row = ParamRowRects(
                key=row_key,
                label=label,
                minus=minus,
                value=value,
                plus=plus,
            )
            return row, controls_y + float(ui_button_height) + ui_pad


@dataclass(frozen=True)
class GroupHeaderRect:
    """collapse toggle for a contiguous run of grouped params"""

    title: str
    rect: Rectangle
    expanded: bool


@dataclass(frozen=True)
class ParamLayout:
    """laid-out params: group headers, visible rows, and content bottom edge"""

    headers: tuple[GroupHeaderRect, ...]
    rows: tuple[ParamRowRects, ...]
    bottom: float


def layout_params(
    area: Rectangle, controls: tuple[ParamControl, ...], params: Any
) -> ParamLayout:
    """place Properties rows for reflected params controls"""
    rows: list[ParamRowRects] = []
    y: float = area.y + ui_pad + float(ui_font_size) + ui_pad
    x: float = area.x + ui_pad
    inner_w: float = area.width - ui_pad * 2
    control: ParamControl
    for control in controls:
        row: ParamRowRects
        row, y = layout_control_row(control, params, x, y, inner_w)
        rows.append(row)
    return ParamLayout((), tuple(rows), y)


def toggle_properties_group(ui: UiState, title: str) -> None:
    """expand or collapse a Properties param group"""
    if title in ui.properties_collapsed:
        ui.properties_collapsed.discard(title)
    else:
        ui.properties_collapsed.add(title)


def append_group_header(
    buttons: list[Button],
    ui: UiState,
    area: Rectangle,
    y: float,
    title: str,
) -> tuple[Rectangle, float, bool]:
    """append a collapse header button; return (rect, next_y, expanded)"""
    x: float = area.x + ui_pad
    inner_w: float = area.width - ui_pad * 2
    rect: Rectangle = Rectangle(x, y, inner_w, group_header_height)
    expanded: bool = title not in ui.properties_collapsed

    def on_toggle(name: str = title) -> None:
        ui.clear_focus()
        toggle_properties_group(ui, name)

    caret: str = "v" if expanded else ">"
    buttons.append(
        Button(
            label=f"{caret}  {title}",
            on_click=on_toggle,
            rect=rect,
            align_left=True,
        )
    )
    return rect, y + group_header_height + ui_button_gap, expanded


def sync_properties_focus(ui: UiState, group: Node | None) -> None:
    """clear Properties draft/focus when the inspected group changes"""
    if (
        ui.heightfield_size_draft is not None
        and (group is None or ui.heightfield_size_draft.group_id != group.id)
    ):
        ui.heightfield_size_draft = None
    if ui.focus is None or ui.focus.panel != properties_panel:
        return
    if group is None or ui.focus.owner != group.id:
        ui.clear_focus()


def draw_properties_panel(
    font: Font,
    area: Rectangle,
    ui: UiState,
    *,
    title: str,
    group_id: str,
    params: Any,
    controls: tuple[ParamControl, ...],
    buttons: list[Button],
    rows: list[ParamRowRects],
) -> None:
    """draw Properties panel chrome, param rows, and buttons"""
    draw_rectangle_rec(area, ui_color_panel)
    draw_rectangle_lines_ex(
        Rectangle(area.x, area.y, 1, area.height),
        1,
        ui_color_border,
    )
    draw_text_ex(
        font,
        title,
        Vector2(area.x + ui_pad, area.y + ui_pad),
        float(ui_font_size),
        0,
        ui_color_text,
    )
    row: ParamRowRects
    for row in rows:
        control: ParamControl = control_by_key(controls, row.key)
        value: Any = read_control(params, control)
        match control:
            case BoolControl():
                draw_checkbox_with_label(
                    font,
                    row.value,
                    control_label(params, control),
                    checked=bool(value),
                )
            case EnumControl() as enum_control:
                draw_text_ex(
                    font,
                    control_label(params, control),
                    Vector2(row.label.x, row.label.y),
                    float(ui_font_size),
                    0,
                    ui_color_text,
                )
                options: tuple[IntEnum, ...] = enum_members(params, enum_control)
                option_index: int
                option_rect: Rectangle
                for option_index, option_rect in enumerate(row.option_rects):
                    member: IntEnum = options[option_index]
                    draw_radio_option(
                        font,
                        option_rect,
                        member.name.capitalize(),
                        selected=int(value) == int(member),
                    )
            case (
                IntControl()
                | FloatControl()
                | Float3ComponentControl()
                | Int3ComponentControl()
            ):
                draw_text_ex(
                    font,
                    control_label(params, control),
                    Vector2(row.label.x, row.label.y),
                    float(ui_font_size),
                    0,
                    ui_color_text,
                )
                edit: TextEdit | None = ui.focused_edit(
                    properties_panel, row.key, group_id
                )
                if edit is not None:
                    draw_text_field(
                        font,
                        row.value,
                        edit.text,
                        focused=True,
                        caret=edit.caret,
                        mark=edit.mark,
                    )
                else:
                    draw_text_field(
                        font,
                        row.value,
                        format_control(control, value),
                        focused=False,
                        center_unfocused=True,
                    )
    button: Button
    for button in buttons:
        draw_button(button, font)
