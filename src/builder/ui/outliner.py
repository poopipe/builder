"""scene outliner: a tree of group nodes with select, collapse, and rename"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from pyray import (
    Color,
    Font,
    MouseButton,
    Rectangle,
    Vector2,
    begin_scissor_mode,
    draw_rectangle_lines_ex,
    draw_rectangle_rec,
    draw_text_ex,
    end_scissor_mode,
    get_mouse_position,
    get_mouse_wheel_move,
    get_time,
    is_mouse_button_down,
    is_mouse_button_pressed,
    is_mouse_button_released,
    measure_text_ex,
)

from builder.commands.command_context import CommandContext
from builder.commands.edit import (
    MoveSiblingBeforeEdit,
    SetNodeRecipe,
    SetSelectionEdit,
    cmd_move_sibling_before,
    cmd_set_node,
    cmd_set_selection,
)
from builder.commands.registry import run_command
from builder.generators.registry import get_spec
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.vector.rasterize import (
    find_vector_layer_ancestor,
    regenerate_vector_layer_full,
)
from builder.heightfield.vector.registry import get_vector_shape_spec
from builder.meshes.mesh_catalog import MeshAsset, MeshCatalog
from builder.scene.order import move_sibling_before as order_move_sibling_before
from builder.scene.order import sibling_ids
from builder.scene.scene import Scene
from builder.scene.scene_types import Node, NodeRole
from builder.ui.color_palette import palette_color
from builder.ui.color_palette_popup import make_color_palette_popup
from builder.ui.text_field import (
    FieldId,
    TextAction,
    begin_edit,
    ctrl_held,
    draw_text_field,
    handle_text_keys,
)
from builder.ui.theme import (
    ui_button_gap,
    ui_button_height,
    ui_color_border,
    ui_color_button_hover,
    ui_color_input_focus,
    ui_color_panel,
    ui_color_selection,
    ui_color_text,
    ui_double_click_sec,
    ui_font_size,
    ui_pad,
)
from builder.ui.ui_state import UiState
from builder.ui.widgets import Button, draw_button, is_point_in_rect, update_buttons

outliner_panel: str = "outliner"
outliner_row_height: float = float(ui_font_size) + 6.0
outliner_indent: float = 14.0
outliner_caret_width: float = 16.0
outliner_swatch_size: float = 12.0
outliner_visibility_width: float = 16.0
outliner_chrome_gap: float = 4.0
outliner_drag_threshold: float = 4.0
_empty_swatch: Color = Color(55, 58, 64, 255)


@dataclass
class OutlinerRow:
    node_id: str
    depth: int
    name: str
    summary: str
    has_children: bool
    collapsed: bool
    rect: Rectangle
    color_rect: Rectangle
    visibility_rect: Rectangle
    caret_rect: Rectangle
    name_rect: Rectangle
    is_selected: bool
    is_parent_target: bool
    visible: bool
    color_index: int | None
    is_hovered: bool = False
    insert_before: bool = False
    insert_after: bool = False


def clear_outliner_drag(ui: UiState) -> None:
    """reset vector-shape drag-reorder session state"""
    ui.outliner_drag_id = None
    ui.outliner_drag_moved = False
    ui.outliner_drag_press_y = 0.0
    ui.outliner_drop_before_id = None
    ui.outliner_drop_valid = False


def vector_shape_reorderable(nodes: dict[str, Node], node: Node) -> bool:
    """true when node is a shape child of a vector layer"""
    if node.vector_shape is None:
        return False
    layer_id: str | None = find_vector_layer_ancestor(nodes, node.id)
    return layer_id is not None and node.parent_id == layer_id


def group_display_name(node: Node) -> str:
    """name shown in the outliner, derived from the generator when unnamed"""
    if node.name != "":
        return node.name
    if node.generator is not None:
        return get_spec(node.generator.kind).label
    if node.heightfield is not None:
        return "Heightfield"
    if node.vector_layer is not None:
        return "Vector"
    if node.vector_shape is not None:
        try:
            return get_vector_shape_spec(node.vector_shape.kind).label
        except KeyError:
            return node.vector_shape.kind
    if node.road_sections_layer is not None:
        return "Road Sections"
    if node.road_shp is not None:
        return "Shapefile"
    if node.road_usage_group is not None:
        return node.road_usage_group.usage
    if node.role is NodeRole.path_point:
        return "Point"
    if node.role is NodeRole.path_handle_in:
        return "In"
    if node.role is NodeRole.path_handle_out:
        return "Out"
    return "Group"


def mesh_summaries(
    nodes: dict[str, Node], catalog: MeshCatalog
) -> dict[str, str]:
    """parent id → short label for direct meshed children (one pass)"""
    labels_by_parent: dict[str, list[str]] = {}
    node: Node
    for node in nodes.values():
        if node.mesh_id is None or node.parent_id is None:
            continue
        asset: MeshAsset | None = catalog.entries.get(node.mesh_id)
        labels_by_parent.setdefault(node.parent_id, []).append(
            asset.label if asset is not None else node.mesh_id.name
        )
    summaries: dict[str, str] = {}
    parent_id: str
    labels: list[str]
    for parent_id, labels in labels_by_parent.items():
        if len(set(labels)) == 1:
            summaries[parent_id] = f"{len(labels)}x {labels[0]}"
        else:
            summaries[parent_id] = f"{len(labels)} meshes"
    return summaries


def group_children_map(nodes: dict[str, Node]) -> dict[str | None, list[Node]]:
    """map parent id -> child group nodes, keeping scene insertion order"""
    children: dict[str | None, list[Node]] = {}
    node: Node
    for node in nodes.values():
        if node.mesh_id is not None:
            continue
        # bezier handles are viewport-only; listing them floods the tree
        if node.role is NodeRole.path_handle_in or node.role is NodeRole.path_handle_out:
            continue
        # usage groups show under shp; hide anything nested deeper under a usage
        if node.parent_id is not None:
            parent: Node | None = nodes.get(node.parent_id)
            if parent is not None and parent.road_usage_group is not None:
                continue
        children.setdefault(node.parent_id, []).append(node)
    return children


def flatten_groups(
    children: dict[str | None, list[Node]],
    collapsed: set[str],
) -> list[tuple[Node, int, bool]]:
    """depth-first (node, depth, has_children), skipping collapsed subtrees"""
    result: list[tuple[Node, int, bool]] = []

    def walk(parent_id: str | None, depth: int) -> None:
        node: Node
        for node in children.get(parent_id, []):
            has_children: bool = bool(children.get(node.id))
            result.append((node, depth, has_children))
            if has_children and node.id not in collapsed:
                walk(node.id, depth + 1)

    walk(None, 0)
    return result


def commit_outliner_rename(
    context: CommandContext, scene: Scene, ui: UiState
) -> None:
    """write the in-progress rename to its node, then drop focus"""
    if ui.focus is None or ui.edit is None or ui.focus.panel != outliner_panel:
        return
    node: Node | None = scene.nodes.get(ui.focus.owner)
    if node is not None:
        run_command(
            context,
            cmd_set_node,
            SetNodeRecipe(replace(node, name=ui.edit.text.strip())),
        )
    ui.clear_focus()


def begin_outliner_rename(ui: UiState, node: Node) -> None:
    """start editing a group's display name"""
    ui.focus = FieldId(panel=outliner_panel, key="name", owner=node.id)
    ui.edit = begin_edit(group_display_name(node))


def handle_outliner_typing(
    context: CommandContext, scene: Scene, ui: UiState
) -> None:
    """apply keyboard input to the focused rename field"""
    if ui.focus is None or ui.edit is None or ui.focus.panel != outliner_panel:
        return
    if scene.nodes.get(ui.focus.owner) is None:
        ui.clear_focus()
        return
    action: TextAction = handle_text_keys(ui.edit)
    if action is TextAction.editing:
        return
    if action is TextAction.cancel:
        ui.clear_focus()
        return
    commit_outliner_rename(context, scene, ui)


def sync_outliner_focus(scene: Scene, ui: UiState) -> None:
    """drop a rename edit when its group is gone"""
    if ui.focus is None or ui.focus.panel != outliner_panel:
        return
    if scene.nodes.get(ui.focus.owner) is None:
        ui.clear_focus()


def toggle_collapsed(ui: UiState, node_id: str) -> None:
    """expand or collapse a group in the tree"""
    if node_id in ui.outliner_collapsed:
        ui.outliner_collapsed.discard(node_id)
    else:
        ui.outliner_collapsed.add(node_id)


def default_collapse_vector_shapes(
    nodes: dict[str, Node], ui: UiState
) -> None:
    """collapse newly seen vector shapes once per session"""
    node: Node
    for node in nodes.values():
        if node.vector_shape is None:
            continue
        if node.id in ui.outliner_defaulted:
            continue
        ui.outliner_defaulted.add(node.id)
        ui.outliner_collapsed.add(node.id)


def click_row(
    context: CommandContext, scene: Scene, ui: UiState, node: Node
) -> None:
    """select or rename a group, detecting a double-click on the same row"""
    now: float = get_time()
    is_double: bool = (
        ui.outliner_click_id == node.id
        and (now - ui.outliner_click_time) < ui_double_click_sec
    )
    ui.outliner_click_id = node.id
    ui.outliner_click_time = now
    if ui.focus is not None and ui.focus.panel == outliner_panel:
        commit_outliner_rename(context, scene, ui)
    if is_double:
        begin_outliner_rename(ui, node)
        return
    if ctrl_held():
        next_ids: list[str] = list(scene.selected_ids)
        if node.id in next_ids:
            next_ids.remove(node.id)
        else:
            next_ids.append(node.id)
        run_command(
            context,
            cmd_set_selection,
            SetSelectionEdit(tuple(next_ids)),
        )
    else:
        run_command(
            context,
            cmd_set_selection,
            SetSelectionEdit((node.id,)),
        )


def toggle_node_visible(
    context: CommandContext, node: Node
) -> None:
    """flip a node's own visible flag; children keep theirs"""
    run_command(
        context,
        cmd_set_node,
        SetNodeRecipe(replace(node, visible=not node.visible)),
    )


def open_node_color_palette(
    ui: UiState, node: Node, swatch_rect: Rectangle
) -> None:
    """open the shared palette popup anchored near the row swatch"""
    ui.color_palette = make_color_palette_popup(
        owner_id=node.id,
        selected_index=node.color_index,
        anchor_x=swatch_rect.x,
        anchor_y=swatch_rect.y + swatch_rect.height + 2.0,
    )


def set_node_color_index(
    context: CommandContext, scene: Scene, node_id: str, color_index: int | None
) -> None:
    """assign or clear a node's palette color"""
    node: Node | None = scene.nodes.get(node_id)
    if node is None:
        return
    run_command(
        context,
        cmd_set_node,
        SetNodeRecipe(replace(node, color_index=color_index)),
    )


def update_outliner(
    context: CommandContext,
    scene: Scene,
    ui: UiState,
    area: Rectangle,
    catalog: MeshCatalog,
    on_group: Callable[[], None],
    on_parent: Callable[[], None],
    on_unparent: Callable[[], None],
    *,
    heightmap_catalog: HeightmapCatalog | None = None,
    heightfield_gpu: object | None = None,
) -> tuple[list[OutlinerRow], list[Button]]:
    """lay out the header buttons and group rows; handle scroll, clicks, rename"""
    handle_outliner_typing(context, scene, ui)
    default_collapse_vector_shapes(scene.nodes, ui)

    inner_w: float = area.width - ui_pad * 2.0
    title_h: float = float(ui_font_size + ui_pad)
    buttons_y: float = area.y + ui_pad + title_h
    btn_w: float = (inner_w - ui_button_gap * 2.0) / 3.0
    buttons: list[Button] = [
        Button(
            label="Group",
            on_click=on_group,
            rect=Rectangle(area.x + ui_pad, buttons_y, btn_w, float(ui_button_height)),
        ),
        Button(
            label="Parent",
            on_click=on_parent,
            rect=Rectangle(
                area.x + ui_pad + btn_w + ui_button_gap,
                buttons_y,
                btn_w,
                float(ui_button_height),
            ),
        ),
        Button(
            label="Unparent",
            on_click=on_unparent,
            rect=Rectangle(
                area.x + ui_pad + (btn_w + ui_button_gap) * 2.0,
                buttons_y,
                btn_w,
                float(ui_button_height),
            ),
        ),
    ]
    update_buttons(buttons, area)

    list_top: float = buttons_y + float(ui_button_height) + ui_button_gap
    list_h: float = max(0.0, area.y + area.height - ui_pad - list_top)
    list_rect: Rectangle = Rectangle(area.x, list_top, area.width, list_h)

    flat: list[tuple[Node, int, bool]] = flatten_groups(
        group_children_map(scene.nodes), ui.outliner_collapsed
    )
    summaries: dict[str, str] = mesh_summaries(scene.nodes, catalog)
    content_h: float = len(flat) * outliner_row_height
    max_scroll: float = max(0.0, content_h - list_h)

    mouse: Vector2 = get_mouse_position()
    pointer_in_list: bool = is_point_in_rect(mouse.x, mouse.y, list_rect)
    if pointer_in_list:
        wheel: float = get_mouse_wheel_move()
        if wheel != 0.0:
            ui.outliner_scroll -= wheel * outliner_row_height
    ui.outliner_scroll = max(0.0, min(max_scroll, ui.outliner_scroll))

    parent_target: str | None = scene.first_selected()
    clicked: bool = is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT)
    left_down: bool = is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT)
    left_released: bool = is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT)
    chrome_w: float = (
        outliner_swatch_size
        + outliner_chrome_gap
        + outliner_visibility_width
        + outliner_chrome_gap
    )
    selected: set[str] = set(scene.selected_ids)

    # only materialize rows in the scrolled viewport (+1 row overscan)
    first_index: int = max(0, int(ui.outliner_scroll / outliner_row_height))
    visible_count: int = int(list_h / outliner_row_height) + 2
    last_index: int = min(len(flat), first_index + visible_count)

    rows: list[OutlinerRow] = []
    index: int
    for index in range(first_index, last_index):
        node, depth, has_children = flat[index]
        y: float = list_top - ui.outliner_scroll + float(index) * outliner_row_height
        rect: Rectangle = Rectangle(area.x, y, area.width, outliner_row_height)
        indent_x: float = area.x + ui_pad + depth * outliner_indent
        swatch_y: float = y + (outliner_row_height - outliner_swatch_size) * 0.5
        color_rect: Rectangle = Rectangle(
            indent_x,
            swatch_y,
            outliner_swatch_size,
            outliner_swatch_size,
        )
        visibility_rect: Rectangle = Rectangle(
            indent_x + outliner_swatch_size + outliner_chrome_gap,
            y,
            outliner_visibility_width,
            outliner_row_height,
        )
        caret_x: float = indent_x + chrome_w
        caret_rect: Rectangle = (
            Rectangle(caret_x, y, outliner_caret_width, outliner_row_height)
            if has_children
            else Rectangle(0.0, 0.0, 0.0, 0.0)
        )
        name_x: float = caret_x + outliner_caret_width
        name_rect: Rectangle = Rectangle(
            name_x,
            y,
            max(0.0, area.x + area.width - ui_pad - name_x),
            outliner_row_height,
        )
        row: OutlinerRow = OutlinerRow(
            node_id=node.id,
            depth=depth,
            name=group_display_name(node),
            summary=summaries.get(node.id, ""),
            has_children=has_children,
            collapsed=node.id in ui.outliner_collapsed,
            rect=rect,
            color_rect=color_rect,
            visibility_rect=visibility_rect,
            caret_rect=caret_rect,
            name_rect=name_rect,
            is_selected=node.id in selected,
            is_parent_target=node.id == parent_target,
            visible=node.visible,
            color_index=node.color_index,
            is_hovered=is_point_in_rect(mouse.x, mouse.y, rect),
        )
        if clicked and pointer_in_list and row.is_hovered:
            if is_point_in_rect(mouse.x, mouse.y, color_rect):
                open_node_color_palette(ui, node, color_rect)
            elif is_point_in_rect(mouse.x, mouse.y, visibility_rect):
                toggle_node_visible(context, node)
            elif has_children and is_point_in_rect(mouse.x, mouse.y, caret_rect):
                toggle_collapsed(ui, node.id)
            elif vector_shape_reorderable(scene.nodes, node):
                ui.outliner_drag_id = node.id
                ui.outliner_drag_moved = False
                ui.outliner_drag_press_y = float(mouse.y)
                ui.outliner_drop_before_id = None
                ui.outliner_drop_valid = False
            else:
                click_row(context, scene, ui, node)
        rows.append(row)

    if ui.outliner_drag_id is not None:
        drag_node: Node | None = scene.nodes.get(ui.outliner_drag_id)
        if drag_node is None or not vector_shape_reorderable(
            scene.nodes, drag_node
        ):
            clear_outliner_drag(ui)
        elif left_down:
            if (
                abs(float(mouse.y) - ui.outliner_drag_press_y)
                >= outliner_drag_threshold
            ):
                ui.outliner_drag_moved = True
            if ui.outliner_drag_moved:
                ui.outliner_drop_valid = False
                ui.outliner_drop_before_id = None
                drag_parent: str | None = drag_node.parent_id
                siblings: list[str] = sibling_ids(scene.nodes, drag_parent)
                hover_row: OutlinerRow
                for hover_row in rows:
                    if not hover_row.is_hovered:
                        continue
                    if hover_row.node_id == ui.outliner_drag_id:
                        break
                    hover_node: Node | None = scene.nodes.get(
                        hover_row.node_id
                    )
                    if (
                        hover_node is None
                        or hover_node.vector_shape is None
                        or hover_node.parent_id != drag_parent
                    ):
                        break
                    mid_y: float = (
                        hover_row.rect.y + hover_row.rect.height * 0.5
                    )
                    before_id: str | None
                    if float(mouse.y) < mid_y:
                        before_id = hover_row.node_id
                    else:
                        hover_index: int = siblings.index(hover_row.node_id)
                        if hover_index + 1 < len(siblings):
                            before_id = siblings[hover_index + 1]
                        else:
                            before_id = None
                    if before_id == ui.outliner_drag_id:
                        break
                    ui.outliner_drop_before_id = before_id
                    ui.outliner_drop_valid = True
                    break
        if left_released and ui.outliner_drag_id is not None:
            drag_id: str = ui.outliner_drag_id
            moved: bool = ui.outliner_drag_moved
            drop_valid: bool = ui.outliner_drop_valid
            drop_before: str | None = ui.outliner_drop_before_id
            clear_outliner_drag(ui)
            if moved and drop_valid:
                if (
                    order_move_sibling_before(
                        scene.nodes, drag_id, drop_before
                    )
                    is not None
                ):
                    run_command(
                        context,
                        cmd_move_sibling_before,
                        MoveSiblingBeforeEdit(drag_id, drop_before),
                    )
                    layer_id: str | None = find_vector_layer_ancestor(
                        scene.nodes, drag_id
                    )
                    if (
                        layer_id is not None
                        and heightmap_catalog is not None
                    ):
                        regenerate_vector_layer_full(
                            heightmap_catalog,
                            scene.nodes,
                            layer_id,
                            defer_gpu=False,
                            heightfield_gpu=heightfield_gpu,
                        )
                    ui.status = "Reordered shape"
            elif not moved:
                released_node: Node | None = scene.nodes.get(drag_id)
                if released_node is not None:
                    click_row(context, scene, ui, released_node)

    # paint insert markers on sibling rows for the active drop target
    if (
        ui.outliner_drag_id is not None
        and ui.outliner_drag_moved
        and ui.outliner_drop_valid
    ):
        drag_live: Node | None = scene.nodes.get(ui.outliner_drag_id)
        last_sibling_id: str | None = None
        if drag_live is not None:
            sibs: list[str] = sibling_ids(scene.nodes, drag_live.parent_id)
            if sibs:
                last_sibling_id = sibs[-1]
        row_mark: OutlinerRow
        for row_mark in rows:
            if ui.outliner_drop_before_id is not None:
                if row_mark.node_id == ui.outliner_drop_before_id:
                    row_mark.insert_before = True
            elif (
                last_sibling_id is not None
                and row_mark.node_id == last_sibling_id
            ):
                row_mark.insert_after = True

    return rows, buttons


def draw_outliner(
    font: Font,
    area: Rectangle,
    ui: UiState,
    rows: list[OutlinerRow],
    buttons: list[Button],
) -> None:
    """draw the outliner background, title, header buttons, and clipped rows"""
    draw_rectangle_rec(area, ui_color_panel)
    draw_rectangle_lines_ex(
        Rectangle(area.x + area.width - 1, area.y, 1, area.height),
        1,
        ui_color_border,
    )
    draw_text_ex(
        font,
        "Outliner",
        Vector2(area.x + ui_pad, area.y + ui_pad),
        float(ui_font_size),
        0,
        ui_color_text,
    )
    button: Button
    for button in buttons:
        draw_button(button, font)

    if not rows or not buttons:
        return
    clip_top: float = buttons[0].rect.y + buttons[0].rect.height + ui_button_gap
    clip_h: float = max(0.0, area.y + area.height - ui_pad - clip_top)
    begin_scissor_mode(int(area.x), int(clip_top), int(area.width), int(clip_h))
    row: OutlinerRow
    for row in rows:
        draw_outliner_row(font, ui, row)
    end_scissor_mode()


def draw_outliner_row(font: Font, ui: UiState, row: OutlinerRow) -> None:
    """draw one tree row: swatch, visibility, caret, name, mesh summary"""
    if row.is_selected:
        draw_rectangle_rec(row.rect, ui_color_selection)
    elif row.is_hovered:
        draw_rectangle_rec(row.rect, ui_color_button_hover)
    if row.is_parent_target:
        draw_rectangle_lines_ex(row.rect, 2.0, ui_color_input_focus)
    if row.insert_before:
        draw_rectangle_rec(
            Rectangle(row.rect.x, row.rect.y, row.rect.width, 2.0),
            ui_color_input_focus,
        )
    if row.insert_after:
        draw_rectangle_rec(
            Rectangle(
                row.rect.x,
                row.rect.y + row.rect.height - 2.0,
                row.rect.width,
                2.0,
            ),
            ui_color_input_focus,
        )

    swatch: Color | None = palette_color(row.color_index)
    draw_rectangle_rec(
        row.color_rect, swatch if swatch is not None else _empty_swatch
    )
    draw_rectangle_lines_ex(row.color_rect, 1.0, ui_color_border)

    size: float = float(ui_font_size)
    ty: float = row.rect.y + (row.rect.height - size) * 0.5
    draw_text_ex(
        font,
        "o" if row.visible else "-",
        Vector2(row.visibility_rect.x + 2.0, ty),
        size,
        0,
        ui_color_text if row.visible else ui_color_border,
    )
    if row.has_children:
        draw_text_ex(
            font,
            "v" if not row.collapsed else ">",
            Vector2(row.caret_rect.x + 2.0, ty),
            size,
            0,
            ui_color_text,
        )

    editing: bool = (
        ui.focus is not None
        and ui.edit is not None
        and ui.focus.panel == outliner_panel
        and ui.focus.owner == row.node_id
    )
    if editing and ui.edit is not None:
        draw_text_field(
            font,
            row.name_rect,
            ui.edit.text,
            focused=True,
            caret=ui.edit.caret,
            mark=ui.edit.mark,
        )
        return

    summary_size: float = float(ui_font_size - 4)
    summary_w: float = (
        measure_text_ex(font, row.summary, summary_size, 0).x if row.summary else 0.0
    )
    draw_text_ex(
        font,
        row.name,
        Vector2(row.name_rect.x, ty),
        size,
        0,
        ui_color_text,
    )
    if row.summary:
        draw_text_ex(
            font,
            row.summary,
            Vector2(
                row.rect.x + row.rect.width - ui_pad - summary_w,
                row.rect.y + (row.rect.height - summary_size) * 0.5,
            ),
            summary_size,
            0,
            ui_color_text,
        )
