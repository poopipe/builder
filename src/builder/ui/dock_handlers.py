"""DockPanel -> update/draw handlers; frame stores opaque draw payloads"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

from pyray import Font, Rectangle

from builder.commands.assets import cmd_import_mesh, cmd_select_mesh
from builder.commands.command_context import CommandContext
from builder.commands.commands_types import CommandEntry, CommandItem
from builder.commands.create import create_commands
from builder.commands.registry import bind_command_items, bind_entry
from builder.commands.scene import (
    cmd_delete,
    cmd_duplicate,
    cmd_group,
    cmd_parent,
    cmd_unparent,
)
from builder.commands.view import (
    cmd_focus_camera,
    cmd_toggle_grid,
    cmd_toggle_heightfield_wireframe,
    cmd_toggle_heightfield_shade_mode,
    cmd_toggle_sea_plane,
)
from builder.heightfield.regenerate import selected_or_ancestor_heightfield_group
from builder.scene.scene_types import MeshId, Node
from builder.ui.dock import DockPanel
from builder.ui.generator_panel import (
    draw_generator_panel,
    update_generator_panel,
)
from builder.ui.height_layers_panel import (
    LayerFloatRow,
    LayerListRow,
    draw_height_layers_panel,
    update_height_layers_panel,
)
from builder.ui.heightfield_panel import (
    draw_heightfield_panel,
    update_heightfield_panel,
)
from builder.ui.mesh_panel import MeshRow, draw_mesh_panel, update_mesh_panel
from builder.ui.modifiers_panel import (
    ModifierPanelRow,
    draw_modifiers_panel,
    update_modifiers_panel,
)
from builder.ui.outliner import (
    OutlinerRow,
    draw_outliner,
    sync_outliner_focus,
    update_outliner,
)
from builder.ui.param_ui import ParamRowRects
from builder.ui.road_sections_panel import (
    RoadSectionsPanelLayout,
    draw_road_sections_panel,
    update_road_sections_panel,
)
from builder.ui.sculpt_panel import (
    SculptBrushRow,
    SculptFloatRow,
    draw_sculpt_panel,
    update_sculpt_panel,
)
from builder.ui.theme import ui_button_gap, ui_button_height, ui_pad
from builder.ui.ui_state import UiState
from builder.ui.vector_layer_panel import (
    draw_vector_layer_panel,
    update_vector_layer_panel,
)
from builder.ui.vector_shape_panel import (
    VectorShapeFloatRow,
    draw_vector_shape_panel,
    selected_vector_shape_group,
    update_vector_shape_panel,
)
from builder.ui.widgets import (
    Button,
    draw_button_stack,
    layout_buttons_vertical,
    update_buttons,
)


@dataclass(frozen=True)
class DockSelection:
    """selection nodes Properties / modifiers may need this frame"""

    group: Node | None
    vector_shape: Node | None
    vector_layer: Node | None
    road_sections_layer: Node | None


class DockPanelHandler(Protocol):
    """one dock tab's update/draw"""

    @property
    def panel(self) -> DockPanel:
        """which dock tab this handler serves"""
        ...

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> object | None:
        """return opaque draw state, or None when nothing to draw"""
        ...

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        """draw previously returned state"""
        ...


tools_panel_commands: tuple[CommandItem, ...] = (
    CommandEntry(cmd_duplicate, None),
    CommandEntry(cmd_delete, None),
    CommandEntry(cmd_group, None),
    CommandEntry(cmd_parent, None),
    CommandEntry(cmd_unparent, None),
    CommandEntry(cmd_toggle_grid, None),
    CommandEntry(cmd_toggle_heightfield_wireframe, None),
    CommandEntry(cmd_toggle_heightfield_shade_mode, None),
    CommandEntry(cmd_toggle_sea_plane, None),
    CommandEntry(cmd_focus_camera, None),
    *create_commands,
)


@dataclass
class ToolsDraw:
    buttons: list[Button]


@dataclass(frozen=True)
class ToolsHandler:
    panel: DockPanel = DockPanel.tools

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> ToolsDraw:
        buttons: list[Button] = layout_buttons_vertical(
            area,
            bind_command_items(context, tools_panel_commands),
            pad=float(ui_pad),
            gap=float(ui_button_gap),
            button_height=float(ui_button_height),
        )
        if not modal_open:
            update_buttons(buttons, area)
        return ToolsDraw(buttons=buttons)

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: ToolsDraw = cast(ToolsDraw, draw_state)
        draw_button_stack(font, area, state.buttons)


@dataclass
class OutlinerDraw:
    rows: list[OutlinerRow]
    buttons: list[Button]


@dataclass(frozen=True)
class OutlinerHandler:
    panel: DockPanel = DockPanel.outliner

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> OutlinerDraw | None:
        if modal_open:
            return None
        ui: UiState = cast(UiState, context.ui)
        sync_outliner_focus(context.scene.nodes, ui)
        rows: list[OutlinerRow]
        buttons: list[Button]
        rows, buttons = update_outliner(
            context,
            context.scene.nodes,
            ui,
            area,
            context.application.mesh_catalog,
            bind_entry(context, CommandEntry(cmd_group, None)),
            bind_entry(context, CommandEntry(cmd_parent, None)),
            bind_entry(context, CommandEntry(cmd_unparent, None)),
            heightmap_catalog=context.application.heightmap_catalog,
            heightfield_gpu=context.scene.heightfield_gpu,
        )
        return OutlinerDraw(rows=rows, buttons=buttons)

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: OutlinerDraw = cast(OutlinerDraw, draw_state)
        draw_outliner(font, area, ui, state.rows, state.buttons)


@dataclass
class MeshesDraw:
    rows: list[MeshRow]
    buttons: list[Button]


@dataclass(frozen=True)
class MeshesHandler:
    panel: DockPanel = DockPanel.meshes

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> MeshesDraw | None:
        if modal_open:
            return None
        ui: UiState = cast(UiState, context.ui)

        def select_active_mesh(mesh_id: MeshId) -> None:
            bind_entry(context, CommandEntry(cmd_select_mesh, mesh_id))()

        rows: list[MeshRow]
        buttons: list[Button]
        rows, buttons = update_mesh_panel(
            context.application.mesh_catalog,
            context.application.active_mesh_id,
            ui,
            area,
            select_active_mesh,
            bind_entry(context, CommandEntry(cmd_import_mesh, None)),
        )
        return MeshesDraw(rows=rows, buttons=buttons)

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: MeshesDraw = cast(MeshesDraw, draw_state)
        draw_mesh_panel(font, area, state.rows, state.buttons)


@dataclass
class HeightLayersDraw:
    rows: list[LayerListRow]
    float_rows: list[LayerFloatRow]
    buttons: list[Button]
    blend_label: Rectangle | None
    empty: str | None
    heightfield_group: Node | None


@dataclass(frozen=True)
class HeightLayersHandler:
    panel: DockPanel = DockPanel.height_layers

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> HeightLayersDraw | None:
        if modal_open:
            return None
        ui: UiState = cast(UiState, context.ui)
        rows: list[LayerListRow]
        float_rows: list[LayerFloatRow]
        buttons: list[Button]
        blend_label: Rectangle | None
        empty: str | None
        rows, float_rows, buttons, blend_label, empty = update_height_layers_panel(
            context,
            ui,
            area,
            heightfield_group,
        )
        refreshed: Node | None = selected_or_ancestor_heightfield_group(
            context.scene.nodes
        )
        return HeightLayersDraw(
            rows=rows,
            float_rows=float_rows,
            buttons=buttons,
            blend_label=blend_label,
            empty=empty,
            heightfield_group=refreshed,
        )

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: HeightLayersDraw = cast(HeightLayersDraw, draw_state)
        draw_height_layers_panel(
            font,
            area,
            ui,
            state.heightfield_group,
            state.rows,
            state.float_rows,
            state.buttons,
            state.blend_label,
            state.empty,
        )


@dataclass
class SculptDraw:
    brush_rows: list[SculptBrushRow]
    float_rows: list[SculptFloatRow]
    buttons: list[Button]


@dataclass(frozen=True)
class SculptHandler:
    panel: DockPanel = DockPanel.sculpt

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> SculptDraw | None:
        if modal_open:
            return None
        ui: UiState = cast(UiState, context.ui)
        brush_rows: list[SculptBrushRow]
        float_rows: list[SculptFloatRow]
        buttons: list[Button]
        brush_rows, float_rows, buttons = update_sculpt_panel(ui, area)
        return SculptDraw(
            brush_rows=brush_rows, float_rows=float_rows, buttons=buttons
        )

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: SculptDraw = cast(SculptDraw, draw_state)
        draw_sculpt_panel(
            font, area, ui, state.brush_rows, state.float_rows, state.buttons
        )


@dataclass
class ModifiersDraw:
    group: Node
    buttons: list[Button]
    rows: list[ModifierPanelRow]


@dataclass(frozen=True)
class ModifiersHandler:
    panel: DockPanel = DockPanel.modifiers

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> ModifiersDraw | None:
        group: Node | None = selection.group
        if (
            modal_open
            or group is None
            or group.generator is None
        ):
            return None
        ui: UiState = cast(UiState, context.ui)
        group_id: str = group.id
        buttons: list[Button]
        rows: list[ModifierPanelRow]
        buttons, rows = update_modifiers_panel(
            context,
            context.scene.nodes,
            ui,
            area,
            group,
        )
        refreshed: Node | None = context.scene.nodes.nodes.get(group_id)
        if refreshed is None or (
            refreshed.generator is None and refreshed.heightfield is None
        ):
            return None
        if refreshed.generator is None:
            return None
        return ModifiersDraw(group=refreshed, buttons=buttons, rows=rows)

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: ModifiersDraw = cast(ModifiersDraw, draw_state)
        draw_modifiers_panel(
            font,
            area,
            ui,
            state.group,
            state.buttons,
            state.rows,
            context.scene.nodes,
        )


@dataclass
class VectorShapePropertiesDraw:
    node: Node
    buttons: list[Button]
    float_rows: list[VectorShapeFloatRow]


@dataclass
class VectorLayerPropertiesDraw:
    node: Node
    buttons: list[Button]


@dataclass
class RoadSectionsPropertiesDraw:
    node: Node
    layout: RoadSectionsPanelLayout


@dataclass
class GeneratorPropertiesDraw:
    group: Node
    buttons: list[Button]
    rows: list[ParamRowRects]


@dataclass
class HeightfieldPropertiesDraw:
    group: Node
    buttons: list[Button]
    rows: list[ParamRowRects]


type PropertiesDraw = (
    VectorShapePropertiesDraw
    | VectorLayerPropertiesDraw
    | RoadSectionsPropertiesDraw
    | GeneratorPropertiesDraw
    | HeightfieldPropertiesDraw
)


@dataclass(frozen=True)
class PropertiesHandler:
    panel: DockPanel = DockPanel.properties

    def update(
        self,
        context: CommandContext,
        area: Rectangle,
        *,
        modal_open: bool,
        selection: DockSelection,
        heightfield_group: Node | None,
    ) -> PropertiesDraw | None:
        if modal_open:
            return None
        ui: UiState = cast(UiState, context.ui)
        vector_shape: Node | None = selection.vector_shape
        vector_layer: Node | None = selection.vector_layer
        road_sections_layer: Node | None = selection.road_sections_layer
        group: Node | None = selection.group

        if vector_shape is not None:
            buttons: list[Button]
            float_rows: list[VectorShapeFloatRow]
            buttons, float_rows = update_vector_shape_panel(
                context,
                context.scene.nodes,
                context.application.heightmap_catalog,
                ui,
                area,
                vector_shape,
                heightfield_gpu=context.scene.heightfield_gpu,
            )
            refreshed_shape: Node | None = context.scene.nodes.nodes.get(
                vector_shape.id
            )
            if (
                refreshed_shape is None
                or refreshed_shape.vector_shape is None
            ):
                return None
            return VectorShapePropertiesDraw(
                node=refreshed_shape, buttons=buttons, float_rows=float_rows
            )

        if vector_layer is not None:
            layer_buttons: list[Button] = update_vector_layer_panel(
                context.scene.nodes,
                context.application.heightmap_catalog,
                ui,
                area,
                vector_layer,
                heightfield_gpu=context.scene.heightfield_gpu,
            )
            new_shape: Node | None = selected_vector_shape_group(
                context.scene.nodes
            )
            if new_shape is not None:
                buttons, float_rows = update_vector_shape_panel(
                    context,
                    context.scene.nodes,
                    context.application.heightmap_catalog,
                    ui,
                    area,
                    new_shape,
                    heightfield_gpu=context.scene.heightfield_gpu,
                )
                return VectorShapePropertiesDraw(
                    node=new_shape, buttons=buttons, float_rows=float_rows
                )
            refreshed_layer: Node | None = context.scene.nodes.nodes.get(
                vector_layer.id
            )
            if (
                refreshed_layer is None
                or refreshed_layer.vector_layer is None
            ):
                return None
            return VectorLayerPropertiesDraw(
                node=refreshed_layer, buttons=layer_buttons
            )

        if road_sections_layer is not None:
            layout: RoadSectionsPanelLayout = update_road_sections_panel(
                context,
                context.scene.nodes,
                ui,
                area,
                road_sections_layer,
            )
            return RoadSectionsPropertiesDraw(
                node=road_sections_layer, layout=layout
            )

        if group is None:
            return None
        group_id: str = group.id
        prop_buttons: list[Button]
        prop_rows: list[ParamRowRects]
        if group.heightfield is not None:
            prop_buttons, prop_rows = update_heightfield_panel(
                context,
                context.application.heightmap_catalog,
                ui,
                area,
                group,
            )
            refreshed: Node | None = context.scene.nodes.nodes.get(group_id)
            if refreshed is None or refreshed.heightfield is None:
                return None
            return HeightfieldPropertiesDraw(
                group=refreshed, buttons=prop_buttons, rows=prop_rows
            )
        if group.generator is not None:
            prop_buttons, prop_rows = update_generator_panel(
                context,
                context.scene.nodes,
                ui,
                area,
                group,
                context.application.mesh_catalog,
                context.application.active_mesh_id,
            )
            refreshed = context.scene.nodes.nodes.get(group_id)
            if refreshed is None or refreshed.generator is None:
                return None
            return GeneratorPropertiesDraw(
                group=refreshed, buttons=prop_buttons, rows=prop_rows
            )
        return None

    def draw(
        self,
        context: CommandContext,
        font: Font,
        area: Rectangle,
        ui: UiState,
        draw_state: object,
    ) -> None:
        state: PropertiesDraw = cast(PropertiesDraw, draw_state)
        match state:
            case VectorShapePropertiesDraw():
                draw_vector_shape_panel(
                    font,
                    area,
                    ui,
                    state.node,
                    state.buttons,
                    state.float_rows,
                )
            case VectorLayerPropertiesDraw():
                draw_vector_layer_panel(
                    font, area, state.node, state.buttons
                )
            case RoadSectionsPropertiesDraw():
                draw_road_sections_panel(
                    font, area, state.node, ui, state.layout
                )
            case HeightfieldPropertiesDraw():
                draw_heightfield_panel(
                    font,
                    area,
                    ui,
                    state.group,
                    state.buttons,
                    state.rows,
                )
            case GeneratorPropertiesDraw():
                draw_generator_panel(
                    font,
                    area,
                    ui,
                    state.group,
                    state.buttons,
                    state.rows,
                )


_handler_list: tuple[DockPanelHandler, ...] = (
    ToolsHandler(),
    OutlinerHandler(),
    MeshesHandler(),
    HeightLayersHandler(),
    SculptHandler(),
    PropertiesHandler(),
    ModifiersHandler(),
)

HANDLERS: dict[DockPanel, DockPanelHandler] = {
    handler.panel: handler for handler in _handler_list
}

_missing: list[DockPanel] = [
    panel for panel in DockPanel if panel not in HANDLERS
]
if _missing:
    raise RuntimeError(f"dock handlers missing panels: {_missing}")
