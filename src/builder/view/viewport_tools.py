"""concrete ViewportTool sessions: circle radius, road, gizmo"""

from __future__ import annotations

from dataclasses import dataclass

from pyray import (
    KeyboardKey,
    MouseButton,
    Ray,
    Rectangle,
    Vector3,
    is_key_down,
    is_mouse_button_down,
    is_mouse_button_pressed,
    is_mouse_button_released,
)

from builder.commands.command_context import CommandContext
from builder.generators.regenerate import regenerate_splines_touching
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.road_sections.part_catalog import RoadPartsCatalog
from builder.heightfield.road_sections.vertex_drag import (
    RoadVertexDrag,
    apply_road_vertex_drag,
    pick_road_vertex_drag,
)
from builder.heightfield.road_sections.vertex_gizmo import (
    RoadVertexAxisDrag,
    apply_road_vertex_axis_drag,
    dragged_polyline_ids,
    pick_road_vertex_axis_drag,
)
from builder.heightfield.vector.circle_handle import (
    CircleRadiusDrag,
    apply_circle_radius_drag,
    pick_circle_radius_handle,
)
from builder.heightfield.vector.road_handle import (
    RoadHeightDrag,
    apply_road_height_drag,
    pick_road_height_handle,
)
from builder.scene.scene_types import Quaternion
from builder.ui.ui_state import UiState
from builder.view.gizmo import (
    apply_drag_to_scene,
    begin_gizmo_drag,
    end_gizmo_drag,
    filter_gizmo_axes_for_selection,
    gizmo_axis_directions,
    gizmo_size,
    hit_test_gizmo,
    selection_is_vector_workplane_nodes,
    selection_pivot,
    selection_rotation,
    snap_vector_points_to_plane,
    vector_layer_y_only_translate,
    vector_shape_rotate_pivot_and_axes,
)
from builder.view.gizmo_types import GizmoAxis, GizmoMode
from builder.view.viewport_tool import ViewportToolHost


@dataclass
class CircleRadiusTool:
    """drag a circle shape's radius handle"""

    drag: CircleRadiusDrag | None = None

    def finish_if_active(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        if self.drag is None:
            return
        shape_ids: list[str] = [self.drag.shape_id]
        self.drag = None
        host.commit_drag_nodes(context, shape_ids)
        host.finish_vector_edit_dirty(
            heightmap_catalog, shape_ids, road_parts=road_parts
        )

    def update(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        ray: Ray,
        view_rect: Rectangle,
        ui: UiState,
        heightmap_catalog: HeightmapCatalog,
        *,
        block_left_click: bool,
        road_parts: RoadPartsCatalog | None,
    ) -> bool:
        if self.drag is not None:
            if is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT):
                apply_circle_radius_drag(host.nodes, self.drag, ray)
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                self.finish_if_active(
                    host, context, heightmap_catalog, road_parts
                )
            return True
        if block_left_click or not is_mouse_button_pressed(
            MouseButton.MOUSE_BUTTON_LEFT
        ):
            return False
        picked: CircleRadiusDrag | None = pick_circle_radius_handle(
            host.nodes.nodes,
            ray,
            host.camera,
            float(view_rect.height),
            list(host.nodes.selected_ids),
        )
        if picked is None:
            return False
        host.begin_vector_edit_dirty([picked.shape_id])
        self.drag = picked
        return True


@dataclass
class RoadHeightTool:
    """drag a road point's height handle"""

    drag: RoadHeightDrag | None = None

    def finish_if_active(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        if self.drag is None:
            return
        point_ids: list[str] = [self.drag.point_id]
        self.drag = None
        host.commit_drag_nodes(context, point_ids)
        host.finish_vector_edit_dirty(
            heightmap_catalog, point_ids, road_parts=road_parts
        )

    def update(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        ray: Ray,
        view_rect: Rectangle,
        ui: UiState,
        heightmap_catalog: HeightmapCatalog,
        *,
        block_left_click: bool,
        road_parts: RoadPartsCatalog | None,
    ) -> bool:
        if self.drag is not None:
            if is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT):
                apply_road_height_drag(host.nodes, self.drag, ray)
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                self.finish_if_active(
                    host, context, heightmap_catalog, road_parts
                )
            return True
        if block_left_click or not is_mouse_button_pressed(
            MouseButton.MOUSE_BUTTON_LEFT
        ):
            return False
        picked: RoadHeightDrag | None = pick_road_height_handle(
            heightmap_catalog,
            host.nodes.nodes,
            ray,
            host.camera,
            float(view_rect.height),
            list(host.nodes.selected_ids),
        )
        if picked is None:
            return False
        host.begin_vector_edit_dirty([picked.point_id])
        self.drag = picked
        return True


@dataclass
class RoadVertexTool:
    """axis gizmo then free cube drag on selected road polyline vertices"""

    axis_drag: RoadVertexAxisDrag | None = None
    free_drag: RoadVertexDrag | None = None

    def finish_if_active(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        if self.axis_drag is not None:
            finished_axis: RoadVertexAxisDrag = self.axis_drag
            self.axis_drag = None
            host.commit_road_vertex_move(
                context,
                finished_axis.usage_group_id,
                dragged_polyline_ids(finished_axis),
                heightmap_catalog,
                road_parts,
                endpoints=[start.endpoint for start in finished_axis.starts],
            )
            return
        if self.free_drag is not None:
            finished: RoadVertexDrag = self.free_drag
            self.free_drag = None
            host.commit_road_vertex_move(
                context,
                finished.usage_group_id,
                [finished.endpoint.polyline_id],
                heightmap_catalog,
                road_parts,
                endpoints=[finished.endpoint],
            )

    def update(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        ray: Ray,
        view_rect: Rectangle,
        ui: UiState,
        heightmap_catalog: HeightmapCatalog,
        *,
        block_left_click: bool,
        road_parts: RoadPartsCatalog | None,
    ) -> bool:
        if self.axis_drag is not None:
            if is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT):
                apply_road_vertex_axis_drag(
                    host.nodes,
                    self.axis_drag,
                    ray,
                    host.camera.position,
                )
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                self.finish_if_active(
                    host, context, heightmap_catalog, road_parts
                )
            return True
        if self.free_drag is not None:
            if is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT):
                apply_road_vertex_drag(host.nodes, self.free_drag, ray)
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                self.finish_if_active(
                    host, context, heightmap_catalog, road_parts
                )
            return True
        if block_left_click or not is_mouse_button_pressed(
            MouseButton.MOUSE_BUTTON_LEFT
        ):
            return False
        if (
            ui.road_polyline_usage_group_id is None
            or not ui.road_polyline_ids
            or not ui.road_endpoints
            or is_key_down(KeyboardKey.KEY_LEFT_CONTROL)
            or is_key_down(KeyboardKey.KEY_RIGHT_CONTROL)
        ):
            return False
        axis_drag: RoadVertexAxisDrag | None = pick_road_vertex_axis_drag(
            host.nodes.nodes,
            ray,
            host.camera,
            ui.road_polyline_usage_group_id,
            ui.road_endpoints,
        )
        if axis_drag is not None:
            host.begin_road_vertex_edit_dirty(
                axis_drag.usage_group_id,
                [start.endpoint for start in axis_drag.starts],
                road_parts,
            )
            self.axis_drag = axis_drag
            return True
        vertex_drag: RoadVertexDrag | None = pick_road_vertex_drag(
            host.nodes.nodes,
            ray,
            host.camera,
            float(view_rect.height),
            ui.road_polyline_usage_group_id,
            ui.road_polyline_ids,
        )
        if vertex_drag is None:
            return False
        selected_vertex: bool = any(
            (
                endpoint.polyline_id == vertex_drag.endpoint.polyline_id
                and endpoint.vertex_index == vertex_drag.endpoint.vertex_index
            )
            for endpoint in ui.road_endpoints
        )
        if not selected_vertex:
            return False
        host.begin_road_vertex_edit_dirty(
            vertex_drag.usage_group_id,
            [vertex_drag.endpoint],
            road_parts,
        )
        self.free_drag = vertex_drag
        return True


@dataclass
class GizmoTool:
    """translate / rotate / scale gizmo drag on the current selection"""

    def finish_if_active(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        if host.gizmo.drag is None:
            return
        dragged: list[str] = list(host.gizmo.drag.start_transforms.keys())
        skip_vector_restamp: bool = vector_layer_y_only_translate(
            host.nodes, host.gizmo.drag.start_transforms
        )
        snap_vector_points_to_plane(host.nodes, dragged)
        end_gizmo_drag(host.gizmo)
        if not dragged:
            return
        host.commit_drag_nodes(context, dragged)
        regenerate_splines_touching(
            host.nodes,
            dragged,
            heightmap_catalog=heightmap_catalog,
        )
        host.finish_vector_edit_dirty(
            heightmap_catalog,
            dragged,
            road_parts=road_parts,
            restamp=not skip_vector_restamp,
        )

    def update(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        ray: Ray,
        view_rect: Rectangle,
        ui: UiState,
        heightmap_catalog: HeightmapCatalog,
        *,
        block_left_click: bool,
        road_parts: RoadPartsCatalog | None,
    ) -> bool:
        if host.gizmo.drag is not None:
            if is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT):
                apply_drag_to_scene(
                    host.nodes,
                    host.gizmo,
                    ray,
                    host.camera.position,
                )
                snap_vector_points_to_plane(
                    host.nodes, host.nodes.selected_ids
                )
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                self.finish_if_active(
                    host, context, heightmap_catalog, road_parts
                )
            return True

        pivot: Vector3 | None = selection_pivot(
            host.nodes, host.nodes.selected_ids
        )
        axes: dict[GizmoAxis, Vector3] | None = None
        size: float = 1.0
        plane_handle: bool = (
            host.gizmo.mode is GizmoMode.translate
            and selection_is_vector_workplane_nodes(
                host.nodes, host.nodes.selected_ids
            )
        )
        if (
            host.gizmo.mode is GizmoMode.rotate
            and selection_is_vector_workplane_nodes(
                host.nodes, host.nodes.selected_ids
            )
        ):
            shape_gizmo: tuple[Vector3, dict[GizmoAxis, Vector3]] | None = (
                vector_shape_rotate_pivot_and_axes(
                    host.nodes, host.nodes.selected_ids
                )
            )
            if shape_gizmo is not None:
                pivot, axes = shape_gizmo
                size = gizmo_size(host.camera, pivot)
        elif pivot is not None:
            rotation: Quaternion = selection_rotation(
                host.nodes, host.nodes.selected_ids
            )
            axes = filter_gizmo_axes_for_selection(
                gizmo_axis_directions(host.gizmo.space, rotation),
                host.nodes,
                host.nodes.selected_ids,
                host.gizmo.mode,
            )
            size = gizmo_size(host.camera, pivot)

        if (
            block_left_click
            or not is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT)
            or pivot is None
            or axes is None
        ):
            return False
        handle: GizmoAxis | None = hit_test_gizmo(
            host.gizmo,
            ray,
            pivot,
            axes,
            size,
            plane_handle=plane_handle,
        )
        if handle is None:
            return False
        host.begin_vector_edit_dirty(list(host.nodes.selected_ids))
        begin_gizmo_drag(
            host.gizmo,
            host.nodes,
            host.nodes.selected_ids,
            ray,
            handle,
            pivot,
            axes,
            host.camera.position,
        )
        return True

