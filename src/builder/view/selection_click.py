"""viewport left-click selection: vector / road / mesh / heightfield"""

from __future__ import annotations

from collections.abc import Callable

from pyray import Camera3D, KeyboardKey, Ray, is_key_down

from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.pick import HeightfieldPickHit, pick_nearest_heightfield
from builder.heightfield.road_sections.pick import (
    RoadPolylinePickHit,
    pick_nearest_road_polyline,
)
from builder.heightfield.vector.pick import (
    VectorPointPickHit,
    VectorStrokePickHit,
    pick_nearest_vector_point,
    pick_nearest_vector_stroke,
    point_belongs_to_shape,
)
from builder.scene.scene import Scene
from builder.scene.selection import root_group_id
from builder.ui.ui_state import UiState
from builder.view.draw_cache import DrawCache
from builder.view.gizmo import GizmoState, end_gizmo_drag
from builder.view.mesh_table import MeshTable
from builder.view.picking import MeshPickHit, pick_nearest_mesh_node


def apply_selection_click(
    nodes: Scene,
    mesh_table: MeshTable,
    draw_cache: DrawCache,
    gizmo: GizmoState,
    camera: Camera3D,
    ray: Ray,
    heightmap_catalog: HeightmapCatalog,
    viewport_height_px: float,
    ui: UiState,
    *,
    clear_selection: Callable[[UiState | None], None],
    cancel_vector_shape_place_if_stale: Callable[[UiState], None],
) -> None:
    """select a vector point, stroke, road polyline, mesh/heightfield, or clear"""
    additive: bool = is_key_down(KeyboardKey.KEY_LEFT_CONTROL) or is_key_down(
        KeyboardKey.KEY_RIGHT_CONTROL
    )
    road_hit: RoadPolylinePickHit | None = pick_nearest_road_polyline(
        nodes.nodes,
        ray,
        camera,
        viewport_height_px,
        nodes.selected_ids,
        ui.road_polyline_ids,
    )
    point_hit: VectorPointPickHit | None = pick_nearest_vector_point(
        nodes.nodes,
        ray,
        camera,
        viewport_height_px,
        nodes.selected_ids,
    )
    stroke_hit: VectorStrokePickHit | None = pick_nearest_vector_stroke(
        nodes.nodes,
        ray,
        camera,
        viewport_height_px,
        nodes.selected_ids,
    )
    # vertex wins over stroke when both hit the same shape
    if (
        point_hit is not None
        and stroke_hit is not None
        and point_belongs_to_shape(
            nodes.nodes, point_hit.point_id, stroke_hit.shape_id
        )
    ):
        stroke_hit = None
    mesh_hit: MeshPickHit | None = pick_nearest_mesh_node(
        nodes, mesh_table, ray, draw_cache
    )
    field_hit: HeightfieldPickHit | None = pick_nearest_heightfield(
        nodes, heightmap_catalog, ray, draw_cache
    )
    # road polyline beats heightfield volume; loses to closer mesh/point
    if road_hit is not None:
        beat_point: bool = (
            point_hit is None or road_hit.distance <= point_hit.distance
        )
        beat_stroke: bool = (
            stroke_hit is None or road_hit.distance <= stroke_hit.distance
        )
        beat_mesh: bool = (
            mesh_hit is None or road_hit.distance <= mesh_hit.distance
        )
        if beat_point and beat_stroke and beat_mesh:
            if not additive:
                nodes.set_selection([road_hit.usage_group_id])
            elif road_hit.usage_group_id not in nodes.selected_ids:
                nodes.set_selection([road_hit.usage_group_id])
            ui.set_road_polyline_selection(
                road_hit.usage_group_id,
                road_hit.polyline_id,
                additive=additive,
                endpoint=road_hit.endpoint,
            )
            ui.clear_vector_shape_place()
            end_gizmo_drag(gizmo)
            return
    # point cubes and strokes beat the heightfield volume; lose to closer mesh
    hit_id: str | None = None
    select_as_group: bool = True
    if point_hit is not None and (
        mesh_hit is None or point_hit.distance <= mesh_hit.distance
    ) and (
        stroke_hit is None or point_hit.distance <= stroke_hit.distance
    ):
        hit_id = point_hit.point_id
        select_as_group = False
    elif stroke_hit is not None and (
        mesh_hit is None or stroke_hit.distance <= mesh_hit.distance
    ):
        # outline with no competing vertex: select the shape
        hit_id = stroke_hit.shape_id
        select_as_group = False
    else:
        best_distance: float = float("inf")
        if mesh_hit is not None:
            best_distance = mesh_hit.distance
            hit_id = mesh_hit.node_id
            select_as_group = True
        if field_hit is not None and field_hit.distance < best_distance:
            hit_id = field_hit.group_id
            select_as_group = True
    if hit_id is None:
        clear_selection(ui)
        return
    selected_id: str = (
        root_group_id(nodes.nodes, hit_id) if select_as_group else hit_id
    )
    ui.clear_road_polyline_selection()
    if additive:
        nodes.toggle_selection(selected_id)
    else:
        nodes.set_selection([selected_id])
    cancel_vector_shape_place_if_stale(ui)
    end_gizmo_drag(gizmo)
