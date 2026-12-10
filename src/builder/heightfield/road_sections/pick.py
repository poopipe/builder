"""ray picking against road sections polylines and endpoints"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

from pyray import (
    BoundingBox,
    Camera3D,
    Matrix,
    Ray,
    RayCollision,
    Vector3,
    get_ray_collision_box,
    vector3_distance,
)

from builder.heightfield.heightfield_types import Heightfield
from builder.heightfield.road_sections.overlay import (
    find_road_sections_layer_ancestor,
    road_sections_layer_is_linked,
    road_sections_plane_y,
    selected_road_sections_layer_id,
)
from builder.heightfield.road_sections.road_sections_types import (
    RoadEndpointRef,
    RoadPolyline,
    RoadUsageGroupRecipe,
    polyline_by_id,
)
from builder.heightfield.vector.circle_handle import ray_hit_hf_plane_xz
from builder.heightfield.vector.coords import ordered_child_nodes
from builder.heightfield.vector.overlay_scale import (
    cube_size_at_hf_local,
    overlay_line_pixels,
    overlay_radius_for_camera,
)
from builder.heightfield.vector.pick import point_cube_local_bounds
from builder.scene.bounds import transform_bounding_box
from builder.scene.scene_types import Node
from builder.scene.transforms import matrix_translation, world_matrix
from builder.scene.visibility import node_effectively_visible


@dataclass(frozen=True)
class RoadPolylinePickHit:
    """nearest road polyline under a work-plane pick"""

    usage_group_id: str
    polyline_id: str
    distance: float
    endpoint: RoadEndpointRef | None


def segment_distance_xz(
    px: float,
    pz: float,
    ax: float,
    az: float,
    bx: float,
    bz: float,
) -> float:
    """distance from point to segment in xz"""
    dx: float = bx - ax
    dz: float = bz - az
    length_sq: float = dx * dx + dz * dz
    if length_sq < 1e-12:
        return hypot(px - ax, pz - az)
    t: float = max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / length_sq))
    return hypot(px - (ax + t * dx), pz - (az + t * dz))


def polyline_distance_xz(
    px: float, pz: float, polyline: RoadPolyline
) -> float:
    """min distance from point to any segment of the polyline"""
    best: float = float("inf")
    index: int
    for index in range(len(polyline.points) - 1):
        ax: float
        az: float
        ax, az = polyline.points[index]
        bx: float
        bz: float
        bx, bz = polyline.points[index + 1]
        dist: float = segment_distance_xz(px, pz, ax, az, bx, bz)
        if dist < best:
            best = dist
    return best


def polyline_xz_outside_pad(
    px: float,
    pz: float,
    polyline: RoadPolyline,
    pad_metres: float,
) -> bool:
    """true when pick xz cannot hit this polyline within pad"""
    if len(polyline.points) == 0:
        return True
    xs: list[float] = [p[0] for p in polyline.points]
    zs: list[float] = [p[1] for p in polyline.points]
    pad: float = max(0.0, pad_metres)
    return (
        px < min(xs) - pad
        or px > max(xs) + pad
        or pz < min(zs) - pad
        or pz > max(zs) + pad
    )


def nearest_vertex_ref(
    px: float,
    pz: float,
    polyline: RoadPolyline,
    vertex_radius: float,
) -> RoadEndpointRef | None:
    """polyline vertex under the pick if within radius"""
    if len(polyline.points) < 1:
        return None
    best: RoadEndpointRef | None = None
    best_dist: float = vertex_radius
    vertex_index: int
    for vertex_index, (x, z) in enumerate(polyline.points):
        dist: float = hypot(px - x, pz - z)
        if dist <= best_dist:
            best_dist = dist
            best = RoadEndpointRef(
                polyline_id=polyline.id, vertex_index=vertex_index
            )
    return best


def nearest_endpoint_ref(
    px: float,
    pz: float,
    polyline: RoadPolyline,
    endpoint_radius: float,
) -> RoadEndpointRef | None:
    """end vertex under the pick if within radius"""
    if len(polyline.points) < 2:
        return None
    ends: tuple[int, int] = (0, len(polyline.points) - 1)
    best: RoadEndpointRef | None = None
    best_dist: float = endpoint_radius
    end_index: int
    for end_index in ends:
        x: float
        z: float
        x, z = polyline.points[end_index]
        dist: float = hypot(px - x, pz - z)
        if dist <= best_dist:
            best_dist = dist
            best = RoadEndpointRef(
                polyline_id=polyline.id, vertex_index=end_index
            )
    return best


def iter_linked_usage_groups(
    nodes: dict[str, Node],
) -> list[tuple[Node, Node, RoadUsageGroupRecipe, float]]:
    """(heightfield, usage_node, group, plane_y) for linked road usage groups"""
    rows: list[tuple[Node, Node, RoadUsageGroupRecipe, float]] = []
    hf_node: Node
    for hf_node in nodes.values():
        heightfield: Heightfield | None = hf_node.heightfield
        if heightfield is None:
            continue
        layer: Node
        for layer in ordered_child_nodes(nodes, hf_node.id):
            if layer.road_sections_layer is None:
                continue
            if not road_sections_layer_is_linked(heightfield, layer.id):
                continue
            plane_y: float = road_sections_plane_y(nodes, layer.id, hf_node.id)
            shp: Node
            for shp in ordered_child_nodes(nodes, layer.id):
                if shp.road_shp is None:
                    continue
                usage: Node
                for usage in ordered_child_nodes(nodes, shp.id):
                    group: RoadUsageGroupRecipe | None = usage.road_usage_group
                    if group is None:
                        continue
                    rows.append((hf_node, usage, group, plane_y))
    return rows


def pick_road_vertex_cube(
    ray: Ray,
    camera: Camera3D,
    hf_world: Matrix,
    plane_y: float,
    viewport_height_px: float,
    usage_group_id: str,
    polyline: RoadPolyline,
) -> RoadPolylinePickHit | None:
    """nearest vertex cube on one polyline under the ray"""
    best: RoadPolylinePickHit | None = None
    best_dist: float = float("inf")
    vertex_index: int
    for vertex_index, (vx, vz) in enumerate(polyline.points):
        cube_size: float = cube_size_at_hf_local(
            camera, hf_world, vx, plane_y, vz, viewport_height_px
        )
        local_bounds: BoundingBox = point_cube_local_bounds(
            vx, plane_y, vz, cube_size
        )
        world_bounds: BoundingBox = transform_bounding_box(
            local_bounds, hf_world
        )
        hit: RayCollision = get_ray_collision_box(ray, world_bounds)
        if not hit.hit:
            continue
        dist: float = float(hit.distance)
        if dist < best_dist:
            best_dist = dist
            best = RoadPolylinePickHit(
                usage_group_id=usage_group_id,
                polyline_id=polyline.id,
                distance=dist,
                endpoint=RoadEndpointRef(
                    polyline_id=polyline.id, vertex_index=vertex_index
                ),
            )
    return best


def pick_nearest_road_polyline(
    nodes: dict[str, Node],
    ray: Ray,
    camera: Camera3D,
    viewport_height_px: float,
    selected_ids: Sequence[str],
    selected_polyline_ids: Sequence[str] = (),
) -> RoadPolylinePickHit | None:
    """pick nearest effectively-visible road polyline under the active layer

    selected polyline vertices use cube ray hits; line bodies use xz segments
    """
    selected_poly_set: set[str] = set(selected_polyline_ids)
    best_cube: RoadPolylinePickHit | None = None
    best_segment: RoadPolylinePickHit | None = None
    # cache active road-sections layer id per heightfield ("" = none)
    active_layers: dict[str, str] = {}
    hf_node: Node
    usage: Node
    group: RoadUsageGroupRecipe
    plane_y: float
    for hf_node, usage, group, plane_y in iter_linked_usage_groups(nodes):
        if not node_effectively_visible(nodes, hf_node.id):
            continue
        if not node_effectively_visible(nodes, usage.id):
            continue
        cached_layer: str | None = active_layers.get(hf_node.id)
        if cached_layer is None:
            layer_id: str | None = selected_road_sections_layer_id(
                nodes, hf_node.id, selected_ids
            )
            if layer_id is None:
                active_layers[hf_node.id] = ""
                continue
            active_layers[hf_node.id] = layer_id
            cached_layer = layer_id
        if cached_layer == "":
            continue
        usage_layer_id: str | None = find_road_sections_layer_ancestor(
            nodes, usage.id
        )
        if usage_layer_id != cached_layer:
            continue
        hf_world: Matrix = world_matrix(nodes, hf_node.id)
        if selected_poly_set:
            poly_id: str
            for poly_id in selected_poly_set:
                polyline_sel: RoadPolyline | None = polyline_by_id(
                    group, poly_id
                )
                if polyline_sel is None:
                    continue
                cube_hit: RoadPolylinePickHit | None = pick_road_vertex_cube(
                    ray,
                    camera,
                    hf_world,
                    plane_y,
                    viewport_height_px,
                    usage.id,
                    polyline_sel,
                )
                if cube_hit is None:
                    continue
                if best_cube is None or cube_hit.distance < best_cube.distance:
                    best_cube = cube_hit
        hit_xz: tuple[float, float] | None = ray_hit_hf_plane_xz(
            ray, hf_world, plane_y
        )
        if hit_xz is None:
            continue
        px: float
        pz: float
        px, pz = hit_xz
        translation: Vector3 = matrix_translation(hf_world)
        ray_dist: float = vector3_distance(
            camera.position,
            Vector3(
                translation.x + px,
                translation.y + plane_y,
                translation.z + pz,
            ),
        )
        line_radius: float = overlay_radius_for_camera(
            camera, ray_dist, viewport_height_px, overlay_line_pixels
        )
        pick_radius: float = max(line_radius * 3.0, 1.0)
        polyline: RoadPolyline
        for polyline in group.polylines:
            if polyline_xz_outside_pad(px, pz, polyline, pick_radius):
                continue
            dist_xz: float = polyline_distance_xz(px, pz, polyline)
            if dist_xz > pick_radius:
                continue
            rank: float = ray_dist + dist_xz
            if best_segment is None or rank < best_segment.distance:
                best_segment = RoadPolylinePickHit(
                    usage_group_id=usage.id,
                    polyline_id=polyline.id,
                    distance=rank,
                    endpoint=None,
                )
    if best_cube is not None:
        return best_cube
    return best_segment


def clear_road_polyline_selection_if_stale(
    nodes: dict[str, Node],
    usage_group_id: str | None,
    polyline_ids: Sequence[str],
    selected_ids: Sequence[str],
) -> bool:
    """true when stored polyline selection no longer matches scene selection"""
    if usage_group_id is None:
        return len(polyline_ids) > 0
    if len(selected_ids) != 1 or selected_ids[0] != usage_group_id:
        return True
    node: Node | None = nodes.get(usage_group_id)
    if node is None or node.road_usage_group is None:
        return True
    known: set[str] = {polyline.id for polyline in node.road_usage_group.polylines}
    polyline_id: str
    for polyline_id in polyline_ids:
        if polyline_id not in known:
            return True
    return False
