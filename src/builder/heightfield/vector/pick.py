"""ray picking against vector point cubes and shape strokes on the work plane"""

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
from builder.heightfield.vector.circle_handle import ray_hit_hf_plane_xz
from builder.heightfield.vector.coords import (
    find_vector_shape_ancestor,
    node_hf_local_position,
    ordered_child_nodes,
    vector_layer_is_linked,
    vector_layer_plane_y,
    vector_point_entries,
)
from builder.heightfield.vector.overlay import (
    selected_vector_layer_id,
    shape_polyline_points,
)
from builder.heightfield.vector.overlay_scale import (
    cube_size_at_hf_local,
    overlay_line_pixels,
    overlay_radius_for_camera,
)
from builder.path.points import child_with_role
from builder.scene.bounds import transform_bounding_box
from builder.scene.scene_types import Node, NodeRole
from builder.scene.transforms import matrix_translation, world_matrix
from builder.scene.visibility import node_effectively_visible

_handle_roles: tuple[NodeRole, NodeRole] = (
    NodeRole.path_handle_in,
    NodeRole.path_handle_out,
)
_handle_over_point_eps: float = 1e-3


@dataclass(frozen=True)
class VectorPointPickHit:
    """nearest vector point cube hit by a ray"""

    point_id: str
    distance: float


@dataclass(frozen=True)
class VectorStrokePickHit:
    """nearest vector shape outline under a work-plane pick"""

    shape_id: str
    distance: float
    point_id: str | None


def point_cube_local_bounds(
    x: float, plane_y: float, z: float, cube_size: float
) -> BoundingBox:
    """axis-aligned cube bounds in heightfield-local space"""
    half: float = float(cube_size) * 0.5
    return BoundingBox(
        Vector3(x - half, plane_y - half, z - half),
        Vector3(x + half, plane_y + half, z + half),
    )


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
    t: float = max(
        0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / length_sq)
    )
    return hypot(px - (ax + t * dx), pz - (az + t * dz))


def polyline_distance_xz(
    px: float,
    pz: float,
    points: list[tuple[float, float]],
    *,
    closed: bool,
) -> float:
    """min distance from point to any segment of the polyline"""
    if len(points) == 0:
        return float("inf")
    if len(points) == 1:
        return hypot(px - points[0][0], pz - points[0][1])
    best: float = float("inf")
    count: int = len(points) if closed else len(points) - 1
    index: int
    for index in range(count):
        ax: float
        az: float
        ax, az = points[index]
        bx: float
        bz: float
        bx, bz = points[(index + 1) % len(points)]
        dist: float = segment_distance_xz(px, pz, ax, az, bx, bz)
        if dist < best:
            best = dist
    return best


def nearest_point_id_on_shape(
    nodes: dict[str, Node],
    shape_id: str,
    heightfield_group_id: str,
    px: float,
    pz: float,
) -> str | None:
    """closest path point on the shape to the xz pick"""
    best_id: str | None = None
    best_dist: float = float("inf")
    entry: tuple[str, float, float]
    for entry in vector_point_entries(nodes, shape_id, heightfield_group_id):
        point_id: str
        qx: float
        qz: float
        point_id, qx, qz = entry
        dist: float = hypot(px - qx, pz - qz)
        if dist < best_dist:
            best_dist = dist
            best_id = point_id
    return best_id


def _consider_cube_hit(
    best: VectorPointPickHit | None,
    *,
    node_id: str,
    distance: float,
    is_handle: bool,
    nodes: dict[str, Node],
) -> VectorPointPickHit:
    """prefer a handle over its parent point when both compete"""
    candidate: VectorPointPickHit = VectorPointPickHit(
        point_id=node_id, distance=distance
    )
    if best is None:
        return candidate
    if distance < best.distance - _handle_over_point_eps:
        return candidate
    if distance > best.distance + _handle_over_point_eps:
        return best
    best_node: Node | None = nodes.get(best.point_id)
    cand_node: Node | None = nodes.get(node_id)
    best_is_handle: bool = (
        best_node is not None and best_node.role in _handle_roles
    )
    if is_handle and not best_is_handle:
        if cand_node is not None and cand_node.parent_id == best.point_id:
            return candidate
    if best_is_handle and not is_handle:
        if best_node is not None and best_node.parent_id == node_id:
            return best
    if distance < best.distance:
        return candidate
    return best


def pick_nearest_vector_point(
    nodes: dict[str, Node],
    ray: Ray,
    camera: Camera3D,
    viewport_height_px: float,
    selected_ids: Sequence[str] = (),
) -> VectorPointPickHit | None:
    """return the nearest linked vector point/handle cube under the ray

    handles are only pickable when their parent path point is selected (or the
    handle itself is already selected)
    """
    selected_set: set[str] = set(selected_ids)
    show_handles_for: set[str] = set()
    selected_id: str
    for selected_id in selected_set:
        selected_node: Node | None = nodes.get(selected_id)
        if selected_node is None:
            continue
        if selected_node.role is NodeRole.path_point:
            show_handles_for.add(selected_id)
            continue
        if selected_node.role in _handle_roles and selected_node.parent_id:
            show_handles_for.add(selected_node.parent_id)
    best: VectorPointPickHit | None = None
    node: Node
    for node in nodes.values():
        heightfield: Heightfield | None = node.heightfield
        if heightfield is None:
            continue
        if not node_effectively_visible(nodes, node.id):
            continue
        hf_world: Matrix = world_matrix(nodes, node.id)
        layer: Node
        for layer in ordered_child_nodes(nodes, node.id):
            if layer.vector_layer is None:
                continue
            if not vector_layer_is_linked(heightfield, layer.id):
                continue
            if not node_effectively_visible(nodes, layer.id):
                continue
            plane_y: float = vector_layer_plane_y(nodes, layer.id, node.id)
            shape: Node
            for shape in ordered_child_nodes(nodes, layer.id):
                if shape.vector_shape is None:
                    continue
                if not node_effectively_visible(nodes, shape.id):
                    continue
                entry: tuple[str, float, float]
                for entry in vector_point_entries(nodes, shape.id, node.id):
                    point_id: str
                    px: float
                    pz: float
                    point_id, px, pz = entry
                    if not node_effectively_visible(nodes, point_id):
                        continue
                    cube_size: float = cube_size_at_hf_local(
                        camera,
                        hf_world,
                        px,
                        plane_y,
                        pz,
                        viewport_height_px,
                    )
                    local_bounds: BoundingBox = point_cube_local_bounds(
                        px, plane_y, pz, cube_size
                    )
                    world_bounds: BoundingBox = transform_bounding_box(
                        local_bounds, hf_world
                    )
                    hit: RayCollision = get_ray_collision_box(
                        ray, world_bounds
                    )
                    if hit.hit:
                        best = _consider_cube_hit(
                            best,
                            node_id=point_id,
                            distance=float(hit.distance),
                            is_handle=False,
                            nodes=nodes,
                        )
                    if point_id not in show_handles_for:
                        continue
                    role: NodeRole
                    for role in _handle_roles:
                        handle: Node | None = child_with_role(
                            nodes, point_id, role
                        )
                        if handle is None:
                            continue
                        if not node_effectively_visible(nodes, handle.id):
                            continue
                        local = node_hf_local_position(
                            nodes, handle.id, node.id
                        )
                        hx: float = float(local.x)
                        hz: float = float(local.z)
                        handle_size: float = cube_size_at_hf_local(
                            camera,
                            hf_world,
                            hx,
                            plane_y,
                            hz,
                            viewport_height_px,
                        )
                        handle_bounds: BoundingBox = point_cube_local_bounds(
                            hx, plane_y, hz, handle_size
                        )
                        handle_world: BoundingBox = transform_bounding_box(
                            handle_bounds, hf_world
                        )
                        handle_hit: RayCollision = get_ray_collision_box(
                            ray, handle_world
                        )
                        if not handle_hit.hit:
                            continue
                        best = _consider_cube_hit(
                            best,
                            node_id=handle.id,
                            distance=float(handle_hit.distance),
                            is_handle=True,
                            nodes=nodes,
                        )
    return best


def pick_nearest_vector_stroke(
    nodes: dict[str, Node],
    ray: Ray,
    camera: Camera3D,
    viewport_height_px: float,
    selected_ids: Sequence[str],
) -> VectorStrokePickHit | None:
    """pick nearest outline under the active overlay layer

    scoped to the selected vector layer (and its shapes) so siblings can be
    selected; returns none when no vector layer is in the selection
    """
    best: VectorStrokePickHit | None = None
    node: Node
    for node in nodes.values():
        heightfield: Heightfield | None = node.heightfield
        if heightfield is None:
            continue
        if not node_effectively_visible(nodes, node.id):
            continue
        layer_id: str | None = selected_vector_layer_id(
            nodes, node.id, selected_ids
        )
        if layer_id is None:
            continue
        if not vector_layer_is_linked(heightfield, layer_id):
            continue
        if not node_effectively_visible(nodes, layer_id):
            continue
        layer: Node | None = nodes.get(layer_id)
        if layer is None or layer.vector_layer is None:
            continue
        hf_world: Matrix = world_matrix(nodes, node.id)
        plane_y: float = vector_layer_plane_y(nodes, layer_id, node.id)
        hit_xz: tuple[float, float] | None = ray_hit_hf_plane_xz(
            ray, hf_world, plane_y
        )
        if hit_xz is None:
            continue
        px: float
        pz: float
        px, pz = hit_xz
        distance_to_hf: float = vector3_distance(
            camera.position, matrix_translation(hf_world)
        )
        line_radius: float = overlay_radius_for_camera(
            camera, distance_to_hf, viewport_height_px, overlay_line_pixels
        )
        pick_radius: float = max(line_radius * 3.0, 1.0)
        translation: Vector3 = matrix_translation(hf_world)
        ray_dist: float = vector3_distance(
            camera.position,
            Vector3(
                translation.x + px,
                translation.y + plane_y,
                translation.z + pz,
            ),
        )
        shape: Node
        for shape in ordered_child_nodes(nodes, layer_id):
            if shape.vector_shape is None:
                continue
            if not node_effectively_visible(nodes, shape.id):
                continue
            poly: tuple[list[tuple[float, float]], bool] | None = (
                shape_polyline_points(nodes, shape, node.id, densify=True)
            )
            if poly is None:
                continue
            points: list[tuple[float, float]]
            closed: bool
            points, closed = poly
            dist_xz: float = polyline_distance_xz(
                px, pz, points, closed=closed
            )
            if dist_xz > pick_radius:
                continue
            rank: float = ray_dist + dist_xz
            if best is not None and rank >= best.distance:
                continue
            best = VectorStrokePickHit(
                shape_id=shape.id,
                distance=rank,
                point_id=nearest_point_id_on_shape(
                    nodes, shape.id, node.id, px, pz
                ),
            )
    return best


def point_belongs_to_shape(
    nodes: dict[str, Node], point_id: str, shape_id: str
) -> bool:
    """true when the node is under the shape (point or handle)"""
    return find_vector_shape_ancestor(nodes, point_id) == shape_id
