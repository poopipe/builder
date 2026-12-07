"""create and edit vector layers / shapes under a heightfield"""

from __future__ import annotations

from dataclasses import replace
from math import hypot, sqrt
from pathlib import Path

from pyray import Transform, Vector3

from builder.generators.param_types import BoolParam, FloatParam
from builder.heightfield.heightfield_types import (
    HeightEditLayer,
    Heightfield,
    HeightLayerSource,
    VectorHeightSource,
    VectorRoadHeightSource,
    VectorSculptHeightSource,
)
from builder.heightfield.heightmap_catalog import HeightmapCatalog, HeightmapId
from builder.heightfield.paint import create_paint_heightmap, paint_resolution_for_heightfield
from builder.heightfield.vector.circle import CircleShapeParams
from builder.heightfield.vector.polyline import PolylineShapeParams
from builder.heightfield.vector.rectangle import (
    rectangle_corners,
    shape_local_path_point_xz,
)
from builder.heightfield.vector.registry import (
    default_vector_shape_params,
    get_vector_shape_spec,
)
from builder.heightfield.vector.vector_types import (
    VectorLayerRecipe,
    VectorShapeRecipe,
)
from builder.path.points import (
    child_with_role,
    default_handle_length,
    handle_offset_along,
    make_path_handle,
    make_path_point,
    ordered_path_points,
)
from builder.scene.clone import clone_subtrees, copy_transform
from builder.scene.ids import new_node_id
from builder.scene.scene_types import Node, NodeRole, transform_at
from builder.scene.selection import subtree_ids

# cubic circle approximation: handle length = kappa * radius
circle_bezier_kappa: float = 4.0 * (sqrt(2.0) - 1.0) / 3.0


def default_shape_recipe(kind: str) -> VectorShapeRecipe:
    """build a default VectorShapeRecipe for a registered kind"""
    spec = get_vector_shape_spec(kind)
    return VectorShapeRecipe(
        kind=kind,
        apply_mode=spec.default_apply_mode,
        brush_kind="add",
        offset=FloatParam(0.5, label="Offset", step=0.25),
        intensity=FloatParam(1.0, label="Intensity", step=0.05),
        radius=FloatParam(
            4.0, label="Radius", step=0.25, minimum=0.1
        ),
        grade=FloatParam(
            1.0, label="Grade", step=0.05, minimum=0.0, maximum=1.0
        ),
        params=default_vector_shape_params(kind),
        enabled=True,
    )


def default_polyline_nodes(shape_id: str) -> list[Node]:
    """three-point open polyline spanning ~10 m"""
    h: float = default_handle_length
    nodes: list[Node] = []
    nodes.extend(
        make_path_point(
            shape_id,
            "Point 0",
            Vector3(-5.0, 0.0, 0.0),
            handle_out=Vector3(h, 0.0, 0.0),
        )
    )
    nodes.extend(
        make_path_point(
            shape_id,
            "Point 1",
            Vector3(0.0, 0.0, 2.5),
            handle_in=Vector3(-h, 0.0, 0.0),
            handle_out=Vector3(h, 0.0, 0.0),
        )
    )
    nodes.extend(
        make_path_point(
            shape_id,
            "Point 2",
            Vector3(5.0, 0.0, 0.0),
            handle_in=Vector3(-h, 0.0, 0.0),
        )
    )
    return nodes


def default_circle_nodes(shape_id: str) -> list[Node]:
    """center point for a circle (no handles)"""
    return make_path_point(shape_id, "Center", Vector3(0.0, 0.0, 0.0))


def default_rectangle_nodes(shape_id: str) -> list[Node]:
    """two opposite corners for a ~10 m square (no handles)"""
    nodes: list[Node] = []
    nodes.extend(
        make_path_point(shape_id, "Corner 0", Vector3(-5.0, 0.0, -5.0))
    )
    nodes.extend(
        make_path_point(shape_id, "Corner 1", Vector3(5.0, 0.0, 5.0))
    )
    return nodes


def default_points_for_kind(kind: str, shape_id: str) -> list[Node]:
    """default geometry points for a shape kind"""
    match kind:
        case "polyline":
            return default_polyline_nodes(shape_id)
        case "circle":
            return default_circle_nodes(shape_id)
        case "rectangle":
            return default_rectangle_nodes(shape_id)
        case _:
            return default_polyline_nodes(shape_id)


def append_vector_layer_nodes(
    heightfield: Heightfield,
    heightfield_group_id: str,
    source: HeightLayerSource,
    *,
    label: str,
    default_shape_kind: str,
) -> tuple[Heightfield, list[Node]]:
    """shared empty VectorLayer node; source already bound to layer id

    default_shape_kind retained for call-site compatibility; shapes are placed later
    """
    _ = default_shape_kind
    layer_id: str
    match source:
        case VectorHeightSource(layer_node_id=layer_node_id):
            layer_id = layer_node_id
        case VectorSculptHeightSource(layer_node_id=layer_node_id):
            layer_id = layer_node_id
        case VectorRoadHeightSource(layer_node_id=layer_node_id):
            layer_id = layer_node_id
        case _:
            raise TypeError("vector append requires a vector height source")
    layer_node: Node = Node(
        id=layer_id,
        parent_id=heightfield_group_id,
        transform=transform_at(Vector3(0.0, 0.0, 0.0)),
        mesh_id=None,
        vector_layer=VectorLayerRecipe(),
        name=label,
    )
    edit: HeightEditLayer = HeightEditLayer(name=label, height=source)
    updated: Heightfield = replace(
        heightfield,
        edit_layers=heightfield.edit_layers + (edit,),
    )
    return (updated, [layer_node])


def append_vector_edit_layer(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    heightfield_group_id: str,
    *,
    cache_dir: Path,
    label: str = "Vector",
    default_shape_kind: str = "polyline",
) -> tuple[Heightfield, list[Node]]:
    """create empty VectorLayer node + VectorHeightSource edit layer"""
    width: int
    height: int
    width, height = paint_resolution_for_heightfield(catalog, heightfield)
    heightmap_id: HeightmapId = create_paint_heightmap(
        catalog,
        label=f"{label} Raster",
        width=width,
        height=height,
        cache_dir=cache_dir,
    )
    layer_id: str = new_node_id()
    return append_vector_layer_nodes(
        heightfield,
        heightfield_group_id,
        VectorHeightSource(layer_node_id=layer_id, heightmap_id=heightmap_id),
        label=label,
        default_shape_kind=default_shape_kind,
    )


def append_vector_sculpt_edit_layer(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    heightfield_group_id: str,
    *,
    cache_dir: Path,
    label: str = "Vector Sculpt",
    default_shape_kind: str = "polyline",
) -> tuple[Heightfield, list[Node]]:
    """create empty VectorLayer + VectorSculptHeightSource edit layer"""
    width: int
    height: int
    width, height = paint_resolution_for_heightfield(catalog, heightfield)
    heightmap_id: HeightmapId = create_paint_heightmap(
        catalog,
        label=f"{label} Raster",
        width=width,
        height=height,
        cache_dir=cache_dir,
    )
    layer_id: str = new_node_id()
    return append_vector_layer_nodes(
        heightfield,
        heightfield_group_id,
        VectorSculptHeightSource(
            layer_node_id=layer_id, heightmap_id=heightmap_id
        ),
        label=label,
        default_shape_kind=default_shape_kind,
    )


def default_road_shape_recipe(kind: str) -> VectorShapeRecipe:
    """default shape recipe for a road layer (width + intensity; height from points)"""
    spec = get_vector_shape_spec(kind)
    return VectorShapeRecipe(
        kind=kind,
        apply_mode=spec.default_apply_mode,
        brush_kind="add",
        offset=FloatParam(0.0, label="Offset", step=0.25),
        intensity=FloatParam(1.0, label="Intensity", step=0.05),
        radius=FloatParam(
            8.0, label="Width", step=0.5, minimum=0.1
        ),
        grade=FloatParam(
            1.0, label="Grade", step=0.05, minimum=0.0, maximum=1.0
        ),
        params=default_vector_shape_params(kind),
        enabled=True,
    )


def append_vector_road_edit_layer(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    heightfield_group_id: str,
    *,
    cache_dir: Path,
    label: str = "Road",
    default_shape_kind: str = "polyline",
) -> tuple[Heightfield, list[Node]]:
    """create empty VectorLayer + VectorRoadHeightSource edit layer"""
    width: int
    height: int
    width, height = paint_resolution_for_heightfield(catalog, heightfield)
    heightmap_id: HeightmapId = create_paint_heightmap(
        catalog,
        label=f"{label} Raster",
        width=width,
        height=height,
        cache_dir=cache_dir,
    )
    coverage_id: HeightmapId = create_paint_heightmap(
        catalog,
        label=f"{label} Coverage",
        width=width,
        height=height,
        cache_dir=cache_dir,
    )
    layer_id: str = new_node_id()
    return append_vector_layer_nodes(
        heightfield,
        heightfield_group_id,
        VectorRoadHeightSource(
            layer_node_id=layer_id,
            heightmap_id=heightmap_id,
            coverage_id=coverage_id,
        ),
        label=label,
        default_shape_kind=default_shape_kind,
    )


def add_vector_shape(
    layer_node_id: str,
    kind: str,
    *,
    label: str | None = None,
    road: bool = False,
    translation: Vector3 | None = None,
) -> list[Node]:
    """create a shape node and default points under an existing vector layer"""
    shape_id: str = new_node_id()
    recipe: VectorShapeRecipe = (
        default_road_shape_recipe(kind)
        if road
        else default_shape_recipe(kind)
    )
    name: str = label if label is not None else get_vector_shape_spec(kind).label
    origin: Vector3 = (
        Vector3(0.0, 0.0, 0.0) if translation is None else translation
    )
    shape_node: Node = Node(
        id=shape_id,
        parent_id=layer_node_id,
        transform=transform_at(origin),
        mesh_id=None,
        vector_shape=recipe,
        name=name,
    )
    return [shape_node, *default_points_for_kind(kind, shape_id)]


def duplicate_vector_shape(
    nodes: dict[str, Node],
    shape_id: str,
    *,
    nudge_x: float = 10.0,
) -> list[Node] | None:
    """clone a shape subtree; nudge the new shape +nudge_x metres in local X"""
    shape: Node | None = nodes.get(shape_id)
    if shape is None or shape.vector_shape is None:
        return None
    clones: list[Node]
    new_roots: list[str]
    clones, new_roots = clone_subtrees(nodes, [shape_id])
    if not new_roots:
        return None
    new_root_id: str = new_roots[0]
    nudged: list[Node] = []
    clone: Node
    for clone in clones:
        if clone.id != new_root_id:
            nudged.append(clone)
            continue
        prior: Transform = copy_transform(clone.transform)
        translation: Vector3 = prior.translation
        nudged.append(
            replace(
                clone,
                transform=Transform(
                    Vector3(
                        float(translation.x) + float(nudge_x),
                        float(translation.y),
                        float(translation.z),
                    ),
                    prior.rotation,
                    prior.scale,
                ),
            )
        )
    return nudged


def shape_descendant_remove_ids(
    nodes: dict[str, Node], shape_id: str
) -> list[str]:
    """path_point children of shape (and their handles), excluding the shape"""
    remove_ids: list[str] = []
    point: Node
    for point in ordered_path_points(nodes, shape_id):
        remove_ids.extend(subtree_ids(nodes, [point.id]))
    return remove_ids


def closed_polyline_recipe(recipe: VectorShapeRecipe) -> VectorShapeRecipe:
    """same stamp params with kind polyline + closed"""
    return replace(
        recipe,
        kind="polyline",
        params=PolylineShapeParams(closed=BoolParam(True, label="Closed")),
    )


def circle_to_polyline_nodes(
    shape_id: str, center: Vector3, radius: float
) -> list[Node]:
    """four cubic knots approximating a circle in xz"""
    r: float = max(0.1, float(radius))
    k: float = circle_bezier_kappa * r
    cx: float = float(center.x)
    cy: float = float(center.y)
    cz: float = float(center.z)
    knots: list[tuple[str, Vector3, Vector3, Vector3]] = [
        (
            "Point 0",
            Vector3(cx + r, cy, cz),
            Vector3(0.0, 0.0, -k),
            Vector3(0.0, 0.0, k),
        ),
        (
            "Point 1",
            Vector3(cx, cy, cz + r),
            Vector3(k, 0.0, 0.0),
            Vector3(-k, 0.0, 0.0),
        ),
        (
            "Point 2",
            Vector3(cx - r, cy, cz),
            Vector3(0.0, 0.0, k),
            Vector3(0.0, 0.0, -k),
        ),
        (
            "Point 3",
            Vector3(cx, cy, cz - r),
            Vector3(-k, 0.0, 0.0),
            Vector3(k, 0.0, 0.0),
        ),
    ]
    nodes: list[Node] = []
    name: str
    position: Vector3
    handle_in: Vector3
    handle_out: Vector3
    for name, position, handle_in, handle_out in knots:
        nodes.extend(
            make_path_point(
                shape_id,
                name,
                position,
                handle_in=handle_in,
                handle_out=handle_out,
            )
        )
    return nodes


def rectangle_to_polyline_nodes(
    shape_id: str,
    corners: list[tuple[float, float]],
    *,
    y: float = 0.0,
) -> list[Node]:
    """four closed polyline knots with straight-edge handles"""
    if len(corners) < 4:
        return []
    nodes: list[Node] = []
    index: int
    for index in range(4):
        x: float
        z: float
        x, z = corners[index]
        prev_x: float
        prev_z: float
        next_x: float
        next_z: float
        prev_x, prev_z = corners[(index - 1) % 4]
        next_x, next_z = corners[(index + 1) % 4]
        in_dx: float = prev_x - x
        in_dz: float = prev_z - z
        out_dx: float = next_x - x
        out_dz: float = next_z - z
        in_len: float = hypot(in_dx, in_dz)
        out_len: float = hypot(out_dx, out_dz)
        in_handle: float = min(default_handle_length, in_len / 3.0)
        out_handle: float = min(default_handle_length, out_len / 3.0)
        handle_in: Vector3 = (
            handle_offset_along(Vector3(in_dx, 0.0, in_dz), in_handle)
            if in_len > 1e-8
            else Vector3(-default_handle_length, 0.0, 0.0)
        )
        handle_out: Vector3 = (
            handle_offset_along(Vector3(out_dx, 0.0, out_dz), out_handle)
            if out_len > 1e-8
            else Vector3(default_handle_length, 0.0, 0.0)
        )
        nodes.extend(
            make_path_point(
                shape_id,
                f"Point {index}",
                Vector3(x, y, z),
                handle_in=handle_in,
                handle_out=handle_out,
            )
        )
    return nodes


def convert_vector_shape_to_polyline(
    nodes: dict[str, Node], shape_id: str
) -> tuple[VectorShapeRecipe, list[str], list[Node]] | None:
    """in-place circle/rectangle → closed polyline geometry

    returns (new_recipe, remove_ids, add_nodes) or none when not convertible
    """
    shape: Node | None = nodes.get(shape_id)
    if shape is None or shape.vector_shape is None:
        return None
    recipe: VectorShapeRecipe = shape.vector_shape
    remove_ids: list[str] = shape_descendant_remove_ids(nodes, shape_id)
    new_recipe: VectorShapeRecipe = closed_polyline_recipe(recipe)
    add_nodes: list[Node]
    match recipe.kind:
        case "circle":
            match recipe.params:
                case CircleShapeParams() as circle_params:
                    points: list[Node] = ordered_path_points(nodes, shape_id)
                    center: Vector3 = (
                        points[0].transform.translation
                        if points
                        else Vector3(0.0, 0.0, 0.0)
                    )
                    add_nodes = circle_to_polyline_nodes(
                        shape_id,
                        center,
                        float(circle_params.radius.value),
                    )
                case _:
                    return None
        case "rectangle":
            local_xz: list[tuple[float, float]] = shape_local_path_point_xz(
                nodes, shape_id
            )
            corners: list[tuple[float, float]] | None = rectangle_corners(
                local_xz
            )
            if corners is None:
                return None
            corner_y: float = 0.0
            rect_points: list[Node] = ordered_path_points(nodes, shape_id)
            if rect_points:
                corner_y = float(rect_points[0].transform.translation.y)
            add_nodes = rectangle_to_polyline_nodes(
                shape_id, corners, y=corner_y
            )
        case _:
            return None
    if not add_nodes:
        return None
    return (new_recipe, remove_ids, add_nodes)


def append_polyline_point(
    nodes: dict[str, Node], shape_id: str
) -> list[Node]:
    """append one path_point with handles after the last, continuing the segment"""
    existing: list[Node] = ordered_path_points(nodes, shape_id)
    count: int = len(existing)
    x: float
    z: float
    direction: Vector3 = Vector3(16.0, 0.0, 0.0)
    if count == 0:
        x = 0.0
        z = 0.0
    elif count == 1:
        last = existing[-1].transform.translation
        x = float(last.x) + 16.0
        z = float(last.z)
        direction = Vector3(16.0, 0.0, 0.0)
    else:
        prev = existing[-2].transform.translation
        last = existing[-1].transform.translation
        dx: float = float(last.x) - float(prev.x)
        dz: float = float(last.z) - float(prev.z)
        x = float(last.x) + dx
        z = float(last.z) + dz
        direction = Vector3(dx, 0.0, dz)
    out_offset: Vector3 = handle_offset_along(direction)
    in_offset: Vector3 = handle_offset_along(
        Vector3(-float(direction.x), 0.0, -float(direction.z))
    )
    created: list[Node] = make_path_point(
        shape_id,
        f"Point {count}",
        Vector3(x, 0.0, z),
        handle_in=in_offset,
        handle_out=out_offset,
    )
    # ensure previous open endpoint has an out handle toward the new point
    extras: list[Node] = []
    if count >= 1:
        last_point: Node = existing[-1]
        if (
            child_with_role(nodes, last_point.id, NodeRole.path_handle_out)
            is None
        ):
            extras.append(
                make_path_handle(
                    last_point.id,
                    NodeRole.path_handle_out,
                    "Out",
                    out_offset,
                )
            )
    return extras + created


def delete_vector_points(
    nodes: dict[str, Node], point_ids: list[str]
) -> list[str]:
    """return point ids that are safe to delete (role path_point only)"""
    removable: list[str] = []
    point_id: str
    for point_id in point_ids:
        node: Node | None = nodes.get(point_id)
        if node is None:
            continue
        if node.role is NodeRole.path_point:
            removable.append(point_id)
    return removable


def strip_vector_sources_from_heightfield(
    heightfield: Heightfield,
    layer_node_ids: set[str],
) -> Heightfield:
    """drop edit layers whose vector source points at a removed layer node"""
    if not layer_node_ids:
        return heightfield
    kept: list[HeightEditLayer] = []
    layer: HeightEditLayer
    for layer in heightfield.edit_layers:
        match layer.height:
            case VectorHeightSource(layer_node_id=layer_node_id) if (
                layer_node_id in layer_node_ids
            ):
                continue
            case VectorSculptHeightSource(layer_node_id=layer_node_id) if (
                layer_node_id in layer_node_ids
            ):
                continue
            case VectorRoadHeightSource(layer_node_id=layer_node_id) if (
                layer_node_id in layer_node_ids
            ):
                continue
            case _:
                kept.append(layer)
    if len(kept) == len(heightfield.edit_layers):
        return heightfield
    return replace(heightfield, edit_layers=tuple(kept))
