"""viewport overlays for road sections polylines"""

from __future__ import annotations

from collections.abc import Sequence

from pyray import (
    Camera3D,
    Color,
    Matrix,
    ffi,
    matrix_to_float_v,
    rl_mult_matrixf,
    rl_pop_matrix,
    rl_push_matrix,
)

from builder.heightfield.gpu.heightfield_gpu import (
    HeightfieldGpuState,
    line_height_drape_for_overlay,
)
from builder.heightfield.heightfield_types import (
    Heightfield,
    RoadSectionsHeightSource,
    heightfield_layout,
)
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.road_sections.fit import (
    FittedPiece,
    fit_polyline_pieces,
    fitted_centerline_xz,
)
from builder.heightfield.road_sections.part_catalog import (
    RoadKit,
    RoadPartsCatalog,
)
from builder.heightfield.road_sections.road_sections_types import (
    RoadEndpointRef,
    RoadPiecePlacement,
    RoadPolyline,
    RoadUsageGroupRecipe,
    polyline_by_id,
)
from builder.heightfield.vector.coords import (
    node_hf_local_position,
    ordered_child_nodes,
)
from builder.heightfield.vector.overlay import draw_polyline_flat, draw_polyline_shadow
from builder.heightfield.vector.overlay_scale import (
    cube_size_at_hf_local,
    overlay_line_pixels,
    shadow_line_pixels,
)
from builder.heightfield.vector.work_plane_point import draw_work_plane_point
from builder.scene.scene_types import Node
from builder.scene.transforms import world_matrix
from builder.scene.visibility import node_effectively_visible
from builder.view.line_shader import (
    LineBatch,
    LineHeightDrape,
    LineMeshCache,
    LineShader,
    clear_line_batch,
    draw_split_line_mesh_cache,
    flush_line_batch,
    line_shadow_depth_bias,
    sync_split_line_mesh_cache,
)

# stable palette by osm/gtt usage; unknown falls back to white-ish
_usage_overlay_colors: dict[str, Color] = {
    "provincial": Color(220, 40, 40, 255),
    "primary": Color(240, 80, 60, 255),
    "trunk": Color(255, 120, 40, 255),
    "secondary": Color(255, 180, 50, 255),
    "tertiary": Color(255, 220, 80, 255),
    "residential": Color(120, 200, 255, 255),
    "living_street": Color(160, 210, 255, 255),
    "unclassified": Color(180, 180, 200, 255),
    "service": Color(140, 140, 160, 255),
    "track": Color(160, 120, 60, 255),
    "trackunclassified": Color(140, 110, 70, 255),
    "softtrack": Color(180, 150, 90, 255),
    "dirtroad": Color(200, 140, 80, 255),
    "footway": Color(80, 220, 140, 255),
    "path": Color(60, 200, 120, 255),
    "pedestrian": Color(100, 240, 180, 255),
    "cycleway": Color(80, 160, 255, 255),
    "bridleway": Color(180, 100, 200, 255),
    "steps": Color(220, 80, 200, 255),
}
_default_usage_color: Color = Color(220, 220, 220, 255)
_selected_line_color: Color = Color(255, 255, 255, 255)
_selected_line_pixels: float = overlay_line_pixels * 1.75


def usage_overlay_color(usage: str) -> Color:
    """overlay color for a road usage class"""
    return _usage_overlay_colors.get(usage, _default_usage_color)


def road_sections_layer_index(
    heightfield: Heightfield, layer_node_id: str
) -> int | None:
    """edit-layer index of the RoadSectionsHeightSource for this layer, if any"""
    layer_index: int
    edit = None
    for layer_index, edit in enumerate(heightfield.edit_layers):
        match edit.height:
            case RoadSectionsHeightSource(layer_node_id=source_id) if (
                source_id == layer_node_id
            ):
                return layer_index
            case _:
                pass
    return None


def road_sections_layer_is_linked(
    heightfield: Heightfield, layer_node_id: str
) -> bool:
    """true if an edit layer references this road sections layer node"""
    return road_sections_layer_index(heightfield, layer_node_id) is not None


def find_road_sections_layer_ancestor(
    nodes: dict[str, Node], node_id: str
) -> str | None:
    """walk parents to the nearest road sections layer id"""
    current_id: str | None = node_id
    while current_id is not None:
        node: Node | None = nodes.get(current_id)
        if node is None:
            return None
        if node.road_sections_layer is not None:
            return current_id
        current_id = node.parent_id
    return None


def selected_road_sections_layer_id(
    nodes: dict[str, Node],
    heightfield_group_id: str,
    selected_ids: Sequence[str],
) -> str | None:
    """road sections layer under this heightfield touched by selection"""
    selected_id: str
    for selected_id in selected_ids:
        layer_id: str | None = find_road_sections_layer_ancestor(
            nodes, selected_id
        )
        if layer_id is None:
            continue
        layer: Node | None = nodes.get(layer_id)
        if layer is None or layer.parent_id != heightfield_group_id:
            continue
        return layer_id
    return None


def road_sections_plane_y(
    nodes: dict[str, Node], layer_id: str, heightfield_group_id: str
) -> float:
    """work-plane height from the road sections layer in hf-local space"""
    return float(
        node_hf_local_position(nodes, layer_id, heightfield_group_id).y
    )


def selected_usage_group_ids(
    nodes: dict[str, Node],
    layer_id: str,
    selected_ids: Sequence[str],
) -> set[str] | None:
    """usage group ids that get draped shadows, or none for flat-only overlay

    flat polylines and pick show every effectively-visible usage under the
    active layer; hide groups via node.visible instead of selection
    """
    usage_ids: set[str] = set()
    selected_id: str
    for selected_id in selected_ids:
        if find_road_sections_layer_ancestor(nodes, selected_id) != layer_id:
            continue
        node: Node | None = nodes.get(selected_id)
        if node is None:
            continue
        if node.road_usage_group is not None:
            usage_ids.add(selected_id)
    if usage_ids:
        return usage_ids
    return None


def polyline_xz_points(polyline: RoadPolyline) -> list[tuple[float, float]]:
    """copy compact polyline points for vector shadow helpers"""
    return [(float(x), float(z)) for x, z in polyline.points]


def draw_usage_group_polylines(
    batch: LineBatch,
    group: RoadUsageGroupRecipe,
    plane_y: float,
    thickness_px: float,
    *,
    selected_polyline_ids: set[str] | None = None,
    omit_polyline_ids: set[str] | None = None,
    line_color: Color | None = None,
) -> None:
    """queue every polyline for one usage group, colored by usage"""
    color: Color = (
        line_color if line_color is not None else usage_overlay_color(group.usage)
    )
    selected: set[str] = selected_polyline_ids or set()
    omit: set[str] = omit_polyline_ids or set()
    polyline: RoadPolyline
    for polyline in group.polylines:
        if polyline.id in omit or polyline.id in selected:
            continue
        draw_polyline_flat(
            batch,
            polyline_xz_points(polyline),
            False,
            plane_y,
            thickness_px,
            color,
        )
    for polyline in group.polylines:
        if polyline.id in omit or polyline.id not in selected:
            continue
        draw_polyline_flat(
            batch,
            polyline_xz_points(polyline),
            False,
            plane_y,
            _selected_line_pixels,
            _selected_line_color,
        )


def draw_polyline_flat_selected(
    batch: LineBatch,
    polyline: RoadPolyline,
    plane_y: float,
) -> None:
    """queue one selected polyline on the work plane (live drag path)"""
    draw_polyline_flat(
        batch,
        polyline_xz_points(polyline),
        False,
        plane_y,
        _selected_line_pixels,
        _selected_line_color,
    )


def endpoint_is_selected(
    selected_endpoints: Sequence[RoadEndpointRef],
    polyline_id: str,
    vertex_index: int,
) -> bool:
    """true if this vertex is in the endpoint selection"""
    endpoint: RoadEndpointRef
    for endpoint in selected_endpoints:
        if (
            endpoint.polyline_id == polyline_id
            and endpoint.vertex_index == vertex_index
        ):
            return True
    return False


def draw_selected_polyline_vertices(
    group: RoadUsageGroupRecipe,
    plane_y: float,
    selected_polyline_ids: set[str],
    selected_endpoints: Sequence[RoadEndpointRef],
    camera: Camera3D,
    hf_world: Matrix,
    viewport_height_px: float,
) -> None:
    """draw work-plane point cubes for every vertex on selected polylines"""
    polyline: RoadPolyline
    for polyline in group.polylines:
        if polyline.id not in selected_polyline_ids:
            continue
        vertex_index: int
        for vertex_index, (x, z) in enumerate(polyline.points):
            selected: bool = endpoint_is_selected(
                selected_endpoints, polyline.id, vertex_index
            )
            draw_work_plane_point(
                x,
                plane_y,
                z,
                cube_size_at_hf_local(
                    camera, hf_world, x, plane_y, z, viewport_height_px
                ),
                selected=selected,
            )


def fitted_pieces_for_polyline(
    group: RoadUsageGroupRecipe,
    polyline: RoadPolyline,
    road_parts: RoadPartsCatalog,
) -> list[FittedPiece]:
    """placements when present, otherwise a live fit for shadow preview"""
    placed: list[RoadPiecePlacement] = [
        placement
        for placement in group.placements
        if placement.polyline_id == polyline.id
    ]
    if placed:
        return [
            FittedPiece(
                stem=placement.stem,
                x=placement.x,
                z=placement.z,
                yaw_deg=placement.yaw_deg,
                roll_deg=placement.roll_deg,
            )
            for placement in placed
        ]
    road_parts.ensure_loaded()
    kit: RoadKit | None = road_parts.kits.get(group.kit)
    if kit is None:
        return []
    return fit_polyline_pieces(
        list(polyline.points),
        kit,
        length_for_stem=road_parts.length_for_stem,
        snaps_for_stem=road_parts.snaps_for_stem,
    )


def shadow_centerline_for_polyline(
    group: RoadUsageGroupRecipe,
    polyline: RoadPolyline,
    road_parts: RoadPartsCatalog,
    *,
    step_m: float = 2.0,
) -> list[tuple[float, float]]:
    """fit centerline xz for draping; falls back to authored polyline"""
    pieces: list[FittedPiece] = fitted_pieces_for_polyline(
        group, polyline, road_parts
    )
    if pieces:
        return fitted_centerline_xz(
            pieces,
            length_for_stem=road_parts.length_for_stem,
            corner_for_stem=road_parts.corner_for_stem,
            snaps_for_stem=road_parts.snaps_for_stem,
            step_m=step_m,
        )
    return polyline_xz_points(polyline)


def draw_usage_group_shadows(
    batch: LineBatch,
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    group: RoadUsageGroupRecipe,
    size_x: float,
    size_z: float,
    thickness_px: float,
    *,
    road_parts: RoadPartsCatalog,
    omit_polyline_ids: set[str] | None = None,
    only_polyline_ids: set[str] | None = None,
    gpu_drape: bool = True,
    below_layer_index: int | None = None,
    line_color: Color | None = None,
) -> None:
    """queue fit-centerline xz; y from below-layer gpu composite at draw"""
    color: Color = (
        line_color if line_color is not None else usage_overlay_color(group.usage)
    )
    omit: set[str] = omit_polyline_ids or set()
    only: set[str] | None = only_polyline_ids
    polyline: RoadPolyline
    for polyline in group.polylines:
        if only is not None and polyline.id not in only:
            continue
        if polyline.id in omit:
            continue
        points: list[tuple[float, float]] = shadow_centerline_for_polyline(
            group, polyline, road_parts
        )
        if len(points) < 2:
            continue
        draw_polyline_shadow(
            batch,
            catalog,
            heightfield,
            points,
            False,
            size_x,
            size_z,
            thickness_px,
            0.0,
            color,
            below_layer_index=below_layer_index,
            gpu_drape=gpu_drape,
        )


def draw_polyline_shadow_authored(
    batch: LineBatch,
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    polyline: RoadPolyline,
    group: RoadUsageGroupRecipe,
    size_x: float,
    size_z: float,
    *,
    gpu_drape: bool = True,
    below_layer_index: int | None = None,
) -> None:
    """queue authored polyline xz — live vertex-drag path"""
    points: list[tuple[float, float]] = polyline_xz_points(polyline)
    if len(points) < 2:
        return
    draw_polyline_shadow(
        batch,
        catalog,
        heightfield,
        points,
        False,
        size_x,
        size_z,
        shadow_line_pixels,
        0.0,
        usage_overlay_color(group.usage),
        below_layer_index=below_layer_index,
        gpu_drape=gpu_drape,
    )


def live_polylines_for_layer(
    nodes: dict[str, Node],
    layer_id: str,
    live_polyline_ids: set[str],
) -> list[tuple[RoadUsageGroupRecipe, RoadPolyline]]:
    """resolve live polyline ids under a road sections layer"""
    found: list[tuple[RoadUsageGroupRecipe, RoadPolyline]] = []
    shp: Node
    for shp in ordered_child_nodes(nodes, layer_id):
        if shp.road_shp is None:
            continue
        usage: Node
        for usage in ordered_child_nodes(nodes, shp.id):
            group: RoadUsageGroupRecipe | None = usage.road_usage_group
            if group is None:
                continue
            live_id: str
            for live_id in live_polyline_ids:
                polyline: RoadPolyline | None = polyline_by_id(group, live_id)
                if polyline is None:
                    continue
                found.append((group, polyline))
    return found


def road_overlay_content_sig(
    nodes: dict[str, Node],
    layer_id: str,
    usage_filter: set[str] | None,
    *,
    omit_polyline_ids: frozenset[str] = frozenset(),
    only_polyline_ids: frozenset[str] | None = None,
) -> tuple[tuple[str, str, int, int, int, int, int | None, tuple[str, ...]], ...]:
    """stable content fingerprint for drawn usage groups

    omit_polyline_ids: skip those points in the geometry hash so a live vertex
    drag does not rebuild the whole line mesh every frame
    only_polyline_ids: when set, hash only those polylines (shadow selection)
    """
    parts: list[
        tuple[str, str, int, int, int, int, int | None, tuple[str, ...]]
    ] = []
    shp: Node
    for shp in ordered_child_nodes(nodes, layer_id):
        if shp.road_shp is None:
            continue
        if not node_effectively_visible(nodes, shp.id):
            continue
        usage: Node
        for usage in ordered_child_nodes(nodes, shp.id):
            group: RoadUsageGroupRecipe | None = usage.road_usage_group
            if group is None:
                continue
            if usage_filter is not None and usage.id not in usage_filter:
                continue
            if not node_effectively_visible(nodes, usage.id):
                continue
            point_count: int = 0
            polyline_ids: list[str] = []
            geometry: list[tuple[str, tuple[tuple[float, float], ...]]] = []
            polyline: RoadPolyline
            for polyline in group.polylines:
                if (
                    only_polyline_ids is not None
                    and polyline.id not in only_polyline_ids
                ):
                    continue
                point_count += len(polyline.points)
                polyline_ids.append(polyline.id)
                if polyline.id in omit_polyline_ids:
                    continue
                geometry.append((polyline.id, polyline.points))
            # hash so in-place vertex moves invalidate the line mesh cache
            geometry_hash: int = hash(tuple(geometry))
            parts.append(
                (
                    usage.id,
                    group.usage,
                    len(group.polylines),
                    point_count,
                    len(group.placements),
                    geometry_hash,
                    usage.color_index,
                    tuple(polyline_ids),
                )
            )
    return tuple(parts)


def road_sections_shadow_cache_key(
    heightfield_group_id: str,
    layer_id: str,
    shadow_usage_ids: set[str] | None,
    plane_y: float,
    nodes: dict[str, Node],
    *,
    selected_polyline_ids: frozenset[str] = frozenset(),
    skip_shadows: bool = False,
) -> tuple[object, ...]:
    """shadow mesh key: usage targets + selected polyline geometry only"""
    shadow_sig: tuple[str, ...] | None = (
        None if shadow_usage_ids is None else tuple(sorted(shadow_usage_ids))
    )
    selected_sig: tuple[str, ...] = tuple(sorted(selected_polyline_ids))
    return (
        heightfield_group_id,
        layer_id,
        shadow_sig,
        float(plane_y),
        road_overlay_content_sig(
            nodes,
            layer_id,
            None,
            only_polyline_ids=selected_polyline_ids,
        ),
        selected_sig,
        skip_shadows,
    )


def road_sections_flat_cache_key(
    heightfield_group_id: str,
    layer_id: str,
    plane_y: float,
    nodes: dict[str, Node],
    *,
    omit_polyline_ids: frozenset[str] = frozenset(),
) -> tuple[object, ...]:
    """flat mesh key: geometry + live-omit only (not polyline selection)"""
    return (
        heightfield_group_id,
        layer_id,
        float(plane_y),
        road_overlay_content_sig(
            nodes,
            layer_id,
            None,
            omit_polyline_ids=omit_polyline_ids,
        ),
        tuple(sorted(omit_polyline_ids)),
    )


def road_sections_overlay_cache_key(
    heightfield_group_id: str,
    layer_id: str,
    shadow_usage_ids: set[str] | None,
    plane_y: float,
    nodes: dict[str, Node],
    selected_polyline_ids: frozenset[str] = frozenset(),
    *,
    omit_polyline_ids: frozenset[str] = frozenset(),
    skip_shadows: bool = False,
) -> tuple[object, ...]:
    """alias for shadow key (omit ignored; kept for tests)"""
    _ = omit_polyline_ids
    return road_sections_shadow_cache_key(
        heightfield_group_id,
        layer_id,
        shadow_usage_ids,
        plane_y,
        nodes,
        selected_polyline_ids=selected_polyline_ids,
        skip_shadows=skip_shadows,
    )


def draw_road_sections_overlays(
    catalog: HeightmapCatalog,
    nodes: dict[str, Node],
    heightfield_group: Node,
    line_shader: LineShader,
    line_batch: LineBatch,
    line_mesh_cache: LineMeshCache,
    selected_ids: Sequence[str] = (),
    selected_polyline_ids: Sequence[str] = (),
    selected_endpoints: Sequence[RoadEndpointRef] = (),
    *,
    node_colors: dict[str, Color | None],
    camera: Camera3D | None = None,
    viewport_height_px: float = 1.0,
    road_parts: RoadPartsCatalog | None = None,
    live_polyline_ids: Sequence[str] = (),
    skip_shadows: bool = False,
    heightfield_gpu: HeightfieldGpuState | None = None,
) -> None:
    """draw path overlays for the selected road sections layer

    selection highlight is live; only live-drag polylines are omitted from the
    flat mesh. draped shadows cover selected polylines only
    """
    heightfield: Heightfield | None = heightfield_group.heightfield
    if heightfield is None:
        return
    if not node_effectively_visible(nodes, heightfield_group.id):
        return
    selected_layer_id: str | None = selected_road_sections_layer_id(
        nodes, heightfield_group.id, selected_ids
    )
    if selected_layer_id is None:
        return
    if not node_effectively_visible(nodes, selected_layer_id):
        return
    layer: Node | None = nodes.get(selected_layer_id)
    if (
        layer is None
        or layer.road_sections_layer is None
        or not road_sections_layer_is_linked(heightfield, layer.id)
    ):
        return
    plane_y: float = road_sections_plane_y(
        nodes, layer.id, heightfield_group.id
    )
    shadow_usage_ids: set[str] | None = selected_usage_group_ids(
        nodes, layer.id, selected_ids
    )
    layout = heightfield_layout(heightfield)
    size_x: float = layout.size_x
    size_z: float = layout.size_z
    hf_world: Matrix = world_matrix(nodes, heightfield_group.id)
    selected_poly_set: set[str] = set(selected_polyline_ids)
    live_poly_set: set[str] = set(live_polyline_ids)
    omit_frozen: frozenset[str] = frozenset(live_poly_set)
    sections_index: int | None = road_sections_layer_index(
        heightfield, layer.id
    )
    use_gpu_drape: bool = heightfield_gpu is not None
    shadow_drape: LineHeightDrape | None = None
    if (
        use_gpu_drape
        and heightfield_gpu is not None
        and not skip_shadows
        and shadow_usage_ids is not None
    ):
        shadow_drape = line_height_drape_for_overlay(
            heightfield_gpu,
            catalog,
            heightfield_group.id,
            heightfield,
            sections_index,
        )
    flat_key: tuple[object, ...] = road_sections_flat_cache_key(
        heightfield_group.id,
        layer.id,
        plane_y,
        nodes,
        omit_polyline_ids=omit_frozen,
    )
    # freeze shadows during live drag so point moves do not rebuild every frame
    need_shadow: bool = False
    sync_shadow_key: object
    if live_poly_set:
        sync_shadow_key = (
            line_mesh_cache.shadow_key
            if line_mesh_cache.shadow_key is not None
            else ()
        )
    else:
        shadow_key: tuple[object, ...] = road_sections_shadow_cache_key(
            heightfield_group.id,
            layer.id,
            shadow_usage_ids,
            plane_y,
            nodes,
            selected_polyline_ids=frozenset(selected_poly_set),
            skip_shadows=skip_shadows,
        )
        need_shadow = line_mesh_cache.shadow_key != shadow_key
        sync_shadow_key = shadow_key
    need_flat: bool = line_mesh_cache.flat_key != flat_key
    if need_shadow or need_flat:
        shadow_batch: LineBatch = LineBatch()
        flat_batch: LineBatch = LineBatch()
        if need_shadow and (
            not skip_shadows
            and shadow_usage_ids is not None
            and selected_poly_set
            and road_parts is not None
        ):
            shp_shadow: Node
            for shp_shadow in ordered_child_nodes(nodes, layer.id):
                if shp_shadow.road_shp is None:
                    continue
                if not node_effectively_visible(nodes, shp_shadow.id):
                    continue
                usage_shadow: Node
                for usage_shadow in ordered_child_nodes(nodes, shp_shadow.id):
                    if usage_shadow.road_usage_group is None:
                        continue
                    if usage_shadow.id not in shadow_usage_ids:
                        continue
                    if not node_effectively_visible(nodes, usage_shadow.id):
                        continue
                    draw_usage_group_shadows(
                        shadow_batch,
                        catalog,
                        heightfield,
                        usage_shadow.road_usage_group,
                        size_x,
                        size_z,
                        shadow_line_pixels,
                        road_parts=road_parts,
                        only_polyline_ids=selected_poly_set,
                        gpu_drape=use_gpu_drape,
                        below_layer_index=sections_index,
                        line_color=node_colors.get(usage_shadow.id),
                    )
        if need_flat:
            shp: Node
            for shp in ordered_child_nodes(nodes, layer.id):
                if shp.road_shp is None:
                    continue
                if not node_effectively_visible(nodes, shp.id):
                    continue
                usage: Node
                for usage in ordered_child_nodes(nodes, shp.id):
                    if usage.road_usage_group is None:
                        continue
                    if not node_effectively_visible(nodes, usage.id):
                        continue
                    draw_usage_group_polylines(
                        flat_batch,
                        usage.road_usage_group,
                        plane_y,
                        overlay_line_pixels,
                        omit_polyline_ids=live_poly_set,
                        line_color=node_colors.get(usage.id),
                    )
        sync_split_line_mesh_cache(
            line_mesh_cache,
            sync_shadow_key,
            flat_key,
            shadow_batch,
            flat_batch,
        )
        clear_line_batch(line_batch)
    rl_push_matrix()
    rl_mult_matrixf(ffi.cast("float *", matrix_to_float_v(hf_world).v))
    draw_split_line_mesh_cache(
        line_mesh_cache, line_shader, shadow_drape=shadow_drape
    )
    if live_poly_set:
        live_pairs: list[tuple[RoadUsageGroupRecipe, RoadPolyline]] = (
            live_polylines_for_layer(nodes, layer.id, live_poly_set)
        )
        clear_line_batch(line_batch)
        group_live: RoadUsageGroupRecipe
        live_line: RoadPolyline
        for group_live, live_line in live_pairs:
            draw_polyline_shadow_authored(
                line_batch,
                catalog,
                heightfield,
                live_line,
                group_live,
                size_x,
                size_z,
                gpu_drape=use_gpu_drape,
                below_layer_index=sections_index,
            )
        flush_line_batch(
            line_batch,
            line_shader,
            depth_bias=line_shadow_depth_bias,
            height_drape=shadow_drape,
        )
        clear_line_batch(line_batch)
        for group_live, live_line in live_pairs:
            draw_polyline_flat_selected(line_batch, live_line, plane_y)
        flush_line_batch(line_batch, line_shader)
    highlight_ids: set[str] = selected_poly_set - live_poly_set
    if highlight_ids:
        clear_line_batch(line_batch)
        highlight_pairs: list[tuple[RoadUsageGroupRecipe, RoadPolyline]] = (
            live_polylines_for_layer(nodes, layer.id, highlight_ids)
        )
        sel_line: RoadPolyline
        for _, sel_line in highlight_pairs:
            draw_polyline_flat_selected(line_batch, sel_line, plane_y)
        flush_line_batch(line_batch, line_shader)
    if selected_poly_set and camera is not None:
        shp_ends: Node
        for shp_ends in ordered_child_nodes(nodes, layer.id):
            if shp_ends.road_shp is None:
                continue
            if not node_effectively_visible(nodes, shp_ends.id):
                continue
            usage_ends: Node
            for usage_ends in ordered_child_nodes(nodes, shp_ends.id):
                group_ends: RoadUsageGroupRecipe | None = (
                    usage_ends.road_usage_group
                )
                if group_ends is None:
                    continue
                if not node_effectively_visible(nodes, usage_ends.id):
                    continue
                draw_selected_polyline_vertices(
                    group_ends,
                    plane_y,
                    selected_poly_set,
                    selected_endpoints,
                    camera,
                    hf_world,
                    viewport_height_px,
                )
    rl_pop_matrix()
