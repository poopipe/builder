"""export heightfield tile meshes to binary fbx"""

from __future__ import annotations

import array
from pathlib import Path

from builder.heightfield.heightfield_types import (
    Heightfield,
    HeightfieldLayout,
    heightfield_layout,
)
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.sample import sample_height
from builder.io.ufbx_bridge import ExportMeshData, save_heightfield_fbx_via_bridge


def tile_mesh_name(tile_x: int, tile_z: int) -> str:
    """stable name for one exported heightfield tile"""
    return f"hf_tile_{tile_x}_{tile_z}"


def composite_layout_heights(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    layout: HeightfieldLayout,
) -> array.array[float]:
    """sample each layout vertex once into a dense south-first grid"""
    samples: array.array[float] = array.array("f")
    z: int
    x: int
    for z in range(layout.res_z):
        v: float = (
            0.0 if layout.res_z <= 1 else float(z) / float(layout.res_z - 1)
        )
        for x in range(layout.res_x):
            u: float = (
                0.0 if layout.res_x <= 1 else float(x) / float(layout.res_x - 1)
            )
            samples.append(sample_height(catalog, heightfield, u, v))
    return samples


def height_at(
    heights: array.array[float],
    res_x: int,
    res_z: int,
    x: int,
    z: int,
) -> float:
    """clamped sample from a dense layout-resolution grid"""
    cx: int = 0 if x < 0 else (res_x - 1 if x >= res_x else x)
    cz: int = 0 if z < 0 else (res_z - 1 if z >= res_z else z)
    return float(heights[cz * res_x + cx])


def build_tile_export_mesh_from_heights(
    heights: array.array[float],
    layout: HeightfieldLayout,
    tile_x: int,
    tile_z: int,
    shared_indices: list[int],
) -> ExportMeshData:
    """one tile from a precomposited height grid"""
    tile_verts: int = layout.tile_verts
    if tile_verts < 2:
        raise ValueError("tile_verts must be at least 2")
    step: int = tile_verts - 1
    cell: float = layout.spacing
    origin_i: int = tile_x * step
    origin_k: int = tile_z * step
    field_origin_x: float = -0.5 * layout.size_x
    field_origin_z: float = -0.5 * layout.size_z
    res_x: int = layout.res_x
    res_z: int = layout.res_z

    positions: list[float] = []
    normals: list[float] = []
    texcoords: list[float] = []
    local_z: int
    local_x: int
    for local_z in range(tile_verts):
        global_z: int = origin_k + local_z
        for local_x in range(tile_verts):
            global_x: int = origin_i + local_x
            y: float = height_at(heights, res_x, res_z, global_x, global_z)
            # builder y-up (x,y,z) → max rh z-up (-x,z,y); 180 yaw around z
            bx: float = field_origin_x + float(global_x) * cell
            bz: float = field_origin_z + float(global_z) * cell
            positions.extend([-bx, bz, y])
            left_x: int = global_x - 1 if global_x > 0 else 0
            right_x: int = global_x + 1 if global_x + 1 < res_x else res_x - 1
            down_z: int = global_z - 1 if global_z > 0 else 0
            up_z: int = global_z + 1 if global_z + 1 < res_z else res_z - 1
            h_l: float = height_at(heights, res_x, res_z, left_x, global_z)
            h_r: float = height_at(heights, res_x, res_z, right_x, global_z)
            h_d: float = height_at(heights, res_x, res_z, global_x, down_z)
            h_u: float = height_at(heights, res_x, res_z, global_x, up_z)
            span_x: float = cell * float(max(right_x - left_x, 1))
            span_z: float = cell * float(max(up_z - down_z, 1))
            nx: float = -(h_r - h_l) / span_x
            ny: float = 1.0
            nz: float = -(h_u - h_d) / span_z
            length: float = (nx * nx + ny * ny + nz * nz) ** 0.5
            if length > 1e-12:
                nx /= length
                ny /= length
                nz /= length
            normals.extend([-nx, nz, ny])
            u: float = (
                0.0 if res_x <= 1 else float(global_x) / float(res_x - 1)
            )
            v: float = (
                0.0 if res_z <= 1 else float(global_z) / float(res_z - 1)
            )
            texcoords.extend([1.0 - u, v])

    return ExportMeshData(
        name=tile_mesh_name(tile_x, tile_z),
        positions=positions,
        normals=normals,
        texcoords=texcoords,
        indices=shared_indices,
    )


def shared_tile_indices(tile_verts: int) -> list[int]:
    """triangle indices shared by every tile of the same vertex count"""
    step: int = tile_verts - 1
    indices: list[int] = []
    local_z: int
    local_x: int
    for local_z in range(step):
        for local_x in range(step):
            i0: int = local_z * tile_verts + local_x
            i1: int = i0 + 1
            i2: int = i0 + tile_verts
            i3: int = i2 + 1
            indices.extend([i0, i2, i1, i1, i2, i3])
    return indices


def build_heightfield_export_meshes(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
) -> list[ExportMeshData]:
    """all tiles for the heightfield layout (python path; tests / fallback)"""
    layout: HeightfieldLayout = heightfield_layout(heightfield)
    heights: array.array[float] = composite_layout_heights(
        catalog, heightfield, layout
    )
    indices: list[int] = shared_tile_indices(layout.tile_verts)
    meshes: list[ExportMeshData] = []
    tile_z: int
    tile_x: int
    for tile_z in range(layout.tiles_z):
        for tile_x in range(layout.tiles_x):
            meshes.append(
                build_tile_export_mesh_from_heights(
                    heights, layout, tile_x, tile_z, indices
                )
            )
    return meshes


def export_heightfield_fbx(
    catalog: HeightmapCatalog,
    heightfield: Heightfield,
    path: Path,
    *,
    ascii: bool = False,
    heights: array.array[float] | None = None,
) -> int:
    """write tiled heightfield meshes to path; returns mesh count

    heights: optional precomposited layout grid (res_x * res_z); cpu fill if omitted
    """
    layout: HeightfieldLayout = heightfield_layout(heightfield)
    if layout.tiles_x < 1 or layout.tiles_z < 1:
        raise ValueError("heightfield has no tiles to export")
    layout_heights: array.array[float]
    if heights is None:
        layout_heights = composite_layout_heights(catalog, heightfield, layout)
    else:
        expected: int = layout.res_x * layout.res_z
        if len(heights) != expected:
            raise ValueError(
                f"height grid length {len(heights)} != layout {expected}"
            )
        layout_heights = heights
    export_path: Path = path.resolve()
    export_path.parent.mkdir(parents=True, exist_ok=True)
    save_heightfield_fbx_via_bridge(
        export_path,
        layout_heights,
        layout.res_x,
        layout.res_z,
        layout.tile_verts,
        layout.tiles_x,
        layout.tiles_z,
        layout.spacing,
        layout.size_x,
        layout.size_z,
        ascii=ascii,
    )
    return layout.tiles_x * layout.tiles_z
