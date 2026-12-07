"""shared size for road polyline vertex cubes (draw and pick)"""

from __future__ import annotations

from pyray import Camera3D, Matrix

from builder.heightfield.vector.overlay_scale import cube_size_at_hf_local


def vertex_cube_draw_size_at(
    camera: Camera3D,
    hf_world: Matrix,
    local_x: float,
    plane_y: float,
    local_z: float,
    viewport_height_px: float,
) -> float:
    """cube edge: 4× stroke width on screen at this vertex"""
    return cube_size_at_hf_local(
        camera, hf_world, local_x, plane_y, local_z, viewport_height_px
    )


def vertex_pick_radius_at(
    camera: Camera3D,
    hf_world: Matrix,
    local_x: float,
    plane_y: float,
    local_z: float,
    viewport_height_px: float,
) -> float:
    """xz pick radius matching half the drawn cube edge"""
    return 0.5 * vertex_cube_draw_size_at(
        camera,
        hf_world,
        local_x,
        plane_y,
        local_z,
        viewport_height_px,
    )
