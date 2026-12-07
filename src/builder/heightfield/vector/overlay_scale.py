"""screen-space scale helpers for vector overlays and handles"""

from __future__ import annotations

from math import radians, tan

from pyray import Camera3D, Matrix, Vector3, vector3_distance, vector3_transform

overlay_line_pixels: float = 3.0
shadow_line_pixels: float = 3.0
_min_camera_distance: float = 1e-3
_min_viewport_height_px: float = 1.0
# yellow vertex cube edge vs stroke width on screen
point_cube_stroke_multiple: float = 4.0


def metres_per_pixel_for_camera(
    camera: Camera3D,
    distance: float,
    viewport_height_px: float,
) -> float:
    """world metres covered by one screen pixel at the given distance"""
    safe_distance: float = max(float(distance), _min_camera_distance)
    safe_height: float = max(float(viewport_height_px), _min_viewport_height_px)
    return (
        2.0 * safe_distance * tan(radians(float(camera.fovy) * 0.5))
    ) / safe_height


def overlay_radius_for_camera(
    camera: Camera3D,
    distance: float,
    viewport_height_px: float,
    pixel_width: float,
) -> float:
    """world-space cylinder radius for a given screen-pixel width"""
    return 0.5 * float(pixel_width) * metres_per_pixel_for_camera(
        camera, distance, viewport_height_px
    )


def point_cube_size_for_camera(
    camera: Camera3D,
    distance: float,
    viewport_height_px: float,
    *,
    stroke_pixels: float = overlay_line_pixels,
    stroke_multiple: float = point_cube_stroke_multiple,
) -> float:
    """cube edge so the vertex is stroke_multiple × stroke width on screen

    pass distance from camera to the vertex (not the heightfield origin)
    """
    return (
        float(stroke_multiple)
        * float(stroke_pixels)
        * metres_per_pixel_for_camera(camera, distance, viewport_height_px)
    )


def cube_size_at_hf_local(
    camera: Camera3D,
    hf_world: Matrix,
    local_x: float,
    local_y: float,
    local_z: float,
    viewport_height_px: float,
) -> float:
    """yellow vertex cube edge at a heightfield-local point"""
    world: Vector3 = vector3_transform(
        Vector3(local_x, local_y, local_z), hf_world
    )
    return point_cube_size_for_camera(
        camera,
        vector3_distance(camera.position, world),
        viewport_height_px,
    )


def point_cube_size_for_line_radius(line_radius: float) -> float:
    """cube edge for a point-local line radius (4× stroke diameter)

    prefer point_cube_size_for_camera when the camera distance is known
    """
    # line_radius is half stroke width → 8× radius = 4× diameter
    return 8.0 * float(line_radius)
