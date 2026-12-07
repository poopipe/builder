"""road polyline vertex handles and xz move gizmo"""

from __future__ import annotations

import unittest

from pyray import Camera3D, CameraProjection, Matrix, Vector3, matrix_identity

from builder.heightfield.road_sections.road_sections_types import (
    RoadEndpointRef,
    RoadPolyline,
    RoadUsageGroupRecipe,
)
from builder.heightfield.road_sections.vertex_gizmo import (
    EndpointStart,
    apply_endpoint_starts_delta,
    selection_centroid_xz,
    world_delta_to_hf_xz,
)
from builder.heightfield.road_sections.vertex_handle import (
    vertex_cube_draw_size_at,
    vertex_pick_radius_at,
)
from builder.heightfield.vector.overlay_scale import cube_size_at_hf_local


def _group(*polylines: RoadPolyline) -> RoadUsageGroupRecipe:
    return RoadUsageGroupRecipe(
        usage="secondary",
        kit="asf3",
        polylines=polylines,
    )


def _camera() -> Camera3D:
    camera: Camera3D = Camera3D()
    camera.position = Vector3(0.0, 100.0, 0.0)
    camera.target = Vector3(0.0, 0.0, 0.0)
    camera.up = Vector3(0.0, 0.0, 1.0)
    camera.fovy = 60.0
    camera.projection = CameraProjection.CAMERA_PERSPECTIVE
    return camera


class TestVertexHandleSize(unittest.TestCase):
    def test_matches_vector_cube_screen_size(self) -> None:
        camera: Camera3D = _camera()
        hf_world: Matrix = matrix_identity()
        viewport_height: float = 1440.0
        x: float = 10.0
        y: float = 0.0
        z: float = -5.0
        draw: float = vertex_cube_draw_size_at(
            camera, hf_world, x, y, z, viewport_height
        )
        pick: float = vertex_pick_radius_at(
            camera, hf_world, x, y, z, viewport_height
        )
        expected: float = cube_size_at_hf_local(
            camera, hf_world, x, y, z, viewport_height
        )
        self.assertAlmostEqual(draw, expected)
        self.assertAlmostEqual(pick, expected * 0.5)


class TestSelectionCentroid(unittest.TestCase):
    def test_single_endpoint(self) -> None:
        line = RoadPolyline(
            id="a",
            points=((0.0, 0.0), (10.0, 0.0), (10.0, 10.0)),
        )
        group = _group(line)
        xz = selection_centroid_xz(
            group, [RoadEndpointRef(polyline_id="a", vertex_index=1)]
        )
        self.assertEqual(xz, (10.0, 0.0))

    def test_two_endpoints_midpoint(self) -> None:
        line = RoadPolyline(
            id="a",
            points=((0.0, 0.0), (10.0, 0.0), (10.0, 20.0)),
        )
        group = _group(line)
        xz = selection_centroid_xz(
            group,
            [
                RoadEndpointRef(polyline_id="a", vertex_index=0),
                RoadEndpointRef(polyline_id="a", vertex_index=2),
            ],
        )
        self.assertIsNotNone(xz)
        assert xz is not None
        self.assertAlmostEqual(xz[0], 5.0)
        self.assertAlmostEqual(xz[1], 10.0)

    def test_empty_selection(self) -> None:
        group = _group(RoadPolyline(id="a", points=((0.0, 0.0), (1.0, 1.0))))
        self.assertIsNone(selection_centroid_xz(group, []))


class TestApplyEndpointDelta(unittest.TestCase):
    def test_moves_one_endpoint(self) -> None:
        line = RoadPolyline(
            id="a",
            points=((0.0, 0.0), (10.0, 0.0)),
        )
        group = _group(line)
        updated = apply_endpoint_starts_delta(
            group,
            [
                EndpointStart(
                    endpoint=RoadEndpointRef(polyline_id="a", vertex_index=0),
                    x=0.0,
                    z=0.0,
                )
            ],
            3.0,
            -2.0,
        )
        self.assertEqual(updated.polylines[0].points[0], (3.0, -2.0))
        self.assertEqual(updated.polylines[0].points[1], (10.0, 0.0))

    def test_moves_two_endpoints_same_delta(self) -> None:
        line_a = RoadPolyline(
            id="a",
            points=((0.0, 0.0), (10.0, 0.0)),
        )
        line_b = RoadPolyline(
            id="b",
            points=((5.0, 5.0), (15.0, 5.0)),
        )
        group = _group(line_a, line_b)
        updated = apply_endpoint_starts_delta(
            group,
            [
                EndpointStart(
                    endpoint=RoadEndpointRef(polyline_id="a", vertex_index=0),
                    x=0.0,
                    z=0.0,
                ),
                EndpointStart(
                    endpoint=RoadEndpointRef(polyline_id="b", vertex_index=1),
                    x=15.0,
                    z=5.0,
                ),
            ],
            2.0,
            4.0,
        )
        self.assertEqual(updated.polylines[0].points[0], (2.0, 4.0))
        self.assertEqual(updated.polylines[0].points[1], (10.0, 0.0))
        self.assertEqual(updated.polylines[1].points[0], (5.0, 5.0))
        self.assertEqual(updated.polylines[1].points[1], (17.0, 9.0))


class TestWorldDeltaToHfXz(unittest.TestCase):
    def test_identity_keeps_xz(self) -> None:
        identity: Matrix = matrix_identity()
        dx: float
        dz: float
        dx, dz = world_delta_to_hf_xz(Vector3(3.0, 9.0, -2.0), identity)
        self.assertAlmostEqual(dx, 3.0)
        self.assertAlmostEqual(dz, -2.0)


if __name__ == "__main__":
    unittest.main()
