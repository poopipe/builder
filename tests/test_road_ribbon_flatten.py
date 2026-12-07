"""road-sections ribbon flatten: surface_y (shadow height) + stroke densify"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pyray import Vector3

from builder.heightfield.heightfield_types import (
    HeightEditLayer,
    ProceduralHeightSource,
    ProceduralHeightType,
    RoadSectionsHeightSource,
    default_heightfield,
    heightfield_layout,
)
from builder.heightfield.heightmap_catalog import (
    HeightmapCatalog,
    materialize_heightmap_samples,
)
from builder.heightfield.paint import create_paint_heightmap
from builder.heightfield.sparse_height import get_sample, set_sample
from builder.heightfield.road_sections.rasterize import (
    rasterize_road_sections_layer,
    sparse_centerline_xz,
    sparse_grade_knots,
)
from builder.heightfield.road_sections.road_sections_types import (
    RoadPolyline,
    RoadSectionsLayerRecipe,
    RoadShpRecipe,
    RoadUsageGroupRecipe,
)
from builder.heightfield.vector.overlay import surface_y
from builder.scene.ids import new_node_id
from builder.scene.scene_types import Node, transform_at


class TestSparseCenterline(unittest.TestCase):
    def test_densifies_on_coarse_spacing(self) -> None:
        # 100 m east with dense verts; 32 m step → ~4 knots
        points: list[tuple[float, float]] = [
            (float(i), 0.0) for i in range(0, 101)
        ]
        knots = sparse_centerline_xz(points, 32.0)
        self.assertGreaterEqual(len(knots), 4)
        self.assertLessEqual(len(knots), 6)
        self.assertAlmostEqual(knots[0][0], 0.0)
        self.assertAlmostEqual(knots[-1][0], 100.0)
        xs: list[float] = [k[0] for k in knots[1:-1]]
        self.assertTrue(
            all(abs(x - round(x / 32.0) * 32.0) < 1e-6 for x in xs)
        )

    def test_grade_knots_sample_surface(self) -> None:
        points: list[tuple[float, float]] = [(0.0, 0.0), (100.0, 0.0)]

        def surface(x: float, _z: float) -> float:
            return x * 0.1

        knots = sparse_grade_knots(points, 32.0, surface)
        self.assertAlmostEqual(knots[0][2], 0.0)
        self.assertAlmostEqual(knots[-1][2], 10.0)


class TestRibbonRasterize(unittest.TestCase):
    def test_flatten_writes_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            heightmap_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            shp_id: str = new_node_id()
            usage_id: str = new_node_id()
            # dense verts across the field centerline
            noisy: list[tuple[float, float]] = [
                (float(i) - 48.0, 0.0) for i in range(0, 97)
            ]
            group = RoadUsageGroupRecipe(
                usage="primary",
                kit="asf1",
                polylines=(RoadPolyline(id="p0", points=tuple(noisy)),),
                ribbon_flatten=True,
            )
            heightfield = default_heightfield()
            updated = replace(
                heightfield,
                edit_layers=(
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=heightmap_id,
                            coverage_id=coverage_id,
                        ),
                    ),
                ),
            )
            nodes: dict[str, Node] = {
                "hf1": Node(
                    id="hf1",
                    parent_id=None,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    heightfield=updated,
                    name="Heightfield",
                ),
                layer_id: Node(
                    id=layer_id,
                    parent_id="hf1",
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_sections_layer=RoadSectionsLayerRecipe(),
                    name="Road Sections",
                ),
                shp_id: Node(
                    id=shp_id,
                    parent_id=layer_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_shp=RoadShpRecipe(source_path="x.shp"),
                    name="roads",
                ),
                usage_id: Node(
                    id=usage_id,
                    parent_id=shp_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_usage_group=group,
                    name="primary",
                ),
            }
            ok = rasterize_road_sections_layer(
                catalog,
                updated,
                nodes,
                layer_id,
                heightmap_id,
                coverage_id,
                layer_index=0,
            )
            self.assertTrue(ok)
            cov = catalog.buffers[coverage_id]
            self.assertGreater(max(materialize_heightmap_samples(cov)), 0.5)

    def test_no_flatten_leaves_coverage_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            heightmap_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            heightfield = default_heightfield()
            updated = replace(
                heightfield,
                edit_layers=(
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=heightmap_id,
                            coverage_id=coverage_id,
                        ),
                    ),
                ),
            )
            nodes: dict[str, Node] = {
                "hf1": Node(
                    id="hf1",
                    parent_id=None,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    heightfield=updated,
                    name="Heightfield",
                ),
                layer_id: Node(
                    id=layer_id,
                    parent_id="hf1",
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_sections_layer=RoadSectionsLayerRecipe(),
                    name="Road Sections",
                ),
            }
            set_sample(catalog.buffers[coverage_id], 0, 0, 1.0)
            ok = rasterize_road_sections_layer(
                catalog,
                updated,
                nodes,
                layer_id,
                heightmap_id,
                coverage_id,
                layer_index=0,
            )
            self.assertTrue(ok)
            self.assertEqual(
                max(materialize_heightmap_samples(catalog.buffers[coverage_id])),
                0.0,
            )

    def test_flatten_absolute_matches_shadow_surface_y(self) -> None:
        """ribbon stores the same height shadow draping would sample"""
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            heightmap_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            shp_id: str = new_node_id()
            usage_id: str = new_node_id()
            underlay_y: float = 42.5
            group = RoadUsageGroupRecipe(
                usage="primary",
                kit="asf1",
                polylines=(
                    RoadPolyline(
                        id="p0",
                        points=((-40.0, 0.0), (40.0, 0.0)),
                    ),
                ),
                ribbon_flatten=True,
            )
            heightfield = default_heightfield()
            updated = replace(
                heightfield,
                edit_layers=(
                    HeightEditLayer(
                        name="Underlay",
                        height=ProceduralHeightSource(
                            ProceduralHeightType.constant, underlay_y
                        ),
                    ),
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=heightmap_id,
                            coverage_id=coverage_id,
                        ),
                    ),
                ),
            )
            nodes: dict[str, Node] = {
                "hf1": Node(
                    id="hf1",
                    parent_id=None,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    heightfield=updated,
                    name="Heightfield",
                ),
                layer_id: Node(
                    id=layer_id,
                    parent_id="hf1",
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_sections_layer=RoadSectionsLayerRecipe(),
                    name="Road Sections",
                ),
                shp_id: Node(
                    id=shp_id,
                    parent_id=layer_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_shp=RoadShpRecipe(source_path="x.shp"),
                    name="roads",
                ),
                usage_id: Node(
                    id=usage_id,
                    parent_id=shp_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_usage_group=group,
                    name="primary",
                ),
            }
            ok = rasterize_road_sections_layer(
                catalog,
                updated,
                nodes,
                layer_id,
                heightmap_id,
                coverage_id,
                layer_index=1,
            )
            self.assertTrue(ok)
            layout = heightfield_layout(updated)
            expected: float = surface_y(
                catalog,
                updated,
                0.0,
                0.0,
                layout.size_x,
                layout.size_z,
                0.0,
                below_layer_index=1,
            )
            self.assertAlmostEqual(expected, underlay_y, places=4)
            cov = materialize_heightmap_samples(catalog.buffers[coverage_id])
            abs_h = materialize_heightmap_samples(
                catalog.buffers[heightmap_id]
            )
            matched: int = 0
            index: int
            for index, coverage in enumerate(cov):
                if coverage < 0.9:
                    continue
                # buffer stores premultiplied height (h*cov)
                self.assertAlmostEqual(
                    abs_h[index] / coverage, expected, places=4
                )
                matched += 1
            self.assertGreater(matched, 10)

    def test_premult_ribbon_no_trench_on_upsample(self) -> None:
        """bilinear sample between road and empty exterior must not pull toward 0"""
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            heightmap_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            shp_id: str = new_node_id()
            usage_id: str = new_node_id()
            underlay_y: float = 100.0
            group = RoadUsageGroupRecipe(
                usage="primary",
                kit="asf1",
                polylines=(
                    RoadPolyline(
                        id="p0",
                        points=((-40.0, 0.0), (40.0, 0.0)),
                    ),
                ),
                ribbon_flatten=True,
            )
            heightfield = default_heightfield()
            updated = replace(
                heightfield,
                edit_layers=(
                    HeightEditLayer(
                        name="Underlay",
                        height=ProceduralHeightSource(
                            ProceduralHeightType.constant, underlay_y
                        ),
                    ),
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=heightmap_id,
                            coverage_id=coverage_id,
                        ),
                    ),
                ),
            )
            nodes: dict[str, Node] = {
                "hf1": Node(
                    id="hf1",
                    parent_id=None,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    heightfield=updated,
                    name="Heightfield",
                ),
                layer_id: Node(
                    id=layer_id,
                    parent_id="hf1",
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_sections_layer=RoadSectionsLayerRecipe(),
                    name="Road Sections",
                ),
                shp_id: Node(
                    id=shp_id,
                    parent_id=layer_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_shp=RoadShpRecipe(source_path="x.shp"),
                    name="roads",
                ),
                usage_id: Node(
                    id=usage_id,
                    parent_id=shp_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_usage_group=group,
                    name="primary",
                ),
            }
            ok = rasterize_road_sections_layer(
                catalog,
                updated,
                nodes,
                layer_id,
                heightmap_id,
                coverage_id,
                layer_index=1,
            )
            self.assertTrue(ok)
            from builder.heightfield.sample import sample_height

            # dense uv scan across the centerline; no sample below underlay
            samples: list[float] = []
            i: int
            for i in range(64):
                u: float = float(i) / 63.0
                samples.append(sample_height(catalog, updated, u, 0.5))
            self.assertGreaterEqual(min(samples), underlay_y - 0.05)


class TestDependentRestamp(unittest.TestCase):
    def test_road_above_sculpt_rebakes_after_underlay_change(self) -> None:
        """restamp_absolute_layers_above updates ribbon bake when sculpt changes"""
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            sculpt_id = create_paint_heightmap(
                catalog,
                label="sculpt",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            road_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=64,
                height=64,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            shp_id: str = new_node_id()
            usage_id: str = new_node_id()
            group = RoadUsageGroupRecipe(
                usage="primary",
                kit="asf1",
                polylines=(
                    RoadPolyline(
                        id="p0",
                        points=tuple(
                            (float(i) - 32.0, 0.0) for i in range(0, 65)
                        ),
                    ),
                ),
                ribbon_flatten=True,
            )
            from builder.heightfield.heightfield_types import (
                SculptHeightSource,
            )

            heightfield = replace(
                default_heightfield(),
                edit_layers=(
                    HeightEditLayer(
                        name="Sculpt",
                        height=SculptHeightSource(heightmap_id=sculpt_id),
                    ),
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=road_id,
                            coverage_id=coverage_id,
                        ),
                    ),
                ),
            )
            nodes: dict[str, Node] = {
                "hf1": Node(
                    id="hf1",
                    parent_id=None,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    heightfield=heightfield,
                    name="Heightfield",
                ),
                layer_id: Node(
                    id=layer_id,
                    parent_id="hf1",
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_sections_layer=RoadSectionsLayerRecipe(),
                    name="Road Sections",
                ),
                shp_id: Node(
                    id=shp_id,
                    parent_id=layer_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_shp=RoadShpRecipe(source_path="x.shp"),
                    name="roads",
                ),
                usage_id: Node(
                    id=usage_id,
                    parent_id=shp_id,
                    transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                    mesh_id=None,
                    road_usage_group=group,
                    name="primary",
                ),
            }
            # initial bake with sculpt=0
            self.assertTrue(
                rasterize_road_sections_layer(
                    catalog,
                    heightfield,
                    nodes,
                    layer_id,
                    road_id,
                    coverage_id,
                    layer_index=1,
                )
            )
            from builder.heightfield.sample import sample_height
            from builder.heightfield.dependent_restamp import (
                restamp_absolute_layers_above,
            )

            before: float = sample_height(catalog, heightfield, 0.5, 0.5)
            # raise sculpt underlay across the field
            sculpt_buf = catalog.buffers[sculpt_id]
            y: int
            x: int
            for y in range(64):
                for x in range(64):
                    set_sample(sculpt_buf, x, y, 8.0)
            # without restamp, road abs still cancels to old underlay
            stale: float = sample_height(catalog, heightfield, 0.5, 0.5)
            self.assertAlmostEqual(stale, before, places=1)
            layout = heightfield_layout(heightfield)
            dirty = (
                -0.5 * layout.size_x,
                0.5 * layout.size_x,
                -0.5 * layout.size_z,
                0.5 * layout.size_z,
            )
            restamp_absolute_layers_above(
                catalog,
                nodes,
                "hf1",
                changed_layer_index=0,
                dirty_world_aabb=dirty,
            )
            after: float = sample_height(catalog, heightfield, 0.5, 0.5)
            self.assertGreater(after, before + 4.0)

    def test_disable_layer_without_restamp_keeps_road_bake(self) -> None:
        """enabled toggle updates recipe only; abs/cov buffers stay cached"""
        with tempfile.TemporaryDirectory() as tmp:
            catalog = HeightmapCatalog()
            cache_dir = Path(tmp) / "heightmaps"
            cache_dir.mkdir()
            road_id = create_paint_heightmap(
                catalog,
                label="rs",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            coverage_id = create_paint_heightmap(
                catalog,
                label="rs_cov",
                width=32,
                height=32,
                cache_dir=cache_dir,
            )
            layer_id: str = new_node_id()
            heightfield = replace(
                default_heightfield(),
                edit_layers=(
                    HeightEditLayer(
                        name="Road Sections",
                        height=RoadSectionsHeightSource(
                            layer_node_id=layer_id,
                            heightmap_id=road_id,
                            coverage_id=coverage_id,
                        ),
                        enabled=True,
                    ),
                ),
            )
            set_sample(catalog.buffers[road_id], 8, 8, 3.5)
            set_sample(catalog.buffers[coverage_id], 8, 8, 1.0)
            from builder.heightfield.regenerate import set_heightfield
            from builder.scene.scene import Scene

            scene = Scene()
            scene.add_nodes(
                [
                    Node(
                        id="hf1",
                        parent_id=None,
                        transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                        mesh_id=None,
                        heightfield=heightfield,
                        name="Heightfield",
                    ),
                    Node(
                        id=layer_id,
                        parent_id="hf1",
                        transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                        mesh_id=None,
                        road_sections_layer=RoadSectionsLayerRecipe(),
                        name="Road Sections",
                    ),
                ]
            )

            class _Host:
                nodes = scene

                def register_mesh(self, mesh_id: object, prepared: object) -> None:
                    return None

                def unload_mesh(self, mesh_id: object) -> None:
                    return None

                def add_nodes(self, nodes: object) -> None:
                    scene.add_nodes(nodes)

            disabled_layers = (
                replace(heightfield.edit_layers[0], enabled=False),
            )
            set_heightfield(
                _Host(),
                catalog,
                "hf1",
                replace(heightfield, edit_layers=disabled_layers),
                restamp_vectors=False,
            )
            live = scene.nodes["hf1"].heightfield
            assert live is not None
            self.assertFalse(live.edit_layers[0].enabled)
            self.assertAlmostEqual(
                get_sample(catalog.buffers[road_id], 8, 8), 3.5
            )
            self.assertAlmostEqual(
                get_sample(catalog.buffers[coverage_id], 8, 8), 1.0
            )


if __name__ == "__main__":
    unittest.main()
