"""heightfield tiled fbx export round-trip"""

from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from builder.generators.param_types import EnumParam, FloatParam
from builder.heightfield.fbx_export import (
    build_heightfield_export_meshes,
    build_tile_export_mesh_from_heights,
    export_heightfield_fbx,
    shared_tile_indices,
    tile_mesh_name,
)
from builder.heightfield.heightfield_types import (
    Heightfield,
    HeightfieldLayout,
    VertexSpacing,
    heightfield_layout,
    normalize_heightfield,
)
from builder.io.ufbx_bridge import default_dll_path, load_fbx_via_bridge


def one_tile_heightfield(height: float = 42.0) -> Heightfield:
    """256m field at 2m spacing → one 129x129 tile"""
    return normalize_heightfield(
        Heightfield(
            size_x=FloatParam(256.0, label="Size X"),
            size_z=FloatParam(256.0, label="Size Z"),
            spacing=EnumParam(VertexSpacing.m2, label="Spacing"),
            base_height_min=FloatParam(height, label="Height Min"),
            base_height_max=FloatParam(height + 1.0, label="Height Max"),
        )
    )


def two_tile_heightfield() -> Heightfield:
    """512m x 256m at 2m spacing → 2x1 tiles"""
    return normalize_heightfield(
        Heightfield(
            size_x=FloatParam(512.0, label="Size X"),
            size_z=FloatParam(256.0, label="Size Z"),
            spacing=EnumParam(VertexSpacing.m2, label="Spacing"),
            base_height_min=FloatParam(7.0, label="Height Min"),
            base_height_max=FloatParam(8.0, label="Height Max"),
        )
    )


def flat_layout_heights(
    layout: HeightfieldLayout, height: float
) -> array.array[float]:
    """constant metres grid for tests (no gpu / sample_height)"""
    return array.array("f", [height] * (layout.res_x * layout.res_z))


@unittest.skipUnless(
    default_dll_path().is_file(),
    "ufbx_bridge.dll missing; run ufbx_bridge\\build.cmd",
)
class TestHeightfieldFbxExport(unittest.TestCase):
    def test_one_tile_round_trip(self) -> None:
        heightfield: Heightfield = one_tile_heightfield(42.0)
        layout = heightfield_layout(heightfield)
        self.assertEqual(layout.tiles_x, 1)
        self.assertEqual(layout.tiles_z, 1)
        tile_verts: int = layout.tile_verts
        expected_tris: int = (tile_verts - 1) * (tile_verts - 1) * 2
        heights: array.array[float] = flat_layout_heights(layout, 42.0)

        with tempfile.TemporaryDirectory() as tmp:
            path: Path = Path(tmp) / "height.fbx"
            mesh_count: int = export_heightfield_fbx(
                heightfield, path, heights
            )
            self.assertEqual(mesh_count, 1)
            self.assertTrue(path.is_file())
            name, positions, normals, texcoords = load_fbx_via_bridge(path)

        # load returns Geometry name; Model stays hf_tile_0_0 without _geo
        self.assertEqual(name, f"{tile_mesh_name(0, 0)}_geo")
        # bridge expands to a triangle soup (3 corners per triangle)
        self.assertEqual(len(positions), expected_tris * 3 * 3)
        self.assertEqual(len(normals), expected_tris * 3 * 3)
        self.assertEqual(len(texcoords), expected_tris * 3 * 2)

        ys: list[float] = [positions[i] for i in range(1, len(positions), 3)]
        self.assertTrue(all(abs(y - 42.0) < 1e-3 for y in ys))

        us: list[float] = [texcoords[i] for i in range(0, len(texcoords), 2)]
        vs: list[float] = [texcoords[i] for i in range(1, len(texcoords), 2)]
        self.assertAlmostEqual(min(us), 0.0, places=5)
        self.assertAlmostEqual(max(us), 1.0, places=5)
        self.assertAlmostEqual(min(vs), 0.0, places=5)
        self.assertAlmostEqual(max(vs), 1.0, places=5)

        # field centered: corners at ±128 for 256m / 2m spacing (129 verts)
        xs: list[float] = [positions[i] for i in range(0, len(positions), 3)]
        zs: list[float] = [positions[i] for i in range(2, len(positions), 3)]
        self.assertAlmostEqual(min(xs), -128.0, places=3)
        self.assertAlmostEqual(max(xs), 128.0, places=3)
        self.assertAlmostEqual(min(zs), -128.0, places=3)
        self.assertAlmostEqual(max(zs), 128.0, places=3)

        # normals point roughly up on a flat field
        nys: list[float] = [normals[i] for i in range(1, len(normals), 3)]
        self.assertTrue(all(ny > 0.9 for ny in nys))

    def test_two_tile_mesh_names(self) -> None:
        heightfield: Heightfield = two_tile_heightfield()
        layout = heightfield_layout(heightfield)
        self.assertEqual((layout.tiles_x, layout.tiles_z), (2, 1))
        heights: array.array[float] = flat_layout_heights(layout, 7.0)
        meshes = build_heightfield_export_meshes(heights, heightfield)
        names: list[str] = [mesh.name for mesh in meshes]
        self.assertEqual(names, [tile_mesh_name(0, 0), tile_mesh_name(1, 0)])

        with tempfile.TemporaryDirectory() as tmp:
            path: Path = Path(tmp) / "tiles.fbx"
            export_heightfield_fbx(heightfield, path, heights)
            # bridge keeps densest mesh only; both tiles are equal size so either name ok
            name, _positions, _normals, texcoords = load_fbx_via_bridge(path)

        self.assertIn(name, [f"{n}_geo" for n in names])
        us: list[float] = [texcoords[i] for i in range(0, len(texcoords), 2)]
        # each tile covers half of U for a 2x1 layout
        self.assertGreaterEqual(min(us), 0.0)
        self.assertLessEqual(max(us), 1.0)

    def test_export_uv_u_flipped(self) -> None:
        """local -X (field u=0) exports as texcoord u=1"""
        heightfield: Heightfield = one_tile_heightfield(1.0)
        layout = heightfield_layout(heightfield)
        heights = flat_layout_heights(layout, 1.0)
        mesh = build_tile_export_mesh_from_heights(
            heights, layout, 0, 0, shared_tile_indices(layout.tile_verts)
        )
        # first vertex is local (-X,-Z); field u=0 → exported 1-u
        self.assertAlmostEqual(mesh.texcoords[0], 1.0, places=5)
        self.assertAlmostEqual(mesh.texcoords[1], 0.0, places=5)
        # max-X / min-Z corner is at index tile_verts-1
        last_u_index: int = (layout.tile_verts - 1) * 2
        self.assertAlmostEqual(mesh.texcoords[last_u_index], 0.0, places=5)

    def test_ascii_scene_structure(self) -> None:
        """Max-friendly graph: Heightfield root, distinct Model/Geometry, OO links"""
        heightfield: Heightfield = one_tile_heightfield(1.0)
        layout = heightfield_layout(heightfield)
        heights = flat_layout_heights(layout, 1.0)
        model_name: str = tile_mesh_name(0, 0)
        geo_name: str = f"{model_name}_geo"

        with tempfile.TemporaryDirectory() as tmp:
            path: Path = Path(tmp) / "structure.fbx"
            export_heightfield_fbx(heightfield, path, heights, ascii=True)
            text: str = path.read_text(encoding="utf-8", errors="replace")

        self.assertIn('Model::Heightfield"', text)
        self.assertIn(f'Model::{model_name}"', text)
        self.assertIn(f'Geometry::{geo_name}"', text)
        # max rh z-up axis metadata
        self.assertRegex(text, r'P: "UpAxis",\s*"int",\s*"Integer",\s*"",\s*2')
        self.assertRegex(
            text, r'P: "FrontAxis",\s*"int",\s*"Integer",\s*"",\s*1'
        )
        self.assertRegex(
            text, r'P: "FrontAxisSign",\s*"int",\s*"Integer",\s*"",\s*-1'
        )
        # parent/attribute graph (ASCII comments + OO rows); RootNode dest must be 0
        self.assertIn(";Model::Heightfield, Model::RootNode", text)
        self.assertIn(f";Model::{model_name}, Model::Heightfield", text)
        self.assertIn(f";Geometry::{geo_name}, Model::{model_name}", text)
        self.assertRegex(text, r'C: "OO",\d+,0\r?\n')
        self.assertGreaterEqual(text.count('C: "OO"'), 3)


if __name__ == "__main__":
    unittest.main()
