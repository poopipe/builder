"""create / place commands — spawn nodes into the scene"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pyray import Transform, Vector3

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import Command, CommandEntry, CommandItem
from builder.generators.generator_types import (
    Generator,
    GeneratorSpec,
    MeshPattern,
)
from builder.generators.registry import default_params, get_spec
from builder.generators.regenerate import regenerate_group
from builder.heightfield.heightfield_types import (
    HeightfieldLayout,
    default_heightfield,
    heightfield_layout,
)
from builder.heightfield.regenerate import regenerate_heightfield
from builder.meshes.mesh_catalog import MeshAsset
from builder.path.points import make_path_point
from builder.scene.ids import new_node_id
from builder.scene.scene_types import (
    MeshId,
    Node,
    transform_at,
)


def build_mesh_group(
    group_transform: Transform,
    local_transforms: Sequence[Transform],
    mesh_id: MeshId,
    generator: Generator | None = None,
    name: str = "",
) -> list[Node]:
    """return group node plus meshed children with local transforms"""
    group_id: str = new_node_id()
    nodes: list[Node] = [
        Node(
            id=group_id,
            parent_id=None,
            transform=group_transform,
            mesh_id=None,
            generator=generator,
            name=name,
        )
    ]
    local: Transform
    for local in local_transforms:
        nodes.append(
            Node(
                id=new_node_id(),
                parent_id=group_id,
                transform=local,
                mesh_id=mesh_id,
                generator=None,
            )
        )
    return nodes


def default_spline_controls(group_id: str) -> list[Node]:
    """return a default open 3-point cubic path under group_id"""
    nodes: list[Node] = []
    specs: tuple[tuple[str, Vector3, Vector3 | None, Vector3 | None], ...] = (
        ("Point 0", Vector3(-4.0, 0.0, 0.0), None, Vector3(1.5, 0.0, 0.0)),
        (
            "Point 1",
            Vector3(0.0, 0.0, 0.0),
            Vector3(-1.5, 0.0, 0.0),
            Vector3(1.5, 0.0, 0.0),
        ),
        ("Point 2", Vector3(4.0, 0.0, 0.0), Vector3(-1.5, 0.0, 0.0), None),
    )
    name: str
    position: Vector3
    handle_in: Vector3 | None
    handle_out: Vector3 | None
    for name, position, handle_in, handle_out in specs:
        nodes.extend(
            make_path_point(
                group_id,
                name,
                position,
                handle_in=handle_in,
                handle_out=handle_out,
            )
        )
    return nodes


def place_mesh_group(context: CommandContext, mesh_id: MeshId, name: str) -> None:
    """place new mesh group"""
    nodes: list[Node] = build_mesh_group(
        transform_at(Vector3(0.0, 0.0, 0.0)),
        [transform_at(Vector3(0.0, 0.0, 0.0))],
        mesh_id,
        name=name,
    )
    context.scene.add_nodes(nodes)
    context.scene.set_selection([nodes[0].id])


def place_active_mesh(context: CommandContext, _: None) -> None:
    """place the active mesh asset"""
    mesh_id: MeshId = context.application.active_mesh_id
    asset: MeshAsset | None = context.application.mesh_catalog.entries.get(mesh_id)
    if asset is None:
        context.ui.status = f"Mesh is not available: {mesh_id.name}"
        return
    place_mesh_group(context, mesh_id, asset.label)
    context.ui.status = f"Placed {asset.label}"


def place_generator_group(context: CommandContext, generator_type: str) -> None:
    """place a parametric mesh group from a registry generator type"""
    spec: GeneratorSpec = get_spec(generator_type)
    params: Any = default_params(generator_type)
    mesh_id: MeshId = context.application.active_mesh_id
    asset: MeshAsset | None = context.application.mesh_catalog.entries.get(mesh_id)
    if asset is None:
        context.ui.status = f"Mesh is not available: {mesh_id.name}"
        return
    pattern: MeshPattern = MeshPattern(mesh_ids=(mesh_id,))
    generator: Generator = Generator(
        kind=generator_type,
        meshes=pattern,
        params=params,
        point_meshes=pattern if spec.supports_point_meshes else None,
    )
    group_id: str = new_node_id()
    nodes: list[Node] = [
        Node(
            id=group_id,
            parent_id=None,
            transform=transform_at(Vector3(0.0, 0.0, 0.0)),
            mesh_id=None,
            generator=generator,
            name=spec.label,
        )
    ]
    if generator_type == "spline":
        nodes.extend(default_spline_controls(group_id))
    context.scene.add_nodes(nodes)
    regenerate_group(
        context.scene.nodes,
        group_id,
        heightmap_catalog=context.application.heightmap_catalog,
    )
    meshed: int = len(
        [
            node
            for node in context.scene.nodes.nodes.values()
            if node.parent_id == group_id and node.mesh_id is not None
        ]
    )
    context.scene.set_selection([group_id])
    context.ui.status = f"Placed {spec.label} ({meshed} × {asset.label})"


def place_grid(context: CommandContext, _: None) -> None:
    place_generator_group(context, "grid")


def place_radial(context: CommandContext, _: None) -> None:
    place_generator_group(context, "radial")


def place_ngon(context: CommandContext, _: None) -> None:
    place_generator_group(context, "ngon")


def place_spline(context: CommandContext, _: None) -> None:
    place_generator_group(context, "spline")


def place_tb_import(context: CommandContext, _: None) -> None:
    """place a tb import generator and open a file browser for the source txt"""
    from builder.modifiers.project_heightfield import heightfield_node_ids
    from builder.ui.file_browser import (
        FileBrowserPurpose,
        make_tb_objects_browser,
        remembered_browser_directory,
    )

    place_generator_group(context, "tb_import")
    if len(context.scene.nodes.selected_ids) != 1:
        return
    group_id: str = context.scene.nodes.selected_ids[0]
    group: Node | None = context.scene.nodes.nodes.get(group_id)
    if group is None or group.generator is None:
        return
    # seed heightfield ref when exactly one exists
    hf_ids: tuple[str, ...] = heightfield_node_ids(context.scene.nodes.nodes)
    if len(hf_ids) == 1:
        from dataclasses import replace

        from builder.generators.param_types import NameParam
        from builder.generators.tb_import import TbImportParams

        params: TbImportParams = group.generator.params
        group = replace(
            group,
            generator=replace(
                group.generator,
                params=replace(
                    params,
                    heightfield_node_id=NameParam(
                        hf_ids[0], label="Heightfield"
                    ),
                ),
            ),
        )
        context.scene.add_nodes([group])
    context.ui.tb_import_target = group_id
    context.ui.file_browser = make_tb_objects_browser(
        remembered_browser_directory(
            context.ui.browser_directories,
            FileBrowserPurpose.import_tb_objects,
            context.application.scene_path,
        )
    )
    context.ui.status = "Select TB object-import .txt…"


def place_heightfield(context: CommandContext, _: None) -> None:
    """place a tiled heightfield group and build its tile meshes"""
    group_id: str = new_node_id()
    heightfield = default_heightfield()
    context.scene.add_nodes(
        [
            Node(
                id=group_id,
                parent_id=None,
                transform=transform_at(Vector3(0.0, 0.0, 0.0)),
                mesh_id=None,
                heightfield=heightfield,
                name="Heightfield",
            )
        ]
    )
    regenerate_heightfield(
        context.scene,
        context.application.heightmap_catalog,
        group_id,
        road_parts=context.application.road_parts,
    )
    layout: HeightfieldLayout = heightfield_layout(heightfield)
    tiles: int = layout.tiles_x * layout.tiles_z
    context.scene.set_selection([group_id])
    context.ui.status = f"Placed Heightfield ({tiles} tiles)"


cmd_place_mesh: Command[None] = Command("Place mesh", place_active_mesh)
cmd_place_grid: Command[None] = Command("Grid", place_grid)
cmd_place_radial: Command[None] = Command("Radial", place_radial)
cmd_place_ngon: Command[None] = Command("N-gon", place_ngon)
cmd_place_spline: Command[None] = Command("Spline", place_spline)
cmd_place_tb_import: Command[None] = Command("TB Import", place_tb_import)
cmd_place_heightfield: Command[None] = Command("Heightfield", place_heightfield)

create_commands: tuple[CommandItem, ...] = (
    CommandEntry(cmd_place_mesh, None),
    CommandEntry(cmd_place_grid, None),
    CommandEntry(cmd_place_radial, None),
    CommandEntry(cmd_place_ngon, None),
    CommandEntry(cmd_place_spline, None),
    CommandEntry(cmd_place_tb_import, None),
    CommandEntry(cmd_place_heightfield, None),
)
