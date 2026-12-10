"""asset catalog commands — import and active mesh selection"""

from __future__ import annotations

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import Command, CommandEntry, CommandItem
from builder.commands.file import import_mesh
from builder.meshes.mesh_catalog import MeshAsset
from builder.scene.scene_types import MeshId


def select_mesh(context: CommandContext, mesh_id: MeshId) -> None:
    """set the active mesh used by place and generator commands"""
    asset: MeshAsset | None = context.application.mesh_catalog.entries.get(mesh_id)
    if asset is None:
        context.ui.status = f"Mesh is not available: {mesh_id.name}"
        return
    context.application.active_mesh_id = mesh_id
    context.ui.status = f"Active mesh: {asset.label}"


cmd_import_mesh: Command[None] = Command("Import mesh", import_mesh)
cmd_select_mesh: Command[MeshId] = Command("Select mesh", select_mesh)

assets_commands: tuple[CommandItem, ...] = (
    CommandEntry(cmd_import_mesh, None),
)
