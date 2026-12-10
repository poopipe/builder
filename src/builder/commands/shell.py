"""shell UI commands — panel visibility toggles"""

from __future__ import annotations

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import Command, CommandEntry, CommandItem


def toggle_side_panel(context: CommandContext, _: None) -> None:
    context.ui.toggle_side_panel()
    state: str = "shown" if context.ui.side_panel_open else "hidden"
    context.ui.status = f"Side panel {state}"


def toggle_meshes_panel(context: CommandContext, _: None) -> None:
    context.ui.toggle_meshes_panel()
    state: str = "shown" if context.ui.meshes_panel_open else "hidden"
    context.ui.status = f"Meshes panel {state}"


def toggle_height_layers_panel(context: CommandContext, _: None) -> None:
    context.ui.toggle_height_layers_panel()
    state: str = "shown" if context.ui.height_layers_panel_open else "hidden"
    context.ui.status = f"Height layers panel {state}"


def toggle_sculpt_panel(context: CommandContext, _: None) -> None:
    context.ui.toggle_sculpt_panel()
    state: str = "shown" if context.ui.sculpt_panel_open else "hidden"
    context.ui.status = f"Sculpt panel {state}"


def toggle_outliner(context: CommandContext, _: None) -> None:
    context.ui.toggle_outliner()
    state: str = "shown" if context.ui.outliner_open else "hidden"
    context.ui.status = f"Outliner {state}"


cmd_toggle_side_panel: Command[None] = Command("Panel", toggle_side_panel)
cmd_toggle_meshes_panel: Command[None] = Command("Meshes", toggle_meshes_panel)
cmd_toggle_height_layers_panel: Command[None] = Command(
    "Height Layers", toggle_height_layers_panel
)
cmd_toggle_sculpt_panel: Command[None] = Command("Sculpt", toggle_sculpt_panel)
cmd_toggle_outliner: Command[None] = Command("Outliner", toggle_outliner)

shell_commands: tuple[CommandItem, ...] = (
    CommandEntry(cmd_toggle_side_panel, None),
    CommandEntry(cmd_toggle_meshes_panel, None),
    CommandEntry(cmd_toggle_height_layers_panel, None),
    CommandEntry(cmd_toggle_sculpt_panel, None),
    CommandEntry(cmd_toggle_outliner, None),
)
