"""discrete scene edit commands from panels and drag-end commits"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import Command
from builder.generators.generator_types import MeshPattern, Modifier
from builder.generators.regenerate import (
    bake_group,
    set_generator_modifiers,
    set_generator_params,
    set_generator_pattern,
    set_modifier_params,
)
from builder.generators.spline_edit import add_spline_point
from builder.heightfield.heightfield_types import (
    HeightEditLayer,
    Heightfield,
)
from builder.heightfield.heightmap_catalog import HeightmapId
from builder.heightfield.regenerate import set_heightfield
from builder.scene.scene_types import Node


@dataclass(frozen=True)
class SetGeneratorParams:
    """replace generator params on one group"""

    group_id: str
    params: Any


@dataclass(frozen=True)
class SetModifierParams:
    """replace one modifier's params"""

    group_id: str
    index: int
    params: Any


@dataclass(frozen=True)
class SetModifierStack:
    """replace the full modifier stack"""

    group_id: str
    modifiers: tuple[Modifier, ...]
    op: str = "set"


@dataclass(frozen=True)
class SetGeneratorPattern:
    """replace edge or point mesh pattern"""

    group_id: str
    pattern: MeshPattern
    points: bool = False


@dataclass(frozen=True)
class BakeGenerator:
    """drop the generator recipe; keep children"""

    group_id: str


@dataclass(frozen=True)
class AddSplinePoint:
    """append a path point to a spline generator"""

    group_id: str


@dataclass(frozen=True)
class SetHeightfieldRecipe:
    """replace a heightfield recipe (optional restamp)"""

    group_id: str
    heightfield: Heightfield
    restamp_vectors: bool = True


@dataclass(frozen=True)
class SetNodeRecipe:
    """replace one node in the scene graph"""

    node: Node


@dataclass(frozen=True)
class AddNodesEdit:
    """insert or replace nodes"""

    nodes: tuple[Node, ...]


@dataclass(frozen=True)
class RemoveNodesEdit:
    """remove nodes by id"""

    node_ids: tuple[str, ...]


@dataclass(frozen=True)
class SetSelectionEdit:
    """replace the active selection"""

    group_ids: tuple[str, ...]


@dataclass(frozen=True)
class MoveSiblingBeforeEdit:
    """reorder a sibling before another under the same parent"""

    move_id: str
    before_id: str | None


@dataclass(frozen=True)
class ApplyTransformsEdit:
    """apply final transforms after a move drag session"""

    nodes: tuple[Node, ...]


def set_generator_params_edit(
    context: CommandContext, edit: SetGeneratorParams
) -> None:
    """write generator params and regenerate children"""
    set_generator_params(
        context.scene.nodes,
        edit.group_id,
        edit.params,
        heightmap_catalog=context.application.heightmap_catalog,
    )


def set_modifier_params_edit(
    context: CommandContext, edit: SetModifierParams
) -> None:
    """write one modifier's params and regenerate"""
    set_modifier_params(
        context.scene.nodes,
        edit.group_id,
        edit.index,
        edit.params,
        heightmap_catalog=context.application.heightmap_catalog,
    )


def set_modifier_stack_edit(
    context: CommandContext, edit: SetModifierStack
) -> None:
    """replace the modifier stack and regenerate"""
    set_generator_modifiers(
        context.scene.nodes,
        edit.group_id,
        edit.modifiers,
        heightmap_catalog=context.application.heightmap_catalog,
    )


def set_generator_pattern_edit(
    context: CommandContext, edit: SetGeneratorPattern
) -> None:
    """replace mesh pattern and regenerate"""
    set_generator_pattern(
        context.scene.nodes,
        edit.group_id,
        edit.pattern,
        points=edit.points,
        heightmap_catalog=context.application.heightmap_catalog,
    )


def bake_generator_edit(context: CommandContext, edit: BakeGenerator) -> None:
    """bake generator children to a static group"""
    bake_group(context.scene.nodes, edit.group_id)


def add_spline_point_edit(context: CommandContext, edit: AddSplinePoint) -> None:
    """append a spline path point and regenerate"""
    add_spline_point(
        context.scene.nodes,
        edit.group_id,
        heightmap_catalog=context.application.heightmap_catalog,
    )


def set_heightfield_recipe_edit(
    context: CommandContext, edit: SetHeightfieldRecipe
) -> None:
    """write a heightfield recipe and regenerate"""
    set_heightfield(
        context.scene,
        context.application.heightmap_catalog,
        edit.group_id,
        edit.heightfield,
        restamp_vectors=edit.restamp_vectors,
    )


def set_node_recipe_edit(context: CommandContext, edit: SetNodeRecipe) -> None:
    """replace one node"""
    context.scene.nodes.set_node(edit.node)


def add_nodes_edit(context: CommandContext, edit: AddNodesEdit) -> None:
    """insert or replace nodes"""
    context.scene.add_nodes(edit.nodes)


def remove_nodes_edit(context: CommandContext, edit: RemoveNodesEdit) -> None:
    """remove nodes by id"""
    context.scene.nodes.remove_nodes(list(edit.node_ids))


def set_selection_edit(context: CommandContext, edit: SetSelectionEdit) -> None:
    """replace the active selection"""
    context.scene.set_selection(list(edit.group_ids))


def move_sibling_before_edit(
    context: CommandContext, edit: MoveSiblingBeforeEdit
) -> None:
    """reorder siblings"""
    context.scene.nodes.move_sibling_before(edit.move_id, edit.before_id)


def apply_transforms_edit(
    context: CommandContext, edit: ApplyTransformsEdit
) -> None:
    """commit final node transforms after a move session"""
    context.scene.add_nodes(edit.nodes)


def heightfield_with_edit_layers(
    heightfield: Heightfield, edit_layers: tuple[HeightEditLayer, ...]
) -> Heightfield:
    """return heightfield with replaced edit layers"""
    return replace(heightfield, edit_layers=edit_layers)


def heightfield_with_base(
    heightfield: Heightfield, base: HeightmapId | None
) -> Heightfield:
    """return heightfield with replaced base map"""
    return replace(heightfield, base=base)


def heightfield_with_albedo(
    heightfield: Heightfield, albedo_path: str | None
) -> Heightfield:
    """return heightfield with replaced albedo path"""
    return replace(heightfield, albedo_path=albedo_path)


cmd_set_generator_params: Command[SetGeneratorParams] = Command(
    "Set generator params", set_generator_params_edit
)
cmd_set_modifier_params: Command[SetModifierParams] = Command(
    "Set modifier params", set_modifier_params_edit
)
cmd_set_modifier_stack: Command[SetModifierStack] = Command(
    "Set modifier stack", set_modifier_stack_edit
)
cmd_set_generator_pattern: Command[SetGeneratorPattern] = Command(
    "Set generator pattern", set_generator_pattern_edit
)
cmd_bake_generator: Command[BakeGenerator] = Command(
    "Bake generator", bake_generator_edit
)
cmd_add_spline_point: Command[AddSplinePoint] = Command(
    "Add spline point", add_spline_point_edit
)
cmd_set_heightfield: Command[SetHeightfieldRecipe] = Command(
    "Set heightfield", set_heightfield_recipe_edit
)
cmd_set_node: Command[SetNodeRecipe] = Command("Set node", set_node_recipe_edit)
cmd_add_nodes: Command[AddNodesEdit] = Command("Add nodes", add_nodes_edit)
cmd_remove_nodes: Command[RemoveNodesEdit] = Command(
    "Remove nodes", remove_nodes_edit
)
cmd_set_selection: Command[SetSelectionEdit] = Command(
    "Set selection", set_selection_edit
)
cmd_move_sibling_before: Command[MoveSiblingBeforeEdit] = Command(
    "Move sibling", move_sibling_before_edit
)
cmd_apply_transforms: Command[ApplyTransformsEdit] = Command(
    "Apply transforms", apply_transforms_edit
)
