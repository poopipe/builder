"""sculpt pick/stroke/restamp for one frame"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from pyray import (
    Camera3D,
    MouseButton,
    Vector2,
    get_mouse_position,
    is_mouse_button_down,
    is_mouse_button_pressed,
    is_mouse_button_released,
)

from builder.commands.command_context import ApplicationContext
from builder.heightfield.dependent_restamp import restamp_absolute_layers_above
from builder.heightfield.gpu.heightfield_gpu import HeightfieldGpuState
from builder.heightfield.heightfield_types import Heightfield
from builder.heightfield.sculpt_stroke import (
    FieldUvHit,
    SculptStrokeState,
    SculptToolTarget,
    apply_sculpt_stamp,
    begin_sculpt_stroke,
    pick_field_uv,
    selected_sculpt_tool_target,
)
from builder.scene.scene import Scene
from builder.scene.scene_types import Node
from builder.view.draw_cache import DrawCache
from builder.view.viewport_ray import viewport_world_ray


@dataclass
class SculptSession:
    """live sculpt stroke and brush hover for the frame loop"""

    stroke: SculptStrokeState | None = None
    hover: FieldUvHit | None = None


class SculptFrameScene(Protocol):
    """viewport fields required by the sculpt frame loop"""

    nodes: Scene
    camera: Camera3D
    draw_cache: DrawCache
    heightfield_gpu: HeightfieldGpuState | None


class SculptFrameUi(Protocol):
    """ui fields required by the sculpt frame loop"""

    status: str
    sculpt_panel_open: bool
    height_layers_selected_index: int | None
    sculpt_brush_kind: str
    sculpt_radius: float
    sculpt_intensity: float


class SculptFrameHost(Protocol):
    """host handed to sculpt update; Application satisfies this structurally"""

    @property
    def application(self) -> ApplicationContext:
        """session and application state"""
        ...

    @property
    def scene(self) -> SculptFrameScene:
        """viewport with pick/draw surfaces"""
        ...

    @property
    def ui(self) -> SculptFrameUi:
        """UI shell state"""
        ...


def update_sculpt_frame(
    context: SculptFrameHost,
    session: SculptSession,
    *,
    ui_over: bool,
    heightfield_group: Node | None,
) -> bool:
    """run sculpt input; return true when viewport LMB should be blocked"""
    sculpting: bool = False
    sculpt_target: SculptToolTarget | None = None
    session.hover = None
    if (
        context.ui.sculpt_panel_open
        and heightfield_group is not None
        and heightfield_group.heightfield is not None
    ):
        sculpt_target = selected_sculpt_tool_target(
            heightfield_group, context.ui.height_layers_selected_index
        )
        sculpting = sculpt_target is not None

    mouse: Vector2 = get_mouse_position()
    if sculpting and not ui_over and sculpt_target is not None:
        assert heightfield_group is not None
        assert heightfield_group.heightfield is not None
        ray = viewport_world_ray(context.scene.camera, mouse)
        hit: FieldUvHit | None = pick_field_uv(
            context.scene.nodes,
            context.application.heightmap_catalog,
            context.scene.draw_cache,
            ray,
            heightfield_group.id,
        )
        session.hover = hit
        if is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT):
            if hit is not None:
                session.stroke = begin_sculpt_stroke(
                    context.application.heightmap_catalog,
                    heightfield_group.heightfield,
                    sculpt_target,
                    heightfield_group.id,
                    hit.u,
                    hit.v,
                )
                stamped_hf: Heightfield | None = apply_sculpt_stamp(
                    context.application.heightmap_catalog,
                    heightfield_group.heightfield,
                    session.stroke,
                    context.ui.sculpt_brush_kind,
                    hit.u,
                    hit.v,
                    context.ui.sculpt_radius,
                    context.ui.sculpt_intensity,
                    heightfield_gpu=context.scene.heightfield_gpu,
                )
                if stamped_hf is not None:
                    context.scene.nodes.add_nodes(
                        [
                            replace(
                                heightfield_group,
                                heightfield=stamped_hf,
                            )
                        ]
                    )
                context.ui.status = (
                    f"Sculpt {context.ui.sculpt_brush_kind} "
                    f"r={context.ui.sculpt_radius:g}"
                )
            else:
                context.ui.status = "Sculpt: miss heightfield"
        elif (
            is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT)
            and session.stroke is not None
            and hit is not None
        ):
            live_group: Node | None = context.scene.nodes.nodes.get(
                heightfield_group.id
            )
            live_hf: Heightfield | None = (
                None if live_group is None else live_group.heightfield
            )
            if live_hf is not None and live_group is not None:
                stamped_hf = apply_sculpt_stamp(
                    context.application.heightmap_catalog,
                    live_hf,
                    session.stroke,
                    context.ui.sculpt_brush_kind,
                    hit.u,
                    hit.v,
                    context.ui.sculpt_radius,
                    context.ui.sculpt_intensity,
                    heightfield_gpu=context.scene.heightfield_gpu,
                )
                if stamped_hf is not None:
                    context.scene.nodes.add_nodes(
                        [
                            replace(
                                live_group,
                                heightfield=stamped_hf,
                            )
                        ]
                    )
        if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
            if session.stroke is not None:
                # immediate revision bump so composite key sees restamped live fbos
                restamp_absolute_layers_above(
                    context.application.heightmap_catalog,
                    context.scene.nodes.nodes,
                    session.stroke.group_id,
                    session.stroke.layer_index,
                    session.stroke.dirty_world_aabb,
                    road_parts=context.application.road_parts,
                    defer_gpu=False,
                    heightfield_gpu=context.scene.heightfield_gpu,
                )
            session.stroke = None
    elif session.stroke is not None:
        restamp_absolute_layers_above(
            context.application.heightmap_catalog,
            context.scene.nodes.nodes,
            session.stroke.group_id,
            session.stroke.layer_index,
            session.stroke.dirty_world_aabb,
            road_parts=context.application.road_parts,
            defer_gpu=False,
            heightfield_gpu=context.scene.heightfield_gpu,
        )
        session.stroke = None
    return sculpting
