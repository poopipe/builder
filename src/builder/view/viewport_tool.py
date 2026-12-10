"""ViewportTool protocol: exclusive left-drag sessions in the 3D view"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pyray import Camera3D, Ray, Rectangle

from builder.commands.command_context import CommandContext
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.road_sections.part_catalog import RoadPartsCatalog
from builder.heightfield.road_sections.road_sections_types import RoadEndpointRef
from builder.scene.scene import Scene
from builder.ui.ui_state import UiState
from builder.view.gizmo import GizmoState


class ViewportToolHost(Protocol):
    """host surface tools need: scene, gizmo, camera, commit helpers"""

    @property
    def nodes(self) -> Scene: ...

    @property
    def gizmo(self) -> GizmoState: ...

    @property
    def camera(self) -> Camera3D: ...

    def begin_vector_edit_dirty(self, node_ids: list[str]) -> None: ...

    def finish_vector_edit_dirty(
        self,
        heightmap_catalog: HeightmapCatalog,
        node_ids: list[str],
        *,
        road_parts: RoadPartsCatalog | None = None,
        restamp: bool = True,
    ) -> None: ...

    def begin_road_vertex_edit_dirty(
        self,
        usage_group_id: str,
        endpoints: Sequence[RoadEndpointRef],
        road_parts: RoadPartsCatalog | None,
    ) -> None: ...

    def commit_drag_nodes(
        self, context: CommandContext, node_ids: Sequence[str]
    ) -> None: ...

    def commit_road_vertex_move(
        self,
        context: CommandContext,
        usage_group_id: str,
        polyline_ids: Sequence[str],
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
        *,
        endpoints: Sequence[RoadEndpointRef] | None = None,
    ) -> None: ...


class ViewportTool(Protocol):
    """one exclusive left-drag session type (gizmo, radius, road vertex, …)"""

    def finish_if_active(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        """commit and clear when left button released outside the view"""
        ...

    def update(
        self,
        host: ViewportToolHost,
        context: CommandContext,
        ray: Ray,
        view_rect: Rectangle,
        ui: UiState,
        heightmap_catalog: HeightmapCatalog,
        *,
        block_left_click: bool,
        road_parts: RoadPartsCatalog | None,
    ) -> bool:
        """apply active drag or begin one; true if this tool consumed the frame"""
        ...
