"""3D viewport: camera, grid, scene nodes, selection, and gizmo"""

from __future__ import annotations

from collections.abc import Sequence
from math import cos, radians, sin

from pyray import (
    Camera3D,
    CameraProjection,
    Color,
    KeyboardKey,
    Matrix,
    MouseButton,
    Ray,
    Rectangle,
    Shader,
    Vector2,
    Vector3,
    begin_mode_3d,
    begin_scissor_mode,
    clear_background,
    end_mode_3d,
    end_scissor_mode,
    get_mouse_position,
    is_key_pressed,
    is_mouse_button_pressed,
    is_mouse_button_released,
    rl_disable_depth_test,
    rl_draw_render_batch_active,
    rl_enable_depth_test,
    rl_set_clip_planes,
)

from builder.commands.command_context import CommandContext
from builder.commands.edit import (
    AddNodesEdit,
    ApplyTransformsEdit,
    SetSelectionEdit,
    cmd_add_nodes,
    cmd_apply_transforms,
    cmd_set_selection,
)
from builder.commands.registry import run_command
from builder.heightfield.gpu import (
    HeightfieldGpuState,
    create_heightfield_gpu_state,
    draw_heightfields,
    unload_heightfield_gpu,
)
from builder.heightfield.gpu.terrain_shader import HeightfieldShadeMode
from builder.heightfield.sculpt_stroke import draw_sculpt_brush_preview
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.paint import tick_deferred_gpu_flush
from builder.heightfield.vector.circle_handle import ray_hit_hf_plane_xz
from builder.heightfield.road_sections.overlay import draw_road_sections_overlays
from builder.heightfield.road_sections.part_catalog import RoadPartsCatalog
from builder.heightfield.road_sections.edit import set_usage_group_on_node
from builder.heightfield.road_sections.place import (
    regenerate_road_piece_children,
    refresh_placements_for_polylines,
)
from builder.heightfield.road_sections.rasterize import (
    dirty_aabb_for_road_endpoints,
)
from builder.heightfield.road_sections.road_sections_types import RoadEndpointRef
from builder.heightfield.road_sections.vertex_gizmo import (
    dragged_polyline_ids,
    draw_road_vertex_move_gizmo,
    hf_local_xz_axes,
    selection_pivot_world,
)
from builder.heightfield.vector.coords import vector_layer_plane_y
from builder.heightfield.vector.edit import add_vector_shape
from builder.heightfield.vector.overlay import (
    VectorOverlayCache,
    draw_vector_overlays,
)
from builder.ui.color_palette import palette_color
from builder.ui.theme import ui_color_input_focus
from builder.ui.ui_state import UiState, VectorShapePlacePending
from builder.heightfield.vector.rasterize import (
    dirty_aabb_for_vector_nodes,
    find_heightfield_group_for_descendant,
    find_vector_layer_ancestor,
    regenerate_vectors_touching,
    union_aabb,
)
from builder.io.mesh_import import ImportedMesh, mesh_id_for_import
from builder.meshes.builtins import (
    make_cone,
    make_cube,
    make_cylinder,
    make_sphere,
    make_torus,
)
from builder.scene.scene import Scene
from builder.scene.scene_types import (
    MeshId,
    Node,
    Quaternion,
    builtin_cone,
    builtin_cube,
    builtin_cylinder,
    builtin_mesh_ids,
    builtin_sphere,
    builtin_torus,
)
from builder.scene.transforms import world_matrix
from builder.view.camera_input import (
    CameraDragState,
    apply_fly_wheel,
    apply_keyboard_fly,
    clear_camera_drags,
    update_camera_mouse,
)
from builder.view.draw_cache import DrawCache, clear_draw_cache
from builder.view.gizmo import (
    GizmoState,
    draw_gizmo,
    end_gizmo_drag,
    filter_gizmo_axes_for_selection,
    gizmo_axis_directions,
    gizmo_size,
    selection_is_vector_workplane_nodes,
    selection_pivot,
    selection_rotation,
    vector_shape_rotate_pivot_and_axes,
)
from builder.view.gizmo_types import GizmoAxis, GizmoMode
from builder.view.grid import draw_ground_grid
from builder.view.instances import draw_nodes_instanced
from builder.view.lighting import Lighting
from builder.view.line_shader import (
    LineBatch,
    LineMeshCache,
    LineShader,
    clear_line_mesh_cache,
    load_line_shader,
    unload_line_shader,
)
from builder.view.mesh_table import MeshTable
from builder.view.orbit_move import view_distance_near
from builder.view.orbit_state import OrbitState
from builder.view.prepare_mesh import PreparedMesh, prepare_mesh, release_prepared_mesh
from builder.view.selection_click import apply_selection_click
from builder.view.upload_mesh import upload_imported_mesh
from builder.view.viewport_ray import mouse_in_rect, viewport_world_ray
from builder.view.viewport_tool import ViewportTool
from builder.view.viewport_tools import (
    CircleRadiusTool,
    GizmoTool,
    RoadHeightTool,
    RoadVertexTool,
)
from builder.view.world_axes import draw_world_axes


class Viewport:
    """owns the 3D camera, lighting, prepared meshes, and scene nodes"""

    def __init__(self) -> None:
        self.orbit: OrbitState = OrbitState()
        self.camera: Camera3D = Camera3D()
        self.camera.up = Vector3(0.0, 1.0, 0.0)
        self.camera.fovy = 60.0
        self.camera.projection = CameraProjection.CAMERA_PERSPECTIVE
        self.apply_orbit()

        self.lighting: Lighting = Lighting()
        self.line_shader: LineShader | None = None
        self.line_batch: LineBatch = LineBatch()
        self.vector_overlay_cache: VectorOverlayCache = VectorOverlayCache()
        self.road_line_mesh_cache: LineMeshCache = LineMeshCache()
        self.mesh_table: MeshTable = MeshTable()
        self.nodes: Scene = Scene()
        self.draw_cache: DrawCache = DrawCache()
        self.gizmo: GizmoState = GizmoState()
        self.heightfield_gpu: HeightfieldGpuState | None = None
        try:
            self.line_shader = load_line_shader()
            builtins: tuple[tuple[MeshId, PreparedMesh], ...] = (
                (builtin_cube, prepare_mesh(make_cube(), self.lighting.shader)),
                (
                    builtin_cylinder,
                    prepare_mesh(make_cylinder(), self.lighting.shader),
                ),
                (builtin_cone, prepare_mesh(make_cone(), self.lighting.shader)),
                (builtin_torus, prepare_mesh(make_torus(), self.lighting.shader)),
                (
                    builtin_sphere,
                    prepare_mesh(make_sphere(), self.lighting.shader),
                ),
            )
            mesh_id: MeshId
            prepared: PreparedMesh
            for mesh_id, prepared in builtins:
                self.mesh_table.add(mesh_id, prepared)
            self.heightfield_gpu = create_heightfield_gpu_state()
        except (RuntimeError, ValueError):
            if self.heightfield_gpu is not None:
                unload_heightfield_gpu(self.heightfield_gpu)
                self.heightfield_gpu = None
            self.mesh_table.unload()
            if self.line_shader is not None:
                unload_line_shader(self.line_shader)
                self.line_shader = None
            self.lighting.unload()
            raise

        self.show_grid: bool = True
        self.show_heightfield_wireframe: bool = False
        self.show_sea_plane: bool = True
        self.heightfield_shade_mode: HeightfieldShadeMode = (
            HeightfieldShadeMode.default
        )
        self.camera_drag: CameraDragState = CameraDragState()
        self.circle_radius_tool: CircleRadiusTool = CircleRadiusTool()
        self.road_height_tool: RoadHeightTool = RoadHeightTool()
        self.road_vertex_tool: RoadVertexTool = RoadVertexTool()
        self.gizmo_tool: GizmoTool = GizmoTool()
        self.tools: list[ViewportTool] = [
            self.circle_radius_tool,
            self.road_height_tool,
            self.road_vertex_tool,
            self.gizmo_tool,
        ]
        # stamp footprint before a vector edit (unioned with post-edit dirty)
        self.vector_edit_prior_dirty: (
            tuple[float, float, float, float] | None
        ) = None
        self.road_vertex_prior_dirty: (
            tuple[float, float, float, float] | None
        ) = None

    def begin_vector_edit_dirty(self, node_ids: list[str]) -> None:
        """snapshot shape stamp aabbs before a vector transform/radius edit"""
        self.vector_edit_prior_dirty = dirty_aabb_for_vector_nodes(
            self.nodes.nodes, node_ids
        )

    def begin_road_vertex_edit_dirty(
        self,
        usage_group_id: str,
        endpoints: Sequence[RoadEndpointRef],
        road_parts: RoadPartsCatalog | None,
    ) -> None:
        """snapshot ribbon neighborhoods before a road vertex move"""
        usage = self.nodes.nodes.get(usage_group_id)
        if usage is None or usage.road_usage_group is None:
            self.road_vertex_prior_dirty = None
            return
        self.road_vertex_prior_dirty = dirty_aabb_for_road_endpoints(
            usage.road_usage_group,
            endpoints,
            road_parts=road_parts,
        )

    def finish_vector_edit_dirty(
        self,
        heightmap_catalog: HeightmapCatalog,
        node_ids: list[str],
        *,
        road_parts: RoadPartsCatalog | None = None,
        restamp: bool = True,
    ) -> None:
        """regen vector layers with prior∪current dirty, then clear prior

        restamp false: drop the prior dirty snapshot only (eg. layer y-only move)
        """
        prior = self.vector_edit_prior_dirty
        self.vector_edit_prior_dirty = None
        if not restamp:
            return
        regenerate_vectors_touching(
            heightmap_catalog,
            self.nodes.nodes,
            node_ids,
            prior_dirty_aabb=prior,
            defer_gpu=True,
            heightfield_gpu=self.heightfield_gpu,
            road_parts=road_parts,
        )

    def apply_orbit(self) -> None:
        pitch: float = max(-89.0, min(89.0, self.orbit.pitch))
        self.orbit.pitch = pitch
        yaw_r: float = radians(self.orbit.yaw)
        pitch_r: float = radians(pitch)
        target: Vector3 | None = self.orbit.target
        assert target is not None
        x: float = target.x + self.orbit.distance * cos(pitch_r) * sin(yaw_r)
        y: float = target.y + self.orbit.distance * sin(pitch_r)
        z: float = target.z + self.orbit.distance * cos(pitch_r) * cos(yaw_r)
        self.camera.position = Vector3(x, y, z)
        self.camera.target = target

    def focus_origin(self) -> None:
        """reset the orbit target to the origin"""
        self.orbit.target = Vector3(0.0, 0.0, 0.0)
        self.orbit.distance = 10.0
        self.orbit.yaw = 45.0
        self.orbit.pitch = 30.0
        self.apply_orbit()

    def toggle_grid(self) -> None:
        """toggle ground grid visibility"""
        self.show_grid = not self.show_grid

    def toggle_heightfield_wireframe(self) -> None:
        """toggle heightfield solid vs wireframe draw"""
        self.show_heightfield_wireframe = not self.show_heightfield_wireframe

    def toggle_heightfield_shade_mode(self) -> None:
        """cycle default terrain shade vs sculpt-guide shade"""
        if self.heightfield_shade_mode is HeightfieldShadeMode.default:
            self.heightfield_shade_mode = HeightfieldShadeMode.sculpt_guide
        else:
            self.heightfield_shade_mode = HeightfieldShadeMode.default

    def toggle_sea_plane(self) -> None:
        """toggle sea plane visibility"""
        self.show_sea_plane = not self.show_sea_plane

    def add_nodes(self, nodes: Sequence[Node]) -> None:
        """insert or replace scene nodes"""
        self.nodes.add_nodes(nodes)

    def clear_nodes(self) -> None:
        """remove every scene node"""
        self.nodes.clear_nodes()
        end_gizmo_drag(self.gizmo)

    def set_selection(self, group_ids: Sequence[str]) -> None:
        """replace the active group selection"""
        self.nodes.set_selection(group_ids)
        end_gizmo_drag(self.gizmo)

    def clear_selection(self, ui: UiState | None = None) -> None:
        """clear the active group selection"""
        self.nodes.clear_selection()
        if ui is not None:
            ui.clear_road_polyline_selection()
            ui.clear_vector_shape_place()
        end_gizmo_drag(self.gizmo)

    def cancel_vector_shape_place_if_stale(self, ui: UiState) -> None:
        """drop pending place when selection leaves the target layer"""
        pending: VectorShapePlacePending | None = ui.vector_shape_place
        if pending is None:
            return
        selected_id: str
        for selected_id in self.nodes.selected_ids:
            if selected_id == pending.layer_id:
                return
            layer_id: str | None = find_vector_layer_ancestor(
                self.nodes.nodes, selected_id
            )
            if layer_id == pending.layer_id:
                return
        ui.clear_vector_shape_place()
        if ui.status.startswith("Click work plane to place"):
            ui.status = "Ready"

    def try_place_vector_shape(
        self,
        context: CommandContext,
        ray: Ray,
        heightmap_catalog: HeightmapCatalog,
        ui: UiState,
        *,
        heightfield_gpu: HeightfieldGpuState | None = None,
    ) -> bool:
        """commit pending add-shape at the work-plane hit; true if handled"""
        pending: VectorShapePlacePending | None = ui.vector_shape_place
        if pending is None:
            return False
        layer: Node | None = self.nodes.nodes.get(pending.layer_id)
        if layer is None or layer.vector_layer is None:
            ui.clear_vector_shape_place()
            return True
        hf_id: str | None = find_heightfield_group_for_descendant(
            self.nodes.nodes, pending.layer_id
        )
        if hf_id is None:
            ui.clear_vector_shape_place()
            return True
        plane_y: float = vector_layer_plane_y(
            self.nodes.nodes, pending.layer_id, hf_id
        )
        hf_world: Matrix = world_matrix(self.nodes.nodes, hf_id)
        hit_xz: tuple[float, float] | None = ray_hit_hf_plane_xz(
            ray, hf_world, plane_y
        )
        if hit_xz is None:
            return True
        label: str = pending.label if pending.label else pending.kind
        new_nodes: list[Node] = add_vector_shape(
            pending.layer_id,
            pending.kind,
            road=pending.road,
            translation=Vector3(hit_xz[0], 0.0, hit_xz[1]),
        )
        run_command(
            context, cmd_add_nodes, AddNodesEdit(tuple(new_nodes))
        )
        shape_id: str = new_nodes[0].id
        regenerate_vectors_touching(
            heightmap_catalog,
            self.nodes.nodes,
            [shape_id],
            defer_gpu=False,
            heightfield_gpu=heightfield_gpu,
        )
        run_command(
            context, cmd_set_selection, SetSelectionEdit((shape_id,))
        )
        ui.clear_vector_shape_place()
        ui.clear_road_polyline_selection()
        end_gizmo_drag(self.gizmo)
        ui.status = f"Added {label}"
        return True

    def register_mesh(self, mesh_id: MeshId, prepared: PreparedMesh) -> None:
        """insert or replace a prepared mesh in the mesh table"""
        self.mesh_table.add_or_replace(mesh_id, prepared)

    def has_mesh(self, mesh_id: MeshId) -> bool:
        """true when the mesh table already has this id"""
        return self.mesh_table.has_mesh(mesh_id)

    def unload_mesh(self, mesh_id: MeshId) -> None:
        """unload one prepared mesh if present; builtins are ignored"""
        if mesh_id in builtin_mesh_ids:
            return
        prepared: PreparedMesh | None = self.mesh_table.entries.pop(mesh_id, None)
        if prepared is not None:
            release_prepared_mesh(prepared)

    def mesh_shader(self) -> Shader:
        """return the lighting shader used for mesh uploads"""
        return self.lighting.shader

    def register_imported_mesh(self, imported: ImportedMesh) -> MeshId:
        """upload and register an imported mesh; return its mesh id"""
        mesh_id: MeshId = MeshId(mesh_id_for_import(imported))
        prepared: PreparedMesh = upload_imported_mesh(imported, self.lighting.shader)
        self.register_mesh(mesh_id, prepared)
        return mesh_id

    def clear_non_builtin_meshes(self) -> None:
        """unload every imported mesh; keep built-in GPU data"""
        self.mesh_table.clear_except(builtin_mesh_ids)

    def rebind_mesh_id(self, from_id: MeshId, to_id: MeshId) -> None:
        """move a prepared mesh to a new id (for stable scene-file ids)"""
        if from_id == to_id:
            return
        if not self.mesh_table.has_mesh(from_id):
            raise KeyError(f"mesh not registered: {from_id.name}")
        prepared: PreparedMesh = self.mesh_table.entries.pop(from_id)
        self.mesh_table.add_or_replace(to_id, prepared)

    def commit_drag_nodes(
        self, context: CommandContext, node_ids: Sequence[str]
    ) -> None:
        """journal final nodes after a gizmo/handle mouse-release"""
        if not node_ids:
            return
        final_nodes: list[Node] = []
        node_id: str
        for node_id in node_ids:
            node: Node | None = self.nodes.nodes.get(node_id)
            if node is None:
                continue
            final_nodes.append(node)
        if not final_nodes:
            return
        run_command(
            context,
            cmd_apply_transforms,
            ApplyTransformsEdit(tuple(final_nodes)),
        )

    def handle_selection_click(
        self,
        ray: Ray,
        heightmap_catalog: HeightmapCatalog,
        viewport_height_px: float,
        ui: UiState,
    ) -> None:
        """select a vector point, stroke, road polyline, mesh/heightfield, or clear"""
        apply_selection_click(
            self.nodes,
            self.mesh_table,
            self.draw_cache,
            self.gizmo,
            self.camera,
            ray,
            heightmap_catalog,
            viewport_height_px,
            ui,
            clear_selection=self.clear_selection,
            cancel_vector_shape_place_if_stale=self.cancel_vector_shape_place_if_stale,
        )

    def commit_road_vertex_move(
        self,
        context: CommandContext,
        usage_group_id: str,
        polyline_ids: Sequence[str],
        heightmap_catalog: HeightmapCatalog,
        road_parts: RoadPartsCatalog | None,
        *,
        endpoints: Sequence[RoadEndpointRef] | None = None,
    ) -> None:
        """re-fit placed pieces after vertex edit; rebuild meshes (ribbon if flatten)"""
        if not polyline_ids:
            self.road_vertex_prior_dirty = None
            return
        usage: Node | None = self.nodes.nodes.get(usage_group_id)
        if usage is None or usage.road_usage_group is None:
            self.road_vertex_prior_dirty = None
            return
        refreshed = refresh_placements_for_polylines(
            usage.road_usage_group, list(polyline_ids), road_parts
        )
        updated_usage: Node = set_usage_group_on_node(usage, refreshed)
        run_command(
            context,
            cmd_add_nodes,
            AddNodesEdit((updated_usage,)),
        )
        usage = self.nodes.nodes.get(usage_group_id)
        if usage is None or usage.road_usage_group is None:
            self.road_vertex_prior_dirty = None
            return
        if road_parts is not None:
            regenerate_road_piece_children(
                self.nodes,
                usage_group_id,
                road_parts,
                has_mesh=self.has_mesh,
                register_mesh=self.register_mesh,
                shader=self.mesh_shader(),
                heightmap_catalog=heightmap_catalog,
                polyline_ids=list(polyline_ids),
            )
        if usage.road_usage_group.ribbon_flatten:
            from builder.heightfield.road_sections.rasterize import (
                regenerate_road_sections_touching,
            )

            prior = self.road_vertex_prior_dirty
            self.road_vertex_prior_dirty = None
            current_dirty = None
            if endpoints is not None:
                current_dirty = dirty_aabb_for_road_endpoints(
                    usage.road_usage_group,
                    endpoints,
                    road_parts=road_parts,
                )
            dirty = union_aabb(prior, current_dirty)
            regenerate_road_sections_touching(
                heightmap_catalog,
                self.nodes.nodes,
                [usage_group_id],
                road_parts=road_parts,
                dirty_world_aabb=dirty,
                defer_gpu=True,
            )
        else:
            self.road_vertex_prior_dirty = None

    def handle_input(
        self,
        context: CommandContext,
        view_rect: Rectangle,
        ui_blocks_mouse: bool,
        heightmap_catalog: HeightmapCatalog,
        text_focused: bool,
        ui: UiState,
        *,
        block_left_click: bool = False,
        road_parts: RoadPartsCatalog | None = None,
    ) -> None:
        """dispatch fly, exclusive tools, place/select, then camera"""
        apply_keyboard_fly(self.orbit, text_focused, self.apply_orbit)
        fly_used_wheel: bool = apply_fly_wheel(self.orbit, text_focused)
        if (
            not text_focused
            and ui.vector_shape_place is not None
            and is_key_pressed(KeyboardKey.KEY_ESCAPE)
        ):
            ui.clear_vector_shape_place()
            if ui.status.startswith("Click work plane to place"):
                ui.status = "Ready"
        mouse: Vector2 = get_mouse_position()
        over: bool = mouse_in_rect(mouse, view_rect)
        if ui_blocks_mouse or not over:
            clear_camera_drags(self.camera_drag)
            if is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT):
                tool: ViewportTool
                for tool in self.tools:
                    tool.finish_if_active(
                        self, context, heightmap_catalog, road_parts
                    )
            return

        ray: Ray = viewport_world_ray(self.camera, mouse)
        for tool in self.tools:
            if tool.update(
                self,
                context,
                ray,
                view_rect,
                ui,
                heightmap_catalog,
                block_left_click=block_left_click,
                road_parts=road_parts,
            ):
                return

        if (
            not block_left_click
            and is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT)
        ):
            if ui.vector_shape_place is not None:
                self.try_place_vector_shape(
                    context,
                    ray,
                    heightmap_catalog,
                    ui,
                    heightfield_gpu=self.heightfield_gpu,
                )
                return
            self.handle_selection_click(
                ray, heightmap_catalog, float(view_rect.height), ui
            )
            return

        if is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_RIGHT):
            if ui.vector_shape_place is not None:
                ui.clear_vector_shape_place()
                if ui.status.startswith("Click work plane to place"):
                    ui.status = "Ready"

        update_camera_mouse(
            self.camera_drag,
            self.orbit,
            self.camera,
            mouse,
            fly_used_wheel,
            self.apply_orbit,
        )

    def draw(
        self,
        view_rect: Rectangle,
        heightmap_catalog: HeightmapCatalog,
        ui: UiState,
        *,
        sculpt_preview_center: Vector3 | None = None,
        sculpt_preview_radius: float = 0.0,
        road_parts: RoadPartsCatalog | None = None,
    ) -> None:
        """render the 3D scene into the viewport rectangle using scissor"""
        tick_deferred_gpu_flush(heightmap_catalog)
        begin_scissor_mode(
            int(view_rect.x),
            int(view_rect.y),
            int(view_rect.width),
            int(view_rect.height),
        )
        clear_background(Color(24, 26, 30, 255))

        self.lighting.update_view_position(self.camera.position)
        rl_set_clip_planes(view_distance_near, self.orbit.view_distance)
        begin_mode_3d(self.camera)
        if self.show_grid:
            draw_ground_grid(40, 1.0)
        draw_world_axes()
        draw_nodes_instanced(
            self.mesh_table, self.nodes, self.draw_cache, self.lighting
        )
        node_colors: dict[str, Color | None] = {
            node_id: palette_color(colored.color_index)
            for node_id, colored in self.nodes.nodes.items()
        }
        if self.heightfield_gpu is not None:
            draw_heightfields(
                self.heightfield_gpu,
                heightmap_catalog,
                self.nodes,
                self.draw_cache,
                self.lighting,
                self.camera.position,
                node_colors=node_colors,
                wireframe=self.show_heightfield_wireframe,
                show_sea=self.show_sea_plane,
                shade_mode=self.heightfield_shade_mode,
            )
        node: Node
        for node in self.nodes.nodes.values():
            if node.heightfield is not None and self.line_shader is not None:
                draw_vector_overlays(
                    heightmap_catalog,
                    self.nodes.nodes,
                    node,
                    self.camera,
                    float(view_rect.height),
                    self.line_shader,
                    self.line_batch,
                    self.nodes.selected_ids,
                    node_colors=node_colors,
                    heightfield_gpu=self.heightfield_gpu,
                    cache=self.vector_overlay_cache,
                    revision=self.nodes.revision,
                )
                live_road_ids: list[str] = []
                if self.road_vertex_tool.axis_drag is not None:
                    live_road_ids = dragged_polyline_ids(
                        self.road_vertex_tool.axis_drag
                    )
                elif self.road_vertex_tool.free_drag is not None:
                    live_road_ids = [
                        self.road_vertex_tool.free_drag.endpoint.polyline_id
                    ]
                draw_road_sections_overlays(
                    heightmap_catalog,
                    self.nodes.nodes,
                    node,
                    self.line_shader,
                    self.line_batch,
                    self.road_line_mesh_cache,
                    self.nodes.selected_ids,
                    ui.road_polyline_ids,
                    ui.road_endpoints,
                    node_colors=node_colors,
                    camera=self.camera,
                    viewport_height_px=float(view_rect.height),
                    road_parts=road_parts,
                    live_polyline_ids=live_road_ids,
                    heightfield_gpu=self.heightfield_gpu,
                )

        # flush scene draws, then submit gizmos with depth off and flush again
        # before restoring depth — otherwise EndMode3D draws them with depth on
        rl_draw_render_batch_active()
        rl_disable_depth_test()
        if sculpt_preview_center is not None and sculpt_preview_radius > 0.0:
            draw_sculpt_brush_preview(
                sculpt_preview_center,
                sculpt_preview_radius,
                ui_color_input_focus,
            )
        pivot: Vector3 | None = selection_pivot(self.nodes, self.nodes.selected_ids)
        draw_axes: dict[GizmoAxis, Vector3] | None = None
        draw_plane_handle: bool = (
            self.gizmo.mode is GizmoMode.translate
            and selection_is_vector_workplane_nodes(
                self.nodes, self.nodes.selected_ids
            )
        )
        if (
            self.gizmo.mode is GizmoMode.rotate
            and selection_is_vector_workplane_nodes(
                self.nodes, self.nodes.selected_ids
            )
        ):
            shape_draw: tuple[Vector3, dict[GizmoAxis, Vector3]] | None = (
                vector_shape_rotate_pivot_and_axes(
                    self.nodes, self.nodes.selected_ids
                )
            )
            if shape_draw is not None:
                pivot, draw_axes = shape_draw
        elif pivot is not None:
            rotation: Quaternion = selection_rotation(
                self.nodes, self.nodes.selected_ids
            )
            draw_axes = filter_gizmo_axes_for_selection(
                gizmo_axis_directions(self.gizmo.space, rotation),
                self.nodes,
                self.nodes.selected_ids,
                self.gizmo.mode,
            )
        if pivot is not None and draw_axes is not None:
            draw_gizmo(
                self.gizmo,
                pivot,
                draw_axes,
                gizmo_size(self.camera, pivot),
                plane_handle=draw_plane_handle,
            )
        if (
            ui.road_polyline_usage_group_id is not None
            and ui.road_endpoints
        ):
            vertex_context = selection_pivot_world(
                self.nodes.nodes,
                ui.road_polyline_usage_group_id,
                ui.road_endpoints,
            )
            if vertex_context is not None:
                vertex_pivot: Vector3
                hf_world_gizmo: Matrix
                vertex_pivot, hf_world_gizmo, _, _ = vertex_context
                draw_road_vertex_move_gizmo(
                    self.camera,
                    vertex_pivot,
                    hf_local_xz_axes(hf_world_gizmo),
                )
        rl_draw_render_batch_active()
        rl_enable_depth_test()

        end_mode_3d()
        end_scissor_mode()

    def unload(self) -> None:
        """release GPU resources and drop large CPU caches before process exit"""
        self.nodes.nodes.clear()
        self.nodes.selected_ids.clear()
        self.nodes.dirty_ids.clear()
        self.nodes.added_ids.clear()
        self.nodes.removed.clear()
        clear_draw_cache(self.draw_cache)
        if self.heightfield_gpu is not None:
            unload_heightfield_gpu(self.heightfield_gpu)
            self.heightfield_gpu = None
        self.mesh_table.unload()
        clear_line_mesh_cache(self.road_line_mesh_cache)
        if self.line_shader is not None:
            unload_line_shader(self.line_shader)
            self.line_shader = None
        self.lighting.unload()
