"""application session and main window loop"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pyray import (
    ConfigFlags,
    FilePathList,
    Font,
    KeyboardKey,
    Vector2,
    Vector3,
    begin_drawing,
    clear_background,
    close_window,
    end_drawing,
    ffi,
    get_fps,
    get_frame_time,
    get_mouse_position,
    get_screen_height,
    get_screen_width,
    init_window,
    is_file_dropped,
    is_window_ready,
    load_dropped_files,
    set_config_flags,
    set_exit_key,
    set_target_fps,
    unload_dropped_files,
    window_should_close,
)

from builder.application.application_state import ApplicationState
from builder.application.color_palette_frame import (
    ColorPaletteDrawState,
    update_color_palette_frame,
)
from builder.application.dock_layout_frame import (
    DockLayoutFrameState,
    update_dock_layout_frame,
)
from builder.application.dock_panels_frame import (
    DockPanelsDrawState,
    draw_dock_panels_frame,
    update_dock_panels_frame,
)
from builder.application.file_browser_frame import (
    FileBrowserDrawState,
    update_file_browser_frame,
)
from builder.application.list_picker_frame import (
    ListPickerDrawState,
    update_list_picker_frame,
)
from builder.application.menu_bars_frame import (
    MenuBarsDrawState,
    draw_menu_bars_frame,
    update_menu_bars_frame,
)
from builder.application.sculpt_frame import SculptSession, update_sculpt_frame
from builder.commands.file import import_mesh_from_path
from builder.generators.regenerate import selected_parametric_group
from builder.heightfield.regenerate import selected_or_ancestor_heightfield_group
from builder.heightfield.road_sections.pick import (
    clear_road_polyline_selection_if_stale,
)
from builder.scene.scene_types import Node
from builder.session_journal import log_exception
from builder.ui.color_palette_popup import draw_color_palette_popup
from builder.ui.file_browser import draw_file_browser
from builder.ui.font import load_app_font, unload_app_font
from builder.ui.param_ui import sync_properties_focus
from builder.ui.list_picker import draw_list_picker
from builder.ui.modifiers_panel import sync_modifiers_focus
from builder.ui.road_sections_panel import selected_road_sections_layer
from builder.ui.theme import ui_color_bg, ui_font_size
from builder.ui.ui_state import UiState
from builder.ui.vector_layer_panel import selected_vector_layer_group
from builder.ui.vector_shape_panel import selected_vector_shape_group
from builder.ui.widgets import draw_status_bar, is_point_in_rect
from builder.view.viewport import Viewport


def dropped_path_string(raw: Any) -> str:
    """decode a FilePathList.paths entry (str, bytes, or cffi char*)"""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="surrogateescape")
    # cffi char* — str(cdata) is a pointer repr, not the path text
    text: bytes | str = ffi.string(raw)
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="surrogateescape")
    return text


def apply_text_exit_key(ui: UiState) -> None:
    """disable window-close-on-escape while typing or a modal dialog is open"""
    if (
        ui.focus is not None
        or ui.file_browser is not None
        or ui.list_picker is not None
        or ui.color_palette is not None
        or ui.vector_shape_place is not None
    ):
        set_exit_key(0)
    else:
        set_exit_key(KeyboardKey.KEY_ESCAPE)


class Application:
    """owns session state and runs the main loop

    Structurally satisfies ``CommandContext`` (application, scene, ui)
    Construct only after the raylib window exists so ``scene`` and ``font``
    can be created up front
    """

    def __init__(self, scene: Viewport, font: Font) -> None:
        self.application: ApplicationState = ApplicationState()
        self.scene: Viewport = scene
        self.scene.nodes.journal = self.application.journal
        self.ui: UiState = UiState(status=self.application.importer.status_message())
        self.font: Font = font
        self.sculpt: SculptSession = SculptSession()

    def handle_dropped_files(self) -> None:
        """import the first dropped .fbx, or report why nothing was imported"""
        if not is_file_dropped():
            return
        dropped: FilePathList = load_dropped_files()
        try:
            count: int = int(dropped.count)
            if count <= 0:
                return
            seen: list[str] = []
            index: int
            for index in range(count):
                path: str = dropped_path_string(dropped.paths[index])
                seen.append(path)
                if not self.application.importer.has_valid_suffix(path):
                    continue
                try:
                    self.application.journal.record("import_mesh", path=path)
                    import_mesh_from_path(self, path)
                except (OSError, RuntimeError, ValueError) as exc:
                    log_exception("dropped mesh import failed", exc)
                    self.ui.status = f"Import failed: {exc}"
                return
            sample: str = Path(seen[0]).name if seen else "?"
            self.ui.status = (
                f"Dropped {count} file(s); none were .fbx " f"(got '{sample}')"
            )
        finally:
            unload_dropped_files(dropped)

    def frame(self) -> None:
        """define the UI layout"""
        self.handle_dropped_files()
        group: Node | None = selected_parametric_group(self.scene.nodes)
        if group is None:
            group = selected_or_ancestor_heightfield_group(self.scene.nodes)
        vector_shape: Node | None = selected_vector_shape_group(self.scene.nodes)
        vector_layer: Node | None = None
        road_sections_layer: Node | None = None
        if vector_shape is None:
            vector_layer = selected_vector_layer_group(self.scene.nodes)
        if vector_shape is None and vector_layer is None:
            road_sections_layer = selected_road_sections_layer(self.scene.nodes)
        sync_properties_focus(self.ui, group)
        sync_modifiers_focus(self.ui, group)
        apply_text_exit_key(self.ui)
        if clear_road_polyline_selection_if_stale(
            self.scene.nodes.nodes,
            self.ui.road_polyline_usage_group_id,
            self.ui.road_polyline_ids,
            self.scene.nodes.selected_ids,
        ):
            self.ui.clear_road_polyline_selection()

        show_properties: bool = (
            group is not None
            or vector_shape is not None
            or vector_layer is not None
            or road_sections_layer is not None
        )
        show_modifiers: bool = group is not None and group.generator is not None
        docks: DockLayoutFrameState = update_dock_layout_frame(
            self,
            show_properties=show_properties,
            show_modifiers=show_modifiers,
        )
        menu_bars: MenuBarsDrawState = update_menu_bars_frame(
            self,
            self.font,
            docks.layout,
            modal_open=docks.modal_open,
        )
        panels: DockPanelsDrawState = update_dock_panels_frame(
            self,
            docks.layout,
            modal_open=docks.modal_open,
            active_left=docks.active_left,
            active_right=docks.active_right,
            group=group,
            vector_shape=vector_shape,
            vector_layer=vector_layer,
            road_sections_layer=road_sections_layer,
        )

        browser: FileBrowserDrawState = update_file_browser_frame(self)
        picker: ListPickerDrawState = update_list_picker_frame(self)
        palette: ColorPaletteDrawState = update_color_palette_frame(self)

        mouse: Vector2 = get_mouse_position()
        ui_over: bool = docks.modal_open or (
            is_point_in_rect(mouse.x, mouse.y, docks.layout.menu)
            or (
                len(docks.left_tabs) > 0
                and is_point_in_rect(mouse.x, mouse.y, docks.layout.left_dock)
            )
            or (
                len(docks.right_tabs) > 0
                and is_point_in_rect(mouse.x, mouse.y, docks.layout.right_dock)
            )
            or is_point_in_rect(mouse.x, mouse.y, docks.layout.status)
            or self.ui.dock_resize.side is not None
        )
        sculpting: bool = update_sculpt_frame(
            self,
            self.sculpt,
            ui_over=ui_over,
            heightfield_group=panels.heightfield_group,
        )
        self.scene.handle_input(
            self,
            docks.layout.viewport,
            ui_over,
            self.application.heightmap_catalog,
            text_focused=(
                self.ui.focus is not None
                or self.ui.file_browser is not None
                or self.ui.list_picker is not None
                or self.ui.color_palette is not None
            ),
            ui=self.ui,
            block_left_click=sculpting and not ui_over,
            road_parts=self.application.road_parts,
        )

        begin_drawing()
        clear_background(ui_color_bg)
        preview_center: Vector3 | None = (
            None if self.sculpt.hover is None else self.sculpt.hover.world_point
        )
        preview_radius: float = (
            self.ui.sculpt_radius if self.sculpt.hover is not None else 0.0
        )
        self.scene.draw(
            docks.layout.viewport,
            self.application.heightmap_catalog,
            self.ui,
            sculpt_preview_center=preview_center,
            sculpt_preview_radius=preview_radius,
            road_parts=self.application.road_parts,
        )
        draw_menu_bars_frame(self, self.font, docks.layout, menu_bars)
        draw_dock_panels_frame(
            self,
            self.font,
            docks.layout,
            left_tabs=docks.left_tabs,
            right_tabs=docks.right_tabs,
            active_left=docks.active_left,
            active_right=docks.active_right,
            state=panels,
        )
        orbit_target: Vector3 | None = self.scene.orbit.target
        assert orbit_target is not None
        draw_status_bar(
            self.font,
            docks.layout.status,
            self.ui.status,
            fps=get_fps(),
            frame_ms=get_frame_time() * 1000.0,
            look=(
                f"look {orbit_target.x:.1f} {orbit_target.z:.1f}"
                f"  d {self.scene.orbit.distance:.0f}"
            ),
        )
        if self.ui.file_browser is not None and browser.window is not None:
            draw_file_browser(
                self.font,
                self.ui.file_browser,
                browser.rows,
                browser.buttons,
                browser.window,
                get_screen_width(),
                get_screen_height(),
            )
        if self.ui.list_picker is not None and picker.window is not None:
            draw_list_picker(
                self.font,
                self.ui.list_picker,
                picker.rows,
                picker.buttons,
                picker.window,
                get_screen_width(),
                get_screen_height(),
            )
        if self.ui.color_palette is not None and palette.window is not None:
            draw_color_palette_popup(
                self.font,
                self.ui.color_palette,
                palette.swatches,
                palette.window,
                get_screen_width(),
                get_screen_height(),
            )
        end_drawing()

    def run(self) -> None:
        while not window_should_close() and not self.application.should_close:
            try:
                self.frame()
            except Exception as exc:
                log_exception("frame failed", exc)
                raise

    def shutdown(self) -> None:
        """release GPU resources owned by this session"""
        self.scene.unload()
        unload_app_font(self.font)


def open_window() -> None:
    """create the raylib window (required before GPU resources)"""
    set_config_flags(ConfigFlags.FLAG_WINDOW_RESIZABLE | ConfigFlags.FLAG_MSAA_4X_HINT)
    init_window(1280, 720, "Builder")
    if not is_window_ready():
        raise RuntimeError("failed to create application window")
    set_target_fps(60)
    set_exit_key(KeyboardKey.KEY_ESCAPE)


def run_application() -> None:
    """open the window, build the application, run until quit, then tear down"""
    open_window()
    font: Font = load_app_font(ui_font_size)

    scene: Viewport
    try:
        scene = Viewport()
    except RuntimeError as exc:
        log_exception("viewport init failed", exc)
        unload_app_font(font)
        close_window()
        raise

    app: Application = Application(scene=scene, font=font)
    app.application.journal.begin_session()
    try:
        app.run()
    except Exception as exc:
        log_exception("application crashed", exc)
        raise
    finally:
        app.application.journal.close()
        app.shutdown()
        close_window()
