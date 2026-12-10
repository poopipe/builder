"""file browser update and purpose dispatch for one frame"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pyray import Rectangle, get_screen_height, get_screen_width

from builder.commands.command_context import CommandContext
from builder.commands.file import (
    apply_export_heightfield_fbx_path,
    apply_export_heightmap_path,
    apply_export_tb_roads_path,
    apply_import_heightfield_albedo_path,
    apply_import_heightmap_path,
    apply_import_mesh_path,
    apply_import_road_shp_path,
    apply_import_tb_objects_path,
    apply_open_scene_path,
    apply_save_scene_path,
    remember_browser_directory,
)
from builder.ui.file_browser import (
    BrowserRow,
    FileBrowserCancel,
    FileBrowserFrameResult,
    FileBrowserPurpose,
    update_file_browser,
)
from builder.ui.widgets import Button


@dataclass
class FileBrowserDrawState:
    """geometry for drawing the file browser this frame"""

    rows: list[BrowserRow]
    buttons: list[Button]
    window: Rectangle | None


def update_file_browser_frame(context: CommandContext) -> FileBrowserDrawState:
    """run file browser input and dispatch confirmed paths"""
    rows: list[BrowserRow] = []
    buttons: list[Button] = []
    window: Rectangle | None = None
    if context.ui.file_browser is None:
        return FileBrowserDrawState(rows, buttons, window)

    browser_result: FileBrowserFrameResult
    browser_result, rows, buttons, window = update_file_browser(
        context.ui.file_browser,
        get_screen_width(),
        get_screen_height(),
    )
    match browser_result:
        case FileBrowserCancel.cancelled:
            remember_browser_directory(context, context.ui.file_browser)
            context.ui.file_browser = None
            context.ui.heightfield_layer_target = None
            context.ui.heightfield_layer_replace_index = None
            context.ui.road_sections_import_target = None
            context.ui.tb_import_target = None
            context.ui.status = "Cancelled"
        case Path() as chosen:
            purpose: FileBrowserPurpose = context.ui.file_browser.purpose
            remember_browser_directory(context, context.ui.file_browser)
            context.ui.file_browser = None
            match purpose:
                case FileBrowserPurpose.open_scene:
                    apply_open_scene_path(context, chosen)
                case FileBrowserPurpose.save_scene:
                    apply_save_scene_path(context, chosen)
                case FileBrowserPurpose.import_mesh:
                    apply_import_mesh_path(context, chosen)
                case FileBrowserPurpose.import_heightmap:
                    apply_import_heightmap_path(context, chosen)
                case FileBrowserPurpose.export_heightmap:
                    apply_export_heightmap_path(context, chosen)
                case FileBrowserPurpose.import_road_shp:
                    apply_import_road_shp_path(context, chosen)
                case FileBrowserPurpose.import_heightfield_albedo:
                    apply_import_heightfield_albedo_path(context, chosen)
                case FileBrowserPurpose.export_tb_roads:
                    apply_export_tb_roads_path(context, chosen)
                case FileBrowserPurpose.import_tb_objects:
                    apply_import_tb_objects_path(context, chosen)
                case FileBrowserPurpose.export_heightfield_fbx:
                    apply_export_heightfield_fbx_path(context, chosen)
        case None:
            pass
    return FileBrowserDrawState(rows, buttons, window)
