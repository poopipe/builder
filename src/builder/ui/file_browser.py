"""in-app modal file browser for open/save"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

from pyray import (
    Color,
    Font,
    KeyboardKey,
    MouseButton,
    Rectangle,
    Vector2,
    begin_scissor_mode,
    draw_rectangle,
    draw_rectangle_lines_ex,
    draw_rectangle_rec,
    draw_text_ex,
    end_scissor_mode,
    get_mouse_position,
    get_mouse_wheel_move,
    get_time,
    is_key_pressed,
    is_mouse_button_down,
    is_mouse_button_pressed,
    is_mouse_button_released,
)

from builder.ui.text_field import (
    TextAction,
    TextEdit,
    begin_edit,
    draw_text_field,
    handle_text_keys,
)
from builder.ui.theme import (
    ui_button_gap,
    ui_button_height,
    ui_color_border,
    ui_color_button,
    ui_color_button_hover,
    ui_color_button_press,
    ui_color_overlay,
    ui_color_panel,
    ui_color_selection,
    ui_color_text,
    ui_double_click_sec,
    ui_file_browser_height,
    ui_file_browser_width,
    ui_font_size,
    ui_pad,
)
from builder.ui.widgets import Button, draw_button, is_point_in_rect, update_button


class FileBrowserMode(IntEnum):
    open = 0
    save = 1


class FileBrowserPurpose(IntEnum):
    open_scene = 0
    save_scene = 1
    import_mesh = 2
    import_heightmap = 3
    export_heightmap = 4
    import_road_shp = 5
    import_heightfield_albedo = 6
    export_tb_roads = 7
    import_tb_objects = 8
    export_heightfield_fbx = 9


class FileBrowserCancel(IntEnum):
    cancelled = 0


type FileBrowserFrameResult = Path | FileBrowserCancel | None
filename_blocked_chars: str = '"*?<>|'


@dataclass(frozen=True)
class BrowserEntry:
    """one directory listing row"""

    name: str
    is_dir: bool
    path: Path


def normalize_filter_suffixes(
    filter_suffixes: str | tuple[str, ...],
) -> tuple[str, ...]:
    """accept a single suffix or tuple; store lowercase"""
    if isinstance(filter_suffixes, str):
        return (filter_suffixes.lower(),)
    return tuple(suffix.lower() for suffix in filter_suffixes)


@dataclass
class FileBrowserState:
    """mutable modal file browser session"""

    mode: FileBrowserMode
    purpose: FileBrowserPurpose
    directory: Path
    filter_suffixes: tuple[str, ...]
    path_edit: TextEdit | None = None
    filename: str = ""
    filename_edit: TextEdit | None = None
    scroll: float = 0.0
    selected_name: str | None = None
    last_click_name: str | None = None
    last_click_time: float = 0.0
    error: str = ""


@dataclass
class BrowserRow:
    """laid-out listing row"""

    entry: BrowserEntry
    rect: Rectangle = field(default_factory=lambda: Rectangle(0, 0, 0, 0))
    is_hovered: bool = False
    is_pressed: bool = False
    is_selected: bool = False


def starting_directory(scene_path: Path | None) -> Path:
    """prefer the current scene folder, else cwd"""
    if scene_path is not None:
        return scene_path.resolve().parent
    return Path.cwd().resolve()


def remembered_browser_directory(
    directories: dict[FileBrowserPurpose, Path],
    purpose: FileBrowserPurpose,
    scene_path: Path | None,
) -> Path:
    """last folder for this purpose when it still exists, else scene folder / cwd"""
    last: Path | None = directories.get(purpose)
    if last is not None and last.is_dir():
        return last.resolve()
    return starting_directory(scene_path)


def remember_browser_directory(
    directories: dict[FileBrowserPurpose, Path],
    browser: FileBrowserState,
) -> None:
    """store the browser's current folder for this purpose"""
    directories[browser.purpose] = browser.directory.resolve()


def browser_title(purpose: FileBrowserPurpose) -> str:
    """dialog title for a browser purpose"""
    match purpose:
        case FileBrowserPurpose.open_scene:
            return "Open scene"
        case FileBrowserPurpose.save_scene:
            return "Save scene"
        case FileBrowserPurpose.import_mesh:
            return "Import mesh"
        case FileBrowserPurpose.import_heightmap:
            return "Add heightmap"
        case FileBrowserPurpose.export_heightmap:
            return "Export heightmap"
        case FileBrowserPurpose.import_road_shp:
            return "Import road shapefile"
        case FileBrowserPurpose.import_heightfield_albedo:
            return "Set heightfield albedo"
        case FileBrowserPurpose.export_tb_roads:
            return "Export TB road objects"
        case FileBrowserPurpose.import_tb_objects:
            return "Import TB objects"
        case FileBrowserPurpose.export_heightfield_fbx:
            return "Export heightfield FBX"


def browser_confirm_label(purpose: FileBrowserPurpose) -> str:
    """confirm button label for a browser purpose"""
    match purpose:
        case FileBrowserPurpose.open_scene:
            return "Open"
        case FileBrowserPurpose.save_scene:
            return "Save"
        case FileBrowserPurpose.import_mesh:
            return "Import"
        case FileBrowserPurpose.import_heightmap:
            return "Add"
        case FileBrowserPurpose.export_heightmap:
            return "Export"
        case FileBrowserPurpose.import_road_shp:
            return "Import"
        case FileBrowserPurpose.import_heightfield_albedo:
            return "Set"
        case FileBrowserPurpose.export_tb_roads:
            return "Export"
        case FileBrowserPurpose.import_tb_objects:
            return "Import"
        case FileBrowserPurpose.export_heightfield_fbx:
            return "Export"


def make_open_browser(
    directory: Path,
    filter_suffixes: str | tuple[str, ...],
    purpose: FileBrowserPurpose = FileBrowserPurpose.open_scene,
) -> FileBrowserState:
    """open-mode browser rooted at directory"""
    return FileBrowserState(
        mode=FileBrowserMode.open,
        purpose=purpose,
        directory=directory.resolve(),
        filter_suffixes=normalize_filter_suffixes(filter_suffixes),
    )


def make_save_browser(
    directory: Path,
    filter_suffixes: str | tuple[str, ...],
    initial_name: str,
    purpose: FileBrowserPurpose = FileBrowserPurpose.save_scene,
) -> FileBrowserState:
    """save-mode browser with a suggested filename"""
    return FileBrowserState(
        mode=FileBrowserMode.save,
        purpose=purpose,
        directory=directory.resolve(),
        filter_suffixes=normalize_filter_suffixes(filter_suffixes),
        filename=initial_name,
        filename_edit=begin_edit(initial_name),
    )


def make_import_browser(directory: Path, filter_suffix: str) -> FileBrowserState:
    """open-mode browser for importing a mesh file"""
    return make_open_browser(
        directory, filter_suffix, purpose=FileBrowserPurpose.import_mesh
    )


def make_heightmap_browser(
    directory: Path,
    filter_suffixes: str | tuple[str, ...] = (".png", ".asc"),
) -> FileBrowserState:
    """open-mode browser for importing a heightmap (.png / .asc)"""
    return make_open_browser(
        directory, filter_suffixes, purpose=FileBrowserPurpose.import_heightmap
    )


def make_heightmap_export_browser(
    directory: Path,
    filter_suffix: str,
    initial_name: str,
) -> FileBrowserState:
    """save-mode browser for exporting a composited heightmap"""
    return make_save_browser(
        directory,
        filter_suffix,
        initial_name,
        purpose=FileBrowserPurpose.export_heightmap,
    )


def make_heightfield_fbx_export_browser(
    directory: Path,
    initial_name: str = "height.fbx",
) -> FileBrowserState:
    """save-mode browser for exporting heightfield tile meshes as fbx"""
    return make_save_browser(
        directory,
        ".fbx",
        initial_name,
        purpose=FileBrowserPurpose.export_heightfield_fbx,
    )


def make_road_shp_browser(directory: Path) -> FileBrowserState:
    """open-mode browser for importing a road shapefile"""
    return make_open_browser(
        directory, ".shp", purpose=FileBrowserPurpose.import_road_shp
    )


def make_heightfield_albedo_browser(directory: Path) -> FileBrowserState:
    """open-mode browser for a heightfield albedo image"""
    return make_open_browser(
        directory,
        (".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp"),
        purpose=FileBrowserPurpose.import_heightfield_albedo,
    )


def make_tb_roads_export_browser(
    directory: Path,
    initial_name: str = "import_roads.txt",
) -> FileBrowserState:
    """save-mode browser; chosen path's parent receives import_<kit>.txt files"""
    return make_save_browser(
        directory,
        ".txt",
        initial_name,
        purpose=FileBrowserPurpose.export_tb_roads,
    )


def make_tb_objects_browser(directory: Path) -> FileBrowserState:
    """open-mode browser for a terrain builder object-import .txt"""
    return make_open_browser(
        directory, ".txt", purpose=FileBrowserPurpose.import_tb_objects
    )


def parent_directory(path: Path) -> Path | None:
    """return parent, or None at filesystem root"""
    resolved: Path = path.resolve()
    parent: Path = resolved.parent
    if parent == resolved:
        return None
    return parent


def list_browser_entries(
    directory: Path, filter_suffixes: tuple[str, ...]
) -> list[BrowserEntry]:
    """directories first, then files matching any filter suffix"""
    allowed: set[str] = set(filter_suffixes)
    entries: list[BrowserEntry] = []
    try:
        children: list[Path] = list(directory.iterdir())
    except OSError as exc:
        raise OSError(f"cannot read {directory}: {exc}") from exc
    child: Path
    for child in children:
        try:
            is_dir: bool = child.is_dir()
        except OSError:
            continue
        if is_dir:
            entries.append(BrowserEntry(name=child.name, is_dir=True, path=child))
            continue
        if child.suffix.lower() in allowed:
            entries.append(BrowserEntry(name=child.name, is_dir=False, path=child))
    entries.sort(key=lambda item: (not item.is_dir, item.name.lower()))
    return entries


def ensure_suffix(path: Path, suffix: str) -> Path:
    """append suffix when missing"""
    if path.suffix.lower() == suffix.lower():
        return path
    return path.with_suffix(suffix)


def filter_suffix_label(filter_suffixes: tuple[str, ...]) -> str:
    """human-readable suffix list for errors"""
    return "/".join(filter_suffixes)


def browser_window_rect(screen_w: int, screen_h: int) -> Rectangle:
    """centered dialog rect"""
    width: float = min(ui_file_browser_width, float(screen_w) - 40.0)
    height: float = min(ui_file_browser_height, float(screen_h) - 40.0)
    return Rectangle(
        (float(screen_w) - width) * 0.5,
        (float(screen_h) - height) * 0.5,
        width,
        height,
    )


def navigate_to(state: FileBrowserState, directory: Path) -> None:
    """enter a directory and reset list selection"""
    state.directory = directory.resolve()
    state.path_edit = None
    state.scroll = 0.0
    state.selected_name = None
    state.last_click_name = None
    state.error = ""


def resolve_confirm_path(state: FileBrowserState) -> Path | None:
    """path for Open/Save confirm, or None if invalid"""
    match state.mode:
        case FileBrowserMode.open:
            if state.selected_name is None:
                state.error = "select a file"
                return None
            path: Path = state.directory / state.selected_name
            if not path.is_file():
                state.error = "select a file"
                return None
            if path.suffix.lower() not in state.filter_suffixes:
                state.error = f"choose a {filter_suffix_label(state.filter_suffixes)} file"
                return None
            return path.resolve()
        case FileBrowserMode.save:
            name: str = state.filename.strip()
            if name == "":
                state.error = "enter a file name"
                return None
            primary_suffix: str = state.filter_suffixes[0]
            return ensure_suffix(
                state.directory / name, primary_suffix
            ).resolve()


def handle_path_typing(state: FileBrowserState) -> None:
    """edit the current directory and navigate on Enter"""
    edit: TextEdit | None = state.path_edit
    if edit is None:
        return
    action: TextAction = handle_text_keys(edit)
    if action is TextAction.cancel:
        state.path_edit = None
        return
    if action in (TextAction.focus_next, TextAction.focus_prev):
        state.path_edit = None
        match state.mode:
            case FileBrowserMode.save:
                state.filename_edit = begin_edit(state.filename)
            case FileBrowserMode.open:
                pass
        return
    if action is not TextAction.commit:
        return
    typed: Path = Path(edit.text).expanduser()
    candidate: Path = (
        typed if typed.is_absolute() else state.directory / typed
    ).resolve()
    if not candidate.is_dir():
        state.error = f"not a directory: {candidate}"
        return
    navigate_to(state, candidate)


def handle_filename_typing(state: FileBrowserState) -> bool:
    """edit save filename while focused; true when Enter asks to confirm"""
    edit: TextEdit | None = state.filename_edit
    if edit is None:
        return False
    action: TextAction = handle_text_keys(edit, blocked_chars=filename_blocked_chars)
    state.filename = edit.text
    if action is TextAction.cancel:
        state.filename_edit = None
        return False
    if action in (TextAction.focus_next, TextAction.focus_prev):
        state.filename_edit = None
        state.path_edit = begin_edit(str(state.directory))
        return False
    return action is TextAction.commit


def activate_entry(
    state: FileBrowserState, entry: BrowserEntry
) -> FileBrowserFrameResult:
    """navigate dirs; select/open files"""
    if entry.is_dir:
        navigate_to(state, entry.path)
        return None
    state.selected_name = entry.name
    state.error = ""
    match state.mode:
        case FileBrowserMode.save:
            state.filename = entry.name
            state.filename_edit = None
            return None
        case FileBrowserMode.open:
            pass
    now: float = get_time()
    is_double: bool = (
        state.last_click_name == entry.name
        and (now - state.last_click_time) <= ui_double_click_sec
    )
    state.last_click_name = entry.name
    state.last_click_time = now
    if is_double:
        chosen: Path | None = resolve_confirm_path(state)
        return chosen
    return None


def update_file_browser(
    state: FileBrowserState,
    screen_w: int,
    screen_h: int,
) -> tuple[FileBrowserFrameResult, list[BrowserRow], list[Button], Rectangle]:
    """handle input; return (result, rows, buttons, window)"""
    window: Rectangle = browser_window_rect(screen_w, screen_h)
    title_h: float = float(ui_font_size + ui_pad)
    path_h: float = float(ui_button_height)
    footer_h: float = float(ui_button_height + ui_pad * 2)
    name_h: float = (
        float(ui_button_height + ui_pad)
        if state.mode is FileBrowserMode.save
        else 0.0
    )
    list_top: float = window.y + ui_pad + title_h + path_h + ui_pad
    path_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        window.y + ui_pad + title_h,
        window.width - ui_pad * 2.0,
        path_h,
    )
    list_h: float = max(
        0.0,
        window.height - ui_pad * 2.0 - title_h - path_h - ui_pad - name_h - footer_h,
    )
    list_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        list_top,
        window.width - ui_pad * 2.0,
        list_h,
    )
    name_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        list_top + list_h + ui_pad,
        window.width - ui_pad * 2.0,
        float(ui_button_height),
    )
    btn_y: float = window.y + window.height - ui_pad - float(ui_button_height)
    btn_w: float = 88.0
    cancel_rect: Rectangle = Rectangle(
        window.x + window.width - ui_pad - btn_w,
        btn_y,
        btn_w,
        float(ui_button_height),
    )
    confirm_rect: Rectangle = Rectangle(
        cancel_rect.x - ui_button_gap - btn_w,
        btn_y,
        btn_w,
        float(ui_button_height),
    )
    up_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        btn_y,
        72.0,
        float(ui_button_height),
    )

    result: FileBrowserFrameResult = None
    if (
        is_key_pressed(KeyboardKey.KEY_ESCAPE)
        and state.path_edit is None
        and state.filename_edit is None
    ):
        return FileBrowserCancel.cancelled, [], [], window

    name_confirmed: bool = False
    if state.path_edit is not None:
        handle_path_typing(state)
    elif state.filename_edit is not None:
        name_confirmed = handle_filename_typing(state)

    entries: list[BrowserEntry] = []
    try:
        entries = list_browser_entries(state.directory, state.filter_suffixes)
    except OSError as exc:
        state.error = str(exc)

    row_h: float = float(ui_button_height)
    content_h: float = max(0.0, len(entries) * (row_h + ui_button_gap) - ui_button_gap)
    max_scroll: float = max(0.0, content_h - list_h)
    mouse: Vector2 = get_mouse_position()
    if is_point_in_rect(mouse.x, mouse.y, list_rect):
        wheel: float = get_mouse_wheel_move()
        if wheel != 0.0:
            state.scroll -= wheel * row_h
    state.scroll = max(0.0, min(max_scroll, state.scroll))

    left_down: bool = is_mouse_button_down(MouseButton.MOUSE_BUTTON_LEFT)
    left_pressed: bool = is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_LEFT)
    left_released: bool = is_mouse_button_released(MouseButton.MOUSE_BUTTON_LEFT)
    pointer_in_list: bool = is_point_in_rect(mouse.x, mouse.y, list_rect)

    rows: list[BrowserRow] = []
    y: float = list_top - state.scroll
    entry: BrowserEntry
    for entry in entries:
        row: BrowserRow = BrowserRow(
            entry=entry,
            rect=Rectangle(list_rect.x, y, list_rect.width, row_h),
            is_selected=state.selected_name == entry.name,
        )
        row.is_hovered = is_point_in_rect(mouse.x, mouse.y, row.rect)
        row.is_pressed = row.is_hovered and left_down
        visible: bool = (
            row.rect.y + row.rect.height > list_rect.y
            and row.rect.y < list_rect.y + list_rect.height
        )
        if pointer_in_list and visible and row.is_hovered and left_released:
            activated: FileBrowserFrameResult = activate_entry(state, entry)
            if activated is not None:
                result = activated
        rows.append(row)
        y += row_h + ui_button_gap

    if left_pressed:
        if is_point_in_rect(mouse.x, mouse.y, path_rect):
            state.path_edit = begin_edit(str(state.directory))
            state.filename_edit = None
        elif state.mode is FileBrowserMode.save and is_point_in_rect(
            mouse.x, mouse.y, name_rect
        ):
            state.filename_edit = begin_edit(state.filename)
            state.path_edit = None
        elif not is_point_in_rect(mouse.x, mouse.y, confirm_rect):
            state.path_edit = None
            state.filename_edit = None

    def confirm() -> None:
        nonlocal result
        chosen: Path | None = resolve_confirm_path(state)
        if chosen is not None:
            result = chosen

    def cancel() -> None:
        nonlocal result
        result = FileBrowserCancel.cancelled

    def go_up() -> None:
        parent: Path | None = parent_directory(state.directory)
        if parent is None:
            state.error = "already at drive root"
            return
        navigate_to(state, parent)

    confirm_label: str = browser_confirm_label(state.purpose)
    buttons: list[Button] = [
        Button("Up", go_up, up_rect),
        Button(confirm_label, confirm, confirm_rect),
        Button("Cancel", cancel, cancel_rect),
    ]
    button: Button
    for button in buttons:
        update_button(button, mouse, left_down, left_released)

    if name_confirmed:
        confirm()

    return result, rows, buttons, window


def draw_browser_row(font: Font, row: BrowserRow) -> None:
    """draw one directory listing row"""
    color: Color
    if row.is_selected:
        color = ui_color_selection
    elif row.is_pressed:
        color = ui_color_button_press
    elif row.is_hovered:
        color = ui_color_button_hover
    else:
        color = ui_color_button
    draw_rectangle_rec(row.rect, color)
    draw_rectangle_lines_ex(row.rect, 1, ui_color_border)
    prefix: str = "[dir] " if row.entry.is_dir else "      "
    label: str = prefix + row.entry.name
    draw_text_ex(
        font,
        label,
        Vector2(row.rect.x + 8.0, row.rect.y + 4.0),
        float(ui_font_size),
        0,
        ui_color_text,
    )


def draw_file_browser(
    font: Font,
    state: FileBrowserState,
    rows: list[BrowserRow],
    buttons: list[Button],
    window: Rectangle,
    screen_w: int,
    screen_h: int,
) -> None:
    """draw dim overlay and browser dialog"""
    draw_rectangle(0, 0, screen_w, screen_h, ui_color_overlay)
    draw_rectangle_rec(window, ui_color_panel)
    draw_rectangle_lines_ex(window, 1, ui_color_border)

    title: str = browser_title(state.purpose)
    draw_text_ex(
        font,
        title,
        Vector2(window.x + ui_pad, window.y + ui_pad),
        float(ui_font_size),
        0,
        ui_color_text,
    )
    title_h: float = float(ui_font_size + ui_pad)
    path_h: float = float(ui_button_height)
    path_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        window.y + ui_pad + title_h,
        window.width - ui_pad * 2.0,
        path_h,
    )
    path_edit: TextEdit | None = state.path_edit
    draw_text_field(
        font,
        path_rect,
        path_edit.text if path_edit is not None else str(state.directory),
        focused=path_edit is not None,
        caret=path_edit.caret if path_edit is not None else 0,
        mark=path_edit.mark if path_edit is not None else None,
    )

    footer_h: float = float(ui_button_height + ui_pad * 2)
    name_h: float = (
        float(ui_button_height + ui_pad)
        if state.mode is FileBrowserMode.save
        else 0.0
    )
    list_top: float = window.y + ui_pad + title_h + path_h + ui_pad
    list_h: float = max(
        0.0,
        window.height - ui_pad * 2.0 - title_h - path_h - ui_pad - name_h - footer_h,
    )
    list_rect: Rectangle = Rectangle(
        window.x + ui_pad,
        list_top,
        window.width - ui_pad * 2.0,
        list_h,
    )
    begin_scissor_mode(
        int(list_rect.x),
        int(list_rect.y),
        int(list_rect.width),
        int(list_rect.height),
    )
    row: BrowserRow
    for row in rows:
        draw_browser_row(font, row)
    end_scissor_mode()
    draw_rectangle_lines_ex(list_rect, 1, ui_color_border)

    match state.mode:
        case FileBrowserMode.save:
            name_rect: Rectangle = Rectangle(
                window.x + ui_pad,
                list_top + list_h + ui_pad,
                window.width - ui_pad * 2.0,
                float(ui_button_height),
            )
            edit: TextEdit | None = state.filename_edit
            draw_text_field(
                font,
                name_rect,
                edit.text if edit is not None else state.filename,
                focused=edit is not None,
                caret=edit.caret if edit is not None else 0,
                mark=edit.mark if edit is not None else None,
            )
        case FileBrowserMode.open:
            pass

    if state.error != "":
        draw_text_ex(
            font,
            state.error,
            Vector2(
                window.x + ui_pad + 80.0,
                window.y + window.height - ui_pad - 22.0,
            ),
            float(ui_font_size - 4),
            0,
            ui_color_text,
        )

    button: Button
    for button in buttons:
        draw_button(button, font)
