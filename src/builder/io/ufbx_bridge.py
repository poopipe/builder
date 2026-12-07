"""ctypes loader for the ufbx_bridge DLL"""

from __future__ import annotations

import array
import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_float,
    c_int,
    cdll,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


class BridgeMesh(Structure):
    _fields_ = [
        ("name", c_char_p),
        ("positions", POINTER(c_float)),
        ("normals", POINTER(c_float)),
        ("texcoords", POINTER(c_float)),
        ("vertex_count", c_int),
        ("triangle_count", c_int),
    ]


class BridgeExportMesh(Structure):
    _fields_ = [
        ("name", c_char_p),
        ("positions", POINTER(c_float)),
        ("normals", POINTER(c_float)),
        ("texcoords", POINTER(c_float)),
        ("indices", POINTER(c_int)),
        ("vertex_count", c_int),
        ("triangle_count", c_int),
    ]


@dataclass(frozen=True)
class ExportMeshData:
    """one mesh payload for bridge_save_fbx"""

    name: str
    positions: Sequence[float]
    normals: Sequence[float]
    texcoords: Sequence[float]
    indices: Sequence[int]


def default_dll_path() -> Path:
    """repo-relative path produced by ufbx_bridge/build.cmd"""
    repo_root: Path = Path(__file__).resolve().parents[3]
    return repo_root / "ufbx_bridge" / "build" / "ufbx_bridge.dll"


def load_bridge_library(dll_path: Path | None = None) -> ctypes.CDLL:
    """load ufbx_bridge.dll; raises FileNotFoundError if missing"""
    path: Path = dll_path if dll_path is not None else default_dll_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"ufbx_bridge.dll not found at {path}. "
            "Run ufbx_bridge\\build.cmd from a VS x64 Native Tools (or gcc) cmd prompt."
        )
    lib: ctypes.CDLL = cdll.LoadLibrary(str(path))
    lib.bridge_load_fbx.argtypes = [
        c_char_p,
        POINTER(BridgeMesh),
        c_char_p,
        c_int,
    ]
    lib.bridge_load_fbx.restype = c_int
    lib.bridge_free_mesh.argtypes = [POINTER(BridgeMesh)]
    lib.bridge_free_mesh.restype = None
    lib.bridge_save_fbx.argtypes = [
        c_char_p,
        POINTER(BridgeExportMesh),
        c_int,
        c_char_p,
        c_int,
    ]
    lib.bridge_save_fbx.restype = c_int
    lib.bridge_save_heightfield_fbx.argtypes = [
        c_char_p,
        POINTER(c_float),
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_float,
        c_float,
        c_float,
        c_int,
        c_char_p,
        c_int,
    ]
    lib.bridge_save_heightfield_fbx.restype = c_int
    return lib


def floats_from_pointer(ptr: Any, count: int) -> tuple[float, ...]:
    """copy count floats from a C float* into a Python tuple"""
    if not ptr or count <= 0:
        return ()
    index: int
    return tuple(float(ptr[index]) for index in range(count))


def float_c_array(values: Sequence[float]) -> Any:
    """copy floats into a ctypes array without *unpacking"""
    buf: array.array[float]
    if isinstance(values, array.array) and values.typecode == "f":
        buf = values
    else:
        buf = array.array("f", values)
    c_buf = (c_float * len(buf)).from_buffer_copy(buf)
    return c_buf


def int_c_array(values: Sequence[int]) -> Any:
    """copy ints into a ctypes array without *unpacking"""
    buf: array.array[int]
    if isinstance(values, array.array) and values.typecode in ("i", "l"):
        buf = values  # type: ignore[assignment]
    else:
        buf = array.array("i", values)
    c_buf = (c_int * len(buf)).from_buffer_copy(buf)
    return c_buf


def load_fbx_via_bridge(
    path: str | Path,
    lib: ctypes.CDLL | None = None,
) -> tuple[str, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """
    load the densest mesh from an fbx via the ufbx bridge

    returns (name, positions, normals, texcoords) as flat float tuples
    """
    bridge: ctypes.CDLL = lib if lib is not None else load_bridge_library()
    mesh: BridgeMesh = BridgeMesh()
    err_cap: int = 1024
    err_buf: Any = ctypes.create_string_buffer(err_cap)
    path_bytes: bytes = str(Path(path)).encode("utf-8")
    rc: int = int(
        bridge.bridge_load_fbx(path_bytes, byref(mesh), err_buf, err_cap)
    )
    if rc != 0:
        message: str = err_buf.value.decode("utf-8", errors="replace") or "bridge_load_fbx failed"
        raise RuntimeError(message)
    try:
        name_raw: bytes | None = mesh.name
        name: str = (
            name_raw.decode("utf-8", errors="replace") if name_raw else Path(path).stem
        )
        vertex_count: int = int(mesh.vertex_count)
        positions: tuple[float, ...] = floats_from_pointer(
            mesh.positions, vertex_count * 3
        )
        normals: tuple[float, ...] = floats_from_pointer(
            mesh.normals, vertex_count * 3
        )
        texcoords: tuple[float, ...] = floats_from_pointer(
            mesh.texcoords, vertex_count * 2
        )
        return name, positions, normals, texcoords
    finally:
        bridge.bridge_free_mesh(byref(mesh))


def save_fbx_via_bridge(
    path: str | Path,
    meshes: Sequence[ExportMeshData],
    lib: ctypes.CDLL | None = None,
) -> None:
    """write meshes to a binary fbx via the ufbx_write bridge"""
    if not meshes:
        raise ValueError("save_fbx_via_bridge requires at least one mesh")
    bridge: ctypes.CDLL = lib if lib is not None else load_bridge_library()
    count: int = len(meshes)
    array_type = BridgeExportMesh * count
    c_meshes: Any = array_type()
    # keep buffers alive for the duration of the call
    keep_alive: list[Any] = []
    index: int
    for index, mesh in enumerate(meshes):
        vertex_count: int = len(mesh.positions) // 3
        triangle_count: int = len(mesh.indices) // 3
        if vertex_count * 3 != len(mesh.positions):
            raise ValueError(f"mesh {mesh.name!r} positions length must be multiple of 3")
        if len(mesh.normals) != vertex_count * 3:
            raise ValueError(f"mesh {mesh.name!r} normals length mismatch")
        if len(mesh.texcoords) != vertex_count * 2:
            raise ValueError(f"mesh {mesh.name!r} texcoords length mismatch")
        if triangle_count * 3 != len(mesh.indices):
            raise ValueError(f"mesh {mesh.name!r} indices length must be multiple of 3")
        name_buf: bytes = mesh.name.encode("utf-8")
        pos_buf = float_c_array(mesh.positions)
        nrm_buf = float_c_array(mesh.normals)
        uv_buf = float_c_array(mesh.texcoords)
        idx_buf = int_c_array(mesh.indices)
        keep_alive.extend([name_buf, pos_buf, nrm_buf, uv_buf, idx_buf])
        c_meshes[index].name = name_buf
        c_meshes[index].positions = pos_buf
        c_meshes[index].normals = nrm_buf
        c_meshes[index].texcoords = uv_buf
        c_meshes[index].indices = idx_buf
        c_meshes[index].vertex_count = vertex_count
        c_meshes[index].triangle_count = triangle_count

    err_cap: int = 1024
    err_buf: Any = ctypes.create_string_buffer(err_cap)
    path_bytes: bytes = str(Path(path)).encode("utf-8")
    rc: int = int(
        bridge.bridge_save_fbx(path_bytes, c_meshes, count, err_buf, err_cap)
    )
    if rc != 0:
        message: str = (
            err_buf.value.decode("utf-8", errors="replace") or "bridge_save_fbx failed"
        )
        raise RuntimeError(message)


def save_heightfield_fbx_via_bridge(
    path: str | Path,
    heights: array.array[float] | Sequence[float],
    res_x: int,
    res_z: int,
    tile_verts: int,
    tiles_x: int,
    tiles_z: int,
    spacing: float,
    size_x: float,
    size_z: float,
    *,
    ascii: bool = False,
    lib: ctypes.CDLL | None = None,
) -> None:
    """build tile meshes in the dll from a dense height grid and write fbx"""
    if res_x < 2 or res_z < 2:
        raise ValueError("height grid must be at least 2x2")
    expected: int = res_x * res_z
    if len(heights) != expected:
        raise ValueError(
            f"height grid length {len(heights)} does not match {res_x}x{res_z}"
        )
    bridge: ctypes.CDLL = lib if lib is not None else load_bridge_library()
    height_buf = float_c_array(heights)
    err_cap: int = 1024
    err_buf: Any = ctypes.create_string_buffer(err_cap)
    path_bytes: bytes = str(Path(path)).encode("utf-8")
    rc: int = int(
        bridge.bridge_save_heightfield_fbx(
            path_bytes,
            height_buf,
            int(res_x),
            int(res_z),
            int(tile_verts),
            int(tiles_x),
            int(tiles_z),
            float(spacing),
            float(size_x),
            float(size_z),
            1 if ascii else 0,
            err_buf,
            err_cap,
        )
    )
    if rc != 0:
        message: str = (
            err_buf.value.decode("utf-8", errors="replace")
            or "bridge_save_heightfield_fbx failed"
        )
        raise RuntimeError(message)
