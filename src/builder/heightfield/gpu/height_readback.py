"""read GPU height textures back to CPU metres buffers for export"""

from __future__ import annotations

import array
from typing import Any

from PIL import Image
from pyray import PixelFormat, ffi, mem_free, rl_read_texture_pixels

from builder.heightfield.gpu.heightfield_gpu import (
    HeightfieldGpuEntry,
    HeightfieldGpuState,
    ensure_heightfield_gpu,
)
from builder.heightfield.gpu.height_texture import HeightTexture
from builder.heightfield.heightfield_types import Heightfield
from builder.heightfield.heightmap_catalog import (
    HeightmapBuffer,
    HeightmapCatalog,
    heightmap_buffer_from_samples,
    materialize_heightmap_samples,
)
from builder.heightfield.paint import tick_deferred_gpu_flush


def readback_r32_f32_array(
    texture_id: int,
    width: int,
    height: int,
    height_scale: float,
    height_bias: float,
) -> array.array[float]:
    """download an r32 height texture into a packed f32 array (metres)"""
    if width < 1 or height < 1:
        raise ValueError("height readback needs positive size")
    if texture_id == 0:
        raise RuntimeError("height texture id is zero")
    ptr: Any = rl_read_texture_pixels(
        texture_id,
        width,
        height,
        int(PixelFormat.PIXELFORMAT_UNCOMPRESSED_R32),
    )
    if ptr == ffi.NULL:
        raise RuntimeError("failed to read height texture pixels")
    try:
        count: int = width * height
        nbytes: int = count * 4
        samples: array.array[float] = array.array("f")
        samples.frombytes(ffi.buffer(ptr, nbytes))
        if len(samples) != count:
            raise RuntimeError(
                f"height readback length {len(samples)} != {count}"
            )
        if abs(height_scale - 1.0) >= 1e-12 or abs(height_bias) >= 1e-12:
            index: int
            for index in range(count):
                samples[index] = samples[index] * height_scale + height_bias
        return samples
    finally:
        mem_free(ptr)


def readback_r32_metres(
    texture_id: int,
    width: int,
    height: int,
    height_scale: float,
    height_bias: float,
) -> HeightmapBuffer:
    """download an r32 height texture and page metres into a sparse buffer"""
    packed: array.array[float] = readback_r32_f32_array(
        texture_id, width, height, height_scale, height_bias
    )
    return heightmap_buffer_from_samples(width, height, packed)


def readback_height_texture_metres(height_tex: HeightTexture) -> HeightmapBuffer:
    """download a HeightTexture and apply its displace scale/bias"""
    texture_id: int = int(height_tex.texture.id)
    width: int = int(height_tex.texture.width)
    height: int = int(height_tex.texture.height)
    return readback_r32_metres(
        texture_id,
        width,
        height,
        height_tex.height_scale,
        height_tex.height_bias,
    )


def composited_height_buffer_from_gpu(
    state: HeightfieldGpuState,
    catalog: HeightmapCatalog,
    group_id: str,
    heightfield: Heightfield,
) -> HeightmapBuffer:
    """flush deferred stamps, ensure GPU composite, read metres at base resolution"""
    tick_deferred_gpu_flush(catalog)
    entry: HeightfieldGpuEntry = ensure_heightfield_gpu(
        state, catalog, group_id, heightfield
    )
    return readback_height_texture_metres(entry.texture)


def layout_heights_from_metres_buffer(
    buffer: HeightmapBuffer,
    res_x: int,
    res_z: int,
) -> array.array[float]:
    """dense south-first layout grid from a metres height buffer

    same resolution: copy. otherwise pillow bilinear resize
    """
    if res_x < 1 or res_z < 1:
        raise ValueError("layout resolution is empty")
    dense: list[float] = materialize_heightmap_samples(buffer)
    packed: array.array[float] = array.array("f", dense)
    if buffer.width == res_x and buffer.height == res_z:
        return packed
    source: Image.Image = Image.frombytes(
        "F", (buffer.width, buffer.height), packed.tobytes()
    )
    resized: Image.Image = source.resize(
        (res_x, res_z), resample=Image.Resampling.BILINEAR
    )
    out: array.array[float] = array.array("f")
    out.frombytes(resized.tobytes())
    if len(out) != res_x * res_z:
        raise RuntimeError(
            f"pillow resize length {len(out)} != layout {res_x * res_z}"
        )
    return out
