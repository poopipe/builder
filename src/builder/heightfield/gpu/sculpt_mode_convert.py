"""gpu convert between sculpt delta and absolute layer buffers"""

from __future__ import annotations

import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyray import (
    Shader,
    ShaderUniformDataType,
    Texture,
    ffi,
    get_screen_height,
    get_screen_width,
    get_shader_location,
    is_shader_valid,
    load_shader_from_memory,
    rl_active_texture_slot,
    rl_clear_color,
    rl_clear_screen_buffers,
    rl_disable_depth_test,
    rl_disable_framebuffer,
    rl_disable_scissor_test,
    rl_disable_shader,
    rl_draw_render_batch_active,
    rl_enable_depth_test,
    rl_enable_framebuffer,
    rl_enable_scissor_test,
    rl_enable_shader,
    rl_enable_texture,
    rl_load_draw_quad,
    rl_viewport,
    set_shader_value,
    unload_shader,
)

from builder.heightfield.gpu.composite import (
    R32RenderTarget,
    create_r32_target,
    release_r32_target,
)
from builder.heightfield.gpu.composite_shader import set_int
from builder.heightfield.gpu.height_readback import readback_r32_f32_array
from builder.heightfield.gpu.height_texture import (
    HeightTexture,
    HeightTextureKey,
    release_height_texture,
    upload_height_texture,
    upload_height_texture_f32,
)
from builder.heightfield.gpu.heightfield_gpu import (
    HeightfieldGpuState,
    ensure_height_texture_below,
)
from builder.heightfield.heightfield_types import (
    Heightfield,
    SculptHeightMode,
    SculptHeightSource,
)
from builder.heightfield.heightmap_catalog import (
    HeightmapBuffer,
    HeightmapCatalog,
    HeightmapId,
)
from builder.heightfield.paint import (
    install_heightmap_buffer,
    paint_resolution_for_heightfield,
    tick_deferred_gpu_flush,
)
from builder.heightfield.sparse_height import (
    SparseHeightRaster,
    dense_f32_from_sparse,
    sparse_from_coverage_masked_height,
    sparse_from_dense,
)
from builder.view.lighting import set_float

# convert shader modes
MODE_TO_ABSOLUTE_HEIGHT: int = 0
MODE_TO_ABSOLUTE_COVERAGE: int = 1
MODE_TO_DELTA: int = 2

VS_SOURCE: str = """
#version 330
layout (location = 0) in vec3 vertexPosition;
layout (location = 1) in vec2 vertexTexCoord;
out vec2 fragTexCoord;

void main()
{
    fragTexCoord = vertexTexCoord;
    gl_Position = vec4(vertexPosition.xy, 0.0, 1.0);
}
"""

FS_SOURCE: str = """
#version 330
in vec2 fragTexCoord;
out vec4 finalColor;
uniform sampler2D belowMap;
uniform sampler2D layerMap;
uniform sampler2D coverageMap;
uniform int convertMode;
uniform int useCoverage;
uniform float belowScale;
uniform float belowBias;
uniform float layerScale;
uniform float layerBias;
uniform float eps;

void main()
{
    vec2 uv = clamp(fragTexCoord, vec2(0.0), vec2(1.0));
    float below = texture(belowMap, uv).r * belowScale + belowBias;
    float layer = texture(layerMap, uv).r * layerScale + layerBias;
    float outValue = 0.0;
    if (convertMode == 0) {
        // delta -> absolute height
        outValue = below + layer;
    } else if (convertMode == 1) {
        // delta -> absolute coverage
        outValue = abs(layer) > eps ? 1.0 : 0.0;
    } else {
        // absolute -> delta
        float cov = 1.0;
        if (useCoverage != 0) {
            cov = clamp(texture(coverageMap, uv).r, 0.0, 1.0);
        }
        outValue = cov * (layer - below);
    }
    finalColor = vec4(outValue, 0.0, 0.0, 1.0);
}
"""


@dataclass
class SculptModeConvertShader:
    """compiled sculpt mode-convert shader with cached locations"""

    shader: Shader
    loc_below: int
    loc_layer: int
    loc_coverage: int
    loc_convert_mode: int
    loc_use_coverage: int
    loc_below_scale: int
    loc_below_bias: int
    loc_layer_scale: int
    loc_layer_bias: int
    loc_eps: int


def load_sculpt_mode_convert_shader() -> SculptModeConvertShader:
    """compile the sculpt absolute/delta convert shader"""
    shader: Shader = load_shader_from_memory(VS_SOURCE, FS_SOURCE)
    if not is_shader_valid(shader):
        raise RuntimeError("failed to compile sculpt mode convert shader")
    loc_below: int = get_shader_location(shader, "belowMap")
    loc_layer: int = get_shader_location(shader, "layerMap")
    loc_coverage: int = get_shader_location(shader, "coverageMap")
    loc_convert_mode: int = get_shader_location(shader, "convertMode")
    loc_use_coverage: int = get_shader_location(shader, "useCoverage")
    loc_below_scale: int = get_shader_location(shader, "belowScale")
    loc_below_bias: int = get_shader_location(shader, "belowBias")
    loc_layer_scale: int = get_shader_location(shader, "layerScale")
    loc_layer_bias: int = get_shader_location(shader, "layerBias")
    loc_eps: int = get_shader_location(shader, "eps")
    if (
        loc_below < 0
        or loc_layer < 0
        or loc_coverage < 0
        or loc_convert_mode < 0
        or loc_use_coverage < 0
        or loc_below_scale < 0
        or loc_below_bias < 0
        or loc_layer_scale < 0
        or loc_layer_bias < 0
        or loc_eps < 0
    ):
        unload_shader(shader)
        raise RuntimeError("sculpt mode convert shader missing uniforms")
    set_shader_value(
        shader, loc_below, ffi.new("int *", 0), ShaderUniformDataType.SHADER_UNIFORM_INT
    )
    set_shader_value(
        shader, loc_layer, ffi.new("int *", 1), ShaderUniformDataType.SHADER_UNIFORM_INT
    )
    set_shader_value(
        shader,
        loc_coverage,
        ffi.new("int *", 2),
        ShaderUniformDataType.SHADER_UNIFORM_INT,
    )
    return SculptModeConvertShader(
        shader=shader,
        loc_below=loc_below,
        loc_layer=loc_layer,
        loc_coverage=loc_coverage,
        loc_convert_mode=loc_convert_mode,
        loc_use_coverage=loc_use_coverage,
        loc_below_scale=loc_below_scale,
        loc_below_bias=loc_below_bias,
        loc_layer_scale=loc_layer_scale,
        loc_layer_bias=loc_layer_bias,
        loc_eps=loc_eps,
    )


def unload_sculpt_mode_convert_shader(convert: SculptModeConvertShader) -> None:
    """release the convert shader"""
    unload_shader(convert.shader)


def draw_sculpt_mode_convert_pass(
    convert: SculptModeConvertShader,
    dest: R32RenderTarget,
    below: Texture,
    layer: Texture,
    coverage: Texture,
    *,
    convert_mode: int,
    use_coverage: bool,
    below_scale: float,
    below_bias: float,
    layer_scale: float,
    layer_bias: float,
    eps: float,
) -> None:
    """fullscreen convert into dest fbo"""
    rl_draw_render_batch_active()
    rl_disable_scissor_test()
    rl_enable_framebuffer(dest.fbo_id)
    rl_viewport(0, 0, dest.width, dest.height)
    rl_disable_depth_test()
    rl_clear_color(0, 0, 0, 0)
    rl_clear_screen_buffers()
    rl_enable_shader(convert.shader.id)
    set_int(convert.shader, convert.loc_below, 0)
    set_int(convert.shader, convert.loc_layer, 1)
    set_int(convert.shader, convert.loc_coverage, 2)
    set_int(convert.shader, convert.loc_convert_mode, convert_mode)
    set_int(convert.shader, convert.loc_use_coverage, 1 if use_coverage else 0)
    set_float(convert.shader, convert.loc_below_scale, below_scale)
    set_float(convert.shader, convert.loc_below_bias, below_bias)
    set_float(convert.shader, convert.loc_layer_scale, layer_scale)
    set_float(convert.shader, convert.loc_layer_bias, layer_bias)
    set_float(convert.shader, convert.loc_eps, eps)
    rl_active_texture_slot(0)
    rl_enable_texture(below.id)
    rl_active_texture_slot(1)
    rl_enable_texture(layer.id)
    rl_active_texture_slot(2)
    rl_enable_texture(coverage.id)
    rl_load_draw_quad()
    rl_disable_shader()
    rl_disable_framebuffer()
    rl_enable_depth_test()
    rl_enable_scissor_test()
    rl_viewport(0, 0, get_screen_width(), get_screen_height())
    rl_draw_render_batch_active()


def invalidate_sculpt_layer_gpu(
    state: HeightfieldGpuState, heightmap_id: HeightmapId
) -> None:
    """drop cached sculpt fbo so the next stamp reseeds from cpu"""
    from builder.heightfield.gpu.sculpt_stamp import SculptLayerGpu

    cache = state.composite
    name: str = heightmap_id.name
    existing: Any = cache.sculpt_layers.get(name)
    if existing is not None:
        layer: SculptLayerGpu = existing
        release_r32_target(layer.target)
        release_r32_target(layer.scratch)
        del cache.sculpt_layers[name]
    cache.sculpt_live.pop(name, None)
    cache.sculpt_seed_keepalives.pop(name, None)


def _upload_buffer_texture(
    buffer: HeightmapBuffer,
    key_mode: str,
) -> HeightTexture:
    """upload a sparse height buffer as an r32 texture (metres as stored)"""
    packed: array.array[float] = dense_f32_from_sparse(buffer)
    return upload_height_texture_f32(
        buffer.width,
        buffer.height,
        packed,
        HeightTextureKey(mode=key_mode, parts=(("convert", 0.0, 0.0),)),
        1.0,
        0.0,
    )


def _install_from_f32(
    catalog: HeightmapCatalog,
    heightmap_id: HeightmapId,
    width: int,
    height: int,
    packed: array.array[float],
) -> None:
    """page packed metres into the catalog as a sparse buffer"""
    raster: SparseHeightRaster = sparse_from_dense(width, height, packed)
    install_heightmap_buffer(catalog, heightmap_id, raster)


def convert_sculpt_buffers_gpu(
    state: HeightfieldGpuState,
    catalog: HeightmapCatalog,
    group_id: str,
    heightfield: Heightfield,
    layer_index: int,
    source: SculptHeightSource,
    mode: SculptHeightMode,
    *,
    cache_dir: Path,
) -> SculptHeightSource:
    """rewrite sculpt buffers on the gpu; preserve composited surface"""
    from builder.heightfield.sculpt import (
        create_sculpt_heightmap,
        sculpt_delta_coverage_epsilon,
    )

    tick_deferred_gpu_flush(catalog)
    height_buf: HeightmapBuffer | None = catalog.buffers.get(source.heightmap_id)
    width: int
    height: int
    if height_buf is not None:
        width = height_buf.width
        height = height_buf.height
    else:
        width, height = paint_resolution_for_heightfield(catalog, heightfield)
        height_buf = None

    convert: SculptModeConvertShader = load_sculpt_mode_convert_shader()
    height_out: R32RenderTarget | None = None
    coverage_out: R32RenderTarget | None = None
    layer_tex: HeightTexture | None = None
    coverage_tex: HeightTexture | None = None
    solid_one: HeightTexture | None = None
    try:
        below: HeightTexture = ensure_height_texture_below(
            state, catalog, group_id, heightfield, layer_index
        )
        if height_buf is None:
            samples_empty: array.array[float] = array.array(
                "f", bytes(width * height * 4)
            )
            layer_tex = upload_height_texture_f32(
                width,
                height,
                samples_empty,
                HeightTextureKey(mode="convert_empty", parts=(("e", 0.0, 0.0),)),
                1.0,
                0.0,
            )
        else:
            layer_tex = _upload_buffer_texture(height_buf, "convert_layer")

        solid_one = upload_height_texture(
            1,
            1,
            [1.0],
            HeightTextureKey(mode="solid_one", parts=(("1", 0.0, 0.0),)),
            1.0,
            0.0,
        )
        height_out = create_r32_target(width, height)

        match mode:
            case SculptHeightMode.absolute:
                coverage_id: HeightmapId | None = source.coverage_id
                if coverage_id is None:
                    coverage_id = create_sculpt_heightmap(
                        catalog,
                        label=(
                            f"{heightfield.edit_layers[layer_index].name} Coverage"
                        ),
                        width=width,
                        height=height,
                        cache_dir=cache_dir,
                        stem="sculpt_cov",
                        fill=0.0,
                    )
                coverage_out = create_r32_target(width, height)
                draw_sculpt_mode_convert_pass(
                    convert,
                    height_out,
                    below.texture,
                    layer_tex.texture,
                    solid_one.texture,
                    convert_mode=MODE_TO_ABSOLUTE_HEIGHT,
                    use_coverage=False,
                    below_scale=below.height_scale,
                    below_bias=below.height_bias,
                    layer_scale=1.0,
                    layer_bias=0.0,
                    eps=sculpt_delta_coverage_epsilon,
                )
                draw_sculpt_mode_convert_pass(
                    convert,
                    coverage_out,
                    below.texture,
                    layer_tex.texture,
                    solid_one.texture,
                    convert_mode=MODE_TO_ABSOLUTE_COVERAGE,
                    use_coverage=False,
                    below_scale=below.height_scale,
                    below_bias=below.height_bias,
                    layer_scale=1.0,
                    layer_bias=0.0,
                    eps=sculpt_delta_coverage_epsilon,
                )
                height_f32: array.array[float] = readback_r32_f32_array(
                    height_out.texture_id, width, height, 1.0, 0.0
                )
                coverage_f32: array.array[float] = readback_r32_f32_array(
                    coverage_out.texture_id, width, height, 1.0, 0.0
                )
                height_sparse: SparseHeightRaster
                coverage_sparse: SparseHeightRaster
                height_sparse, coverage_sparse = sparse_from_coverage_masked_height(
                    height_f32,
                    coverage_f32,
                    width,
                    height,
                    sculpt_delta_coverage_epsilon,
                )
                install_heightmap_buffer(
                    catalog, source.heightmap_id, height_sparse
                )
                install_heightmap_buffer(catalog, coverage_id, coverage_sparse)
                invalidate_sculpt_layer_gpu(state, source.heightmap_id)
                invalidate_sculpt_layer_gpu(state, coverage_id)
                return SculptHeightSource(
                    heightmap_id=source.heightmap_id,
                    mode=SculptHeightMode.absolute,
                    coverage_id=coverage_id,
                )
            case SculptHeightMode.delta:
                use_coverage: bool = False
                coverage_bind: Texture = solid_one.texture
                if source.coverage_id is not None:
                    cov_buf: HeightmapBuffer | None = catalog.buffers.get(
                        source.coverage_id
                    )
                    if (
                        cov_buf is not None
                        and cov_buf.width == width
                        and cov_buf.height == height
                    ):
                        coverage_tex = _upload_buffer_texture(
                            cov_buf, "convert_cov"
                        )
                        coverage_bind = coverage_tex.texture
                        use_coverage = True
                draw_sculpt_mode_convert_pass(
                    convert,
                    height_out,
                    below.texture,
                    layer_tex.texture,
                    coverage_bind,
                    convert_mode=MODE_TO_DELTA,
                    use_coverage=use_coverage,
                    below_scale=below.height_scale,
                    below_bias=below.height_bias,
                    layer_scale=1.0,
                    layer_bias=0.0,
                    eps=sculpt_delta_coverage_epsilon,
                )
                delta_f32: array.array[float] = readback_r32_f32_array(
                    height_out.texture_id, width, height, 1.0, 0.0
                )
                _install_from_f32(
                    catalog, source.heightmap_id, width, height, delta_f32
                )
                invalidate_sculpt_layer_gpu(state, source.heightmap_id)
                if source.coverage_id is not None:
                    invalidate_sculpt_layer_gpu(state, source.coverage_id)
                return SculptHeightSource(
                    heightmap_id=source.heightmap_id,
                    mode=SculptHeightMode.delta,
                    coverage_id=None,
                )
    finally:
        unload_sculpt_mode_convert_shader(convert)
        release_r32_target(height_out)
        release_r32_target(coverage_out)
        release_height_texture(layer_tex)
        release_height_texture(coverage_tex)
        release_height_texture(solid_one)
