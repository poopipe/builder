#include "ufbx_bridge.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ufbx.h"
#include "ufbx_write.h"

static void set_error(char *err, int err_cap, const char *message)
{
    if (!err || err_cap <= 0) {
        return;
    }
    snprintf(err, (size_t)err_cap, "%s", message ? message : "unknown error");
}

static char *dup_cstr(const char *src)
{
    size_t len;
    char *dst;
    if (!src) {
        src = "";
    }
    len = strlen(src);
    dst = (char *)malloc(len + 1);
    if (!dst) {
        return NULL;
    }
    memcpy(dst, src, len + 1);
    return dst;
}

static void append_vec3(float *dst, int *cursor, ufbx_vec3 v)
{
    int i = *cursor;
    dst[i + 0] = (float)v.x;
    dst[i + 1] = (float)v.y;
    dst[i + 2] = (float)v.z;
    *cursor = i + 3;
}

static void append_vec2(float *dst, int *cursor, ufbx_vec2 v)
{
    int i = *cursor;
    dst[i + 0] = (float)v.x;
    dst[i + 1] = (float)v.y;
    *cursor = i + 2;
}

static ufbx_vec3 normalize_vec3(ufbx_vec3 n)
{
    double len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len <= 1e-12) {
        ufbx_vec3 up = { 0.0, 1.0, 0.0 };
        return up;
    }
    n.x /= len;
    n.y /= len;
    n.z /= len;
    return n;
}

static ufbx_vec3 face_normal(ufbx_vec3 a, ufbx_vec3 b, ufbx_vec3 c)
{
    ufbx_vec3 ab = { b.x - a.x, b.y - a.y, b.z - a.z };
    ufbx_vec3 ac = { c.x - a.x, c.y - a.y, c.z - a.z };
    ufbx_vec3 n = {
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    };
    return normalize_vec3(n);
}

static ufbx_mesh *pick_largest_mesh(ufbx_scene *scene)
{
    ufbx_mesh *best = NULL;
    size_t best_tris = 0;
    size_t i;
    for (i = 0; i < scene->meshes.count; i++) {
        ufbx_mesh *mesh = scene->meshes.data[i];
        if (!mesh) {
            continue;
        }
        if (mesh->num_triangles > best_tris) {
            best = mesh;
            best_tris = mesh->num_triangles;
        }
    }
    return best;
}

/* World matrix of the first instance, translation stripped so the app places it. */
static void mesh_bake_matrix(ufbx_mesh *mesh, ufbx_matrix *out_pos, ufbx_matrix *out_nrm)
{
    ufbx_matrix world = ufbx_identity_matrix;
    if (mesh->instances.count > 0 && mesh->instances.data[0] != NULL) {
        world = mesh->instances.data[0]->geometry_to_world;
    }
    world.cols[3].x = 0.0;
    world.cols[3].y = 0.0;
    world.cols[3].z = 0.0;
    *out_pos = world;
    *out_nrm = ufbx_matrix_for_normals(&world);
}

static int triangulate_mesh(ufbx_mesh *mesh, BridgeMesh *out_mesh, char *err, int err_cap)
{
    size_t max_tris = mesh->num_triangles;
    size_t max_corners = max_tris * 3;
    size_t tri_cap = mesh->max_face_triangles * 3;
    uint32_t *tri_indices = NULL;
    float *positions = NULL;
    float *normals = NULL;
    float *texcoords = NULL;
    int pos_i = 0;
    int nrm_i = 0;
    int uv_i = 0;
    size_t fi;
    int have_normals = mesh->vertex_normal.exists;
    int have_uvs = mesh->vertex_uv.exists;
    ufbx_matrix pos_mat;
    ufbx_matrix nrm_mat;

    if (max_corners == 0) {
        set_error(err, err_cap, "mesh has no triangles");
        return 1;
    }

    mesh_bake_matrix(mesh, &pos_mat, &nrm_mat);

    tri_indices = (uint32_t *)malloc(sizeof(uint32_t) * (tri_cap > 0 ? tri_cap : 3));
    positions = (float *)malloc(sizeof(float) * max_corners * 3);
    normals = (float *)malloc(sizeof(float) * max_corners * 3);
    texcoords = (float *)malloc(sizeof(float) * max_corners * 2);
    if (!tri_indices || !positions || !normals || !texcoords) {
        free(tri_indices);
        free(positions);
        free(normals);
        free(texcoords);
        set_error(err, err_cap, "out of memory while triangulating mesh");
        return 1;
    }

    for (fi = 0; fi < mesh->faces.count; fi++) {
        ufbx_face face = mesh->faces.data[fi];
        uint32_t num_tris;
        uint32_t ti;
        if (face.num_indices < 3) {
            continue;
        }
        num_tris = ufbx_triangulate_face(
            tri_indices,
            tri_cap > 0 ? tri_cap : 3,
            mesh,
            face
        );
        for (ti = 0; ti < num_tris; ti++) {
            uint32_t c0 = tri_indices[ti * 3 + 0];
            uint32_t c1 = tri_indices[ti * 3 + 1];
            uint32_t c2 = tri_indices[ti * 3 + 2];
            ufbx_vec3 p0 = ufbx_transform_position(
                &pos_mat, ufbx_get_vertex_vec3(&mesh->vertex_position, c0)
            );
            ufbx_vec3 p1 = ufbx_transform_position(
                &pos_mat, ufbx_get_vertex_vec3(&mesh->vertex_position, c1)
            );
            ufbx_vec3 p2 = ufbx_transform_position(
                &pos_mat, ufbx_get_vertex_vec3(&mesh->vertex_position, c2)
            );
            ufbx_vec3 n0;
            ufbx_vec3 n1;
            ufbx_vec3 n2;
            ufbx_vec2 uv0 = { 0.0, 0.0 };
            ufbx_vec2 uv1 = { 0.0, 0.0 };
            ufbx_vec2 uv2 = { 0.0, 0.0 };

            append_vec3(positions, &pos_i, p0);
            append_vec3(positions, &pos_i, p1);
            append_vec3(positions, &pos_i, p2);

            if (have_normals) {
                n0 = normalize_vec3(ufbx_transform_direction(
                    &nrm_mat, ufbx_get_vertex_vec3(&mesh->vertex_normal, c0)
                ));
                n1 = normalize_vec3(ufbx_transform_direction(
                    &nrm_mat, ufbx_get_vertex_vec3(&mesh->vertex_normal, c1)
                ));
                n2 = normalize_vec3(ufbx_transform_direction(
                    &nrm_mat, ufbx_get_vertex_vec3(&mesh->vertex_normal, c2)
                ));
            } else {
                n0 = n1 = n2 = face_normal(p0, p1, p2);
            }
            append_vec3(normals, &nrm_i, n0);
            append_vec3(normals, &nrm_i, n1);
            append_vec3(normals, &nrm_i, n2);

            if (have_uvs) {
                uv0 = ufbx_get_vertex_vec2(&mesh->vertex_uv, c0);
                uv1 = ufbx_get_vertex_vec2(&mesh->vertex_uv, c1);
                uv2 = ufbx_get_vertex_vec2(&mesh->vertex_uv, c2);
            }
            append_vec2(texcoords, &uv_i, uv0);
            append_vec2(texcoords, &uv_i, uv1);
            append_vec2(texcoords, &uv_i, uv2);
        }
    }

    free(tri_indices);

    if (pos_i < 9) {
        free(positions);
        free(normals);
        free(texcoords);
        set_error(err, err_cap, "mesh produced no triangles");
        return 1;
    }

    out_mesh->name = dup_cstr(mesh->name.data ? mesh->name.data : "mesh");
    if (!out_mesh->name) {
        free(positions);
        free(normals);
        free(texcoords);
        set_error(err, err_cap, "out of memory copying mesh name");
        return 1;
    }
    out_mesh->positions = positions;
    out_mesh->normals = normals;
    out_mesh->texcoords = texcoords;
    out_mesh->vertex_count = pos_i / 3;
    out_mesh->triangle_count = out_mesh->vertex_count / 3;
    return 0;
}

UFBX_BRIDGE_API int bridge_load_fbx(
    const char *path,
    BridgeMesh *out_mesh,
    char *err,
    int err_cap
)
{
    ufbx_load_opts opts;
    ufbx_error error;
    ufbx_scene *scene;
    ufbx_mesh *mesh;
    int rc;

    if (!path || !out_mesh) {
        set_error(err, err_cap, "invalid arguments");
        return 1;
    }

    memset(out_mesh, 0, sizeof(*out_mesh));
    memset(&opts, 0, sizeof(opts));
    /* Metres, Y-up. ADJUST_TRANSFORMS puts unit/axis conversion into node
       matrices (and undoes Blender's common *100 export scale). We then bake
       the first instance's geometry_to_world into the triangle soup. */
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    opts.space_conversion = UFBX_SPACE_CONVERSION_ADJUST_TRANSFORMS;
    opts.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_MODIFY_GEOMETRY;

    scene = ufbx_load_file(path, &opts, &error);
    if (!scene) {
        set_error(
            err,
            err_cap,
            error.description.data ? error.description.data : "ufbx_load_file failed"
        );
        return 1;
    }

    mesh = pick_largest_mesh(scene);
    if (!mesh) {
        ufbx_free_scene(scene);
        set_error(err, err_cap, "fbx contains no meshes");
        return 1;
    }

    rc = triangulate_mesh(mesh, out_mesh, err, err_cap);
    ufbx_free_scene(scene);
    return rc;
}

UFBX_BRIDGE_API void bridge_free_mesh(BridgeMesh *mesh)
{
    if (!mesh) {
        return;
    }
    free(mesh->name);
    free(mesh->positions);
    free(mesh->normals);
    free(mesh->texcoords);
    memset(mesh, 0, sizeof(*mesh));
}

static int export_one_mesh(
    ufbxw_scene *scene,
    const BridgeExportMesh *src,
    ufbxw_node parent,
    char *err,
    int err_cap
)
{
    ufbxw_node node;
    ufbxw_mesh mesh;
    ufbxw_vec3 *positions;
    ufbxw_vec3 *normals;
    ufbxw_vec2 *uvs;
    int32_t *indices;
    size_t vi;
    size_t ii;
    size_t index_count;
    const char *model_name;
    char geo_name[160];

    if (!src || src->vertex_count < 3 || src->triangle_count < 1) {
        set_error(err, err_cap, "export mesh is empty");
        return 1;
    }
    if (!src->positions || !src->normals || !src->texcoords || !src->indices) {
        set_error(err, err_cap, "export mesh missing buffers");
        return 1;
    }

    positions = (ufbxw_vec3 *)malloc((size_t)src->vertex_count * sizeof(ufbxw_vec3));
    normals = (ufbxw_vec3 *)malloc((size_t)src->vertex_count * sizeof(ufbxw_vec3));
    uvs = (ufbxw_vec2 *)malloc((size_t)src->vertex_count * sizeof(ufbxw_vec2));
    index_count = (size_t)src->triangle_count * 3u;
    indices = (int32_t *)malloc(index_count * sizeof(int32_t));
    if (!positions || !normals || !uvs || !indices) {
        free(positions);
        free(normals);
        free(uvs);
        free(indices);
        set_error(err, err_cap, "out of memory");
        return 1;
    }

    for (vi = 0; vi < (size_t)src->vertex_count; vi++) {
        positions[vi].x = (ufbxw_real)src->positions[vi * 3u + 0u];
        positions[vi].y = (ufbxw_real)src->positions[vi * 3u + 1u];
        positions[vi].z = (ufbxw_real)src->positions[vi * 3u + 2u];
        normals[vi].x = (ufbxw_real)src->normals[vi * 3u + 0u];
        normals[vi].y = (ufbxw_real)src->normals[vi * 3u + 1u];
        normals[vi].z = (ufbxw_real)src->normals[vi * 3u + 2u];
        uvs[vi].x = (ufbxw_real)src->texcoords[vi * 2u + 0u];
        uvs[vi].y = (ufbxw_real)src->texcoords[vi * 2u + 1u];
    }
    for (ii = 0; ii < index_count; ii++) {
        indices[ii] = (int32_t)src->indices[ii];
    }

    model_name = src->name ? src->name : "mesh";
    snprintf(geo_name, sizeof(geo_name), "%s_geo", model_name);

    node = ufbxw_create_node(scene);
    mesh = ufbxw_create_mesh(scene);
    ufbxw_set_name(scene, node.id, model_name);
    ufbxw_set_name(scene, mesh.id, geo_name);
    if (parent.id != 0) {
        ufbxw_node_set_parent(scene, node, parent);
    }
    ufbxw_mesh_add_instance(scene, mesh, node);
    ufbxw_mesh_set_vertices(
        scene, mesh, ufbxw_copy_vec3_array(scene, positions, (size_t)src->vertex_count)
    );
    ufbxw_mesh_set_triangles(
        scene, mesh, ufbxw_copy_int_array(scene, indices, index_count)
    );
    ufbxw_mesh_set_normals(
        scene,
        mesh,
        ufbxw_copy_vec3_array(scene, normals, (size_t)src->vertex_count),
        UFBXW_ATTRIBUTE_MAPPING_VERTEX
    );
    ufbxw_mesh_set_uvs(
        scene,
        mesh,
        0,
        ufbxw_copy_vec2_array(scene, uvs, (size_t)src->vertex_count),
        UFBXW_ATTRIBUTE_MAPPING_VERTEX
    );

    free(positions);
    free(normals);
    free(uvs);
    free(indices);
    return 0;
}

static ufbxw_scene *create_export_scene(void)
{
    ufbxw_scene *scene;
    ufbxw_coordinate_axes axes;
    ufbxw_save_info info;

    scene = ufbxw_create_scene(NULL);
    if (!scene) {
        return NULL;
    }
    axes.right = UFBXW_COORDINATE_AXIS_POSITIVE_X;
    axes.up = UFBXW_COORDINATE_AXIS_POSITIVE_Y;
    axes.front = UFBXW_COORDINATE_AXIS_POSITIVE_Z;
    ufbxw_scene_set_coordinate_axes(scene, axes);
    /* UnitScaleFactor is cm per scene unit; 100 → metres */
    ufbxw_scene_set_unit_scale_factor(scene, 100.0);

    memset(&info, 0, sizeof(info));
    info.application_vendor.data = "builder";
    info.application_vendor.length = 7;
    info.application_name.data = "builder";
    info.application_name.length = 7;
    info.application_version.data = "0.1.0";
    info.application_version.length = 5;
    ufbxw_set_save_info(scene, &info);
    return scene;
}

static int finish_export_scene(
    ufbxw_scene *scene,
    const char *path,
    int ascii,
    char *err,
    int err_cap
)
{
    ufbxw_save_opts save_opts;
    ufbxw_error save_error;

    ufbxw_prepare_scene(scene, &ufbxw_default_prepare_opts);

    memset(&save_opts, 0, sizeof(save_opts));
    save_opts.format = ascii ? UFBXW_SAVE_FORMAT_ASCII : UFBXW_SAVE_FORMAT_BINARY;
    save_opts.version = 7500;
    save_opts.disable_compression = true;

    memset(&save_error, 0, sizeof(save_error));
    if (!ufbxw_save_file(scene, path, &save_opts, &save_error)) {
        set_error(
            err,
            err_cap,
            save_error.description[0] ? save_error.description : "ufbxw_save_file failed"
        );
        return 1;
    }
    return 0;
}

UFBX_BRIDGE_API int bridge_save_fbx(
    const char *path,
    const BridgeExportMesh *meshes,
    int mesh_count,
    char *err,
    int err_cap
)
{
    ufbxw_scene *scene;
    ufbxw_node root;
    int i;

    if (!path || !meshes || mesh_count < 1) {
        set_error(err, err_cap, "invalid arguments");
        return 1;
    }

    scene = create_export_scene();
    if (!scene) {
        set_error(err, err_cap, "ufbxw_create_scene failed");
        return 1;
    }

    root = ufbxw_create_node(scene);
    ufbxw_set_name(scene, root.id, "Heightfield");

    for (i = 0; i < mesh_count; i++) {
        if (export_one_mesh(scene, &meshes[i], root, err, err_cap) != 0) {
            ufbxw_free_scene(scene);
            return 1;
        }
    }

    if (finish_export_scene(scene, path, 0, err, err_cap) != 0) {
        ufbxw_free_scene(scene);
        return 1;
    }
    ufbxw_free_scene(scene);
    return 0;
}

static float height_at(
    const float *heights,
    int res_x,
    int res_z,
    int x,
    int z
)
{
    if (x < 0) {
        x = 0;
    }
    if (z < 0) {
        z = 0;
    }
    if (x >= res_x) {
        x = res_x - 1;
    }
    if (z >= res_z) {
        z = res_z - 1;
    }
    return heights[z * res_x + x];
}

static int export_heightfield_tile(
    ufbxw_scene *scene,
    ufbxw_node parent,
    const float *heights,
    int res_x,
    int res_z,
    int tile_verts,
    int tile_x,
    int tile_z,
    float spacing,
    float size_x,
    float size_z,
    const int32_t *indices,
    int triangle_count,
    char *err,
    int err_cap
)
{
    int step;
    int origin_i;
    int origin_k;
    int vertex_count;
    float field_origin_x;
    float field_origin_z;
    float *positions;
    float *normals;
    float *texcoords;
    char name[64];
    BridgeExportMesh mesh;
    int local_z;
    int local_x;
    int vi;

    step = tile_verts - 1;
    origin_i = tile_x * step;
    origin_k = tile_z * step;
    vertex_count = tile_verts * tile_verts;
    field_origin_x = -0.5f * size_x;
    field_origin_z = -0.5f * size_z;

    positions = (float *)malloc((size_t)vertex_count * 3u * sizeof(float));
    normals = (float *)malloc((size_t)vertex_count * 3u * sizeof(float));
    texcoords = (float *)malloc((size_t)vertex_count * 2u * sizeof(float));
    if (!positions || !normals || !texcoords) {
        free(positions);
        free(normals);
        free(texcoords);
        set_error(err, err_cap, "out of memory");
        return 1;
    }

    vi = 0;
    for (local_z = 0; local_z < tile_verts; local_z++) {
        int global_z = origin_k + local_z;
        for (local_x = 0; local_x < tile_verts; local_x++) {
            int global_x = origin_i + local_x;
            int left_x = global_x > 0 ? global_x - 1 : 0;
            int right_x = global_x + 1 < res_x ? global_x + 1 : res_x - 1;
            int down_z = global_z > 0 ? global_z - 1 : 0;
            int up_z = global_z + 1 < res_z ? global_z + 1 : res_z - 1;
            float y = height_at(heights, res_x, res_z, global_x, global_z);
            float h_l = height_at(heights, res_x, res_z, left_x, global_z);
            float h_r = height_at(heights, res_x, res_z, right_x, global_z);
            float h_d = height_at(heights, res_x, res_z, global_x, down_z);
            float h_u = height_at(heights, res_x, res_z, global_x, up_z);
            float span_x = spacing * (float)(right_x - left_x > 0 ? right_x - left_x : 1);
            float span_z = spacing * (float)(up_z - down_z > 0 ? up_z - down_z : 1);
            float nx = -(h_r - h_l) / span_x;
            float ny = 1.0f;
            float nz = -(h_u - h_d) / span_z;
            float length = sqrtf(nx * nx + ny * ny + nz * nz);
            float u;
            float v;

            if (length > 1e-12f) {
                nx /= length;
                ny /= length;
                nz /= length;
            }

            /* builder y-up (x,y,z) → max rh z-up (-x,z,y); 180 yaw around z */
            {
                float bx = field_origin_x + (float)global_x * spacing;
                float bz = field_origin_z + (float)global_z * spacing;
                positions[vi * 3 + 0] = -bx;
                positions[vi * 3 + 1] = bz;
                positions[vi * 3 + 2] = y;
                normals[vi * 3 + 0] = -nx;
                normals[vi * 3 + 1] = nz;
                normals[vi * 3 + 2] = ny;
            }
            u = res_x <= 1 ? 0.0f : (float)global_x / (float)(res_x - 1);
            v = res_z <= 1 ? 0.0f : (float)global_z / (float)(res_z - 1);
            texcoords[vi * 2 + 0] = 1.0f - u;
            texcoords[vi * 2 + 1] = v;
            vi++;
        }
    }

    snprintf(name, sizeof(name), "hf_tile_%d_%d", tile_x, tile_z);
    memset(&mesh, 0, sizeof(mesh));
    mesh.name = name;
    mesh.positions = positions;
    mesh.normals = normals;
    mesh.texcoords = texcoords;
    mesh.indices = indices;
    mesh.vertex_count = vertex_count;
    mesh.triangle_count = triangle_count;

    if (export_one_mesh(scene, &mesh, parent, err, err_cap) != 0) {
        free(positions);
        free(normals);
        free(texcoords);
        return 1;
    }

    free(positions);
    free(normals);
    free(texcoords);
    return 0;
}

UFBX_BRIDGE_API int bridge_save_heightfield_fbx(
    const char *path,
    const float *heights,
    int res_x,
    int res_z,
    int tile_verts,
    int tiles_x,
    int tiles_z,
    float spacing,
    float size_x,
    float size_z,
    int ascii,
    char *err,
    int err_cap
)
{
    ufbxw_scene *scene;
    ufbxw_node root;
    int step;
    int expected_res_x;
    int expected_res_z;
    int triangle_count;
    int32_t *indices;
    int local_z;
    int local_x;
    int tile_z;
    int tile_x;
    int index_i;

    if (!path || !heights || res_x < 2 || res_z < 2 || tile_verts < 2) {
        set_error(err, err_cap, "invalid arguments");
        return 1;
    }
    if (tiles_x < 1 || tiles_z < 1 || spacing <= 0.0f) {
        set_error(err, err_cap, "invalid heightfield layout");
        return 1;
    }

    step = tile_verts - 1;
    expected_res_x = tiles_x * step + 1;
    expected_res_z = tiles_z * step + 1;
    if (res_x != expected_res_x || res_z != expected_res_z) {
        set_error(err, err_cap, "height grid does not match tile layout");
        return 1;
    }

    triangle_count = step * step * 2;
    indices = (int32_t *)malloc((size_t)triangle_count * 3u * sizeof(int32_t));
    if (!indices) {
        set_error(err, err_cap, "out of memory");
        return 1;
    }
    index_i = 0;
    for (local_z = 0; local_z < step; local_z++) {
        for (local_x = 0; local_x < step; local_x++) {
            int i0 = local_z * tile_verts + local_x;
            int i1 = i0 + 1;
            int i2 = i0 + tile_verts;
            int i3 = i2 + 1;
            indices[index_i++] = i0;
            indices[index_i++] = i2;
            indices[index_i++] = i1;
            indices[index_i++] = i1;
            indices[index_i++] = i2;
            indices[index_i++] = i3;
        }
    }

    scene = create_export_scene();
    if (!scene) {
        free(indices);
        set_error(err, err_cap, "ufbxw_create_scene failed");
        return 1;
    }
    /* max is rh z-up; override the y-up defaults from create_export_scene */
    {
        ufbxw_coordinate_axes max_axes;
        max_axes.right = UFBXW_COORDINATE_AXIS_POSITIVE_X;
        max_axes.up = UFBXW_COORDINATE_AXIS_POSITIVE_Z;
        max_axes.front = UFBXW_COORDINATE_AXIS_NEGATIVE_Y;
        ufbxw_scene_set_coordinate_axes(scene, max_axes);
    }

    root = ufbxw_create_node(scene);
    ufbxw_set_name(scene, root.id, "Heightfield");

    for (tile_z = 0; tile_z < tiles_z; tile_z++) {
        for (tile_x = 0; tile_x < tiles_x; tile_x++) {
            if (export_heightfield_tile(
                    scene,
                    root,
                    heights,
                    res_x,
                    res_z,
                    tile_verts,
                    tile_x,
                    tile_z,
                    spacing,
                    size_x,
                    size_z,
                    indices,
                    triangle_count,
                    err,
                    err_cap
                ) != 0) {
                free(indices);
                ufbxw_free_scene(scene);
                return 1;
            }
        }
    }

    free(indices);

    if (finish_export_scene(scene, path, ascii, err, err_cap) != 0) {
        ufbxw_free_scene(scene);
        return 1;
    }
    ufbxw_free_scene(scene);
    return 0;
}
