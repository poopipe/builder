#ifndef BUILDER_UFBX_BRIDGE_H
#define BUILDER_UFBX_BRIDGE_H

#ifdef _WIN32
#ifdef UFBX_BRIDGE_EXPORTS
#define UFBX_BRIDGE_API __declspec(dllexport)
#else
#define UFBX_BRIDGE_API __declspec(dllimport)
#endif
#else
#define UFBX_BRIDGE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BridgeMesh {
    char *name;
    float *positions;
    float *normals;
    float *texcoords;
    int vertex_count;
    int triangle_count;
} BridgeMesh;

/* input mesh for bridge_save_fbx (caller owns all pointers) */
typedef struct BridgeExportMesh {
    const char *name;
    const float *positions; /* vertex_count * 3 */
    const float *normals; /* vertex_count * 3 */
    const float *texcoords; /* vertex_count * 2 */
    const int *indices; /* triangle_count * 3 */
    int vertex_count;
    int triangle_count;
} BridgeExportMesh;

/* returns 0 on success, non-zero on failure; err is optional UTF-8 message buffer */
UFBX_BRIDGE_API int bridge_load_fbx(
    const char *path,
    BridgeMesh *out_mesh,
    char *err,
    int err_cap
);

UFBX_BRIDGE_API void bridge_free_mesh(BridgeMesh *mesh);

/* write one binary fbx with the given meshes; returns 0 on success */
UFBX_BRIDGE_API int bridge_save_fbx(
    const char *path,
    const BridgeExportMesh *meshes,
    int mesh_count,
    char *err,
    int err_cap
);

/* build tile meshes from a dense height grid and write one fbx
   ascii != 0 writes ASCII (for structure tests); otherwise binary */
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
);

#ifdef __cplusplus
}
#endif

#endif
