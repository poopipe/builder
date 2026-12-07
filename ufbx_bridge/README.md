# ufbx bridge

This folder builds a tiny DLL that wraps [ufbx](https://github.com/ufbx/ufbx) (import) and [ufbx_write](https://github.com/ufbx/ufbx-write) (export) so we don't need numpy / pyufbx.

## Build (Windows, cmd.exe)

```bat
cd ufbx_bridge
build.cmd
```

That downloads `ufbx` / `ufbx_write` sources if missing and produces `ufbx_bridge/build/ufbx_bridge.dll`.

Needs either:

- **MSVC**: open *x64 Native Tools Command Prompt for VS*, then run `build.cmd`
- **or MinGW `gcc`** on PATH

Rebuild after pulling when `ufbx_bridge.c` or the vendored writer changes.

## Runtime

Python loads `ufbx_bridge/build/ufbx_bridge.dll` via ctypes (see `builder.io.ufbx_bridge`).

- `bridge_load_fbx` — densest mesh from an `.fbx`
- `bridge_save_fbx` — write one binary `.fbx` with one or more meshes (positions, normals, UVs)
