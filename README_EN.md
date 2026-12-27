Language: [中文](README.md) | English


# MGL - Metal-GL

[![License](https://img.shields.io/badge/License-LGPL--3.0--only-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey.svg)]()
[![OpenGL](https://img.shields.io/badge/OpenGL-3.0--4.6-green.svg)]()
[![Metal](https://img.shields.io/badge/Metal-3.2%2B-orange.svg)]()

**MGL (Metal-GL)** is an Apple Silicon (UMA) graphics translation layer that converts OpenGL 3.0–4.6 and OpenGL ES 2.0 / 3.0–3.2 calls into Apple Metal. It allows existing OpenGL applications to run on macOS using a Metal backend without modification.

## Introduction

### Project Notes

- This is a purely AI-generated coding project. If you dislike or are against AI-generated code, you may leave this repository.
- This project is forked from: https://github.com/openglonmetal/MGL
- Minecraft (MC) is one of the few games that run relatively well on macOS. However, its longevity largely comes from its massive modding community. Apple officially deprecated OpenGL and OpenCL at WWDC 2018 (June 2018), and macOS OpenGL support has been stuck at version 4.1 ever since. The vertex attribute limit (`GL_MAX_VERTEX_ATTRIBS`) is 16, which is far behind modern mod requirements. Many mods and most shader packs cannot run on macOS. This project upgrades OpenGL support to 4.6 and increases `GL_MAX_VERTEX_ATTRIBS` to 30.

## License

Licensing in this repository follows code provenance. The original MGL code at
and before baseline commit `79d38f666336141d962109a864a6744bf66e438c` remains
under the [Apache License 2.0](LICENSE-APACHE-2.0). Modifications made in this
repository after that baseline are licensed by their respective copyright
holders under [LGPL-3.0-only](LICENSE).

This does not relicense the original Apache-2.0 contributions. Files containing
both kinds of material must comply with the license applicable to each portion.
See [LICENSING.md](LICENSING.md) for the complete scope notice. Third-party
components remain under their own licenses.

## Requirements

**Prerequisites:**

- Apple Silicon Mac (`arm64`, Apple7+ / M1+ Unified Memory Architecture; Intel Macs are no longer supported)
- macOS 15.0 or newer (Metal 3.2 / AIR 2.7; Metal 4 placement-sparse features activate automatically at runtime on macOS 26+; `make verify-toolchain` checks the SDK floor)
- Xcode and the **Apple Metal Toolchain** (`metal` / `metallib` compiler)
  - On Xcode 26+ / macOS 26+, the Metal Toolchain is a separate downloadable component; install it with `xcodebuild -downloadComponent MetalToolchain`
  - Only regular builds on CLT-only hosts without the Metal Toolchain fall back to the committed Metal 3.2 aux shader table (`MGL/src/backend/mgl_aux_assets.c`); editing `MGL/aux_shaders/*.metal` requires the Metal Toolchain
  - `make verify-toolchain` checks the SDK floor and `metal` toolchain status
- Homebrew
- `make install-pkgdeps` installs `llvm@15` and `cmake`
  - LLVM 15: AIR backend (AIR bitcode requires typed pointers); **statically linked** by default with hidden visibility and dead-stripping so `libmgl.dylib` has zero Homebrew runtime dependencies (pass `LLVM_LINK=shared` for faster incremental dev links)
  - CMake: required by GLFW and `make gtest`
- GoogleTest for AIR unit tests (`make gtest`, clones into `~/googletest` by default)

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/53453450/MGL-minecraft.git
cd MGL-minecraft
```

### 2. Build dependencies

```bash
# Install build dependencies
make install-pkgdeps
cd external
# Clone dependencies
./clone_external.sh
# Build dependencies
./build_external.sh
```

By default, `clone_external.sh` (and `make` when missing) only fetches the
pinned Apple [metal-cpp](https://github.com/apple/metal-cpp) (header-only) and
the pinned modified [SPIRV-Cross](https://github.com/53453450/SPIRV-Cross)
needed for GL 4.6 core SPIR-V (`ARB_gl_spirv`):
- **`external/glfw`** is the repository's locally modified checkout (never cloned or pulled from upstream); `./build_external.sh` builds that GLFW only (aligned to `MGL_MACOS_DEPLOYMENT_TARGET=15.0`);
- **`OpenGL-Registry`** is dev/spec-only (needed only for `make verify-gl-api`, `scripts/gen_gl_api.py`, and spec-claim scripts) and is **not** fetched by regular builds or `make`. Fetch it on demand via `make fetch-opengl-registry` or `MGL_CLONE_OPENGL_REGISTRY=1 ./clone_external.sh`;
- Legacy `ezxml` (for `spec_parser/` only) is opt-in via `MGL_CLONE_EZXML=1`.

### 3. Build MGL

```bash
# Return to the repository root
cd ..
make          # same as make lib / make core
# make es     # optional separate libmgl_es.dylib (ES-default context)
```

A single `libmgl.dylib` supports dynamic OpenGL version and profile negotiation:
- **Desktop OpenGL 3.0–4.6** (3.2–4.6 Core Profile; defaults to 4.6 Core): select a version via `createGLMContextWithConfig(&MGLContextCreateConfig)` (including explicit default FBO color/depth/stencil formats), GLFW's `GLFW_CONTEXT_VERSION_MAJOR`/`MINOR` hints, or the `MGL_GL_VERSION` environment variable.
- **OpenGL ES 2.0 / 3.0–3.2**: create an ES context in the same library with `createGLMContextWithConfig` or `createGLMContextProfile(1, …)` (`ctx->is_es`). A second dylib is not required. Minecraft / desktop GL keep using the default 4.6 Core context.

Local non-interactive gates:

```bash
make test-packet-all       # architecture gates + packet/lowering/hazard/encode/mesh-GS unit tests
make test-all          # full non-interactive gate (packet unit tests + arch gates + AIR/Metal smoke + headless regression)
make test-regression   # headless image/semantics suite (goldens in MGL_Golden_Images/)
make test-es-smoke     # OpenGL ES 3.2 dylib smoke (run `make es` first)
make test              # interactive GLFW smoke (test_mgl); not the CI gate
```

## Build Outputs

Default `make` produces:

| Path | Description |
|------|------|
| `build/libmgl.dylib` | OpenGL 3.0–4.6 (default 4.6 Core) and optional in-process ES 2.0 / 3.0–3.2 contexts |
| `build/libglfw.dylib` | Modified GLFW library |
| `libmgl.dylib` / `libglfw.dylib` | Root symlinks into `build/` (for `DYLD_LIBRARY_PATH=.`) |

Object files live under `build/core/`. Optional `make es` also builds
`libmgl_es.dylib` (`-DMGL_GL_ES`). Prefer the profile API above for new code.

## Usage

After building, add the following JVM arguments in your launcher:
```JVM
-Dorg.lwjgl.opengl.libname="/yourpath/to/libmgl.dylib"
-Dorg.lwjgl.glfw.libname="/yourpath/to/libglfw.dylib"
```
Point them at the MGL-minecraft build products. Only if something still
`dlopen`s an ES-specific library name: run `make es` and set
`-Dorg.lwjgl.opengles.libname=…/libmgl_es.dylib`.

## Current Status

- Minecraft 1.20.1–1.21.11 runs.
- GL46[CTS](docs/CTS_REPORT.md)

## Project Structure

```
MGL-minecraft/
├── MGL/
│   ├── include/                 # OpenGL API, GLMContext, MGL C ABI
│   ├── generated/               # registry.lock, generated gl46 ABI
│   ├── aux_shaders/             # build-time embedded helper Metal shaders
│   ├── extensions/              # optional extension stubs (e.g. xfb_stub)
│   └── src/                     # production: 6-layer packet engine + compiler (no engine .m)
│       ├── api/                 # GL 4.6 Core / ES 3.2 entry points & generated dispatch tables
│       ├── frontend/            # GL objects & state machine, fe_validate, interned block_pool, packet recorder
│       ├── abi/                 # zero-dep shared C ABI (mgl_packet, state_blocks, shader & mesh-GS ABI)
│       ├── lowering/            # pure-C Metal-free lowering (packet/PSO key/mesh-GS/tess/quads/MSAA/query/XFB)
│       ├── backend/             # runtime (mgl_runtime/encode_thread/executor/encoder_shadow/hazard_tracker/memory_pool/timeline) + Metal-cpp backend
│       ├── platform/            # AppKit / CAMetalLayer / drawable / env flags / trace diagnostics
│       └── compiler/            # GLSL → MGLIR → AIR 2.9 → metallib (native Metal Mesh Shader GS + async compile pool)
├── external/
│   ├── metal-cpp/               # Pinned Apple header-only Metal C++ bindings (fetched by clone_external.sh / make)
│   ├── SPIRV-Cross/             # Core SPIR-V link dependency (ARB_gl_spirv, fetched by clone_external.sh)
│   ├── glfw/                    # local GLFW fork (still has Cocoa .m)
│   ├── OpenGL-Registry/         # dev/spec-only opt-in (make fetch-opengl-registry)
│   └── ezxml/                   # legacy spec_parser opt-in (MGL_CLONE_EZXML=1)
├── test_legacy_compat/          # arch gates, lowering/hazard/runtime, AIR/Metal/gtest unit tests
├── test_regression/             # headless OpenGL/Metal image & semantic regression (245+ cases)
├── test_mgl/                    # interactive GLFW smoke (make test)
├── tools/                       # local probes / CTS helpers
├── benchmark/                   # performance tools
├── scripts/                     # arch gates, API generator, regression, trace, benchmark scripts
├── docs/                        # ARCHITECTURE.md (layering contract), design docs & CTS reports
├── MGL_Golden_Images/           # image regression baselines (SHA-256 pinned)
├── TestImages/                  # test textures
├── config.mk.example            # local SDK/toolchain template
├── build/                       # Makefile output (core object tree + dylibs)
└── Makefile                     # sole build entry point
```

Layer duties, architecture gates (`G-uma`, `G-dep`, `G-err`, `G-sync`, `G-abi`, `G-pure`, `G-compat`, `G-no-compute-gs`, `G-no-legacy-batch`, `G-path == 0`), and forbidden shortcuts: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Implementation TUs must live under the six layer directories or `compiler/`; the `MGL/src` root keeps cross-layer internal headers only. AppKit / `CAMetalLayer` access is concentrated in `platform/mgl_platform_shell.cpp` (ObjC runtime + `objc_msgSend`).

## Core Modules

### Single-Path Packet Engine & Async Encode

MGL executes through a single **Packet Engine** (the legacy deferred batcher, state-key cache, op-stream, stream-merge, ICB, and replay paths have been removed), tailored for Apple Silicon UMA (`StorageModeShared` / `StorageModePrivate` only, no `StorageModeManaged`):

```text
api/       gen_gl_exports.c / mgl_api_lookup.c     # GL entry → ctx->dispatch.*
              │
              ▼
frontend/  fe_validate.c · block_pool.c · recorder.c
              │  immutable state blocks + compact 64B MGLPacket stream (with UMA upload-ring slices)
              ▼
lowering/  lower_packet.c · lower_pso_key.c · lower_mesh_gs.c · lower_tess.c · …
              │  pure C, zero Metal dependency (G-pure)
              ▼
backend/   encode_thread.cpp → executor.cpp → hazard_tracker.cpp → encoder_shadow.cpp → Metal
              ▲                                                    (sole draw owner, G-path=0)
              │ device / layer / drawable
platform/  mgl_platform_shell.cpp
```

- **Immutable state-block interning**: `frontend/block_pool.c` interns raster, depth-stencil, blend, viewport, and binding state into immutable block IDs; the hot path writes compact 64-byte `MGLPacket` entries by ID without duplicating full state snapshots.
- **Asynchronous encode thread**: `backend/encode_thread.cpp` consumes packet chunks off the app thread by default, tracks read/write hazards (`hazard_tracker.cpp`), splits passes or emits barriers as needed, deduplicates bindings in `encoder_shadow.cpp`, and commits Metal command buffers. Set `MGL_ENCODE_THREAD=0` to run synchronous inline encoding for debugging.
- **Single draw owner**: `backend/encoder_shadow.cpp` is the sole file in the repository permitted to invoke Metal `drawPrimitives` / `drawIndexedPrimitives` / `drawMeshThreadgroups` APIs (`G-path == 0`).
- **UMA memory & deferred retirement**: `memory_pool.cpp`, `timeline.cpp`, and `retire_queue.cpp` drive upload-ring reclamation and deferred Metal object release from a single `MTLSharedEvent` timeline.

### Shader & AIR 2.9 Path (Native Mesh Shader GS)

```text
glCompileShader / glLinkProgram
        │
        ▼
frontend/ mgl_legacy_compat.c          # legacy GLSL compatibility
        │
        ▼
compiler/ mgl_glsl_{lexer,parser,sema}.c
        │
        ▼
compiler/ mgl_ir.c · mgl_air_reflect.c
        │
        ▼
compiler/ mgl_air_backend.cpp          # → AIR 2.9 bitcode → metallib
          ├── air_mesh_gs.cpp          # fused VS+GS → native Metal Object/Mesh Shader
          └── air_tess.cpp             # TCS/TES and 4-stage TES→MeshGS
        │
        ▼
compiler/ compile_service.cpp · mgl_air_loader.cpp
backend/  mgl_render*.cpp              # Metal-cpp PSO / BinaryArchive / disk cache
```

- **Native Metal Mesh Shader GS**: Geometry shaders compile directly to AIR 2.9 Metal Mesh Shaders (object-less mesh pipelines for single-invocation GS; fused `object + mesh` pipelines when `invocations > 1`). The legacy Compute GS and GS passthrough VS paths have been completely removed and locked out by the `G-no-compute-gs` gate.
- **Async compilation & caching**: `compiler/compile_service.cpp` and `mgl_air_loader.cpp` provide a worker thread pool, in-memory cache, and disk / `MTLBinaryArchive` caching keyed by `MGL_AIR_CODEGEN_EPOCH`.
- **Precompiled helper shaders**: Helper shaders are embedded as metallib byte tables (`backend/mgl_aux_assets.c`); the runtime never compiles `.metal` source.
- **Soft MinMax samplers**: VS/FS stages with samplers emit a soft minmax variant on demand, bound only when an active sampler uses `GL_MIN` / `GL_MAX`.

### Metal Backend & Platform Shell

- `backend/mgl_render.cpp` is the **only** TU that defines Metal-cpp private implementation macros; buffer, texture, binding, draw, query, readback, and v2 runtime bridging live in sibling `mgl_render_*.cpp` files.
- `backend/mgl_renderer_backend.cpp` owns backend handles, caches, completions, and temporary-resource lifetimes.
- `platform/mgl_platform_shell.cpp` owns `NSView` / `CAMetalLayer` / drawable / `MTLDevice`.

## Debugging

### Runtime Execution Switches

| Variable | Description |
|------|------|
| `MGL_ENCODE_THREAD=0` | Disables the async encode thread and encodes synchronously on the calling thread (async ON by default) |
| `MGL_IMMEDIATE_FLUSH=1` | Flushes and drains every packet immediately; useful for isolating individual draws |
| `MGL_HAZARD_STRICT_PARANOID=1` | Enables strict paranoid hazard barriers for diagnosing cross-pass/resource sync issues |
| `MGL_SHADER_CACHE=0` | Disables the on-disk shader cache at `~/Library/Caches/MGL/shaders_air` |

### MGL_TRACE_LOG

Set `MGL_TRACE_LOG=1` to enable MGL internal trace logging. Logs are written next to `libmgl.dylib` by default, using the file name format `mgl-trace-<pid>.log`.

By default, trace output is not written directly to the terminal or system Console, which keeps Minecraft/launcher logs readable. Set `MGL_TRACE_LOG_STDERR=1` when you also want the trace stream mirrored to `stderr`.

Useful switches:

```bash
MGL_TRACE_LOG=1
MGL_TRACE_LOG_STDERR=1
MGL_TRACE_LOG_DRAW=1
MGL_TRACE_LOG_RESOURCES=1
MGL_TRACE_LOG_PROGRAMS=91,92,93
```

| Variable | Description |
|------|------|
| `MGL_TRACE_LOG` | Enables trace file output |
| `MGL_TRACE_LOG_STDERR` | Mirrors trace output to `stderr`; disabled by default |
| `MGL_TRACE_LOG_DRAW` | Logs draw-call and packet execution diagnostics |
| `MGL_TRACE_LOG_RESOURCES` | Logs more detailed buffer/texture/sampler binding diagnostics |
| `MGL_TRACE_LOG_PROGRAMS` | Focuses tracing on selected programs; accepts comma/space/semicolon/colon-separated values |

`MGL TRACE`, `MGL DUMP`, and shader interface dump diagnostics go through the trace file. `MGL ERROR` / `MGL WARNING` messages remain on the normal log path so real failures are still visible immediately.

Example:

```bash
MGL_TRACE_LOG=1 MGL_TRACE_LOG_DRAW=1 MGL_TRACE_LOG_PROGRAMS=91,92
```

After launch, look for `mgl-trace-<pid>.log` next to the MGL dylib.

### MGL_MIP_DIAG

Set `MGL_MIP_DIAG=1` to report the sampled texture's actual mip chain and sampler
state. This is for diagnosing mipmap-related visual artifacts.

It is independent of `MGL_TRACE_LOG`: per-binding trace lines are too dense, and
frame rate drops too far to see view-dependent defects. Output uses the normal log
path with the `MGL MIP_DIAG` prefix, and it only prints when state changes — silent
while the picture is stable, a burst of logs when something flips.

| Record | Trigger | Purpose |
|------|--------|------|
| `MIP_DIAG texture` | Texture bind | Whether GL and Metal mip counts match, `mipmapped`/`genmipmaps` flags, `mtlTex` pointer changes (a new pointer means the texture was rebuilt) |
| `MIP_DIAG frag` | Fragment sampler resolve | Active filter, LOD clamp, `BASE_LEVEL`/`MAX_LEVEL`; whether the render target is sampled through a Y-flip copy (`viaCopy`), copy mip count, dirty mip mask, and version |

```bash
MGL_MIP_DIAG=1
```

## Acknowledgements

- [Khronos Group](https://www.khronos.org/) - OpenGL Registry and GL CTS
- [LLVM](https://llvm.org/) - AIR backend code generation
- [Apple metal-cpp](https://github.com/apple/metal-cpp) - Metal C++ bindings
- [GLFW](https://www.glfw.org/) - Window management library
- [openglonmetal/MGL](https://github.com/openglonmetal/MGL) - Original MGL framework; MGL-minecraft would not exist without it
- [Hexeption/MCP-Reborn](https://github.com/Hexeption/MCP-Reborn)
- [apitrace](https://github.com/apitrace/apitrace)
