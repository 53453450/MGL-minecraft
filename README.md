Language: 中文 | [English](README_EN.md)


# MGL - Metal-GL

[![License](https://img.shields.io/badge/License-LGPL--3.0--only-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey.svg)]()
[![OpenGL](https://img.shields.io/badge/OpenGL-3.0--4.6-green.svg)]()
[![Metal](https://img.shields.io/badge/Metal-3.2%2B-orange.svg)]()

**MGL (Metal-GL)** 是一个面向 Apple Silicon (UMA) 的图形驱动层，将 OpenGL 3.0–4.6 和 OpenGL ES 2.0 / 3.0–3.2 转译到 Apple Metal。它允许现有的 OpenGL 应用无需修改即可在 macOS 上使用 Metal 后端运行。

## 前言

### 项目说明

- 这是一个纯粹的AI coding项目，如果你反感/厌恶AI代码，你可以离开此仓库
- 本项目分支于MGL：https://github.com/openglonmetal/MGL
- Minecraft(以下简称MC)是在mac上为数不多的运行较好的游戏之一，可是，MC可以长盛不衰的原因来自于它庞大的Mod社区，但是Apple 于2018年6 月在 WWDC 2018 上正式宣布弃用OpenGL与OpenCL，macOS的OpenGL支持永远停在了4.1版本，顶点着色器上限（GL_MAX_VERTEX_ATTRIBS）是16，这与现今的Mod社区严重脱节，部分mod与绝大多数的光影无法在macOS上运行。此项目将OpenGL提升至4.6，并将GL_MAX_VERTEX_ATTRIBS=30

## 许可证

本仓库按代码来源分别适用许可证。基线提交
`79d38f666336141d962109a864a6744bf66e438c` 及其之前的原 MGL 代码继续使用
[Apache License 2.0](LICENSE-APACHE-2.0)；该基线之后本存储库中的修改由相应版权
持有人按 [LGPL-3.0-only](LICENSE) 授权。

这不是对原 Apache-2.0 贡献的重新许可。包含两类内容的文件必须分别遵守适用于
各部分的许可证。完整范围说明见 [LICENSING.md](LICENSING.md)，第三方组件继续使用
其各自许可证。

## 要求

**前置**:

- Apple Silicon Mac（`arm64`，Apple7+ / M1 及以上统一内存 UMA；不再支持 Intel Mac）
- macOS 15.0 或更新版本（Metal 3.2 / AIR 2.7；在 macOS 26+ 上自动启用 Metal 4 placement-sparse 扩展；`make verify-toolchain` 会检查 SDK 版本）
- Xcode 与 **Apple Metal Toolchain**（`metal` / `metallib` 编译器）
  - 在 Xcode 26+ / macOS 26+ 上 Metal 工具链是独立组件，需执行 `xcodebuild -downloadComponent MetalToolchain` 安装
  - 仅在未安装 Metal Toolchain 的纯 CLT 环境普通构建时，才会回退复用仓库预提交的 `MGL/src/backend/mgl_aux_assets.c` 辅助着色器表；修改 `MGL/aux_shaders/*.metal` 时必须安装 Metal Toolchain
  - `make verify-toolchain` 会检查 SDK 版本与 `metal` 工具链状态
- Homebrew
- `make install-pkgdeps` 安装 `llvm@15`、`cmake`
  - LLVM 15：AIR 后端（因 AIR bitcode 需要 typed pointers）；默认按组件**静态链接**（`-load_hidden` + `-dead_strip`），产物 `libmgl.dylib` 零 Homebrew 运行期依赖（可用 `LLVM_LINK=shared` 切回动态链接加速本地增量测试）
  - CMake：GLFW 与 `make gtest` 需要
- 跑 AIR gtest 时还需要 GoogleTest（`make gtest`，默认克隆到 `~/googletest`）

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/53453450/MGL-minecraft.git
cd MGL-minecraft
```

### 2. 构建

```bash
#安装构建依赖
make install-pkgdeps
cd external
#克隆依赖
./clone_external.sh
# 依赖编译
./build_external.sh
```

`clone_external.sh` 默认仅在目录缺失时拉取锁定 commit 的 Apple
[metal-cpp](https://github.com/apple/metal-cpp)（header-only）和修改版
[SPIRV-Cross](https://github.com/53453450/SPIRV-Cross)（核心特性 `ARB_gl_spirv` 依赖）；`make` 缺失时也会自动调用它：
- **`external/glfw`** 是仓库的本地修改版本，不会从远端克隆或更新；`./build_external.sh` 只构建该 GLFW（自动对齐 `MGL_MACOS_DEPLOYMENT_TARGET=15.0`）；
- **`OpenGL-Registry`** 仅在开发/规范校验（`make verify-gl-api`、`scripts/gen_gl_api.py`、`spec_claims`）时需要，普通构建与 `make` **不再**拉取它；如需按需获取，可执行 `make fetch-opengl-registry` 或 `MGL_CLONE_OPENGL_REGISTRY=1 ./clone_external.sh`；
- 仅运行历史 `spec_parser/` 工具时才需 `MGL_CLONE_EZXML=1` 拉取 `ezxml`。

### 3. 编译 MGL

```bash
#返回主目录
cd ..
make          # 等同 make lib / make core
# make es     # 可选的单独 libmgl_es.dylib（默认上下文为 ES）
```

同一个 `libmgl.dylib` 支持动态协商 OpenGL 版本与 Profile：
- **桌面 OpenGL 3.0–4.6**（3.2–4.6 为 Core Profile，默认 4.6 Core）：可通过 `createGLMContextWithConfig(&MGLContextCreateConfig)`（支持显式默认 FBO 颜色/深度/模板格式）、GLFW 的 `GLFW_CONTEXT_VERSION_MAJOR`/`MINOR` 提示，或 `MGL_GL_VERSION` 环境变量指定；
- **OpenGL ES 2.0 / 3.0–3.2**：在同一库内通过 `createGLMContextWithConfig` 或 `createGLMContextProfile(1, …)` 创建（`ctx->is_es`），不必再编第二份 dylib。Minecraft / 桌面 GL 路径默认仍使用 4.6 Core 上下文。

本地非交互门禁：

```bash
make test-packet-all       # 架构门禁 + packet/lowering/hazard/encode/mesh-GS 单测
make test-all          # 完整非交互门禁（packet 单测 + 架构门禁 + AIR/Metal smoke + headless 回归）
make test-regression   # 仅跑 headless 图像/语义回归（golden 在 MGL_Golden_Images/）
make test-es-smoke     # OpenGL ES 3.2 dylib 冒烟（需先 make es）
make test              # 交互式 GLFW 冒烟（test_mgl），不是 CI 门禁
```

## 构建产物

默认 `make` 完成后：

| 路径 | 说明 |
|------|------|
| `build/libmgl.dylib` | OpenGL 3.0–4.6（默认 4.6 Core）及同库可选 ES 2.0 / 3.0–3.2 上下文 |
| `build/libglfw.dylib` | 修改版 GLFW 库 |
| `libmgl.dylib` / `libglfw.dylib` | 指向 `build/` 的根目录符号链接（方便 `DYLD_LIBRARY_PATH=.`） |

中间对象在 `build/core/`。可选 `make es` 才会额外生成 `libmgl_es.dylib`（`-DMGL_GL_ES`；新代码优先用上面的 profile API）。

## 使用方法

编译完成后在启动器的 Java 参数中添加：
```JVM
-Dorg.lwjgl.opengl.libname="/yourpath/to/libmgl.dylib"
-Dorg.lwjgl.glfw.libname="/yourpath/to/libglfw.dylib"
```
指向 MGL-minecraft 的产物，让它们接管渲染。仅当外部仍 `dlopen` ES 专用库名时，才需要先 `make es` 并设置 `-Dorg.lwjgl.opengles.libname=…/libmgl_es.dylib`。

## 现状

- Minecraft 1.20.1-1.21.11 可正常运行。
- GL46[CTS](docs/CTS_REPORT.md)

## 项目结构

```
MGL-minecraft/
├── MGL/
│   ├── include/                 # OpenGL API、GLMContext、MGL C ABI
│   ├── generated/               # registry.lock、gl46 ABI 生成物
│   ├── aux_shaders/             # 构建期编入的辅助 Metal shader
│   ├── extensions/              # 可选扩展桩（如 xfb_stub）
│   └── src/                     # 生产实现：6 层 packet 引擎 + 编译器（无引擎 .m）
│       ├── api/                 # GL 4.6 Core / ES 3.2 入口与生成 dispatch 表
│       ├── frontend/            # GL 对象与状态机、fe_validate、不可变 block_pool、packet recorder
│       ├── abi/                 # 跨层共享零依赖 C ABI（mgl_packet / state_blocks / shader & mesh-GS ABI）
│       ├── lowering/            # 纯 C 无 Metal lowering（packet/PSO key/mesh-GS/tess/quads/MSAA/query/XFB）
│       ├── backend/             # 运行时（mgl_runtime/encode_thread/executor/encoder_shadow/hazard_tracker/memory_pool/timeline）+ Metal-cpp 后端
│       ├── platform/            # AppKit / CAMetalLayer / drawable / env flags / trace 诊断
│       └── compiler/            # GLSL → MGLIR → AIR 2.9 → metallib（含原生 Metal Mesh Shader GS 与异步编译池）
├── external/
│   ├── metal-cpp/               # 锁定 commit 的 Apple header-only Metal C++ bindings（由 clone_external.sh / make 拉取）
│   ├── SPIRV-Cross/             # Core SPIR-V 链接依赖（ARB_gl_spirv，由 clone_external.sh 拉取）
│   ├── glfw/                    # 本仓库维护的本地 GLFW（仍含 Cocoa .m）
│   ├── OpenGL-Registry/         # 仅开发/规范校验按需拉取（make fetch-opengl-registry）
│   └── ezxml/                   # 仅历史 spec_parser 按需拉取（MGL_CLONE_EZXML=1）
├── test_legacy_compat/          # 架构门禁、lowering/hazard/runtime、AIR/Metal/gtest 单测
├── test_regression/             # headless OpenGL/Metal 图像与语义回归（245+ 用例）
├── test_mgl/                    # 交互式 GLFW 冒烟（make test）
├── tools/                       # 本地探测 / CTS 辅助工具
├── benchmark/                   # 性能测试
├── scripts/                     # 架构门禁、API 生成、回归、trace、benchmark
├── docs/                        # ARCHITECTURE.md（分层契约）、设计文档与 CTS 报告
├── MGL_Golden_Images/           # 图像回归基准（SHA-256 锁定）
├── TestImages/                  # 测试纹理
├── config.mk.example            # 本地 SDK/toolchain 模板
├── build/                       # Makefile 输出（core 对象树 + dylib）
└── Makefile                     # 唯一构建入口
```

分层职责、架构门禁（`G-uma` / `G-dep` / `G-err` / `G-sync` / `G-abi` / `G-pure` / `G-compat` / `G-no-compute-gs` / `G-no-legacy-batch` / `G-path == 0`）与禁止捷径见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。`MGL/src` 根目录只保留跨层内部头，实现 TU 必须落在六层目录或 `compiler/`。AppKit / `CAMetalLayer` 交互集中在 `platform/mgl_platform_shell.cpp`（ObjC runtime + `objc_msgSend`）。

## 核心模块说明

### 单路径 Packet 引擎与异步编码

MGL 采用单一执行路径的 **Packet 引擎**（已移除旧版延迟批处理 / state-key / op-stream / ICB / replay 路径），针对 Apple Silicon UMA（纯 `StorageModeShared` / `StorageModePrivate`，无 `StorageModeManaged`）设计：

```text
api/       gen_gl_exports.c / mgl_api_lookup.c     # GL 入口 → ctx->dispatch.*
              │
              ▼
frontend/  fe_validate.c · block_pool.c · recorder.c
              │  不可变状态块 + 紧凑 64B MGLPacket 流（含 UMA 上传环切片）
              ▼
lowering/  lower_packet.c · lower_pso_key.c · lower_mesh_gs.c · lower_tess.c · …
              │  纯 C、零 Metal 依赖（G-pure）
              ▼
backend/   encode_thread.cpp → executor.cpp → hazard_tracker.cpp → encoder_shadow.cpp → Metal
              ▲                                                    (唯一 draw 入口, G-path=0)
              │ device / layer / drawable
platform/  mgl_platform_shell.cpp
```

- **不可变状态块去重**：`frontend/block_pool.c` 将 raster / depth-stencil / blend / viewport / binding 状态 intern 为不可变 block ID，热路径通过 O(1) ID 引用写入 `MGLPacket`，避免重复状态快照拷贝。
- **异步编码线程**：`backend/encode_thread.cpp` 默认在独立线程消费 packet chunk、自动跟踪读写 hazard（`hazard_tracker.cpp`）并按需切分 pass / 发射 barrier，经 `encoder_shadow.cpp` 冗余绑定过滤后提交 Metal 命令缓冲区；设置 `MGL_ENCODE_THREAD=0` 可切回同步内联编码便于调试。
- **唯一绘制所有权**：`backend/encoder_shadow.cpp` 是全仓唯一允许调用 Metal `drawPrimitives` / `drawIndexedPrimitives` / `drawMeshThreadgroups` 等接口的文件（`G-path == 0`）。
- **UMA 内存与延迟回收**：`memory_pool.cpp` + `timeline.cpp` + `retire_queue.cpp` 以 `MTLSharedEvent` 时间线驱动环形上传缓冲与 Metal 对象延迟回收。

### 着色器与 AIR 2.9 路径（原生 Mesh Shader GS）

```text
glCompileShader / glLinkProgram
        │
        ▼
frontend/ mgl_legacy_compat.c          # 旧 GLSL 语法兼容
        │
        ▼
compiler/ mgl_glsl_{lexer,parser,sema}.c
        │
        ▼
compiler/ mgl_ir.c · mgl_air_reflect.c
        │
        ▼
compiler/ mgl_air_backend.cpp          # → AIR 2.9 bitcode → metallib
          ├── air_mesh_gs.cpp          # VS+GS 融合为原生 Metal Object/Mesh Shader
          └── air_tess.cpp             # TCS/TES 与 4-stage TES→MeshGS
        │
        ▼
compiler/ compile_service.cpp · mgl_air_loader.cpp
backend/  mgl_render*.cpp              # Metal-cpp PSO / BinaryArchive / 磁盘缓存
```

- **原生 Metal Mesh Shader GS**：Geometry Shader 统一编译为 AIR 2.9 Metal Mesh Shader（单 invocation 直接发射无 object stage 的 mesh pipeline；多 `invocations` 自动生成 `object + mesh` pipeline），彻底移除旧版 Compute GS 与 GS passthrough VS（`G-no-compute-gs` 门禁强制保障）。
- **异步编译与磁盘缓存**：`compiler/compile_service.cpp` 与 `mgl_air_loader.cpp` 提供多线程编译池、内存缓存及基于 `MGL_AIR_CODEGEN_EPOCH` 校验的磁盘 / `MTLBinaryArchive` 缓存。
- **预编译辅助 Shader**：辅助 shader 以 metallib 字节表嵌入（`backend/mgl_aux_assets.c`），运行时不编译 `.metal` 源码。
- **Soft MinMax 采样器**：带 sampler 的 VS/FS 在 link 时按需生成 soft minmax 变体，仅当绑定采样器使用 `GL_MIN` / `GL_MAX` 时启用。

### Metal Backend 与平台壳

- `backend/mgl_render.cpp` 是**唯一定义** Metal-cpp private implementation 宏的 TU；buffer / texture / binding / draw / query / readback / v2 桥接拆分在同目录 `mgl_render_*.cpp`。
- `backend/mgl_renderer_backend.cpp` 持有 handle、cache、completion 与临时资源生命周期。
- `platform/mgl_platform_shell.cpp` 持有 `NSView` / `CAMetalLayer` / drawable / `MTLDevice`。

## 调试

### 运行时执行开关

| 变量 | 说明 |
|------|------|
| `MGL_ENCODE_THREAD=0` | 关闭异步编码线程，改为在调用线程同步内联编码（默认开启异步编码） |
| `MGL_IMMEDIATE_FLUSH=1` | 每个 packet 立即 flush 并排空，便于定位单个 draw 问题 |
| `MGL_HAZARD_STRICT_PARANOID=1` | 启用严格 hazard 屏障模式，用于排查跨 pass/资源同步问题 |
| `MGL_SHADER_CACHE=0` | 禁用 `~/Library/Caches/MGL/shaders_air` 磁盘着色器缓存 |

### MGL_TRACE_LOG

设置 `MGL_TRACE_LOG=1` 可以启用 MGL 内部 trace 日志。日志默认写到 `libmgl.dylib` 所在目录，文件名格式为 `mgl-trace-<pid>.log`。

默认情况下，trace 不会直接输出到终端或系统 Console，避免 Minecraft/启动器日志被大量诊断信息刷屏。需要同时镜像到 `stderr` 时，额外设置 `MGL_TRACE_LOG_STDERR=1`。

常用开关：

```bash
MGL_TRACE_LOG=1
MGL_TRACE_LOG_STDERR=1
MGL_TRACE_LOG_DRAW=1
MGL_TRACE_LOG_RESOURCES=1
MGL_TRACE_LOG_PROGRAMS=91,92,93
```

| 变量 | 说明 |
|------|------|
| `MGL_TRACE_LOG` | 启用 trace 文件输出 |
| `MGL_TRACE_LOG_STDERR` | 将 trace 同步镜像到 `stderr`，默认关闭 |
| `MGL_TRACE_LOG_DRAW` | 记录绘制调用与 packet 执行诊断 |
| `MGL_TRACE_LOG_RESOURCES` | 记录更详细的 buffer/texture/sampler 绑定诊断 |
| `MGL_TRACE_LOG_PROGRAMS` | 只重点追踪指定 program，支持逗号/空格/分号/冒号分隔 |

`MGL TRACE`、`MGL DUMP`、shader interface dump 等诊断输出统一进入 trace 文件。`MGL ERROR` / `MGL WARNING` 仍会保留在普通日志路径中，方便第一时间发现真实故障。

示例：

```bash
MGL_TRACE_LOG=1 MGL_TRACE_LOG_DRAW=1 MGL_TRACE_LOG_PROGRAMS=91,92
```

启动后，在 MGL dylib 所在目录查找 `mgl-trace-<pid>.log`。

### MGL_MIP_DIAG

设置 `MGL_MIP_DIAG=1` 报告被采样纹理的实际 mip 链和采样器状态，用于排查 mipmap 相关的画面异常。

它独立于 `MGL_TRACE_LOG`：逐绑定的 trace 行密度太高，帧率会掉到看不出随视角变化的瑕疵。输出走普通日志路径，前缀 `MGL MIP_DIAG`，并且只在状态发生变化时打印——画面稳定时完全静默，突然出现一批日志就说明某个状态翻转了。

| 记录 | 触发点 | 用途 |
|------|--------|------|
| `MIP_DIAG texture` | 纹理绑定 | GL 与 Metal 两侧的级数是否一致、`mipmapped`/`genmipmaps` 标志、`mtlTex` 指针变化（指针变了说明纹理被重建） |
| `MIP_DIAG frag` | 片元采样器解析 | 生效的 filter、LOD 夹取、`BASE_LEVEL`/`MAX_LEVEL`；以及渲染目标是否经 Y-flip 副本采样（`viaCopy`）、副本级数、脏 mip 掩码和版本号 |

```bash
MGL_MIP_DIAG=1
```

## 致谢

- [Khronos Group](https://www.khronos.org/) - OpenGL Registry and GL CTS
- [LLVM](https://llvm.org/) - AIR backend code generation
- [Apple metal-cpp](https://github.com/apple/metal-cpp) - Metal C++ bindings
- [GLFW](https://www.glfw.org/) - 窗口管理库
- [openglonmetal/MGL](https://github.com/openglonmetal/MGL) - MGL框架，没有它就没有MGL-minecraft
- [Hexeption/MCP-Reborn](https://github.com/Hexeption/MCP-Reborn) 
- [apitrace](https://github.com/apitrace/apitrace)
