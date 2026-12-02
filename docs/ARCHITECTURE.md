# MGL 当前架构契约

本文记录当前代码树实际维护的 6 层架构边界、所有权规则与自动化验证门禁。

## 分层职责

| 层 | 目录 | 可以拥有 | 不应承担 |
|---|---|---|---|
| API | `MGL/src/api` | GL 4.6 Core / ES 3.2 入口、生成 dispatch 表、`mgl_api_lookup` | Metal 对象或 renderer 内部操作 |
| Frontend | `MGL/src/frontend` | GL 对象与状态机、参数校验（`fe_validate`）、不可变状态块池（`block_pool`）、packet 录制器（`recorder`） | Metal 生命周期、encoder 细节、lowering 内部实现 |
| ABI | `MGL/src/abi` | 零依赖共享 C ABI 头（`mgl_packet.h`、`mgl_state_blocks.h`、`mgl_handles.h`、`mgl_shader_abi.h`、`mgl_air_mesh_gs_abi.h`、`mgl_air_tess_abi.h`、`mgl_gs_xfb_layout.h`） | 任何平台、Metal 或 GL 上下文依赖 |
| Lowering | `MGL/src/lowering` | 纯 C 无 Metal lowering（`lower_packet`、`lower_pso_key`、`lower_mesh_gs`、`lower_tess`、`lower_quads`、`lower_msaa`、`lower_query_xfb`、资源/blit/sampler plan） | Metal framework 链接、GL 错误写入、backend 对象分配/释放 |
| Backend | `MGL/src/backend` | v2 运行时（`v2_runtime`、`encode_thread`、`executor`、`encoder_shadow`、`hazard_tracker`、`resource_table`、`memory_pool`、`timeline`、`retire_queue`）、Metal-cpp 对象/PSO/缓存（`mgl_render*.cpp`、`mgl_renderer_backend.cpp`） | GL 错误写入、GLSL parser/AST、AppKit/窗口细节 |
| Platform | `MGL/src/platform` | AppKit / `CAMetalLayer` / `MTLDevice` / drawable / present、环境变量开关、trace 与诊断日志 | packet lowering、pass/AIR/compute/texture 内部实现 |
| Compiler | `MGL/src/compiler` | GLSL frontend、MGLIR、AIR 2.9（含原生 Mesh Shader GS 与 Tessellation）、reflection、异步编译服务（`compile_service`）、`mgl_air_loader` | 平台窗口状态或前端 GL 状态机 |

跨层调用优先复用 `MGL/src/abi/` 与窄接口头（`mgl_render_api_*.h`、`mgl_render_pass_public.h`、`mgl_render_values.h`、`mgl_backend_handles.h`、`mgl_rt_write_mark.h`）。

## 核心所有权与不变量

- **Apple Silicon UMA 单目标**：仅支持 `arm64` Apple Silicon 统一内存（`StorageModeShared` / `StorageModePrivate`）；禁止 `StorageModeManaged`、`didModifyRange`、`synchronizeResource`（`G-uma`）。
- **单路径 v2 Packet 引擎**：旧版延迟批处理、state-key、op-stream、stream-merge、ICB 与 replay 路径已彻底删除（`G-no-legacy-batch`）。所有常规绘制与清屏统一走 `frontend/recorder` → `lowering/` → `backend/encode_thread` → `backend/executor`。
- **唯一绘制编码所有权**：`MGL/src/backend/encoder_shadow.cpp` 是全仓唯一允许调用 Metal `drawPrimitives*` / `drawIndexedPrimitives*` / `drawMeshThreadgroups*` 的文件（`G-path == 0`）。
- **原生 Mesh Shader GS**：Geometry Shader 统一编译为 AIR 2.9 Metal Object/Mesh Shader；旧版 Compute GS 与 GS passthrough VS 已删除并由 `G-no-compute-gs` 禁止回流。
- **Active GL state**：`ctx->active_state` 是唯一指针；只有 `mglContextSetActiveState` 写入。
- **Context/backend attachment**：`frontend/mgl_context_renderer_backend.c` 拥有 context 锁、lease begin 和 detach；`backend/` 只接收 opaque `GLMContext`，不读取其内部字段。
- **CompilePlan / CompileArtifact**：`MGLCompilePlan` 是单阶段编译的纯数据输入；`MGLCompileArtifact` 拥有 metallib、reflection 和 TU，只有完整成功才发布到 Program。
- **GS XFB ABI**：C 与 Metal 共用 `abi/mgl_gs_xfb_layout.h` 的容量和常量，两侧 struct 均由编译期断言检查 size/offset（`G-abi`）。
- **Texture staging**：pool 记录 device 身份，最终 `mglRenderShutdown` 调用 `mglRenderTextureStagingPoolShutdown`。

## 禁止的捷径

- 不在 `MGL/src` 根目录新增实现 TU；实现文件必须进入六层目录或 `compiler/`，根目录只保留跨层内部头。
- 不在 `lowering/` 或 `backend/` 中写入 GL 错误（`G-err`）。
- 不为修分层而新增无条件 flush、`glFinish` 或白名单外的 `waitUntilCompleted`（`G-sync`）。
- 不在 `MGL_Golden_Images/` 中未经审查修改参考图像（`G-compat` 校验 SHA-256 清单）。
- 不增加任何门禁 baseline；债务下降后及时运行 `--update` 收紧基线。

## 验证入口

- `make test-v2-all`：v2 架构门禁（`scripts/check_v2_arch.py`：`G-uma`、`G-dep`、`G-err`、`G-sync`、`G-abi`、`G-pure`、`G-compat`、`G-no-compute-gs`、`G-no-legacy-batch`、`G-path == 0`）+ block pool、纯 C lowering、hazard/shadow、v2 pipeline、encode thread、mesh-GS & compile service、v2 runtime、API 生成与 AIR 2.9 Mesh GS 单测。
- `make test-architecture-gates` / `make test-arch-layer-gates` / `make check-layering` / `make check-c-duplicates`：目录级依赖、重复符号与门禁自测。
- `make test-state-invariants` / `make test-active-state-restore`：状态机布局与 `active_state` 恢复不变式。
- `make test-air` / `make test-metalcpp`：AIR 编译器、gtest、PSO、backend 与平台壳冒烟。
- `make test-regression` / `MGL_ENCODE_THREAD=0 make test-regression`：245+ headless OpenGL/Metal 图像与语义回归（异步与同步编码双模式）。
- `make test-es-smoke`：OpenGL ES 3.2 dylib 冒烟。
- `make test-all`：完整非交互门禁（需在真实 Apple Silicon GPU 上运行）。
