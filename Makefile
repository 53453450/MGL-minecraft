-include config.mk

SHELL := /bin/bash
.DEFAULT_GOAL := lib

# Resolve host/toolchain probes once. Values supplied by config.mk or the
# command line remain overrideable.
SDK_ROOT ?= $(shell xcrun --sdk macosx --show-sdk-path)
SDK_ROOT := $(strip $(SDK_ROOT))
APPLE_CLANG ?= $(shell xcrun --find clang)
APPLE_CLANG := $(strip $(APPLE_CLANG))
APPLE_CLANGXX ?= $(shell xcrun --find clang++)
APPLE_CLANGXX := $(strip $(APPLE_CLANGXX))
HOST_ARCH ?= $(shell uname -m)
HOST_ARCH := $(strip $(HOST_ARCH))
# Default C/C++ TU compilers.  make would otherwise fall back to bare `cc` /
# `c++` resolved through $PATH, which silently drifts when a CI job prepends a
# Homebrew LLVM bin dir: brew clang++ carries its own libc++ and fails against
# the macOS SDK headers (16 "reference to unresolved using declaration" errors
# in <cmath>/<compare>).  Pinning to the selected Xcode keeps every TU - C,
# ObjC ($(APPLE_CLANG)), C++ and the LLVM-linked test binaries ($(LLVM_CXX)) -
# on one toolchain.  config.mk / environment overrides still win.
# NOTE: `?=` cannot be used here: make's built-in CC/CXX have origin "default",
# which `?=` treats as already defined, so the pin would be silently ignored.
# Only take over when nobody (environment, config.mk, command line) set them.
ifeq ($(origin CC),default)
CC := $(APPLE_CLANG)
endif
ifeq ($(origin CXX),default)
CXX := $(APPLE_CLANGXX)
endif

# Metal toolchain floor.  The injected aux metallibs (see MGL/aux_shaders) are
# built by the Metal 4 frontend that ships with the macOS 26+ SDK; Xcode 15.x
# (Metal 3) rejects them, e.g. "lambda expressions are not supported in Metal"
# in gs_xfb_scatter.metal.  `make verify-toolchain` fails fast and names the
# fix instead of surfacing an opaque MSL error from deep inside a -j build.
MACOS_SDK_VERSION ?= $(shell xcrun --sdk macosx --show-sdk-version 2>/dev/null)
MACOS_SDK_VERSION := $(strip $(MACOS_SDK_VERSION))
MACOS_SDK_MAJOR := $(firstword $(subst ., ,$(MACOS_SDK_VERSION)))
MGL_MIN_MACOS_SDK_MAJOR ?= 26

# build dirs
build_dir ?= build
build_core_dir := $(build_dir)/core
build_es_dir := $(build_dir)/es

CFLAGS += -Wall #-Wunused-parameter #-Wextra
CFLAGS += -gfull
CFLAGS += -O2
# Keep default C++ TUs aligned with C/ObjC: same opt, debug, arch, and SDK.
# CXXFLAGS_GL_* previously omitted these and compiled mgl_render.cpp /
# mgl_air_backend.cpp without -O*/-arch/-isysroot (ARCHITECTURE_AUDIT A11).
CXXFLAGS += -gfull
CXXFLAGS += -O2
CXXFLAGS += -arch $(HOST_ARCH)
CXXFLAGS += -isysroot $(SDK_ROOT)
#CFLAGS += -00
# Sanitizer builds: `make SANITIZE=address lib` (or =thread).  Production
# builds stay unsanitized; ASan-loaded dylibs are known to crash under
# dlopen() so sanitized runs use the standalone regression binary.
ifdef SANITIZE
CFLAGS += -fsanitize=$(SANITIZE) -fno-omit-frame-pointer
CXXFLAGS += -fsanitize=$(SANITIZE) -fno-omit-frame-pointer
LIBS += -fsanitize=$(SANITIZE)
endif
CFLAGS += -arch $(HOST_ARCH)
LIBS += -arch $(HOST_ARCH)

LIBS += -F$(SDK_ROOT)/System/Library/Frameworks
LIBS += -framework Metal -framework OpenGL -framework Foundation \
        -framework AppKit -framework QuartzCore
# The platform shell is C++ now (no .m): it references AppKit's window
# notification constants and CoreAnimation's filter constant directly, so those
# frameworks are named explicitly instead of arriving through an Objective-C
# translation unit (log 210).

CFLAGS += -IMGL/include
CFLAGS += -IMGL/include/GL # "glcorearb.h"
CFLAGS += -IMGL/src                 # mgl_safety.h and flat-layer local headers
CFLAGS += -IMGL/src/abi -IMGL/src/api -IMGL/src/frontend
CFLAGS += -IMGL/src/lowering -IMGL/src/backend -IMGL/src/platform
CFLAGS += -IMGL/src/compiler        # AIR/GLSL local headers after Phase 6 move
CFLAGS += -IMGL/src/L0_platform     # shell/objc bridge after Phase 6 move
CFLAGS += -IMGL/src/L1_backend -IMGL/src/L4_context
CXXFLAGS += -IMGL/include -IMGL/include/GL
CXXFLAGS += -IMGL/src -IMGL/src/abi -IMGL/src/api -IMGL/src/frontend
CXXFLAGS += -IMGL/src/lowering -IMGL/src/backend -IMGL/src/platform
CXXFLAGS += -IMGL/src/compiler -IMGL/src/L0_platform
CXXFLAGS += -IMGL/src/L1_backend -IMGL/src/L4_context

# GLFW configuration for shared library build
CFLAGS += -I./external/glfw/include -I./external/glfw/src
CXXFLAGS += -I./external/glfw/include -I./external/glfw/src

# macOS specific compile definitions for GLFW
CFLAGS += -D_COCOA -D_GLFW_COCOA
CXXFLAGS += -D_COCOA -D_GLFW_COCOA

# SPIRV-Cross (external/SPIRV-Cross) for glShaderBinary / glSpecializeShader.
# Must land on CFLAGS before CFLAGS_GL_CORE/ES capture below.
SPIRV_CROSS_DIR := external/SPIRV-Cross
CFLAGS += -I$(SPIRV_CROSS_DIR) -DMGL_HAVE_SPIRV_CROSS=1
CXXFLAGS += -I$(SPIRV_CROSS_DIR) -DMGL_HAVE_SPIRV_CROSS=1

# GL_CORE SPECIFIC FLAGS
CFLAGS_GL_CORE := $(CFLAGS) -DMGL_GL_CORE

# GL_ES SPECIFIC FLAGS
CFLAGS_GL_ES := $(CFLAGS) -DMGL_GL_ES

# Add CoreFoundation framework headers for GLFW Objective-C compilation
GLFW_FRAMEWORKS = -framework Cocoa -framework CoreFoundation -framework CoreGraphics \
                  -framework IOKit -framework Foundation -framework QuartzCore \
                  -framework Metal -framework OpenGL

# GLFW sources for shared library build - macOS specific configuration
GLFW_SRC_DIR = external/glfw/src
GLFW_C_SOURCES = $(GLFW_SRC_DIR)/context.c \
                $(GLFW_SRC_DIR)/init.c \
                $(GLFW_SRC_DIR)/input.c \
                $(GLFW_SRC_DIR)/monitor.c \
                $(GLFW_SRC_DIR)/vulkan.c \
                $(GLFW_SRC_DIR)/window.c \
                $(GLFW_SRC_DIR)/osmesa_context.c \
                $(GLFW_SRC_DIR)/egl_context.c \
                $(GLFW_SRC_DIR)/posix_thread.c \
                $(GLFW_SRC_DIR)/posix_module.c \
                $(GLFW_SRC_DIR)/cocoa_time.c \
                $(GLFW_SRC_DIR)/platform.c

GLFW_M_SOURCES = $(GLFW_SRC_DIR)/cocoa_init.m \
                $(GLFW_SRC_DIR)/cocoa_joystick.m \
                $(GLFW_SRC_DIR)/cocoa_monitor.m \
                $(GLFW_SRC_DIR)/cocoa_window.m \
                $(GLFW_SRC_DIR)/mgl_context.m

# Source edges for the fork static library (not a parallel object tree).
GLFW_STATIC_DEPS = $(GLFW_C_SOURCES) $(GLFW_M_SOURCES) \
                external/glfw/CMakeLists.txt \
                external/build_external.sh

# H1 (docs/GLFW_MGL_INVOCATION_PLAN.md §3.1): GLFW TUs compile against MGL
# headers (external/glfw/src/CMakeLists.txt adds -I MGL/include), so an MGL
# header change must re-enter build_external.sh.  Without this edge the
# archive silently kept stale objects and a deleted MGL declaration reached
# the consumer as a run-time crash instead of a compile error.
GLFW_MGL_HEADERS := $(wildcard MGL/include/*.h)

ifneq ($(SDK_ROOT),)
CFLAGS_GL_CORE += -isysroot $(SDK_ROOT)
CFLAGS_GL_ES += -isysroot $(SDK_ROOT)
# Link against the same SDK the translation units were compiled with.
# Without this the linker falls back to the CommandLineTools default SDK,
# which drifts independently of $(SDK_ROOT): it makes the dylib's minos
# host-dependent, and a CLT SDK newer than the Xcode linker fails outright
# ("ld: library 'System' not found" on a macOS 27 CLT SDK + Xcode 26 ld).
LDFLAGS += -isysroot $(SDK_ROOT)
endif

LIBS += -L/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib
LIBS += -lc++

# --
# no need to tweak after this line, hopefully

default: lib

help:
	@printf '%s\n' \
		'Build targets:' \
		'  make                  Build libmgl.dylib and libglfw.dylib (ES profile is in libmgl).' \
		'  make lib              Same as make / make core.' \
		'  make core             Build Core MGL and GLFW (Minecraft path).' \
		'  make es               Optional: build legacy libmgl_es.dylib (-DMGL_GL_ES default).' \
		'  make bench            Build the MGL benchmark.' \
		'  make test-benchmark   Run the benchmark smoke gate.' \
		'  make test-all         Run the complete non-interactive local test gate.' \
		'  make test-regression  Build and run the headless regression suite.' \
		'  make test-regression-update  Rebuild missing/changed golden TGA images.' \
		'  make gtest            Clone and build the pinned GoogleTest used by AIR unit tests.' \
		'  make test-dirty-hash  Run the minimal dirty-hash batch regression.' \
		'  make test             Run the interactive GLFW test application.' \
		'  make clean            Remove local build outputs.'

# Sources are grouped by physical layer. Profile-specific API TUs stay out of
# the shared lib object list.
mgl_srcs_c := $(filter-out %/gen_gl_exports.c %/gen_gl_es_exports.c %/gl_core.c %/gl_es.c %/gl_ext_direct_state_access.c %/mgl_fake_draw_executor.c, \
	$(wildcard MGL/src/abi/*.c) \
	$(wildcard MGL/src/api/*.c) \
	$(wildcard MGL/src/frontend/*.c) \
	$(wildcard MGL/src/lowering/*.c) \
	$(wildcard MGL/src/backend/*.c) \
	$(wildcard MGL/src/platform/*.c) \
	$(wildcard MGL/src/compiler/*.c) \
	$(wildcard MGL/src/L0_platform/*.c) \
	$(wildcard MGL/src/L1_backend/*.c) \
	$(wildcard MGL/src/L2_encode/*.c) \
	$(wildcard MGL/src/L3_validate/*.c) \
	$(wildcard MGL/src/L4_context/*.c) \
	$(wildcard MGL/src/L5_api/*.c))

# Aux shader assets: the precompiled metallib table embeds all helper
# shaders; the runtime never compiles .metal source.  The table is regenerated
# when a *.metal, the MANIFEST, or the generator changes; the committed
# mgl_aux_assets.* files keep clean clones buildable without the metal tools.
MGL_METAL ?= $(shell xcrun --sdk macosx --find metal 2>/dev/null)
MGL_METALLIB ?= $(shell xcrun --sdk macosx --find metallib 2>/dev/null)
AUX_METAL_SRCS := $(wildcard MGL/aux_shaders/*.metal)
AUX_BUILD_DIR := $(build_dir)/aux
AUX_METALLIBS := $(patsubst MGL/aux_shaders/%.metal,$(AUX_BUILD_DIR)/%.metallib,$(AUX_METAL_SRCS))
AUX_ASSET_STAMP := $(AUX_BUILD_DIR)/aux_assets.stamp

$(AUX_BUILD_DIR)/%.air: MGL/aux_shaders/%.metal MGL/include/mgl_gs_xfb_layout.h
	@mkdir -p $(dir $@)
	@test -n "$(MGL_METAL)" || { echo "ERROR: metal compiler not found (xcrun --find metal); refusing to emit an empty $@"; exit 1; }
	$(MGL_METAL) -c -IMGL/include $< -o $@
	@test -s $@ && test $$(stat -f%z $@) -gt 1024 || { echo "ERROR: $@ is empty or truncated (metal toolchain broken?)"; exit 1; }

$(AUX_BUILD_DIR)/%.metallib: $(AUX_BUILD_DIR)/%.air
	@test -n "$(MGL_METALLIB)" || { echo "ERROR: metallib tool not found (xcrun --find metallib); refusing to emit an empty $@"; exit 1; }
	$(MGL_METALLIB) $< -o $@
	@test -s $@ && test $$(stat -f%z $@) -gt 1024 || { echo "ERROR: $@ is empty or truncated"; exit 1; }

$(AUX_ASSET_STAMP): MGL/aux_shaders/MANIFEST $(AUX_METALLIBS) scripts/gen_aux_assets.py
	@mkdir -p $(dir $@)
	python3 scripts/gen_aux_assets.py MGL/aux_shaders/MANIFEST \
		$(AUX_BUILD_DIR) MGL/include/mgl_aux_assets.h MGL/src/L1_backend/mgl_aux_assets.c
	@touch $@

# The generated table is part of both dylibs; regenerate it before compiling.
$(build_core_dir)/MGL/src/L1_backend/mgl_aux_assets.o: $(AUX_ASSET_STAMP)
$(build_es_dir)/MGL/src/L1_backend/mgl_aux_assets.o: $(AUX_ASSET_STAMP)

mgl_srcs_cpp := \
	$(wildcard MGL/src/abi/*.cpp) \
	$(wildcard MGL/src/api/*.cpp) \
	$(wildcard MGL/src/frontend/*.cpp) \
	$(wildcard MGL/src/lowering/*.cpp) \
	$(wildcard MGL/src/backend/*.cpp) \
	$(wildcard MGL/src/platform/*.cpp) \
	$(wildcard MGL/src/compiler/*.cpp) \
	$(wildcard MGL/src/L0_platform/*.cpp) \
	$(wildcard MGL/src/L1_backend/*.cpp) \
	$(wildcard MGL/src/L2_encode/*.cpp) \
	$(wildcard MGL/src/L3_validate/*.cpp) \
	$(wildcard MGL/src/L4_context/*.cpp) \
	$(wildcard MGL/src/L5_api/*.cpp)

mgl_core_c := MGL/src/api/gen_gl_exports.c MGL/src/L5_api/gl_ext_direct_state_access.c
mgl_es_c := MGL/src/api/gen_gl_es_exports.c

mgl_core_obj := $(mgl_core_c:.c=.o)
mgl_core_obj := $(addprefix $(build_core_dir)/,$(mgl_core_obj))

mgl_es_obj := $(mgl_es_c:.c=.o)
mgl_es_obj := $(addprefix $(build_es_dir)/,$(mgl_es_obj))

# core objs
mgl_core_objs := $(mgl_srcs_c:.c=.o) $(mgl_srcs_cpp:.cpp=.o)
mgl_core_objs := $(addprefix $(build_core_dir)/,$(mgl_core_objs))

# es objs
mgl_es_objs := $(mgl_srcs_c:.c=.o) $(mgl_srcs_cpp:.cpp=.o)
mgl_es_objs := $(addprefix $(build_es_dir)/,$(mgl_es_objs))

# metal-cpp is a header-only external dependency.  Keep it out of the source
# tree's object recipes while making a missing checkout an explicit fetch step;
# this also prevents `make -j` from compiling C++ TUs before the headers arrive.
MGL_METAL_CPP_HEADER := external/metal-cpp/Metal/Metal.hpp
$(MGL_METAL_CPP_HEADER):
	@bash external/clone_external.sh

$(mgl_core_objs) $(mgl_es_objs): $(MGL_METAL_CPP_HEADER)


# Define the directories and repositories
EXT_DIRS = ./external/OpenGL-Registry \
           ./external/ezxml

# Simplified index_of function - find position of directory in EXT_DIRS
define index_of
$(strip $(1))
endef

# Function to get the corresponding repository URL for a directory
# Simplified mapping for common directories
define get_repo_url
$(if $(filter $(1),./external/OpenGL-Registry),https://github.com/KhronosGroup/OpenGL-Registry.git, \
https://github.com/lxfontes/ezxml.git)
endef

# Function to check if a directory exists, and if not, clone it
define check_and_clone
	@echo "Resolving directory $(1)..."; \
	INDEX=$(call index_of,$(1)); \
	REPO=$(call get_repo_url,$(1)); \
	echo "INDEX calculated: $$INDEX"; \
	echo "REPO resolved: $$REPO"; \
	if [ ! -d $(1) ]; then \
		echo "Cloning from $$REPO into $(1)..."; \
		git clone $$REPO $(1) --depth 1; \
	else \
		echo "$(1) already exists, skipping."; \
	fi
endef

# Use the `check_and_clone` function for each directory
$(EXT_DIRS):
	$(call check_and_clone,$@)


deps += $(mgl_core_objs:.o=.d)
deps += $(mgl_es_objs:.o=.d)
deps += $(mgl_core_obj:.o=.d)
deps += $(mgl_es_obj:.o=.d)
deps += $(mgl_core_arc_objs:.o=.d)
deps += $(mgl_es_arc_objs:.o=.d)


mgl_lib := $(build_dir)/libmgl.dylib
mgl_es_lib := $(build_dir)/libmgl_es.dylib

# GLSL C API only (HLSL/MSL/reflect stay out of libmgl).
SPIRV_CROSS_SRCS := \
	$(SPIRV_CROSS_DIR)/spirv_cfg.cpp \
	$(SPIRV_CROSS_DIR)/spirv_cross.cpp \
	$(SPIRV_CROSS_DIR)/spirv_cross_parsed_ir.cpp \
	$(SPIRV_CROSS_DIR)/spirv_parser.cpp \
	$(SPIRV_CROSS_DIR)/spirv_glsl.cpp \
	$(SPIRV_CROSS_DIR)/spirv_cross_c.cpp
spirv_cross_objs := $(patsubst $(SPIRV_CROSS_DIR)/%.cpp,$(build_dir)/spirv-cross/%.o,$(SPIRV_CROSS_SRCS))

$(SPIRV_CROSS_DIR)/spirv_cross_c.h:
	@bash external/clone_external.sh

$(mgl_core_objs) $(mgl_es_objs): $(SPIRV_CROSS_DIR)/spirv_cross_c.h
deps += $(spirv_cross_objs:.o=.d)

# Static pattern rule, deliberately not an implicit one.  These objects also
# appear in recipe-less dependency-only entries (the compile-config stamp
# further down), and GNU make 3.81 -- the /usr/bin/make shipped with macOS --
# does not reliably attach an implicit pattern rule to a target that already
# carries such entries.  On a clean checkout the six objects stayed out of the
# graph: make went straight to the link step and failed with
# "no such file or directory: build/spirv-cross/<name>.o", and only a second
# `make` (after build/ was partly populated) picked them up.  A static pattern
# rule binds the recipe to this exact file list, so the objects are always
# built before they are linked.
$(spirv_cross_objs): $(build_dir)/spirv-cross/%.o: $(SPIRV_CROSS_DIR)/%.cpp $(SPIRV_CROSS_DIR)/spirv_cross_c.h
	@mkdir -p $(dir $@)
	$(CXX) -MMD -std=c++17 -fexceptions \
		-gfull -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-I$(SPIRV_CROSS_DIR) -DSPIRV_CROSS_C_API_GLSL=1 \
		-c $< -o $@

mgl_core_link_objs := $(mgl_core_objs) $(mgl_core_arc_objs) $(mgl_core_obj) $(spirv_cross_objs)
mgl_es_link_objs := $(mgl_es_objs) $(mgl_es_arc_objs) $(mgl_es_obj) $(spirv_cross_objs)

# M1 AIR backend: GLSL -> metallib -> PSO gate (C++20 + LLVM, Metal runtime).
# Define these before the compile/link configuration hashes below so changes
# to C++ and LLVM flags invalidate existing objects and libraries.
BREW_LLVM15 := $(shell brew --prefix llvm@15 2>/dev/null)
LLVM_ROOT ?= $(if $(strip $(BREW_LLVM15)),$(BREW_LLVM15),/opt/homebrew/opt/llvm@15)
LLVM_CXX ?= $(APPLE_CLANG)
LLVM_CXXFLAGS := -std=c++20 -isysroot $(SDK_ROOT) -I$(LLVM_ROOT)/include -IMGL/include \
	-IMGL/src -IMGL/src/compiler -IMGL/src/L0_platform \
	-IMGL/src/L1_backend -IMGL/src/L4_context \
	-IMGL/include/GL \
	-Iexternal/metal-cpp
LLVM_LDFLAGS := -L$(LLVM_ROOT)/lib -lLLVM-15 -lc++
# The *.cpp sources (GLSL->metallib compiler + Metal-cpp renderer/loader) build
# with LLVM headers and metal-cpp (header-only).
# NOTE: keep C++20 — LLVM 15 headers (APFloat.h unique_ptr<APFloat[]>) do not
# survive C++23.  The <stdatomic.h>/<atomic> clash is instead resolved inside
# mgl_types_sync.h / mgl_frame_activity.h (C++ branches use <atomic>).
M1_AIR_CXXFLAGS := -std=c++20 -I$(LLVM_ROOT)/include -IMGL/include \
	-IMGL/src -IMGL/src/compiler -IMGL/src/L0_platform \
	-IMGL/src/L1_backend -IMGL/src/L4_context \
	-IMGL/include/GL \
	-Iexternal/metal-cpp
CXXFLAGS_GL_CORE := $(CXXFLAGS) -DMGL_GL_CORE $(M1_AIR_CXXFLAGS)
CXXFLAGS_GL_ES := $(CXXFLAGS) -DMGL_GL_ES $(M1_AIR_CXXFLAGS)
# Product libs carry the M1 AIR backend, so they depend on the LLVM runtime.
# Pure C++ translation units call objc_msgSend through metal-cpp, so the
# Objective-C runtime must be linked explicitly.
LIBS += $(LLVM_LDFLAGS) -lobjc

CC_ID := $(shell $(CC) --version 2>/dev/null | sed -n '1p')
CXX_ID := $(shell $(CXX) --version 2>/dev/null | sed -n '1p')
APPLE_CLANG_ID := $(shell $(APPLE_CLANG) --version 2>/dev/null | sed -n '1p')

core_compile_key := $(shell printf '%s\n' "$(CC)" "$(CC_ID)" "$(CXX)" "$(CXX_ID)" "$(APPLE_CLANG)" "$(APPLE_CLANG_ID)" "$(SDK_ROOT)" "$(CFLAGS_GL_CORE)" "$(CXXFLAGS_GL_CORE)" | shasum -a 256 | awk '{print $$1}')
es_compile_key := $(shell printf '%s\n' "$(CC)" "$(CC_ID)" "$(CXX)" "$(CXX_ID)" "$(APPLE_CLANG)" "$(APPLE_CLANG_ID)" "$(SDK_ROOT)" "$(CFLAGS_GL_ES)" "$(CXXFLAGS_GL_ES)" | shasum -a 256 | awk '{print $$1}')
core_link_key := $(shell printf '%s\n' "$(CC)" "$(CC_ID)" "$(SDK_ROOT)" "$(LDFLAGS)" "$(LIBS)" | shasum -a 256 | awk '{print $$1}')
es_link_key := $(core_link_key)

core_compile_stamp := $(build_core_dir)/.compile-config-$(core_compile_key)
es_compile_stamp := $(build_es_dir)/.compile-config-$(es_compile_key)
core_link_stamp := $(build_core_dir)/.link-config-$(core_link_key)
es_link_stamp := $(build_es_dir)/.link-config-$(es_link_key)

$(core_compile_stamp):
	@mkdir -p $(dir $@)
	@rm -f $(build_core_dir)/.compile-config-*
	@sleep 1
	@touch $@

$(es_compile_stamp):
	@mkdir -p $(dir $@)
	@rm -f $(build_es_dir)/.compile-config-*
	@sleep 1
	@touch $@

$(core_link_stamp):
	@mkdir -p $(dir $@)
	@rm -f $(build_core_dir)/.link-config-*
	@sleep 1
	@touch $@

$(es_link_stamp):
	@mkdir -p $(dir $@)
	@rm -f $(build_es_dir)/.link-config-*
	@sleep 1
	@touch $@

$(mgl_core_link_objs): $(core_compile_stamp)
$(mgl_es_link_objs): $(es_compile_stamp)

$(mgl_lib): $(mgl_core_link_objs) $(core_link_stamp)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) -dynamiclib -o $@ $(mgl_core_link_objs) $(LIBS)
	# loading dynamic library requires this
	ln -fs $(mgl_lib) .

$(mgl_es_lib): $(mgl_es_link_objs) $(es_link_stamp)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) -dynamiclib -o $@ $(mgl_es_link_objs) $(LIBS)
	# loading dynamic library requires this
	ln -fs $(mgl_es_lib) .


# Configure + build GLFW on demand so a clean clone builds with plain
# `make` (no glslang/SPIRV-* trees involved; see external/build_external.sh).
# Depend on fork sources so edits (e.g. mgl_context.m) invalidate the archive
# and re-enter the cmake incremental build (ARCHITECTURE_AUDIT A07).
external/glfw/build/src/libglfw3.a: $(GLFW_STATIC_DEPS) $(GLFW_MGL_HEADERS)
	@bash external/build_external.sh

# Build GLFW shared library from pre-built static library
$(build_dir)/libglfw.dylib: external/glfw/build/src/libglfw3.a $(mgl_lib)
	@echo "Creating GLFW shared library from static library..."
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) -shared -fPIC -dynamiclib \
		-Wl,-force_load,$(word 1,$^) \
		-L$(build_dir) -lmgl \
		-o $@ \
		$(GLFW_FRAMEWORKS) \
		-install_name @rpath/libglfw.dylib
	@install_name_tool -change $(mgl_lib) @loader_path/libmgl.dylib $@ 2>/dev/null || true
	@install_name_tool -change @rpath/libmgl.dylib @loader_path/libmgl.dylib $@ 2>/dev/null || true
	@echo "✅ GLFW shared library built: $@"
	@echo "This enables compatibility with Minecraft mods and Prism Launcher"

# GLFW must reach MGL only through MGLContextHostOps, never by ObjC message.
check-glfw-selectors: $(build_dir)/libglfw.dylib
	@if nm $< | grep -E 'objc_msgSend\$$(mgl|createMGL|initMGL)'; then \
		echo "FAIL: libglfw.dylib sends MGL selectors"; exit 1; fi
	@echo "check-glfw-selectors: OK"


# specific rules

# Toolchain floor: the injected aux metallibs need the Metal 4 frontend that
# ships with Xcode 26 / macOS 26 SDKs.  Checked on every `core` / `es` build so
# an unsupported toolchain fails here with an actionable message instead of
# deep inside a parallel build (e.g. "lambda expressions are not supported in
# Metal" from MGL/aux_shaders/gs_xfb_scatter.metal).
verify-toolchain:
	@test "$(HOST_ARCH)" = "arm64" || { echo "ERROR: MGL v2 requires Apple Silicon (arm64), got '$(HOST_ARCH)'."; exit 1; }
	@printf 'xcode:    '; xcodebuild -version 2>/dev/null | tr '\n' ' '; echo
	@echo "sdk:      $(SDK_ROOT) ($(MACOS_SDK_VERSION))"
	@echo "c/cxx:    $(CC) / $(CXX)"
	@echo "metal:    $(MGL_METAL)"
	@test -n "$(MACOS_SDK_MAJOR)" || { echo "ERROR: cannot read the macOS SDK version (xcrun --sdk macosx --show-sdk-version); is Xcode installed?"; exit 1; }
	@case "$(MACOS_SDK_MAJOR)" in *[!0-9]*) echo "ERROR: unparseable macOS SDK version '$(MACOS_SDK_VERSION)'."; exit 1;; esac
	@test -n "$(MGL_METAL)" || { echo "ERROR: metal compiler not found (xcrun --sdk macosx --find metal)."; exit 1; }
	@test "$(MACOS_SDK_MAJOR)" -ge "$(MGL_MIN_MACOS_SDK_MAJOR)" || { \
		echo "ERROR: macOS SDK $(MACOS_SDK_VERSION) is older than the required $(MGL_MIN_MACOS_SDK_MAJOR)."; \
		echo "       MGL aux shaders are Metal 4 and need Xcode 26+."; \
		echo "       Fix:    sudo xcode-select -s /Applications/Xcode_26.app"; \
		echo "       Bypass: make MGL_MIN_MACOS_SDK_MAJOR=0 <target>  (unsupported)"; \
		exit 1; }

core: verify-toolchain $(mgl_lib) $(build_dir)/libglfw.dylib

# Optional legacy dylib whose default context is ES. Prefer createGLMContextProfile
# against libmgl; this target remains for out-of-tree consumers that still dlopen
# libmgl_es.dylib.
es: verify-toolchain $(mgl_es_lib)

lib: core

test_exe := $(build_dir)/test_mgl

test: $(test_exe)
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(test_exe)

dbg: $(test_exe)
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) lldb -o run $(test_exe)

$(build_dir)/test_mgl: test_mgl/main.cpp $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CXX) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-I./external/glfw/include \
		-IMGL/include -IMGL/include/GL \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_mgl/main.cpp \
		-L$(build_dir) -lmgl -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@


# generic rules

#
# core build
#
$(build_core_dir)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) -MMD $(CFLAGS_GL_CORE) -c $< -o $@

#-std=gnu17
$(build_core_dir)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -MMD $(CXXFLAGS_GL_CORE) -c $< -o $@



#
# es build
#
$(build_es_dir)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) -MMD $(CFLAGS_GL_ES) -c $< -o $@

#-std=gnu17
$(build_es_dir)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -MMD $(CXXFLAGS_GL_ES) -c $< -o $@


clean:
	rm -rf $(build_dir)
	rm -f libmgl.dylib
	rm -f libmgl_es.dylib
	rm -f libglfw.dylib

install-pkgdeps: download-pkgdeps compile-pkgdeps

download-pkgdeps:
	# llvm@15 is required to link the AIR backend. cmake is required by
	# GLFW and by `make gtest`. glm remains a convenience header for
	# optional host-side tools; bench-system still needs a separately
	# installed Homebrew GLFW.
	brew install llvm@15 cmake glm

compile-pkgdeps:
	@echo "use /external/.sh"

# Benchmark target — builds the comprehensive MGL translation-overhead benchmark.
# Depends on libmgl.dylib and libglfw.dylib being built first (run `make lib`).
BENCHMARK_GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
SYSTEM_GLFW_PREFIX ?= $(if $(wildcard /opt/homebrew/opt/glfw/include/GLFW/glfw3.h),/opt/homebrew/opt/glfw,$(shell brew --prefix glfw 2>/dev/null))

bench: $(build_dir)/libmgl.dylib $(build_dir)/libglfw.dylib
	$(APPLE_CLANG) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		-I./external/glfw/include \
		-IMGL/include -IMGL/include/GL \
		-DMGL_GL_CORE \
		-DMGL_BENCHMARK_GIT_COMMIT=\"$(BENCHMARK_GIT_COMMIT)\" \
		-isysroot $(SDK_ROOT) \
		benchmark/mgl_benchmark.c \
		-L$(build_dir) -lmgl -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $(build_dir)/mgl_benchmark
	@echo "✅ Benchmark built: $(build_dir)/mgl_benchmark"

# Offline Minecraft 1.21.11 frame-shape harness (benchmark/mc_offline_harness.c).
# Replays the vanilla GlCommandEncoder per-draw GL stream (per-draw EBO bind,
# per-draw UBO slice rebind, unconditional sampler rebinds, pass boundaries)
# so MGL's per-draw costs can be A/B-ed without the game.  When linked
# against a libmgl carrying mgl_vm_probe_count it also reports exact
# vm_region probe counts per frame (dlsym, optional).
# knobs: HARNESS_FRAMES/WARMUP/TERRAIN_DRAWS/ENTITY_DRAWS/GUI_DRAWS,
#        HARNESS_STARTUP_QUERIES, HARNESS_SKIP_LOD_PARAMS,
#        HARNESS_SKIP_SAMPLER_BLOCK, HARNESS_NO_PRESENT (frames capped at 300),
#        HARNESS_FINISH (time the GPU drain), HARNESS_CHECK_GL (count GL errors),
#        HARNESS_SUBMIT_ONLY (hidden window, no payload, no blit),
#        HARNESS_VSYNC, HARNESS_WIDTH/HEIGHT, HARNESS_HOLD (keep presenting for
#        N seconds), HARNESS_DUMP (write the frame as a PPM),
#        HARNESS_GPU_TRACE=<path.gputrace> (capture one frame device-wide; needs
#        MTL_CAPTURE_ENABLED=1)
mc-harness: $(build_dir)/libmgl.dylib $(build_dir)/libglfw.dylib
	$(APPLE_CLANG) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		-I./external/glfw/include \
		-IMGL/include -IMGL/include/GL \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		benchmark/mc_offline_harness.c \
		benchmark/mtl_capture.m -fobjc-arc \
		-L$(build_dir) -lmgl -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $(build_dir)/mc_offline_harness
	@echo "✅ Minecraft offline harness built: $(build_dir)/mc_offline_harness"

# System Apple OpenGL benchmark target — compiles the same benchmark source
# with -D__MGL_BENCHMARK_SYSTEM_GL__ and links against the system OpenGL
# framework via a separately installed system GLFW (no MGL dependency).  This
# optional target is outside the normal build and never replaces local GLFW.
bench-system: benchmark/mgl_benchmark.c
	$(APPLE_CLANG) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		-I$(SYSTEM_GLFW_PREFIX)/include \
		-IMGL/include -IMGL/include/GL \
		-D__MGL_BENCHMARK_SYSTEM_GL__ \
		-DMGL_BENCHMARK_GIT_COMMIT=\"$(BENCHMARK_GIT_COMMIT)\" \
		-isysroot $(SDK_ROOT) \
		benchmark/mgl_benchmark.c \
		-L$(SYSTEM_GLFW_PREFIX)/lib -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework OpenGL \
		-Wl,-rpath,$(SYSTEM_GLFW_PREFIX)/lib \
		-o $(build_dir)/mgl_benchmark_system
	@echo "✅ System OpenGL benchmark built: $(build_dir)/mgl_benchmark_system"

# Same harness built against Apple's own OpenGL (4.1 core) and the system GLFW,
# for A/B: pixel output and timings of the identical call stream without MGL.
# Apple's GL stops at 4.1, so the harness's separate-attribute-format VAO path
# degrades to glVertexAttribPointer (see MC_HARNESS_SYSTEM_GL in the source).
mc-harness-system: benchmark/mc_offline_harness.c
	$(APPLE_CLANG) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		-I$(SYSTEM_GLFW_PREFIX)/include \
		-DMC_HARNESS_SYSTEM_GL \
		-isysroot $(SDK_ROOT) \
		benchmark/mc_offline_harness.c \
		-L$(SYSTEM_GLFW_PREFIX)/lib -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework OpenGL \
		-Wl,-rpath,$(SYSTEM_GLFW_PREFIX)/lib \
		-o $(build_dir)/mc_offline_harness_system
	@echo "✅ System-GL harness built: $(build_dir)/mc_offline_harness_system"

# Draw-pipeline regression suite (Stage 0.1 of RENDERER_EVOLUTION_TODO.md).
# Non-interactive, headless, FBO-offscreen. Covers array/element/instanced/
# multidraw/indirect + FBO switch + XFB + conditional render. Produces TGA
# snapshots compared against MGL_Golden_Images/Reg_*.tga.
$(build_dir)/test_regression: test_regression/main.c $(build_dir)/libmgl.dylib $(build_dir)/libglfw.dylib
	$(APPLE_CLANG) -Wall -gfull -O2 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-I./external/glfw/include \
		-IMGL/include -IMGL/include/GL \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_regression/main.c \
		-L$(build_dir) -lmgl -lglfw \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@
	@echo "✅ Regression suite built: $@"

build-test-regression: $(build_dir)/test_regression

# The AIR argument-metadata guard fails closed on its own; the explicit =1
# pins the requirement here so the suite's contract is visible and a future
# default flip cannot silently turn the suite warn-only.
test-regression: build-test-regression
	MGL_AIR_VERIFY_FAIL=1 \
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_regression \
		--golden-dir $(abspath MGL_Golden_Images)

test-regression-update: build-test-regression
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_regression \
		--golden-dir $(abspath MGL_Golden_Images) --update

$(build_dir)/test_air_loader_cache: test_legacy_compat/test_air_loader_cache.mm \
	MGL/src/compiler/mgl_air_loader.h $(build_dir)/libmgl.dylib
	$(APPLE_CLANG) -x objective-c++ -fobjc-arc -Wall -Werror -gfull -O0 \
		-arch $(HOST_ARCH) -isysroot $(SDK_ROOT) -IMGL/src -IMGL/src/compiler -IMGL/include -IMGL/include/GL \
		test_legacy_compat/test_air_loader_cache.mm \
		-L$(build_dir) -lmgl -lc++ -framework Metal -framework Foundation -o $@

test-air-loader-cache: $(build_dir)/test_air_loader_cache
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_air_loader_cache

$(build_dir)/test_dirty_hash: test_dirty_hash/main.c $(build_dir)/libmgl.dylib
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O2 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_dirty_hash/main.c \
		-L$(build_dir) -lmgl \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

test-dirty-hash: $(build_dir)/test_dirty_hash
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_dirty_hash

# M2 snapshot dedup contract: a revisited key must share an earlier equal-key
# batch's snapshot instead of capturing its own, the replay must still be
# correct, and the release path must not double-free.  Run in both memory modes
# (the target runs the default arena path; the non-arena path is where the
# release-side leak lived, so it is exercised separately below).
$(build_dir)/test_state_snapshot_share: test_legacy_compat/test_state_snapshot_share.c $(build_dir)/libmgl.dylib
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_state_snapshot_share.c \
		-L$(build_dir) -lmgl \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

test-state-snapshot-share: $(build_dir)/test_state_snapshot_share
	@echo "--- arena path (MGL_ARENA_SNAPSHOT default ON) ---"
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_state_snapshot_share
	@echo "--- non-arena path (MGL_ARENA_SNAPSHOT=0) ---"
	MGL_ARENA_SNAPSHOT=0 DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_state_snapshot_share

$(build_dir)/test_image_units_16: test_legacy_compat/test_image_units_16.c $(build_dir)/libmgl.dylib
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_image_units_16.c \
		-L$(build_dir) -lmgl \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

test-image-units-16: $(build_dir)/test_image_units_16
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_image_units_16

$(build_dir)/test_arch_correctness: test_legacy_compat/test_arch_correctness.c MGL/src/L2_encode/mgl_fake_draw_executor.c $(build_dir)/libmgl.dylib
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-DMGL_GL_CORE \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_arch_correctness.c \
		MGL/src/L2_encode/mgl_fake_draw_executor.c \
		-L$(build_dir) -lmgl \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

$(build_dir)/test_tess_domain: test_legacy_compat/test_tess_domain.c \
	MGL/src/L3_validate/mgl_tess_factor_normalize.c MGL/src/L3_validate/mgl_tess_domain_gen.c \
	MGL/include/mgl_tess_domain.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_tess_domain.c \
		MGL/src/L3_validate/mgl_tess_factor_normalize.c \
		MGL/src/L3_validate/mgl_tess_domain_gen.c \
		-o $@

test-tess-domain: $(build_dir)/test_tess_domain
	$(build_dir)/test_tess_domain

$(build_dir)/test_xfb_plan: test_legacy_compat/test_xfb_plan.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_xfb_plan.c \
		-o $@

test-xfb-plan: $(build_dir)/test_xfb_plan
	$(build_dir)/test_xfb_plan

$(build_dir)/test_batch_path: test_legacy_compat/test_batch_path.c \
	MGL/src/L2_encode/mgl_batch_path.c MGL/include/mgl_batch_path.h \
	MGL/src/L0_platform/mgl_env_flag.c MGL/include/mgl_env_flag.h \
	MGL/src/L0_platform/mgl_env_flags.c MGL/include/mgl_env_flags.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_path.c \
		MGL/src/L2_encode/mgl_batch_path.c \
		MGL/src/L0_platform/mgl_env_flag.c \
		MGL/src/L0_platform/mgl_env_flags.c \
		-o $@

test-batch-path: $(build_dir)/test_batch_path
	$(build_dir)/test_batch_path

# P0 design freeze: encode-op stream contract and the simple-batch predicate.
$(build_dir)/test_batch_op: test_legacy_compat/test_batch_op.c \
		MGL/include/mgl_batch_op.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_op.c \
		-o $@

test-batch-op: $(build_dir)/test_batch_op
	$(build_dir)/test_batch_op

$(build_dir)/test_batch_simple: test_legacy_compat/test_batch_simple.c \
		MGL/src/L2_encode/mgl_batch_simple.c \
		MGL/src/L3_validate/mgl_draw_mode.c \
		MGL/include/mgl_batch_simple.h MGL/include/mgl_draw_mode.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_simple.c \
		MGL/src/L2_encode/mgl_batch_simple.c \
		MGL/src/L3_validate/mgl_draw_mode.c \
		-o $@

test-batch-simple: $(build_dir)/test_batch_simple
	$(build_dir)/test_batch_simple

# P2 staging: op-stream container + recorders (no encoder required).
$(build_dir)/test_batch_op_record: test_legacy_compat/test_batch_op_record.c \
		MGL/src/L2_encode/mgl_batch_op_record.c \
		MGL/include/mgl_batch_op_record.h MGL/include/mgl_batch_op.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_op_record.c \
		MGL/src/L2_encode/mgl_batch_op_record.c \
		-o $@

test-batch-op-record: $(build_dir)/test_batch_op_record
	$(build_dir)/test_batch_op_record

$(build_dir)/test_batch_hazard: test_legacy_compat/test_batch_hazard.c \
	MGL/src/L2_encode/mgl_batch_hazard.c MGL/include/mgl_batch_hazard.h \
	MGL/src/L0_platform/mgl_env_flags.c MGL/src/L0_platform/mgl_env_flag.c \
	MGL/include/mgl_env_flags.h MGL/include/mgl_env_flag.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_hazard.c \
		MGL/src/L2_encode/mgl_batch_hazard.c \
		MGL/src/L0_platform/mgl_env_flags.c MGL/src/L0_platform/mgl_env_flag.c \
		-o $@

test-batch-hazard: $(build_dir)/test_batch_hazard
	$(build_dir)/test_batch_hazard

$(build_dir)/test_batch_icb: test_legacy_compat/test_batch_icb.c \
	MGL/src/L2_encode/mgl_batch_path.c MGL/include/mgl_batch_path.h \
	MGL/src/L0_platform/mgl_env_flag.c MGL/include/mgl_env_flag.h \
	MGL/src/L0_platform/mgl_env_flags.c MGL/include/mgl_env_flags.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_icb.c \
		MGL/src/L2_encode/mgl_batch_path.c \
		MGL/src/L0_platform/mgl_env_flag.c \
		MGL/src/L0_platform/mgl_env_flags.c \
		-o $@

test-batch-icb: $(build_dir)/test_batch_icb
	$(build_dir)/test_batch_icb

$(build_dir)/test_batch_restore: test_legacy_compat/test_batch_restore.c \
	MGL/src/L2_encode/mgl_batch_restore.c MGL/include/mgl_batch_restore.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_restore.c \
		MGL/src/L2_encode/mgl_batch_restore.c \
		-o $@

test-batch-restore: $(build_dir)/test_batch_restore
	$(build_dir)/test_batch_restore

$(build_dir)/test_batch_issue: test_legacy_compat/test_batch_issue.c \
	MGL/src/L2_encode/mgl_batch_issue.c MGL/include/mgl_batch_issue.h \
	MGL/src/L2_encode/mgl_batch_rt_mark.c MGL/include/mgl_batch_rt_mark.h \
	MGL/src/L2_encode/mgl_batch_restore.c MGL/src/L2_encode/mgl_batch_path.c \
	MGL/src/L0_platform/mgl_env_flag.c MGL/include/mgl_env_flag.h \
	MGL/src/L0_platform/mgl_env_flags.c MGL/include/mgl_env_flags.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_batch_issue.c \
		MGL/src/L2_encode/mgl_batch_issue.c MGL/src/L2_encode/mgl_batch_rt_mark.c \
		MGL/src/L2_encode/mgl_batch_restore.c MGL/src/L2_encode/mgl_batch_path.c \
		MGL/src/L0_platform/mgl_env_flag.c \
		MGL/src/L0_platform/mgl_env_flags.c \
		-o $@

test-batch-issue: $(build_dir)/test_batch_issue
	$(build_dir)/test_batch_issue



$(build_dir)/test_process_gl_state_plan: test_legacy_compat/test_process_gl_state_plan.c \
	MGL/src/L2_encode/mgl_render_pass_plan.c MGL/include/mgl_render_pass_plan.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_process_gl_state_plan.c \
		MGL/src/L2_encode/mgl_render_pass_plan.c \
		-o $@

test-process-gl-state-plan: $(build_dir)/test_process_gl_state_plan
	$(build_dir)/test_process_gl_state_plan

$(build_dir)/test_render_pass_clear_plan: test_legacy_compat/test_render_pass_clear_plan.c \
	MGL/src/L2_encode/mgl_render_pass_plan.c MGL/include/mgl_render_pass_plan.h \
	MGL/include/mgl_render_pass_clear.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_render_pass_clear_plan.c \
		MGL/src/L2_encode/mgl_render_pass_plan.c \
		-o $@

test-render-pass-clear-plan: $(build_dir)/test_render_pass_clear_plan
	$(build_dir)/test_render_pass_clear_plan

$(build_dir)/test_buffer_plan: test_legacy_compat/test_buffer_plan.c \
	MGL/src/L3_validate/mgl_vertex_attrib_plan.c MGL/include/mgl_vertex_attrib_plan.h \
	MGL/include/mgl_vertex_attrib_binding.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_buffer_plan.c \
		MGL/src/L3_validate/mgl_vertex_attrib_plan.c \
		-o $@

test-buffer-plan: $(build_dir)/test_buffer_plan
	$(build_dir)/test_buffer_plan

$(build_dir)/test_reference_query: test_legacy_compat/test_reference_query.c \
	MGL/src/compiler/mgl_frontend_session.c MGL/include/mgl_frontend_session.h \
	MGL/src/L4_context/mgl_legacy_compat.c MGL/include/mgl_legacy_compat.h \
	MGL/src/compiler/mgl_glsl_sema.c MGL/src/compiler/mgl_glsl_cpp.c \
	MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_ir.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_reference_query.c \
		MGL/src/compiler/mgl_frontend_session.c MGL/src/L4_context/mgl_legacy_compat.c \
		MGL/src/compiler/mgl_glsl_sema.c MGL/src/compiler/mgl_glsl_cpp.c \
		MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_ir.c \
		-o $@

test-reference-query: $(build_dir)/test_reference_query
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_reference_query

$(build_dir)/test_clear_stage_compile_state: test_legacy_compat/test_clear_stage_compile_state.c \
		test_legacy_compat/uniform_seed_stubs.c \
	MGL/src/L4_context/mgl_program_reflection.c MGL/include/mgl_program_reflection.h \
	MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_glsl_cpp.c \
	MGL/src/L1_backend/mgl_metal_ref.c MGL/include/mgl_metal_ref.h \
	MGL/src/compiler/mgl_uniform_reflection.c MGL/src/L3_validate/mgl_binding_policy.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_clear_stage_compile_state.c \
		test_legacy_compat/uniform_seed_stubs.c \
		MGL/src/L4_context/mgl_program_reflection.c MGL/src/L1_backend/mgl_metal_ref.c \
		MGL/src/compiler/mgl_uniform_reflection.c MGL/src/L3_validate/mgl_binding_policy.c \
		MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_glsl_cpp.c \
		-framework CoreFoundation -framework Foundation -framework Metal \
		-o $@

test-clear-stage-compile-state: $(build_dir)/test_clear_stage_compile_state
	$(build_dir)/test_clear_stage_compile_state

$(build_dir)/test_per_vertex_signature: test_legacy_compat/test_per_vertex_signature.c \
		test_legacy_compat/uniform_seed_stubs.c \
	MGL/src/L4_context/mgl_program_reflection.c MGL/include/mgl_program_reflection.h \
	MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_glsl_cpp.c \
	MGL/src/L1_backend/mgl_metal_ref.c MGL/include/mgl_metal_ref.h \
	MGL/src/compiler/mgl_uniform_reflection.c MGL/src/L3_validate/mgl_binding_policy.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_per_vertex_signature.c \
		test_legacy_compat/uniform_seed_stubs.c \
		MGL/src/L4_context/mgl_program_reflection.c MGL/src/L1_backend/mgl_metal_ref.c \
		MGL/src/compiler/mgl_uniform_reflection.c MGL/src/L3_validate/mgl_binding_policy.c \
		MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_glsl_cpp.c \
		-framework CoreFoundation -framework Foundation -framework Metal \
		-o $@

test-per-vertex-signature: $(build_dir)/test_per_vertex_signature
	$(build_dir)/test_per_vertex_signature

$(build_dir)/test_render_pass_load_store_plan: test_legacy_compat/test_render_pass_load_store_plan.c \
	MGL/src/L2_encode/mgl_render_pass_plan.c MGL/include/mgl_render_pass_plan.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_render_pass_load_store_plan.c \
		MGL/src/L2_encode/mgl_render_pass_plan.c \
		-o $@

test-render-pass-load-store: $(build_dir)/test_render_pass_load_store_plan
	$(build_dir)/test_render_pass_load_store_plan

$(build_dir)/test_buffer_slots: test_legacy_compat/test_buffer_slots.c \
	MGL/src/L4_context/mgl_buffer_slots.c MGL/include/mgl_buffer_slots.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -Wno-unused-parameter -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_buffer_slots.c \
		MGL/src/L4_context/mgl_buffer_slots.c \
		MGL/src/L3_validate/mgl_binding_policy.c \
		-o $@

test-buffer-slots: $(build_dir)/test_buffer_slots
	$(build_dir)/test_buffer_slots

$(build_dir)/test_buffer_layout: test_legacy_compat/test_buffer_layout.c \
	MGL/src/compiler/mgl_buffer_layout.c MGL/include/mgl_buffer_layout.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_buffer_layout.c \
		MGL/src/compiler/mgl_buffer_layout.c \
		-o $@

test-buffer-layout: $(build_dir)/test_buffer_layout
	$(build_dir)/test_buffer_layout

$(build_dir)/test_texture_plan: test_legacy_compat/test_texture_plan.c \
	MGL/src/L3_validate/mgl_texture_plan.c MGL/include/mgl_texture_plan.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_texture_plan.c \
		MGL/src/L3_validate/mgl_texture_plan.c \
		-o $@

test-texture-plan: $(build_dir)/test_texture_plan
	$(build_dir)/test_texture_plan

$(build_dir)/test_raster_orientation_plan: test_legacy_compat/test_raster_orientation_plan.c \
	MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/include/mgl_raster_orientation_plan.h \
	MGL/src/L3_validate/mgl_pso_format_class.c MGL/include/mgl_pso_format_class.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_raster_orientation_plan.c \
		MGL/src/L3_validate/mgl_raster_orientation_plan.c \
		MGL/src/L3_validate/mgl_pso_format_class.c \
		-o $@

test-raster-orientation-plan: $(build_dir)/test_raster_orientation_plan
	$(build_dir)/test_raster_orientation_plan

$(build_dir)/test_render_pass_attachment_plan: test_legacy_compat/test_render_pass_attachment_plan.c \
	MGL/src/L2_encode/mgl_render_pass_plan.c MGL/include/mgl_render_pass_plan.h \
	MGL/include/mgl_render_pass_clear.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_render_pass_attachment_plan.c \
		MGL/src/L2_encode/mgl_render_pass_plan.c \
		-o $@

test-render-pass-attachment-plan: $(build_dir)/test_render_pass_attachment_plan
	$(build_dir)/test_render_pass_attachment_plan

$(build_dir)/test_blit_plan: test_legacy_compat/test_blit_plan.c \
	MGL/src/L3_validate/mgl_blit_plan.c MGL/include/mgl_blit_plan.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_blit_plan.c \
		MGL/src/L3_validate/mgl_blit_plan.c \
		-o $@

test-blit-plan: $(build_dir)/test_blit_plan
	$(build_dir)/test_blit_plan

$(build_dir)/test_sampler_plan: test_legacy_compat/test_sampler_plan.c \
	MGL/src/L3_validate/mgl_sampler_plan.c MGL/include/mgl_sampler_plan.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_sampler_plan.c \
		MGL/src/L3_validate/mgl_sampler_plan.c \
		-o $@

test-sampler-plan: $(build_dir)/test_sampler_plan
	$(build_dir)/test_sampler_plan

$(build_dir)/test_sampler_backend_impl.o: MGL/src/L1_backend/mgl_sampler_backend.c \
		MGL/include/mgl_sampler_backend.h MGL/include/mgl_backend_objects.h
	@mkdir -p $(dir $@)
	$(CC) -Wall -Wextra -Werror -g -O0 -std=c11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL -Dcalloc=mglTestCalloc -c $< -o $@

$(build_dir)/test_sampler_backend: test_legacy_compat/test_sampler_backend.c \
		$(build_dir)/test_sampler_backend_impl.o MGL/src/L1_backend/mgl_metal_ref.c
	$(CC) -Wall -Wextra -Werror -g -O0 -std=c11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL test_legacy_compat/test_sampler_backend.c \
		$(build_dir)/test_sampler_backend_impl.o MGL/src/L1_backend/mgl_metal_ref.c \
		-framework CoreFoundation -o $@

test-sampler-backend: $(build_dir)/test_sampler_backend
	$(build_dir)/test_sampler_backend


$(build_dir)/test_binding_stage: test_legacy_compat/test_binding_stage.c \
	MGL/src/L3_validate/mgl_binding_stage.c MGL/include/mgl_binding_stage.h
	@mkdir -p $(dir $@)
	$(CC) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -g -O0 -std=c11 \
		-IMGL/include -IMGL/src \
		test_legacy_compat/test_binding_stage.c \
		MGL/src/L3_validate/mgl_binding_stage.c \
		-o $@

$(build_dir)/test_binding_texture: test_legacy_compat/test_binding_texture.c \
	MGL/src/L3_validate/mgl_binding_texture.c MGL/include/mgl_binding_texture.h \
	MGL/src/L3_validate/mgl_binding_stage.c MGL/include/mgl_binding_stage.h \
	MGL/src/L3_validate/mgl_binding_policy.c MGL/include/mgl_binding_policy.h \
	MGL/src/L0_platform/mgl_byte_hash.c MGL/include/mgl_byte_hash.h
	@mkdir -p $(dir $@)
	$(CC) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -g -O0 -std=c11 \
		-IMGL/include -IMGL/src \
		test_legacy_compat/test_binding_texture.c \
		MGL/src/L3_validate/mgl_binding_texture.c \
		MGL/src/L3_validate/mgl_binding_stage.c \
		MGL/src/L3_validate/mgl_binding_policy.c \
		MGL/src/L0_platform/mgl_byte_hash.c \
		MGL/src/L0_platform/mgl_trace_log.c \
		MGL/src/L0_platform/mgl_env_flag.c \
		-o $@

test-binding-stage: $(build_dir)/test_binding_stage $(build_dir)/test_binding_texture
	$(build_dir)/test_binding_stage
	$(build_dir)/test_binding_texture

$(build_dir)/test_geometry_gather: test_legacy_compat/test_geometry_gather.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_geometry_gather.c \
		-o $@

test-geometry-gather: $(build_dir)/test_geometry_gather
	$(build_dir)/test_geometry_gather

$(build_dir)/test_validate_arrays_early: test_legacy_compat/test_validate_arrays_early.c \
	MGL/src/L3_validate/mgl_draw_validate.c MGL/include/mgl_draw_validate.h
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) \
		-IMGL/include -IMGL/include/GL \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_validate_arrays_early.c \
		MGL/src/L3_validate/mgl_draw_validate.c \
		-o $@

test-validate-arrays-early: $(build_dir)/test_validate_arrays_early
	$(build_dir)/test_validate_arrays_early



$(build_dir)/test_tess_air: test_legacy_compat/test_tess_air.mm $(build_dir)/libmgl.dylib \
	MGL/include/mgl_tess_domain.h MGL/include/mgl_air_tess_abi.h
	$(LLVM_CXX) -x objective-c++ -fobjc-arc $(LLVM_CXXFLAGS) \
		test_legacy_compat/test_tess_air.mm -L$(build_dir) -lmgl -lc++ \
		-framework Foundation -framework Metal -o $@

test-tess-air: $(build_dir)/test_tess_air
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_tess_air

$(build_dir)/test_es_smoke: test_legacy_compat/test_es_smoke.c $(build_dir)/libmgl_es.dylib
	$(APPLE_CLANG) -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS_GL_ES) \
		-isysroot $(SDK_ROOT) \
		test_legacy_compat/test_es_smoke.c \
		-L$(build_dir) -lmgl_es \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

test-es-smoke: $(build_dir)/test_es_smoke
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_es_smoke

verify-gl-api:
	bash scripts/fetch_opengl_registry.sh
	python3 scripts/verify_gl_api.py

# A function name defined in more than one MGL/src file (e.g. a static copy).
check-c-duplicates:
	python3 scripts/check_c_duplicates.py

test-v2-gates:
	python3 scripts/check_v2_arch.py

# Layer boundaries from docs/AUDIT_LAYERING_2026-10-17.md; counts only go down.
check-layering:
	python3 scripts/check_layering.py

# Fixture-based selftests for the architecture checkers themselves.
test-architecture-gates:
	python3 -I test_legacy_compat/test_architecture_gates.py

# Static invariant audit of the C state machine (GLMState + command buffer +
# batch cluster): MGLStateKey determinism, hot-copy region pinning, single
# source for DIRTY_* masks, recorder-only batch_count mutation, dual-proxy
# (active_state) discipline, and snapshot ownership. Exits non-zero only when
# a finding appears that is not in the recorded baseline; see the script
# header and docs/STATE_DATAFLOW_TODO.md.
test-state-invariants:
	python3 scripts/state_machine_invariants.py

$(build_dir)/test_active_state_restore: test_legacy_compat/test_active_state_restore.c \
		MGL/src/L4_context/mgl_renderer_core_state.c \
		MGL/include/mgl_renderer_core_state.h \
		MGL/include/glm_context.h \
		MGL/include/mgl_types_state.h
	@mkdir -p $(dir $@)
	$(CC) -Wall -Wextra -Werror -g -O0 -std=c11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		test_legacy_compat/test_active_state_restore.c \
		MGL/src/L4_context/mgl_renderer_core_state.c -o $@

test-active-state-restore: $(build_dir)/test_active_state_restore
	$(build_dir)/test_active_state_restore

# P1 guard: a per-batch snapshot apply must not roll the replay workspace
# hash tables back to the pre-flush struct (replay-time inserts rehash and
# free that storage).  Also runs a real deferred flush end to end.
$(build_dir)/test_replay_flush_hash: test_legacy_compat/test_replay_flush_hash.c \
		$(build_dir)/libmgl.dylib \
		MGL/include/mgl_batch_public.h MGL/include/hash_table.h
	@mkdir -p $(dir $@)
	$(CC) -Wall -Wextra -Werror -g -O0 -std=c11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL -IMGL/src \
		test_legacy_compat/test_replay_flush_hash.c \
		-L$(build_dir) -lmgl \
		-framework Metal -framework Foundation -framework Cocoa \
		-framework QuartzCore -framework OpenGL -o $@

test-replay-flush-hash: $(build_dir)/test_replay_flush_hash
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_replay_flush_hash

# Behavioural flag registry: table completeness, parse semantics (truthy /
# presence / value) and cache invalidation.
$(build_dir)/test_env_flags: test_legacy_compat/test_env_flags.c \
		MGL/src/L0_platform/mgl_env_flags.c MGL/src/L0_platform/mgl_env_flag.c \
		MGL/include/mgl_env_flags.h MGL/include/mgl_env_flag.h
	@mkdir -p $(dir $@)
	$(CC) -Wall -Wextra -Werror -g -O0 -std=gnu11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL \
		test_legacy_compat/test_env_flags.c \
		MGL/src/L0_platform/mgl_env_flags.c MGL/src/L0_platform/mgl_env_flag.c \
		-o $@

test-env-flags: $(build_dir)/test_env_flags
	$(build_dir)/test_env_flags

# Architecture layer gates (docs/MGL-architecture-design.md §9 Phase 0):
# freeze NEW FE↔Metal / Pass↔Batch / Compiler / Private / DualProxy violations.
test-arch-layer-gates:
	python3 scripts/arch_layer_gates.py

# G4 dataflow coverage gate (STATE_DATAFLOW_TODO §7.2): key field writes,
# memcmp padding, and GLMState uncovered-field baseline.
test-state-dataflow:
	python3 scripts/state_dataflow_coverage.py

test-arch-correctness: $(build_dir)/test_arch_correctness
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_arch_correctness

test-benchmark: bench
	scripts/run_benchmark_smoke.sh --no-build

$(build_dir)/test_legacy_compat: test_legacy_compat/main.c \
	MGL/src/L4_context/mgl_legacy_compat.c MGL/include/mgl_legacy_compat.h
	$(APPLE_CLANG) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -gfull -O0 \
		-IMGL/include -IMGL/include/GL \
		test_legacy_compat/main.c MGL/src/L4_context/mgl_legacy_compat.c \
		-o $@

test-legacy-compat: $(build_dir)/test_legacy_compat
	$(build_dir)/test_legacy_compat

$(build_dir)/test_mglir: test_legacy_compat/test_mglir.c MGL/src/compiler/mgl_ir.c
	$(APPLE_CLANG) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -gfull -O0 \
		-IMGL/include \
		test_legacy_compat/test_mglir.c MGL/src/compiler/mgl_ir.c \
		-o $@

test-mglir: $(build_dir)/test_mglir
	$(build_dir)/test_mglir

$(build_dir)/test_compile_plan: test_legacy_compat/test_compile_plan.c \
		MGL/src/compiler/mgl_compile_plan.c MGL/include/mgl_compile_plan.h
	@mkdir -p $(dir $@)
	$(CC) -Wall -Wextra -Werror -g -O0 -std=c11 -isysroot $(SDK_ROOT) \
		-IMGL/include -IMGL/include/GL \
		test_legacy_compat/test_compile_plan.c MGL/src/compiler/mgl_compile_plan.c \
		-o $@

test-compile-plan: $(build_dir)/test_compile_plan
	$(build_dir)/test_compile_plan

$(build_dir)/test_frontend_blocks: test_legacy_compat/test_frontend_blocks.c \
	MGL/src/frontend/block_pool.c MGL/src/frontend/block_pool.h \
	MGL/src/frontend/fe_state.c MGL/src/frontend/fe_state.h \
	MGL/src/frontend/fe_resources.c MGL/src/frontend/fe_resources.h \
	MGL/src/frontend/uniform_arena.c MGL/src/frontend/uniform_arena.h \
	MGL/src/frontend/fe_validate.c MGL/src/frontend/fe_validate.h \
	MGL/src/abi/mgl_handles.h MGL/src/abi/mgl_state_blocks.h
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/frontend -IMGL/src/abi \
		test_legacy_compat/test_frontend_blocks.c \
		MGL/src/frontend/block_pool.c \
		MGL/src/frontend/fe_state.c \
		MGL/src/frontend/fe_resources.c \
		MGL/src/frontend/uniform_arena.c \
		MGL/src/frontend/fe_validate.c \
		-o $@

test-frontend-blocks: $(build_dir)/test_frontend_blocks
	$(build_dir)/test_frontend_blocks

$(build_dir)/test_lowering: test_legacy_compat/test_lowering.c \
	MGL/src/frontend/block_pool.c MGL/src/frontend/block_pool.h \
	MGL/src/frontend/fe_state.c MGL/src/frontend/fe_state.h \
	MGL/src/frontend/fe_resources.c MGL/src/frontend/fe_resources.h \
	MGL/src/frontend/recorder.c MGL/src/frontend/recorder.h \
	MGL/src/lowering/lower_pso_key.c MGL/src/lowering/lower_pso_key.h \
	MGL/src/lowering/lower_packet.c MGL/src/lowering/lower_packet.h \
	MGL/src/abi/mgl_handles.h MGL/src/abi/mgl_state_blocks.h MGL/src/abi/mgl_packet.h
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/frontend -IMGL/src/lowering -IMGL/src/abi \
		test_legacy_compat/test_lowering.c \
		MGL/src/frontend/block_pool.c \
		MGL/src/frontend/fe_state.c \
		MGL/src/frontend/fe_resources.c \
		MGL/src/frontend/recorder.c \
		MGL/src/lowering/lower_pso_key.c \
		MGL/src/lowering/lower_packet.c \
		-o $@

test-lowering: $(build_dir)/test_lowering
	$(build_dir)/test_lowering

$(build_dir)/test_hazard_res_table.o: MGL/src/backend/resource_table.cpp MGL/src/backend/resource_table.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/abi -c $< -o $@

$(build_dir)/test_hazard_tracker.o: MGL/src/backend/hazard_tracker.cpp MGL/src/backend/hazard_tracker.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/lowering -IMGL/src/abi -c $< -o $@

$(build_dir)/test_hazard_shadow.o: MGL/src/backend/encoder_shadow.cpp MGL/src/backend/encoder_shadow.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-DMGL_ENCODER_SHADOW_DRY_RUN -IMGL/src/backend -c $< -o $@

$(build_dir)/test_hazard: test_legacy_compat/test_hazard.c \
	$(build_dir)/test_hazard_res_table.o \
	$(build_dir)/test_hazard_tracker.o \
	$(build_dir)/test_hazard_shadow.o
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/lowering -IMGL/src/abi \
		test_legacy_compat/test_hazard.c \
		$(build_dir)/test_hazard_res_table.o \
		$(build_dir)/test_hazard_tracker.o \
		$(build_dir)/test_hazard_shadow.o \
		-lc++ -o $@

test-hazard: $(build_dir)/test_hazard
	$(build_dir)/test_hazard

$(build_dir)/test_v2_mempool.o: MGL/src/backend/memory_pool.cpp MGL/src/backend/memory_pool.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-DMGL_MEMORY_POOL_DRY_RUN -IMGL/src/backend -IMGL/src/abi -c $< -o $@

$(build_dir)/test_v2_retire.o: MGL/src/backend/retire_queue.cpp MGL/src/backend/retire_queue.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/abi -c $< -o $@

$(build_dir)/test_v2_executor.o: MGL/src/backend/executor.cpp MGL/src/backend/executor.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/lowering -IMGL/src/abi -c $< -o $@

$(build_dir)/test_v2_pipeline: test_legacy_compat/test_v2_pipeline.c \
	MGL/src/frontend/block_pool.c MGL/src/frontend/fe_state.c \
	MGL/src/frontend/fe_resources.c MGL/src/frontend/recorder.c \
	MGL/src/lowering/lower_pso_key.c MGL/src/lowering/lower_packet.c \
	$(build_dir)/test_hazard_res_table.o \
	$(build_dir)/test_hazard_tracker.o \
	$(build_dir)/test_hazard_shadow.o \
	$(build_dir)/test_v2_mempool.o \
	$(build_dir)/test_v2_retire.o \
	$(build_dir)/test_v2_executor.o
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/frontend -IMGL/src/lowering -IMGL/src/backend -IMGL/src/abi \
		test_legacy_compat/test_v2_pipeline.c \
		MGL/src/frontend/block_pool.c \
		MGL/src/frontend/fe_state.c \
		MGL/src/frontend/fe_resources.c \
		MGL/src/frontend/recorder.c \
		MGL/src/lowering/lower_pso_key.c \
		MGL/src/lowering/lower_packet.c \
		$(build_dir)/test_hazard_res_table.o \
		$(build_dir)/test_hazard_tracker.o \
		$(build_dir)/test_hazard_shadow.o \
		$(build_dir)/test_v2_mempool.o \
		$(build_dir)/test_v2_retire.o \
		$(build_dir)/test_v2_executor.o \
		-lc++ -o $@

test-v2-pipeline: $(build_dir)/test_v2_pipeline
	$(build_dir)/test_v2_pipeline

$(build_dir)/test_v2_encode_thread.o: MGL/src/backend/encode_thread.cpp MGL/src/backend/encode_thread.h MGL/src/backend/spsc_ring.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/backend -IMGL/src/lowering -IMGL/src/abi -c $< -o $@

$(build_dir)/test_encode_thread: test_legacy_compat/test_encode_thread.c \
	MGL/src/frontend/block_pool.c MGL/src/frontend/fe_state.c \
	MGL/src/lowering/lower_pso_key.c MGL/src/lowering/lower_packet.c \
	$(build_dir)/test_hazard_res_table.o \
	$(build_dir)/test_hazard_tracker.o \
	$(build_dir)/test_hazard_shadow.o \
	$(build_dir)/test_v2_mempool.o \
	$(build_dir)/test_v2_retire.o \
	$(build_dir)/test_v2_executor.o \
	$(build_dir)/test_v2_encode_thread.o
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/frontend -IMGL/src/lowering -IMGL/src/backend -IMGL/src/abi \
		test_legacy_compat/test_encode_thread.c \
		MGL/src/frontend/block_pool.c \
		MGL/src/frontend/fe_state.c \
		MGL/src/lowering/lower_pso_key.c \
		MGL/src/lowering/lower_packet.c \
		$(build_dir)/test_hazard_res_table.o \
		$(build_dir)/test_hazard_tracker.o \
		$(build_dir)/test_hazard_shadow.o \
		$(build_dir)/test_v2_mempool.o \
		$(build_dir)/test_v2_retire.o \
		$(build_dir)/test_v2_executor.o \
		$(build_dir)/test_v2_encode_thread.o \
		-lc++ -lpthread -o $@

test-encode-thread: $(build_dir)/test_encode_thread
	$(build_dir)/test_encode_thread

$(build_dir)/test_compile_service.o: MGL/src/compiler/compile_service.cpp MGL/src/compiler/compile_service.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/compiler -c $< -o $@

$(build_dir)/test_mesh_gs_and_compiler: test_legacy_compat/test_mesh_gs_and_compiler.c \
	MGL/src/lowering/lower_mesh_gs.c MGL/src/lowering/lower_mesh_gs.h \
	MGL/src/abi/mgl_air_mesh_gs_abi.h \
	$(build_dir)/test_compile_service.o
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/lowering -IMGL/src/compiler -IMGL/src/abi \
		test_legacy_compat/test_mesh_gs_and_compiler.c \
		MGL/src/lowering/lower_mesh_gs.c \
		$(build_dir)/test_compile_service.o \
		-lc++ -lpthread -o $@

test-mesh-gs-compiler: $(build_dir)/test_mesh_gs_and_compiler
	$(build_dir)/test_mesh_gs_and_compiler

$(build_dir)/test_v2_runtime.o: MGL/src/backend/v2_runtime.cpp MGL/src/backend/v2_runtime.h
	@mkdir -p $(build_dir)
	$(CXX) -std=c++20 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-DMGL_V2_RUNTIME_DRY_RUN -IMGL/src/backend -IMGL/src/lowering -IMGL/src/compiler -IMGL/src/abi -c $< -o $@

$(build_dir)/test_v2_runtime: test_legacy_compat/test_v2_runtime.c \
	MGL/src/frontend/block_pool.c MGL/src/frontend/fe_state.c \
	MGL/src/lowering/lower_pso_key.c MGL/src/lowering/lower_packet.c \
	$(build_dir)/test_hazard_res_table.o \
	$(build_dir)/test_hazard_tracker.o \
	$(build_dir)/test_hazard_shadow.o \
	$(build_dir)/test_v2_mempool.o \
	$(build_dir)/test_v2_retire.o \
	$(build_dir)/test_v2_executor.o \
	$(build_dir)/test_v2_encode_thread.o \
	$(build_dir)/test_compile_service.o \
	$(build_dir)/test_v2_runtime.o
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/frontend -IMGL/src/lowering -IMGL/src/backend -IMGL/src/compiler -IMGL/src/abi \
		test_legacy_compat/test_v2_runtime.c \
		MGL/src/frontend/block_pool.c \
		MGL/src/frontend/fe_state.c \
		MGL/src/lowering/lower_pso_key.c \
		MGL/src/lowering/lower_packet.c \
		$(build_dir)/test_hazard_res_table.o \
		$(build_dir)/test_hazard_tracker.o \
		$(build_dir)/test_hazard_shadow.o \
		$(build_dir)/test_v2_mempool.o \
		$(build_dir)/test_v2_retire.o \
		$(build_dir)/test_v2_executor.o \
		$(build_dir)/test_v2_encode_thread.o \
		$(build_dir)/test_compile_service.o \
		$(build_dir)/test_v2_runtime.o \
		-lc++ -lpthread -o $@

test-v2-runtime: $(build_dir)/test_v2_runtime
	$(build_dir)/test_v2_runtime

$(build_dir)/test_api_gen: test_legacy_compat/test_api_gen.c \
	MGL/src/api/mgl_api_lookup.c MGL/src/api/mgl_api_lookup.h \
	MGL/src/api/mgl_api_table_gen.h
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/api \
		test_legacy_compat/test_api_gen.c \
		MGL/src/api/mgl_api_lookup.c \
		-o $@

test-api-gen: $(build_dir)/test_api_gen
	python3 scripts/gen_gl_api_v2.py --check
	$(build_dir)/test_api_gen

$(build_dir)/test_v2_live_smoke: test_legacy_compat/test_v2_live_smoke.c $(build_dir)/libmgl.dylib
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -std=c11 -Wall -Wextra -Werror -gfull -O0 -arch $(HOST_ARCH) \
		$(CFLAGS) -DMGL_GL_CORE -isysroot $(SDK_ROOT) \
		test_legacy_compat/test_v2_live_smoke.c \
		-L$(build_dir) -lmgl \
		-framework Cocoa -framework CoreFoundation -framework CoreGraphics \
		-framework IOKit -framework Foundation -framework QuartzCore \
		-framework Metal -framework OpenGL \
		-o $@

test-v2-live-smoke: $(build_dir)/test_v2_live_smoke
	DYLD_LIBRARY_PATH=$(abspath $(build_dir)) $(build_dir)/test_v2_live_smoke

$(build_dir)/test_lowering_p4: test_legacy_compat/test_lowering_p4.c \
	MGL/src/lowering/lower_tess.c MGL/src/lowering/lower_tess.h \
	MGL/src/lowering/lower_quads.c MGL/src/lowering/lower_quads.h \
	MGL/src/lowering/lower_msaa.c MGL/src/lowering/lower_msaa.h \
	MGL/src/lowering/lower_query_xfb.c MGL/src/lowering/lower_query_xfb.h \
	MGL/src/abi/mgl_handles.h MGL/src/abi/mgl_packet.h MGL/src/abi/mgl_state_blocks.h
	@mkdir -p $(build_dir)
	$(CC) -std=c11 -Wall -Wextra -Werror -g -O2 -arch $(HOST_ARCH) -isysroot $(SDK_ROOT) \
		-IMGL/src/lowering -IMGL/src/abi \
		test_legacy_compat/test_lowering_p4.c \
		MGL/src/lowering/lower_tess.c \
		MGL/src/lowering/lower_quads.c \
		MGL/src/lowering/lower_msaa.c \
		MGL/src/lowering/lower_query_xfb.c \
		-o $@

test-lowering-p4: $(build_dir)/test_lowering_p4
	$(build_dir)/test_lowering_p4

test-v2-all:
	$(MAKE) test-v2-gates
	$(MAKE) build_dir=$(build_dir) test-frontend-blocks
	$(MAKE) build_dir=$(build_dir) test-lowering
	$(MAKE) build_dir=$(build_dir) test-lowering-p4
	$(MAKE) build_dir=$(build_dir) test-hazard
	$(MAKE) build_dir=$(build_dir) test-v2-pipeline
	$(MAKE) build_dir=$(build_dir) test-encode-thread
	$(MAKE) build_dir=$(build_dir) test-mesh-gs-compiler
	$(MAKE) build_dir=$(build_dir) test-v2-runtime
	$(MAKE) build_dir=$(build_dir) test-api-gen
	$(MAKE) build_dir=$(build_dir) test-air-mesh-gs

# Non-Metal C1b type golden: carrier / mangle / typeFromIR (LLVM only).
$(build_dir)/test_mgl_air_type: test_legacy_compat/test_mgl_air_type.cpp \
	MGL/src/compiler/mgl_air_type.cpp MGL/include/mgl_air_type.h \
	MGL/include/mgl_air_codegen.h MGL/include/mgl_air_control_flow.h \
	MGL/include/mgl_air_resource_binding.h MGL/src/compiler/mgl_ir.c
	@mkdir -p $(build_dir)
	# clang rejects -std=c++* for C inputs, so compile mgl_ir.c separately.
	$(CC) -isysroot $(SDK_ROOT) -IMGL/include -IMGL/src -c MGL/src/compiler/mgl_ir.c \
		-o $(build_dir)/test_mgl_air_type_ir.o
	$(LLVM_CXX) -x c++ $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		test_legacy_compat/test_mgl_air_type.cpp \
		MGL/src/compiler/mgl_air_type.cpp -x none \
		$(build_dir)/test_mgl_air_type_ir.o \
		-o $@

test-mgl-air-type: $(build_dir)/test_mgl_air_type
	$(build_dir)/test_mgl_air_type

$(build_dir)/test_mgl_air_expr_support: test_legacy_compat/test_mgl_air_expr_support.cpp \
	MGL/src/compiler/mgl_air_expr_support.cpp MGL/include/mgl_air_expr_support.h \
	MGL/src/compiler/mgl_air_type.cpp MGL/include/mgl_air_type.h \
	MGL/include/mgl_air_codegen.h MGL/include/mgl_air_control_flow.h \
	MGL/include/mgl_air_resource_binding.h MGL/src/compiler/mgl_ir.c
	@mkdir -p $(build_dir)
	$(CC) -isysroot $(SDK_ROOT) -IMGL/include -IMGL/src -c MGL/src/compiler/mgl_ir.c \
		-o $(build_dir)/test_mgl_air_expr_support_ir.o
	$(LLVM_CXX) -x c++ $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		test_legacy_compat/test_mgl_air_expr_support.cpp \
		MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp \
		-x none $(build_dir)/test_mgl_air_expr_support_ir.o -o $@

test-air-expr-support: $(build_dir)/test_mgl_air_expr_support
	$(build_dir)/test_mgl_air_expr_support

# Non-Metal AirTarget golden: the module metadata (!air.version,
# !air.language_version, triple) and the MTLB container bytes (file header,
# VERS tag) must describe the same target.  LLVM only.
$(build_dir)/test_air_target: test_legacy_compat/test_air_target.cpp \
	MGL/src/compiler/mgl_air_target.cpp MGL/src/compiler/mgl_air_target.h \
	MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_metallib_writer.h
	@mkdir -p $(build_dir)
	$(LLVM_CXX) -x c++ $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		test_legacy_compat/test_air_target.cpp \
		MGL/src/compiler/mgl_air_target.cpp MGL/src/compiler/mgl_metallib_writer.cpp \
		-o $@

test-air-target: $(build_dir)/test_air_target
	$(build_dir)/test_air_target

$(build_dir)/test_mgllex: test_legacy_compat/test_mgllex.c MGL/src/compiler/mgl_glsl_lexer.c
	$(APPLE_CLANG) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -gfull -O0 \
		-IMGL/include \
		test_legacy_compat/test_mgllex.c MGL/src/compiler/mgl_glsl_lexer.c \
		-o $@

test-mgllex: $(build_dir)/test_mgllex
	$(build_dir)/test_mgllex

$(build_dir)/test_mglparse: test_legacy_compat/test_mglparse.c MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c
	$(APPLE_CLANG) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -gfull -O0 \
		-IMGL/include \
		test_legacy_compat/test_mglparse.c MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c \
		-o $@

test-mglparse: $(build_dir)/test_mglparse
	$(build_dir)/test_mglparse

$(build_dir)/test_mglsema: test_legacy_compat/test_mglsema.c MGL/src/compiler/mgl_glsl_sema.c MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_ir.c
	$(APPLE_CLANG) -isysroot $(SDK_ROOT) -Wall -Wextra -Werror -gfull -O0 \
		-IMGL/include -IMGL/include/GL \
		test_legacy_compat/test_mglsema.c MGL/src/compiler/mgl_glsl_sema.c MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_ir.c \
		-o $@

test-mglsema: $(build_dir)/test_mglsema
	$(build_dir)/test_mglsema

$(build_dir)/test_mglair: test_legacy_compat/test_mglair.mm \
	MGL/include/mgl_air_codegen.h MGL/include/mgl_air_control_flow.h MGL/include/mgl_air_resource_binding.h MGL/include/mgl_air_expr_support.h \
	MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
	MGL/src/L4_context/mgl_legacy_compat.c MGL/include/mgl_legacy_compat.h \
	MGL/src/compiler/mgl_frontend_session.c MGL/include/mgl_frontend_session.h \
	MGL/src/compiler/mgl_air_reflect.c MGL/src/compiler/mgl_buffer_layout.c MGL/src/compiler/mgl_glsl_sema.c \
	MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c \
	MGL/src/compiler/mgl_ir.c MGL/src/L0_platform/mgl_env_flag.c \
	$(build_dir)/mcrepro_L0_platform/mgl_env_flags.o
	$(LLVM_CXX) -x objective-c++ -fobjc-arc -gfull -O0 $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		-framework Cocoa -framework Foundation -framework Metal \
		test_legacy_compat/test_mglair.mm \
		MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
		MGL/src/L4_context/mgl_legacy_compat.c \
		MGL/src/compiler/mgl_frontend_session.c \
		MGL/src/compiler/mgl_air_reflect.c MGL/src/compiler/mgl_buffer_layout.c MGL/src/compiler/mgl_glsl_sema.c \
		MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c \
		MGL/src/compiler/mgl_ir.c MGL/src/L0_platform/mgl_env_flag.c \
		-x none $(build_dir)/mcrepro_L0_platform/mgl_env_flags.o \
		-o $@

test-mglair: $(build_dir)/test_mglair
	$(build_dir)/test_mglair

# MC-style shader repro: anonymous std140 UBO blocks + samplers through the
# AIR backend.  C sources build as C (they are not valid C++).
MCREPRO_CSRC := MGL/src/compiler/mgl_air_reflect.c MGL/src/compiler/mgl_buffer_layout.c MGL/src/compiler/mgl_glsl_sema.c \
	MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c MGL/src/compiler/mgl_ir.c \
	MGL/src/L4_context/mgl_legacy_compat.c MGL/src/compiler/mgl_frontend_session.c MGL/src/L0_platform/mgl_env_flag.c \
	MGL/src/L0_platform/mgl_env_flags.c
MCREPRO_COBJ := $(patsubst MGL/src/%.c,$(build_dir)/mcrepro_%.o,$(MCREPRO_CSRC))
deps += $(MCREPRO_COBJ:.o=.d)

$(build_dir)/mcrepro_%.o: MGL/src/%.c
	@mkdir -p $(dir $@)
	$(LLVM_CXX) -x c -std=c11 -g -O0 -MMD -isysroot $(SDK_ROOT) -IMGL/include \
		-IMGL/include/GL -IMGL/src -c $< -o $@

$(build_dir)/test_mcrepro: test_legacy_compat/test_mcrepro.mm \
	MGL/include/mgl_air_codegen.h MGL/include/mgl_air_control_flow.h MGL/include/mgl_air_resource_binding.h MGL/include/mgl_air_expr_support.h \
	MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
	$(MCREPRO_COBJ)
	$(LLVM_CXX) -x objective-c++ -fobjc-arc -g -O0 $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		-framework Foundation \
		test_legacy_compat/test_mcrepro.mm \
		MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
		-x none $(MCREPRO_COBJ) \
		-o $@

test-mcrepro: $(build_dir)/test_mcrepro
	$(build_dir)/test_mcrepro

$(build_dir)/test_air_mesh_gs: test_legacy_compat/test_air_mesh_gs.cpp \
	MGL/src/abi/mgl_air_mesh_gs_abi.h \
	MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
	$(MCREPRO_COBJ)
	@mkdir -p $(dir $@)
	$(LLVM_CXX) -x c++ -g -O0 $(LLVM_CXXFLAGS) -IMGL/src/abi $(LLVM_LDFLAGS) \
		test_legacy_compat/test_air_mesh_gs.cpp \
		MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
		-x none $(MCREPRO_COBJ) \
		-o $@

test-air-mesh-gs: $(build_dir)/test_air_mesh_gs
	$(build_dir)/test_air_mesh_gs

# The binding/trace diagnostics TUs are compiled by the library's C rule and
# linked into the smoke target with -x none (they used to be Objective-C, which
# the smoke gate compiled itself; ObjC-zeroing moved them to C). pixel_utils.c
# goes the same way because it does not compile as Objective-C++.
METALCPP_C_SRC := MGL/src/L3_validate/mgl_binding_texture_log.c MGL/src/L0_platform/mgl_trace_log.c \
                  MGL/src/L4_context/pixel_utils.c MGL/src/L0_platform/mgl_env_flag.c \
                  MGL/src/L0_platform/mgl_env_flags.c \
                  MGL/src/L4_context/mgl_context_renderer_backend.c \
                  MGL/src/L3_validate/mgl_pixel_tables.c MGL/src/L3_validate/mgl_sampler_plan.c \
                  MGL/src/L3_validate/mgl_draw_mode.c MGL/src/L3_validate/mgl_vertex_tables.c \
                  MGL/src/L0_platform/mgl_byte_hash.c
# The platform shell is C++ (log 210): it cannot go through the smoke gate's
# -x objective-c++ -fobjc-arc invocation any more, so it is compiled to its own
# objects first and linked with -x none like the other C sources.
METALCPP_PLATFORM_SHELL_SRC := MGL/src/L0_platform/mgl_platform_shell.cpp \
                               MGL/src/L0_platform/mgl_objc_exception_bridge.cpp
METALCPP_PLATFORM_SHELL_OBJ := \
	$(build_dir)/metalcpp_platform_shell.o \
	$(build_dir)/metalcpp_objc_exception_bridge.o
METALCPP_C_OBJ := $(patsubst MGL/src/%.c,$(build_dir)/metalcpp_%.o,$(METALCPP_C_SRC))

$(build_dir)/metalcpp_%.o: MGL/src/%.c
	@mkdir -p $(dir $@)
	$(APPLE_CLANG) -MMD $(CFLAGS_GL_CORE) -c $< -o $@

$(build_dir)/metalcpp_platform_shell.o: MGL/src/L0_platform/mgl_platform_shell.cpp
	@mkdir -p $(dir $@)
	$(LLVM_CXX) -x c++ -g -O0 $(LLVM_CXXFLAGS) -DMGL_PLATFORM_SHELL_SMOKE -c $< -o $@

$(build_dir)/metalcpp_objc_exception_bridge.o: MGL/src/L0_platform/mgl_objc_exception_bridge.cpp
	@mkdir -p $(dir $@)
	$(LLVM_CXX) -x c++ -g -O0 $(LLVM_CXXFLAGS) -DMGL_PLATFORM_SHELL_SMOKE -c $< -o $@

$(build_dir)/metalcpp_%.o: MGL/src/%.cpp
	@mkdir -p $(dir $@)
	$(LLVM_CXX) -x c++ -g -O0 $(LLVM_CXXFLAGS) -DMGL_PLATFORM_SHELL_SMOKE -c $< -o $@

# Metal-cpp initialization smoke gate. Device bridging and repeated
# initialization/shutdown must remain stable.
METALCPP_RENDER_SRC := MGL/src/L1_backend/mgl_render.cpp $(wildcard MGL/src/L1_backend/mgl_render_*.cpp) MGL/src/backend/timeline.cpp MGL/src/backend/retire_queue.cpp

$(build_dir)/test_metalcpp_smoke: test_legacy_compat/test_metalcpp_smoke.mm \
	$(METALCPP_RENDER_SRC) MGL/include/mgl_render.h \
	$(wildcard MGL/include/*.h) \
	MGL/src/L3_validate/mgl_rgba8_expand.c MGL/include/mgl_rgba8_expand.h \
	MGL/src/L3_validate/mgl_readback_policy.c MGL/include/mgl_readback_policy.h MGL/src/L3_validate/mgl_raster_orientation_plan.c \
	MGL/src/L3_validate/mgl_binding_policy.c MGL/include/mgl_binding_policy.h \
	MGL/src/L3_validate/mgl_binding_stage.c MGL/include/mgl_binding_stage.h \
	MGL/src/L3_validate/mgl_binding_texture.c MGL/include/mgl_binding_texture.h \
	MGL/src/compiler/mgl_program_resource.c MGL/include/mgl_program_resource.h \
	MGL/include/mgl_trace_log.h \
	MGL/src/L3_validate/mgl_pso_format_class.c MGL/include/mgl_pso_format_class.h \
	MGL/src/L3_validate/mgl_tess_factor_normalize.c MGL/src/L3_validate/mgl_tess_domain_gen.c \
	MGL/include/mgl_tess_domain.h \
	MGL/src/L1_backend/mgl_renderer_backend.cpp MGL/src/mgl_renderer_backend.h \
	MGL/src/L1_backend/mgl_render_internal.h MGL/src/mgl_render_pixel.h \
	MGL/src/compiler/mgl_air_loader.h MGL/src/mgl_metal.h \
	MGL/include/mgl_backend_handles.h \
	$(METALCPP_PLATFORM_SHELL_OBJ) $(METALCPP_PLATFORM_SHELL_SRC) \
	MGL/include/mgl_platform_shell_result.h \
	MGL/src/L0_platform/mgl_objc_bridge.h \
	MGL/include/MGLPlatformRendererShell.h \
	MGL/src/L1_backend/mgl_aux_assets.c \
	MGL/src/L4_context/mgl_buffer_slots.c \
	MGL/src/L2_encode/mgl_sync.c \
	MGL/src/L3_validate/mgl_texture_plan.c MGL/include/mgl_texture_plan.h \
	MGL/src/L3_validate/mgl_pixel_tables.c MGL/include/mgl_pixel_format.h \
	MGL/src/L4_context/mgl_buffer_transient.c \
	$(METALCPP_C_OBJ)
	$(LLVM_CXX) -x objective-c++ -fobjc-arc -g -O0 $(LLVM_CXXFLAGS) $(LLVM_LDFLAGS) \
		-DMGL_PLATFORM_SHELL_SMOKE \
		-framework Cocoa -framework Foundation -framework QuartzCore -framework Metal \
		test_legacy_compat/test_metalcpp_smoke.mm \
		$(METALCPP_RENDER_SRC) \
		MGL/src/L3_validate/mgl_rgba8_expand.c \
		MGL/src/L3_validate/mgl_readback_policy.c MGL/src/L3_validate/mgl_raster_orientation_plan.c \
		MGL/src/L3_validate/mgl_texture_plan.c \
		MGL/src/L3_validate/mgl_binding_policy.c \
		MGL/src/L4_context/mgl_buffer_transient.c \
		MGL/src/L3_validate/mgl_binding_stage.c \
		MGL/src/L3_validate/mgl_binding_texture.c \
		MGL/src/compiler/mgl_program_resource.c \
		MGL/src/L3_validate/mgl_pso_format_class.c \
		MGL/src/L3_validate/mgl_tess_factor_normalize.c \
		MGL/src/L3_validate/mgl_tess_domain_gen.c \
		MGL/src/L1_backend/mgl_renderer_backend.cpp \
		MGL/src/L1_backend/mgl_aux_assets.c \
		MGL/src/L4_context/mgl_buffer_slots.c \
		MGL/src/L2_encode/mgl_sync.c \
		-x none $(METALCPP_C_OBJ) $(METALCPP_PLATFORM_SHELL_OBJ) \
		-o $@

test-metalcpp: $(build_dir)/test_metalcpp_smoke
	$(build_dir)/test_metalcpp_smoke

# AIR backend unit tests with GoogleTest (pure compile-time, no GPU).
GTEST_TAG ?= v1.18.0
GTEST_ROOT ?= $(HOME)/googletest
GTEST_CXXFLAGS := -I$(GTEST_ROOT)/googletest/include -I$(GTEST_ROOT)/googlemock/include \
	-IMGL/include/GL
GTEST_LIBS := $(GTEST_ROOT)/build-mgl/lib/libgtest.a \
	$(GTEST_ROOT)/build-mgl/lib/libgtest_main.a
GTEST_STAMP := $(GTEST_ROOT)/build-mgl/.mgl-built

gtest: $(GTEST_STAMP)

$(GTEST_STAMP):
	@if [ ! -f "$(GTEST_ROOT)/CMakeLists.txt" ]; then \
		rm -rf "$(GTEST_ROOT)"; \
		git clone --depth 1 --branch $(GTEST_TAG) \
			https://github.com/google/googletest.git "$(GTEST_ROOT)"; \
	fi
	cmake -S "$(GTEST_ROOT)" -B "$(GTEST_ROOT)/build-mgl" \
		-DCMAKE_BUILD_TYPE=Release
	cmake --build "$(GTEST_ROOT)/build-mgl" --parallel
	@touch $@

$(build_dir)/test_mglair_gtest: test_legacy_compat/test_mglair_gtest.cpp \
	MGL/include/mgl_air_codegen.h MGL/include/mgl_air_control_flow.h MGL/include/mgl_air_resource_binding.h MGL/include/mgl_air_expr_support.h \
	MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
	MGL/src/L4_context/mgl_legacy_compat.c MGL/include/mgl_legacy_compat.h \
	MGL/src/compiler/mgl_frontend_session.c MGL/include/mgl_frontend_session.h \
	MGL/src/compiler/mgl_air_reflect.c MGL/src/compiler/mgl_buffer_layout.c MGL/src/compiler/mgl_glsl_sema.c \
	MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c \
	MGL/src/compiler/mgl_ir.c MGL/src/L0_platform/mgl_env_flag.c \
	$(build_dir)/mcrepro_L0_platform/mgl_env_flags.o \
	$(GTEST_STAMP)
	$(LLVM_CXX) -x c++ $(LLVM_CXXFLAGS) $(GTEST_CXXFLAGS) $(LLVM_LDFLAGS) \
		test_legacy_compat/test_mglair_gtest.cpp \
		MGL/src/compiler/mgl_air_backend.cpp MGL/src/compiler/air_fragment.cpp MGL/src/compiler/air_tess.cpp MGL/src/compiler/air_intrinsics.cpp MGL/src/compiler/air_resources.cpp MGL/src/compiler/air_calls.cpp MGL/src/compiler/air_expr.cpp MGL/src/compiler/air_module.cpp MGL/src/compiler/air_metadata.cpp MGL/src/compiler/air_mesh_gs.cpp MGL/src/compiler/mgl_air_sparse_residency.cpp MGL/src/compiler/mgl_air_expr_support.cpp MGL/src/compiler/mgl_air_type.cpp MGL/src/compiler/mgl_air_resource.cpp MGL/src/compiler/mgl_air_math.cpp MGL/src/compiler/mgl_air_varsym.cpp MGL/src/L3_validate/mgl_raster_orientation_plan.c MGL/src/compiler/mgl_air_matrix.cpp MGL/src/compiler/mgl_air_stmt.cpp MGL/src/compiler/mgl_metallib_writer.cpp MGL/src/compiler/mgl_air_target.cpp \
		MGL/src/L4_context/mgl_legacy_compat.c MGL/src/compiler/mgl_frontend_session.c \
		MGL/src/compiler/mgl_air_reflect.c MGL/src/compiler/mgl_buffer_layout.c MGL/src/compiler/mgl_glsl_sema.c \
		MGL/src/compiler/mgl_glsl_cpp.c MGL/src/compiler/mgl_glsl_parser.c MGL/src/compiler/mgl_glsl_lexer.c \
		MGL/src/compiler/mgl_ir.c MGL/src/L0_platform/mgl_env_flag.c \
		-x none $(build_dir)/mcrepro_L0_platform/mgl_env_flags.o $(GTEST_LIBS) -o $@

test-mglair-gtest: $(build_dir)/test_mglair_gtest
	$(build_dir)/test_mglair_gtest

# Standalone test targets may be the first target invoked after `make clean`;
# keep their output directory an explicit prerequisite instead of relying on a
# prior library build to create it.
$(build_dir)/test_regression \
$(build_dir)/test_dirty_hash \
$(build_dir)/test_legacy_compat \
$(build_dir)/test_mglir \
$(build_dir)/test_mgl_air_type \
$(build_dir)/test_mgllex \
$(build_dir)/test_mglparse \
$(build_dir)/test_mglsema \
$(build_dir)/test_mglair \
$(build_dir)/test_mcrepro \
$(build_dir)/test_metalcpp_smoke \
$(build_dir)/test_mglair_gtest \
$(build_dir)/test_es_smoke: | $(build_dir)

$(build_dir):
	@mkdir -p $@

test-frontends:
	$(MAKE) build_dir=$(build_dir) test-legacy-compat
	$(MAKE) build_dir=$(build_dir) test-mglir
	$(MAKE) build_dir=$(build_dir) test-compile-plan
	$(MAKE) build_dir=$(build_dir) test-mgl-air-type
	$(MAKE) build_dir=$(build_dir) test-mgllex
	$(MAKE) build_dir=$(build_dir) test-mglparse
	$(MAKE) build_dir=$(build_dir) test-mglsema

test-air:
	$(MAKE) build_dir=$(build_dir) test-air-expr-support
	$(MAKE) build_dir=$(build_dir) test-mglair
	$(MAKE) build_dir=$(build_dir) test-mglair-gtest
	$(MAKE) build_dir=$(build_dir) test-mcrepro
	$(MAKE) build_dir=$(build_dir) test-metalcpp

# Keep the local gate serial: the GPU suites share Metal compiler/archive state.
# The interactive GLFW application and performance benchmark remain explicit.
test-all:
	$(MAKE) build_dir=$(build_dir) test-architecture-gates
	$(MAKE) build_dir=$(build_dir) verify-gl-api
	$(MAKE) build_dir=$(build_dir) check-c-duplicates
	$(MAKE) build_dir=$(build_dir) check-layering
	$(MAKE) build_dir=$(build_dir) test-sampler-plan
	$(MAKE) build_dir=$(build_dir) test-sampler-backend
	$(MAKE) build_dir=$(build_dir) test-state-invariants
	$(MAKE) build_dir=$(build_dir) test-active-state-restore
	$(MAKE) build_dir=$(build_dir) test-replay-flush-hash
	$(MAKE) build_dir=$(build_dir) test-env-flags
	$(MAKE) build_dir=$(build_dir) test-arch-layer-gates
	$(MAKE) build_dir=$(build_dir) test-state-dataflow
	$(MAKE) build_dir=$(build_dir) test-state-snapshot-share
	$(MAKE) build_dir=$(build_dir) test-frontends
	$(MAKE) build_dir=$(build_dir) test-air
	$(MAKE) build_dir=$(build_dir) test-dirty-hash
	$(MAKE) build_dir=$(build_dir) test-arch-correctness
	$(MAKE) build_dir=$(build_dir) test-tess-domain
	$(MAKE) build_dir=$(build_dir) test-air-target
	$(MAKE) build_dir=$(build_dir) test-xfb-plan
	$(MAKE) build_dir=$(build_dir) test-batch-path
	$(MAKE) build_dir=$(build_dir) test-batch-op
	$(MAKE) build_dir=$(build_dir) test-batch-simple
	$(MAKE) build_dir=$(build_dir) test-batch-op-record
	$(MAKE) build_dir=$(build_dir) test-batch-hazard
	$(MAKE) build_dir=$(build_dir) test-batch-icb
	$(MAKE) build_dir=$(build_dir) test-batch-restore
	$(MAKE) build_dir=$(build_dir) test-batch-issue
	# The 231-case suite links the dylib and inlines state helpers, so it must
	# be rebuilt whenever a struct layout changes; running it here keeps a
	# stale binary from masking (or faking) a regression.
	$(MAKE) build_dir=$(build_dir) test-regression
	$(MAKE) build_dir=$(build_dir) test-process-gl-state-plan
	$(MAKE) build_dir=$(build_dir) test-render-pass-clear-plan
	$(MAKE) build_dir=$(build_dir) test-buffer-plan
	$(MAKE) build_dir=$(build_dir) test-reference-query
	$(MAKE) build_dir=$(build_dir) test-per-vertex-signature
	$(MAKE) build_dir=$(build_dir) test-render-pass-load-store
	$(MAKE) build_dir=$(build_dir) test-blit-plan
	$(MAKE) build_dir=$(build_dir) test-render-pass-attachment-plan
	$(MAKE) build_dir=$(build_dir) test-texture-plan
	$(MAKE) build_dir=$(build_dir) test-raster-orientation-plan
	$(MAKE) build_dir=$(build_dir) test-buffer-layout
	$(MAKE) build_dir=$(build_dir) test-buffer-slots
	$(MAKE) build_dir=$(build_dir) test-clear-stage-compile-state
	$(MAKE) build_dir=$(build_dir) test-binding-stage
	$(MAKE) build_dir=$(build_dir) test-geometry-gather
	$(MAKE) build_dir=$(build_dir) test-validate-arrays-early
	$(MAKE) build_dir=$(build_dir) test-tess-air
# The self-contained ObjC / AIR gates below were previously reachable only by
# naming them individually.  A tessellation-factor contract change (3a979a0)
# stayed red for two days because test-mglair -- the only consumer that
# caught it -- was not in any aggregate target.  They need llvm@15, which
# test-tess-air above already requires.
	$(MAKE) build_dir=$(build_dir) test-mglair
	$(MAKE) build_dir=$(build_dir) test-mcrepro
	$(MAKE) build_dir=$(build_dir) test-metalcpp
	$(MAKE) build_dir=$(build_dir) test-air-loader-cache
	$(MAKE) build_dir=$(build_dir) test-legacy-compat
	# test-es-smoke still links the optional libmgl_es.dylib; run it explicitly
	# via `make test-es-smoke` (or `make es` first). ES contexts live in libmgl.
	$(MAKE) build_dir=$(build_dir) test-regression

.PHONY: default help test dbg core es lib clean install-pkgdeps test-make bench bench-system \
	build-test-regression test-regression test-dirty-hash test-arch-correctness test-tess-domain test-xfb-plan test-batch-path test-batch-hazard test-batch-icb test-batch-restore test-batch-issue test-process-gl-state-plan test-binding-stage test-geometry-gather test-validate-arrays-early test-tess-air test-benchmark \
	test-buffer-plan test-reference-query test-per-vertex-signature test-render-pass-clear-plan \
	test-render-pass-load-store test-blit-plan test-render-pass-attachment-plan test-texture-plan test-raster-orientation-plan test-buffer-layout test-buffer-slots test-clear-stage-compile-state \
	test-legacy-compat test-mglir test-mgl-air-type test-mgllex test-mglparse test-mglsema \
	test-mglair test-mglair-gtest test-mcrepro test-metalcpp test-air-loader-cache test-frontends \
	test-air test-all gtest test-regression-update verify-gl-api test-es-smoke \
	test-architecture-gates test-sampler-backend test-active-state-restore test-compile-plan \
	test-state-invariants test-arch-layer-gates test-state-dataflow test-state-snapshot-share \
	verify-toolchain check-glfw-selectors check-c-duplicates check-layering

-include $(deps)
