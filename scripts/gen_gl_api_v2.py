#!/usr/bin/env python3
"""Generate v2 GL 4.6 Core + ES 3.2 API metadata and dispatch headers from gl.xml."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GL_XML = os.path.join(ROOT, "external", "OpenGL-Registry", "xml", "gl.xml")
OUT_HEADER = os.path.join(ROOT, "MGL", "src", "api", "mgl_api_table_gen.h")


def collect_commands(root: ET.Element, api: str, max_ver: float, core_only: bool) -> set[str]:
    required: set[str] = set()
    removed: set[str] = set()
    for feature in root.findall("feature"):
        if feature.get("api") != api:
            continue
        try:
            ver = float(feature.get("number") or "0")
        except ValueError:
            continue
        if ver > max_ver + 1e-9:
            continue
        for req in feature.findall("require"):
            for cmd in req.findall("command"):
                name = cmd.get("name")
                if name:
                    required.add(name)
        if core_only:
            for rem in feature.findall("remove"):
                profile = rem.get("profile")
                if profile and profile != "core":
                    continue
                for cmd in rem.findall("command"):
                    name = cmd.get("name")
                    if name:
                        removed.add(name)
    return required - removed


def generate_header(gl_xml: str) -> str:
    with open(gl_xml, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    tree = ET.parse(gl_xml)
    root = tree.getroot()

    gl46 = collect_commands(root, "gl", 4.6, core_only=True)
    gles32 = collect_commands(root, "gles2", 3.2, core_only=False)
    all_cmds = sorted(gl46 | gles32)

    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated from external/OpenGL-Registry/xml/gl.xml (sha256={digest}). */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api_v2.py --write */",
        "#ifndef MGL_API_TABLE_GEN_H",
        "#define MGL_API_TABLE_GEN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        "enum {",
        "    MGL_API_FLAG_GL46_CORE = 1u << 0,",
        "    MGL_API_FLAG_GLES32    = 1u << 1,",
        "    MGL_API_FLAG_NO_ERROR_FASTPATH = 1u << 2,",
        "};",
        "",
        "typedef struct MGLApiCommandMeta {",
        "    const char *name;",
        "    uint32_t    flags;",
        "    uint16_t    index;",
        "    uint16_t    reserved;",
        "} MGLApiCommandMeta;",
        "",
        f"#define MGL_API_GL46_CORE_COUNT {len(gl46)}u",
        f"#define MGL_API_GLES32_COUNT    {len(gles32)}u",
        f"#define MGL_API_TOTAL_COUNT     {len(all_cmds)}u",
        "",
        "/* Hot commands eligible for GLFW_CONTEXT_NO_ERROR fast-path dispatch. */",
        "#define MGL_API_COMMAND_TABLE_ENTRIES \\",
    ]

    hot_no_error = {
        "glBindBuffer", "glBindBufferBase", "glBindBufferRange",
        "glBindFramebuffer", "glBindSampler", "glBindTexture",
        "glBindTextureUnit", "glBindVertexArray", "glBindVertexBuffer",
        "glActiveTexture", "glUseProgram",
        "glDrawArrays", "glDrawArraysInstanced", "glDrawArraysInstancedBaseInstance",
        "glDrawElements", "glDrawElementsBaseVertex", "glDrawElementsInstanced",
        "glDrawElementsInstancedBaseVertex", "glDrawElementsInstancedBaseVertexBaseInstance",
        "glMultiDrawArrays", "glMultiDrawElements", "glMultiDrawElementsBaseVertex",
        "glMultiDrawArraysIndirect", "glMultiDrawElementsIndirect",
        "glBufferSubData", "glCopyBufferSubData", "glFlushMappedBufferRange",
        "glUniform1i", "glUniform1f", "glUniform2f", "glUniform3f", "glUniform4f",
        "glUniformMatrix4fv", "glViewport", "glScissor", "glEnable", "glDisable",
        "glBlendFunc", "glBlendFuncSeparate", "glDepthMask", "glDepthFunc",
        "glColorMask", "glClear", "glClientWaitSync", "glFenceSync", "glDeleteSync",
    }

    for i, name in enumerate(all_cmds):
        flags = []
        if name in gl46:
            flags.append("MGL_API_FLAG_GL46_CORE")
        if name in gles32:
            flags.append("MGL_API_FLAG_GLES32")
        if name in hot_no_error:
            flags.append("MGL_API_FLAG_NO_ERROR_FASTPATH")
        flag_expr = " | ".join(flags)
        suffix = " \\" if i + 1 < len(all_cmds) else ""
        lines.append(f'    {{ "{name}", {flag_expr}, {i}u, 0u }},{suffix}')

    lines.extend([
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        "#endif /* MGL_API_TABLE_GEN_H */",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write generated header")
    parser.add_argument("--check", action="store_true", help="verify generated header is up to date")
    args = parser.parse_args()

    if not os.path.isfile(GL_XML):
        print(f"error: missing {GL_XML}", file=sys.stderr)
        return 2

    content = generate_header(GL_XML)

    if args.check:
        if not os.path.isfile(OUT_HEADER):
            print(f"error: missing {OUT_HEADER}; run with --write", file=sys.stderr)
            return 1
        with open(OUT_HEADER, "r", encoding="utf-8") as fh:
            existing = fh.read()
        if existing != content:
            print(f"error: {OUT_HEADER} is out of date; run scripts/gen_gl_api_v2.py --write", file=sys.stderr)
            return 1
        print("gen_gl_api_v2: check ok")
        return 0

    os.makedirs(os.path.dirname(OUT_HEADER), exist_ok=True)
    with open(OUT_HEADER, "w", encoding="utf-8") as fh:
        fh.write(content)
    print(f"gen_gl_api_v2: wrote {OUT_HEADER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
