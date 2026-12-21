#!/usr/bin/env python3
"""Generate v2 GL 4.6 Core + ES 3.2 API metadata, exports, and dispatch tables from gl.xml."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GL_XML = os.path.join(ROOT, "external", "OpenGL-Registry", "xml", "gl.xml")
MANIFEST_JSON = os.path.join(ROOT, "scripts", "api_manifest.json")

OUT_HEADER = os.path.join(ROOT, "MGL", "src", "api", "mgl_api_table_gen.h")
OUT_CORE_EXPORTS = os.path.join(ROOT, "MGL", "src", "api", "gen_gl_exports.c")
OUT_ES_EXPORTS = os.path.join(ROOT, "MGL", "src", "api", "gen_gl_es_exports.c")
OUT_DISPATCH = os.path.join(ROOT, "MGL", "src", "api", "gen_dispatch_tables.c")
OUT_UNIMPL = os.path.join(ROOT, "MGL", "src", "api", "gen_unimplemented.c")
OUT_EXTENSIONS = os.path.join(ROOT, "MGL", "src", "api", "gen_extensions.c")

# GLSL-only subgroup feature strings not listed in gl.xml <extensions>.
GLSL_ONLY_EXTENSIONS = {
    "GL_KHR_shader_subgroup_basic",
    "GL_KHR_shader_subgroup_vote",
    "GL_KHR_shader_subgroup_arithmetic",
    "GL_KHR_shader_subgroup_ballot",
    "GL_KHR_shader_subgroup_shuffle",
    "GL_KHR_shader_subgroup_shuffle_relative",
    "GL_KHR_shader_subgroup_quad",
}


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


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _format_c_decl(type_str: str, name: str) -> str:
    if type_str.endswith("*"):
        return f"{type_str}{name}"
    return f"{type_str} {name}"


def parse_xml_signatures(root: ET.Element) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    """Return {glName: (ret_type, [(param_type, param_name), ...])} from gl.xml."""
    sigs: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    for cmd in root.findall("./commands/command"):
        proto = cmd.find("proto")
        if proto is None:
            continue
        name_el = proto.find("name")
        if name_el is None or not name_el.text:
            continue
        fn_name = name_el.text.strip()

        # Collect return type tokens before <name>.
        ret_parts: list[str] = []
        if proto.text:
            ret_parts.append(proto.text)
        for child in proto:
            if child is name_el:
                break
            if child.text:
                ret_parts.append(child.text)
            if child.tail:
                ret_parts.append(child.tail)
        ret_type = _clean_ws("".join(ret_parts))

        params: list[tuple[str, str]] = []
        for p in cmd.findall("param"):
            pname_el = p.find("name")
            if pname_el is None or not pname_el.text:
                continue
            pname = pname_el.text.strip()
            p_parts: list[str] = []
            if p.text:
                p_parts.append(p.text)
            for child in p:
                if child is pname_el:
                    break
                if child.text:
                    p_parts.append(child.text)
                if child.tail:
                    p_parts.append(child.tail)
            ptype = _clean_ws("".join(p_parts))
            # Handle trailing array suffix after <name>, e.g. [4]
            if pname_el.tail and pname_el.tail.strip():
                pname = pname + pname_el.tail.strip()
            # Khronos glcorearb.h declares internalformat as GLint for TexImage{2,3}DMultisample.
            if fn_name in ("glTexImage2DMultisample", "glTexImage3DMultisample") and pname == "internalformat":
                ptype = "GLint"
            params.append((ptype, pname))
        sigs[fn_name] = (ret_type, params)
    return sigs


def generate_header(root: ET.Element, digest: str) -> str:
    gl46 = collect_commands(root, "gl", 4.6, core_only=True)
    gles32 = collect_commands(root, "gles2", 3.2, core_only=False)
    all_cmds = sorted(gl46 | gles32)

    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated from external/OpenGL-Registry/xml/gl.xml (sha256={digest}). */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api.py --write */",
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


def _generate_exports_c(entries: list[dict], sigs: dict[str, tuple[str, list[tuple[str, str]]]],
                        digest: str, label: str) -> str:
    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated {label} exports from gl.xml (sha256={digest}) + scripts/api_manifest.json. */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api.py --write */",
        "",
        '#include "glcorearb.h"',
        '#include "glm_context.h"',
        "",
        "typedef GLDEBUGPROC GLDEBUGPROCKHR;",
        "",
        "extern void mgl_lazy_init(void);",
        "#define GET_CONTEXT() (mgl_lazy_init(), MGLgetCurrentContext())",
        "",
    ]

    # Forward-declare direct mgl* targets and fallback helpers so prototypes are always visible.
    direct_decls: list[str] = []
    seen_decls: set[str] = set()
    for e in entries:
        fn_name = e["name"]
        ret_type, params = sigs[fn_name]
        param_sig = ", ".join(["GLMContext ctx"] + [_format_c_decl(t, n) for t, n in params])
        if e["kind"] == "direct":
            tgt = e["target"]
            if tgt not in seen_decls:
                seen_decls.add(tgt)
                direct_decls.append(f"extern {_format_c_decl(ret_type, tgt)}({param_sig});")
        elif e.get("fallback"):
            fb = e["fallback"]
            if fb not in seen_decls:
                seen_decls.add(fb)
                direct_decls.append(f"extern {_format_c_decl(ret_type, fb)}({param_sig});")

    if direct_decls:
        lines.extend(direct_decls)
        lines.append("")

    for e in entries:
        fn_name = e["name"]
        if fn_name not in sigs:
            raise KeyError(f"{fn_name} missing from gl.xml")
        ret_type, params = sigs[fn_name]
        is_void = (ret_type == "void")
        param_decl = "void" if not params else ", ".join(_format_c_decl(t, n) for t, n in params)
        arg_names = [re.sub(r"\[.*$", "", n) for _, n in params]
        ctx_args = ", ".join(["ctx"] + arg_names)
        raw_args = ", ".join(arg_names)
        ret_kw = "" if is_void else "return "

        lines.append(f"{_format_c_decl(ret_type, fn_name)}({param_decl})")
        lines.append("{")
        kind = e["kind"]
        if kind == "alias":
            lines.append(f"    {ret_kw}{e['target']}({raw_args});")
        elif kind == "direct":
            lines.append("    GLMContext ctx = GET_CONTEXT();")
            lines.append(f"    {ret_kw}{e['target']}({ctx_args});")
        elif kind == "dispatch":
            lines.append("    GLMContext ctx = GET_CONTEXT();")
            slot = e["slot"]
            if e.get("fallback"):
                fb = e["fallback"]
                lines.append(f"    if (ctx->dispatch.{slot}) {{")
                lines.append(f"        {ret_kw}ctx->dispatch.{slot}({ctx_args});")
                if is_void:
                    lines.append("        return;")
                lines.append("    }")
                lines.append(f"    {ret_kw}{fb}({ctx_args});")
            else:
                lines.append(f"    {ret_kw}ctx->dispatch.{slot}({ctx_args});")
        else:
            raise ValueError(f"Unknown export kind {kind!r} for {fn_name}")
        lines.append("}")
        lines.append("")

    return "\n".join(lines)


def generate_dispatch_c(manifest: dict, digest: str) -> str:
    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated dispatch tables from gl.xml (sha256={digest}) + scripts/api_manifest.json. */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api.py --write */",
        "",
        '#include "mgl.h"',
        "",
        "void init_dispatch_core(GLMContext ctx)",
        "{",
    ]
    for item in manifest["dispatch_core"]:
        lines.append(f"    ctx->dispatch.{item['slot']} = {item['impl']};")
    lines.extend([
        "}",
        "",
        "void init_dispatch_es(GLMContext ctx)",
        "{",
    ])
    for item in manifest["dispatch_es"]:
        lines.append(f"    ctx->dispatch.{item['slot']} = {item['impl']};")
    lines.extend([
        "}",
        "",
        "void init_dispatch(GLMContext ctx)",
        "{",
        "    if (!ctx)",
        "        return;",
        "    init_dispatch_core(ctx);",
        "    if (ctx->is_es)",
        "        init_dispatch_es(ctx);",
        "}",
        "",
    ])
    return "\n".join(lines)


def generate_unimplemented_c(stubs: list[dict], sigs: dict[str, tuple[str, list[tuple[str, str]]]],
                             digest: str) -> str:
    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated unimplemented legacy GL stubs from gl.xml (sha256={digest}) + scripts/api_manifest.json. */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api.py --write */",
        "",
        '#include "mgl.h"',
        "",
        "#define MGL_UNIMPLEMENTED() do { \\",
        "    static int _once = 0; \\",
        "    if (!_once) { _once = 1; \\",
        '      fprintf(stderr, "MGL: unimplemented %s called\\n", __FUNCTION__); \\',
        "    } \\",
        "    ERROR_RETURN(GL_INVALID_OPERATION); \\",
        "    return; \\",
        "} while(0)",
        "",
        "#define MGL_UNIMPLEMENTED_RETURN(val) do { \\",
        "    static int _once = 0; \\",
        "    if (!_once) { _once = 1; \\",
        '      fprintf(stderr, "MGL: unimplemented %s called\\n", __FUNCTION__); \\',
        "    } \\",
        "    ERROR_RETURN_VALUE(GL_INVALID_OPERATION, (val)); \\",
        "} while(0)",
        "",
    ]
    for item in stubs:
        gl_name = item["name"]
        if gl_name not in sigs:
            raise KeyError(f"{gl_name} missing from gl.xml")
        mgl_name = "mgl" + gl_name[2:]
        ret_type, params = sigs[gl_name]
        param_decl = ", ".join(["GLMContext ctx"] + [_format_c_decl(t, n) for t, n in params])
        lines.append(f"{_format_c_decl(ret_type, mgl_name)}({param_decl})")
        lines.append("{")
        if ret_type == "void":
            lines.append("    MGL_UNIMPLEMENTED();")
        else:
            rv = item.get("return_value", "0")
            lines.append(f"    MGL_UNIMPLEMENTED_RETURN(({ret_type})({rv}));")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


def generate_extensions_c(root: ET.Element, exts: list[str], digest: str) -> str:
    seen: set[str] = set()
    dups: list[str] = []
    for e in exts:
        if e in seen and e not in dups:
            dups.append(e)
        seen.add(e)
    if dups:
        raise ValueError(f"Duplicate advertised extensions: {dups}")

    xml_exts = {e.get("name") for e in root.findall("./extensions/extension")}
    unknown = [e for e in exts if e not in xml_exts and e not in GLSL_ONLY_EXTENSIONS]
    if unknown:
        raise ValueError(f"Unknown extensions not in gl.xml: {unknown}")

    lines: list[str] = [
        "/* SPDX-License-Identifier: LGPL-3.0-only */",
        f"/* Auto-generated advertised GL extension table from gl.xml (sha256={digest}) + scripts/api_manifest.json. */",
        "/* Do not edit by hand; regenerate via scripts/gen_gl_api.py --write */",
        "",
        '#include <assert.h>',
        '#include "mgl_extensions.h"',
        "",
        "const char *const kMglExtensions[MGL_NUM_EXTENSIONS] = {",
    ]
    for ext in exts:
        lines.append(f'    "{ext}",')
    lines.extend([
        "};",
        "static_assert((sizeof(kMglExtensions) / sizeof(kMglExtensions[0])) == MGL_NUM_EXTENSIONS,",
        '              "MGL_NUM_EXTENSIONS must match kMglExtensions");',
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write generated files")
    parser.add_argument("--check", action="store_true", help="verify generated files are up to date")
    args = parser.parse_args()

    if not os.path.isfile(GL_XML):
        print(f"error: missing {GL_XML}", file=sys.stderr)
        return 2
    if not os.path.isfile(MANIFEST_JSON):
        print(f"error: missing {MANIFEST_JSON}", file=sys.stderr)
        return 2

    with open(GL_XML, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    tree = ET.parse(GL_XML)
    root = tree.getroot()
    sigs = parse_xml_signatures(root)
    with open(MANIFEST_JSON, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    outputs = {
        OUT_HEADER: generate_header(root, digest),
        OUT_CORE_EXPORTS: _generate_exports_c(manifest["core_exports"], sigs, digest, "GL 4.6 Core"),
        OUT_ES_EXPORTS: _generate_exports_c(manifest["es_exports"], sigs, digest, "GL ES 3.2"),
        OUT_DISPATCH: generate_dispatch_c(manifest, digest),
        OUT_UNIMPL: generate_unimplemented_c(manifest.get("unimplemented_stubs", []), sigs, digest),
        OUT_EXTENSIONS: generate_extensions_c(root, manifest.get("advertised_extensions", []), digest),
    }

    if args.check:
        stale = []
        for path, expected in outputs.items():
            if not os.path.isfile(path):
                stale.append(f"missing {os.path.relpath(path, ROOT)}")
                continue
            with open(path, "r", encoding="utf-8") as fh:
                if fh.read() != expected:
                    stale.append(f"out of date {os.path.relpath(path, ROOT)}")
        if stale:
            for msg in stale:
                print(f"error: {msg}; run scripts/gen_gl_api.py --write", file=sys.stderr)
            return 1
        print("gen_gl_api: check ok")
        return 0

    for path, content in outputs.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"gen_gl_api: wrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
