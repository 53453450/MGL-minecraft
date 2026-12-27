/*
 * test_mglsema.c
 *
 * M0.5/M1 verification for the semantic analysis skeleton: symbol table
 * resolution, type resolution (MGLTypeSpec -> MGLIRType), expression type
 * checking with implicit conversions, and uniform/buffer block layout.
 *
 * Build (same pattern as test_mglir):
 *   cc -Wall -Wextra -O0 -g \
 *     -IMGL/include \
 *     test_legacy_compat/test_mglsema.c \
 *     MGL/src/mgl_glsl_sema.c MGL/src/mgl_glsl_parser.c \
 *     MGL/src/mgl_glsl_lexer.c MGL/src/mgl_ir.c \
 *     -o build/test_mglsema
 */
#include "mgl_glsl_parser.h"
#include "mgl_glsl_sema.h"
#include "mgl_ir.h"
#include "mgl_shader_abi.h" /* MGL_STAGE_* */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond, label)                                    \
    do {                                                      \
        tests_run++;                                          \
        if (cond) {                                           \
            tests_passed++;                                   \
            printf("  [PASS] %s\n", (label));                 \
        } else {                                              \
            printf("  [FAIL] %s\n", (label));                 \
        }                                                     \
    } while (0)

static MGLIRModule module;
static MGLSemaError *errors;
static uint32_t error_count;

static void analyze_ex(const char *src, int stage, MGLIRModule *mod,
                       MGLSemaError **es, uint32_t *ec)
{
    MGLTranslationUnit *tu = mglGLSLParse(src, strlen(src));
    if (!tu) {
        fprintf(stderr, "parse failed (tu NULL)\n");
        exit(2);
    }
    if (tu->error) {
        fprintf(stderr, "parse error: %s (line %u)\n", tu->error,
                tu->error_line);
        exit(2);
    }
    memset(mod, 0, sizeof(*mod));
    *es = NULL;
    *ec = 0;
    mglGLSLSemanticCheck(tu, stage, mod, es, ec);
    mglGLSLTranslationUnitDestroy(tu);
}

static void analyze(const char *src)
{
    analyze_ex(src, MGL_STAGE_VERTEX, &module, &errors, &error_count);
}

static int has_error(const char *needle)
{
    for (uint32_t i = 0; i < error_count; i++) {
        if (errors[i].message && strstr(errors[i].message, needle)) {
            return 1;
        }
    }
    return 0;
}

static void teardown(void)
{
    mglGLSLSemanticCheckDestroy(errors, error_count);
    errors = NULL;
    error_count = 0;
    mglIRModuleDestroy(&module);
}

static MGLIRSymbol *find_sym(const char *name)
{
    for (uint32_t i = 0; i < module.symbol_count; i++) {
        if (module.symbols[i]->name &&
            strcmp(module.symbols[i]->name, name) == 0) {
            return module.symbols[i];
        }
    }
    return NULL;
}

static void test_hello(void)
{
    analyze("#version 450 core\n"
            "layout(location = 0) in vec3 pos;\n"
            "layout(location = 0) out vec4 color;\n"
            "void main() {\n"
            "    color = vec4(pos, 1.0);\n"
            "}\n");
    CHECK(error_count == 0, "hello clean");
    MGLIRSymbol *pos = find_sym("pos");
    CHECK(pos != NULL, "pos in module");
    CHECK(pos && pos->type && pos->type->kind == MGLIR_TYPE_VECTOR &&
          pos->type->cols == 3 && pos->type->scalar == MGLIR_SCALAR_FLOAT,
          "pos vec3 float");
    MGLIRSymbol *mainf = find_sym("main");
    CHECK(mainf && mainf->is_function == 1, "main is a function");
    CHECK(mainf && mainf->return_type &&
          mainf->return_type->scalar == MGLIR_SCALAR_VOID,
          "main returns void");
    teardown();
}

static void test_tess_geom_m3(void)
{
    /* TCS: layout(vertices) + gl_in/gl_out/gl_TessLevel builtins */
    analyze_ex("#version 450 core\n"
               "layout(vertices = 3) out;\n"
               "void main() {\n"
               "    gl_out[gl_InvocationID].gl_Position =\n"
               "        gl_in[gl_InvocationID].gl_Position;\n"
               "    gl_TessLevelOuter[0] = 1.0;\n"
               "    gl_TessLevelInner[0] = 1.0;\n"
               "}\n",
               MGL_STAGE_TESS_CONTROL, &module, &errors, &error_count);
    CHECK(error_count == 0, "TCS layout/builtins parse+sema");
    teardown();

    /* TES: primitive mode layout + gl_TessCoord */
    analyze_ex("#version 450 core\n"
               "layout(quads, equal_spacing, cw) in;\n"
               "void main() {\n"
               "    gl_Position = vec4(gl_TessCoord, 1.0);\n"
               "}\n",
               MGL_STAGE_TESS_EVALUATION, &module, &errors, &error_count);
    CHECK(error_count == 0, "TES layout/builtins parse+sema");
    teardown();

    /* GS: input/output topologies + EmitVertex/EndPrimitive + gl_in[] */
    analyze_ex("#version 450 core\n"
               "layout(triangles) in;\n"
               "layout(triangle_strip, max_vertices = 3) out;\n"
               "void main() {\n"
               "    gl_Position = gl_in[0].gl_Position;\n"
               "    EmitVertex();\n"
               "    gl_Position = gl_in[1].gl_Position;\n"
               "    EmitVertex();\n"
               "    EndPrimitive();\n"
               "}\n",
               MGL_STAGE_GEOMETRY, &module, &errors, &error_count);
    CHECK(error_count == 0, "GS layout/builtins parse+sema");
    teardown();

    analyze_ex("#version 410\n"
               "layout (points) in;\n"
               "layout (points, max_vertices = 4) out;\n"
               "in gl_PerVertex { float gl_ClipDistance[]; } gl_in[];\n"
               "out gl_PerVertex { float gl_ClipDistance[]; };\n"
               "void main() {\n"
               "    gl_ClipDistance[0] = 0.5;\n"
               "    EmitVertex();\n"
               "}\n",
               MGL_STAGE_GEOMETRY, &module, &errors, &error_count);
    CHECK(error_count == 0, "GS unsized gl_ClipDistance PerVertex redecl");
    teardown();
}

static void test_swizzle_checks(void)
{
    analyze("#version 450 core\n"
            "void main() {\n"
            "    mat3 M3 = mat3(1.0);\n"
            "    mat3 I3 = mat3(1.0);\n"
            "    vec3 v = (M3 * inverse(M3) - I3) * vec3(1.0);\n"
            "    vec2 w = v.xy;\n"
            "    vec2 bad = vec2(1.0, 2.0).zw;\n"
            "    vec4 c = vec4(1.0);\n"
            "    vec2 bad2 = c.rx;\n"
            "    vec3 bad3 = M3.xy;\n"
            "}\n");
    CHECK(error_count == 3, "swizzle range/namespace/matrix errors");
    CHECK(has_error("invalid swizzle 'zw'"), "out-of-range swizzle");
    CHECK(has_error("invalid swizzle 'rx'"), "mixed namespace swizzle");
    teardown();
}

static void test_undeclared(void)
{
    analyze("#version 450 core\n"
            "void main() {\n"
            "    float x = missing + 1.0;\n"
            "}\n");
    CHECK(error_count == 1, "one error for undeclared");
    CHECK(has_error("undeclared identifier 'missing'"),
          "undeclared message");
    teardown();
}

static void test_type_mismatch(void)
{
    analyze("#version 450 core\n"
            "void main() {\n"
            "    float x = 1;\n"
            "    bool b = x;\n"
            "}\n");
    CHECK(error_count >= 1, "bool = float rejected");
    CHECK(has_error("type mismatch"), "assign error message");
    teardown();
}

static void test_implicit_conv(void)
{
    analyze("#version 450 core\n"
            "void main() {\n"
            "    float f = 1;        /* int -> float ok */\n"
            "    uint u = 2;\n"
            "    float g = u + 1.5;  /* uint+float ok */\n"
            "}\n");
    CHECK(error_count == 0, "implicit conversions accepted");
    teardown();
}

static void test_redecl(void)
{
    analyze("#version 450 core\n"
            "float a;\n"
            "float a;\n"
            "void main() {}\n");
    CHECK(error_count >= 1, "redeclaration rejected");
    CHECK(has_error("redeclaration"), "redecl message");
    teardown();
}

static void test_block_layout(void)
{
    analyze("#version 450 core\n"
            "layout(std140, binding = 0) uniform Block {\n"
            "    vec3 a;\n"
            "    float b;\n"
            "    mat3 m;\n"
            "} blk;\n"
            "void main() {}\n");
    CHECK(error_count == 0, "block clean");
    MGLIRSymbol *blk = find_sym("blk");
    CHECK(blk != NULL, "blk in module");
    CHECK(blk && blk->type && blk->type->kind == MGLIR_TYPE_STRUCT,
          "blk is struct");
    CHECK(blk && blk->type && blk->type->layout_valid,
          "block layout computed");
    /* std140: vec3 @0 (size12, align16), float @12, mat3 @16 (16-aligned)
     * with mat3 occupying 48 bytes (3 cols x stride 16). */
    CHECK(blk && blk->type && blk->type->member_offsets &&
          blk->type->member_offsets[0] == 0, "member a @0");
    CHECK(blk && blk->type && blk->type->member_offsets &&
          blk->type->member_offsets[1] == 12, "member b @12");
    CHECK(blk && blk->type && blk->type->member_offsets &&
          blk->type->member_offsets[2] == 16, "member m @16");
    teardown();
}

static void test_flattened_ssbo_member_layout(void)
{
    analyze("#version 430 core\n"
            "layout(std430, binding = 0) buffer Out { int data[8]; };\n"
            "void main() {}\n");
    CHECK(error_count == 0, "flattened SSBO clean");
    MGLIRSymbol *data = find_sym("data");
    CHECK(data != NULL && data->block_name &&
              strcmp(data->block_name, "Out") == 0,
          "flattened SSBO member published");
    CHECK(data && data->type && data->type->kind == MGLIR_TYPE_ARRAY &&
              data->type->layout_valid &&
              data->type->layout_standard == MGLIR_LAYOUT_STD430 &&
              data->type->layout.array_stride == sizeof(int),
          "flattened SSBO member retains std430 array stride");
    teardown();
}

static void test_call_arg_check(void)
{
    analyze("#version 450 core\n"
            "float twice(float x) { return x * 2.0; }\n"
            "void main() {\n"
            "    float y = twice(1.0);\n"
            "}\n");
    CHECK(error_count == 0, "call arg ok");
    teardown();
}

static void test_integer_vector_types(void)
{
    analyze("#version 450 core\n"
            "layout(location = 0) in ivec3 iv;\n"
            "layout(location = 1) in uvec4 uv;\n"
            "uniform bvec2 bv;\n"
            "layout(location = 3) in dvec3 dv;\n"
            "uniform dmat2 dm;\n"
            "uniform dmat4x3 dm2;\n"
            "layout(location = 0) out ivec4 outv;\n"
            "void main() {\n"
            "    outv = ivec4(iv, 1);\n"
            "    float f = float(iv[0]);\n"
            "    bool b = bv[0];\n"
            "}\n");
    CHECK(error_count == 0, "integer/boolean/double types clean");
    MGLIRSymbol *iv = find_sym("iv");
    CHECK(iv && iv->type && iv->type->kind == MGLIR_TYPE_VECTOR &&
          iv->type->scalar == MGLIR_SCALAR_INT && iv->type->cols == 3,
          "ivec3 is int vec3");
    MGLIRSymbol *uv = find_sym("uv");
    CHECK(uv && uv->type && uv->type->kind == MGLIR_TYPE_VECTOR &&
          uv->type->scalar == MGLIR_SCALAR_UINT && uv->type->cols == 4,
          "uvec4 is uint vec4");
    MGLIRSymbol *bv = find_sym("bv");
    CHECK(bv && bv->type && bv->type->kind == MGLIR_TYPE_VECTOR &&
          bv->type->scalar == MGLIR_SCALAR_BOOL && bv->type->cols == 2,
          "bvec2 is bool vec2");
    MGLIRSymbol *dv = find_sym("dv");
    CHECK(dv && dv->type && dv->type->kind == MGLIR_TYPE_VECTOR &&
          dv->type->scalar == MGLIR_SCALAR_DOUBLE && dv->type->cols == 3,
          "dvec3 is double vec3");
    MGLIRSymbol *dm = find_sym("dm");
    CHECK(dm && dm->type && dm->type->kind == MGLIR_TYPE_MATRIX &&
          dm->type->scalar == MGLIR_SCALAR_DOUBLE &&
          dm->type->cols == 2 && dm->type->rows == 2,
          "dmat2 is double mat2");
    MGLIRSymbol *dm2 = find_sym("dm2");
    CHECK(dm2 && dm2->type && dm2->type->kind == MGLIR_TYPE_MATRIX &&
          dm2->type->scalar == MGLIR_SCALAR_DOUBLE &&
          dm2->type->cols == 4 && dm2->type->rows == 3,
          "dmat4x3 is double mat4x3");
    teardown();
}

static void test_matrix_arith(void)
{
    analyze("#version 450 core\n"
            "uniform mat4 m4;\n"
            "uniform mat3 m3;\n"
            "uniform mat2x3 m23;\n"
            "uniform mat3x2 m32;\n"
            "layout(location = 0) in vec4 p;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() {\n"
            "    vec4 a = m4 * p;\n"
            "    vec4 b = p * m4;\n"
            "    vec3 c = m3 * vec3(1.0);\n"
            "    vec3 e = m23 * vec2(1.0);\n"
            "    vec2 f = vec3(1.0) * m23;\n"
            "    mat2 g = m32 * m23;\n"
            "    mat4 h = m4 + m4;\n"
            "    mat4 k = m4 * 2.0;\n"
            "    o = a + b + c + vec4(e, 0.0);\n"
            "}\n");
    CHECK(error_count == 0, "matrix arithmetic clean");
    teardown();

    analyze("#version 450 core\n"
            "uniform mat3 m3;\n"
            "void main() {\n"
            "    vec4 bad = m3 * vec4(1.0);\n"
            "}\n");
    CHECK(error_count == 1, "mat*vec dimension mismatch rejected");
    CHECK(has_error("must be multiplied by a vector of length 3"),
          "dimension mismatch message");
    teardown();
}

static void test_interface_ok(void)
{
    /* Stage-local declarations never trip the link check by themselves:
     * "one side only" is legal. */
    analyze("#version 450 core\n"
            "layout(location = 0) in vec3 pos;\n"
            "layout(location = 0) out vec4 color;\n"
            "void main() { color = vec4(pos, 1.0); }\n");
    MGLIRModule vs = module;
    MGLSemaError *vs_err = errors;
    uint32_t vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));

    analyze("#version 450 core\n"
            "layout(location = 0) in vec4 color;\n"
            "layout(location = 0) out vec4 frag;\n"
            "void main() { frag = color; }\n");
    MGLSemaError *le = NULL;
    uint32_t lec = 0;
    int r = mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec);
    CHECK(r == 0 && lec == 0, "matching in/out passes");
    mglGLSLSemanticCheckDestroy(le, lec);

    /* Teardown must survive after the linked modules are gone. */
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();
}

static void test_interface_mismatch(void)
{
    analyze("#version 450 core\n"
            "layout(location = 0) out vec4 color;\n"
            "void main() { color = vec4(1.0); }\n");
    MGLIRModule vs = module;
    MGLSemaError *vs_err = errors;
    uint32_t vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));

    analyze("#version 450 core\n"
            "layout(location = 0) in vec3 color;\n"
            "void main() { vec3 c = color; }\n");
    MGLSemaError *le = NULL;
    uint32_t lec = 0;
    int r = mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec);
    CHECK(r == 1 && lec == 1, "mismatched in/out rejected");
    CHECK(lec == 1 && le[0].message &&
          strstr(le[0].message, "interface variable 'color'"),
          "mismatch message");
    mglGLSLSemanticCheckDestroy(le, lec);
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();
}

static void test_interface_abi_qualifiers(void)
{
    analyze("#version 450 core\n"
            "layout(location = 1) out vec4 color;\n"
            "void main() { color = vec4(1.0); }\n");
    MGLIRModule vs = module;
    MGLSemaError *vs_err = errors;
    uint32_t vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));

    analyze("#version 450 core\n"
            "layout(location = 2) in vec4 color;\n"
            "void main() { vec4 c = color; }\n");
    MGLSemaError *le = NULL;
    uint32_t lec = 0;
    CHECK(mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec) == 1 && lec == 1,
          "explicit interface location mismatch rejected");
    mglGLSLSemanticCheckDestroy(le, lec);
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();

    analyze("#version 450 core\n"
            "layout(location = 0) flat out vec4 color;\n"
            "void main() { color = vec4(1.0); }\n");
    vs = module;
    vs_err = errors;
    vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));
    analyze("#version 450 core\n"
            "layout(location = 0) in vec4 color;\n"
            "void main() { vec4 c = color; }\n");
    le = NULL;
    lec = 0;
    CHECK(mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec) == 1 && lec == 1,
          "interpolation qualifier mismatch rejected");
    mglGLSLSemanticCheckDestroy(le, lec);
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();
}

static void test_interface_blocks(void)
{
    analyze("#version 450 core\n"
            "layout(std140) uniform B { vec4 v; } b1;\n"
            "void main() {}\n");
    MGLIRModule vs = module;
    MGLSemaError *vs_err = errors;
    uint32_t vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));

    /* Same block name, same members, different instance name: legal. */
    analyze("#version 450 core\n"
            "layout(std140) uniform B { vec4 v; } b2;\n"
            "void main() {}\n");
    MGLSemaError *le = NULL;
    uint32_t lec = 0;
    CHECK(mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec) == 0 && lec == 0,
          "block same members ok");
    mglGLSLSemanticCheckDestroy(le, lec);
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();

    analyze("#version 450 core\n"
            "layout(std140) uniform B { vec4 v; } b1;\n"
            "void main() {}\n");
    vs = module;
    vs_err = errors;
    vs_ec = error_count;
    errors = NULL;
    error_count = 0;
    memset(&module, 0, sizeof(module));

    /* Different members: rejected. */
    analyze("#version 450 core\n"
            "layout(std140) uniform B { vec4 v; float f; } b2;\n"
            "void main() {}\n");
    le = NULL;
    lec = 0;
    CHECK(mglGLSLInterfaceCheck(&vs, &module, 0, &le, &lec) == 1 && lec == 1,
          "block member mismatch rejected");
    CHECK(lec == 1 && le[0].message &&
          strstr(le[0].message, "interface block 'B'"),
          "block mismatch message");
    mglGLSLSemanticCheckDestroy(le, lec);
    mglIRModuleDestroy(&vs);
    mglGLSLSemanticCheckDestroy(vs_err, vs_ec);
    teardown();
}

static void test_builtins(void)
{
    analyze("#version 450 core\n"
            "uniform sampler2D uTex;\n"
            "uniform sampler2DShadow uShadow;\n"
            "layout(location = 0) in vec2 uv;\n"
            "layout(location = 0) in vec3 pos;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() {\n"
            "    vec4 t = texture(uTex, uv);\n"
            "    vec4 tl = textureLod(uTex, uv, 0.0);\n"
            "    vec4 tg = textureGather(uTex, uv);\n"
            "    vec4 tg1 = textureGather(uTex, uv, 1);\n"
            "    vec4 tgo = textureGatherOffset(uTex, uv, ivec2(1, 0));\n"
            "    ivec2 offs[4] = ivec2[4](ivec2(0), ivec2(1,0), ivec2(0,1), ivec2(1));\n"
            "    vec4 tgos = textureGatherOffsets(uTex, uv, offs);\n"
            "    vec4 tgs = textureGather(uShadow, uv, 0.5);\n"
            "    vec2 ts = textureSize(uTex, 0);\n"
            "    vec3 n = normalize(pos);\n"
            "    float d = dot(pos, normalize(pos));\n"
            "    float len = length(pos);\n"
            "    float dist = distance(pos, vec3(0.0));\n"
            "    vec3 c = clamp(pos, vec3(0.0), vec3(1.0));\n"
            "    vec3 c2 = clamp(pos, 0.0, 1.0);\n"
            "    vec3 m = mix(pos, vec3(1.0), c);\n"
            "    vec3 m2 = mix(pos, vec3(1.0), 0.5);\n"
            "    vec3 a = abs(pos);\n"
            "    float af = abs(-1.0);\n"
            "    bool lte = all(lessThanEqual(pos, vec3(1.0)));\n"
            "    o = t + tl + tg + tg1 + tgo + tgos + tgs +\n"
            "        vec4(n * d + len + dist, 1.0) +\n"
            "        c + c2 + m + m2 + a + vec4(ts, af, 0.0);\n"
            "    if (lte) o.w = 1.0;\n"
            "}\n");
    CHECK(error_count == 0, "builtin calls clean");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    float d = dot(vec3(1.0), vec4(1.0));\n"
            "}\n");
    CHECK(error_count == 1, "dot dimension mismatch rejected");
    CHECK(has_error("no matching overload of builtin 'dot'"),
          "dot mismatch message");
    teardown();

    analyze("#version 450 core\n"
            "uniform mat3 m3;\n"
            "void main() {\n"
            "    vec3 n = normalize(m3);\n"
            "}\n");
    CHECK(error_count == 1, "normalize(mat) rejected");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec4 t = texture(vec2(1.0), vec2(0.5));\n"
            "}\n");
    CHECK(error_count == 1, "texture with non-sampler rejected");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec3 c = clamp(vec3(1.0), vec2(0.0), vec2(1.0));\n"
            "}\n");
    CHECK(error_count == 1, "clamp gen dimension conflict rejected");
    teardown();

    analyze("#version 450 core\n"
            "layout(rgba32f) uniform image2D i2;\n"
            "layout(rgba32f) uniform image3D i3;\n"
            "layout(rgba32f) uniform image2DArray ia;\n"
            "layout(rgba32f) uniform image1D i1;\n"
            "void main() {\n"
            "    ivec2 a = imageSize(i2);\n"
            "    ivec3 b = imageSize(i3);\n"
            "    ivec3 c = imageSize(ia);\n"
            "    int d = imageSize(i1);\n"
            "}\n");
    CHECK(error_count == 0, "imageSize return types by dimension");
    teardown();
}

static void test_image2d_array_store(void)
{
    analyze_ex("#version 440 core\n"
               "layout(rgba32i, binding = 0) writeonly uniform highp "
               "iimage2DArray array_image;\n"
               "void main() {\n"
               "    imageStore(array_image, ivec3(1, 2, 3), "
               "ivec4(0, 255, 0, 0));\n"
               "}\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count == 0,
          "integer image2DArray imageStore accepted");
    MGLIRSymbol *image = find_sym("array_image");
    CHECK(image && image->type && image->type->kind == MGLIR_TYPE_IMAGE,
          "array image lowered as storage image");
    CHECK(image && image->type &&
          image->type->tex_kind == MGLIR_TEX_2D_ARRAY &&
          image->type->tex_storage == MGLIR_SCALAR_INT,
          "array image preserves 2D-array signed storage type");
    teardown();
}

static void test_image_load_formatted(void)
{
    /* Without the EXT, a readable image still needs a format layout. */
    analyze_ex("#version 450 core\n"
               "layout(binding = 0) readonly uniform image2D img;\n"
               "out vec4 o;\n"
               "void main() {\n"
               "    o = imageLoad(img, ivec2(0));\n"
               "}\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count >= 1, "unformatted imageLoad rejected without EXT");
    CHECK(has_error("format layout qualifier"),
          "missing-format diagnostic without EXT");
    teardown();

    /* With EXT_shader_image_load_formatted, format comes from the texture. */
    analyze_ex("#version 450 core\n"
               "#extension GL_EXT_shader_image_load_formatted : require\n"
               "layout(binding = 0) readonly uniform image2D img32f;\n"
               "out vec4 o;\n"
               "void main() {\n"
               "    o = imageLoad(img32f, ivec2(0));\n"
               "}\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count == 0, "unformatted rgba32f-style imageLoad accepted");
    teardown();

    analyze_ex("#version 450 core\n"
               "#extension GL_EXT_shader_image_load_formatted : require\n"
               "layout(binding = 1) readonly uniform image2D img8;\n"
               "out vec4 o;\n"
               "void main() {\n"
               "    o = imageLoad(img8, ivec2(1, 2));\n"
               "}\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count == 0, "unformatted rgba8-style imageLoad accepted");
    teardown();
}

static void test_constructors(void)
{
    analyze("#version 450 core\n"
            "uniform vec3 v3;\n"
            "uniform ivec3 iv3;\n"
            "void main() {\n"
            "    vec2 a = vec2(1.0);\n"
            "    vec3 b = vec3(1.0, vec2(2.0));\n"
            "    vec4 c = vec4(v3, 1.0);\n"
            "    vec3 d = vec3(iv3);\n"
            "    float e = float(1);\n"
            "    int f = int(1.5);\n"
            "    float e2 = float(v3);\n"
            "    int f2 = int(iv3);\n"
            "    float e3 = float(mat2(1.0));\n"
            "    mat2 h = mat2(1.0);\n"
            "    mat3 i = mat3(vec3(1.0), vec3(2.0), vec3(3.0));\n"
            "    mat3 j = mat3(v3, v3, v3);\n"
            "    bool k = bool(1);\n"
            "    vec4 l = vec4(1.0, vec2(2.0), 3.0);\n"
            "    vec3 n = vec3(a, 1.0);\n"
            "}\n");
    CHECK(error_count == 0, "valid constructors clean");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec3 a = vec3(vec2(1.0));\n"
            "}\n");
    CHECK(error_count == 1, "vec3(vec2) rejected");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec3 a = vec3(1.0, 2.0);\n"
            "}\n");
    CHECK(error_count == 1, "vec3 from 2 components rejected");
    CHECK(has_error("expected 3"), "component count message");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec2 a = vec2(mat2(1.0));\n"
            "    vec3 b = vec3(vec4(1.0, 2.0, 3.0, 4.0));\n"
            "}\n");
    CHECK(error_count == 0, "matrix/extra-component vector ctors clean");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    vec2 a = vec2(mat2(1.0), 1.0);\n"
            "}\n");
    CHECK(error_count == 1, "vec2 extra unused arg rejected");
    CHECK(has_error("unused extra arguments"), "unused arg message");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    mat3 a = mat3(vec3(1.0), vec3(2.0));\n"
            "}\n");
    CHECK(error_count == 1, "mat3 from 2 columns rejected");
    CHECK(has_error("expected 9"), "component count message");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    mat3 a = mat3(vec2(1.0), vec2(2.0), vec2(3.0));\n"
            "}\n");
    CHECK(error_count == 1, "mat3 from 6 components rejected");
    CHECK(has_error("expected 9"), "short matrix ctor message");
    teardown();

    analyze("#version 450 core\n"
            "void main() {\n"
            "    mat2x3 a = mat2x3(vec2(1.0), vec2(2.0), vec2(3.0));\n"
            "    mat3x2 b = mat3x2(vec3(1.0), vec3(2.0));\n"
            "}\n");
    CHECK(error_count == 0, "non-square matrix component ctors clean");
    teardown();
}

static int try_compile(const char *src, int stage);

static void test_invalid_vs_inputs(void)
{
    static const char *bad140[] = {
        "in bool data;\nvoid main() {}\n",
        "in bvec2 data;\nvoid main() {}\n",
        "in bvec3 data;\nvoid main() {}\n",
        "in bvec4 data;\nvoid main() {}\n",
        "in sampler2D data;\nvoid main() {}\n",
        "in struct { vec4 test; } data;\nvoid main() {}\n",
        "centroid in vec4 data;\nvoid main() {}\n",
    };
    static const char *bad400[] = {
        "patch in vec4 data;\nvoid main() {}\n",
        "sample in vec4 data;\nvoid main() {}\n",
    };
    for (unsigned i = 0; i < sizeof(bad140) / sizeof(bad140[0]); i++) {
        char src[256];
        snprintf(src, sizeof(src), "#version 140\n%s", bad140[i]);
        analyze(src);
        CHECK(error_count > 0, bad140[i]);
        teardown();
    }
    for (unsigned i = 0; i < sizeof(bad400) / sizeof(bad400[0]); i++) {
        char src[256];
        snprintf(src, sizeof(src), "#version 400\n%s", bad400[i]);
        analyze(src);
        CHECK(error_count > 0, bad400[i]);
        teardown();

        snprintf(src, sizeof(src), "#version 140\n%s", bad400[i]);
        CHECK(!try_compile(src, MGL_STAGE_VERTEX), bad400[i]);
    }
    analyze("#version 140\nin vec4 data;\nvoid main() {}\n");
    CHECK(error_count == 0, "legal VS in vec4");
    teardown();
}

static void test_reserved_idents(void)
{
    analyze("#version 460 core\n"
            "const vec4 common = vec4(1.0);\n"
            "void main() {}\n");
    CHECK(error_count > 0, "reserved ident common");
    teardown();

    analyze("#version 460 core\n"
            "void float(in vec4 t) {}\n"
            "void main() {}\n");
    CHECK(error_count > 0, "keyword as function name");
    teardown();

    analyze("#version 460 core\n"
            "in vec4 ok;\n"
            "void main() { gl_Position = ok; }\n");
    CHECK(error_count == 0, "legal ident still accepted");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1) in;\n"
               "buffer float {\n"
               "    vec4 test;\n"
               "};\n"
               "void main() {}\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "keyword as SSBO block name");
    teardown();

    analyze("#version 460 core\n"
            "void main() {\n"
            "    struct attribute { vec4 test; };\n"
            "}\n");
    CHECK(error_count > 0, "keyword as struct name");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1) in;\n"
               "buffer atomic_uint {\n"
               "    vec4 test;\n"
               "};\n"
               "void main() {}\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "atomic_uint as SSBO block name");
    teardown();
}

static void test_compute_compile_errors(void)
{
    printf("test_compute_compile_errors\n");

    analyze_ex("#version 420 core\n"
               "#extension GL_ARB_shader_storage_buffer_object : enable\n"
               "layout(local_size_x = 1) in;\n"
               "layout(std430) buffer Output { uint g_output[]; };\n"
               "void main() { g_output[gl_GlobalInvocationID.x] = 0; }\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "compute builtin before version 430");
    teardown();

    {
        const char *src =
            "#version 430 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(local_size_x = 2) in;\n"
            "void main() {}\n";
        MGLTranslationUnit *tu = mglGLSLParse(src, strlen(src));
        CHECK(tu && tu->error, "conflicting local_size_x");
        if (tu)
            mglGLSLTranslationUnitDestroy(tu);
    }

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1) in;\n"
               "in uint x;\n"
               "layout(std430) buffer Output { uint g_output[]; };\n"
               "void main() { g_output[gl_GlobalInvocationID.x] = x; }\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "user in on compute shader");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1) in;\n"
               "out uint x;\n"
               "layout(std430) buffer Output { uint g_output[]; };\n"
               "void main() { g_output[gl_GlobalInvocationID.x] = 0; x = 0; }\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "user out on compute shader");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1025) in;\n"
               "void main() {}\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count > 0, "local_size_x exceeds max");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 1) in;\n"
               "layout(std430) buffer Output { uint g_output[]; };\n"
               "void main() { g_output[gl_GlobalInvocationID.x] = 0; }\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count == 0, "legal compute still accepted");
    teardown();

    analyze_ex("#version 430 core\n"
               "layout(local_size_x = 2, local_size_y = 3, local_size_z = 4) in;\n"
               "layout(std430, binding = 0) buffer Output {\n"
               "  uint g_buffer[22 + gl_WorkGroupSize.x];\n"
               "};\n"
               "shared uint g_shared[gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z];\n"
               "void main() { g_buffer[0] = g_shared[0]; }\n",
               MGL_STAGE_COMPUTE, &module, &errors, &error_count);
    CHECK(error_count == 0, "gl_WorkGroupSize is a constant expression");
    teardown();
}

/* GLSL 4.60 §4.3.4: a member of an anonymous input block is a read-only
 * global input, like a plain `in`; an `in` parameter stays writable. */
static void test_input_block_member_readonly(void)
{
    analyze_ex("#version 400\n"
               "in inputBlock { vec4 data; };\n"
               "out vec4 result;\n"
               "void main() { data += vec4(1.0); result = data; }\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(has_error("cannot write to in variable 'data'"),
          "write to anonymous input block member rejected");
    teardown();
    analyze_ex("#version 400\n"
               "in inputBlock { vec4 data; };\n"
               "out vec4 result;\n"
               "void f(inout vec4 v) { v += vec4(1.0); }\n"
               "void main() { f(data); result = data; }\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(has_error("cannot pass 'data' to an out/inout parameter"),
          "anonymous input block member rejected as inout argument");
    teardown();
    analyze_ex("#version 400\n"
               "in inputBlock { vec4 data; };\n"
               "out vec4 result;\n"
               "vec4 f(in vec4 v) { v += vec4(1.0); return v; }\n"
               "void main() { result = f(data); }\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count == 0, "in parameter stays writable");
    teardown();
}

/* `uniform struct S { ... } s;` declares a struct uniform in the default
 * block, exactly like `struct S { ... }; uniform S s;`; only
 * `uniform Block { ... }` is an interface block. */
static void test_inline_struct_uniform(void)
{
    analyze("#version 450 core\n"
            "uniform struct S { float a; vec2 b; } s;\n"
            "uniform struct N { struct I { float i; } o; } n[2];\n"
            "struct T { float a; };\n"
            "uniform T t;\n"
            "layout(std140) uniform Block { float c; } blk;\n"
            "void main() { gl_Position = vec4(s.a + n[1].o.i + t.a + blk.c); }\n");
    CHECK(error_count == 0, "inline struct uniforms clean");
    MGLIRSymbol *si = find_sym("s");
    MGLIRSymbol *ni = find_sym("n");
    MGLIRSymbol *ti = find_sym("t");
    MGLIRSymbol *bi = find_sym("blk");
    CHECK(si && !si->is_interface_block, "inline struct uniform is not a block");
    CHECK(ni && !ni->is_interface_block,
          "nested inline struct uniform array is not a block");
    CHECK(ti && !ti->is_interface_block, "named struct uniform is not a block");
    CHECK(bi && bi->is_interface_block, "uniform block is a block");
    teardown();
}

/* GLSL 4.40 §4.4: integer layout values are integral constant
 * expressions; earlier versions take a literal only. */
static void test_layout_constant_expression(void)
{
    const char *src440 = "#version 440 core\n"
                         "layout(local_size_x = (4), local_size_y = 2 * 3) in;\n"
                         "void main() {}\n";
    MGLTranslationUnit *tu = mglGLSLParse(src440, strlen(src440));
    CHECK(tu && !tu->error && tu->layout_local_size_x == 4 &&
              tu->layout_local_size_y == 6,
          "layout(local_size_x = (4)) parses at 440");
    if (tu) mglGLSLTranslationUnitDestroy(tu);
    const char *src430 = "#version 430 core\n"
                         "layout(local_size_x = (4)) in;\n"
                         "void main() {}\n";
    tu = mglGLSLParse(src430, strlen(src430));
    CHECK(tu && !tu->error && tu->layout_local_size_x == 4,
          "layout(local_size_x = (4)) parses at 430 (GL_ARB_enhanced_layouts)");
    if (tu) mglGLSLTranslationUnitDestroy(tu);
    const char *neg = "#version 450 core\n"
                      "layout(location = (0 - 1)) in vec4 v;\n"
                      "void main() {}\n";
    tu = mglGLSLParse(neg, strlen(neg));
    CHECK(tu && tu->error, "negative layout(location) expression rejected");
    if (tu) mglGLSLTranslationUnitDestroy(tu);
}

/* GLSL 4.60 §3.3: a supported extension's macro is defined without an
 * #extension directive (SPIRV-Cross output probes it with #if defined). */
static void test_extension_macros_predefined(void)
{
    const char *src = "#version 450\n"
                      "#if !defined(GL_ARB_gpu_shader_int64) || "
                      "GL_ARB_gpu_shader_int64 != 1\n"
                      "#error missing\n"
                      "#endif\n"
                      "#if !defined(GL_AMD_shader_trinary_minmax) || "
                      "GL_AMD_shader_trinary_minmax != 1\n"
                      "#error missing trinary minmax\n"
                      "#endif\n"
                      "#ifdef GL_FAKE_unadvertised_extension\n"
                      "#error unadvertised extension defined\n"
                      "#endif\n"
                      "void main() {}\n";
    char err[256] = {0};
    char *out = mglGLSLPreprocess(src, strlen(src), err, sizeof err);
    CHECK(out != NULL, "advertised extension macro predefined");
    free(out);
}

/* GLSL 4.60 §8.9.2: texelFetch / texelFetchOffset exist for every
 * non-shadow gsampler except cube and cube-array; rect and buffer take no
 * lod, and the rect offset form is (P, offset). */
static void test_texel_fetch_overloads(void)
{
    analyze_ex("#version 450 core\n"
               "uniform sampler1D s1; uniform isampler2D s2;\n"
               "uniform usampler3D s3; uniform sampler2DRect sr;\n"
               "uniform isampler1DArray s1a; uniform usampler2DArray s2a;\n"
               "uniform samplerBuffer sb; uniform isamplerBuffer isb;\n"
               "uniform sampler2DMS sms; uniform usampler2DMSArray smsa;\n"
               "uniform usampler2DRect usr;\n"
               "out vec4 f;\n"
               "void main() {\n"
               "    vec4 a = texelFetch(s1, 1, 0);\n"
               "    ivec4 b = texelFetch(s2, ivec2(1), 0);\n"
               "    uvec4 c = texelFetch(s3, ivec3(1), 0);\n"
               "    vec4 d = texelFetch(sr, ivec2(1));\n"
               "    ivec4 e = texelFetch(s1a, ivec2(1), 0);\n"
               "    uvec4 g = texelFetch(s2a, ivec3(1), 0);\n"
               "    vec4 h = texelFetch(sb, 3);\n"
               "    ivec4 i = texelFetch(isb, 3);\n"
               "    vec4 j = texelFetch(sms, ivec2(1), 2);\n"
               "    uvec4 k = texelFetch(smsa, ivec3(1), 2);\n"
               "    vec4 l = texelFetchOffset(s1, 1, 0, 1);\n"
               "    ivec4 m = texelFetchOffset(s2, ivec2(1), 0, ivec2(1));\n"
               "    uvec4 n = texelFetchOffset(s3, ivec3(1), 0, ivec3(1));\n"
               "    vec4 o = texelFetchOffset(sr, ivec2(1), ivec2(1));\n"
               "    ivec4 p = texelFetchOffset(s1a, ivec2(1), 0, 1);\n"
               "    uvec4 q = texelFetchOffset(s2a, ivec3(1), 0, ivec2(1));\n"
               "    uvec4 r = texelFetchOffset(usr, ivec2(1), ivec2(-1));\n"
               "    f = a + vec4(b) + vec4(c) + d + vec4(e) + vec4(g) + h +\n"
               "        vec4(i) + j + vec4(k) + l + vec4(m) + vec4(n) + o +\n"
               "        vec4(p) + vec4(q) + vec4(r);\n"
               "}\n",
               MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
    CHECK(error_count == 0, "texelFetch/texelFetchOffset legal overloads clean");
    teardown();

    static const struct {
        const char *decl;
        const char *call;
        const char *label;
    } bad[] = {
        { "samplerCube", "texelFetch(t, ivec3(1, 1, 0), 0)",
          "texelFetch(samplerCube) rejected" },
        { "isamplerCube", "vec4(texelFetch(t, ivec3(0), 0))",
          "texelFetch(isamplerCube) rejected" },
        { "samplerCubeArray", "texelFetch(t, ivec4(0), 0)",
          "texelFetch(samplerCubeArray) rejected" },
        { "samplerCubeShadow", "vec4(texelFetch(t, ivec3(0), 0))",
          "texelFetch(samplerCubeShadow) rejected" },
        { "samplerCubeArrayShadow", "vec4(texelFetch(t, ivec4(0), 0))",
          "texelFetch(samplerCubeArrayShadow) rejected" },
        { "sampler1DShadow", "vec4(texelFetch(t, 0, 0))",
          "texelFetch(sampler1DShadow) rejected" },
        { "sampler2DShadow", "vec4(texelFetch(t, ivec2(0), 0))",
          "texelFetch(sampler2DShadow) rejected" },
        { "sampler2DRectShadow", "vec4(texelFetch(t, ivec2(0)))",
          "texelFetch(sampler2DRectShadow) rejected" },
        { "sampler1DArrayShadow", "vec4(texelFetch(t, ivec2(0), 0))",
          "texelFetch(sampler1DArrayShadow) rejected" },
        { "sampler2DArrayShadow", "vec4(texelFetch(t, ivec3(0), 0))",
          "texelFetch(sampler2DArrayShadow) rejected" },
        { "samplerBuffer", "texelFetch(t, 0, 0)",
          "texelFetch(samplerBuffer) with lod rejected" },
        { "sampler2DRect", "texelFetch(t, ivec2(0), 0)",
          "texelFetch(sampler2DRect) with lod rejected" },
        { "sampler2D", "texelFetch(t, ivec2(0))",
          "texelFetch(sampler2D) without lod rejected" },
        { "sampler2D", "texelFetch(t, ivec3(0), 0)",
          "texelFetch(sampler2D, ivec3) rejected" },
        { "sampler2D", "texelFetch(t, 0, 0)",
          "texelFetch(sampler2D, int) rejected" },
        { "sampler2D", "texelFetch(t, vec2(0.0), 0)",
          "texelFetch(sampler2D, vec2) rejected" },
        { "sampler2D", "texelFetch(t, uvec2(0u), 0)",
          "texelFetch(sampler2D, uvec2) rejected" },
        { "sampler1D", "texelFetch(t, ivec2(0), 0)",
          "texelFetch(sampler1D, ivec2) rejected" },
        { "sampler2DMS", "texelFetch(t, ivec3(0), 0)",
          "texelFetch(sampler2DMS, ivec3) rejected" },
        { "sampler2DRect", "texelFetch(t, 0)",
          "texelFetch(sampler2DRect, int) rejected" },
        { "samplerCube", "texelFetchOffset(t, ivec3(0), 0, ivec3(0))",
          "texelFetchOffset(samplerCube) rejected" },
        { "sampler2DMS", "texelFetchOffset(t, ivec2(0), 0, ivec2(0))",
          "texelFetchOffset(sampler2DMS) rejected" },
        { "samplerBuffer", "texelFetchOffset(t, 0, 0)",
          "texelFetchOffset(samplerBuffer) rejected" },
        { "sampler2DShadow",
          "vec4(texelFetchOffset(t, ivec2(0), 0, ivec2(0)))",
          "texelFetchOffset(sampler2DShadow) rejected" },
        { "sampler2DRect", "texelFetchOffset(t, ivec2(0), 0, ivec2(0))",
          "texelFetchOffset(sampler2DRect) with lod rejected" },
        { "sampler2D", "texelFetchOffset(t, ivec2(0), 0, ivec3(0))",
          "texelFetchOffset(sampler2D, ivec3 offset) rejected" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char src[512];
        snprintf(src, sizeof src,
                 "#version 400 core\n"
                 "uniform %s t;\n"
                 "out vec4 f;\n"
                 "void main() { f = vec4(%s); }\n",
                 bad[i].decl, bad[i].call);
        analyze_ex(src, MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
        CHECK(error_count >= 1 &&
                  (has_error("no matching overload of builtin 'texelFetch'") ||
                   has_error("no matching overload of builtin "
                             "'texelFetchOffset'")),
              bad[i].label);
        teardown();
    }
}

/* Shared body for the sparse / clamp cases: `decl` declares the uniform
 * `t`, `stmt` is the call under test; v / iv / uv / d / o4 are the texel
 * and offset arguments. */
static void analyze_sparse_case(const char *decl, const char *stmt, int stage)
{
    char src[1024];
    snprintf(src, sizeof src,
             "#version 450 core\n"
             "%s t;\n"
             "out vec4 f;\n"
             "void main() {\n"
             "    vec4 v = vec4(0.0); ivec4 iv = ivec4(0); uvec4 uv = uvec4(0u);\n"
             "    float d = 0.0;\n"
             "    ivec2 o4[4] = ivec2[4](ivec2(0), ivec2(1), ivec2(2), ivec2(3));\n"
             "    %s\n"
             "    f = v + vec4(iv) + vec4(uv) + vec4(d);\n"
             "}\n",
             decl, stmt);
    analyze_ex(src, stage, &module, &errors, &error_count);
}

/* ARB_sparse_texture2 / ARB_sparse_texture_clamp: every overload listed in
 * the extension specs resolves, and calls outside that set (targets without
 * sparse storage, cube texel fetches, wrong coordinate / texel types or
 * argument order, bias outside the fragment stage) are rejected. */
static void test_sparse_clamp_overloads(void)
{
    static const struct {
        const char *decl;
        const char *stmt;
    } good[] = {
        { "uniform sampler2D", "bool r = sparseTexelsResidentARB(0);" },

        { "uniform sampler2D", "int c = sparseTextureARB(t, vec2(0), v);" },
        { "uniform sampler2D", "int c = sparseTextureARB(t, vec2(0), v, 1.0);" },
        { "uniform isampler3D", "int c = sparseTextureARB(t, vec3(0), iv, 0.5);" },
        { "uniform usamplerCube", "int c = sparseTextureARB(t, vec3(1), uv);" },
        { "uniform sampler2DShadow", "int c = sparseTextureARB(t, vec3(0), d, 1.0);" },
        { "uniform samplerCubeShadow", "int c = sparseTextureARB(t, vec4(1), v.x);" },
        { "uniform isampler2DArray", "int c = sparseTextureARB(t, vec3(0), iv, 1.0);" },
        { "uniform samplerCubeArray", "int c = sparseTextureARB(t, vec4(1), v);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureARB(t, vec4(0), d);" },
        { "uniform usampler2DRect", "int c = sparseTextureARB(t, ivec2(3), uv);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureARB(t, vec3(0), d);" },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureARB(t, vec4(1), 0.5, d);" },

        { "uniform sampler2D", "int c = sparseTextureLodARB(t, vec2(0), 1.0, v);" },
        { "uniform isampler3D", "int c = sparseTextureLodARB(t, vec3(0), 0, iv);" },
        { "uniform samplerCube", "int c = sparseTextureLodARB(t, vec3(1), 0.0, v);" },
        { "uniform sampler2DShadow", "int c = sparseTextureLodARB(t, vec3(0), 0.0, d);" },
        { "uniform usampler2DArray", "int c = sparseTextureLodARB(t, vec3(0), 2.0, uv);" },
        { "uniform samplerCubeArray", "int c = sparseTextureLodARB(t, vec4(1), 1.0, v);" },

        { "uniform sampler2D", "int c = sparseTextureOffsetARB(t, vec2(0), ivec2(1), v, 1.0);" },
        { "uniform isampler3D", "int c = sparseTextureOffsetARB(t, vec3(0), ivec3(1), iv);" },
        { "uniform sampler2DRect", "int c = sparseTextureOffsetARB(t, vec2(0), ivec2(1), v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureOffsetARB(t, vec3(0), ivec2(1), d);" },
        { "uniform sampler2DShadow", "int c = sparseTextureOffsetARB(t, vec3(0), ivec2(0), d, 0.5);" },
        { "uniform usampler2DArray", "int c = sparseTextureOffsetARB(t, vec3(0), ivec2(0), uv, 0.5);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureOffsetARB(t, vec4(0), ivec2(0), d);" },

        { "uniform sampler2D", "int c = sparseTexelFetchARB(t, ivec2(0), 0, v);" },
        { "uniform usampler3D", "int c = sparseTexelFetchARB(t, ivec3(0), 1, uv);" },
        { "uniform isampler2DRect", "int c = sparseTexelFetchARB(t, ivec2(0), iv);" },
        { "uniform sampler2DArray", "int c = sparseTexelFetchARB(t, ivec3(0), 0, v);" },
        { "uniform isampler2DMS", "int c = sparseTexelFetchARB(t, ivec2(0), 3, iv);" },
        { "uniform sampler2DMSArray", "int c = sparseTexelFetchARB(t, ivec3(0), 1, v);" },

        { "uniform sampler2D", "int c = sparseTexelFetchOffsetARB(t, ivec2(0), 0, ivec2(1), v);" },
        { "uniform isampler3D", "int c = sparseTexelFetchOffsetARB(t, ivec3(0), 0, ivec3(1), iv);" },
        { "uniform usampler2DRect", "int c = sparseTexelFetchOffsetARB(t, ivec2(0), ivec2(1), uv);" },
        { "uniform sampler2DArray", "int c = sparseTexelFetchOffsetARB(t, ivec3(0), 0, ivec2(1), v);" },

        { "uniform sampler2D", "int c = sparseTextureLodOffsetARB(t, vec2(0), 0.0, ivec2(1), v);" },
        { "uniform usampler3D", "int c = sparseTextureLodOffsetARB(t, vec3(0), 1.0, ivec3(0), uv);" },
        { "uniform sampler2DShadow", "int c = sparseTextureLodOffsetARB(t, vec3(0), 0.0, ivec2(0), d);" },
        { "uniform isampler2DArray", "int c = sparseTextureLodOffsetARB(t, vec3(0), 0.0, ivec2(0), iv);" },

        { "uniform sampler2D", "int c = sparseTextureGradARB(t, vec2(0), vec2(0), vec2(0), v);" },
        { "uniform isampler3D", "int c = sparseTextureGradARB(t, vec3(0), vec3(0), vec3(0), iv);" },
        { "uniform samplerCube", "int c = sparseTextureGradARB(t, vec3(1), vec3(0), vec3(0), v);" },
        { "uniform sampler2DRect", "int c = sparseTextureGradARB(t, ivec2(1), vec2(0), vec2(0), v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureGradARB(t, vec3(0), vec2(0), vec2(0), d);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGradARB(t, vec3(0), vec2(0), vec2(0), d);" },
        { "uniform samplerCubeShadow", "int c = sparseTextureGradARB(t, vec4(1), vec3(0), vec3(0), d);" },
        { "uniform usampler2DArray", "int c = sparseTextureGradARB(t, vec3(0), vec2(0), vec2(0), uv);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGradARB(t, vec4(0), vec2(0), vec2(0), d);" },
        { "uniform samplerCubeArray", "int c = sparseTextureGradARB(t, vec4(1), vec3(0), vec3(0), v);" },

        { "uniform sampler2D", "int c = sparseTextureGradOffsetARB(t, vec2(0), vec2(0), vec2(0), ivec2(0), v);" },
        { "uniform usampler3D", "int c = sparseTextureGradOffsetARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), uv);" },
        { "uniform sampler2DRect", "int c = sparseTextureGradOffsetARB(t, vec2(0), vec2(0), vec2(0), ivec2(0), v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureGradOffsetARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), d);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGradOffsetARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), d);" },
        { "uniform isampler2DArray", "int c = sparseTextureGradOffsetARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), iv);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGradOffsetARB(t, vec4(0), vec2(0), vec2(0), ivec2(0), d);" },

        { "uniform sampler2D", "int c = sparseTextureGatherARB(t, vec2(0), v);" },
        { "uniform sampler2D", "int c = sparseTextureGatherARB(t, vec2(0), v, 1);" },
        { "uniform isampler2DArray", "int c = sparseTextureGatherARB(t, vec3(0), iv, 2);" },
        { "uniform usamplerCube", "int c = sparseTextureGatherARB(t, vec3(1), uv);" },
        { "uniform samplerCubeArray", "int c = sparseTextureGatherARB(t, vec4(1), v, 3);" },
        { "uniform isampler2DRect", "int c = sparseTextureGatherARB(t, ivec2(0), iv, 0);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGatherARB(t, vec2(0), 0.5, v);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGatherARB(t, vec3(0), 0.5, v);" },
        { "uniform samplerCubeShadow", "int c = sparseTextureGatherARB(t, vec3(1), 0.5, v);" },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureGatherARB(t, vec4(1), 0.5, v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureGatherARB(t, vec2(0), 0.5, v);" },

        { "uniform sampler2D", "int c = sparseTextureGatherOffsetARB(t, vec2(0), ivec2(0), v);" },
        { "uniform isampler2DArray", "int c = sparseTextureGatherOffsetARB(t, vec3(0), ivec2(0), iv, 1);" },
        { "uniform usampler2DRect", "int c = sparseTextureGatherOffsetARB(t, vec2(0), ivec2(0), uv, 2);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGatherOffsetARB(t, vec2(0), 0.5, ivec2(0), v);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGatherOffsetARB(t, vec3(0), 0.5, ivec2(0), v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureGatherOffsetARB(t, vec2(0), 0.5, ivec2(0), v);" },

        { "uniform sampler2D", "int c = sparseTextureGatherOffsetsARB(t, vec2(0), o4, v, 0);" },
        { "uniform usampler2DArray", "int c = sparseTextureGatherOffsetsARB(t, vec3(0), o4, uv);" },
        { "uniform isampler2DRect", "int c = sparseTextureGatherOffsetsARB(t, vec2(0), o4, iv);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGatherOffsetsARB(t, vec2(0), 0.5, o4, v);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGatherOffsetsARB(t, vec3(0), 0.5, o4, v);" },
        { "uniform sampler2DRectShadow", "int c = sparseTextureGatherOffsetsARB(t, vec2(0), 0.5, o4, v);" },

        { "layout(rgba32f) readonly uniform image2D", "int c = sparseImageLoadARB(t, ivec2(0), v);" },
        { "layout(rgba32i) readonly uniform iimage3D", "int c = sparseImageLoadARB(t, ivec3(0), iv);" },
        { "layout(rgba32ui) readonly uniform uimage2DRect", "int c = sparseImageLoadARB(t, ivec2(0), uv);" },
        { "layout(rgba32f) readonly uniform imageCube", "int c = sparseImageLoadARB(t, ivec3(0), v);" },
        { "layout(rgba32i) readonly uniform iimage2DArray", "int c = sparseImageLoadARB(t, ivec3(0), iv);" },
        { "layout(rgba32f) readonly uniform imageCubeArray", "int c = sparseImageLoadARB(t, ivec3(0), v);" },
        { "layout(rgba32f) readonly uniform image2DMS", "int c = sparseImageLoadARB(t, ivec2(0), 1, v);" },
        { "layout(rgba32ui) readonly uniform uimage2DMSArray", "int c = sparseImageLoadARB(t, ivec3(0), 0, uv);" },

        { "uniform sampler2D", "int c = sparseTextureClampARB(t, vec2(0), 1.0, v);" },
        { "uniform sampler2D", "int c = sparseTextureClampARB(t, vec2(0), 1.0, v, 0.5);" },
        { "uniform isampler3D", "int c = sparseTextureClampARB(t, vec3(0), 1, iv);" },
        { "uniform usamplerCube", "int c = sparseTextureClampARB(t, vec3(1), 1.0, uv, 0.5);" },
        { "uniform sampler2DShadow", "int c = sparseTextureClampARB(t, vec3(0), 1.0, d, 0.5);" },
        { "uniform samplerCubeShadow", "int c = sparseTextureClampARB(t, vec4(1), 1.0, d);" },
        { "uniform isampler2DArray", "int c = sparseTextureClampARB(t, vec3(0), 1.0, iv);" },
        { "uniform samplerCubeArray", "int c = sparseTextureClampARB(t, vec4(1), 1.0, v, 0.5);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureClampARB(t, vec4(0), 1.0, d);" },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureClampARB(t, vec4(1), 0.5, 1.0, d);" },

        { "uniform sampler1D", "vec4 r = textureClampARB(t, 0.5, 1.0);" },
        { "uniform isampler2D", "ivec4 r = textureClampARB(t, vec2(0), 1.0, 0.5);" },
        { "uniform usampler3D", "uvec4 r = textureClampARB(t, vec3(0), 1.0);" },
        { "uniform samplerCube", "vec4 r = textureClampARB(t, vec3(1), 1.0);" },
        { "uniform sampler1DShadow", "float r = textureClampARB(t, vec3(0), 1.0, 0.5);" },
        { "uniform sampler2DShadow", "float r = textureClampARB(t, vec3(0), 1.0);" },
        { "uniform samplerCubeShadow", "float r = textureClampARB(t, vec4(1), 1.0);" },
        { "uniform isampler1DArray", "ivec4 r = textureClampARB(t, vec2(0), 1.0);" },
        { "uniform sampler2DArray", "vec4 r = textureClampARB(t, vec3(0), 1.0, 0.5);" },
        { "uniform usamplerCubeArray", "uvec4 r = textureClampARB(t, vec4(1), 1.0);" },
        { "uniform sampler1DArrayShadow", "float r = textureClampARB(t, vec3(0), 1.0);" },
        { "uniform sampler2DArrayShadow", "float r = textureClampARB(t, vec4(0), 1.0);" },
        { "uniform samplerCubeArrayShadow", "float r = textureClampARB(t, vec4(1), 0.5, 1.0);" },

        { "uniform sampler2D", "int c = sparseTextureOffsetClampARB(t, vec2(0), ivec2(0), 1.0, v, 0.5);" },
        { "uniform usampler3D", "int c = sparseTextureOffsetClampARB(t, vec3(0), ivec3(0), 1.0, uv);" },
        { "uniform sampler2DShadow", "int c = sparseTextureOffsetClampARB(t, vec3(0), ivec2(0), 1.0, d);" },
        { "uniform isampler2DArray", "int c = sparseTextureOffsetClampARB(t, vec3(0), ivec2(0), 1.0, iv, 0.5);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureOffsetClampARB(t, vec4(0), ivec2(0), 1.0, d);" },

        { "uniform sampler1D", "vec4 r = textureOffsetClampARB(t, 0.5, 1, 1.0);" },
        { "uniform isampler2D", "ivec4 r = textureOffsetClampARB(t, vec2(0), ivec2(1), 1.0, 0.5);" },
        { "uniform sampler3D", "vec4 r = textureOffsetClampARB(t, vec3(0), ivec3(1), 1.0);" },
        { "uniform sampler1DShadow", "float r = textureOffsetClampARB(t, vec3(0), 1, 1.0);" },
        { "uniform sampler2DShadow", "float r = textureOffsetClampARB(t, vec3(0), ivec2(1), 1.0, 0.5);" },
        { "uniform usampler1DArray", "uvec4 r = textureOffsetClampARB(t, vec2(0), 1, 1.0);" },
        { "uniform sampler2DArray", "vec4 r = textureOffsetClampARB(t, vec3(0), ivec2(1), 1.0);" },
        { "uniform sampler1DArrayShadow", "float r = textureOffsetClampARB(t, vec3(0), 1, 1.0);" },
        { "uniform sampler2DArrayShadow", "float r = textureOffsetClampARB(t, vec4(0), ivec2(1), 1.0);" },

        { "uniform sampler2D", "int c = sparseTextureGradClampARB(t, vec2(0), vec2(0), vec2(0), 1.0, v);" },
        { "uniform isampler3D", "int c = sparseTextureGradClampARB(t, vec3(0), vec3(0), vec3(0), 1.0, iv);" },
        { "uniform samplerCube", "int c = sparseTextureGradClampARB(t, vec3(1), vec3(0), vec3(0), 1.0, v);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGradClampARB(t, vec3(0), vec2(0), vec2(0), 1.0, d);" },
        { "uniform samplerCubeShadow", "int c = sparseTextureGradClampARB(t, vec4(1), vec3(0), vec3(0), 1.0, d);" },
        { "uniform usampler2DArray", "int c = sparseTextureGradClampARB(t, vec3(0), vec2(0), vec2(0), 1.0, uv);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGradClampARB(t, vec4(0), vec2(0), vec2(0), 1.0, d);" },
        { "uniform samplerCubeArray", "int c = sparseTextureGradClampARB(t, vec4(1), vec3(0), vec3(0), 1.0, v);" },

        { "uniform sampler1D", "vec4 r = textureGradClampARB(t, 0.5, 0.0, 0.0, 1.0);" },
        { "uniform sampler2D", "vec4 r = textureGradClampARB(t, vec2(0), vec2(0), vec2(0), 1.0);" },
        { "uniform isampler3D", "ivec4 r = textureGradClampARB(t, vec3(0), vec3(0), vec3(0), 1.0);" },
        { "uniform samplerCube", "vec4 r = textureGradClampARB(t, vec3(1), vec3(0), vec3(0), 1.0);" },
        { "uniform sampler1DShadow", "float r = textureGradClampARB(t, vec3(0), 0.0, 0.0, 1.0);" },
        { "uniform sampler2DShadow", "float r = textureGradClampARB(t, vec3(0), vec2(0), vec2(0), 1.0);" },
        { "uniform samplerCubeShadow", "float r = textureGradClampARB(t, vec4(1), vec3(0), vec3(0), 1.0);" },
        { "uniform sampler1DArray", "vec4 r = textureGradClampARB(t, vec2(0), float(0), float(0), 0);" },
        { "uniform usampler2DArray", "uvec4 r = textureGradClampARB(t, vec3(0), vec2(0), vec2(0), 1.0);" },
        { "uniform sampler1DArrayShadow", "float r = textureGradClampARB(t, vec3(0), 0.0, 0.0, 1.0);" },
        { "uniform sampler2DArrayShadow", "float r = textureGradClampARB(t, vec4(0), vec2(0), vec2(0), 1.0);" },
        { "uniform samplerCubeArray", "vec4 r = textureGradClampARB(t, vec4(1), vec3(0), vec3(0), 1.0);" },

        { "uniform sampler2D", "int c = sparseTextureGradOffsetClampARB(t, vec2(0), vec2(0), vec2(0), ivec2(0), 1.0, v);" },
        { "uniform usampler3D", "int c = sparseTextureGradOffsetClampARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), 1.0, uv);" },
        { "uniform sampler2DShadow", "int c = sparseTextureGradOffsetClampARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), 1.0, d);" },
        { "uniform isampler2DArray", "int c = sparseTextureGradOffsetClampARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), 1.0, iv);" },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureGradOffsetClampARB(t, vec4(0), vec2(0), vec2(0), ivec2(0), 1.0, d);" },

        { "uniform sampler1D", "vec4 r = textureGradOffsetClampARB(t, 0.5, 0.0, 0.0, 1, 1.0);" },
        { "uniform isampler2D", "ivec4 r = textureGradOffsetClampARB(t, vec2(0), vec2(0), vec2(0), ivec2(0), 1.0);" },
        { "uniform sampler3D", "vec4 r = textureGradOffsetClampARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), 1.0);" },
        { "uniform sampler1DShadow", "float r = textureGradOffsetClampARB(t, vec3(0), 0.0, 0.0, 1, 1.0);" },
        { "uniform sampler2DShadow", "float r = textureGradOffsetClampARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), 1.0);" },
        { "uniform usampler1DArray", "uvec4 r = textureGradOffsetClampARB(t, vec2(0), 0.0, 0.0, 1, 1.0);" },
        { "uniform sampler2DArray", "vec4 r = textureGradOffsetClampARB(t, vec3(0), vec2(0), vec2(0), ivec2(0), 1.0);" },
        { "uniform sampler1DArrayShadow", "float r = textureGradOffsetClampARB(t, vec3(0), 0.0, 0.0, 1, 1.0);" },
        { "uniform sampler2DArrayShadow", "float r = textureGradOffsetClampARB(t, vec4(0), vec2(0), vec2(0), ivec2(0), 1.0);" },
    };
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        char label[256];
        analyze_sparse_case(good[i].decl, good[i].stmt, MGL_STAGE_FRAGMENT);
        snprintf(label, sizeof label, "accepted: %s / %s", good[i].decl,
                 good[i].stmt);
        CHECK(error_count == 0, label);
        if (error_count != 0) {
            printf("    first error: %s\n", errors[0].message);
        }
        teardown();
    }

    /* Bias-free overloads are not stage-restricted; the CTS lookup tests
     * call them from compute shaders. */
    static const struct {
        const char *decl;
        const char *stmt;
    } good_vs[] = {
        { "uniform sampler2D", "int c = sparseTextureARB(t, vec2(0), v);" },
        { "uniform sampler2D", "int c = sparseTextureClampARB(t, vec2(0), 1.0, v);" },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureARB(t, vec4(1), 0.5, d);" },
        { "uniform samplerCube", "vec4 r = textureClampARB(t, vec3(1), 1.0);" },
    };
    for (size_t i = 0; i < sizeof(good_vs) / sizeof(good_vs[0]); i++) {
        char label[256];
        analyze_sparse_case(good_vs[i].decl, good_vs[i].stmt,
                            MGL_STAGE_VERTEX);
        snprintf(label, sizeof label, "accepted in VS: %s", good_vs[i].stmt);
        CHECK(error_count == 0, label);
        teardown();
    }

    static const struct {
        const char *decl;
        const char *stmt;
        const char *fn;
        int stage;
    } bad[] = {
        /* sparseTexelFetchARB: 2D / 3D / rect / 2D-array / MS only. */
        { "uniform samplerCube", "int c = sparseTexelFetchARB(t, ivec3(0), 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArray", "int c = sparseTexelFetchARB(t, ivec4(0), 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler1D", "int c = sparseTexelFetchARB(t, 0, 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerBuffer", "int c = sparseTexelFetchARB(t, 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DShadow", "int c = sparseTexelFetchARB(t, ivec2(0), 0, d);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTexelFetchARB(t, vec2(0), 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTexelFetchARB(t, ivec2(0), v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "int c = sparseTexelFetchARB(t, ivec2(0), 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform isampler2D", "int c = sparseTexelFetchARB(t, ivec2(0), 0, v);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTexelFetchARB(t, ivec2(0), 0, d);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTexelFetchARB(t, ivec2(0), v, 0);", "sparseTexelFetchARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DMS", "int c = sparseTexelFetchOffsetARB(t, ivec2(0), 0, ivec2(0), v);", "sparseTexelFetchOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTexelFetchOffsetARB(t, ivec3(0), 0, ivec3(0), v);", "sparseTexelFetchOffsetARB", MGL_STAGE_FRAGMENT },

        /* Gather: 2D / 2D-array / cube / cube-array / rect only. */
        { "uniform sampler1D", "int c = sparseTextureGatherARB(t, 0.5, v);", "sparseTextureGatherARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler3D", "int c = sparseTextureGatherARB(t, vec3(0), v);", "sparseTextureGatherARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DShadow", "int c = sparseTextureGatherARB(t, vec2(0), 0.5, d);", "sparseTextureGatherARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureGatherARB(t, vec2(0), v, 0.5);", "sparseTextureGatherARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DShadow", "int c = sparseTextureGatherARB(t, vec2(0), v, 0);", "sparseTextureGatherARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTextureGatherOffsetARB(t, vec3(0), ivec2(0), v);", "sparseTextureGatherOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArray", "int c = sparseTextureGatherOffsetsARB(t, vec4(0), o4, v);", "sparseTextureGatherOffsetsARB", MGL_STAGE_FRAGMENT },

        /* No sparse variants for 1D, 1D-array, buffer or multisample
         * lookups; per-sampler coordinate sizes, bias and argument order. */
        { "uniform sampler1D", "int c = sparseTextureARB(t, 0.5, v);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler1DArray", "int c = sparseTextureARB(t, vec2(0), v);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler1DShadow", "int c = sparseTextureARB(t, vec3(0), d);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DMS", "int c = sparseTextureARB(t, vec2(0), v);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureARB(t, vec3(0), v);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureARB(t, vec4(0), d, 1.0);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "int c = sparseTextureARB(t, vec2(0), v, 1.0);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureARB(t, vec4(0), 0.5, v);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureARB(t, vec2(0), v, 1.0);", "sparseTextureARB", MGL_STAGE_VERTEX },
        { "uniform sampler2D", "int c = sparseTextureARB(t, vec2(0), uv);", "sparseTextureARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "int c = sparseTextureLodARB(t, vec2(0), 0.0, v);", "sparseTextureLodARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureLodARB(t, vec4(0), 0.0, d);", "sparseTextureLodARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeShadow", "int c = sparseTextureLodARB(t, vec4(0), 0.0, d);", "sparseTextureLodARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureLodARB(t, vec2(0), v, 0.0);", "sparseTextureLodARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTextureOffsetARB(t, vec3(0), ivec3(0), v);", "sparseTextureOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureOffsetARB(t, vec2(0), ivec3(0), v);", "sparseTextureOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRectShadow", "int c = sparseTextureOffsetARB(t, vec3(0), ivec2(0), d, 1.0);", "sparseTextureOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureOffsetARB(t, vec2(0), ivec2(0), v, 1.0);", "sparseTextureOffsetARB", MGL_STAGE_VERTEX },
        { "uniform samplerCube", "int c = sparseTextureLodOffsetARB(t, vec3(0), 0.0, ivec3(0), v);", "sparseTextureLodOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DArrayShadow", "int c = sparseTextureLodOffsetARB(t, vec4(0), 0.0, ivec2(0), d);", "sparseTextureLodOffsetARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DMS", "int c = sparseTextureGradARB(t, vec2(0), vec2(0), vec2(0), v);", "sparseTextureGradARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureGradARB(t, vec4(0), vec3(0), vec3(0), d);", "sparseTextureGradARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureGradARB(t, vec2(0), vec3(0), vec3(0), v);", "sparseTextureGradARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTextureGradOffsetARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), v);", "sparseTextureGradOffsetARB", MGL_STAGE_FRAGMENT },

        /* sparseImageLoadARB: no 1D, buffer or 1D-array images. */
        { "layout(rgba32f) readonly uniform image1D", "int c = sparseImageLoadARB(t, 0, v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },
        { "layout(rgba32f) readonly uniform imageBuffer", "int c = sparseImageLoadARB(t, 0, v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },
        { "layout(rgba32f) readonly uniform image1DArray", "int c = sparseImageLoadARB(t, ivec2(0), v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },
        { "layout(rgba32f) readonly uniform image2D", "int c = sparseImageLoadARB(t, ivec3(0), v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },
        { "layout(rgba32i) readonly uniform iimage2D", "int c = sparseImageLoadARB(t, ivec2(0), v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },
        { "layout(rgba32f) readonly uniform image2DMS", "int c = sparseImageLoadARB(t, ivec2(0), v);", "sparseImageLoadARB", MGL_STAGE_FRAGMENT },

        { "uniform sampler2D", "bool r = sparseTexelsResidentARB(vec2(0));", "sparseTexelsResidentARB", MGL_STAGE_FRAGMENT },

        /* Clamp: no rect, multisample or buffer overloads. */
        { "uniform sampler2DRect", "int c = sparseTextureClampARB(t, vec2(0), 1.0, v);", "sparseTextureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler1D", "int c = sparseTextureClampARB(t, 0.5, 1.0, v);", "sparseTextureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureClampARB(t, vec2(0), v, 1.0);", "sparseTextureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureClampARB(t, vec4(0), 1.0, d);", "sparseTextureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureClampARB(t, vec2(0), 1.0, v, 0.5);", "sparseTextureClampARB", MGL_STAGE_VERTEX },
        { "uniform sampler2DRect", "vec4 r = textureClampARB(t, vec2(0), 1.0);", "textureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DMS", "vec4 r = textureClampARB(t, vec2(0), 1.0);", "textureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerBuffer", "vec4 r = textureClampARB(t, 0.5, 1.0);", "textureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DArrayShadow", "float r = textureClampARB(t, vec4(0), 1.0, 0.5);", "textureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "vec4 r = textureClampARB(t, vec3(0), 1.0);", "textureClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "vec4 r = textureClampARB(t, vec2(0), 1.0, 0.5);", "textureClampARB", MGL_STAGE_VERTEX },
        { "uniform samplerCube", "vec4 r = textureOffsetClampARB(t, vec3(0), ivec3(0), 1.0);", "textureOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "vec4 r = textureOffsetClampARB(t, vec2(0), ivec2(0), 1.0);", "textureOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTextureOffsetClampARB(t, vec3(0), ivec3(0), 1.0, v);", "sparseTextureOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler1D", "int c = sparseTextureOffsetClampARB(t, 0.5, 0, 1.0, v);", "sparseTextureOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "vec4 r = textureGradClampARB(t, vec2(0), vec2(0), vec2(0), 1.0);", "textureGradClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArrayShadow", "float r = textureGradClampARB(t, vec4(0), vec3(0), vec3(0), 1.0);", "textureGradClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2DRect", "int c = sparseTextureGradClampARB(t, vec2(0), vec2(0), vec2(0), 1.0, v);", "sparseTextureGradClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCubeArrayShadow", "int c = sparseTextureGradClampARB(t, vec4(0), vec3(0), vec3(0), 1.0, d);", "sparseTextureGradClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "vec4 r = textureGradOffsetClampARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), 1.0);", "textureGradOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform samplerCube", "int c = sparseTextureGradOffsetClampARB(t, vec3(0), vec3(0), vec3(0), ivec3(0), 1.0, v);", "sparseTextureGradOffsetClampARB", MGL_STAGE_FRAGMENT },
        { "uniform sampler2D", "int c = sparseTextureGradOffsetClampARB(t, vec2(0), vec2(0), vec2(0), ivec2(0), 1.0, uv);", "sparseTextureGradOffsetClampARB", MGL_STAGE_FRAGMENT },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char want[128];
        char label[256];
        analyze_sparse_case(bad[i].decl, bad[i].stmt, bad[i].stage);
        snprintf(want, sizeof want, "no matching overload of builtin '%s'",
                 bad[i].fn);
        snprintf(label, sizeof label, "rejected%s: %s / %s",
                 bad[i].stage == MGL_STAGE_VERTEX ? " in VS" : "",
                 bad[i].decl, bad[i].stmt);
        CHECK(error_count >= 1 && has_error(want), label);
        teardown();
    }

    /* Names outside the two extensions are not builtins. */
    static const char *const unknown[] = {
        "int c = sparseTextureProjARB(t, vec3(0), v);",
        "vec4 r = textureProjClampARB(t, vec3(0), 1.0);",
        "vec4 r = textureLodClampARB(t, vec2(0), 0.0, 1.0);",
    };
    for (size_t i = 0; i < sizeof(unknown) / sizeof(unknown[0]); i++) {
        char label[256];
        analyze_sparse_case("uniform sampler2D", unknown[i],
                            MGL_STAGE_FRAGMENT);
        snprintf(label, sizeof label, "undeclared: %s", unknown[i]);
        CHECK(has_error("call to undeclared function"), label);
        teardown();
    }
}

static int try_compile(const char *src, int stage)
{
    MGLTranslationUnit *tu = mglGLSLParse(src, strlen(src));
    if (!tu)
        return 0;
    if (tu->error) {
        mglGLSLTranslationUnitDestroy(tu);
        return 0;
    }
    memset(&module, 0, sizeof(module));
    errors = NULL;
    error_count = 0;
    mglGLSLSemanticCheck(tu, stage, &module, &errors, &error_count);
    int ok = (error_count == 0);
    mglGLSLTranslationUnitDestroy(tu);
    teardown();
    return ok;
}

static void test_version_keywords(void)
{
    /* 1. Desktop 1.40 / 1.50 / 3.30 / 4.00 / 4.10: packed, row_major,
     * image*Shadow rejected. */
    static const char *const res_330[] = {
        "packed", "row_major",
        "image1DShadow", "image2DShadow",
        "image1DArrayShadow", "image2DArrayShadow",
    };
    for (size_t i = 0; i < sizeof(res_330) / sizeof(res_330[0]); i++) {
        char buf[256], label[128];
        snprintf(buf, sizeof(buf),
                 "#version 330\nvoid main() { float %s = 1.0; }\n",
                 res_330[i]);
        snprintf(label, sizeof(label), "GLSL 330 rejects %s", res_330[i]);
        CHECK(!try_compile(buf, MGL_STAGE_VERTEX), label);
    }
    CHECK(!try_compile("#version 140\nvoid main() { float packed = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 140 rejects packed");
    CHECK(!try_compile("#version 150\nvoid main() { float row_major = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 150 rejects row_major");
    CHECK(!try_compile("#version 410\nvoid main() { float image1DShadow = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 410 rejects image1DShadow");

    /* 2. Desktop 3.30 allows buffer, shared, precise, sample, patch,
     * subroutine, dmat2 (including usage in assignments & struct names). */
    CHECK(try_compile("#version 330\n"
                      "struct buffer { float x; };\n"
                      "void main() {\n"
                      "    buffer b;\n"
                      "    float shared = 1.0;\n"
                      "    float precise = 1.0;\n"
                      "    precise = 2.0;\n"
                      "    float sample = 1.0;\n"
                      "    float patch = 1.0;\n"
                      "    float subroutine = 1.0;\n"
                      "    float dmat2 = 1.0;\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "GLSL 330 allows future keywords as identifiers");
    CHECK(!try_compile("#version 400\nvoid main() { float sample = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 400 rejects sample");
    CHECK(!try_compile("#version 400\nvoid main() { float patch = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 400 rejects patch");
    CHECK(!try_compile("#version 400\nvoid main() { float subroutine = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 400 rejects subroutine");
    CHECK(!try_compile("#version 400\nvoid main() { float dmat2 = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 400 rejects dmat2");

    CHECK(!try_compile("#version 400\nvoid main() { float precise = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 400 rejects precise");

    /* 3. Desktop 4.20 / 4.30: image*Shadow allowed (var & struct),
     * packed/row_major still rejected; buffer/shared flip at 4.30. */
    CHECK(try_compile("#version 420\n"
                      "struct image1DShadow { float x; };\n"
                      "void main() {\n"
                      "    image1DShadow s;\n"
                      "    float image2DShadow = 1.0;\n"
                      "    float image1DArrayShadow = 1.0;\n"
                      "    float image2DArrayShadow = 1.0;\n"
                      "    float buffer = 1.0;\n"
                      "    float shared = 1.0;\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "GLSL 420 allows image*Shadow and buffer/shared");
    CHECK(!try_compile("#version 420\nvoid main() { float packed = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 420 rejects packed");
    CHECK(!try_compile("#version 430\nvoid main() { float row_major = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 430 rejects row_major");
    CHECK(!try_compile("#version 430\nvoid main() { float buffer = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 430 rejects buffer");
    CHECK(!try_compile("#version 430\nvoid main() { float shared = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 430 rejects shared");
    CHECK(!try_compile("#version 430\nvoid main() { float precise = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "GLSL 430 rejects precise");

    /* 4. Desktop 4.40 / 4.50 / 4.60: packed and row_major allowed. */
    CHECK(try_compile("#version 440\nvoid main() { float packed = 1.0; float row_major = 2.0; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 440 allows packed and row_major");
    CHECK(try_compile("#version 460\nvoid main() { float packed = 1.0; float row_major = 2.0; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 460 allows packed and row_major");

    /* 5. ES 1.00 (#version 100 and omitted #version). */
    CHECK(!try_compile("precision mediump float;\nvoid main() { float packed = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 1.00 (no #version) rejects packed");
    CHECK(!try_compile("precision mediump float;\nvoid main() { float flat = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 1.00 (no #version) rejects flat");
    CHECK(!try_compile("precision mediump float;\nvoid main() { float superp = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 1.00 (no #version) rejects superp");
    CHECK(!try_compile("#version 100\nprecision mediump float;\nvoid main() { float gl_Invalid = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 1.00 rejects gl_Invalid");
    CHECK(try_compile("precision mediump float;\n"
                      "void main() {\n"
                      "    float uint = 1.0;\n"
                      "    float layout = 1.0;\n"
                      "    float buffer = 1.0;\n"
                      "    float image1DShadow = 1.0;\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "ES 1.00 (no #version) allows uint/layout/buffer/image1DShadow");

    /* 6. ES 3.00. */
    CHECK(try_compile("#version 300 es\n"
                      "precision mediump float;\n"
                      "void main() {\n"
                      "    float image1DShadow = 1.0;\n"
                      "    float image2DShadow = 1.0;\n"
                      "    float image1DArrayShadow = 1.0;\n"
                      "    float image2DArrayShadow = 1.0;\n"
                      "    float packed = 1.0;\n"
                      "    float row_major = 1.0;\n"
                      "    float buffer = 1.0;\n"
                      "    float shared = 1.0;\n"
                      "    float precise = 1.0;\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "ES 3.00 allows image*Shadow, packed, row_major, buffer, shared, precise");
    static const char *const res_es300[] = {
        "sample", "patch", "subroutine", "atomic_uint",
        "readonly", "writeonly", "coherent", "restrict", "gl_Invalid",
    };
    for (size_t i = 0; i < sizeof(res_es300) / sizeof(res_es300[0]); i++) {
        char buf[256], label[128];
        snprintf(buf, sizeof(buf),
                 "#version 300 es\nprecision mediump float;\nvoid main() { float %s = 1.0; }\n",
                 res_es300[i]);
        snprintf(label, sizeof(label), "ES 3.00 rejects %s", res_es300[i]);
        CHECK(!try_compile(buf, MGL_STAGE_FRAGMENT), label);
    }

    /* 7. ES 3.10. */
    CHECK(try_compile("#version 310 es\n"
                      "precision mediump float;\n"
                      "void main() {\n"
                      "    float image1DShadow = 1.0;\n"
                      "    float packed = 1.0;\n"
                      "    float row_major = 1.0;\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "ES 3.10 allows image1DShadow, packed, row_major");
    CHECK(!try_compile("#version 310 es\nprecision mediump float;\nvoid main() { float atomic_uint = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.10 rejects atomic_uint");
    CHECK(!try_compile("#version 310 es\nprecision mediump float;\nvoid main() { float precise = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.10 rejects precise");
    CHECK(!try_compile("#version 310 es\nprecision mediump float;\nvoid main() { float dmat2 = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.10 rejects dmat2");
    CHECK(!try_compile("#version 310 es\nprecision mediump float;\nvoid main() { float imageCubeArray = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.10 rejects imageCubeArray");

    /* 8. ES 3.20. */
    CHECK(try_compile("#version 320 es\n"
                      "precision mediump float;\n"
                      "void main() {\n"
                      "    float image1DShadow = 1.0;\n"
                      "    float packed = 1.0;\n"
                      "    float row_major = 1.0;\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "ES 3.20 allows image1DShadow, packed, row_major");
    CHECK(!try_compile("#version 320 es\nprecision mediump float;\nvoid main() { float precise = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.20 rejects precise");
    CHECK(!try_compile("#version 320 es\nprecision mediump float;\nvoid main() { float sample = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.20 rejects sample");
    CHECK(!try_compile("#version 320 es\nprecision mediump float;\nvoid main() { float patch = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.20 rejects patch");
    CHECK(!try_compile("#version 320 es\nprecision mediump float;\nvoid main() { float subroutine = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "ES 3.20 rejects subroutine");

    /* 9. Extension unlocking. */
    CHECK(try_compile("#version 330\n"
                      "#extension GL_ARB_gpu_shader_fp64 : enable\n"
                      "void main() { double x = 1.0lf; dmat2 m; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 330 + GL_ARB_gpu_shader_fp64 enables double/dmat2");
    CHECK(try_compile("#version 450\n"
                      "void main() { float int64_t = 1.0; float uint64_t = 2.0; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 450 without int64 ext allows int64_t/uint64_t as identifiers");
    CHECK(try_compile("#version 450\n"
                      "#extension GL_ARB_gpu_shader_int64 : enable\n"
                      "void main() { int64_t a = 0L; uint64_t b = 0UL; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 450 + GL_ARB_gpu_shader_int64 enables int64_t/uint64_t");

    /* 10. User struct names starting with image/sampler. */
    CHECK(try_compile("#version 450\n"
                      "struct imageData { float x; };\n"
                      "struct samplerInfo { float y; };\n"
                      "void main() { imageData d; samplerInfo s; }\n",
                      MGL_STAGE_VERTEX),
          "GLSL 450 allows user structs starting with image/sampler");
    CHECK(try_compile("#version 300 es\n"
                      "precision mediump float;\n"
                      "struct imageData { float x; };\n"
                      "void main() { imageData d; }\n",
                      MGL_STAGE_FRAGMENT),
          "ES 3.00 allows user struct starting with image");

    /* 11. Comma-separated struct member with reserved word. */
    CHECK(!try_compile("#version 330\n"
                       "struct S { vec4 a, packed; };\n"
                       "void main() {}\n",
                       MGL_STAGE_VERTEX),
          "GLSL 330 rejects reserved comma-separated struct member");

    /* 12. gl_ prefix rules across scopes vs legitimate redeclarations. */
    CHECK(!try_compile("#version 450\nfloat gl_Invalid;\nvoid main() {}\n",
                       MGL_STAGE_VERTEX),
          "gl_Invalid rejected at global scope");
    CHECK(!try_compile("#version 450\nvoid gl_Invalid() {}\nvoid main() {}\n",
                       MGL_STAGE_VERTEX),
          "gl_Invalid rejected as function name");
    CHECK(!try_compile("#version 450\nvoid f(float gl_Invalid) {}\nvoid main() {}\n",
                       MGL_STAGE_VERTEX),
          "gl_Invalid rejected as function parameter");
    CHECK(!try_compile("#version 450\nvoid main() { float gl_Position = 1.0; }\n",
                       MGL_STAGE_VERTEX),
          "gl_Position rejected as local variable");
    CHECK(!try_compile("#version 450\nstruct S { float gl_Position; };\nvoid main() {}\n",
                       MGL_STAGE_VERTEX),
          "gl_Position rejected as user struct member");
    CHECK(try_compile("#version 450\n"
                      "out gl_PerVertex { vec4 gl_Position; float gl_PointSize; };\n"
                      "void main() { gl_Position = vec4(0.0); }\n",
                      MGL_STAGE_VERTEX),
          "gl_PerVertex redeclaration still allowed");
    CHECK(try_compile("#version 450\n"
                      "out float gl_FragDepth;\n"
                      "void main() { gl_FragDepth = 0.5; }\n",
                      MGL_STAGE_FRAGMENT),
          "gl_FragDepth redeclaration still allowed");

    /* gl_ClipVertex and gl_ClipDistance mutual exclusion (GLSL §7.1). */
    CHECK(!try_compile("#version 150\n"
                       "void main() {\n"
                       "    gl_ClipDistance[0] = 0.0;\n"
                       "    gl_ClipVertex = vec4(0.0);\n"
                       "    gl_Position = vec4(1.0);\n"
                       "}\n",
                       MGL_STAGE_VERTEX),
          "gl_ClipVertex + gl_ClipDistance rejected in VS");
    CHECK(try_compile("#version 150\n"
                      "void main() {\n"
                      "    gl_ClipDistance[0] = 0.0;\n"
                      "    gl_Position = vec4(1.0);\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "gl_ClipDistance-only still allowed in VS");
}

static void test_fp64_builtins(void)
{
    CHECK(try_compile("#version 450 core\n"
                      "void main() {\n"
                      "    double d = 1.5;\n"
                      "    dvec2 d2 = dvec2(1.0, 2.0);\n"
                      "    dvec3 d3 = dvec3(1.0, 2.0, 3.0);\n"
                      "    dvec4 d4 = dvec4(1.0, 2.0, 3.0, 4.0);\n"
                      "    double ip;\n"
                      "    dvec2 ip2;\n"
                      "    int e;\n"
                      "    ivec2 e2;\n"
                      "    d = abs(d) + sign(d) + floor(d) + trunc(d) + round(d) +\n"
                      "        roundEven(d) + ceil(d) + fract(d) + sqrt(d) +\n"
                      "        inversesqrt(d) + mod(d, 0.5) + modf(d, ip) +\n"
                      "        min(d, 1.0) + max(d, 1.0) + clamp(d, 0.0, 2.0) +\n"
                      "        mix(d, 2.0, 0.5) + mix(d, 2.0, true) +\n"
                      "        step(0.5, d) + smoothstep(0.0, 1.0, d) +\n"
                      "        fma(d, d, 1.0) + frexp(d, e) + ldexp(d, e);\n"
                      "    d2 = abs(d2) + mod(d2, 0.5) + modf(d2, ip2) +\n"
                      "         min(d2, 1.0) + max(d2, 1.0) + clamp(d2, 0.0, 2.0) +\n"
                      "         mix(d2, dvec2(2.0), 0.5) + mix(d2, dvec2(2.0), bvec2(true, false)) +\n"
                      "         step(0.5, d2) + smoothstep(0.0, 1.0, d2) +\n"
                      "         fma(d2, d2, d2) + frexp(d2, e2) + ldexp(d2, e2) +\n"
                      "         normalize(d2) + reflect(d2, d2) + refract(d2, d2, 0.5) +\n"
                      "         faceforward(d2, d2, d2);\n"
                      "    d = length(d3) + distance(d3, d3) + dot(d3, d3);\n"
                      "    d3 = cross(d3, d3);\n"
                      "    bvec4 b4 = lessThan(d4, d4);\n"
                      "    b4 = bvec4(lessThanEqual(d4, d4)) || b4;\n"
                      "    b4 = greaterThan(d4, d4);\n"
                      "    b4 = greaterThanEqual(d4, d4);\n"
                      "    b4 = equal(d4, d4);\n"
                      "    b4 = notEqual(d4, d4);\n"
                      "    bvec2 bn = isnan(d2);\n"
                      "    bn = isinf(d2);\n"
                      "    dmat2 m2 = dmat2(1.0);\n"
                      "    dmat3 m3 = dmat3(1.0);\n"
                      "    dmat4 m4 = dmat4(1.0);\n"
                      "    dmat2x3 m23 = dmat2x3(1.0);\n"
                      "    dmat3x2 m32 = transpose(m23);\n"
                      "    m2 = inverse(matrixCompMult(transpose(m2), m2));\n"
                      "    m3 = inverse(matrixCompMult(transpose(m3), m3));\n"
                      "    m4 = inverse(matrixCompMult(transpose(m4), m4));\n"
                      "    m23 = matrixCompMult(m23, transpose(m32));\n"
                      "    d = determinant(m2) + determinant(m3) + determinant(m4);\n"
                      "    dmat3x2 od32 = outerProduct(d2, d3);\n"
                      "    dmat2x4 od24 = outerProduct(d4, d2);\n"
                      "    mat3x2 of32 = outerProduct(vec2(1.0), vec3(1.0));\n"
                      "    mat2x4 of24 = outerProduct(vec4(1.0), vec2(1.0));\n"
                      "    gl_Position = vec4(float(d), float(od32[0][0] + od24[0][0]),\n"
                      "                       float(of32[0][0] + of24[0][0]),\n"
                      "                       (b4.x && bn.x) ? 1.0 : 0.0);\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "FP64 builtins and non-square outerProduct type-check");
    CHECK(!try_compile("#version 450 core\n"
                       "void main() {\n"
                       "    dmat2x3 m = outerProduct(dvec2(1.0), dvec3(1.0));\n"
                       "    gl_Position = vec4(float(m[0][0]));\n"
                       "}\n",
                       MGL_STAGE_VERTEX),
          "outerProduct(dvec2, dvec3) is dmat3x2, not dmat2x3");
    CHECK(!try_compile("#version 450 core\n"
                       "void main() {\n"
                       "    dvec2 ip;\n"
                       "    double r = modf(1.0, ip);\n"
                       "    gl_Position = vec4(float(r));\n"
                       "}\n",
                       MGL_STAGE_VERTEX),
          "modf rejects mismatched genDType dimensions");
    CHECK(!try_compile("#version 450 core\n"
                       "out double o;\n"
                       "void main() { o = 1.0; }\n",
                       MGL_STAGE_FRAGMENT),
          "FS rejects out double");
    CHECK(!try_compile("#version 450 core\n"
                       "out dvec2 o;\n"
                       "void main() { o = dvec2(1.0); }\n",
                       MGL_STAGE_FRAGMENT),
          "FS rejects out dvec2");
    CHECK(!try_compile("#version 450 core\n"
                       "in double x;\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(float(x)); }\n",
                       MGL_STAGE_FRAGMENT),
          "FS rejects non-flat in double");
    CHECK(!try_compile("#version 450 core\n"
                       "in dmat2 m;\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(float(m[0][0])); }\n",
                       MGL_STAGE_FRAGMENT),
          "FS rejects non-flat in dmat2");
    CHECK(!try_compile("#version 450 core\n"
                       "in Block { double x; } b;\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(float(b.x)); }\n",
                       MGL_STAGE_FRAGMENT),
          "FS rejects non-flat double in interface block");
    CHECK(try_compile("#version 450 core\n"
                      "flat in double x;\n"
                      "out vec4 o;\n"
                      "void main() { o = vec4(float(x)); }\n",
                      MGL_STAGE_FRAGMENT),
          "FS accepts flat in double");
    CHECK(try_compile("#version 450 core\n"
                      "in Block { flat double x; } b;\n"
                      "out vec4 o;\n"
                      "void main() { o = vec4(float(b.x)); }\n",
                      MGL_STAGE_FRAGMENT),
          "FS accepts flat double in interface block");
}

static void test_amd_trinary_minmax(void)
{
    CHECK(try_compile("#version 450 core\n"
                      "#extension GL_AMD_shader_trinary_minmax : enable\n"
                      "out vec4 o;\n"
                      "void main() {\n"
                      "  float f = min3(1.0, 2.0, 3.0) + max3(1.0, 2.0, 3.0) + mid3(1.0, 2.0, 3.0);\n"
                      "  vec3 v = min3(vec3(1.0), vec3(2.0), vec3(3.0)) +\n"
                      "           max3(vec3(1.0), vec3(2.0), vec3(3.0)) +\n"
                      "           mid3(vec3(1.0), vec3(2.0), vec3(3.0));\n"
                      "  int i = min3(1, 2, 3) + max3(1, 2, 3) + mid3(1, 2, 3);\n"
                      "  ivec2 iv = min3(ivec2(1), ivec2(2), ivec2(3)) +\n"
                      "             max3(ivec2(1), ivec2(2), ivec2(3)) +\n"
                      "             mid3(ivec2(1), ivec2(2), ivec2(3));\n"
                      "  uint u = min3(1u, 2u, 3u) + max3(1u, 2u, 3u) + mid3(1u, 2u, 3u);\n"
                      "  uvec4 uv = min3(uvec4(1u), uvec4(2u), uvec4(3u)) +\n"
                      "             max3(uvec4(1u), uvec4(2u), uvec4(3u)) +\n"
                      "             mid3(uvec4(1u), uvec4(2u), uvec4(3u));\n"
                      "  o = vec4(f + v.x + float(i + iv.x) + float(u + uv.x));\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "AMD trinary minmax accepts float/int/uint scalar and vector overloads");
    CHECK(!try_compile("#version 450 core\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(min3(1.0, 2.0, 3.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "min3 rejected without GL_AMD_shader_trinary_minmax");
    CHECK(!try_compile("#version 450 core\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(max3(1.0, 2.0, 3.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "max3 rejected without GL_AMD_shader_trinary_minmax");
    CHECK(!try_compile("#version 450 core\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(mid3(1.0, 2.0, 3.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "mid3 rejected without GL_AMD_shader_trinary_minmax");
    CHECK(!try_compile("#version 450 core\n"
                       "#extension GL_AMD_shader_trinary_minmax : enable\n"
                       "#extension GL_AMD_shader_trinary_minmax : disable\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(max3(1.0, 2.0, 3.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "max3 rejected after #extension GL_AMD_shader_trinary_minmax : disable");
    CHECK(!try_compile("#version 450 core\n"
                       "#extension GL_AMD_shader_trinary_minmax : enable\n"
                       "#extension all : disable\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(max3(1.0, 2.0, 3.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "max3 rejected after #extension all : disable");
    CHECK(!try_compile("#version 450 core\n"
                       "#extension GL_AMD_shader_trinary_minmax : enable\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(min3(vec2(1.0), 2.0, 3.0), 0.0, 1.0); }\n",
                       MGL_STAGE_FRAGMENT),
          "min3 rejects mixed vector/scalar args");
    CHECK(!try_compile("#version 450 core\n"
                       "#extension GL_AMD_shader_trinary_minmax : enable\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(min3(1.0, 2.0)); }\n",
                       MGL_STAGE_FRAGMENT),
          "min3 rejects wrong arity");
    CHECK(try_compile("#version 450 core\n"
                      "float min3(float a, float b, float c) { return min(min(a, b), c); }\n"
                      "out vec4 o;\n"
                      "void main() { o = vec4(min3(1.0, 2.0, 3.0)); }\n",
                      MGL_STAGE_FRAGMENT),
          "user-defined min3 works without extension");
}

static void test_batch2_sema(void)
{
    CHECK(try_compile("#version 460 core\n"
                      "invariant gl_Position;\n"
                      "out vec4 Color;\n"
                      "invariant Color;\n"
                      "void main() { Color = vec4(1.0); gl_Position = vec4(0.0); }\n",
                      MGL_STAGE_VERTEX),
          "invariant gl_Position and Color re-qual succeed");
    CHECK(!try_compile("#version 460 core\n"
                       "invariant MissingVar;\n"
                       "void main() { gl_Position = vec4(0.0); }\n",
                       MGL_STAGE_VERTEX),
          "invariant undeclared variable fails");
    CHECK(!try_compile("#version 460 core\n"
                       "in vec4 Pos;\n"
                       "invariant Pos;\n"
                       "void main() { gl_Position = Pos; }\n",
                       MGL_STAGE_VERTEX),
          "invariant on input variable fails");
    CHECK(try_compile("#version 460 core\n"
                      "uniform sampler1DShadow s1;\n"
                      "uniform sampler2DShadow s2;\n"
                      "uniform sampler2DRectShadow sr;\n"
                      "out vec4 o;\n"
                      "void main() {\n"
                      "  float a = textureProj(s1, vec4(0.5, 0.0, 0.5, 1.0));\n"
                      "  float b = textureProj(s2, vec4(0.5, 0.5, 0.5, 1.0));\n"
                      "  float c = textureProjLod(s2, vec4(0.5, 0.5, 0.5, 1.0), 0.0);\n"
                      "  float d = textureProjOffset(s2, vec4(0.5, 0.5, 0.5, 1.0), ivec2(0, 0));\n"
                      "  float e = textureProj(sr, vec4(0.5, 0.5, 0.5, 1.0));\n"
                      "  float f = textureProjOffset(sr, vec4(0.5, 0.5, 0.5, 1.0), ivec2(0, 0));\n"
                      "  float g = textureProjGrad(sr, vec4(0.5, 0.5, 0.5, 1.0), vec2(0.0), vec2(0.0));\n"
                      "  o = vec4(a + b + c + d + e + f + g);\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "shadow textureProj* overloads typecheck");
    CHECK(try_compile("#version 460 core\n"
                      "uniform sampler1DArray sa;\n"
                      "out vec4 o;\n"
                      "void main() {\n"
                      "  vec4 a = textureGrad(sa, vec2(0.5, 0.0), 0.0, 0.0);\n"
                      "  vec4 b = textureGradOffset(sa, vec2(0.5, 0.0), 0.0, 0.0, 1);\n"
                      "  o = a + b;\n"
                      "}\n",
                      MGL_STAGE_FRAGMENT),
          "sampler1DArray textureGrad/textureGradOffset accept float gradients");
    CHECK(try_compile("#version 460 core\n"
                      "layout(r32f, binding=0) uniform image2D img;\n"
                      "out vec4 o;\n"
                      "void main() { float v = imageAtomicExchange(img, ivec2(0), 0.5); o = vec4(v); }\n",
                      MGL_STAGE_FRAGMENT),
          "r32f imageAtomicExchange allowed");
    CHECK(!try_compile("#version 460 core\n"
                       "layout(r32f, binding=0) uniform image2D img;\n"
                       "out vec4 o;\n"
                       "void main() { float v = imageAtomicAdd(img, ivec2(0), 0.5); o = vec4(v); }\n",
                       MGL_STAGE_FRAGMENT),
          "r32f imageAtomicAdd rejected");
    CHECK(try_compile("#version 460 core\n"
                      "layout(xfb_buffer=0, xfb_offset=8, xfb_stride=16) out float a;\n"
                      "layout(xfb_buffer=0, xfb_offset=0) out float b;\n"
                      "void main() { gl_Position = vec4(0.0); a = 1.0; b = 2.0; }\n",
                      MGL_STAGE_VERTEX),
          "xfb_offset/xfb_buffer/xfb_stride vertex outputs typecheck");
    CHECK(try_compile("#version 460 core\n"
                      "layout(triangles) in;\n"
                      "layout(points, max_vertices=1) out;\n"
                      "layout(stream=1) out gl_PerVertex { vec4 gl_Position; };\n"
                      "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); EmitStreamVertex(1); EndStreamPrimitive(1); }\n",
                      MGL_STAGE_GEOMETRY),
          "GS stream=1 gl_PerVertex output typechecks");
    CHECK(!try_compile("#version 460 core\n"
                       "invariant gl_Position;\n"
                       "out vec4 o;\n"
                       "void main() { o = vec4(1.0); }\n",
                       MGL_STAGE_FRAGMENT),
          "invariant gl_Position rejected in FS");
    CHECK(!try_compile("#version 460 core\n"
                       "invariant gl_FragDepth;\n"
                       "void main() { gl_Position = vec4(0.0); }\n",
                       MGL_STAGE_VERTEX),
          "invariant gl_FragDepth rejected in VS");
    CHECK(try_compile("#version 460 core\n"
                      "invariant gl_FragDepth;\n"
                      "void main() { gl_FragDepth = 0.5; }\n",
                      MGL_STAGE_FRAGMENT),
          "invariant gl_FragDepth allowed in FS");
    CHECK(try_compile("#version 460 core\n"
                      "invariant gl_Position;\n"
                      "void main() { gl_Position = vec4(0.0); }\n",
                      MGL_STAGE_VERTEX),
          "invariant gl_Position allowed in VS");
    CHECK(try_compile("#version 150\n"
                      "#define USE_CLIP_DIST 1\n"
                      "void main() {\n"
                      "    gl_Position = vec4(0.0);\n"
                      "#ifdef USE_CLIP_DIST\n"
                      "    gl_ClipDistance[0] = 1.0;\n"
                      "#else\n"
                      "    gl_ClipVertex = vec4(0.0);\n"
                      "#endif\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "ifdef-separated gl_ClipVertex and gl_ClipDistance allowed");
    CHECK(try_compile("#version 150\n"
                      "vec4 _mglClipVertex;\n"
                      "void _mgl_user_main() {\n"
                      "    _mglClipVertex = vec4(1.0);\n"
                      "}\n"
                      "void main() {\n"
                      "    gl_Position = vec4(0.0);\n"
                      "    _mgl_user_main();\n"
                      "    gl_ClipDistance[0] = 1.0;\n"
                      "}\n",
                      MGL_STAGE_VERTEX),
          "legacy wrapper main gl_ClipDistance with _mgl_user_main allowed");
    CHECK(!try_compile("#version 150\n"
                       "void main() {\n"
                       "    gl_Position = vec4(0.0);\n"
                       "    gl_ClipDistance[0] = 1.0;\n"
                       "    vec4 _mglClipVertex = vec4(0.0);\n"
                       "    _mglClipVertex = vec4(1.0);\n"
                       "}\n",
                       MGL_STAGE_VERTEX),
          "_mglClipVertex + gl_ClipDistance rejected in VS");

    /* Wave 2B: declaration-order xfb_buffer/stream, block-level & comma xfb_offset. */
    {
        analyze_ex("#version 460 core\n"
                   "layout(xfb_buffer=0) out;\n"
                   "layout(xfb_offset=0) out float a;\n"
                   "layout(xfb_buffer=1) out;\n"
                   "layout(xfb_offset=0) out float b;\n"
                   "layout(xfb_offset=0) out OutBlk { vec4 v; float f; };\n"
                   "layout(xfb_offset=0) out float cx, cy;\n"
                   "void main() { a = 1.0; b = 2.0; v = vec4(0.0); f = 3.0; cx = 4.0; cy = 5.0; gl_Position = vec4(0.0); }\n",
                   MGL_STAGE_VERTEX, &module, &errors, &error_count);
        CHECK(error_count == 0, "wave2b xfb layout shader clean");
        MGLIRSymbol *sa = find_sym("a"), *sb = find_sym("b");
        MGLIRSymbol *sv = find_sym("v"), *sf = find_sym("f");
        MGLIRSymbol *scx = find_sym("cx"), *scy = find_sym("cy");
        CHECK(sa && sa->xfb_buffer == 0 && sa->xfb_offset == 0,
              "first default xfb_buffer=0 preserved");
        CHECK(sb && sb->xfb_buffer == 1 && sb->xfb_offset == 0,
              "second default xfb_buffer=1 applied");
        CHECK(sv && sv->xfb_offset == 0 && sf && sf->xfb_offset == 16,
              "block-level xfb_offset propagates to members");
        CHECK(scx && scx->xfb_offset == 0 && scy && scy->xfb_offset == 4,
              "comma-separated xfb_offset auto-advances");
        teardown();
    }
    {
        analyze_ex("#version 460 core\n"
                   "layout(triangles) in;\n"
                   "layout(points, max_vertices=1) out;\n"
                   "layout(stream=1) out;\n"
                   "out float s1;\n"
                   "void main() { s1 = 1.0; gl_Position = vec4(0.0); EmitStreamVertex(1); }\n",
                   MGL_STAGE_GEOMETRY, &module, &errors, &error_count);
        CHECK(error_count == 0, "global layout(stream=1) out clean");
        MGLIRSymbol *ss1 = find_sym("s1");
        CHECK(ss1 && ss1->stream == 1,
              "global layout(stream=1) applies to subsequent GS outputs");
        teardown();
    }
}

static void test_builtin_state_uniforms_sema(void)
{
    /* Unused shader emits none of the built-in state uniform symbols. */
    {
        analyze_ex("#version 450 core\n"
                   "out vec4 o;\n"
                   "void main() { o = vec4(1.0); }\n",
                   MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
        CHECK(error_count == 0, "unused built-in state shader clean");
        CHECK(find_sym("gl_DepthRange") == NULL &&
              find_sym("gl_Point") == NULL &&
              find_sym("gl_ClipPlane") == NULL,
              "unused built-in state uniforms not emitted");
        teardown();
    }
    /* gl_DepthRange + gl_DepthRangeParameters in VS/FS/CS. */
    {
        const char *vs =
            "#version 450 core\n"
            "void main() {\n"
            "  gl_DepthRangeParameters dr = gl_DepthRange;\n"
            "  gl_Position = vec4(dr.near, dr.far, dr.diff, 1.0);\n"
            "}\n";
        analyze_ex(vs, MGL_STAGE_VERTEX, &module, &errors, &error_count);
        CHECK(error_count == 0, "VS gl_DepthRange and struct copy clean");
        CHECK(find_sym("gl_DepthRange") != NULL, "VS emits gl_DepthRange symbol");
        teardown();
    }
    {
        const char *fs =
            "#version 450 core\n"
            "out vec4 o;\n"
            "void main() { o = vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0); }\n";
        analyze_ex(fs, MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
        CHECK(error_count == 0, "FS gl_DepthRange clean");
        CHECK(find_sym("gl_DepthRange") != NULL, "FS emits gl_DepthRange symbol");
        teardown();
    }
    {
        const char *cs =
            "#version 450 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(std430, binding = 0) buffer Out { vec4 v; };\n"
            "void main() { v = vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0); }\n";
        analyze_ex(cs, MGL_STAGE_COMPUTE, &module, &errors, &error_count);
        CHECK(error_count == 0, "CS gl_DepthRange clean");
        CHECK(find_sym("gl_DepthRange") != NULL, "CS emits gl_DepthRange symbol");
        teardown();
    }
    /* gl_Point + gl_PointParameters + gl_ClipPlane[gl_MaxClipPlanes - 1]. */
    {
        const char *fs =
            "#version 450 core\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  gl_PointParameters p = gl_Point;\n"
            "  vec4 cp = gl_ClipPlane[gl_MaxClipPlanes - 1];\n"
            "  o = vec4(p.size, p.fadeThresholdSize, cp.x, p.distanceConstantAttenuation);\n"
            "}\n";
        analyze_ex(fs, MGL_STAGE_FRAGMENT, &module, &errors, &error_count);
        CHECK(error_count == 0, "gl_Point + gl_PointParameters + gl_ClipPlane clean");
        CHECK(find_sym("gl_Point") != NULL && find_sym("gl_ClipPlane") != NULL,
              "emits gl_Point and gl_ClipPlane symbols");
        teardown();
    }
    /* Built-in state uniforms are read-only. */
    {
        analyze_ex("#version 450 core\n"
                   "void main() { gl_DepthRange.near = 0.0; }\n",
                   MGL_STAGE_VERTEX, &module, &errors, &error_count);
        CHECK(error_count > 0, "writing gl_DepthRange.near rejected");
        teardown();
    }
    {
        analyze_ex("#version 450 core\n"
                   "void main() { gl_Point.size = 2.0; }\n",
                   MGL_STAGE_VERTEX, &module, &errors, &error_count);
        CHECK(error_count > 0, "writing gl_Point.size rejected");
        teardown();
    }
    {
        analyze_ex("#version 450 core\n"
                   "void main() { gl_ClipPlane[0] = vec4(0.0); }\n",
                   MGL_STAGE_VERTEX, &module, &errors, &error_count);
        CHECK(error_count > 0, "writing gl_ClipPlane[0] rejected");
        teardown();
    }
}

int main(void)
{
    printf("MGLGLSL sema skeleton tests\n");
    test_hello();
    test_tess_geom_m3();
    test_swizzle_checks();
    test_undeclared();
    test_type_mismatch();
    test_implicit_conv();
    test_redecl();
    test_block_layout();
    test_flattened_ssbo_member_layout();
    test_call_arg_check();
    test_integer_vector_types();
    test_matrix_arith();
    test_builtins();
    test_texel_fetch_overloads();
    test_sparse_clamp_overloads();
    test_image2d_array_store();
    test_image_load_formatted();
    test_constructors();
    test_invalid_vs_inputs();
    test_reserved_idents();
    test_compute_compile_errors();
    test_interface_ok();
    test_interface_mismatch();
    test_interface_abi_qualifiers();
    test_interface_blocks();
    test_input_block_member_readonly();
    test_inline_struct_uniform();
    test_layout_constant_expression();
    test_extension_macros_predefined();
    test_version_keywords();
    test_fp64_builtins();
    test_amd_trinary_minmax();
    test_batch2_sema();
    test_builtin_state_uniforms_sema();
    printf("\n%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
