/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_air_stmt.cpp
 * C1g — AIR statement emit extracted from mgl_air_backend.cpp
 * (emitStmt / emitCompound + stmtContainsBreakOrContinue).  Backend keeps
 * a thin AirStmtDeps facade; emitExpr stays in the monolith.
 */

#include "mgl_air_codegen.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Alignment.h"

namespace mgl {
namespace air {

/* cg.lvalues tracks scoped bindings via LexicalScopeGuard; a type mismatch on a
 * PHI incoming edge now indicates a real codegen invariant violation, so fail
 * closed instead of silently substituting undef. */
static void addPhiIncoming(Codegen &cg, llvm::PHINode *phi, llvm::Value *value,
                           llvm::BasicBlock *bb) {
    if (!value || value->getType() != phi->getType()) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: PHI incoming type mismatch for '") +
                    phi->getName().str() + "'";
        return;
    }
    phi->addIncoming(value, bb);
}

static void recordScopeDecl(Codegen &cg, const MGLIRModule *mod,
                            std::map<std::string, MType> *locals,
                            const std::string &name) {
    if (cg.scopes.empty())
        return;
    LexicalScope &sc = cg.scopes.back();
    if (sc.shadowed.count(name))
        return;
    bool alreadyShadowed = false;
    for (const auto &outer : cg.scopes) {
        if (outer.shadowed.count(name)) {
            alreadyShadowed = true;
            break;
        }
    }
    ScopeShadow sh;
    if (locals) {
        auto lit = locals->find(name);
        if (lit != locals->end()) {
            sh.hadLocal = true;
            sh.localType = lit->second;
        }
    }
    auto vit = cg.lvalues.find(name);
    if (vit != cg.lvalues.end()) {
        sh.hadLvalue = true;
        sh.lvalue = vit->second;
    }
    auto amit = cg.arrayMem.find(name);
    if (amit != cg.arrayMem.end()) {
        sh.hadArrayMem = true;
        sh.arrayMem = amit->second;
    }
    auto amtit = cg.arrayMemTypes.find(name);
    if (amtit != cg.arrayMemTypes.end()) {
        sh.hadArrayMemType = true;
        sh.arrayMemType = amtit->second;
    }
    auto irit = cg.localIRTypes.find(name);
    if (irit != cg.localIRTypes.end()) {
        sh.hadLocalIRType = true;
        sh.localIRType = irit->second;
    }
    const MGLIRSymbol *gsym = mod ? findSymbol(mod, name.c_str()) : nullptr;
    if (gsym && !gsym->is_function && !alreadyShadowed) {
        sh.shadowsGlobal = true;
        if (sh.hadLvalue)
            cg.lvalues[shadowedGlobalKey(name)] = sh.lvalue;
    }
    sc.shadowed[name] = sh;
}

struct LexicalScopeGuard {
    Codegen &cg;
    std::map<std::string, MType> *locals;
    bool active = true;

    LexicalScopeGuard(Codegen &c, std::map<std::string, MType> *l)
        : cg(c), locals(l) {
        cg.scopes.emplace_back();
    }
    void pop() {
        if (!active) return;
        active = false;
        if (cg.scopes.empty()) return;
        LexicalScope sc = std::move(cg.scopes.back());
        cg.scopes.pop_back();
        for (const auto &kv : sc.shadowed) {
            const std::string &name = kv.first;
            const ScopeShadow &sh = kv.second;
            if (locals) {
                if (sh.hadLocal) (*locals)[name] = sh.localType;
                else locals->erase(name);
            }
            if (sh.shadowsGlobal) {
                const std::string gkey = shadowedGlobalKey(name);
                auto git = cg.lvalues.find(gkey);
                if (git != cg.lvalues.end()) {
                    cg.lvalues[name] = git->second;
                    cg.lvalues.erase(git);
                } else if (sh.hadLvalue) {
                    cg.lvalues[name] = sh.lvalue;
                } else {
                    cg.lvalues.erase(name);
                }
            } else {
                if (sh.hadLvalue) cg.lvalues[name] = sh.lvalue;
                else cg.lvalues.erase(name);
            }
            if (sh.hadArrayMem) cg.arrayMem[name] = sh.arrayMem;
            else cg.arrayMem.erase(name);
            if (sh.hadArrayMemType) cg.arrayMemTypes[name] = sh.arrayMemType;
            else cg.arrayMemTypes.erase(name);
            if (sh.hadLocalIRType) cg.localIRTypes[name] = sh.localIRType;
            else cg.localIRTypes.erase(name);
        }
    }
    ~LexicalScopeGuard() { pop(); }
};

static std::map<std::string, llvm::Value *>
snapshotLvaluesAtDepth(const Codegen &cg, size_t targetDepth) {
    std::map<std::string, llvm::Value *> out = cg.lvalues;
    for (size_t i = cg.scopes.size(); i > targetDepth; i--) {
        const LexicalScope &sc = cg.scopes[i - 1];
        for (const auto &kv : sc.shadowed) {
            if (kv.second.shadowsGlobal) {
                const std::string gkey = shadowedGlobalKey(kv.first);
                auto git = out.find(gkey);
                if (git != out.end()) {
                    out[kv.first] = git->second;
                    out.erase(git);
                } else if (kv.second.hadLvalue) {
                    out[kv.first] = kv.second.lvalue;
                } else {
                    out.erase(kv.first);
                }
            } else {
                if (kv.second.hadLvalue) out[kv.first] = kv.second.lvalue;
                else out.erase(kv.first);
            }
        }
    }
    return out;
}

static void emitCompound(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
                         std::map<std::string, MType> *locals,
                         const AirStmtDeps &deps) {
    LexicalScopeGuard scope(cg, locals);
    for (uint32_t i = 0; i < st->u.compound.count; i++)
        emitStmt(cg, st->u.compound.stmts[i], mod, locals, deps);
}

/* Tiny for-unroll must not erase loopStack/breakStack targets. */
static bool stmtContainsBreakOrContinue(const MGLStmt *st) {
    if (!st) return false;
    switch (st->kind) {
    case MGL_STMT_BREAK:
    case MGL_STMT_CONTINUE:
        return true;
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            if (stmtContainsBreakOrContinue(st->u.compound.stmts[i]))
                return true;
        return false;
    case MGL_STMT_IF:
        return stmtContainsBreakOrContinue(st->u.ifs.then) ||
               stmtContainsBreakOrContinue(st->u.ifs.else_);
    case MGL_STMT_FOR:
        return stmtContainsBreakOrContinue(st->u.loop.init) ||
               stmtContainsBreakOrContinue(st->u.loop.body);
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        return stmtContainsBreakOrContinue(st->u.whilex.body);
    case MGL_STMT_SWITCH:
        return stmtContainsBreakOrContinue(st->u.switchx.body);
    default:
        return false;
    }
}

static bool terminatorLeavesHelper(Codegen &cg, llvm::Instruction *term)
{
    if (!term) return false;
    if (llvm::isa<llvm::ReturnInst>(term)) return true;
    if (cg.inlining.inlineExitBB && term->getNumSuccessors() == 1 &&
        term->getSuccessor(0) == cg.inlining.inlineExitBB)
        return true;
    return false;
}

/* True when nothing can reach the switch's exit block, i.e. every segment left
 * the enclosing function -- either a plain `return`, or an inlined helper's
 * return branching to the inline exit.  A merge must not be built there: its
 * PHINodes would have zero incoming values, which is LLVM poison, and the merge
 * writes them back into cg.lvalues -- a table that is *not* scoped to an
 * inlined helper, so the caller's varyings, builtins and vertex attributes were
 * silently replaced.  That blackened every stage-out whose value was bound
 * before a call to a helper whose switch cases all `return`.  The `if`
 * generator guards the same way, via terminatorLeavesHelper() plus a live
 * bbMerge check. */
static bool switchExitUnreachable(llvm::BasicBlock *bbEnd)
{
    return bbEnd->hasNPredecessors(0);
}

void emitStmt(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
              std::map<std::string, MType> *locals, const AirStmtDeps &deps) {
    if (cg.err) return;
    /* Every instruction emitted below inherits this line, which is what the
     * Metal Shader Profiler maps an AGX hotspot back to (MGL_AIR_DEBUG_LINES). */
    mglAirDebugLine(cg, st->line);
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        emitCompound(cg, st, mod, locals, deps);
        break;
    case MGL_STMT_EXPR:
        if (st->u.expr.expr)
            deps.emitExpr(cg, st->u.expr.expr, mod, *locals);
        break;
    case MGL_STMT_DECL: {
        /* Comma-separated declarators (`int a = 0, b = 1;`): every node
         * declares its own local. */
        for (MGLDecl *d = st->u.decl.decl; d; d = d->next_declarator) {
        /* Type-only `struct S { … };` — already in cg.structTypes. */
        if (!d->name)
            continue;
        MType t;
        if (d->type && (d->type->base <= MGL_AST_TYPE_DOUBLE ||
                        d->type->base == MGL_AST_TYPE_INT64 ||
                        d->type->base == MGL_AST_TYPE_UINT64)) {
            t.scalar = d->type->base == MGL_AST_TYPE_INT64
                ? MGLIR_SCALAR_INT64
                : d->type->base == MGL_AST_TYPE_UINT64
                    ? MGLIR_SCALAR_UINT64
                    : (MGLIRScalar)d->type->base;
            if (d->type->mat_cols > 0 && d->type->mat_rows > 0) {
                t.cols = d->type->mat_cols;
                t.rows = d->type->mat_rows;
            } else if (d->type->vec_size > 0) {
                t.vec = d->type->vec_size;
            }
            if (d->array_count > 0 && d->array_dims)
                t.arr = d->array_dims[0];
        } else if (d->init) {
            t = deps.exprType(cg, d->init, mod, *locals);
        } else {
            t.scalar = MGLIR_SCALAR_FLOAT;
            if (d->type && d->type->vec_size) t.vec = d->type->vec_size;
        }
        /* GLSL 4.60 §4.2: evaluate initializer in the enclosing scope before
         * binding the new local name (supports shadowing like
         * `vec4 texelSize = vec4(texelSize, 1.0/texelSize);`). */
        llvm::Value *initVal = nullptr;
        MGLIRScalar initScalar = MGLIR_SCALAR_VOID;
        if (d->init) {
            initVal = deps.emitExpr(cg, d->init, mod, *locals);
            if (!initVal) return;
            initScalar = deps.exprType(cg, d->init, mod, *locals).scalar;
        }
        recordScopeDecl(cg, mod, locals, d->name);
        cg.lvalues.erase(d->name);
        cg.arrayMem.erase(d->name);
        cg.arrayMemTypes.erase(d->name);
        cg.localIRTypes.erase(d->name);
        (*locals)[d->name] = t;
        /* Track IR type for local structs so member ExtractValue can
         * resolve field indices (MType cannot represent structs). */
        if (d->name && d->type && d->type->base == MGL_AST_TYPE_STRUCT &&
            d->type->name) {
            auto sit = cg.structTypes.find(d->type->name);
            if (sit != cg.structTypes.end()) {
                const MGLIRType *base = sit->second;
                uint32_t n = 0;
                if (d->array_count > 0 && d->array_dims)
                    n = d->array_dims[0];
                else if (d->init && d->init->kind == MGL_EXPR_CALL &&
                         d->init->u.call.is_array_ctor)
                    n = d->init->u.call.arg_count;
                else if (t.arr)
                    n = t.arr;
                if (n > 0) {
                    MGLIRType *arr =
                        mglIRTypeArray(deps.cloneIRType(base), n);
                    if (arr && cg.ownedIRTypes) {
                        cg.ownedIRTypes->push_back(arr);
                        cg.localIRTypes[d->name] = arr;
                    }
                } else {
                    cg.localIRTypes[d->name] = base;
                }
            }
        }
        if (initVal) {
            llvm::Value *v = coerceScalar(cg, initVal, t.scalar, initScalar);
            if (needsLocalArrayMem(cg, d->name ? d->name : "", t) && d->name) {
                bool promotedConst = false;
                if ((d->qualifiers & MGL_AST_Q_CONST) != 0u) {
                    if (auto *initConst = llvm::dyn_cast<llvm::Constant>(v)) {
                        auto *gv = new llvm::GlobalVariable(
                            *cg.mod, initConst->getType(), /*isConstant=*/true,
                            llvm::GlobalValue::InternalLinkage, initConst,
                            std::string(d->name) + ".const", nullptr,
                            llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/2);
                        gv->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
                        gv->setAlignment(llvm::Align(16));
                        cg.arrayMem[d->name] = gv;
                        cg.arrayMemTypes[d->name] = initConst->getType();
                        promotedConst = true;
                    }
                }
                if (!promotedConst) {
                    llvm::Value *slot = ensureArrayMem(cg, d->name, t);
                    cg.b->CreateAlignedStore(v, slot, llvm::Align(4));
                }
            } else {
                cg.lvalues[d->name] = v;
            }
        } else if (d->name) {
            /* Uninitialized locals must still occupy an SSA slot before
             * any loop.  Lazy Undef on the first indexed store inside a
             * for-body is not in the loop phi set, so each iteration
             * rebuilds from Undef and leaves select(..., undef) values
             * that crash MTLCompilerService (XPC) when later read. */
            if (needsLocalArrayMem(cg, d->name, t)) {
                ensureArrayMem(cg, d->name, t);
            } else {
                llvm::Type *ty = nullptr;
                auto irit = cg.localIRTypes.find(d->name);
                if (irit != cg.localIRTypes.end())
                    ty = llvmTypeFromIR(irit->second, *cg.ctx);
                else
                    ty = llvmType(t, *cg.ctx);
                if (ty)
                    cg.lvalues[d->name] = llvm::Constant::getNullValue(ty);
            }
        }
        }
        break;
    }
    case MGL_STMT_RETURN: {
        if (cg.inlining.inliningHelper) {
            /* Join every inlined return at one exit block so a switch/if
             * of `return expr;` yields a dominating phi, not a sibling-BB
             * SSA use (poison / 0 on Metal). */
            llvm::Value *v = nullptr;
            if (st->u.ret.value) {
                v = deps.emitExpr(cg, st->u.ret.value, mod, *locals);
                if (!v) return;
            }
            llvm::BasicBlock *here = cg.b->GetInsertBlock();
            if (!cg.inlining.inlineExitBB)
                cg.inlining.inlineExitBB =
                    llvm::BasicBlock::Create(*cg.ctx, "inline.ret", cg.fn);
            if (v) {
                if (cg.inlining.inlineRetHasScalar)
                    v = coerceScalar(cg, v, cg.inlining.inlineRetScalar);
                if (!cg.inlining.inlineRetPhi) {
                    cg.inlining.inlineRetPhi = llvm::PHINode::Create(
                        v->getType(), 4u, "inline.rval", cg.inlining.inlineExitBB);
                }
                addPhiIncoming(cg, cg.inlining.inlineRetPhi, v, here);
                if (cg.err == 1) return;
                cg.inlining.inlineRetVal = cg.inlining.inlineRetPhi;
            }
            /* Snapshot only values visible outside the helper's local scopes. */
            cg.inlining.inlineExitSnaps.push_back(
                {here, snapshotLvaluesAtDepth(cg, cg.inlining.inlineScopeDepth)});
            cg.b->CreateBr(cg.inlining.inlineExitBB);
            cg.err = 2;
            break;
        }
        if (st->u.ret.value) {
            llvm::Value *v = deps.emitExpr(cg, st->u.ret.value, mod, *locals);
            if (!v) return;
            /* Coerce to the LLVM function return type when shapes differ.
             * Doubles are i64 payloads on AGX — never emit f64 ALU; widen
             * int results with sext so RetInst types match. */
            llvm::Type *wantTy = cg.fn->getReturnType();
            if (!wantTy->isVoidTy() && v->getType() != wantTy) {
                if (wantTy->isFPOrFPVectorTy()) {
                    v = coerceScalar(cg, v, MGLIR_SCALAR_FLOAT);
                } else if (wantTy->isIntegerTy(64) &&
                           v->getType()->isIntegerTy(32)) {
                    v = cg.b->CreateSExt(v, wantTy);
                } else if (wantTy->isVectorTy() &&
                           v->getType()->isVectorTy()) {
                    auto *wvt = llvm::cast<llvm::FixedVectorType>(wantTy);
                    auto *vvt = llvm::cast<llvm::FixedVectorType>(v->getType());
                    if (wvt->getElementCount() == vvt->getElementCount() &&
                        wvt->getElementType()->isIntegerTy(64) &&
                        vvt->getElementType()->isIntegerTy(32))
                        v = cg.b->CreateSExt(v, wantTy);
                    else if (wvt->getElementType()->isFloatingPointTy())
                        v = coerceScalar(cg, v, MGLIR_SCALAR_FLOAT);
                } else if (wantTy->isIntOrIntVectorTy() &&
                           wantTy->getScalarSizeInBits() == 32) {
                    v = coerceScalar(cg, v, MGLIR_SCALAR_INT);
                }
                if (v->getType() != wantTy &&
                    v->getType()->getPrimitiveSizeInBits() ==
                        wantTy->getPrimitiveSizeInBits())
                    v = cg.b->CreateBitCast(v, wantTy);
            }
            if (v->getType() != wantTy && !wantTy->isVoidTy()) {
                cg.err = 1;
                cg.errmsg = "codegen: return type mismatch after coercion";
                return;
            }
            cg.b->CreateRet(v);
        } else if (cg.fn->getReturnType()->isVoidTy()) {
            if (cg.meshEpilogueBB)
                cg.b->CreateBr(cg.meshEpilogueBB);
            else
                cg.b->CreateRetVoid();
        } else {
            /* Bare return; in a non-void stage function: assemble the
             * outputs (position / varyings / frag color) as at end of
             * body. */
            auto retLvalues = snapshotLvaluesAtDepth(cg, 0);
            auto savedLvalues = std::move(cg.lvalues);
            cg.lvalues = std::move(retLvalues);
            llvm::Value *retAgg = deps.assembleReturn(cg);
            cg.lvalues = std::move(savedLvalues);
            cg.b->CreateRet(retAgg);
        }
        /* Stop emitting unreachable code. */
        cg.err = 2;
        break;
    }
    case MGL_STMT_DISCARD: {
        /* discard in fragment stage: lowers to air.discard_fragment(). */
        if (cg.isVS) {
            cg.err = 1;
            cg.errmsg = "codegen: discard is only allowed in fragment shaders";
            return;
        }
        llvm::Function *df = llvm::cast<llvm::Function>(
            cg.mod->getOrInsertFunction("air.discard_fragment",
                                        cg.b->getVoidTy())
                .getCallee());
        cg.b->CreateCall(df);
        auto retLvalues = snapshotLvaluesAtDepth(cg, 0);
        auto savedLvalues = std::move(cg.lvalues);
        cg.lvalues = std::move(retLvalues);
        llvm::Value *retAgg = deps.assembleReturn(cg);
        cg.lvalues = std::move(savedLvalues);
        cg.b->CreateRet(retAgg);
        cg.err = 2;
        break;
    }
    case MGL_STMT_IF: {
        /* if (cond) then [else else_]: SSA via phi at the merge block.
         * Nested ifs work recursively; a return inside a branch is
         * supported (no phi edge from that branch). */
        llvm::Value *cond = deps.emitExpr(cg, st->u.ifs.cond, mod, *locals);
        if (!cond) return;
        /* Constant condition: emit only the live branch. */
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(cond);
            ci && ci->getType()->isIntegerTy(1)) {
            if (ci->getValue().getBoolValue()) {
                LexicalScopeGuard thenScope(cg, locals);
                emitStmt(cg, st->u.ifs.then, mod, locals, deps);
            } else if (st->u.ifs.else_) {
                LexicalScopeGuard elseScope(cg, locals);
                emitStmt(cg, st->u.ifs.else_, mod, locals, deps);
            }
            if (cg.err == 1) return;
            break;
        }
        if (!cond->getType()->isIntegerTy(1)) {
            cg.err = 1;
            cg.errmsg = "codegen: if condition must be a scalar bool";
            return;
        }
        int savedErr = cg.err;
        cg.err = 0;
        llvm::BasicBlock *condBB = cg.b->GetInsertBlock();
        llvm::BasicBlock *bbThen =
            llvm::BasicBlock::Create(*cg.ctx, "if.then", cg.fn);
        llvm::BasicBlock *bbElse = st->u.ifs.else_
            ? llvm::BasicBlock::Create(*cg.ctx, "if.else", cg.fn)
            : nullptr;
        llvm::BasicBlock *bbMerge =
            llvm::BasicBlock::Create(*cg.ctx, "if.end", cg.fn);
        cg.b->CreateCondBr(cond, bbThen, bbElse ? bbElse : bbMerge);

        std::map<std::string, llvm::Value *> snap = cg.lvalues;

        cg.b->SetInsertPoint(bbThen);
        {
            LexicalScopeGuard thenScope(cg, locals);
            emitStmt(cg, st->u.ifs.then, mod, locals, deps);
        }
        if (cg.err == 1) return;
        llvm::BasicBlock *thenTail = cg.b->GetInsertBlock();
        /* break/continue (and the switch-all-return path) open a fresh
         * zero-pred "dead" block as the insert point.  That block must not
         * grow a br into bbMerge — doing so created a phantom predecessor
         * (dead → if.end) that left if.end reachable from nowhere-and-
         * somewhere at once.  Regular VS PSOs tolerated it; capture VS
         * with device stores made AGX pipeline creation throw
         * XPC_ERROR_CONNECTION_INTERRUPTED (CTS control_flow). */
        bool thenRet = false;
        if (thenTail->hasNPredecessors(0)) {
            if (!thenTail->getTerminator())
                cg.b->CreateUnreachable();
            thenRet = true;
        } else {
            thenRet =
                terminatorLeavesHelper(cg, thenTail->getTerminator());
            if (!thenTail->getTerminator())
                cg.b->CreateBr(bbMerge);
        }
        std::map<std::string, llvm::Value *> thenL = cg.lvalues;

        std::map<std::string, llvm::Value *> elseL;
        if (bbElse) {
            /* Restart from the pre-if values: branch bodies are mutually
             * exclusive, so a value computed inside the then branch (a phi
             * in a then-side merge block) does not dominate the else side.
             * Letting the else body see it produced phi operands on
             * non-dominating edges -- invalid IR that crashed the AGX
             * compiler (MTLCompilerService SIGSEGV). */
            cg.lvalues = snap;
            cg.err = 0;
            cg.b->SetInsertPoint(bbElse);
            {
                LexicalScopeGuard elseScope(cg, locals);
                emitStmt(cg, st->u.ifs.else_, mod, locals, deps);
            }
            if (cg.err == 1) return;
            llvm::BasicBlock *elseTail = cg.b->GetInsertBlock();
            bool elseRet = false;
            if (elseTail->hasNPredecessors(0)) {
                if (!elseTail->getTerminator())
                    cg.b->CreateUnreachable();
                elseRet = true;
            } else {
                elseRet = terminatorLeavesHelper(
                    cg, elseTail->getTerminator());
                if (!elseTail->getTerminator())
                    cg.b->CreateBr(bbMerge);
            }
            elseL = cg.lvalues;
            if (thenRet && elseRet) {
                /* Both paths return; code after the if is unreachable. */
                cg.lvalues = snap;
            } else if (thenRet) {
                cg.lvalues = elseL;
            } else if (elseRet) {
                cg.lvalues = thenL;
            } else {
                cg.b->SetInsertPoint(bbMerge);
                std::set<std::string> allKeys;
                for (const auto &kv : thenL) allKeys.insert(kv.first);
                for (const auto &kv : elseL) allKeys.insert(kv.first);
                std::map<std::string, llvm::Value *> mergedL;
                for (const auto &k : allKeys) {
                    auto tit = thenL.find(k);
                    auto eit = elseL.find(k);
                    if (tit != thenL.end() && eit != elseL.end()) {
                        if (tit->second == eit->second) {
                            mergedL[k] = tit->second;
                            continue;
                        }
                        if (tit->second->getType() != eit->second->getType()) {
                            cg.err = 1;
                            cg.errmsg = std::string("codegen: PHI incoming type mismatch for '") + k + "'";
                            return;
                        }
                        llvm::PHINode *phi =
                            cg.b->CreatePHI(tit->second->getType(), 2, k);
                        addPhiIncoming(cg, phi, tit->second, thenTail);
                        addPhiIncoming(cg, phi, eit->second, elseTail);
                        if (cg.err == 1) return;
                        mergedL[k] = phi;
                    } else if (tit != thenL.end()) {
                        llvm::PHINode *phi =
                            cg.b->CreatePHI(tit->second->getType(), 2, k);
                        addPhiIncoming(cg, phi, tit->second, thenTail);
                        addPhiIncoming(cg, phi,
                                       llvm::UndefValue::get(tit->second->getType()),
                                       elseTail);
                        if (cg.err == 1) return;
                        mergedL[k] = phi;
                    } else {
                        llvm::PHINode *phi =
                            cg.b->CreatePHI(eit->second->getType(), 2, k);
                        addPhiIncoming(cg, phi,
                                       llvm::UndefValue::get(eit->second->getType()),
                                       thenTail);
                        addPhiIncoming(cg, phi, eit->second, elseTail);
                        if (cg.err == 1) return;
                        mergedL[k] = phi;
                    }
                }
                cg.lvalues = std::move(mergedL);
            }
        } else if (thenRet) {
            /* Return in the then branch; fall-through path skipped. */
            cg.lvalues = snap;
        } else {
            /* No else: merge changed values with the fall-through. */
            cg.b->SetInsertPoint(bbMerge);
            cg.lvalues = snap;
            for (auto &kv : thenL) {
                auto it = snap.find(kv.first);
                if (it != snap.end() && it->second == kv.second) continue;
                if (it != snap.end() &&
                    it->second->getType() != kv.second->getType()) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: PHI incoming type mismatch for '") +
                                kv.first + "'";
                    return;
                }
                llvm::Value *fall =
                    (it != snap.end())
                        ? it->second
                        : llvm::UndefValue::get(kv.second->getType());
                llvm::PHINode *phi =
                    cg.b->CreatePHI(kv.second->getType(), 2, kv.first);
                addPhiIncoming(cg, phi, kv.second, thenTail);
                addPhiIncoming(cg, phi, fall, condBB);
                if (cg.err == 1) return;
                cg.lvalues[kv.first] = phi;
            }
        }
        cg.err = savedErr;
        cg.b->SetInsertPoint(bbMerge);
        break;
    }
    case MGL_STMT_WHILE:
    case MGL_STMT_FOR:
    case MGL_STMT_DO_WHILE: {
        /* GLSL for-init (`for (int i = …)`) is scoped to the loop.  Use a
         * lexical scope guard so shadowed outer variables are restored after
         * the loop finishes (even when a nested block or break shadows). */
        LexicalScopeGuard forScope(cg, locals);
        /* Unroll tiny constant for-loops of the form
         *   for (T i = 0; i < N; ++i) ...
         * with N <= 16.  CTS 420pack binding_*_array uses this pattern to
         * index sampler/image arrays; keeping the loop makes Metal's
         * compiler crash on TCS (nested switch+phi of samples inside SSA
         * loop phis).  Unrolling yields constant indices → direct binds. */
        if (st->kind == MGL_STMT_FOR && st->u.loop.cond && st->u.loop.body &&
            st->u.loop.init && st->u.loop.init->kind == MGL_STMT_DECL &&
            st->u.loop.init->u.decl.decl &&
            st->u.loop.init->u.decl.decl->name &&
            st->u.loop.init->u.decl.decl->init &&
            st->u.loop.init->u.decl.decl->init->kind == MGL_EXPR_LITERAL &&
            st->u.loop.init->u.decl.decl->init->u.literal.value == 0.0 &&
            st->u.loop.cond->kind == MGL_EXPR_BINARY &&
            st->u.loop.cond->u.binary.op == MGL_OP_LT &&
            st->u.loop.cond->u.binary.lhs &&
            st->u.loop.cond->u.binary.lhs->kind == MGL_EXPR_VAR_REF &&
            st->u.loop.cond->u.binary.lhs->u.var_ref.name &&
            strcmp(st->u.loop.cond->u.binary.lhs->u.var_ref.name,
                   st->u.loop.init->u.decl.decl->name) == 0 &&
            st->u.loop.cond->u.binary.rhs &&
            st->u.loop.cond->u.binary.rhs->kind == MGL_EXPR_LITERAL) {
            uint32_t trip =
                (uint32_t)st->u.loop.cond->u.binary.rhs->u.literal.value;
            const char *indName = st->u.loop.init->u.decl.decl->name;
            bool incrOk = false;
            if (st->u.loop.incr && st->u.loop.incr->kind == MGL_EXPR_UNARY &&
                st->u.loop.incr->u.unary.op == MGL_OP_INC &&
                st->u.loop.incr->u.unary.operand &&
                st->u.loop.incr->u.unary.operand->kind == MGL_EXPR_VAR_REF &&
                st->u.loop.incr->u.unary.operand->u.var_ref.name &&
                strcmp(st->u.loop.incr->u.unary.operand->u.var_ref.name,
                       indName) == 0) {
                incrOk = true;
            }
            if (incrOk && trip > 0u && trip <= 16u &&
                !stmtContainsBreakOrContinue(st->u.loop.body)) {
                emitStmt(cg, st->u.loop.init, mod, locals, deps);
                if (cg.err) return;
                MType indTy = (*locals)[indName];
                for (uint32_t k = 0; k < trip; k++) {
                    cg.lvalues[indName] = llvm::ConstantInt::get(
                        llvmType(indTy, *cg.ctx), k, /*isSigned=*/true);
                    LexicalScopeGuard iterScope(cg, locals);
                    emitStmt(cg, st->u.loop.body, mod, locals, deps);
                    if (cg.err) return;
                }
                forScope.pop();
                break;
            }
        }
        /* SSA loop lowering: a phi for every live value is placed at the
         * condition block (while/for) or the body head (do-while); the
         * back-edge operand is filled in after the body/incr is emitted.
         * break jumps to the merge block carrying a value snapshot;
         * continue jumps to the incr/merge block (values merge there with
         * the body tail before the condition phi sees them).  Nested
         * loops are handled through cg.controlFlow. */
        LoopCtx lc;
        std::vector<std::string> names;
        for (auto &kv : cg.lvalues) names.push_back(kv.first);

        llvm::BasicBlock *bbCond =
            llvm::BasicBlock::Create(*cg.ctx, "loop.cond", cg.fn);
        llvm::BasicBlock *bbBody =
            llvm::BasicBlock::Create(*cg.ctx, "loop.body", cg.fn);
        llvm::BasicBlock *bbIncr =
            llvm::BasicBlock::Create(*cg.ctx, "loop.incr", cg.fn);
        llvm::BasicBlock *bbEnd =
            llvm::BasicBlock::Create(*cg.ctx, "loop.end", cg.fn);
        lc.condBB = bbCond;
        lc.endBB = bbEnd;
        lc.incrBB = bbIncr;

        if (st->kind == MGL_STMT_FOR && st->u.loop.init) {
            emitStmt(cg, st->u.loop.init, mod, locals, deps);
            if (cg.err) return;
            /* The init declaration is live across the loop; it must be
             * captured by the phi set too. */
            for (auto &kv : cg.lvalues)
                if (std::find(names.begin(), names.end(), kv.first) ==
                    names.end())
                    names.push_back(kv.first);
        }

        llvm::BasicBlock *pre = cg.b->GetInsertBlock();
        llvm::BasicBlock *headerBB =
            st->kind == MGL_STMT_DO_WHILE ? bbBody : bbCond;
        cg.b->CreateBr(headerBB);
        cg.b->SetInsertPoint(headerBB);
        for (auto &n : names) {
            auto *p = cg.b->CreatePHI(cg.lvalues[n]->getType(), 2, n);
            addPhiIncoming(cg, p, cg.lvalues[n], pre);
            if (cg.err == 1) return;
            lc.phis[n] = p;
            cg.lvalues[n] = p;
        }

        lc.scopeDepth = cg.scopes.size();
        BreakCtx brk{bbEnd, {}, cg.scopes.size()};
        cg.controlFlow.pushLoop(&lc, &brk);

        auto addNewLoopGlobals = [&](bool tailReachesIncr,
                                     const std::map<std::string, llvm::Value *> &tailVals) {
            std::map<std::string, llvm::Type *> newTys;
            if (tailReachesIncr) {
                for (const auto &kv : tailVals)
                    if (!lc.phis.count(kv.first))
                        newTys[kv.first] = kv.second->getType();
            }
            for (const auto &cs : lc.contSnaps) {
                for (const auto &kv : cs.second)
                    if (!lc.phis.count(kv.first) && !newTys.count(kv.first))
                        newTys[kv.first] = kv.second->getType();
            }
            for (const auto &kv : newTys) {
                llvm::PHINode *hp = llvm::PHINode::Create(
                    kv.second, 2, kv.first, &*headerBB->begin());
                addPhiIncoming(cg, hp, llvm::UndefValue::get(kv.second), pre);
                if (cg.err == 1) return;
                lc.phis[kv.first] = hp;
                names.push_back(kv.first);
                if (st->kind != MGL_STMT_DO_WHILE)
                    lc.condExitSnap[kv.first] = hp;
            }
        };

        if (st->kind == MGL_STMT_DO_WHILE) {
            {
                LexicalScopeGuard bodyScope(cg, locals);
                emitStmt(cg, st->u.whilex.body, mod, locals, deps);
            }
            if (cg.err == 1) return;
            llvm::BasicBlock *tail = cg.b->GetInsertBlock();
            bool tailReachesIncr =
                !tail->getTerminator() && !tail->hasNPredecessors(0);
            if (!tail->getTerminator()) {
                if (tailReachesIncr) cg.b->CreateBr(bbIncr);
                else cg.b->CreateUnreachable();
            }
            addNewLoopGlobals(tailReachesIncr, cg.lvalues);
            if (cg.err == 1) return;
            cg.b->SetInsertPoint(bbIncr);
            if (!tailReachesIncr && lc.contSnaps.empty()) {
                cg.b->CreateUnreachable();
                cg.b->SetInsertPoint(bbCond);
                cg.b->CreateUnreachable();
                lc.condExitBB = nullptr;
            } else {
                for (auto &n : names) {
                    llvm::PHINode *hdr = lc.phis[n];
                    unsigned nIn = (tailReachesIncr ? 1u : 0u) +
                                   (unsigned)lc.contSnaps.size();
                    auto *p = cg.b->CreatePHI(hdr->getType(), nIn, n);
                    bool isCont = false;
                    for (auto &cs : lc.contSnaps)
                        if (cs.first == tail) { isCont = true; break; }
                    if (tailReachesIncr && !isCont) {
                        auto tit = cg.lvalues.find(n);
                        addPhiIncoming(cg, p,
                                       tit != cg.lvalues.end() ? tit->second : hdr,
                                       tail);
                    }
                    for (auto &cs : lc.contSnaps) {
                        auto it = cs.second.find(n);
                        addPhiIncoming(cg, p,
                                       it != cs.second.end() ? it->second : hdr,
                                       cs.first);
                    }
                    if (cg.err == 1) return;
                    cg.lvalues[n] = p;
                }
                cg.b->CreateBr(bbCond);
                cg.b->SetInsertPoint(bbCond);
                llvm::Value *cond =
                    deps.emitExpr(cg, st->u.whilex.cond, mod, *locals);
                if (cg.err) return;
                if (!cond->getType()->isIntegerTy(1)) {
                    cg.err = 1;
                    cg.errmsg = "codegen: do-while condition must be a scalar bool";
                    return;
                }
                llvm::BasicBlock *condTail = cg.b->GetInsertBlock();
                for (auto &n : names)
                    lc.condExitSnap[n] = cg.lvalues[n];
                lc.condExitBB =
                    llvm::BasicBlock::Create(*cg.ctx, "loop.cond.exit", cg.fn);
                for (auto &kv : lc.phis)
                    addPhiIncoming(cg, kv.second, cg.lvalues[kv.first], condTail);
                if (cg.err == 1) return;
                cg.b->CreateCondBr(cond, bbBody, lc.condExitBB);
                cg.b->SetInsertPoint(lc.condExitBB);
                cg.b->CreateBr(bbEnd);
            }
        } else {
            llvm::Value *cond = st->kind == MGL_STMT_FOR
                ? (st->u.loop.cond ? deps.emitExpr(cg, st->u.loop.cond, mod,
                                              *locals)
                                   : nullptr)
                : deps.emitExpr(cg, st->u.whilex.cond, mod, *locals);
            if (cg.err) return;
            bool bodyDead = false;
            if (cond) {
                if (!cond->getType()->isIntegerTy(1)) {
                    cg.err = 1;
                    cg.errmsg = "codegen: loop condition must be a scalar bool";
                    return;
                }
                /* Constant-false condition: the body never runs.  The
                 * body/incr blocks were already created; terminate them
                 * so the IR stays valid, then jump straight to the merge. */
                if (auto *cint = llvm::dyn_cast<llvm::ConstantInt>(cond);
                    cint && !cint->getValue().getBoolValue()) {
                    llvm::BasicBlock *cur = cg.b->GetInsertBlock();
                    for (auto &n : names)
                        lc.condExitSnap[n] = cg.lvalues[n];
                    lc.condExitBB = cur;
                    cg.b->SetInsertPoint(bbBody);
                    cg.b->CreateUnreachable();
                    cg.b->SetInsertPoint(bbIncr);
                    cg.b->CreateUnreachable();
                    cg.b->SetInsertPoint(cur);
                    cg.b->CreateBr(bbEnd);
                    bodyDead = true;
                } else {
                    for (auto &n : names)
                        lc.condExitSnap[n] = cg.lvalues[n];
                    lc.condExitBB =
                        llvm::BasicBlock::Create(*cg.ctx, "loop.cond.exit",
                                                 cg.fn);
                    cg.b->CreateCondBr(cond, bbBody, lc.condExitBB);
                    cg.b->SetInsertPoint(lc.condExitBB);
                    cg.b->CreateBr(bbEnd);
                }
            } else {
                cg.b->CreateBr(bbBody);
            }
            if (!bodyDead) {
                cg.b->SetInsertPoint(bbBody);
                {
                    LexicalScopeGuard bodyScope(cg, locals);
                    emitStmt(cg, st->kind == MGL_STMT_FOR ? st->u.loop.body
                                                          : st->u.whilex.body,
                             mod, locals, deps);
                }
                if (cg.err == 1) return;
                llvm::BasicBlock *tail = cg.b->GetInsertBlock();
                bool tailReachesIncr =
                    !tail->getTerminator() && !tail->hasNPredecessors(0);
                if (!tail->getTerminator()) {
                    if (tailReachesIncr) cg.b->CreateBr(bbIncr);
                    else cg.b->CreateUnreachable();
                }
                addNewLoopGlobals(tailReachesIncr, cg.lvalues);
                if (cg.err == 1) return;
                cg.b->SetInsertPoint(bbIncr);
                if (!tailReachesIncr && lc.contSnaps.empty()) {
                    cg.b->CreateUnreachable();
                } else {
                    /* Merge the values carried by the body tail and any continue
                     * snapshots before running the for-loop increment, so the
                     * condition phi keeps a single back-edge block. */
                    for (auto &n : names) {
                        llvm::PHINode *hdr = lc.phis[n];
                        unsigned nIn = (tailReachesIncr ? 1u : 0u) +
                                       (unsigned)lc.contSnaps.size();
                        auto *p = cg.b->CreatePHI(hdr->getType(), nIn, n);
                        bool isCont = false;
                        for (auto &cs : lc.contSnaps)
                            if (cs.first == tail) { isCont = true; break; }
                        if (tailReachesIncr && !isCont) {
                            auto tit = cg.lvalues.find(n);
                            addPhiIncoming(cg, p,
                                           tit != cg.lvalues.end() ? tit->second : hdr,
                                           tail);
                        }
                        for (auto &cs : lc.contSnaps) {
                            auto it = cs.second.find(n);
                            addPhiIncoming(cg, p,
                                           it != cs.second.end() ? it->second : hdr,
                                           cs.first);
                        }
                        if (cg.err == 1) return;
                        cg.lvalues[n] = p;
                    }
                    if (st->kind == MGL_STMT_FOR && st->u.loop.incr) {
                        deps.emitExpr(cg, st->u.loop.incr, mod, *locals);
                        if (cg.err == 1) return;
                    }
                    llvm::BasicBlock *incrTail = cg.b->GetInsertBlock();
                    for (auto &kv : lc.phis)
                        addPhiIncoming(cg, kv.second, cg.lvalues[kv.first],
                                       incrTail);
                    if (cg.err == 1) return;
                    cg.b->CreateBr(bbCond);
                }
            }
        }
        cg.controlFlow.popLoop();

        if (bbEnd->hasNPredecessors(0)) {
            cg.b->SetInsertPoint(bbEnd);
            cg.b->CreateUnreachable();
            forScope.pop();
            if (cg.err == 0)
                cg.b->SetInsertPoint(
                    llvm::BasicBlock::Create(*cg.ctx, "dead", cg.fn));
            break;
        }
        cg.b->SetInsertPoint(bbEnd);
        std::vector<std::string> endNames = names;
        std::set<std::string> seenEnd(endNames.begin(), endNames.end());
        for (const auto &bs : brk.snaps) {
            for (const auto &kv : bs.second) {
                if (seenEnd.insert(kv.first).second)
                    endNames.push_back(kv.first);
            }
        }
        for (auto &n : endNames) {
            llvm::Type *vty = nullptr;
            llvm::Value *v = nullptr;
            auto pit = lc.phis.find(n);
            if (pit != lc.phis.end()) {
                v = st->kind == MGL_STMT_DO_WHILE ? cg.lvalues[n] : pit->second;
                vty = v->getType();
            } else {
                for (const auto &bs : brk.snaps) {
                    auto bit = bs.second.find(n);
                    if (bit != bs.second.end()) {
                        vty = bit->second->getType();
                        break;
                    }
                }
                if (!vty) continue;
                v = llvm::UndefValue::get(vty);
            }
            unsigned nIn = (unsigned)brk.snaps.size() +
                           (lc.condExitBB ? 1u : 0u);
            llvm::PHINode *e = cg.b->CreatePHI(vty, nIn, n);
            if (lc.condExitBB) {
                auto it = lc.condExitSnap.find(n);
                addPhiIncoming(cg, e,
                               it != lc.condExitSnap.end() ? it->second : v,
                               lc.condExitBB);
            }
            for (auto &bs : brk.snaps) {
                auto it = bs.second.find(n);
                addPhiIncoming(cg, e,
                               it != bs.second.end() ? it->second : v,
                               bs.first);
            }
            if (cg.err == 1) return;
            cg.lvalues[n] = e;
        }
        forScope.pop();
        break;
    }
    case MGL_STMT_SWITCH: {
        /* switch (c) { case v: ... default: ... } lowered to a chain of
         * equality checks; each case/default starts a segment, segments
         * fall through to the next one (or the exit) unless a break (or
         * return) terminates them.  break carries a value snapshot and is
         * merged into phis at the exit block. */
        llvm::Value *cond = deps.emitExpr(cg, st->u.switchx.cond, mod, *locals);
        if (!cond) return;
        if (!cond->getType()->isIntegerTy()) {
            cg.err = 1;
            cg.errmsg = "codegen: switch condition must be an integer";
            return;
        }
        int savedErr = cg.err;
        cg.err = 0;
        std::map<std::string, llvm::Value *> snap = cg.lvalues;

        std::vector<MGLStmt *> bodyStmts;
        if (st->u.switchx.body->kind == MGL_STMT_COMPOUND) {
            const auto *cp = &st->u.switchx.body->u.compound;
            bodyStmts.assign(cp->stmts, cp->stmts + cp->count);
        } else {
            bodyStmts.push_back(st->u.switchx.body);
        }

        struct Seg {
            std::vector<llvm::ConstantInt *> vals;
            bool isDef = false;
            llvm::BasicBlock *entry = nullptr;
            std::vector<MGLStmt *> stmts;
        };
        std::vector<Seg> segs;
        for (auto *s : bodyStmts) {
            if (s->kind == MGL_STMT_CASE || s->kind == MGL_STMT_DEFAULT) {
                segs.push_back(Seg{});
                if (s->kind == MGL_STMT_DEFAULT) {
                    segs.back().isDef = true;
                    continue;
                }
                const MGLExpr *v = s->u.casex.value;
                if (v->kind != MGL_EXPR_LITERAL ||
                    (v->u.literal.base != MGL_AST_TYPE_INT &&
                     v->u.literal.base != MGL_AST_TYPE_UINT)) {
                    cg.err = 1;
                    cg.errmsg = "codegen: case value must be a constant integer";
                    return;
                }
                segs.back().vals.push_back(llvm::cast<llvm::ConstantInt>(
                    llvm::ConstantInt::get(cond->getType(),
                                           (uint64_t)v->u.literal.value,
                                           true)));
            } else if (!segs.empty()) {
                segs.back().stmts.push_back(s);
            }
        }

        llvm::BasicBlock *bbEnd =
            llvm::BasicBlock::Create(*cg.ctx, "switch.end", cg.fn);
        for (auto &seg : segs)
            seg.entry =
                llvm::BasicBlock::Create(*cg.ctx, "switch.case", cg.fn);

        BreakCtx brk{bbEnd, {}, cg.scopes.size()};
        LexicalScopeGuard switchScope(cg, locals);
        cg.controlFlow.pushBreak(&brk);

        /* Constant condition: emit only the matching segment (or the
         * default) and its fall-through chain; unselected segment entry
         * blocks are terminated so the IR stays valid. */
        if (auto *cint = llvm::dyn_cast<llvm::ConstantInt>(cond)) {
            int64_t cv = cint->getSExtValue();
            int sel = -1, defIdx = -1;
            for (size_t i = 0; i < segs.size(); i++) {
                if (segs[i].isDef) { defIdx = (int)i; continue; }
                for (auto *v : segs[i].vals)
                    if (v->getSExtValue() == cv) sel = (int)i;
            }
            if (sel < 0) sel = defIdx;
            if (sel >= 0) {
                llvm::BasicBlock *cur = cg.b->GetInsertBlock();
                if (!cur->getTerminator())
                    cg.b->CreateBr(segs[sel].entry);
            }
            llvm::BasicBlock *lastTail = nullptr;
            bool chainBroken = false;
            bool firstSel = true;
            for (size_t i = 0; i < segs.size(); i++) {
                if (sel < 0 || (int)i < sel) continue;
                if (chainBroken) break;
                cg.b->SetInsertPoint(segs[i].entry);
                /* First selected segment starts from pre-switch values;
                 * fall-through keeps the previous segment's lvalues. */
                if (firstSel) {
                    cg.lvalues = snap;
                    firstSel = false;
                }
                for (auto *s : segs[i].stmts) {
                    emitStmt(cg, s, mod, locals, deps);
                    if (cg.err == 1) return;
                }
                llvm::BasicBlock *tail = cg.b->GetInsertBlock();
                if (!tail->getTerminator()) {
                    if (tail->hasNPredecessors(0)) {
                        /* Dead block left by break/continue/return:
                         * the chain is broken; terminate it. */
                        chainBroken = true;
                        cg.b->CreateUnreachable();
                    } else if (i + 1 < segs.size()) {
                        cg.b->CreateBr(segs[i + 1].entry);
                    } else {
                        cg.b->CreateBr(bbEnd);
                        lastTail = tail;
                    }
                } else {
                    chainBroken = true;
                }
            }
            llvm::BasicBlock *noMatch = nullptr;
            if (sel < 0) {
                llvm::BasicBlock *cur = cg.b->GetInsertBlock();
                if (!cur->getTerminator()) {
                    cg.b->CreateBr(bbEnd);
                    noMatch = cg.b->GetInsertBlock();
                }
            }
            for (auto &seg : segs) {
                if (seg.entry->getTerminator()) continue;
                llvm::BasicBlock *ip = cg.b->GetInsertBlock();
                cg.b->SetInsertPoint(seg.entry);
                cg.b->CreateUnreachable();
                cg.b->SetInsertPoint(ip);
            }
            cg.controlFlow.popBreak();
            switchScope.pop();
            if (switchExitUnreachable(bbEnd)) {
                /* Every segment returned: code after the switch cannot run, so
                 * keep the running values instead of merging.  bbEnd is still
                 * terminated to keep the IR well-formed, but leaving the insert
                 * point on it is unsafe: a *following* statement would be
                 * appended after the `unreachable` ("Terminator found in the
                 * middle of a basic block!"), and an enclosing if/loop would
                 * wire no edge into its merge yet still name bbEnd as a PHI
                 * incoming (its `!tail->getTerminator()` test sees the
                 * terminator and skips the edge).  Open a fresh block the way
                 * break/continue do, so the enclosing construct sees an
                 * ordinary, un-terminated tail and stays consistent. */
                cg.b->SetInsertPoint(bbEnd);
                cg.b->CreateUnreachable();
                cg.err = savedErr;
                if (cg.err == 0)
                    cg.b->SetInsertPoint(
                        llvm::BasicBlock::Create(*cg.ctx, "dead", cg.fn));
                break;
            }
            cg.b->SetInsertPoint(bbEnd);
            std::set<std::string> mergeNamesC;
            for (const auto &kv : snap) mergeNamesC.insert(kv.first);
            if (lastTail)
                for (const auto &kv : cg.lvalues) mergeNamesC.insert(kv.first);
            for (const auto &bs : brk.snaps)
                for (const auto &kv : bs.second) mergeNamesC.insert(kv.first);
            for (const auto &name : mergeNamesC) {
                llvm::Value *v = nullptr;
                auto sit = snap.find(name);
                if (sit != snap.end()) {
                    v = sit->second;
                } else {
                    llvm::Type *ty = nullptr;
                    if (lastTail) {
                        auto lit = cg.lvalues.find(name);
                        if (lit != cg.lvalues.end()) ty = lit->second->getType();
                    }
                    if (!ty) {
                        for (const auto &bs : brk.snaps) {
                            auto bit = bs.second.find(name);
                            if (bit != bs.second.end()) {
                                ty = bit->second->getType();
                                break;
                            }
                        }
                    }
                    if (!ty) continue;
                    v = llvm::UndefValue::get(ty);
                }
                llvm::PHINode *e = cg.b->CreatePHI(
                    v->getType(), (unsigned)brk.snaps.size() +
                                      (lastTail ? 1u : 0u) +
                                      (noMatch ? 1u : 0u),
                    name);
                if (noMatch)
                    addPhiIncoming(cg, e, v, noMatch);
                if (lastTail) {
                    auto lit = cg.lvalues.find(name);
                    addPhiIncoming(cg, e, lit != cg.lvalues.end() ? lit->second : v,
                                   lastTail);
                }
                for (auto &bs : brk.snaps) {
                    auto it = bs.second.find(name);
                    addPhiIncoming(cg, e, it != bs.second.end() ? it->second : v,
                                   bs.first);
                }
                if (cg.err == 1) return;
                cg.lvalues[name] = e;
            }
            cg.err = savedErr;
            break;
        }

        llvm::BasicBlock *check =
            llvm::BasicBlock::Create(*cg.ctx, "switch.check", cg.fn);
        cg.b->CreateBr(check);
        for (auto &seg : segs) {
            for (auto *v : seg.vals) {
                llvm::BasicBlock *next = llvm::BasicBlock::Create(
                    *cg.ctx, "switch.check", cg.fn);
                cg.b->SetInsertPoint(check);
                llvm::Value *eq = cg.b->CreateICmpEQ(cond, v);
                cg.b->CreateCondBr(eq, seg.entry, next);
                check = next;
            }
        }
        llvm::BasicBlock *defEntry = nullptr;
        for (auto &seg : segs)
            if (seg.isDef) { defEntry = seg.entry; break; }
        cg.b->SetInsertPoint(check);
        cg.b->CreateBr(defEntry ? defEntry : bbEnd);

        llvm::BasicBlock *lastTail = nullptr;
        /* Each case/default is entered from the dispatch checks with the
         * pre-switch lvalues.  Emitting case N with case N-1's lvalues still
         * in cg.lvalues made a later case's loop PHI read a value defined
         * only inside an earlier case ("Instruction does not dominate all
         * uses!") — broken IR that AGX rejects when the value stays live
         * (CTS control_flow capture / XFB).  Fall-through merges dispatch
         * (snap) with the previous segment's values at the case entry. */
        llvm::BasicBlock *fallFrom = nullptr;
        std::map<std::string, llvm::Value *> fallVals;
        for (size_t i = 0; i < segs.size(); i++) {
            cg.err = 0;
            cg.b->SetInsertPoint(segs[i].entry);
            if (!fallFrom) {
                cg.lvalues = snap;
            } else {
                cg.lvalues.clear();
                for (const auto &kv : snap) {
                    llvm::Value *disp = kv.second;
                    auto fit = fallVals.find(kv.first);
                    llvm::Value *fall =
                        (fit != fallVals.end() &&
                         fit->second->getType() == disp->getType())
                            ? fit->second
                            : disp;
                    if (fall == disp) {
                        cg.lvalues[kv.first] = disp;
                        continue;
                    }
                    auto *phi = llvm::PHINode::Create(
                        disp->getType(), 2u, kv.first, segs[i].entry);
                    for (llvm::BasicBlock *pred :
                         llvm::predecessors(segs[i].entry)) {
                        addPhiIncoming(cg, phi,
                            pred == fallFrom ? fall : disp, pred);
                    }
                    if (cg.err == 1) return;
                    cg.lvalues[kv.first] = phi;
                }
                for (const auto &kv : fallVals) {
                    if (cg.lvalues.count(kv.first))
                        continue;
                    cg.lvalues[kv.first] = kv.second;
                }
                /* PHIs were appended to the entry; continue after them. */
                cg.b->SetInsertPoint(segs[i].entry);
            }
            for (auto *s : segs[i].stmts) {
                emitStmt(cg, s, mod, locals, deps);
                if (cg.err == 1) return;
            }
            llvm::BasicBlock *tail = cg.b->GetInsertBlock();
            fallFrom = nullptr;
            fallVals.clear();
            if (!tail->getTerminator()) {
                if (tail->hasNPredecessors(0)) {
                    /* Dead block left by break/continue/return in a nested
                     * construct: nothing falls through from it, so it must not
                     * become a live edge into the exit merge. */
                    cg.b->CreateUnreachable();
                } else if (i + 1 < segs.size()) {
                    cg.b->CreateBr(segs[i + 1].entry);
                    fallFrom = tail;
                    fallVals = cg.lvalues;
                } else {
                    cg.b->CreateBr(bbEnd);
                    lastTail = tail;
                }
            }
        }
        cg.controlFlow.popBreak();
        switchScope.pop();

        if (switchExitUnreachable(bbEnd)) {
            /* Every segment returned: see the constant-condition path above
             * (a fresh dead block keeps following statements -- and the
             * enclosing if/loop's merge wiring -- consistent). */
            cg.b->SetInsertPoint(bbEnd);
            cg.b->CreateUnreachable();
            cg.err = savedErr;
            if (cg.err == 0)
                cg.b->SetInsertPoint(
                    llvm::BasicBlock::Create(*cg.ctx, "dead", cg.fn));
            break;
        }
        cg.b->SetInsertPoint(bbEnd);
        /* Merge over the union of pre-switch lvalues and anything first
         * assigned inside the switch (builtins like gl_Position are only
         * added to cg.lvalues when a case assigns them).  A name absent
         * from snap enters with an undefined value on edges where it was
         * never written. */
        std::set<std::string> mergeNames;
        for (auto &kv : snap) mergeNames.insert(kv.first);
        if (lastTail)
            for (auto &kv : cg.lvalues) mergeNames.insert(kv.first);
        for (const auto &bs : brk.snaps)
            for (const auto &kv : bs.second) mergeNames.insert(kv.first);
        for (const auto &name : mergeNames) {
            llvm::Value *v = nullptr;
            auto sit = snap.find(name);
            if (sit != snap.end()) {
                v = sit->second;
            } else {
                llvm::Type *ty = nullptr;
                if (lastTail) {
                    auto lit = cg.lvalues.find(name);
                    if (lit != cg.lvalues.end()) ty = lit->second->getType();
                }
                if (!ty) {
                    for (const auto &bs : brk.snaps) {
                        auto bit = bs.second.find(name);
                        if (bit != bs.second.end()) {
                            ty = bit->second->getType();
                            break;
                        }
                    }
                }
                if (!ty) continue;
                v = llvm::UndefValue::get(ty);
            }
            llvm::PHINode *e = cg.b->CreatePHI(
                v->getType(),
                (unsigned)brk.snaps.size() + (lastTail ? 1u : 0u) +
                    (defEntry ? 0u : 1u),
                name);
            /* No default label: the last check block falls through to
             * the exit carrying the entry values. */
            if (!defEntry)
                addPhiIncoming(cg, e, v, check);
            if (lastTail) {
                auto lit = cg.lvalues.find(name);
                addPhiIncoming(cg, e, lit != cg.lvalues.end() ? lit->second : v,
                               lastTail);
            }
            for (auto &bs : brk.snaps) {
                auto it = bs.second.find(name);
                addPhiIncoming(cg, e, it != bs.second.end() ? it->second : v,
                               bs.first);
            }
            if (cg.err == 1) return;
            cg.lvalues[name] = e;
        }
        cg.err = savedErr;
        break;
    }
    case MGL_STMT_BREAK:
    case MGL_STMT_CONTINUE: {
        if (st->kind == MGL_STMT_BREAK) {
            BreakCtx *bc = cg.controlFlow.currentBreak();
            if (!bc) {
                cg.err = 1;
                cg.errmsg = "codegen: break outside of a loop or switch";
                return;
            }
            bc->snaps.push_back(
                {cg.b->GetInsertBlock(),
                 snapshotLvaluesAtDepth(cg, bc->scopeDepth)});
            cg.b->CreateBr(bc->endBB);
        } else {
            LoopCtx *lc = cg.controlFlow.currentLoop();
            if (!lc) {
                cg.err = 1;
                cg.errmsg = "codegen: continue outside of a loop";
                return;
            }
            auto snap = snapshotLvaluesAtDepth(cg, lc->scopeDepth);
            if (lc->incrBB) {
                lc->contSnaps.push_back({cg.b->GetInsertBlock(), std::move(snap)});
                cg.b->CreateBr(lc->incrBB);
            } else {
                for (auto &kv : lc->phis) {
                    auto sit = snap.find(kv.first);
                    addPhiIncoming(cg, kv.second,
                                   sit != snap.end() ? sit->second : kv.second,
                                   cg.b->GetInsertBlock());
                }
                if (cg.err == 1) return;
                cg.b->CreateBr(lc->condBB);
            }
        }
        /* Code after break/continue is unreachable; emit it into a fresh
         * block so the following statements keep a valid insert point. */
        cg.b->SetInsertPoint(
            llvm::BasicBlock::Create(*cg.ctx, "dead", cg.fn));
        break;
    }
    default:
        cg.err = 1;
        cg.errmsg = std::string("codegen: unhandled statement kind ") +
                    std::to_string((int)st->kind);
        break;
    }
}

} /* namespace air */
} /* namespace mgl */
