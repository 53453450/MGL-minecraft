/* Software sampler reduction for targets whose native reduction mode is inert. */
/* Fast programs omit this body (cg.softwareSamplerReduction == false).
 * Reduction-capable metallibs always run the select footprint; bind those
 * only when a MIN/MAX sampler is active so ordinary draws stay cheap. */
static llvm::Value *emitSamplerReduction(
    Codegen &cg, const char *samplerName, uint32_t constArrayIndex,
    llvm::Value *arrayIndex, llvm::Value *tex, llvm::Value *smp,
    llvm::Value *coord, llvm::Value *arrayLayer, MGLIRTexKind kind,
    MGLIRScalar texel, bool explicitLod, llvm::Value *lodValue,
    bool hasOffset, llvm::Value *sampleOffset,
    llvm::Value *gradDpdx, llvm::Value *gradDpdy,
    llvm::Value *nativeResult)
{
    if (!cg.softwareSamplerReduction)
        return nativeResult;
    if (!cg.resources.samplerWrapPtr || !tex || !smp || !coord || !nativeResult)
        return nativeResult;
    if (!samplerName || strcmp(samplerName, "<bindless>") == 0)
        return nativeResult;
    const bool isRect = (kind == MGLIR_TEX_2D_RECT);
    const bool supported =
        kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY ||
        kind == MGLIR_TEX_2D || kind == MGLIR_TEX_2D_ARRAY ||
        isRect || kind == MGLIR_TEX_3D || kind == MGLIR_TEX_CUBE;
    if (!supported) return nativeResult;

    auto found = cg.resources.texMetalIndex.find(samplerName);
    if (found == cg.resources.texMetalIndex.end())
        return nativeResult;
    const uint32_t baseSlot = found->second + constArrayIndex;
    if (!arrayIndex && baseSlot >= MGL_SAMPLER_WRAP_SLOT_COUNT)
        return nativeResult;

    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Type *f32 = cg.b->getFloatTy();
    auto *v4 = llvm::FixedVectorType::get(
        texel == MGLIR_SCALAR_FLOAT ? f32 : i32, 4);
    llvm::Value *rawSlotIndex = arrayIndex
        ? cg.b->CreateAdd(cg.b->getInt32(baseSlot), arrayIndex)
        : cg.b->getInt32(baseSlot);
    llvm::Value *slotInBounds = arrayIndex
        ? cg.b->CreateICmpULT(rawSlotIndex,
                              cg.b->getInt32(MGL_SAMPLER_WRAP_SLOT_COUNT))
        : cg.b->getInt1(true);
    llvm::Value *slotIndex = arrayIndex
        ? cg.b->CreateSelect(slotInBounds, rawSlotIndex, cg.b->getInt32(0))
        : rawSlotIndex;
    llvm::Value *table = cg.b->CreateBitCast(
        cg.resources.samplerWrapPtr, i32->getPointerTo(2));
    llvm::Value *slotBase = cg.b->CreateMul(slotIndex, cg.b->getInt32(13));
    auto tableWord = [&](uint32_t word) {
        return cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, table,
                cg.b->CreateAdd(slotBase, cg.b->getInt32(word))), llvm::Align(4));
    };
    llvm::Value *rawMode = tableWord(3);
    llvm::Value *mode = cg.b->CreateAnd(rawMode, cg.b->getInt32(3u));
    llvm::Value *isCustomBorder = cg.b->CreateICmpNE(
        cg.b->CreateAnd(rawMode,
                        cg.b->getInt32(MGL_SAMPLER_WRAP_FLAG_CUSTOM_BORDER)),
        cg.b->getInt32(0));
    llvm::Value *isReduction = cg.b->CreateICmpNE(mode, cg.b->getInt32(0));
    llvm::Value *useSoftware = cg.b->CreateAnd(
        slotInBounds,
        texel == MGLIR_SCALAR_FLOAT
            ? cg.b->CreateOr(isReduction, isCustomBorder)
            : isReduction);
    llvm::Value *filters = tableWord(8);
    llvm::Value *minFilter = cg.b->CreateAnd(filters, cg.b->getInt32(0xffff));
    llvm::Value *magFilter = cg.b->CreateLShr(filters, 16);
    llvm::Value *wrapModes[3] = {tableWord(0), tableWord(1), tableWord(2)};
    llvm::Value *border = llvm::UndefValue::get(v4);
    for (uint32_t c = 0; c < 4; ++c) {
        llvm::Value *component = tableWord(4 + c);
        if (texel == MGLIR_SCALAR_FLOAT) {
            component = cg.b->CreateBitCast(tableWord(9 + c), f32);
        }
        border = cg.b->CreateInsertElement(border, component, c);
    }

    auto component = [&](llvm::Value *v, uint32_t index) -> llvm::Value * {
        if (v->getType()->isVectorTy()) {
            auto *vt = llvm::cast<llvm::FixedVectorType>(v->getType());
            if (index < vt->getNumElements())
                return cg.b->CreateExtractElement(v, index);
            return llvm::ConstantFP::get(f32, 0.0);
        }
        return index == 0 ? v : llvm::ConstantFP::get(f32, 0.0);
    };
    auto vecFrom = [&](llvm::ArrayRef<llvm::Value *> values) {
        llvm::Type *type = llvm::FixedVectorType::get(f32, values.size());
        llvm::Value *result = llvm::UndefValue::get(type);
        for (size_t i = 0; i < values.size(); ++i)
            result = cg.b->CreateInsertElement(result, values[i], (uint64_t)i);
        return result;
    };

    llvm::Value *sourceCoord = coord;
    llvm::Value *cubeFace = nullptr;
    if (kind == MGLIR_TEX_CUBE) {
        llvm::Value *x = component(coord, 0);
        llvm::Value *y = component(coord, 1);
        llvm::Value *z = component(coord, 2);
        auto abs1 = [&](llvm::Value *v) {
            return cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, v);
        };
        llvm::Value *ax = abs1(x), *ay = abs1(y), *az = abs1(z);
        llvm::Value *xMajor = cg.b->CreateAnd(
            cg.b->CreateFCmpOGE(ax, ay), cg.b->CreateFCmpOGE(ax, az));
        llvm::Value *yMajor = cg.b->CreateFCmpOGE(ay, az);
        llvm::Value *xPositive = cg.b->CreateFCmpOGE(
            x, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *yPositive = cg.b->CreateFCmpOGE(
            y, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *zPositive = cg.b->CreateFCmpOGE(
            z, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *major = cg.b->CreateSelect(
            xMajor, ax, cg.b->CreateSelect(yMajor, ay, az));
        major = cg.b->CreateSelect(
            cg.b->CreateFCmpONE(major, llvm::ConstantFP::get(f32, 0.0)), major,
            llvm::ConstantFP::get(f32, 1.0));
        llvm::Value *u = cg.b->CreateSelect(
            xMajor, cg.b->CreateSelect(xPositive, cg.b->CreateFNeg(z), z),
            cg.b->CreateSelect(yMajor, x,
                cg.b->CreateSelect(zPositive, x, cg.b->CreateFNeg(x))));
        llvm::Value *v = cg.b->CreateSelect(
            xMajor, cg.b->CreateFNeg(y),
            cg.b->CreateSelect(yMajor,
                cg.b->CreateSelect(yPositive, z, cg.b->CreateFNeg(z)),
                cg.b->CreateFNeg(y)));
        llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
        llvm::Value *one = llvm::ConstantFP::get(f32, 1.0);
        u = cg.b->CreateFMul(
            cg.b->CreateFAdd(cg.b->CreateFDiv(u, major), one), half);
        v = cg.b->CreateFMul(
            cg.b->CreateFAdd(cg.b->CreateFDiv(v, major), one), half);
        coord = vecFrom({u, v});
        llvm::Value *xFace = cg.b->CreateSelect(
            xPositive, cg.b->getInt32(0), cg.b->getInt32(1));
        llvm::Value *yFace = cg.b->CreateSelect(
            yPositive, cg.b->getInt32(2), cg.b->getInt32(3));
        llvm::Value *zFace = cg.b->CreateSelect(
            zPositive, cg.b->getInt32(4), cg.b->getInt32(5));
        cubeFace = cg.b->CreateSelect(
            xMajor, xFace, cg.b->CreateSelect(yMajor, yFace, zFace));
    }

    const char *mipSuffix =
        (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_2D || isRect) ? "texture_2d"
        : (kind == MGLIR_TEX_1D_ARRAY || kind == MGLIR_TEX_2D_ARRAY)
            ? "texture_2d_array"
        : kind == MGLIR_TEX_3D ? "texture_3d" : "texture_cube";

    const bool fragment = cg.stage == MGL_STAGE_FRAGMENT;
    llvm::Value *lod = llvm::ConstantFP::get(f32, 0.0);
    if (isRect) {
        lod = llvm::ConstantFP::get(f32, 0.0);
    } else if (gradDpdx && gradDpdy) {
        uint32_t gdims = (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY) ? 1u
            : (kind == MGLIR_TEX_2D || kind == MGLIR_TEX_2D_ARRAY ||
               kind == MGLIR_TEX_CUBE) ? 2u : 3u;
        llvm::Value *sx2 = llvm::ConstantFP::get(f32, 0.0);
        llvm::Value *sy2 = llvm::ConstantFP::get(f32, 0.0);
        for (uint32_t axis = 0; axis < gdims; ++axis) {
            const char *query = axis == 0 ? "width" : axis == 1 ? "height" : "depth";
            llvm::Value *dim = cg.b->CreateSIToFP(
                callAirFn(cg, (std::string("air.get_") + query + "_" + mipSuffix).c_str(),
                          i32, {tex, cg.b->getInt32(0)}), f32);
            llvm::Value *gx = cg.b->CreateFMul(component(gradDpdx, axis), dim);
            llvm::Value *gy = cg.b->CreateFMul(component(gradDpdy, axis), dim);
            sx2 = cg.b->CreateFAdd(sx2, cg.b->CreateFMul(gx, gx));
            sy2 = cg.b->CreateFAdd(sy2, cg.b->CreateFMul(gy, gy));
        }
        llvm::Value *rho = cg.b->CreateIntrinsic(
            llvm::Intrinsic::sqrt, {f32},
            {cg.b->CreateIntrinsic(llvm::Intrinsic::maxnum, {f32}, {sx2, sy2})});
        lod = cg.b->CreateIntrinsic(llvm::Intrinsic::log2, {f32}, {rho});
    } else if (explicitLod && lodValue) {
        lod = coerceScalar(cg, lodValue, MGLIR_SCALAR_FLOAT);
    } else if (fragment) {
        if (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY) {
            const char *wFn = (kind == MGLIR_TEX_1D_ARRAY)
                ? "air.get_width_texture_2d_array"
                : "air.get_width_texture_2d";
            llvm::Value *x = component(coord, 0);
            llvm::Value *width = cg.b->CreateSIToFP(
                callAirFn(cg, wFn, i32, {tex, cg.b->getInt32(0)}), f32);
            llvm::Value *dx = callAirFn(cg, "air.dfdx.f32", f32, {x});
            llvm::Value *dy = callAirFn(cg, "air.dfdy.f32", f32, {x});
            if (cg.resources.lodBiasPtr) {
                llvm::Value *sx = nullptr, *sy = nullptr;
                loadLodDerivScales(cg, &sx, &sy);
                dx = cg.b->CreateFMul(dx, sx);
                dy = cg.b->CreateFMul(dy, sy);
            }
            auto abs1 = [&](llvm::Value *v) {
                return cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, v);
            };
            llvm::Value *rho = cg.b->CreateIntrinsic(
                llvm::Intrinsic::maxnum, {f32},
                {abs1(cg.b->CreateFMul(dx, width)),
                 abs1(cg.b->CreateFMul(dy, width))});
            lod = cg.b->CreateIntrinsic(llvm::Intrinsic::log2, {f32}, {rho});
        } else {
            const char *suffix = kind == MGLIR_TEX_2D ? "texture_2d"
                : kind == MGLIR_TEX_2D_ARRAY ? "texture_2d_array"
                : kind == MGLIR_TEX_3D ? "texture_3d" : "texture_cube";
            std::string fn = std::string("air.calculate_clamped_lod_") + suffix;
            lod = callAirFn(cg, fn.c_str(), f32,
                            {tex, smp, kind == MGLIR_TEX_CUBE ? sourceCoord : coord,
                             cg.b->getInt32(0)});
            if (cg.resources.lodBiasPtr && kind != MGLIR_TEX_CUBE) {
                llvm::Value *sx = nullptr, *sy = nullptr;
                loadLodDerivScales(cg, &sx, &sy);
                llvm::Value *smax = cg.b->CreateIntrinsic(
                    llvm::Intrinsic::maxnum, {f32}, {sx, sy});
                lod = cg.b->CreateFAdd(
                    lod,
                    cg.b->CreateIntrinsic(llvm::Intrinsic::log2, {f32}, {smax}));
            }
        }
        if (cg.resources.lodBiasPtr) {
            lod = cg.b->CreateFAdd(
                lod, emitCombinedLodBias(cg, samplerName, lodValue));
        } else if (lodValue) {
            lod = cg.b->CreateFAdd(
                lod, coerceScalar(cg, lodValue, MGLIR_SCALAR_FLOAT));
        }
    }

    llvm::Value *levelCount = isRect
        ? cg.b->getInt32(1)
        : callAirFn(
              cg, (std::string("air.get_num_mip_levels_") + mipSuffix).c_str(),
              i32, {tex});
    auto clampLevel = [&](llvm::Value *level) {
        level = cg.b->CreateSelect(cg.b->CreateICmpSGT(level, cg.b->getInt32(0)),
                                   level, cg.b->getInt32(0));
        llvm::Value *last = cg.b->CreateSub(levelCount, cg.b->getInt32(1));
        return cg.b->CreateSelect(cg.b->CreateICmpSGT(level, last), last, level);
    };
    auto floatToLevel = [&](llvm::Value *v) {
        return cg.b->CreateFPToSI(v, i32);
    };
    llvm::Value *floorLod = cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor, lod);
    llvm::Value *nearestLod = cg.b->CreateUnaryIntrinsic(
        llvm::Intrinsic::floor,
        cg.b->CreateFAdd(lod, llvm::ConstantFP::get(f32, 0.5)));
    llvm::Value *useMin = explicitLod || !fragment
        ? cg.b->getInt1(true)
        : cg.b->CreateFCmpOGT(lod, llvm::ConstantFP::get(f32, 0.0));
    llvm::Value *filter = cg.b->CreateSelect(useMin, minFilter, magFilter);
    auto filterIs = [&](GLint value) {
        return cg.b->CreateICmpEQ(filter, cg.b->getInt32(value));
    };
    llvm::Value *hasMips = cg.b->CreateOr(
        cg.b->CreateOr(filterIs(GL_NEAREST_MIPMAP_NEAREST),
                       filterIs(GL_LINEAR_MIPMAP_NEAREST)),
        cg.b->CreateOr(filterIs(GL_NEAREST_MIPMAP_LINEAR),
                       filterIs(GL_LINEAR_MIPMAP_LINEAR)));
    llvm::Value *linear = cg.b->CreateOr(
        cg.b->CreateOr(filterIs(GL_LINEAR), filterIs(GL_LINEAR_MIPMAP_NEAREST)),
        filterIs(GL_LINEAR_MIPMAP_LINEAR));
    llvm::Value *mipLinear = cg.b->CreateOr(
        filterIs(GL_NEAREST_MIPMAP_LINEAR), filterIs(GL_LINEAR_MIPMAP_LINEAR));
    llvm::Value *levelA = isRect
        ? cg.b->getInt32(0)
        : clampLevel(cg.b->CreateSelect(
              cg.b->CreateAnd(useMin, hasMips),
              cg.b->CreateSelect(mipLinear, floatToLevel(floorLod),
                                 floatToLevel(nearestLod)),
              cg.b->getInt32(0)));
    llvm::Value *levelB = isRect
        ? cg.b->getInt32(0)
        : clampLevel(cg.b->CreateSelect(
              cg.b->CreateAnd(useMin, mipLinear),
              cg.b->CreateAdd(floatToLevel(floorLod), cg.b->getInt32(1)),
              levelA));

    auto *readRet = llvm::StructType::get(*cg.ctx, {v4, cg.b->getInt8Ty()});
    const char *readSuffix = kind == MGLIR_TEX_3D ? "texture_3d" :
        (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_2D || isRect) ? "texture_2d" :
        kind == MGLIR_TEX_CUBE ? "texture_cube" : "texture_2d_array";
    std::string readName = std::string("air.read_") + readSuffix +
        (texel == MGLIR_SCALAR_FLOAT ? ".v4f32"
         : texel == MGLIR_SCALAR_INT ? ".s.v4i32" : ".u.v4i32");

    auto reduce = [&](llvm::Value *a, llvm::Value *b, bool isMin) -> llvm::Value * {
        if (texel == MGLIR_SCALAR_FLOAT) {
            return cg.b->CreateIntrinsic(isMin ? llvm::Intrinsic::minnum
                                               : llvm::Intrinsic::maxnum,
                                         {a->getType()}, {a, b});
        }
        llvm::CmpInst::Predicate pred;
        if (isMin)
            pred = texel == MGLIR_SCALAR_UINT ? llvm::CmpInst::ICMP_ULT
                                               : llvm::CmpInst::ICMP_SLT;
        else
            pred = texel == MGLIR_SCALAR_UINT ? llvm::CmpInst::ICMP_UGT
                                               : llvm::CmpInst::ICMP_SGT;
        return cg.b->CreateSelect(cg.b->CreateICmp(pred, a, b), a, b);
    };

    auto sampleLevel = [&](llvm::Value *level) -> llvm::Value * {
        uint32_t dims = (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY) ? 1u
            : (kind == MGLIR_TEX_2D || kind == MGLIR_TEX_2D_ARRAY ||
               isRect || kind == MGLIR_TEX_CUBE) ? 2u : 3u;
        llvm::Value *sizes[3] = {nullptr, nullptr, nullptr};
        llvm::Value *coords[3] = {nullptr, nullptr, nullptr};
        for (uint32_t axis = 0; axis < dims; ++axis) {
            const char *query = axis == 0 ? "width" : axis == 1 ? "height" : "depth";
            sizes[axis] = callAirFn(
                cg, (std::string("air.get_") + query + "_" + mipSuffix).c_str(),
                i32, {tex, level});
            coords[axis] = component(coord, axis);
        }
        auto texelCoord = [&](uint32_t axis) {
            return isRect
                ? coords[axis]
                : cg.b->CreateFMul(coords[axis],
                                   cg.b->CreateSIToFP(sizes[axis], f32));
        };
        auto nearestIndex = [&](uint32_t axis) {
            return cg.b->CreateFPToSI(
                cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor,
                                           texelCoord(axis)),
                i32);
        };
        auto linearIndex = [&](uint32_t axis) {
            llvm::Value *p = cg.b->CreateFSub(
                texelCoord(axis), llvm::ConstantFP::get(f32, 0.5));
            return cg.b->CreateFPToSI(
                cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor, p), i32);
        };
        auto readAt = [&](llvm::Value *const *indices) -> llvm::Value * {
            llvm::Value *wrapped[3] = {nullptr, nullptr, nullptr};
            llvm::Value *oob = cg.b->getInt1(false);
            for (uint32_t axis = 0; axis < dims; ++axis) {
                llvm::Value *t = indices[axis];
                if (hasOffset && sampleOffset) {
                    llvm::Value *offAxis = sampleOffset->getType()->isVectorTy()
                        ? (axis < llvm::cast<llvm::FixedVectorType>(
                                      sampleOffset->getType())
                                      ->getNumElements()
                               ? cg.b->CreateExtractElement(sampleOffset, axis)
                               : cg.b->getInt32(0))
                        : (axis == 0 ? sampleOffset : cg.b->getInt32(0));
                    t = cg.b->CreateAdd(t, offAxis);
                }
                llvm::Value *n = sizes[axis];
                llvm::Value *wrap = wrapModes[axis];
                llvm::Value *zero = cg.b->getInt32(0);
                llvm::Value *n1 = cg.b->CreateSub(n, cg.b->getInt32(1));
                llvm::Value *nSafe = cg.b->CreateSelect(
                    cg.b->CreateICmpSGT(n, zero), n, cg.b->getInt32(1));
                llvm::Value *rem = cg.b->CreateSRem(t, nSafe);
                rem = cg.b->CreateSelect(cg.b->CreateICmpSLT(rem, zero),
                                         cg.b->CreateAdd(rem, nSafe), rem);
                llvm::Value *period = cg.b->CreateMul(nSafe, cg.b->getInt32(2));
                llvm::Value *mirror = cg.b->CreateSRem(t, period);
                mirror = cg.b->CreateSelect(cg.b->CreateICmpSLT(mirror, zero),
                    cg.b->CreateAdd(mirror, period), mirror);
                mirror = cg.b->CreateSelect(cg.b->CreateICmpSGE(mirror, nSafe),
                    cg.b->CreateSub(cg.b->CreateSub(period, mirror),
                                    cg.b->getInt32(1)), mirror);
                llvm::Value *edge = cg.b->CreateSelect(
                    cg.b->CreateICmpSLT(t, zero), zero, t);
                edge = cg.b->CreateSelect(cg.b->CreateICmpSGT(edge, n1), n1, edge);
                llvm::Value *mirrorEdge = cg.b->CreateSelect(
                    cg.b->CreateICmpSLT(t, zero),
                    cg.b->CreateSub(cg.b->CreateNeg(t), cg.b->getInt32(1)), t);
                mirrorEdge = cg.b->CreateSelect(
                    cg.b->CreateICmpSGT(mirrorEdge, n1), n1, mirrorEdge);
                llvm::Value *axisOob = cg.b->CreateOr(
                    cg.b->CreateICmpSLT(t, zero), cg.b->CreateICmpSGE(t, n));
                llvm::Value *isBorder = cg.b->CreateICmpEQ(
                    wrap, cg.b->getInt32(GL_CLAMP_TO_BORDER));
                oob = cg.b->CreateOr(oob, cg.b->CreateAnd(isBorder, axisOob));
                llvm::Value *result = edge;
                result = cg.b->CreateSelect(cg.b->CreateICmpEQ(
                    wrap, cg.b->getInt32(GL_REPEAT)), rem, result);
                result = cg.b->CreateSelect(cg.b->CreateICmpEQ(
                    wrap, cg.b->getInt32(GL_MIRRORED_REPEAT)), mirror, result);
                result = cg.b->CreateSelect(cg.b->CreateICmpEQ(
                    wrap, cg.b->getInt32(GL_MIRROR_CLAMP_TO_EDGE)), mirrorEdge, result);
                wrapped[axis] = result;
            }
            std::vector<llvm::Value *> args = {tex};
            const uint32_t readDims =
                (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY) ? 2u : dims;
            llvm::Value *xyz = llvm::UndefValue::get(
                llvm::FixedVectorType::get(i32, readDims));
            for (uint32_t axis = 0; axis < readDims; ++axis) {
                llvm::Value *index = axis < dims ? wrapped[axis] : cg.b->getInt32(0);
                xyz = cg.b->CreateInsertElement(xyz, index, axis);
            }
            args.push_back(xyz);
            if (kind == MGLIR_TEX_1D_ARRAY || kind == MGLIR_TEX_2D_ARRAY)
                args.push_back(arrayLayer ? arrayLayer : cg.b->getInt32(0));
            if (kind == MGLIR_TEX_CUBE) args.push_back(cubeFace);
            args.push_back(level);
            args.push_back(cg.b->getInt32(0));
            llvm::Value *read = callAirFn(cg, readName.c_str(), readRet, args);
            llvm::Value *value = cg.b->CreateExtractValue(read, 0);
            return cg.b->CreateSelect(oob, border, value);
        };
        llvm::Value *nearestIndices[3] = {nullptr, nullptr, nullptr};
        llvm::Value *linearIndices[3] = {nullptr, nullptr, nullptr};
        llvm::Value *linearFract[3] = {nullptr, nullptr, nullptr};
        for (uint32_t axis = 0; axis < dims; ++axis) {
            nearestIndices[axis] = nearestIndex(axis);
            linearIndices[axis] = linearIndex(axis);
            llvm::Value *p = cg.b->CreateFSub(
                texelCoord(axis), llvm::ConstantFP::get(f32, 0.5));
            linearFract[axis] = cg.b->CreateFSub(
                p, cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor, p));
        }
        llvm::Value *nearest = readAt(nearestIndices);
        llvm::Value *lo = nullptr, *hi = nullptr, *average = nullptr;
        llvm::Value *taps[8] = {nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr};
        for (uint32_t item = 0; item < (1u << dims); ++item) {
            llvm::Value *indices[3] = {nullptr, nullptr, nullptr};
            for (uint32_t axis = 0; axis < dims; ++axis)
                indices[axis] = cg.b->CreateAdd(
                    linearIndices[axis], cg.b->getInt32((item >> axis) & 1u));
            llvm::Value *value = readAt(indices);
            taps[item] = value;
            lo = item == 0 ? value : reduce(lo, value, true);
            hi = item == 0 ? value : reduce(hi, value, false);
        }
        if (texel == MGLIR_SCALAR_FLOAT) {
            auto lerp = [&](llvm::Value *v0, llvm::Value *v1, llvm::Value *f) {
                llvm::Value *fv = cg.b->CreateVectorSplat(4, f);
                return cg.b->CreateFAdd(
                    v0, cg.b->CreateFMul(cg.b->CreateFSub(v1, v0), fv));
            };
            if (dims == 1u) {
                average = lerp(taps[0], taps[1], linearFract[0]);
            } else if (dims == 2u) {
                llvm::Value *row0 = lerp(taps[0], taps[1], linearFract[0]);
                llvm::Value *row1 = lerp(taps[2], taps[3], linearFract[0]);
                average = lerp(row0, row1, linearFract[1]);
            } else {
                llvm::Value *r00 = lerp(taps[0], taps[1], linearFract[0]);
                llvm::Value *r01 = lerp(taps[2], taps[3], linearFract[0]);
                llvm::Value *r10 = lerp(taps[4], taps[5], linearFract[0]);
                llvm::Value *r11 = lerp(taps[6], taps[7], linearFract[0]);
                llvm::Value *p0 = lerp(r00, r01, linearFract[1]);
                llvm::Value *p1 = lerp(r10, r11, linearFract[1]);
                average = lerp(p0, p1, linearFract[2]);
            }
        }
        if (!average) average = nearest;
        llvm::Value *linearValue = cg.b->CreateSelect(
            cg.b->CreateICmpEQ(mode, cg.b->getInt32(1)), lo,
            cg.b->CreateSelect(cg.b->CreateICmpEQ(mode, cg.b->getInt32(2)),
                               hi, average));
        return cg.b->CreateSelect(linear, linearValue, nearest);
    };

    llvm::Value *a = sampleLevel(levelA);
    llvm::Value *b = sampleLevel(levelB);
    llvm::Value *lo = reduce(a, b, true);
    llvm::Value *hi = reduce(a, b, false);
    llvm::Value *avgSoftware = a;
    if (texel == MGLIR_SCALAR_FLOAT && !isRect) {
        llvm::Value *fraction = cg.b->CreateFSub(lod, floorLod);
        avgSoftware = cg.b->CreateSelect(
            mipLinear, cg.b->CreateFAdd(
                a, cg.b->CreateFMul(cg.b->CreateFSub(b, a),
                                    cg.b->CreateVectorSplat(4, fraction))), a);
    }
    llvm::Value *software = cg.b->CreateSelect(
        cg.b->CreateICmpEQ(mode, cg.b->getInt32(1)), lo,
        cg.b->CreateSelect(cg.b->CreateICmpEQ(mode, cg.b->getInt32(2)),
                           hi, avgSoftware));
    return cg.b->CreateSelect(useSoftware, software, nativeResult);
}

