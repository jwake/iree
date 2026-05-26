// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/GPU/Passes.h"
#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/LLVMGPU/ConvertToLLVM.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-codegen-gpu-lower-memref-copy-to-nvvm"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_GPULOWERCOPYTONVGPUPASS
#include "iree/compiler/Codegen/Common/GPU/Passes.h.inc"

namespace {
//====---------------------------------------------------------------------===//
// Pass to lower workgroup memory copy to distibuted
// transfer_read/transfer_write ops.
//====---------------------------------------------------------------------===//

// For optimal performance we always want to copy 128 bits
static constexpr int kPreferredCopyNumBits = 128;

// Moves the copy into a single threaded forall.
static void distributeCopyToSingleThread(RewriterBase &rewriter,
                                         memref::CopyOp copy) {
  SmallVector<Attribute> mapping = {gpu::GPUThreadMappingAttr::get(
      rewriter.getContext(), gpu::MappingId::LinearDim0)};
  scf::ForallOp newForallOp = scf::ForallOp::create(
      rewriter, copy.getLoc(), ArrayRef<OpFoldResult>{rewriter.getIndexAttr(0)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)},
      /*outputs=*/ValueRange(), /*mapping=*/rewriter.getArrayAttr(mapping));
  rewriter.moveOpBefore(copy, newForallOp.getBody(),
                        newForallOp.getBody()->begin());
}

/// Distributes a copy with a thread mapping.
static void distributeCopyToThreads(RewriterBase &rewriter, memref::CopyOp copy,
                                    ArrayRef<OpFoldResult> tileSizes) {
  int64_t rank = tileSizes.size();
  assert(rank == copy.getTarget().getType().getRank() &&
         "tile size and copy rank mismatch");
  if (rank == 0) {
    distributeCopyToSingleThread(rewriter, copy);
    return;
  }

  Location loc = copy.getLoc();
  MLIRContext *context = rewriter.getContext();

  SmallVector<OpFoldResult> lowerBounds(rank, rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> upperBounds =
      memref::getMixedSizes(rewriter, loc, copy.getSource());

  SmallVector<Attribute> mapping;
  int idx = 0;
  for (int64_t i = 0, e = rank; i < e; ++i) {
    unsigned mappingId =
        static_cast<unsigned>(gpu::MappingId::LinearDim0) + idx++;
    mapping.push_back(gpu::GPUThreadMappingAttr::get(
        context, static_cast<gpu::MappingId>(mappingId)));
  }
  mapping = llvm::to_vector(llvm::reverse(mapping));

  scf::ForallOp newForallOp = scf::ForallOp::create(
      rewriter, copy.getLoc(), lowerBounds, upperBounds, tileSizes,
      /*outputs=*/ValueRange(), /*mapping=*/rewriter.getArrayAttr(mapping));

  rewriter.setInsertionPointToStart(newForallOp.getBody());

  AffineExpr d0, d1, d2;
  bindDims(context, d0, d1, d2);
  SmallVector<OpFoldResult> sizes;
  AffineMap minMap =
      AffineMap::get(/*dimCount=*/3, /*symbolCount=*/0, {d0, d1 - d2}, context);
  for (auto [ub, tileSize, iterator] : llvm::zip_equal(
           upperBounds, tileSizes, newForallOp.getInductionVars())) {
    std::optional<int64_t> staticUb = getConstantIntValue(ub);
    std::optional<int64_t> staticTileSize = getConstantIntValue(tileSize);
    if ((staticUb && staticTileSize &&
         staticUb.value() % staticTileSize.value() == 0) ||
        (staticTileSize.value_or(0) == 1)) {
      sizes.push_back(tileSize);
    } else {
      sizes.push_back(
          affine::AffineMinOp::create(
              rewriter, loc, rewriter.getIndexType(), minMap,
              ValueRange{
                  getValueOrCreateConstantIndexOp(rewriter, loc, tileSize),
                  getValueOrCreateConstantIndexOp(rewriter, loc, ub), iterator})
              .getResult());
    }
  }

  SmallVector<OpFoldResult> offsets =
      getAsOpFoldResult(newForallOp.getInductionVars());
  SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
  Value sourceTile = memref::SubViewOp::create(rewriter, loc, copy.getSource(),
                                               offsets, sizes, strides);
  Value targetTile = memref::SubViewOp::create(rewriter, loc, copy.getTarget(),
                                               offsets, sizes, strides);
  rewriter.replaceOpWithNewOp<memref::CopyOp>(copy, sourceTile, targetTile);
}

static SmallVector<OpFoldResult> getCopyTileSizes(Builder &b,
                                                  memref::CopyOp copy) {
  int64_t rank = copy.getTarget().getType().getRank();
  if (rank == 0) {
    return {};
  }

  SmallVector<OpFoldResult> tileSizes(rank - 1, b.getIndexAttr(1));
  int64_t elementBitWidth = llvm::cast<MemRefType>(copy.getTarget().getType())
                                .getElementTypeBitWidth();
  tileSizes.push_back(b.getIndexAttr(kPreferredCopyNumBits / elementBitWidth));
  return tileSizes;
}

} // namespace
namespace {

struct NVGPUCopyLowering : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;
  // Attempts to rewrite a memref.copy to use NVVM if possible.
  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    // auto loc = forOp.getLoc();
    // Does this loop represent a vectorized copy from global to shared memory?
    // - body contains only affine expressions, vector.transfer_read and a
    // vector.transfer_write
    // - the transfer_write writes the result of the transfer_read
    // - the source memref is in global memory space
    // - the target memref is in workgroup memory space

    rewriter.setInsertionPointToStart(forOp->getBlock());
    // auto barrierType = nvgpu::MBarrierGroupType::get(rewriter.getContext(), gpu::AddressSpaceAttr::get(rewriter.getContext(), gpu::AddressSpace::Workgroup));

    // auto mb = rewriter.create<nvgpu::MBarrierCreateOp>(loc, barrierType);

    rewriter.setInsertionPointAfter(forOp);


    // Create the mbarrier
    return success();
  }
};
} // namespace

namespace {
struct GPULowerCopyToNVGPUPass final
    : impl::GPULowerCopyToNVGPUPassBase<GPULowerCopyToNVGPUPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    mlir::FunctionOpInterface funcOp = getOperation();

    // return;
    // LowerToLLVMOptions options(context);
    // options.overrideIndexBitwidth(64);
    // LLVMTypeConverter llvmTypeConverter(context, options);
    // /// device-side async tokens cannot be materialized in nvvm. We just
    // /// convert them to a dummy i32 type in order to easily drop them during
    // /// conversion.
    // populateGpuMemorySpaceAttributeConversions(
    //     llvmTypeConverter, [](gpu::AddressSpace space) -> unsigned {
    //       switch (space) {
    //       case gpu::AddressSpace::Global:
    //         return static_cast<unsigned>(NVVM::NVVMMemorySpace::Global);
    //       case gpu::AddressSpace::Workgroup:
    //         return static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared);
    //       case gpu::AddressSpace::Private:
    //         return 0;
    //       }
    //       llvm_unreachable("unknown address space enum value");
    //       return static_cast<unsigned>(NVVM::NVVMMemorySpace::Generic);
    //     });

    return;
    SmallVector<memref::CopyOp> copies;
    RewritePatternSet patterns(context);
    patterns.add<NVGPUCopyLowering>(context);

    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler
