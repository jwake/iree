// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/GPU/GPUPatterns.h"
#include "iree/compiler/Codegen/LLVMGPU/Passes.h"
#include "iree/compiler/Codegen/LLVMGPU/Utils/LLVMGPUUtils.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Conversion/VectorToGPU/VectorToGPU.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/Dialect/NVGPU/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-llvmgpu-fix-reductions-in-shared-memory"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_LLVMGPUFIXREDUCTIONSINSHAREDMEMORYPASS
#include "iree/compiler/Codegen/LLVMGPU/Passes.h.inc"

struct RewriteReductionInSharedMemoryLoopsPattern
    : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    // Look for a reduction in shared memory.
    // 1. The loop must not have any nested scf.for ops.
    if (!forOp.getBody()->getOps<scf::ForOp>().empty())
      return failure();

    if (forOp->getNumResults() > 0)
        return failure();

    // 2. The loop must contain one or more paired load/store operations to
    // shared memory.
    //
    //    We look for a simple reduction pattern where a value is loaded from a
    //    shared-memory allocation (nvgpu.alloca) earlier in the loop body and
    //    later stored back to the same allocation after being combined with
    //    another value with an add.
    Block *body = forOp.getBody();
    if (!body)
      return failure();

    // Collect store ops in loop body (excluding the terminator).
    SmallVector<memref::StoreOp, 4> allStores;
    SmallVector<memref::LoadOp, 4> allLoads;
    for (Operation &op : *body) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        // The store must not be dependent on any of the loop induction vars.
        bool dependsOnInductionVar = false;
        auto ivs = forOp.getLoopInductionVars();

        if (ivs.has_value())
          for (Value index : store.getIndices()) {
            for (Value iv : *ivs) {
              if (index == iv) {
                dependsOnInductionVar = true;
                break;
              }
            }
          }

        if (!dependsOnInductionVar)
          allStores.push_back(store);
      }
    }

    SmallVector<memref::StoreOp, 4> stores;
    SmallVector<memref::LoadOp, 4> loads;

    // For each store, try to find a matching earlier load from the same
    // memref that participates in a simple add reduction feeding the stored
    // value. We require the memref to be allocated with nvgpu::AllocaOp
    // (shared memory).
    for (auto store : allStores) {
      Value memref = store.getMemRef();
      Operation *memrefDef = memref.getDefiningOp();
      if (!memrefDef)
        continue;

      // Only consider shared memory allocations
      auto sharedAttr = mlir::dyn_cast_if_present<mlir::gpu::AddressSpaceAttr>(
          mlir::cast<MemRefType>(memref.getType()).getMemorySpace());
      if (!sharedAttr)
        continue;

      if (sharedAttr.getValue() != gpu::AddressSpace::Workgroup)
        continue;

      // Find a load from the same memref that occurs before the store.
      memref::LoadOp matchingLoad = nullptr;
      for (Operation &walkOp : *body) {
        if (&walkOp == store.getOperation())
          break;
        if (auto load = dyn_cast<memref::LoadOp>(walkOp)) {
          if (load.getMemRef() == memref) {
            // Make sure that the offsets are identical
            if (llvm::equal(load.getIndices(), store.getIndices())) {
              matchingLoad = load;
              break;
            }
          }
        }
      }
      if (!matchingLoad)
        continue;

      // The value stored should be produced by a simple add (integer or
      // float) that uses the load result as one of its operands.
      Value storedValue = store.getValue();
      Operation *valDef = storedValue.getDefiningOp();
      if (!valDef)
        continue;

      bool isReductionForm = false;
      if (auto addi = dyn_cast<arith::AddIOp>(valDef)) {
        if (addi.getLhs() == matchingLoad.getResult() ||
            addi.getRhs() == matchingLoad.getResult()) {
          isReductionForm = true;
        }
      } else if (auto addf = dyn_cast<arith::AddFOp>(valDef)) {
        if (addf.getLhs() == matchingLoad.getResult() ||
            addf.getRhs() == matchingLoad.getResult()) {
          isReductionForm = true;
        }
      }

      if (!isReductionForm)
        continue;

      stores.push_back(store);
      loads.push_back(matchingLoad);
    }

    if (stores.empty())
      return failure();

    SmallVector<Value, 4> accumulators;
    SmallVector<Value, 4> yieldedValues;

    // Hoist the load operations before the loop.
    rewriter.setInsertionPoint(forOp);
    for (auto load : loads) {
      auto hoistedLoad = rewriter.create<memref::LoadOp>(
          load.getLoc(), load.getMemRef(), load.getIndices());
      accumulators.push_back(hoistedLoad.getResult());
      LLVM_DEBUG(llvm::dbgs() << hoistedLoad << "\n");
    }

    // Rewrite the loop body to use the accumulators.
    auto newLoop = rewriter.create<scf::ForOp>(
        forOp.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
        forOp.getStep(), accumulators);
    // inline the loop body

    // Now rewrite the body to use the accumulators.

    Block *newBody = newLoop.getBody();
    rewriter.setInsertionPointToStart(newBody);

    rewriter.inlineBlockBefore(forOp.getBody(), newBody, newBody->end(), newLoop.getInductionVar());

    for (auto it : llvm::zip(stores, loads, newLoop.getRegionIterArgs())) {
      memref::StoreOp store = std::get<0>(it);
      memref::LoadOp load = std::get<1>(it);
      Value accumulator = std::get<2>(it);

      rewriter.replaceAllOpUsesWith(load, accumulator);

      yieldedValues.push_back(store.getValueToStore());
      rewriter.eraseOp(store);
    }

    // Rewrite the loop terminator to yield the updated accumulators.
    rewriter.setInsertionPointToEnd(newBody);
    if (newBody->mightHaveTerminator()) {
      rewriter.eraseOp(newBody->getTerminator());
    }
    rewriter.create<scf::YieldOp>(forOp.getLoc(), yieldedValues);

    rewriter.setInsertionPointAfter(newLoop);

    LLVM_DEBUG(llvm::dbgs() << " created: \n" << newLoop << "\n");

    // After the loop, store back the final accumulator values to shared
    // memory.
    for (auto it : llvm::zip(stores, newLoop.getResults())) {
      memref::StoreOp store = std::get<0>(it);
      Value finalValue = std::get<1>(it);
      auto newStore = rewriter.create<memref::StoreOp>(store.getLoc(), finalValue,
                                       store.getMemRef(), store.getIndices());
      LLVM_DEBUG(llvm::dbgs() << newStore << "\n");
    }


    rewriter.eraseOp(forOp);

    return success();
  }
};

class LLVMGPUFixReductionsInSharedMemoryPass
    : public impl::LLVMGPUFixReductionsInSharedMemoryPassBase<
          LLVMGPUFixReductionsInSharedMemoryPass> {
public:
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    Operation *op = getOperation();

    RewritePatternSet patterns(context);
    patterns.add<RewriteReductionInSharedMemoryLoopsPattern>(context);
    if (failed(applyPatternsGreedily(op, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace mlir::iree_compiler
