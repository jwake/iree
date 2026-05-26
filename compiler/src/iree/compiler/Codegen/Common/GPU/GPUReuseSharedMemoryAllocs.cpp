// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/GPU/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-codegen-gpu-reuse-shared-memory-allocs"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_GPUREUSESHAREDMEMORYALLOCSPASS
#include "iree/compiler/Codegen/Common/GPU/Passes.h.inc"

// Group of Alloc operations that have overlapping liveness ranges.
using AliasGroup = SmallVector<Operation *>;
// A pair of operations representing the first and last use of a buffer in a
// top level block.
using LivenessRange = std::pair<Operation *, Operation *>;

/// Helper to compute the liveness range of an allocation. The liveness range
/// is defined by the first and last use in the `parentRegion`. More
/// specifically, the liveness range is the range in the `parentRegion` between
/// the first and last operations that belong to `parentRegion` and contain a
/// use of the alloc (or subview of the alloc) within their child regions.
static LivenessRange getLivenessRange(memref::AllocOp alloc,
                                      DominanceInfo &dominanceInfo,
                                      Region &parentRegion) {
  Operation *begin = nullptr, *end = nullptr;
  SmallVector<Operation *> workList;
  workList.push_back(alloc);
  // LLVM_DEBUG(llvm::dbgs() << "alloc " << alloc << "\n");
  while (!workList.empty()) {

    Operation *op = workList.pop_back_val();
    for (auto user : op->getUsers()) {
      // LLVM_DEBUG(llvm::dbgs() << "\t- used by " << *user << "\n");
      if (isa<ViewLikeOpInterface, arith::SelectOp>(user)) {
        workList.push_back(user);
        continue;
      }
      if (isa<memref::DeallocOp>(user)) {
        // let's just ignore these.
        continue;
      }
      Operation *userAncestor = parentRegion.findAncestorOpInRegion(*user);
      if (!begin && !end) {
        begin = end = userAncestor;
        continue;
      }

      if (userAncestor) {
      if (dominanceInfo.dominates(end, userAncestor)) {
        end = userAncestor;
      }
      if (dominanceInfo.dominates(userAncestor, begin)) {
        begin = userAncestor;
      }
      }
    }
  }
  return {begin, end};
}

/// Compute the liveness range within the single block of the `rootOp` for each
/// shared memory allocation. For this to succeed the `rootOp` must have the
/// following conditions:
///
/// 1. `rootOp` must have only a single region with a single block.
/// 2. `rootOp` must not have control flow.
/// 3. `rootOp` must have at least 2 shared memory allocations.
static LogicalResult populateLivenessRanges(
    Operation *rootOp, DenseMap<Operation *, LivenessRange> &livenessMap,
    SmallVector<memref::AllocOp> &allocs, DominanceInfo &dominanceInfo) {
  if (rootOp->getNumRegions() != 1) {
    return failure();
  }
  if (!rootOp->getRegion(0).hasOneBlock()) {
    return failure();
  }
  Block &rootBlock = rootOp->getRegion(0).getBlocks().front();
  if (llvm::any_of(rootBlock.getOperations(), [](Operation &op) {
        return isa_and_present<cf::ControlFlowDialect>(op.getDialect());
      })) {
    return failure();
  }

  // Collect all shared memory allocations.
  SmallVector<memref::AllocOp> sharedMemAllocs;
  for (auto alloc : rootBlock.getOps<memref::AllocOp>()) {
    if (hasSharedMemoryAddressSpace(alloc.getType())) {
      sharedMemAllocs.push_back(alloc);
    }
  }
  if (sharedMemAllocs.size() < 2) {
    LLVM_DEBUG(llvm::dbgs()
               << "There are less than two shared memory allocations.\n");
    return failure();
  }

  // Find a workgroup-distributed region, if present
  Region *region = &rootOp->getRegion(0);
  rootOp->walk([&](scf::ForallOp op) {
    auto mapping = op.getMapping();
    if (mapping) {
      if (llvm::all_of(mapping.value().getValue(), [&](const Attribute &attr) {
            return isa<gpu::GPUBlockMappingAttr>(attr) ||
                   isa<IREE::Codegen::WorkgroupMappingAttr>(attr);
          })) {
        region = &op.getBodyRegion(0);
      }
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  for (memref::AllocOp alloc : sharedMemAllocs) {
    LivenessRange livenessRange =
        getLivenessRange(alloc, dominanceInfo, *region);
    livenessMap.insert(std::make_pair(alloc, livenessRange));
    allocs.push_back(alloc);
  }
  return success();
}

/// Helper to determine if 2 liveness ranges overlap. The ranges overlap if
/// the `begin` of one of the ranges falls on or between the `begin` and `end`
/// of the other range.
static bool livenessRangesOverlap(LivenessRange range, LivenessRange other,
                                  DominanceInfo &dominanceInfo,
                                  Block *entryBlock) {
  return (dominanceInfo.dominates(range.first, other.first) &&
          dominanceInfo.dominates(other.first, range.second)) ||
         (dominanceInfo.dominates(other.first, range.first) &&
          dominanceInfo.dominates(range.first, other.second));
}

/// Returns the sets of allocations that have overlapping liveness ranges.
/// Each set will not have any overlapping liveness ranges with any other set.
/// This greedily fuses allocs into the same group if the range between their
/// first and last uses overlap.
///
/// Example:
/// ```
/// %alloc0 = memref.alloc()
/// %alloc1 = memref.alloc()
/// %alloc2 = memref.alloc()
/// %w0 = memref.store %val0, %alloc0
/// %w1 = memref.store %val1, %alloc1
/// %r0 = memref.load %alloc0
/// %w2 = memref.store %val2, %alloc2
/// %r1 = memref.load %alloc1
/// %r2 = memref.load %alloc2
/// ```
/// The alias group will be {%alloc0, %alloc1, %alloc2}, since `%alloc0`
/// overlaps with `%alloc1` and `%alloc1` overlaps with `%alloc2`.
static SmallVector<AliasGroup>
computeAliasGroups(DenseMap<Operation *, LivenessRange> livenessMap,
                   SmallVector<memref::AllocOp> allocs,
                   DominanceInfo &dominanceInfo, Block *entryBlock) {
  SmallVector<AliasGroup> aliasGroups;
  for (memref::AllocOp alloc : allocs) {
    LivenessRange livenessRange = livenessMap[alloc];
    // Check for overlapping liveness with other alias groups. Combine all
    // groups that overlap with the `alloc`.
    SmallVector<AliasGroup> overlappingGroups, newAliasGroups;
    for (AliasGroup group : aliasGroups) {
      if (llvm::any_of(group, [&](Operation *alias) {
            return livenessRangesOverlap(livenessRange, livenessMap[alias],
                                         dominanceInfo, entryBlock);
          })) {
        overlappingGroups.push_back(group);
      } else {
        newAliasGroups.push_back(group);
      }
    }
    AliasGroup combinedGroup;
    for (AliasGroup group : overlappingGroups) {
      combinedGroup.append(group);
    }
    combinedGroup.push_back(alloc);
    newAliasGroups.push_back(combinedGroup);
    aliasGroups = newAliasGroups;
  }
  return aliasGroups;
}

/// Get all subviews of the `op` recursively. Child subviews come before their
/// parent views in the set of `views`.
static void getAllSubviews(Operation *op, SetVector<Operation *> &views) {
  for (Operation *user : op->getUsers()) {
    if (isa<ViewLikeOpInterface, arith::SelectOp>(user)) {
      if (user->getUsers().empty()) {
        return;
      }
      getAllSubviews(user, views);
      views.insert(user);
    }
  }
}

/// Compute the combined LivenessRange of the `aliasGroup`. The resulting
/// LivenessRange will span the LivenessRange of all aliases in the group.
static LivenessRange
getAliasGroupLivenessRange(AliasGroup group, DominanceInfo &dominanceInfo,
                           DenseMap<Operation *, LivenessRange> livenessMap) {
  Operation *begin = nullptr, *end = nullptr;
  for (Operation *alias : group) {
    LivenessRange liveness = livenessMap[alias];
    if (!begin || dominanceInfo.dominates(liveness.first, begin)) {
      begin = liveness.first;
    }
    if (!end || dominanceInfo.dominates(end, liveness.second)) {
      end = liveness.second;
    }
  }
  return {begin, end};
}

llvm::MapVector<int64_t, SetVector<Operation *>>
buildCompatibleSet(DenseMap<Operation *, LivenessRange> livenessMap,
                   SmallVector<memref::AllocOp> allocs,
                   DominanceInfo &dominanceInfo) {
  llvm::MapVector<int64_t, SetVector<Operation *>> compatibleSet;
  for (auto alloc : allocs) {
    ShapedType allocType = cast<ShapedType>(alloc.getType());
    int64_t allocSize =
        (allocType.getElementTypeBitWidth() / 8) *
        llvm::accumulate(allocType.getShape(), 1, std::multiplies<>());

    SetVector<Operation *> &typeSet = compatibleSet[allocSize];
    typeSet.insert(alloc);
  }

  LLVM_DEBUG(for (auto it : compatibleSet) {
    llvm::dbgs() << "Compatible allocs of size " << it.first
                 << " bytes: " << it.second.size() << "\n";
  });
  return compatibleSet;
}

llvm::MapVector<Operation *, SetVector<Operation *>> buildDisjointAllocationSet(
    llvm::MapVector<int64_t, SetVector<Operation *>> &compatibleAllocs,
    DenseMap<Operation *, LivenessRange> livenessMap,
    SmallVector<memref::AllocOp> allocs, DominanceInfo &dominanceInfo) {
  llvm::MapVector<Operation *, SetVector<Operation *>> disjointAllocs;

  // build disjoint liveness sets of each compatibly-sized alloc
  for (auto it : compatibleAllocs) {
    // int64_t size = it.first;
    SetVector<Operation *> &typeSet = it.second;
    for (Operation *allocOp : typeSet) {
      memref::AllocOp alloc = dyn_cast<memref::AllocOp>(allocOp);
      LivenessRange allocLiveness = livenessMap[alloc];
      SetVector<Operation *> &disjointSet = disjointAllocs[alloc];
      for (Operation *otherOp : typeSet) {
        if (otherOp == allocOp) {
          continue;
        }
        if (!livenessMap.contains(otherOp)) {
          continue;
        }
        LivenessRange otherLiveness = livenessMap[otherOp];
        if (!otherLiveness.first || otherLiveness.second)
          continue;
        if (!livenessRangesOverlap(allocLiveness, otherLiveness, dominanceInfo,
                                   nullptr)) {
          disjointSet.insert(otherOp);
        }
      }
    }
  }

  return disjointAllocs;
}

namespace {
struct GPUReuseSharedMemoryAllocsPass final
    : impl::GPUReuseSharedMemoryAllocsPassBase<GPUReuseSharedMemoryAllocsPass> {
  using GPUReuseSharedMemoryAllocsPassBase::GPUReuseSharedMemoryAllocsPassBase;
  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();

    // Map for storing the liveness range of each buffer. Because this pass
    // only considers functions with a single block and no control flow,
    // this can just be a pair of operations representing the first and last
    // use of the buffer.
    DenseMap<Operation *, LivenessRange> livenessMap;
    SmallVector<memref::AllocOp> allocs;

    DominanceInfo dominanceInfo(funcOp);
    // If the funcOp does not meet the conditions for the analysis, do
    // nothing.
    if (failed(populateLivenessRanges(funcOp, livenessMap, allocs,
                                      dominanceInfo))) {
      LLVM_DEBUG(llvm::dbgs() << "populateLivenessRanges failed.\n");
      return;
    }

    auto compatibleSet = buildCompatibleSet(livenessMap, allocs, dominanceInfo);
    auto disjointAllocs = buildDisjointAllocationSet(compatibleSet, livenessMap,
                                                     allocs, dominanceInfo);
    llvm::MapVector<Operation *, Operation *> replacements;
    for (auto it : disjointAllocs) {
      auto alloc = it.first;
      SetVector<Operation *> &disjointSet = it.second;
      Operation *lastAlloc = alloc;
      if (!replacements.contains(alloc))
        replacements[alloc] = alloc;
      for (Operation *disjointAlloc : disjointSet) {
        auto entry = disjointAllocs.find(disjointAlloc);
        if (entry == disjointAllocs.end() ||
            !entry->second.contains(lastAlloc)) {
          // need a new one
          lastAlloc = disjointAlloc;
        }

        if (!replacements.contains(disjointAlloc) &&
            lastAlloc != disjointAlloc) {
          replacements[disjointAlloc] = lastAlloc;
        }
      }
    }
    int unique = llvm::count_if(replacements,
                                [](auto it) { return it.first == it.second; });
    LLVM_DEBUG(llvm::dbgs()
               << " making " << replacements.size() << " replacements ("
               << unique << " unique allocs remaining)\n");

    OpBuilder builder(funcOp->getContext());
    for (auto it : replacements) {
      if (it.first == it.second) {
        continue;
      }
      // LLVM_DEBUG(llvm::dbgs() << " - replacing " << it.first << " with "
      //                         << it.second << "\n");
    }
    SmallVector<Operation *> toErase;
    for (auto it : llvm::make_filter_range(
             replacements, [](auto it) { return it.first != it.second; })) {
      OpBuilder::InsertionGuard guard(builder);
      auto allocOp = it.first;
      auto replacement = it.second;

      builder.setInsertionPointAfter(replacement);

      SmallVector<int64_t, 4> staticShape;
      SmallVector<int64_t, 4> strides;
      int64_t offset = 0;

      MemRefType outType = cast<MemRefType>(allocOp->getResult(0).getType())
                               .canonicalizeStridedLayout();
      auto allocShape = outType.getShape();
      strides = computeStrides(allocShape);

      // We may need to insert a memref cast if the shape isn't the same
      if (allocOp->getResult(0).getType() !=
          replacement->getResult(0).getType()) {

        replacement = builder.create<memref::ReinterpretCastOp>(
            allocOp->getLoc(),
            cast<MemRefType>(allocOp->getResult(0).getType()),
            replacement->getResult(0), offset, allocShape, strides,
            SmallVector<NamedAttribute>());
      }

      Value old = allocOp->getResult(0);
      Value newValue = replacement->getResult(0);
      // LLVM_DEBUG(llvm::dbgs() << "replacing use of " << *allocOp << ":");
      for (auto &use : old.getUses()) {
        Operation *owner = use.getOwner();

        // LLVM_DEBUG(llvm::dbgs() << " replacing in " << *owner << "..");
        if (isa<memref::DeallocOp>(owner)) {
          // LLVM_DEBUG(llvm::dbgs() << " it's a dealloc, delete it entirely");
          toErase.push_back(owner);
        }

        // owner->replaceAllUsesWith(ValueRange{replacement});
        // LLVM_DEBUG(llvm::dbgs() << " result is " << *owner);
      }
      // LLVM_DEBUG(llvm::dbgs() << "\n");
      allocOp->replaceAllUsesWith(ArrayRef<Value>{newValue});
      toErase.push_back(allocOp);
      // allocOp->erase();
    }


    for (Operation *op : toErase) {
      if (op->getUsers().empty())
      op->erase();
    }
    funcOp->dumpPretty();

    // RewritePatternSet patterns(&getContext());
    // memref::popu
    // // patterns.add<ReuseSharedMemoryPattern>(&getContext(), replacements);
    // if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    //   signalPassFailure();
    // }

    return;
#if false
    LLVM_DEBUG(llvm::dbgs() << "building liveness alias groups\n");
    // Vector of aliasGroups with non-overlapping liveness ranges.
    Block *entryBlock = &(*funcOp.getBlocks().begin());
    SmallVector<AliasGroup> aliasGroups =
        computeAliasGroups(livenessMap, allocs, dominanceInfo, entryBlock);

    // Nothing to reuse if there is only a single alias group.
    if (aliasGroups.size() < 2) {
      LLVM_DEBUG(llvm::dbgs() << "There are less than 2 alias groups.\n");
      return;
    }

    LLVM_DEBUG(llvm::dbgs() << "applying groups\n");
    // We may need to add extra barriers to make sure we are done writing or
    // reading from the previous alias group before starting a new one.
    SmallVector<LivenessRange> aliasGroupLivenessRanges;
    for (SmallVector<Operation *> group : aliasGroups) {
      aliasGroupLivenessRanges.push_back(
          getAliasGroupLivenessRange(group, dominanceInfo, livenessMap));
    }
    // Add a barrier at the start of the LivenessRange of any AliasGroup
    // that has a preceding AliasGroup.
    OpBuilder builder(funcOp->getContext());
    for (size_t groupIdx = 0; groupIdx < aliasGroups.size(); groupIdx++) {
      OpBuilder::InsertionGuard guard(builder);
      LivenessRange liveness = aliasGroupLivenessRanges[groupIdx];
      for (size_t otherIdx = 0; otherIdx < aliasGroups.size(); otherIdx++) {
        if (otherIdx == groupIdx) {
          continue;
        }
        LivenessRange otherLiveness = aliasGroupLivenessRanges[otherIdx];
        // Add a barrier if the `otherLiveness` comes before `liveness`.
        if (dominanceInfo.dominates(otherLiveness.first, liveness.first)) {
          builder.setInsertionPoint(liveness.first);
          gpu::BarrierOp::create(builder, liveness.first->getLoc());
          break;
        }
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "packing allocs\n");
    // Pack all the allocations into one i8 alloc.
    packAllocs(builder, funcOp, aliasGroups);

    LLVM_DEBUG(llvm::dbgs() << "all done!\n");
#endif
  }
};
} // namespace

} // namespace mlir::iree_compiler
