// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstddef>
#include "iree/compiler/Codegen/Common/TileAndFuseUtils.h"
#include "iree/compiler/Codegen/Common/Transforms.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Interfaces/PartitionableLoopsInterface.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "tile-and-distribute-to-workgroups-using-forall-op"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_TILEANDDISTRIBUTETOWORKGROUPSUSINGFORALLOPPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

namespace {


struct ReplaceExtractThenFillPattern : public OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern<linalg::FillOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp fillOp,
                                PatternRewriter &rewriter) const override {
    // if (auto extractSliceOp =
    //         fillOp.output().getDefiningOp<tensor::ExtractSliceOp>()) {

    //   auto tensorType =
    //       mlir::cast<RankedTensorType>(extractSliceOp.getResult().getType());

    //   auto sharedMemoryAttr = rewriter.getAttr<mlir::gpu::AddressSpaceAttr>(
    //       mlir::gpu::AddressSpace::Workgroup);
    //   // auto sharedMemTensorType = mlir::RankedTensorType::get(

    //   auto op = rewriter.create<bufferization::AllocTensorOp>(
    //       fillOp.getLoc(), tensorType, extractSliceOp.getDynamicSizes());
    //   op.setMemorySpaceAttr(sharedMemoryAttr);
    //   rewriter.replaceOpWithNewOp<linalg::FillOp>(fillOp, fillOp.getInputs(),
    //                                               op.getResult());
    //   return success();

    // } else {
    return failure();
    // }
  }
};

struct PromoteTilePattern : public OpRewritePattern<scf::ForallOp> {
  using OpRewritePattern<scf::ForallOp>::OpRewritePattern;

  LogicalResult valueIsaWorkgroupTensor(ValueRange value) const {
    llvm::SmallVector<Value, 8> worklist;
    llvm::SmallSet<Operation *, 32> seen;
    for (auto v : value) {
      worklist.push_back(v);
    }

    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      Operation *o = v.getDefiningOp();
      if (seen.contains(o))
        continue;

      seen.insert(o);
      LDBG("examining op " << *o);
      auto result =
          TypeSwitch<Operation *, LogicalResult>(o)
              .Case<linalg::FillOp>([&](linalg::FillOp fillOp) {
                LDBG("encountered fill op, adding operands to worklist.. ");
                for (auto in : fillOp.getDpsInputs()) {
                  worklist.push_back(in);
                }
                return success();
              })
              .Case<tensor::ExtractSliceOp>(
                  [&](tensor::ExtractSliceOp extractSliceOp) {
                    LDBG("encountered extract slice op, adding operands to "
                         "worklist..");
                    worklist.push_back(extractSliceOp.getSource());

                    return success();
                  })
              .Case<linalg::CopyOp>([&](linalg::CopyOp copyOp) {
                LDBG("encountered copy op, adding operands to worklist..");
                for (auto in : copyOp.getDpsInputs()) {
                  worklist.push_back(in);
                }
                return success();
              })
              .Case<bufferization::AllocTensorOp>(
                  [&](bufferization::AllocTensorOp allocTensorOp) {
                    auto memorySpace = allocTensorOp.getMemorySpace();
                    if (!memorySpace.has_value()) {
                      LDBG("found an empty memory space!");
                      return failure();
                    }

                    if (auto addressSpaceAttr =
                            mlir::dyn_cast<gpu::AddressSpaceAttr>(
                                memorySpace.value())) {
                      if (addressSpaceAttr.getValue() ==
                          gpu::AddressSpace::Workgroup)
                        return success();
                    }

                    LDBG("found an incorrect memory space!");
                    return failure();
                  })
              .Default([](auto) {
                LDBG("unrecognised op, assuming it's not");
                return failure();
              });

      if (failed(result)) {
        LDBG("it's not a workgroup tensor!");
        return failure();
      }
    }
    LDBG("yep, it is!");
    return success();
  }

  LogicalResult matchAndRewrite(scf::ForallOp forallOp,
                                PatternRewriter &rewriter) const override {
    rewriter.startOpModification(forallOp);
    auto inits = forallOp.getInitsMutable();
    SmallVector<Attribute> mappingAttrs(forallOp.getMappingAttr().getValue());
    int64_t mappingSize = mappingAttrs.size();

    for (int i = 0; i < mappingSize; i++) {
      if (auto attr =
              mlir::dyn_cast<mlir::gpu::GPUThreadMappingAttr>(mappingAttrs[i]))
        continue;

      LDBG("attribute " << i << " was not a gpu thread attribute, giving up");
      rewriter.cancelOpModification(forallOp);
      return failure();
    }

    bool madeChanges = false;
    for (auto &init : inits) {
      auto definingOp = init.get().getDefiningOp();
      if (auto extractSliceOp =
              mlir::dyn_cast_if_present<tensor::ExtractSliceOp>(definingOp)) {
        // if it's already a workgroup tensor, leave it alone
        LDBG("checking to see if the source of "
             << extractSliceOp << " is already in a workgroup tensor");
        if (succeeded(valueIsaWorkgroupTensor(extractSliceOp.getSource())))
          continue;

        // See if the use-def chain leads back to a pre-existing workgroup
        // tensor through single-use ops

        // promote the output of the extract slice to a concrete tensor in GPU
        // shared memory
        auto tensorType =
            mlir::cast<RankedTensorType>(extractSliceOp.getResult().getType());

        auto sharedMemoryAttr = rewriter.getAttr<mlir::gpu::AddressSpaceAttr>(
            mlir::gpu::AddressSpace::Workgroup);
        // auto sharedMemTensorType = mlir::RankedTensorType::get(

        auto op = rewriter.create<bufferization::AllocTensorOp>(
            forallOp.getLoc(), tensorType, extractSliceOp.getDynamicSizes());
        op.setMemorySpaceAttr(sharedMemoryAttr);

        auto copyOp = rewriter.create<linalg::CopyOp>(
            forallOp.getLoc(), tensorType, extractSliceOp.getResult(),
            op.getResult());

        init.set(copyOp.getResult(0));

        madeChanges = true;
      } else if (auto emptyOp =
                     mlir::dyn_cast_if_present<tensor::EmptyOp>(definingOp)) {
        // promote the output of the empty op to a concrete tensor in GPU shared
        // memory
        auto shape =
            mlir::cast<RankedTensorType>(emptyOp.getResult().getType());
        auto sharedMemoryAttr = rewriter.getAttr<mlir::gpu::AddressSpaceAttr>(
            mlir::gpu::AddressSpace::Workgroup);
        // auto sharedMemTensorType = mlir::RankedTensorType::get(

        auto op = rewriter.create<bufferization::AllocTensorOp>(
            forallOp.getLoc(), shape, emptyOp.getDynamicSizes());
        op.setMemorySpaceAttr(sharedMemoryAttr);
        auto fillOp = rewriter.create<linalg::FillOp>(
            forallOp.getLoc(),
            rewriter
                .create<arith::ConstantOp>(
                    forallOp.getLoc(), shape.getElementType(),
                    rewriter.getFloatAttr(shape.getElementType(), 0.0))
                .getResult(),
            op.getResult());
        rewriter.startOpModification(forallOp);
        init.set(fillOp.getResult(0));
        rewriter.finalizeOpModification(forallOp);
        rewriter.replaceOp(emptyOp, fillOp);
        madeChanges = true;
      } else {
        LDBG("init value not from extract slice or empty op, giving up");
      }
    }
    if (madeChanges) {
      rewriter.finalizeOpModification(forallOp);
      return success();
    } else {
      rewriter.cancelOpModification(forallOp);
      return failure();
    }
  }
};

struct TileAndDistributeToWorkgroupsUsingForallOpPass final
    : public impl::TileAndDistributeToWorkgroupsUsingForallOpPassBase<
          TileAndDistributeToWorkgroupsUsingForallOpPass> {
  explicit TileAndDistributeToWorkgroupsUsingForallOpPass(
      bool transposeWorkgroup) {
    this->transposeWorkgroup = transposeWorkgroup;
  }
  using Base::Base;
  void runOnOperation() override;
};

} // namespace

/// Find the lowering config to use for getting the tile sizes.
// TODO: For now this is taking the "last op" in the dispatch, but
// ideally this should take the "root op" that gets tiled and everything
// gets fused with it. For now to keep consistent with the legacy
// tile-and-distribute it is still looking for the "last compute operation".
struct TilingInfo {
  Operation *tilableOp;
  SmallVector<OpFoldResult> tileSizes;
  SmallVector<int64_t> interchange;
};

static FailureOr<TilingInfo>
getTiledAndDistributionInfo(RewriterBase &rewriter,
                            ArrayRef<Operation *> computeOps) {
  // TODO: It is expected that at most one compute op has a workgroup tiling
  // level. Currently, it selects the last compute op that has workgroup tiling
  // level.
  Operation *tilableOp = nullptr;
  for (Operation *op : llvm::reverse(computeOps)) {
    if (getLoweringConfig(op)) {
      if (!getLoweringConfig(op).hasWorkgroupTilingLevel()) {
        continue;
      }
      tilableOp = op;
      break;
    }
  }
  if (!tilableOp) {
    LLVM_DEBUG(llvm::dbgs() << "no tilable op found!");
    // There is no lowering config. Return `null`.
    return TilingInfo{nullptr, {}, {}};
  }

  IREE::Codegen::LoweringConfigAttrInterface tilableOpConfig =
      getLoweringConfig(tilableOp);
  if (!tilableOpConfig) {
    return tilableOp->emitOpError("unable to find configuration of root op to "
                                  "define workgroup count region");
  }
  auto tileSizes = llvm::map_to_vector(
      tilableOpConfig.getWorkgroupTileSizes(),
      [&](int64_t t) -> OpFoldResult { return rewriter.getIndexAttr(t); });
  SmallVector<int64_t> interchange = tilableOpConfig.getWorkgroupInterchange();

  // Avoid distributing unit-trip count loops.

  // Set tile sizes for non-partitioned loops to zero.
  if (auto partitionableLoopsInterface =
          dyn_cast<PartitionableLoopsInterface>(tilableOp)) {
    SmallVector<unsigned> partitionableLoops =
        partitionableLoopsInterface.getPartitionableLoops(std::nullopt);
    llvm::SmallDenseSet<unsigned> partitionableLoopsSet(
        partitionableLoops.begin(), partitionableLoops.end());
    OpFoldResult zero = rewriter.getIndexAttr(0);
    for (auto loopId : llvm::seq<unsigned>(0, tileSizes.size())) {
      if (partitionableLoopsSet.count(loopId)) {
        continue;
      }
      tileSizes[loopId] = zero;
    }
  }

  // Set tile sizes for full tiles to zero. This prevents single trip loops from
  // being created, which can sometimes block certain cleanup patterns from
  // applying during producer fusion.
  if (auto tilingInterfaceOp = dyn_cast<TilingInterface>(tilableOp)) {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(tilingInterfaceOp);
    SmallVector<Range> bounds = tilingInterfaceOp.getIterationDomain(rewriter);
    SmallVector<int64_t> staticLoopSizes;
    SmallVector<Value> d;
    for (Range bound : bounds) {
      dispatchIndexOpFoldResult(bound.size, d, staticLoopSizes);
    }
    OpFoldResult zero = rewriter.getIndexAttr(0);
    SmallVector<int64_t> tileSizesInt = tilableOpConfig.getWorkgroupTileSizes();
    int numNonZero = tileSizesInt.size() - llvm::count(tileSizesInt, 0);
    for (auto loopId :
         llvm::reverse(llvm::seq<unsigned>(0, tileSizesInt.size()))) {
      // Do not set all sizes to 0, or else the distribution loop will not be
      // created.
      if (numNonZero <= 1) {
        break;
      }
      if (loopId < staticLoopSizes.size() &&
          staticLoopSizes[loopId] == tileSizesInt[loopId]) {
        tileSizes[loopId] = zero;
        --numNonZero;
      }
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "getTiledAndDistributionInfo(): tile sizes: ";
             llvm::interleaveComma(tileSizes, llvm::dbgs());
             llvm::dbgs() << "\n";);
  return TilingInfo{tilableOp, tileSizes, interchange};
}

/// Helper function to return the mapping attribute to use given the tile sizes.
static SmallVector<Attribute> getMapping(MLIRContext *context,
                                         ArrayRef<OpFoldResult> tileSizes) {
  SmallVector<Attribute> mapping;
  mapping.reserve(tileSizes.size());
  for (auto tileSize : llvm::reverse(tileSizes)) {
    if (isZeroInteger(tileSize)) {
      continue;
    }
    uint64_t currSize = mapping.size();
    switch (currSize) {
    case 0:
    case 1:
    case 2:
      mapping.push_back(IREE::Codegen::WorkgroupMappingAttr::get(
          context, IREE::Codegen::symbolizeWorkgroupId(currSize).value()));
      break;
    default:
      mapping.push_back(IREE::Codegen::WorkgroupMappingAttr::get(
          context, IREE::Codegen::WorkgroupId::IdZ, currSize - 2));
    }
  }
  return llvm::to_vector(llvm::reverse(mapping));
}

/// Checks whether we have static dimension for all the loop bounds and steps.
/// This is a requirement if the reordering strategy is set to `transpose`.
static bool areAllStaticLoopBounds(scf::ForallOp forallOp) {

  for (auto [lb, ub, step] : llvm::zip_equal(forallOp.getMixedLowerBound(),
                                             forallOp.getMixedUpperBound(),
                                             forallOp.getMixedStep())) {

    std::optional<int64_t> lbVal = getConstantIntValue(lb);
    std::optional<int64_t> ubVal = getConstantIntValue(ub);
    std::optional<int64_t> stepVal = getConstantIntValue(step);

    if (!(lbVal && ubVal && stepVal)) {
      return false;
    }
  }
  return true;
}

/// Returns true if it is allowed to leave the `op` outside distribution loops,
/// i.e., scf.forall loops. The consumer fusion could fail even the `op`
/// implements TilingInterface. E.g., linalg.pack op can only be fused as a
/// consumer in perfect tiling scenario.
static bool isAllowedToFailOnCunsumerFusion(Operation *op) {
  return isa<linalg::PackOp>(op);
}

/// Returns true if all the compute ops are within scf.forall distribution
/// loops, except the ops that are allowed to stay outside.
static bool verifyComputeOpsAfterDistribution(FunctionOpInterface funcOp) {
  WalkResult res = funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == funcOp) {
      return WalkResult::advance();
    }
    if (isa<scf::ForallOp>(op) || !isComputeOp(op)) {
      return WalkResult::skip();
    }
    if (!isAllowedToFailOnCunsumerFusion(op)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !res.wasInterrupted();
}

//===---------------------------------------------------------------------===//
// Pass implementation.
//===---------------------------------------------------------------------===//

/// Returns true if any value produced by `producer` is used as an init value
/// for the DPS `user`. Returns false if the user is not in DPS.
static bool isUsedAsInit(Operation *producer, Operation *user) {
  auto dpsIface = dyn_cast<DestinationStyleOpInterface>(user);
  if (!dpsIface)
    return false;
  ValueRange results = producer->getResults();
  return llvm::any_of(dpsIface.getDpsInits(), [&](Value operand) {
    return llvm::is_contained(results, operand);
  });
}

void TileAndDistributeToWorkgroupsUsingForallOpPass::runOnOperation() {
  mlir::FunctionOpInterface funcOp = getOperation();
  auto *context = &getContext();
  SmallVector<Operation *> computeOps = getComputeOps(funcOp);
  Operation *rootTiledOp = nullptr;
  bool needsCheck = false;
  IRRewriter rewriter(context);
  FailureOr<TilingInfo> tilingInfo =
      getTiledAndDistributionInfo(rewriter, computeOps);
  if (failed(tilingInfo)) {
    return signalPassFailure();
  }
  auto tilableOp = dyn_cast_or_null<TilingInterface>(tilingInfo->tilableOp);
  if (!tilableOp) {
    // Did not find a tileable op. So do nothing.
    return;
  }
  mlir::DominanceInfo dominanceInfo(tilableOp);
  llvm::SmallDenseSet<Operation *> tiledAndFusedOps;
  collectTiledAndFusedOps(tilableOp, tiledAndFusedOps);
  // for (auto o: computeOps) {
  //     tiledAndFusedOps.insert(o);
  // }
  llvm::DenseSet<Operation *> yieldReplacementsFor;
  for (auto op : tiledAndFusedOps) {
    // Require replacement for values that are used after the main tilable op or
    // by ops that will definitely not be fused. Note that if a value is used as
    // an init of a DPS op, the user currently cannot be fused. Having a
    // replacement for it would attempt fusion and fail, so avoid such cases.
    if (llvm::any_of(op->getUsers(), [&](Operation *user) {
          if (isUsedAsInit(op, user))
            return false;
          return dominanceInfo.properlyDominates(tilableOp, user) ||
                 !tiledAndFusedOps.contains(user);
        })) {
      yieldReplacementsFor.insert(op);
    }
  }
  LDBG("selected root op is " << tilableOp << "\n");
  LDBG("yielding replacements for:\n");
  for (auto op : yieldReplacementsFor) {
    LDBG("  " << *op);
  }
  SmallVector<Attribute> deviceMappingAttribute =
      getMapping(context, tilingInfo->tileSizes);
  if (failed(IREE::Codegen::WorkgroupMappingAttr::verifyAttrList(
          context, funcOp.getLoc(), deviceMappingAttribute))) {
    return signalPassFailure();
  }
  scf::SCFTilingOptions tilingOptions;
  tilingOptions.setTileSizes(tilingInfo->tileSizes);
  tilingOptions.setInterchange(tilingInfo->interchange);
  tilingOptions.setMapping(deviceMappingAttribute);

  IREE::Codegen::WorkgroupReorderingAttrInterface workgroupReorderingStrategy =
      getLoweringConfig(tilingInfo->tilableOp).getWorkgroupReorderingStrategy();
  if (workgroupReorderingStrategy) {
    scf::SCFTilingOptions::GenerateLoopHeaderFn loopHeaderFn =
        [&workgroupReorderingStrategy](RewriterBase &rewriter, Location loc,
                                       ArrayRef<Range> loopRanges,
                                       ArrayRef<OpFoldResult> givenTileSizes,
                                       ValueRange outerDestinationTensors)
        -> FailureOr<scf::SCFTilingOptions::CustomLoopHeaderInfo> {
      return workgroupReorderingStrategy.generateLoopHeaderFn(
          rewriter, loc, loopRanges, givenTileSizes, outerDestinationTensors);
    };
    scf::SCFTilingOptions::GenerateLoopTerminatorFn terminatorFn =
        [&workgroupReorderingStrategy](
            RewriterBase &rewriter, Location loc,
            ArrayRef<LoopLikeOpInterface> loops, ValueRange tiledResults,
            ArrayRef<SmallVector<OpFoldResult>> resultOffsets,
            ArrayRef<SmallVector<OpFoldResult>> resultSizes,
            ValueRange destinationTensors) -> LogicalResult {
      return workgroupReorderingStrategy.generateLoopTerminatorFn(
          rewriter, loc, loops, tiledResults, resultOffsets, resultSizes,
          destinationTensors);
    };
    tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::CustomOp);
    tilingOptions.setCustomLoopGenerationFns(loopHeaderFn, terminatorFn);
  } else {
    tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForallOp);
  }

  scf::SCFTileAndFuseOptions tileAndFuseOptions;
  tileAndFuseOptions.setTilingOptions(tilingOptions);
  RewritePatternSet cleanupPatterns(context);
  tensor::ExtractSliceOp::getCanonicalizationPatterns(cleanupPatterns, context);
  tensor::DimOp::getCanonicalizationPatterns(cleanupPatterns, context);
  tensor::populateMergeConsecutiveInsertExtractSlicePatterns(cleanupPatterns);
  // TODO(Max191): Replace populateSwapExtractWithExpandPattern with upstream
  // MLIR version once it is available (llvm-project/pull/126898).
  populateSwapExtractWithExpandPattern(cleanupPatterns);
  // When fusing pads we do not want to generate zeroSliceGuards when doing
  // workgroup tiling. In `GPUApplyTilingLevelPass` we do have an option called
  // `allowZeroSlices` that can control this but we do not want these
  // generated if workgroup tiling is happening first.
  cleanupPatterns.insert<linalg::ExtractSliceOfPadTensorSwapPattern>(
      context, [](tensor::ExtractSliceOp) { return /*zeroSliceGuard=*/false; });
  tileAndFuseOptions.cleanupPatterns =
      FrozenRewritePatternSet(std::move(cleanupPatterns));

  // The control function that determines whether a tiled producer should yield
  // its replacement.
  scf::SCFTileAndFuseOptions::ControlFnTy controlFn =
      [&](tensor::ExtractSliceOp candidateSliceOp, OpResult originalProducer,
          bool isDestinationOperand)
      -> std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> {
    Operation *owner = originalProducer.getOwner();
    // if (isa<tensor::PadOp>(owner)) {
    //   return std::nullopt;
    // }
    bool yieldProducerReplacement = yieldReplacementsFor.contains(owner);
    return scf::SCFTileAndFuseOptions::ControlFnResult{
        yieldProducerReplacement};
    return std::nullopt;
  };
  tileAndFuseOptions.setFusionControlFn(controlFn);
  rewriter.setInsertionPoint(tilableOp);

  // If the `tilableOp` is a `memref` op, then just tile the operation.
  SmallVector<LoopLikeOpInterface> tilingLoops;
  if (tilableOp->getNumResults() == 0) {
    FailureOr<scf::SCFTilingResult> tilingResult =
        scf::tileUsingSCF(rewriter, tilableOp, tilingOptions);
    if (failed(tilingResult)) {
      funcOp.emitOpError("tiling failed");
      return signalPassFailure();
    }
    rewriter.eraseOp(tilableOp);
    std::swap(tilingResult->loops, tilingLoops);
  } else {
    FailureOr<scf::SCFTileAndFuseResult> tileAndFuseResult =
        scf::tileConsumerAndFuseProducersUsingSCF(rewriter, tilableOp,
                                                  tileAndFuseOptions);
    if (failed(tileAndFuseResult)) {
      funcOp.emitOpError("tile and fuse greedily failed");
      return signalPassFailure();
    }
    rootTiledOp = tileAndFuseResult->tiledAndFusedOps.front();
    for (auto [origValue, replacement] : tileAndFuseResult->replacements) {
      Value replacementCopy = replacement;
      rewriter.replaceUsesWithIf(origValue, replacement, [&](OpOperand &use) {
        Operation *user = use.getOwner();
        return !isa<tensor::DimOp>(user) &&
               dominanceInfo.dominates(replacementCopy, user);
      });
    }
    std::swap(tileAndFuseResult->loops, tilingLoops);

    LDBG("looking for additional fusion opportunities\n");
    FailureOr<std::queue<Operation *>> newFusionOpportunities =
        fuseConsumersIntoForall(
            rewriter, tileAndFuseResult->tiledAndFusedOps.getArrayRef(),
            tilingLoops, [&tiledAndFusedOps](Operation *op) {
              return tiledAndFusedOps.contains(op);
            });
    if (failed(newFusionOpportunities)) {
      needsCheck = true;
    } else {
      LDBG("found " << newFusionOpportunities->size()
                    << " new fusion opportunities\n");
      // Because we restrict to at most a single tilable consumer for yielding
      // a replacement, no new fusion opportunities will yield a replacement,
      // meaning there is no need to run consumer fusion again afterwards.
      // TODO: run producer and consumer fusion in one worklist.
      fuseProducersOfSlices(rewriter, *newFusionOpportunities,
                            tileAndFuseOptions, tilingLoops);
    }
  }
  if (!tilingLoops.empty()) {
    if (tilingLoops.size() != 1 || !isa<scf::ForallOp>(tilingLoops[0])) {
      funcOp.emitOpError(
          "expected tiling to produce a single `scf.forall` loop");
      return signalPassFailure();
    }

    // Reorder the workgroups if the strategy is set to `transpose`.
    // This just transposes the first two dimensions of the workgroup i.e., the
    // #iree.codegen.workgroup_id_x and #iree.codegen.workgroup_id_y.
    // Only reorders if the loop bounds are static.
    auto forallOp = cast<scf::ForallOp>(tilingLoops[0]);
    if (transposeWorkgroup) {
      SmallVector<Attribute> mappingAttrs(forallOp.getMappingAttr().getValue());
      int64_t mappingSize = mappingAttrs.size();
      if (areAllStaticLoopBounds(forallOp) && mappingSize >= 2) {
        std::swap(mappingAttrs[mappingSize - 1], mappingAttrs[mappingSize - 2]);
        forallOp.setMappingAttr(ArrayAttr::get(context, mappingAttrs));
      }
    }
  }

  // Cleanup patterns for tile and distribute
  {
    RewritePatternSet patterns(context);
    populateSwapExtractWithCollapsePattern(patterns);
    linalg::populateLinalgTilingCanonicalizationPatterns(patterns);
    tensor::populateFoldTensorEmptyPatterns(patterns);
    context->getOrLoadDialect<tensor::TensorDialect>()
        ->getCanonicalizationPatterns(patterns);
    context->getOrLoadDialect<IREE::LinalgExt::IREELinalgExtDialect>()
        ->getCanonicalizationPatterns(patterns);
    memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
    scf::ForallOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      funcOp.emitOpError("tiling canonicalization failed");
      return signalPassFailure();
    }
  }

  if (needsCheck) {
    LDBG("Verifying that all compute ops are distributed..\n");
    if (!verifyComputeOpsAfterDistribution(funcOp)) {
      rootTiledOp->emitOpError(
          "not all compute ops are within scf.forall distribution loops");
      return signalPassFailure();
    }
  }
  if (true) {
    LDBG(funcOp);

  }
  return;
}
std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createTileAndDistributeToWorkgroupsWithReordering(bool transposeWorkgroup) {
  return std::make_unique<TileAndDistributeToWorkgroupsUsingForallOpPass>(
      transposeWorkgroup);
}
} // namespace mlir::iree_compiler
