#include "simulator.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

static id<MTLComputePipelineState> makeSimPSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Missing Metal kernel: %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (err || !pso) {
        fprintf(stderr, "Sim PSO failed (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

MLSMPMSimulator::MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library) {
    for (int i = 0; i < 2; i++) {
        posBufs_[i]     = [device newBufferWithLength:(size_t)MAX_PARTICLES * 16 options:MTLResourceStorageModePrivate];
        velBufs_[i]     = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
        c03Bufs_[i]     = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
        c47Bufs_[i]     = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
        visFlagBufs_[i] = [device newBufferWithLength:(size_t)MAX_PARTICLES      options:MTLResourceStorageModePrivate];
    }
    permBuf_ = [device newBufferWithLength:(size_t)MAX_PARTICLES * 4 options:MTLResourceStorageModePrivate];

    size_t gridCells = (size_t)GRID_X * GRID_Y * GRID_Z;
    cellBuf_         = [device newBufferWithLength:gridCells * 16 options:MTLResourceStorageModePrivate];
    dirtyBuf_        = [device newBufferWithLength:(size_t)TOTAL_BLOCKS * 4 options:MTLResourceStorageModePrivate];
    activeBlocksBuf_ = [device newBufferWithLength:(size_t)TOTAL_BLOCKS * 4 options:MTLResourceStorageModePrivate];

    for (int i = 0; i < 2; i++) {
        indirectBufs_[i] = [device newBufferWithLength:sizeof(DispatchIndirectArgs) options:MTLResourceStorageModeShared];
        DispatchIndirectArgs initArgs = { 0u, 1u, 1u };
        memcpy(indirectBufs_[i].contents, &initArgs, sizeof(initArgs));
    }

    b6CountsBuf_      = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    b6OffsetsBuf_     = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    b6GroupMetaBuf_   = [device newBufferWithLength:(size_t)(NUM_B6_GROUPS + 1) * 16 options:MTLResourceStorageModePrivate];
    b6BinRangesBuf_   = [device newBufferWithLength:(size_t)NUM_B6 * 8 options:MTLResourceStorageModePrivate];
    b6WriteCursorBuf_ = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    activeB6Buf_      = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    b6IndirectBuf_    = [device newBufferWithLength:sizeof(DispatchIndirectArgs) options:MTLResourceStorageModeShared];
    {
        DispatchIndirectArgs initB6 = { 0u, 1u, 1u };
        memcpy(b6IndirectBuf_.contents, &initB6, sizeof(initB6));
    }

    for (uint32_t i = 0; i < kMaxInFlight; i++) {
        simParamsBufs_[i] = [device newBufferWithLength:sizeof(SimParams) options:MTLResourceStorageModeShared];
    }
    for (int i = 0; i < 2; ++i) {
        duckBufs_[i] = [device newBufferWithLength:256 * sizeof(Duck) options:MTLResourceStorageModePrivate];
    }
    duckArgs_ = [device newBufferWithLength:32 options:MTLResourceStorageModePrivate];
    prepareDucksPSO_ = makeSimPSO(device, library, @"prepare_ducks");
    updateDucksPSO_ = makeSimPSO(device, library, @"update_ducks");
    recycleBuf_ = [device newBufferWithLength:4 options:MTLResourceStorageModePrivate];

    emitPSO_          = makeSimPSO(device, library, @"emit_river");
    scanBlocksPSO_    = makeSimPSO(device, library, @"scan_blocks");
    scanGroupsPSO_    = makeSimPSO(device, library, @"scan_groups");
    finalizeBinsPSO_  = makeSimPSO(device, library, @"finalize_bins");
    scatterPSO_       = makeSimPSO(device, library, @"scatter");
    clearGridPSO_     = makeSimPSO(device, library, @"clear_grid");
    p2g1Sub0PSO_      = makeSimPSO(device, library, @"p2g_1_sub0");
    p2g1Sub1PSO_      = makeSimPSO(device, library, @"p2g_1_sub1");
    p2g2Sub0PSO_      = makeSimPSO(device, library, @"p2g_2_sub0");
    p2g2Sub1PSO_      = makeSimPSO(device, library, @"p2g_2_sub1");
    updateGridPSO_    = makeSimPSO(device, library, @"update_grid");
    g2pSub0PSO_       = makeSimPSO(device, library, @"g2p_sub0");
    g2pSub1PSO_       = makeSimPSO(device, library, @"g2p_sub1");
}

void MLSMPMSimulator::spawnDucks(uint32_t count, bool bounce) {
    pendingDucks_ += count;
    if (bounce) motherBounce_ = 1;
}

void MLSMPMSimulator::resetRiver() {
    duckSeed_ = 13;
    pendingDucks_ = 0;
    motherBounce_ = 0;
    emitCarry_ = recycleCarry_ = 0;
    river.velocity = {};
    numParticles = 0;
    bufIdx_ = 0;
    frameIndex_ = 0;
    simTime = 0.0f;
    needsFullClear_ = true;
    markAllPending_ = true;
}

void MLSMPMSimulator::step(
    id<MTLCommandBuffer> cmdBuf,
    float deltaTime,
    uint32_t frameSlot,
    const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute
) {
    float ts = std::clamp(timeScale, 0.05f, 1.0f);
    float simDt = 0.20f * ts;
    simTime += std::min(deltaTime, 0.05f) * ts;
    frameIndex_++;

    uint32_t oldCount = numParticles;
    emitCarry_ += oldCount == 0 ? 92000 : 12000 * ts;
    uint32_t add = uint32_t(emitCarry_);
    emitCarry_ -= add;
    uint32_t newCount = numParticles = std::min(oldCount + add, uint32_t(MAX_PARTICLES));
    if (oldCount >= 900000) recycleCarry_ += recycleRate(river.sine, newCount) * ts;

    SimParams params = {};
    params.particle_count = newCount;
    params.old_count = oldCount;
    params.frame_index = frameIndex_;
    params.max_recycle = uint32_t(recycleCarry_);
    recycleCarry_ -= params.max_recycle;
    params.sim_dt = simDt;
    params.time_scale = ts;
    params.sim_time = simTime;
    params.river = river;
    river.velocity *= 0.72f;
    params.new_ducks = pendingDucks_;
    params.duck_seed = duckSeed_;
    params.mother_bounce = motherBounce_;
    motherBounce_ = std::max(0.0f, motherBounce_ - deltaTime * 2.2f * ts);
    duckSeed_ += pendingDucks_;
    pendingDucks_ = 0;
    id<MTLBuffer> spBuf = simParamsBufs_[frameSlot % kMaxInFlight];
    memcpy(spBuf.contents, &params, sizeof(params));

    {
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        size_t bytes = duckBufs_[0].length;
        if (duckSeed_ * sizeof(Duck) > bytes) {
            id<MTLBuffer> old = duckBufs_[bufIdx_];
            while (bytes < duckSeed_ * sizeof(Duck)) bytes *= 2;
            for (int i = 0; i < 2; ++i) {
                duckBufs_[i] = [old.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            }
            [blit copyFromBuffer:old sourceOffset:0 toBuffer:duckBufs_[bufIdx_] destinationOffset:0 size:old.length];
        }
        if (needsFullClear_) {
            [blit fillBuffer:cellBuf_ range:NSMakeRange(0, cellBuf_.length) value:0];
            [blit fillBuffer:dirtyBuf_ range:NSMakeRange(0, dirtyBuf_.length) value:0];
            [blit fillBuffer:b6CountsBuf_ range:NSMakeRange(0, b6CountsBuf_.length) value:0];
            [blit fillBuffer:indirectBufs_[0] range:NSMakeRange(0, 4) value:0];
            [blit fillBuffer:indirectBufs_[1] range:NSMakeRange(0, 4) value:0];
            needsFullClear_ = false;
        }
        [blit fillBuffer:recycleBuf_ range:NSMakeRange(0, 4) value:0];
        if (onBeforeCompute) onBeforeCompute(blit, newCount);
        [blit endEncoding];
    }

    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    uint32_t partGroups256 = (newCount + 255u) / 256u;

    {
        [enc setComputePipelineState:emitPSO_];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:4];
        [enc setBuffer:spBuf offset:0 atIndex:5];
        [enc setBuffer:visFlagBufs_[bufIdx_] offset:0 atIndex:6];
        [enc setBuffer:recycleBuf_ offset:0 atIndex:7];
        uint32_t count = oldCount == newCount ? (oldCount + 1) / 2 :
                         params.max_recycle ? newCount : newCount - oldCount;
        [enc dispatchThreadgroups:MTLSizeMake((count + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:scanBlocksPSO_];
    [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
    [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
    [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
    [enc setBuffer:spBuf offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:scanGroupsPSO_];
    [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:0];
    [enc setBuffer:spBuf offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:finalizeBinsPSO_];
    [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
    [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
    [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
    [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:3];
    [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:4];
    [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
    [enc setBuffer:b6IndirectBuf_ offset:0 atIndex:6];
    [enc setBuffer:spBuf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Deferred-state scatter: copies pos + vis_flag + perm_buf (skips 48B/particle vel/C copy!)
    uint32_t prevBufIdx = bufIdx_;
    uint32_t dstIdx = bufIdx_ ^ 1u;
    [enc setComputePipelineState:scatterPSO_];
    [enc setBuffer:posBufs_[prevBufIdx] offset:0 atIndex:0];
    [enc setBuffer:posBufs_[dstIdx] offset:0 atIndex:1];
    [enc setBuffer:permBuf_ offset:0 atIndex:2];
    [enc setBuffer:visFlagBufs_[prevBufIdx] offset:0 atIndex:3];
    [enc setBuffer:visFlagBufs_[dstIdx] offset:0 atIndex:4];
    [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:5];
    [enc setBuffer:spBuf offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    bufIdx_ = dstIdx;

    [enc setComputePipelineState:prepareDucksPSO_];
    [enc setBuffer:duckBufs_[prevBufIdx] offset:0 atIndex:0];
    [enc setBuffer:duckArgs_ offset:0 atIndex:1];
    [enc setBuffer:spBuf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    for (int sub = 0; sub < 2; sub++) {
        id<MTLBuffer> prevInd = indirectBufs_[sub ^ 1];
        id<MTLBuffer> currInd = indirectBufs_[sub];

        [enc setComputePipelineState:clearGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:dirtyBuf_ offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:prevInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        bool isSub0 = (sub == 0);
        [enc setComputePipelineState:(isSub0 ? p2g1Sub0PSO_ : p2g1Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:1];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:2];
        [enc setBuffer:cellBuf_ offset:0 atIndex:3];
        [enc setBuffer:dirtyBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:5];
        [enc setBuffer:currInd offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Substep 0 reads deferred vel/C from prevBufIdx via permBuf_; substep 1 reads sorted bufIdx_!
        uint32_t stateIdx = isSub0 ? prevBufIdx : bufIdx_;
        [enc setComputePipelineState:(isSub0 ? p2g2Sub0PSO_ : p2g2Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[stateIdx] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[stateIdx] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[stateIdx] offset:0 atIndex:3];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:cellBuf_ offset:0 atIndex:6];
        [enc setBuffer:prevInd offset:0 atIndex:7];
        [enc setBuffer:spBuf offset:0 atIndex:8];
        if (isSub0) {
            [enc setBuffer:permBuf_ offset:0 atIndex:9];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:updateGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:spBuf offset:0 atIndex:2];
        [enc setBuffer:duckBufs_[prevBufIdx] offset:0 atIndex:3];
        [enc setBuffer:duckArgs_ offset:0 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:currInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        [enc setComputePipelineState:(isSub0 ? g2pSub0PSO_ : g2pSub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:cellBuf_ offset:0 atIndex:6];
        [enc setBuffer:spBuf offset:0 atIndex:7];
        [enc setBuffer:duckBufs_[prevBufIdx] offset:0 atIndex:8];
        [enc setBuffer:duckArgs_ offset:0 atIndex:10];
        if (!isSub0) {
            [enc setBuffer:b6CountsBuf_ offset:0 atIndex:9];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:updateDucksPSO_];
    [enc setBuffer:duckBufs_[prevBufIdx] offset:0 atIndex:0];
    [enc setBuffer:duckBufs_[bufIdx_] offset:0 atIndex:1];
    [enc setBuffer:cellBuf_ offset:0 atIndex:2];
    [enc setBuffer:spBuf offset:0 atIndex:3];
    [enc setBuffer:duckArgs_ offset:0 atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:duckArgs_ indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
}
