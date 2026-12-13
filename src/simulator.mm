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
        posBufs_[i] = [device newBufferWithLength:(size_t)MAX_PARTICLES * 16 options:MTLResourceStorageModePrivate];
        velBufs_[i] = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
        c03Bufs_[i] = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
        c47Bufs_[i] = [device newBufferWithLength:(size_t)MAX_PARTICLES * 8  options:MTLResourceStorageModePrivate];
    }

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

    simParamsBuf_ = [device newBufferWithLength:sizeof(SimParams) options:MTLResourceStorageModeShared];
    boatBuf_      = [device newBufferWithLength:sizeof(BoatState) options:MTLResourceStorageModeShared];

    emitParticlesPSO_ = makeSimPSO(device, library, @"emit_particles");
    emitHistPSO_      = makeSimPSO(device, library, @"emit_histogram");
    histPSO_          = makeSimPSO(device, library, @"histogram");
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
    updateBoatPSO_    = makeSimPSO(device, library, @"update_boat");

    reset(DEFAULT_PARTICLES);
}

void MLSMPMSimulator::reset(uint32_t newTarget) {
    targetParticles = std::clamp(newTarget, 100000u, (uint32_t)MAX_PARTICLES);
    numParticles = 0;
    bufIdx_ = 0;
    frameIndex_ = 0;
    framesSinceSort_ = 0;
    simTime = 0.0f;
    rogueWave = 0.0f;
    needsFullClear_ = true;
    sortPending_ = true;

    BoatState b = {};
    b.pos_scale    = simd_make_float4(FLUME_CENTER_X, FLUME_WATER_Y - 1.0f, 130.0f, BENCHY_LENGTH);
    b.quat         = simd_make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    b.vel_throttle = simd_make_float4(0.0f, 0.0f, 0.0f, 12.0f);
    b.omega_prop   = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    b.rudder_ctrl  = simd_make_float4(0.0f, 0.0f, 130.0f, 0.35f);
    b.metrics      = simd_make_float4(0.5f, 0.0f, 0.0f, 0.0f);
    b.probe_avg    = simd_make_float4(0.0f, 0.0f, -flowSpeed, FLUME_WATER_Y);
    b.extra        = simd_make_float4(1.4f, 0.0f, 0.0f, 0.0f);
    memcpy(boatBuf_.contents, &b, sizeof(b));
}

void MLSMPMSimulator::triggerRogueWave() {
    rogueWave = 1.0f;
}

BoatState MLSMPMSimulator::readBoatState() const {
    BoatState b;
    memcpy(&b, boatBuf_.contents, sizeof(b));
    return b;
}

float MLSMPMSimulator::currentPaddleZ() const {
    float baseWave = waveAmp * 4.5f * std::sin(simTime * waveFreq);
    float rogue = rogueWave * 9.5f * std::sin(rogueWave * 3.14159265f);
    return FLUME_MAX_Z - 4.0f - baseWave - rogue;
}

void MLSMPMSimulator::step(
    id<MTLCommandBuffer> cmdBuf,
    float deltaTime,
    const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute,
    const std::function<void(id<MTLComputeCommandEncoder>, id<MTLBuffer>, uint32_t)>& onAfterCompute
) {
    float ts = std::clamp(timeScale, 0.05f, 1.0f);
    float simDt = 0.20f * ts;
    simTime += std::min(deltaTime, 0.05f) * ts;
    frameIndex_++;

    if (rogueWave > 0.0f) {
        rogueWave = std::max(0.0f, rogueWave - std::min(deltaTime, 0.05f) * 0.55f * ts);
    }

    uint32_t oldCount = numParticles;
    uint32_t newCount = targetParticles;
    numParticles = newCount;
    if (newCount != oldCount) {
        sortPending_ = true;
    }

    bool doSort = sortPending_ || (framesSinceSort_ >= sortInterval_);

    SimParams params = {};
    params.particle_count = newCount;
    params.old_count      = oldCount;
    params.frame_index    = frameIndex_;
    params.slice_stride   = (oldCount == newCount) ? 8u : 1u;
    params.max_recycle    = 0u;
    params.num_b6         = NUM_B6;
    params.num_b6_groups  = NUM_B6_GROUPS;
    params.sim_dt         = simDt;
    params.time_scale     = ts;
    params.sim_time       = simTime;
    params.flow_speed     = flowSpeed;
    params.wave_amp       = waveAmp;
    params.wave_freq      = waveFreq;
    params.rogue_wave     = rogueWave;
    params.throttle_cmd   = throttleCmd;
    params.steer_cmd      = steerCmd;
    params.slope_sin      = 0.0f;
    params.slope_cos      = 1.0f;
    params.boat_enabled   = boatEnabled ? 1.0f : 0.0f;
    memcpy(simParamsBuf_.contents, &params, sizeof(params));

    // --- Single batched MTLBlitCommandEncoder before the serial mega compute pass ---
    {
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (needsFullClear_) {
            [blit fillBuffer:cellBuf_ range:NSMakeRange(0, cellBuf_.length) value:0];
            [blit fillBuffer:dirtyBuf_ range:NSMakeRange(0, dirtyBuf_.length) value:0];
            [blit fillBuffer:b6CountsBuf_ range:NSMakeRange(0, b6CountsBuf_.length) value:0];
            [blit fillBuffer:indirectBufs_[0] range:NSMakeRange(0, 4) value:0];
            [blit fillBuffer:indirectBufs_[1] range:NSMakeRange(0, 4) value:0];
            needsFullClear_ = false;
        }
        if (onBeforeCompute) {
            onBeforeCompute(blit, newCount);
        }
        [blit endEncoding];
    }

    // --- Single Serial Mega MTLComputeCommandEncoder: emit+sort -> 2 substeps -> 6-DOF boat -> Hi-Z cull ---
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    uint32_t partGroups256 = (newCount + 255u) / 256u;

    if (doSort) {
        // 1. Fused emit/recycle + B6 histogram
        [enc setComputePipelineState:emitHistPSO_];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:4];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:5];
        [enc setBuffer:boatBuf_ offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Race-free 2-level SIMD prefix scan over B6 bins
        [enc setComputePipelineState:scanBlocksPSO_];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
        [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
        [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:scanGroupsPSO_];
        [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:0];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 3. Heavy-first finalize_bins + reset b6_counts to 0 + emit b6_indirect
        [enc setComputePipelineState:finalizeBinsPSO_];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
        [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
        [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:3];
        [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:b6IndirectBuf_ offset:0 atIndex:6];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Coalesced 40B SoA scatter into ping-pong dst
        uint32_t dstIdx = bufIdx_ ^ 1u;
        [enc setComputePipelineState:scatterPSO_];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:posBufs_[dstIdx] offset:0 atIndex:4];
        [enc setBuffer:velBufs_[dstIdx] offset:0 atIndex:5];
        [enc setBuffer:c03Bufs_[dstIdx] offset:0 atIndex:6];
        [enc setBuffer:c47Bufs_[dstIdx] offset:0 atIndex:7];
        [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:8];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        bufIdx_ = dstIdx;
        sortPending_ = false;
        framesSinceSort_ = 0;
    } else {
        [enc setComputePipelineState:emitParticlesPSO_];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:4];
        [enc setBuffer:boatBuf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        framesSinceSort_++;
    }

    // --- 2 MLS-MPM Substeps per frame ---
    for (int sub = 0; sub < 2; sub++) {
        id<MTLBuffer> prevInd = indirectBufs_[sub ^ 1];
        id<MTLBuffer> currInd = indirectBufs_[sub];

        // Clear previously active 8x8x8 grid blocks
        [enc setComputePipelineState:clearGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:dirtyBuf_ offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:prevInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        // P2G Pass 1: Mass scatter + flush-time active block marking
        bool useSub0 = (sub == 0 && doSort);
        [enc setComputePipelineState:(useSub0 ? p2g1Sub0PSO_ : p2g1Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:1];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:2];
        [enc setBuffer:cellBuf_ offset:0 atIndex:3];
        [enc setBuffer:dirtyBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:5];
        [enc setBuffer:currInd offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // P2G Pass 2: EOS stress + momentum scatter + reset prevInd
        [enc setComputePipelineState:(useSub0 ? p2g2Sub0PSO_ : p2g2Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:cellBuf_ offset:0 atIndex:6];
        [enc setBuffer:prevInd offset:0 atIndex:7];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Update Grid: gravity, river current, wave-maker paddle, Benchy hull coupling, prop wash jet
        [enc setComputePipelineState:updateGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:2];
        [enc setBuffer:boatBuf_ offset:0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:currInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        // G2P: SoA 600-tile gather, Benchy hull particle push-out, native half4 store
        [enc setComputePipelineState:(useSub0 ? g2pSub0PSO_ : g2pSub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:cellBuf_ offset:0 atIndex:6];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:7];
        [enc setBuffer:boatBuf_ offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // --- 6-DOF 3DBenchy Hydrodynamics (1 SIMD-group = 32 threads, reads updated bulk grid) ---
    if (boatEnabled) {
        [enc setComputePipelineState:updateBoatPSO_];
        [enc setBuffer:boatBuf_ offset:0 atIndex:0];
        [enc setBuffer:cellBuf_ offset:0 atIndex:1];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // --- Append Hi-Z sphere occlusion culling inside the same serial compute encoder ---
    if (onAfterCompute) {
        onAfterCompute(enc, posBufs_[bufIdx_], newCount);
    }

    [enc endEncoding];
}
