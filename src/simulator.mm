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

static simd_float4 quatFromAxisAngle(simd_float3 axis, float rad) {
    simd_float3 a = simd_normalize(axis);
    float s = std::sin(rad * 0.5f);
    return simd_make_float4(a.x * s, a.y * s, a.z * s, std::cos(rad * 0.5f));
}

static simd_float4 quatMulCPU(simd_float4 a, simd_float4 b) {
    return simd_make_float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

MLSMPMSimulator::MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library, id<MTLTexture> bunnySdfTex)
    : bunnySdfTex_(bunnySdfTex) {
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
    bunnyBuf_     = [device newBufferWithLength:sizeof(BunnyState) options:MTLResourceStorageModeShared];

    emitParticlesPSO_ = makeSimPSO(device, library, @"emit_particles");
    emitHistPSO_      = makeSimPSO(device, library, @"emit_histogram");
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
    updateBunnyPSO_   = makeSimPSO(device, library, @"update_bunny");

    resetPool(DEFAULT_PARTICLES);
}

void MLSMPMSimulator::dropBunny(float heightY, float xOffset, float zOffset, bool randomTilt) {
    dropCounter_++;
    float yaw = 0.55f;
    float tiltX = 0.14f;
    float tiltZ = -0.10f;
    float spinY = 0.08f;
    if (randomTilt && dropCounter_ > 1) {
        float k = (float)dropCounter_;
        yaw   = std::fmod(k * 1.6180339f * 6.2831853f, 6.2831853f);
        tiltX = std::sin(k * 2.3f) * 0.35f;
        tiltZ = std::cos(k * 1.9f) * 0.35f;
        spinY = std::sin(k * 3.1f) * 0.25f;
    }

    simd_float4 qy = quatFromAxisAngle(simd_make_float3(0.0f, 1.0f, 0.0f), yaw);
    simd_float4 qx = quatFromAxisAngle(simd_make_float3(1.0f, 0.0f, 0.0f), tiltX);
    simd_float4 qz = quatFromAxisAngle(simd_make_float3(0.0f, 0.0f, 1.0f), tiltZ);
    simd_float4 q  = simd_normalize(quatMulCPU(qy, quatMulCPU(qx, qz)));

    float px = std::clamp(POOL_CENTER_X + xOffset, POOL_MIN_X + 26.0f, POOL_MAX_X - 26.0f);
    float pz = std::clamp(POOL_CENTER_Z + zOffset, POOL_MIN_Z + 26.0f, POOL_MAX_Z - 26.0f);
    float py = std::clamp(heightY, POOL_WATER_Y + 14.0f, (float)GRID_Y - 16.0f);

    BunnyState b = {};
    b.pos_scale   = simd_make_float4(px, py, pz, BUNNY_SIZE);
    b.quat        = q;
    b.vel_density = simd_make_float4(0.0f, -0.6f, 0.0f, bunnyDensity);
    b.omega_pad   = simd_make_float4(tiltZ * 0.25f, spinY, -tiltX * 0.25f, 0.0f);
    b.metrics     = simd_make_float4(POOL_WATER_Y, 0.6f, 0.0f, 0.0f);
    memcpy(bunnyBuf_.contents, &b, sizeof(b));
}

void MLSMPMSimulator::resetPool(uint32_t newTarget) {
    targetParticles = std::clamp(newTarget, 100000u, (uint32_t)MAX_PARTICLES);
    numParticles = 0;
    bufIdx_ = 0;
    frameIndex_ = 0;
    framesSinceSort_ = 0;
    dropCounter_ = 0;
    simTime = 0.0f;
    needsFullClear_ = true;
    sortPending_ = true;
    dropBunny(dropHeight, 0.0f, 0.0f, false);
}

BunnyState MLSMPMSimulator::readBunnyState() const {
    BunnyState b;
    memcpy(&b, bunnyBuf_.contents, sizeof(b));
    return b;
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

    uint32_t oldCount = numParticles;
    uint32_t newCount = targetParticles;
    numParticles = newCount;
    if (newCount != oldCount) sortPending_ = true;

    bool doSort = sortPending_ || (framesSinceSort_ >= sortInterval_);

    SimParams params = {};
    params.particle_count = newCount;
    params.old_count      = oldCount;
    params.frame_index    = frameIndex_;
    params.slice_stride   = (oldCount == newCount) ? 8u : 1u;
    params.num_b6         = NUM_B6;
    params.num_b6_groups  = NUM_B6_GROUPS;
    params.sim_dt         = simDt;
    params.time_scale     = ts;
    params.sim_time       = simTime;
    params.bunny_density  = bunnyDensity;
    params.bunny_enabled  = bunnyEnabled ? 1.0f : 0.0f;
    memcpy(simParamsBuf_.contents, &params, sizeof(params));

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
        if (onBeforeCompute) onBeforeCompute(blit, newCount);
        [blit endEncoding];
    }

    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    uint32_t partGroups256 = (newCount + 255u) / 256u;

    if (doSort) {
        [enc setComputePipelineState:emitHistPSO_];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:4];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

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
        [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        framesSinceSort_++;
    }

    for (int sub = 0; sub < 2; sub++) {
        id<MTLBuffer> prevInd = indirectBufs_[sub ^ 1];
        id<MTLBuffer> currInd = indirectBufs_[sub];

        [enc setComputePipelineState:clearGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:dirtyBuf_ offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:prevInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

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

        [enc setComputePipelineState:updateGridPSO_];
        [enc setBuffer:cellBuf_ offset:0 atIndex:0];
        [enc setBuffer:activeBlocksBuf_ offset:0 atIndex:1];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:2];
        [enc setBuffer:bunnyBuf_ offset:0 atIndex:3];
        [enc setTexture:bunnySdfTex_ atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:currInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        [enc setComputePipelineState:(useSub0 ? g2pSub0PSO_ : g2pSub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velBufs_[bufIdx_] offset:0 atIndex:1];
        [enc setBuffer:c03Bufs_[bufIdx_] offset:0 atIndex:2];
        [enc setBuffer:c47Bufs_[bufIdx_] offset:0 atIndex:3];
        [enc setBuffer:b6BinRangesBuf_ offset:0 atIndex:4];
        [enc setBuffer:activeB6Buf_ offset:0 atIndex:5];
        [enc setBuffer:cellBuf_ offset:0 atIndex:6];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:7];
        [enc setBuffer:bunnyBuf_ offset:0 atIndex:8];
        [enc setTexture:bunnySdfTex_ atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (bunnyEnabled) {
        [enc setComputePipelineState:updateBunnyPSO_];
        [enc setBuffer:bunnyBuf_ offset:0 atIndex:0];
        [enc setBuffer:cellBuf_ offset:0 atIndex:1];
        [enc setBuffer:simParamsBuf_ offset:0 atIndex:2];
        [enc setTexture:bunnySdfTex_ atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (onAfterCompute) onAfterCompute(enc, posBufs_[bufIdx_], newCount);
    [enc endEncoding];
}
