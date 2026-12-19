#include "simulator.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

#ifndef P2G1_WG
#define P2G1_WG 256
#endif
#ifndef P2G2_SUB0_WG
#define P2G2_SUB0_WG 128
#endif
#ifndef P2G2_SUB1_WG
#define P2G2_SUB1_WG 128
#endif
#ifndef P2G_MAX_CHUNK
#define P2G_MAX_CHUNK 3072
#endif
#ifndef SORT_INTERVAL
#define SORT_INTERVAL 2
#endif

static id<MTLComputePipelineState> makeSimPSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, bool mul32 = false) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Missing Metal kernel: %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = nil;
    if (mul32) {
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    } else {
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    }
    if (err || !pso) {
        fprintf(stderr, "Sim PSO failed (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static constexpr size_t kPermAliasOffset = ((size_t)BRICK_MAP_SIZE * 4u + 255u) & ~255u;

static size_t visBitsBytes(uint32_t count) {
    return (size_t)((count + 31u) >> 5u) * 4u;
}

static uint32_t calcMaxActiveBins(uint32_t cap) {
    return (uint32_t)NUM_B6 + ((cap + 1023u) / 1024u) + 1024u;
}

MLSMPMSimulator::MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library, uint32_t initialParticles)
    : device_(device) {
    sortInterval_ = SORT_INTERVAL;
    uint64_t maxBuf = device.maxBufferLength;
    uint64_t ws = device.recommendedMaxWorkingSetSize;
    uint64_t wsBudget = ws > (1536ull << 20) ? (ws - (1024ull << 20)) * 3ull / 5ull : (1024ull << 20);
    uint64_t capBuf = maxBuf / 16ull;
    uint64_t capWs = wsBudget / 56ull;
    uint32_t safeCap = (uint32_t)std::min<uint64_t>(kHardMaxParticles, std::min(capBuf, capWs));
    maxParticles_ = std::max(kDefaultParticles, safeCap & ~3u);
    targetParticles_ = std::clamp(initialParticles, 50000u, maxParticles_) & ~3u;
    initParticles_ = targetParticles_;
    capacity_ = targetParticles_;
    if (targetParticles_ != kDefaultParticles) {
        double scale = (double)targetParticles_ / (double)kDefaultParticles;
        initialBurst_ = (float)std::min<uint32_t>(targetParticles_, std::max<uint32_t>(1u, (uint32_t)std::llround(92000.0 * scale)));
        emitRate_ = (float)std::max(1.0, std::round(12000.0 * scale));
        recycleThreshold_ = (uint32_t)std::llround((double)targetParticles_ * 0.45);
    }

    for (int i = 0; i < 2; i++) {
        posBufs_[i] = [device newBufferWithLength:(size_t)capacity_ * 8 options:MTLResourceStorageModePrivate];
    }
    for (int i = 0; i < 3; i++) {
        visFlagBufs_[i] = [device newBufferWithLength:visBitsBytes(capacity_) options:MTLResourceStorageModePrivate];
    }
    velCBuf_ = [device newBufferWithLength:(size_t)capacity_ * 16 options:MTLResourceStorageModePrivate];

    size_t brickMassBytes   = ((size_t)BRICK_MAP_SIZE + (size_t)MAX_BRICKS + 4u + (size_t)MAX_BRICKS * 512u) * 4u;
    size_t brickVelBytes    = (size_t)MAX_BRICKS * 3u * 512u * 4u;
    size_t brickVelF16Bytes = (size_t)BRICK_MAP_SIZE * 4u + (size_t)MAX_BRICKS * 512u * 8u;
    brickMassBuf_   = [device newBufferWithLength:brickMassBytes   options:MTLResourceStorageModePrivate];
    brickVelBuf_    = [device newBufferWithLength:brickVelBytes    options:MTLResourceStorageModePrivate];
    brickVelF16Buf_ = [device newBufferWithLength:brickVelF16Bytes options:MTLResourceStorageModePrivate];

    size_t permBytes = (size_t)capacity_ * 4u;
    if (brickVelF16Bytes >= kPermAliasOffset + permBytes) {
        permBuf_ = nil;
        permOffset_ = kPermAliasOffset;
    } else {
        permBuf_ = [device newBufferWithLength:permBytes options:MTLResourceStorageModePrivate];
        permOffset_ = 0;
    }

    for (int i = 0; i < 2; i++) {
        indirectBufs_[i] = [device newBufferWithLength:sizeof(DispatchIndirectArgs) options:MTLResourceStorageModePrivate];
    }

    activeBinsCap_ = calcMaxActiveBins(capacity_);
    size_t maxActiveBins = (size_t)activeBinsCap_;
    b6CountsBuf_      = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    b6OffsetsBuf_     = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    b6GroupMetaBuf_   = [device newBufferWithLength:(size_t)NUM_B6_GROUPS * 16 options:MTLResourceStorageModePrivate];
    b6WriteCursorBuf_ = [device newBufferWithLength:(size_t)NUM_B6 * 4 options:MTLResourceStorageModePrivate];
    activeBinsBuf_    = [device newBufferWithLength:maxActiveBins * 16 options:MTLResourceStorageModePrivate];
    binOriginsBuf_    = [device newBufferWithLength:maxActiveBins * 4 options:MTLResourceStorageModePrivate];
    binBoundsBuf_     = [device newBufferWithLength:maxActiveBins * 8 options:MTLResourceStorageModePrivate];
    recycleBinsBuf_   = [device newBufferWithLength:(4 + maxActiveBins) * 4 options:MTLResourceStorageModeShared];
    {
        uint32_t initRB[4] = { 0u, 1u, 1u, activeBinsCap_ };
        if (recycleBinsBuf_) memcpy(recycleBinsBuf_.contents, initRB, sizeof(initRB));
    }
    groupPermBuf_     = [device newBufferWithLength:(size_t)capacity_ * 4 options:MTLResourceStorageModePrivate];
    b6IndirectBuf_    = [device newBufferWithLength:32 options:MTLResourceStorageModePrivate];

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

    emitPSO_            = makeSimPSO(device, library, @"emit_river");
    recycleFixupPSO_    = makeSimPSO(device, library, @"recycle_fixup");
    histogramAllPSO_    = makeSimPSO(device, library, @"histogram_all");
    scanBlocksPSO_      = makeSimPSO(device, library, @"scan_blocks");
    finalizeBinsPSO_    = makeSimPSO(device, library, @"finalize_bins");
    scatterPSO_         = makeSimPSO(device, library, @"scatter", true);
    clearBrickMapPSO_   = makeSimPSO(device, library, @"clear_brick_map");
    allocBricksSub0PSO_ = makeSimPSO(device, library, @"alloc_bricks_sub0");
    allocBricksSub1PSO_ = makeSimPSO(device, library, @"alloc_bricks_sub1");
    p2g1Sub0PSO_        = makeSimPSO(device, library, @"p2g_1_sub0");
    p2g1Sub1PSO_        = makeSimPSO(device, library, @"p2g_1_sub1");
    p2g2Sub0PSO_        = makeSimPSO(device, library, @"p2g_2_sub0");
    p2g2Sub1PSO_        = makeSimPSO(device, library, @"p2g_2_sub1");
    updateGridPSO_      = makeSimPSO(device, library, @"update_grid");
    g2pSub0PSO_         = makeSimPSO(device, library, @"g2p_sub0");
    g2pSub1PSO_         = makeSimPSO(device, library, @"g2p_sub1");
    g2pSub1HistPSO_     = makeSimPSO(device, library, @"g2p_sub1_hist");
}

void MLSMPMSimulator::spawnDucks(uint32_t count, bool bounce) {
    pendingDucks_ += count;
    if (bounce) motherBounce_ = 1;
}

float MLSMPMSimulator::densityInvCbrt() const {
    return (float)std::pow((double)initParticles_ / (double)kDefaultParticles, -1.0 / 3.0);
}

float MLSMPMSimulator::recommendedRadius() const {
    return std::clamp(std::round(0.78f * densityInvCbrt() * 100.0f) * 0.01f, 0.25f, 1.80f);
}

float MLSMPMSimulator::thickScale() const {
    return (float)std::pow((double)initParticles_ / (double)kDefaultParticles, 1.0 / 6.0);
}

bool MLSMPMSimulator::ensureCapacity(uint32_t needed) {
    if (needed > maxParticles_) return false;
    if (needed <= capacity_ || needed <= pendingGrowCap_) return true;
    uint32_t nextCap = std::max(capacity_, pendingGrowCap_);
    while (nextCap < needed && nextCap < maxParticles_) {
        nextCap = (uint32_t)std::min<uint64_t>(maxParticles_, (uint64_t)nextCap * 2ull);
    }
    pendingGrowCap_ = nextCap;
    return true;
}

uint32_t MLSMPMSimulator::addParticles(uint32_t delta) {
    uint32_t room = maxParticles_ > targetParticles_ ? maxParticles_ - targetParticles_ : 0u;
    uint32_t add = std::min(delta, room) & ~3u;
    if (add == 0u) return 0u;
    uint32_t needed = targetParticles_ + add;
    if (!ensureCapacity(needed)) return 0u;
    targetParticles_ = needed;
    cannonPending_ += add;
    return add;
}

void MLSMPMSimulator::resetRiver() {
    targetParticles_ = initParticles_;
    pendingGrowCap_ = 0;
    duckSeed_ = 13;
    pendingDucks_ = 0;
    motherBounce_ = 0;
    emitCarry_ = recycleCarry_ = cannonCarry_ = 0;
    cannonPending_ = 0;
    river.velocity = {};
    numParticles = 0;
    bufIdx_ = 0;
    visReadIdx_ = 0;
    duckIdx_ = 0;
    frameIndex_ = 0;
    framesSinceSort_ = 0;
    simTime = 0.0f;
    needsFullClear_ = true;
    markAllPending_ = true;
    sortPending_ = true;
    countsZeroed_ = false;
    preHistValid_ = false;
    emitHistValid_ = true;
    preHistBufIdx_ = 0;
    preHistCount_ = 0;
    preHistCos_ = preHistSin_ = 0;
}

void MLSMPMSimulator::step(
    id<MTLCommandBuffer> cmdBuf,
    float deltaTime,
    uint32_t frameSlot,
    const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute,
    const std::function<void(id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t)>& onAfterCompute
) {
    float ts = std::clamp(timeScale, 0.05f, 1.0f);
    float simDt = 0.20f * ts;
    simTime += std::min(deltaTime, 0.05f) * ts;
    frameIndex_++;

    uint32_t oldCount = numParticles;
    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (pendingGrowCap_ > capacity_) {
        uint32_t newCap = pendingGrowCap_;
        uint32_t newBinsCap = calcMaxActiveBins(newCap);
        id<MTLBuffer> newPos[2] = {
            [device_ newBufferWithLength:(size_t)newCap * 8 options:MTLResourceStorageModePrivate],
            [device_ newBufferWithLength:(size_t)newCap * 8 options:MTLResourceStorageModePrivate],
        };
        id<MTLBuffer> newVis[3] = {
            [device_ newBufferWithLength:visBitsBytes(newCap) options:MTLResourceStorageModePrivate],
            [device_ newBufferWithLength:visBitsBytes(newCap) options:MTLResourceStorageModePrivate],
            [device_ newBufferWithLength:visBitsBytes(newCap) options:MTLResourceStorageModePrivate],
        };
        id<MTLBuffer> newVelC = [device_ newBufferWithLength:(size_t)newCap * 16 options:MTLResourceStorageModePrivate];
        size_t newPermBytes = (size_t)newCap * 4u;
        bool aliasPerm = brickVelF16Buf_.length >= kPermAliasOffset + newPermBytes;
        id<MTLBuffer> newPerm = aliasPerm ? nil : [device_ newBufferWithLength:newPermBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> newGroupPerm = [device_ newBufferWithLength:(size_t)newCap * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> newActiveBins = activeBinsBuf_;
        id<MTLBuffer> newBinOrigins = binOriginsBuf_;
        id<MTLBuffer> newBinBounds = binBoundsBuf_;
        id<MTLBuffer> newRecycleBins = recycleBinsBuf_;
        bool needBins = newBinsCap > activeBinsCap_;
        if (needBins) {
            newActiveBins = [device_ newBufferWithLength:(size_t)newBinsCap * 16 options:MTLResourceStorageModePrivate];
            newBinOrigins = [device_ newBufferWithLength:(size_t)newBinsCap * 4 options:MTLResourceStorageModePrivate];
            newBinBounds  = [device_ newBufferWithLength:(size_t)newBinsCap * 8 options:MTLResourceStorageModePrivate];
            newRecycleBins = [device_ newBufferWithLength:(size_t)(4u + newBinsCap) * 4 options:MTLResourceStorageModeShared];
        }
        if (!newPos[0] || !newPos[1] || !newVis[0] || !newVis[1] || !newVis[2] || !newVelC || (!aliasPerm && !newPerm) || !newGroupPerm ||
            !newActiveBins || !newBinOrigins || !newBinBounds || !newRecycleBins) {
            fprintf(stderr, "Failed to grow particle buffers to %u\n", newCap);
            pendingGrowCap_ = 0;
            targetParticles_ = std::min(targetParticles_, capacity_);
            numParticles = std::min(numParticles, capacity_);
            oldCount = numParticles;
            uint32_t room = targetParticles_ > oldCount ? targetParticles_ - oldCount : 0u;
            cannonPending_ = std::min(cannonPending_, room);
            if (cannonPending_ == 0u) cannonCarry_ = 0.0f;
        } else {
            if (oldCount > 0) {
                [blit copyFromBuffer:posBufs_[bufIdx_] sourceOffset:0 toBuffer:newPos[bufIdx_] destinationOffset:0 size:(size_t)oldCount * 8];
                [blit copyFromBuffer:visFlagBufs_[visReadIdx_] sourceOffset:0 toBuffer:newVis[visReadIdx_] destinationOffset:0 size:visBitsBytes(oldCount)];
                [blit copyFromBuffer:velCBuf_ sourceOffset:0 toBuffer:newVelC destinationOffset:0 size:(size_t)oldCount * 16];
            }
            for (int i = 0; i < 2; i++) {
                posBufs_[i] = newPos[i];
            }
            for (int i = 0; i < 3; i++) {
                visFlagBufs_[i] = newVis[i];
            }
            velCBuf_ = newVelC;
            permBuf_ = newPerm;
            permOffset_ = aliasPerm ? kPermAliasOffset : 0;
            groupPermBuf_ = newGroupPerm;
            if (needBins) {
                uint32_t initRB[4] = { 0u, 1u, 1u, newBinsCap };
                memcpy(newRecycleBins.contents, initRB, sizeof(initRB));
                activeBinsBuf_ = newActiveBins;
                binOriginsBuf_ = newBinOrigins;
                binBoundsBuf_ = newBinBounds;
                recycleBinsBuf_ = newRecycleBins;
                activeBinsCap_ = newBinsCap;
                preHistValid_ = false;
            }
            capacity_ = newCap;
            pendingGrowCap_ = 0;
            sortPending_ = true;
        }
    }

    uint32_t add = 0;
    uint32_t emitMode = 0;
    if (oldCount == 0) {
        emitCarry_ += initialBurst_;
        add = uint32_t(emitCarry_);
        emitCarry_ -= add;
    } else if (cannonPending_ > 0 && oldCount < targetParticles_) {
        emitMode = 1;
        cannonCarry_ += kCannonRate * ts;
        add = std::min({cannonPending_, targetParticles_ - oldCount, uint32_t(cannonCarry_)});
        cannonCarry_ -= add;
        cannonPending_ -= add;
        if (cannonPending_ == 0) cannonCarry_ = 0;
    } else if (oldCount < targetParticles_) {
        emitCarry_ += emitRate_ * ts;
        add = uint32_t(emitCarry_);
        emitCarry_ -= add;
    }
    uint32_t newCount = numParticles = std::min(oldCount + add, targetParticles_);
    bool steady = (oldCount == newCount);
    if (!steady) sortPending_ = true;

    bool doSort = sortPending_ || (framesSinceSort_ >= sortInterval_);
    if (oldCount >= recycleThreshold_) recycleCarry_ += recycleRate(river.sine, newCount) * ts;
    uint32_t maxRecycle = 0;
    if (doSort && oldCount >= recycleThreshold_) {
        uint32_t cap = std::max(42000u, uint32_t(recycleRate(river.sine, newCount) * sortInterval_) + 4096u);
        maxRecycle = std::min(cap, uint32_t(recycleCarry_));
        recycleCarry_ -= maxRecycle;
    }

    bool usePreHist = doSort && steady && preHistValid_
                      && preHistBufIdx_ == bufIdx_
                      && preHistCount_ == newCount
                      && preHistCos_ == river.cosine
                      && preHistSin_ == river.sine;
    bool runHistAll = doSort && !usePreHist && !emitHistValid_;
    bool runEmit = !steady || (doSort && !usePreHist && maxRecycle > 0);
    bool runRecycleFixup = doSort && usePreHist && maxRecycle > 0;
    if (runHistAll && steady) {
        recycleCarry_ += maxRecycle;
        maxRecycle = 0;
        runEmit = false;
    }
    uint32_t nextFramesSinceSort = doSort ? 1u : (framesSinceSort_ + 1u);
    bool runG2PHist = !steady || (nextFramesSinceSort >= sortInterval_);

    SimParams params = {};
    params.particle_count = newCount;
    params.old_count = oldCount;
    params.frame_index = frameIndex_;
    params.max_recycle = maxRecycle;
    params.sim_dt = simDt;
    params.time_scale = ts;
    params.sim_time = simTime;
    params.river = river;
    river.velocity *= 0.72f;
    params.new_ducks = pendingDucks_;
    params.duck_seed = duckSeed_;
    params.mother_bounce = motherBounce_;
    params.particle_mass = (float)kDefaultParticles / (float)initParticles_;
    params.emit_mode = emitMode | ((runEmit && runHistAll) ? 2u : 0u);
    motherBounce_ = std::max(0.0f, motherBounce_ - deltaTime * 2.2f * ts);
    duckSeed_ += pendingDucks_;
    pendingDucks_ = 0;
    id<MTLBuffer> spBuf = simParamsBufs_[frameSlot % kMaxInFlight];
    memcpy(spBuf.contents, &params, sizeof(params));

    {
        size_t bytes = duckBufs_[0].length;
        if (duckSeed_ * sizeof(Duck) > bytes) {
            id<MTLBuffer> old = duckBufs_[duckIdx_];
            size_t nextBytes = bytes;
            while (nextBytes < duckSeed_ * sizeof(Duck)) nextBytes *= 2;
            id<MTLBuffer> nextDucks[2] = {
                [old.device newBufferWithLength:nextBytes options:MTLResourceStorageModePrivate],
                [old.device newBufferWithLength:nextBytes options:MTLResourceStorageModePrivate],
            };
            if (nextDucks[0] && nextDucks[1]) {
                duckBufs_[0] = nextDucks[0];
                duckBufs_[1] = nextDucks[1];
                [blit copyFromBuffer:old sourceOffset:0 toBuffer:duckBufs_[duckIdx_] destinationOffset:0 size:old.length];
            } else {
                uint32_t capDucks = (uint32_t)(bytes / sizeof(Duck));
                uint32_t prevSeed = duckSeed_ - params.new_ducks;
                uint32_t allowed = prevSeed < capDucks ? std::min(params.new_ducks, capDucks - prevSeed) : 0u;
                params.new_ducks = allowed;
                duckSeed_ = prevSeed + allowed;
                memcpy(spBuf.contents, &params, sizeof(params));
            }
        }
        if (needsFullClear_) {
            [blit fillBuffer:brickMassBuf_ range:NSMakeRange(0, brickMassBuf_.length) value:0];
            [blit fillBuffer:brickVelBuf_ range:NSMakeRange(0, brickVelBuf_.length) value:0];
            [blit fillBuffer:brickVelF16Buf_ range:NSMakeRange(0, brickVelF16Buf_.length) value:0];
            [blit fillBuffer:b6CountsBuf_ range:NSMakeRange(0, b6CountsBuf_.length) value:0];
            DispatchIndirectArgs initInd = { 0u, 1u, 1u };
            id<MTLBuffer> initStage = [brickMassBuf_.device newBufferWithBytes:&initInd length:sizeof(initInd) options:MTLResourceStorageModeShared];
            if (initStage) {
                [blit copyFromBuffer:initStage sourceOffset:0 toBuffer:indirectBufs_[0] destinationOffset:0 size:sizeof(initInd)];
                [blit copyFromBuffer:initStage sourceOffset:0 toBuffer:indirectBufs_[1] destinationOffset:0 size:sizeof(initInd)];
            }
            for (int i = 0; i < 3; i++) {
                [blit fillBuffer:visFlagBufs_[i] range:NSMakeRange(0, visFlagBufs_[i].length) value:0];
            }
            countsZeroed_ = true;
            needsFullClear_ = false;
        }
        uint32_t visMidClear = (visReadIdx_ + 1u) % 3u;
        uint32_t visWriteClear = doSort ? ((visReadIdx_ + 2u) % 3u) : visMidClear;
        size_t clearVisLen = visBitsBytes(newCount);
        if (clearVisLen > 0) {
            if (doSort) {
                [blit fillBuffer:visFlagBufs_[visMidClear] range:NSMakeRange(0, clearVisLen) value:0];
            }
            [blit fillBuffer:visFlagBufs_[visWriteClear] range:NSMakeRange(0, clearVisLen) value:0];
        }
        if ((runHistAll || (runG2PHist && !doSort)) && !countsZeroed_) {
            [blit fillBuffer:b6CountsBuf_ range:NSMakeRange(0, b6CountsBuf_.length) value:0];
            countsZeroed_ = true;
        }
        if (runG2PHist) {
            [blit fillBuffer:recycleBinsBuf_ range:NSMakeRange(0, 4) value:0];
        }
        if (runEmit || runRecycleFixup) {
            [blit fillBuffer:recycleBuf_ range:NSMakeRange(0, 4) value:0];
        }
        if (onBeforeCompute) onBeforeCompute(blit, newCount);
        [blit endEncoding];
    }

    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    uint32_t partGroups256 = (newCount + 255u) / 256u;
    uint32_t prevBufIdx = bufIdx_;

    id<MTLBuffer> pBuf = permBuf_ ? permBuf_ : brickVelF16Buf_;
    size_t pOff = permBuf_ ? 0 : permOffset_;

    uint32_t visOldIdx = visReadIdx_;
    uint32_t visMidIdx = doSort ? ((visReadIdx_ + 1u) % 3u) : visReadIdx_;
    uint32_t visWriteIdx = doSort ? ((visReadIdx_ + 2u) % 3u) : ((visReadIdx_ + 1u) % 3u);

    if (doSort) {
        if (runRecycleFixup) {
            [enc setComputePipelineState:recycleFixupPSO_];
            [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
            [enc setBuffer:velCBuf_ offset:0 atIndex:1];
            [enc setBuffer:b6CountsBuf_ offset:0 atIndex:2];
            [enc setBuffer:spBuf offset:0 atIndex:3];
            [enc setBuffer:visFlagBufs_[visOldIdx] offset:0 atIndex:4];
            [enc setBuffer:recycleBuf_ offset:0 atIndex:5];
            [enc setBuffer:activeBinsBuf_ offset:0 atIndex:6];
            [enc setBuffer:recycleBinsBuf_ offset:0 atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:recycleBinsBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (runEmit) {
            [enc setComputePipelineState:emitPSO_];
            [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
            [enc setBuffer:velCBuf_ offset:0 atIndex:1];
            [enc setBuffer:b6CountsBuf_ offset:0 atIndex:2];
            [enc setBuffer:spBuf offset:0 atIndex:3];
            [enc setBuffer:visFlagBufs_[visOldIdx] offset:0 atIndex:4];
            [enc setBuffer:recycleBuf_ offset:0 atIndex:5];
            uint32_t count = steady ? (oldCount + 1) / 2 :
                             params.max_recycle ? newCount : newCount - oldCount;
            [enc dispatchThreadgroups:MTLSizeMake((count + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (runHistAll) {
            [enc setComputePipelineState:histogramAllPSO_];
            [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
            [enc setBuffer:b6CountsBuf_ offset:0 atIndex:1];
            [enc setBuffer:spBuf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(partGroups256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:scanBlocksPSO_];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
        [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
        [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
        [enc setBuffer:spBuf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:finalizeBinsPSO_];
        [enc setBuffer:b6CountsBuf_ offset:0 atIndex:0];
        [enc setBuffer:b6OffsetsBuf_ offset:0 atIndex:1];
        [enc setBuffer:b6GroupMetaBuf_ offset:0 atIndex:2];
        [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:3];
        [enc setBuffer:activeBinsBuf_ offset:0 atIndex:4];
        [enc setBuffer:b6IndirectBuf_ offset:0 atIndex:5];
        [enc setBuffer:spBuf offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NUM_B6_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t dstIdx = bufIdx_ ^ 1u;
        [enc setComputePipelineState:scatterPSO_];
        [enc setBuffer:posBufs_[prevBufIdx] offset:0 atIndex:0];
        [enc setBuffer:posBufs_[dstIdx] offset:0 atIndex:1];
        [enc setBuffer:pBuf offset:pOff atIndex:2];
        [enc setBuffer:visFlagBufs_[visOldIdx] offset:0 atIndex:3];
        [enc setBuffer:visFlagBufs_[visMidIdx] offset:0 atIndex:4];
        [enc setBuffer:b6WriteCursorBuf_ offset:0 atIndex:5];
        [enc setBuffer:spBuf offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((newCount + 511u) / 512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        bufIdx_ = dstIdx;
        sortPending_ = false;
        framesSinceSort_ = 0;
        countsZeroed_ = true;
    }
    framesSinceSort_++;
    preHistValid_ = false;
    emitHistValid_ = false;

    uint32_t prevDuckIdx = duckIdx_;
    duckIdx_ ^= 1u;
    [enc setComputePipelineState:prepareDucksPSO_];
    [enc setBuffer:duckBufs_[prevDuckIdx] offset:0 atIndex:0];
    [enc setBuffer:duckArgs_ offset:0 atIndex:1];
    [enc setBuffer:spBuf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    for (int sub = 0; sub < 2; sub++) {
        id<MTLBuffer> prevInd = indirectBufs_[sub ^ 1];
        id<MTLBuffer> currInd = indirectBufs_[sub];
        bool isFreshSorted = doSort && (sub == 0);
        bool isLast = (sub == 1);

        [enc setComputePipelineState:clearBrickMapPSO_];
        [enc setBuffer:brickMassBuf_ offset:0 atIndex:0];
        [enc setBuffer:currInd offset:0 atIndex:1];
        [enc setBuffer:brickVelF16Buf_ offset:0 atIndex:2];
        [enc setBuffer:prevInd offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:(isFreshSorted ? allocBricksSub0PSO_ : allocBricksSub1PSO_)];
        [enc setBuffer:activeBinsBuf_ offset:0 atIndex:0];
        [enc setBuffer:brickMassBuf_ offset:0 atIndex:1];
        [enc setBuffer:brickVelF16Buf_ offset:0 atIndex:2];
        [enc setBuffer:currInd offset:0 atIndex:3];
        if (isFreshSorted) {
            [enc setBuffer:b6IndirectBuf_ offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setBuffer:binOriginsBuf_ offset:0 atIndex:4];
            [enc setBuffer:binBoundsBuf_ offset:0 atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc setComputePipelineState:(isFreshSorted ? p2g1Sub0PSO_ : p2g1Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:activeBinsBuf_ offset:0 atIndex:1];
        [enc setBuffer:groupPermBuf_ offset:0 atIndex:2];
        [enc setBuffer:brickMassBuf_ offset:0 atIndex:3];
        if (!isFreshSorted) {
            [enc setBuffer:binBoundsBuf_ offset:0 atIndex:4];
            [enc setBuffer:binOriginsBuf_ offset:0 atIndex:5];
        }
        [enc setBuffer:spBuf offset:0 atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(P2G1_WG, 1, 1)];

        [enc setComputePipelineState:(isFreshSorted ? p2g2Sub0PSO_ : p2g2Sub1PSO_)];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velCBuf_ offset:0 atIndex:1];
        [enc setBuffer:activeBinsBuf_ offset:0 atIndex:2];
        [enc setBuffer:groupPermBuf_ offset:0 atIndex:3];
        [enc setBuffer:brickMassBuf_ offset:0 atIndex:4];
        [enc setBuffer:brickVelBuf_ offset:0 atIndex:5];
        [enc setBuffer:spBuf offset:0 atIndex:6];
        if (isFreshSorted) {
            [enc setBuffer:pBuf offset:pOff atIndex:7];
        } else {
            [enc setBuffer:binBoundsBuf_ offset:0 atIndex:7];
            [enc setBuffer:binOriginsBuf_ offset:0 atIndex:8];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(isFreshSorted ? P2G2_SUB0_WG : P2G2_SUB1_WG, 1, 1)];

        [enc setComputePipelineState:updateGridPSO_];
        [enc setBuffer:brickMassBuf_ offset:0 atIndex:0];
        [enc setBuffer:brickVelBuf_ offset:0 atIndex:1];
        [enc setBuffer:brickVelF16Buf_ offset:0 atIndex:2];
        [enc setBuffer:spBuf offset:0 atIndex:3];
        [enc setBuffer:duckBufs_[prevDuckIdx] offset:0 atIndex:4];
        [enc setBuffer:duckArgs_ offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:currInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        bool doHist = isLast && runG2PHist;
        [enc setComputePipelineState:(isFreshSorted ? g2pSub0PSO_ : (doHist ? g2pSub1HistPSO_ : g2pSub1PSO_))];
        [enc setBuffer:posBufs_[bufIdx_] offset:0 atIndex:0];
        [enc setBuffer:velCBuf_ offset:0 atIndex:1];
        [enc setBuffer:activeBinsBuf_ offset:0 atIndex:2];
        [enc setBuffer:binBoundsBuf_ offset:0 atIndex:3];
        [enc setBuffer:brickVelF16Buf_ offset:0 atIndex:4];
        [enc setBuffer:spBuf offset:0 atIndex:5];
        [enc setBuffer:duckBufs_[prevDuckIdx] offset:0 atIndex:6];
        [enc setBuffer:duckArgs_ offset:0 atIndex:8];
        [enc setBuffer:binOriginsBuf_ offset:0 atIndex:9];
        if (doHist) {
            [enc setBuffer:b6CountsBuf_ offset:0 atIndex:7];
            [enc setBuffer:recycleBinsBuf_ offset:0 atIndex:10];
            countsZeroed_ = false;
            preHistValid_ = true;
            emitHistValid_ = true;
            preHistBufIdx_ = bufIdx_;
            preHistCount_ = newCount;
            preHistCos_ = params.river.cosine;
            preHistSin_ = params.river.sine;
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b6IndirectBuf_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:updateDucksPSO_];
    [enc setBuffer:duckBufs_[prevDuckIdx] offset:0 atIndex:0];
    [enc setBuffer:duckBufs_[duckIdx_] offset:0 atIndex:1];
    [enc setBuffer:spBuf offset:0 atIndex:2];
    [enc setBuffer:duckArgs_ offset:0 atIndex:3];
    [enc setBuffer:brickVelF16Buf_ offset:0 atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:duckArgs_ indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (onAfterCompute) {
        onAfterCompute(enc, posBufs_[bufIdx_], visFlagBufs_[visMidIdx], visFlagBufs_[visWriteIdx], newCount);
        visReadIdx_ = visWriteIdx;
    } else if (doSort) {
        visReadIdx_ = visMidIdx;
    }
    [enc endEncoding];
}
