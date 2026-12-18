#pragma once
#import <Metal/Metal.h>
#include "river_scene.h"
#include <functional>

class MLSMPMSimulator {
public:
    static constexpr uint32_t kMaxInFlight = 3;

    MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library);
    void resetRiver();
    void spawnDucks(uint32_t count, bool bounce = false);
    id<MTLBuffer> ducks() const { return duckBufs_[bufIdx_]; }
    id<MTLBuffer> duckArgs() const { return duckArgs_; }
    RiverScene river = makeRiver();

    void step(id<MTLCommandBuffer> cmdBuf,
              float deltaTime,
              uint32_t frameSlot,
              const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute);

    id<MTLBuffer> activePosBuffer() const { return posBufs_[bufIdx_]; }
    id<MTLBuffer> activeVisFlagBuffer() const { return visFlagBufs_[bufIdx_]; }
    uint32_t frameIndex() const { return frameIndex_; }
    bool consumeMarkAllFlag() {
        bool v = markAllPending_ || frameIndex_ <= 2u;
        markAllPending_ = false;
        return v;
    }

    uint32_t numParticles = 0;
    float timeScale = 1.0f;
    float simTime = 0.0f;

private:
    id<MTLBuffer> posBufs_[2];
    id<MTLBuffer> velBufs_[2];
    id<MTLBuffer> c03Bufs_[2];
    id<MTLBuffer> c47Bufs_[2];
    id<MTLBuffer> permBuf_;
    id<MTLBuffer> visFlagBufs_[2];

    id<MTLBuffer> cellBuf_;
    id<MTLBuffer> dirtyBuf_;
    id<MTLBuffer> activeBlocksBuf_;
    id<MTLBuffer> indirectBufs_[2];

    id<MTLBuffer> b6CountsBuf_;
    id<MTLBuffer> b6OffsetsBuf_;
    id<MTLBuffer> b6GroupMetaBuf_;
    id<MTLBuffer> b6BinRangesBuf_;
    id<MTLBuffer> b6WriteCursorBuf_;
    id<MTLBuffer> activeB6Buf_;
    id<MTLBuffer> b6IndirectBuf_;

    id<MTLBuffer> simParamsBufs_[kMaxInFlight];

    id<MTLBuffer> duckBufs_[2];
    id<MTLBuffer> duckArgs_;
    id<MTLComputePipelineState> prepareDucksPSO_;
    id<MTLComputePipelineState> updateDucksPSO_;
    uint32_t duckSeed_ = 13, pendingDucks_ = 0;
    float motherBounce_ = 0;

    id<MTLBuffer> recycleBuf_;
    id<MTLComputePipelineState> emitPSO_;
    id<MTLComputePipelineState> scanBlocksPSO_;
    id<MTLComputePipelineState> scanGroupsPSO_;
    id<MTLComputePipelineState> finalizeBinsPSO_;
    id<MTLComputePipelineState> scatterPSO_;
    id<MTLComputePipelineState> clearGridPSO_;
    id<MTLComputePipelineState> p2g1Sub0PSO_;
    id<MTLComputePipelineState> p2g1Sub1PSO_;
    id<MTLComputePipelineState> p2g2Sub0PSO_;
    id<MTLComputePipelineState> p2g2Sub1PSO_;
    id<MTLComputePipelineState> updateGridPSO_;
    id<MTLComputePipelineState> g2pSub0PSO_;
    id<MTLComputePipelineState> g2pSub1PSO_;

    uint32_t bufIdx_ = 0;
    uint32_t frameIndex_ = 0;
    float emitCarry_ = 0, recycleCarry_ = 0;
    bool needsFullClear_ = true;
    bool markAllPending_ = true;
};
