#pragma once
#import <Metal/Metal.h>
#include "shared_types.h"
#include <functional>

class MLSMPMSimulator {
public:
    static constexpr uint32_t kMaxInFlight = 3;

    MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library, id<MTLTexture> bunnySdfTex);

    void resetTsunami(uint32_t targetParticles = DEFAULT_PARTICLES);
    void spawnWave(uint32_t waveCount = WAVE_SPAWN_PARTICLES);

    void step(id<MTLCommandBuffer> cmdBuf,
              float deltaTime,
              uint32_t frameSlot,
              const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute);

    id<MTLBuffer> activePosBuffer() const { return posBufs_[bufIdx_]; }
    id<MTLBuffer> activeVisFlagBuffer() const { return visFlagBufs_[bufIdx_]; }
    id<MTLBuffer> bunnyBuffer() const { return bunnyBuf_; }
    uint32_t frameIndex() const { return frameIndex_; }
    bool consumeMarkAllFlag() {
        bool v = markAllPending_ || frameIndex_ <= 2u;
        markAllPending_ = false;
        return v;
    }
    BunnyState readBunnyState() const;

    uint32_t numParticles = 0;
    uint32_t targetParticles = DEFAULT_PARTICLES;
    float timeScale = 1.0f;
    float bunnyDensity = 0.72f;
    float waveSurge = 1.0f;
    float simTime = 0.0f;

private:
    void placeBunnyForTsunami();

    id<MTLTexture> bunnySdfTex_;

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
    id<MTLBuffer> bunnyBuf_;
    id<MTLBuffer> bunnyStageBuf_;

    id<MTLComputePipelineState> emitHistPSO_;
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
    id<MTLComputePipelineState> updateBunnyPSO_;

    uint32_t bufIdx_ = 0;
    uint32_t frameIndex_ = 0;
    bool needsFullClear_ = true;
    bool histValid_ = false;
    bool markAllPending_ = true;
    bool bunnyResetPending_ = true;
    uint32_t pendingSpawnMode_ = 0;
    uint32_t waveSeed_ = 0;
};
