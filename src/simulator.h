#pragma once
#import <Metal/Metal.h>
#include "river_scene.h"
#include <functional>

class MLSMPMSimulator {
public:
    static constexpr uint32_t kMaxInFlight = 3;
    static constexpr uint32_t kDefaultParticles = 2000000u;
    static constexpr uint32_t kHardMaxParticles = 16000000u;

    MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library, uint32_t initialParticles = kDefaultParticles);
    void resetRiver();
    void spawnDucks(uint32_t count, bool bounce = false);
    uint32_t addParticles(uint32_t delta = 1000000u);
    bool ensureCapacity(uint32_t needed);
    uint32_t capacity() const { return capacity_; }
    uint32_t targetParticles() const { return targetParticles_; }
    uint32_t maxParticles() const { return maxParticles_; }
    float densityInvCbrt() const;
    float recommendedRadius() const;
    float thickScale() const;
    id<MTLBuffer> ducks() const { return duckBufs_[duckIdx_]; }
    id<MTLBuffer> duckArgs() const { return duckArgs_; }
    RiverScene river = makeRiver();

    void step(id<MTLCommandBuffer> cmdBuf,
              float deltaTime,
              uint32_t frameSlot,
              const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute,
              const std::function<void(id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t)>& onAfterCompute = nullptr);

    id<MTLBuffer> activePosBuffer() const { return posBufs_[bufIdx_]; }
    id<MTLBuffer> activeVisFlagBuffer() const { return visFlagBufs_[visReadIdx_]; }
    id<MTLBuffer> nextVisFlagBuffer() const { return visFlagBufs_[(visReadIdx_ + 1u) % 3u]; }
    void advanceVisFlag() { visReadIdx_ = (visReadIdx_ + 1u) % 3u; }
    id<MTLBuffer> activeBinsBuffer() const { return activeBinsBuf_; }
    id<MTLBuffer> binBoundsBuffer() const { return binBoundsBuf_; }
    id<MTLBuffer> b6IndirectBuffer() const { return b6IndirectBuf_; }
    uint32_t activeBinsCap() const { return activeBinsCap_; }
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
    id<MTLDevice> device_;
    uint32_t maxParticles_ = kDefaultParticles;
    uint32_t initParticles_ = kDefaultParticles;
    uint32_t capacity_ = kDefaultParticles;
    uint32_t activeBinsCap_ = 0;
    uint32_t pendingGrowCap_ = 0;
    uint32_t targetParticles_ = kDefaultParticles;
    uint32_t cannonPending_ = 0;
    float cannonCarry_ = 0.0f;
    uint32_t recycleThreshold_ = 900000u;
    float initialBurst_ = 92000.0f;
    float emitRate_ = 12000.0f;
    static constexpr float kCannonRate = 50000.0f;

    id<MTLBuffer> posBufs_[2];
    id<MTLBuffer> velCBuf_;
    id<MTLBuffer> permBuf_;
    size_t permOffset_ = 0;
    id<MTLBuffer> visFlagBufs_[3];

    id<MTLBuffer> brickMassBuf_;
    id<MTLBuffer> brickVelBuf_;
    id<MTLBuffer> brickVelF16Buf_;
    id<MTLBuffer> indirectBufs_[2];

    id<MTLBuffer> b6CountsBuf_;
    id<MTLBuffer> b6OffsetsBuf_;
    id<MTLBuffer> b6GroupMetaBuf_;
    id<MTLBuffer> b6WriteCursorBuf_;
    id<MTLBuffer> activeBinsBuf_;
    id<MTLBuffer> binOriginsBuf_;
    id<MTLBuffer> binBoundsBuf_;
    id<MTLBuffer> recycleBinsBuf_;
    id<MTLBuffer> groupPermBuf_;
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
    id<MTLComputePipelineState> recycleFixupPSO_;
    id<MTLComputePipelineState> histogramAllPSO_;
    id<MTLComputePipelineState> scanBlocksPSO_;
    id<MTLComputePipelineState> finalizeBinsPSO_;
    id<MTLComputePipelineState> scatterPSO_;
    id<MTLComputePipelineState> clearBrickMapPSO_;
    id<MTLComputePipelineState> allocBricksSub0PSO_;
    id<MTLComputePipelineState> allocBricksSub1PSO_;
    id<MTLComputePipelineState> p2g1Sub0PSO_;
    id<MTLComputePipelineState> p2g1Sub1PSO_;
    id<MTLComputePipelineState> p2g2Sub0PSO_;
    id<MTLComputePipelineState> p2g2Sub1PSO_;
    id<MTLComputePipelineState> updateGridPSO_;
    id<MTLComputePipelineState> g2pSub0PSO_;
    id<MTLComputePipelineState> g2pSub1PSO_;
    id<MTLComputePipelineState> g2pSub1HistPSO_;

    uint32_t bufIdx_ = 0;
    uint32_t visReadIdx_ = 0;
    uint32_t duckIdx_ = 0;
    uint32_t frameIndex_ = 0;
    uint32_t framesSinceSort_ = 0;
    uint32_t sortInterval_ = 2;
    float emitCarry_ = 0, recycleCarry_ = 0;
    bool needsFullClear_ = true;
    bool markAllPending_ = true;
    bool sortPending_ = true;
    bool countsZeroed_ = false;
    bool preHistValid_ = false;
    bool emitHistValid_ = false;
    uint32_t preHistBufIdx_ = 0;
    uint32_t preHistCount_ = 0;
    float preHistCos_ = 0, preHistSin_ = 0;
};
