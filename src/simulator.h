#pragma once
#import <Metal/Metal.h>
#include "shared_types.h"
#include <functional>

class MLSMPMSimulator {
public:
    MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library, id<MTLTexture> bunnySdfTex);

    void resetPool(uint32_t targetParticles = DEFAULT_PARTICLES);
    void dropBunny(float heightY = 82.0f, float xOffset = 0.0f, float zOffset = 0.0f, bool randomTilt = true);

    void step(id<MTLCommandBuffer> cmdBuf,
              float deltaTime,
              const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute,
              const std::function<void(id<MTLComputeCommandEncoder>, id<MTLBuffer>, uint32_t)>& onAfterCompute);

    id<MTLBuffer> activePosBuffer() const { return posBufs_[bufIdx_]; }
    id<MTLBuffer> bunnyBuffer() const { return bunnyBuf_; }
    BunnyState readBunnyState() const;

    uint32_t numParticles = 0;
    uint32_t targetParticles = DEFAULT_PARTICLES;
    float timeScale = 1.0f;
    float bunnyDensity = 0.72f;
    float dropHeight = 82.0f;
    float simTime = 0.0f;
    bool bunnyEnabled = true;

private:
    id<MTLTexture> bunnySdfTex_;

    id<MTLBuffer> posBufs_[2];
    id<MTLBuffer> velBufs_[2];
    id<MTLBuffer> c03Bufs_[2];
    id<MTLBuffer> c47Bufs_[2];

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

    id<MTLBuffer> simParamsBuf_;
    id<MTLBuffer> bunnyBuf_;

    id<MTLComputePipelineState> emitParticlesPSO_;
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
    uint32_t framesSinceSort_ = 0;
    uint32_t sortInterval_ = 1;
    uint32_t dropCounter_ = 0;
    bool needsFullClear_ = true;
    bool sortPending_ = true;
};
