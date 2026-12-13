#pragma once
#import <Metal/Metal.h>
#include "shared_types.h"
#include <functional>

class MLSMPMSimulator {
public:
    MLSMPMSimulator(id<MTLDevice> device, id<MTLLibrary> library);

    void reset(uint32_t targetParticles = DEFAULT_PARTICLES);
    void triggerRogueWave();

    void step(id<MTLCommandBuffer> cmdBuf,
              float deltaTime,
              const std::function<void(id<MTLBlitCommandEncoder>, uint32_t)>& onBeforeCompute,
              const std::function<void(id<MTLComputeCommandEncoder>, id<MTLBuffer>, uint32_t)>& onAfterCompute);

    id<MTLBuffer> activePosBuffer() const { return posBufs_[bufIdx_]; }
    id<MTLBuffer> boatBuffer() const { return boatBuf_; }
    BoatState readBoatState() const;
    float currentPaddleZ() const;

    // Live tunable parameters
    uint32_t numParticles = 0;
    uint32_t targetParticles = DEFAULT_PARTICLES;
    float timeScale = 1.0f;
    float flowSpeed = 1.35f;
    float waveAmp = 0.85f;
    float waveFreq = 1.85f;
    float throttleCmd = 1.15f;
    float steerCmd = 0.0f;
    float rogueWave = 0.0f;
    float simTime = 0.0f;
    bool boatEnabled = true;

private:
    // Split 40B SoA particle buffers (ping-pong [0]/[1], Private GPU storage)
    id<MTLBuffer> posBufs_[2];
    id<MTLBuffer> velBufs_[2];
    id<MTLBuffer> c03Bufs_[2];
    id<MTLBuffer> c47Bufs_[2];

    // Grid & sparse active blocks (Private GPU storage)
    id<MTLBuffer> cellBuf_;
    id<MTLBuffer> dirtyBuf_;
    id<MTLBuffer> activeBlocksBuf_;
    id<MTLBuffer> indirectBufs_[2]; // ping-pong DispatchIndirectArgs

    // B6 counting sort buffers (Private GPU storage)
    id<MTLBuffer> b6CountsBuf_;
    id<MTLBuffer> b6OffsetsBuf_;
    id<MTLBuffer> b6GroupMetaBuf_;
    id<MTLBuffer> b6BinRangesBuf_;
    id<MTLBuffer> b6WriteCursorBuf_;
    id<MTLBuffer> activeB6Buf_;
    id<MTLBuffer> b6IndirectBuf_;

    // Shared small buffers (uniforms + 6-DOF boat state)
    id<MTLBuffer> simParamsBuf_;
    id<MTLBuffer> boatBuf_;

    // Compute pipelines
    id<MTLComputePipelineState> emitParticlesPSO_;
    id<MTLComputePipelineState> emitHistPSO_;
    id<MTLComputePipelineState> histPSO_;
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
    id<MTLComputePipelineState> updateBoatPSO_;

    uint32_t bufIdx_ = 0;
    uint32_t frameIndex_ = 0;
    uint32_t framesSinceSort_ = 0;
    uint32_t sortInterval_ = 1;
    bool needsFullClear_ = true;
    bool sortPending_ = true;
};
