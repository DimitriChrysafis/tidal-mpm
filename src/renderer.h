#pragma once
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#include "shared_types.h"
#include "env_map.h"
#include <vector>

class FluidRenderer {
public:
    static constexpr uint32_t kMaxInFlight = 3;

    FluidRenderer(id<MTLDevice> device, id<MTLLibrary> library, MTLPixelFormat colorFormat,
                  const EnvironmentAssets& env, uint32_t initialCapacity = 2000000u);

    void resize(uint32_t width, uint32_t height);
    void ensureCapacity(uint32_t needed);
    uint32_t capacity() const { return visibleCap_; }
    void setRenderScale(float scale);
    float renderScale() const { return renderScale_; }
    static void scaledExtent(uint32_t dw, uint32_t dh, float scale, uint32_t& outW, uint32_t& outH);

    void prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles, uint32_t frameSlot,
                     uint32_t frameIndex, bool markAll, const RiverScene& river);
    void appendCull(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> posBuf, id<MTLBuffer> visReadBuf,
                    id<MTLBuffer> visWriteBuf, id<MTLBuffer> activeBinsBuf, id<MTLBuffer> binBoundsBuf,
                    id<MTLBuffer> b6IndBuf, uint32_t activeBinsCap, uint32_t numParticles, uint32_t frameSlot);
    void encodeCull(id<MTLCommandBuffer> cmdBuf, id<MTLBuffer> posBuf, id<MTLBuffer> visReadBuf,
                    id<MTLBuffer> visWriteBuf, id<MTLBuffer> activeBinsBuf, id<MTLBuffer> binBoundsBuf,
                    id<MTLBuffer> b6IndBuf, uint32_t activeBinsCap, uint32_t numParticles, uint32_t frameSlot);

    void encodeRender(id<MTLCommandBuffer> cmdBuf,
                      id<MTLTexture> drawableTex,
                      const RiverScene& river,
                      id<MTLBuffer> ducks, id<MTLBuffer> duckArgs,
                      uint32_t numParticles,
                      bool fluidMode,
                      uint32_t frameSlot);

    void updateUniforms(const RenderUniforms& u, uint32_t frameSlot);

private:
    void allocateTargets(uint32_t w, uint32_t h);
    void bakeEnvCubemap(id<MTLLibrary> library);

    id<MTLDevice> device_;
    MTLPixelFormat colorFormat_;
    uint32_t texW_ = 0;
    uint32_t texH_ = 0;
    uint32_t visibleCap_ = 0;
    float renderScale_ = 1.0f;

    // Triple-buffered uniform & cull param rings (zero CPU-GPU race at 120Hz)
    id<MTLBuffer> uniformBufs_[kMaxInFlight];
    id<MTLBuffer> cullParamsBufs_[kMaxInFlight];
    id<MTLBuffer> hiZBuf_ = nil;
    id<MTLBuffer> staticCoverBuf_ = nil;
    size_t hiZCapWords_ = 0;
    size_t staticCoverCapWords_ = 0;
    uint32_t hiZPadW_ = 0;
    uint32_t hiZPadH_ = 0;
    uint32_t hiZCoarseW_ = 0;
    uint32_t hiZCoarseH_ = 0;
    uint32_t hiZSuperW_ = 0;
    uint32_t hiZSuperH_ = 0;
    uint32_t hiZMegaW_ = 0;
    uint32_t hiZMegaH_ = 0;
    uint32_t hiZFmin2W_ = 0;
    uint32_t hiZFmin2H_ = 0;
    uint32_t hiZOffCoarse_ = 0;
    uint32_t hiZOffSuper_ = 0;
    uint32_t hiZOffMega_ = 0;
    uint32_t hiZOffFmin2_ = 0;
    id<MTLBuffer> visibleBuf_;
    id<MTLBuffer> drawArgsBuf_;
    id<MTLBuffer> thickDrawArgsBuf_;
    id<MTLBuffer> survivingBuf_ = nil;
    id<MTLBuffer> cullIndBuf_ = nil;
    uint32_t maxSubchunks_ = 0;
    bool drawArgsInit_ = false;
    uint32_t hiZGen_ = 0;
    bool hiZNeedsClear_ = true;
    bool staticCoverReady_ = false;
    simd_float4x4 staticCoverView_{}, staticCoverProj_{};
    RiverScene staticCoverRiver_{};
    // HDRI backdrop & baked 1024x1024x6 reflection cubemap
    EnvironmentAssets env_;
    id<MTLTexture> alpsEnvCube_ = nil;
    id<MTLTexture> foamLut_ = nil;

    // Compute pipelines
    id<MTLComputePipelineState> markPSO_;
    id<MTLComputePipelineState> bakeStaticCoverPSO_;
    id<MTLComputePipelineState> buildCoarsePSO_;
    id<MTLComputePipelineState> cullBinsPSO_;
    id<MTLComputePipelineState> finalizeSurvArgsPSO_;
    id<MTLComputePipelineState> preparePSO_;
    id<MTLComputePipelineState> finalizeThickArgsPSO_;
    id<MTLComputePipelineState> smoothH2PSO_;
    id<MTLComputePipelineState> smoothV2PSO_;
    id<MTLComputePipelineState> smoothFineFusedPSO_;
    id<MTLComputePipelineState> bloomDown0PSO_;
    id<MTLComputePipelineState> bloomDownPSO_;
    id<MTLComputePipelineState> bloomUpPSO_;

    // Render pipelines
    id<MTLRenderPipelineState> scenePSO_;
    id<MTLRenderPipelineState> copyScenePSO_;
    id<MTLTexture> staticColor_, staticDepth_;
    simd_float4x4 cachedView_{}, cachedProj_{};
    RiverScene cachedRiver_{};
    id<MTLRenderPipelineState> riverPSO_;
    id<MTLRenderPipelineState> duckPSO_;
    id<MTLRenderPipelineState> copySceneBgPSO_;
    id<MTLRenderPipelineState> duckRestoreBgPSO_;
    id<MTLRenderPipelineState> seedDepthTbdrPSO_;
    id<MTLRenderPipelineState> duckBgPSO_;
    id<MTLRenderPipelineState> duckThickRestorePSO_;
    id<MTLBuffer> prevDuckBuf_ = nil;
    id<MTLBuffer> prevDuckArgs_ = nil;
    bool bgCacheValid_ = false;
    bool thickCacheValid_ = false;
    id<MTLRenderPipelineState> spherePSO_;
    id<MTLRenderPipelineState> fluidDepthMergedPSO_;
    id<MTLRenderPipelineState> thickDepthDownsamplePSO_;
    id<MTLRenderPipelineState> fluidThickPSO_;
    id<MTLRenderPipelineState> ssfrCompPSO_;
    id<MTLRenderPipelineState> tonemapPSO_;

    // Depth stencil states
    id<MTLDepthStencilState> depthAlwaysWrite_;
    id<MTLDepthStencilState> depthLessWrite_;
    id<MTLDepthStencilState> depthLessEqualNoWrite_;
    id<MTLDepthStencilState> depthDisabled_;

    // Offscreen targets (Linear HDR RGBA16Float + Memoryless Depth on Apple9)
    id<MTLTexture> bgColorTex_ = nil;
    id<MTLTexture> hdrColorTex_ = nil;
    id<MTLTexture> bgDepthR32_ = nil;
    id<MTLTexture> fluidDepthA_ = nil;
    id<MTLTexture> fluidDepthB_ = nil;
    id<MTLTexture> fluidZTex_ = nil;
    id<MTLTexture> thickBgDepthTex_ = nil;
    id<MTLTexture> thickTex_ = nil;
    id<MTLTexture> bloomDown_[3] = { nil, nil, nil };
    id<MTLTexture> bloomUp_[2]   = { nil, nil };

    MTLRenderPassDescriptor* staticPassDesc_ = nil;
    MTLRenderPassDescriptor* singleHdrPassDesc_ = nil;
    MTLRenderPassDescriptor* bgPassDesc_ = nil;
    MTLRenderPassDescriptor* fluidThickPassDesc_ = nil;
    MTLRenderPassDescriptor* ssfrCompPassDesc_ = nil;
    MTLRenderPassDescriptor* tonemapPassDesc_ = nil;
};
