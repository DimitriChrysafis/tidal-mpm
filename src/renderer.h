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
                  const EnvironmentAssets& env);

    void resize(uint32_t width, uint32_t height);

    void prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles, uint32_t frameSlot,
                     uint32_t frameIndex, bool markAll);
    void encodeCull(id<MTLCommandBuffer> cmdBuf, id<MTLBuffer> posBuf, id<MTLBuffer> visFlagBuf,
                    uint32_t numParticles, uint32_t frameSlot);

    void encodeRender(id<MTLCommandBuffer> cmdBuf,
                      MTLRenderPassDescriptor* viewPassDesc,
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

    // Triple-buffered uniform & cull param rings (zero CPU-GPU race at 120Hz)
    id<MTLBuffer> uniformBufs_[kMaxInFlight];
    id<MTLBuffer> cullParamsBufs_[kMaxInFlight];
    id<MTLBuffer> coverBuf_;
    id<MTLBuffer> coarseBuf_;
    id<MTLBuffer> visibleBuf_;
    id<MTLBuffer> drawArgsBuf_;
    // HDRI backdrop & baked 1024x1024x6 reflection cubemap
    EnvironmentAssets env_;
    id<MTLTexture> alpsEnvCube_ = nil;

    // Compute pipelines
    id<MTLComputePipelineState> markPSO_;
    id<MTLComputePipelineState> buildCoarsePSO_;
    id<MTLComputePipelineState> preparePSO_;
    id<MTLComputePipelineState> smoothH2PSO_;
    id<MTLComputePipelineState> smoothV2PSO_;
    id<MTLComputePipelineState> smoothFineFusedPSO_;
    id<MTLComputePipelineState> thickBlurHPSO_;
    id<MTLComputePipelineState> thickBlurVPSO_;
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
    id<MTLRenderPipelineState> spherePSO_;
    id<MTLRenderPipelineState> fluidDepthPSO_;
    id<MTLRenderPipelineState> fluidThickPSO_;
    id<MTLRenderPipelineState> ssfrCompPSO_;
    id<MTLRenderPipelineState> tonemapPSO_;

    // Depth stencil states
    id<MTLDepthStencilState> depthAlwaysWrite_;
    id<MTLDepthStencilState> depthLessWrite_;
    id<MTLDepthStencilState> depthDisabled_;

    // Offscreen targets (Linear HDR RGBA16Float + Memoryless Depth on Apple9)
    id<MTLTexture> bgColorTex_ = nil;
    id<MTLTexture> hdrColorTex_ = nil;
    id<MTLTexture> bgDepthTex_ = nil;
    id<MTLTexture> fluidDepthA_ = nil;
    id<MTLTexture> fluidDepthB_ = nil;
    id<MTLTexture> fluidZTex_ = nil;
    id<MTLTexture> thickTex_ = nil;
    id<MTLTexture> thickTexB_ = nil;
    id<MTLTexture> bloomDown_[3] = { nil, nil, nil };
    id<MTLTexture> bloomUp_[2]   = { nil, nil };
};
