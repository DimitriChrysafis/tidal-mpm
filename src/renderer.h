#pragma once
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#include "shared_types.h"
#include <vector>

class FluidRenderer {
public:
    FluidRenderer(id<MTLDevice> device, id<MTLLibrary> library, MTLPixelFormat colorFormat,
                  const std::vector<MeshVertex>& bunnyVerts);

    void resize(uint32_t width, uint32_t height);

    void prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles);
    void appendCull(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> posBuf, uint32_t numParticles);

    void encodeRender(id<MTLCommandBuffer> cmdBuf,
                      MTLRenderPassDescriptor* viewPassDesc,
                      id<MTLTexture> drawableTex,
                      id<MTLBuffer> bunnyBuffer,
                      uint32_t numParticles,
                      bool fluidMode,
                      bool drawBunny);

    void updateUniforms(const RenderUniforms& u);

private:
    void allocateTargets(uint32_t w, uint32_t h);

    id<MTLDevice> device_;
    MTLPixelFormat colorFormat_;
    uint32_t texW_ = 0;
    uint32_t texH_ = 0;

    // Buffers
    id<MTLBuffer> uniformBuf_;
    id<MTLBuffer> cullParamsBuf_;
    id<MTLBuffer> coverBuf_;
    id<MTLBuffer> coarseBuf_;
    id<MTLBuffer> visibleBuf_;
    id<MTLBuffer> drawArgsBuf_;
    id<MTLBuffer> bunnyVertBuf_;
    uint32_t bunnyVertCount_ = 0;

    // Compute pipelines
    id<MTLComputePipelineState> markPSO_;
    id<MTLComputePipelineState> buildCoarsePSO_;
    id<MTLComputePipelineState> preparePSO_;
    id<MTLComputePipelineState> smoothH2PSO_;
    id<MTLComputePipelineState> smoothV2PSO_;
    id<MTLComputePipelineState> smoothH1PSO_;
    id<MTLComputePipelineState> smoothV1PSO_;
    id<MTLComputePipelineState> thickBlurHPSO_;
    id<MTLComputePipelineState> thickBlurVPSO_;

    // Render pipelines
    id<MTLRenderPipelineState> scenePSO_;
    id<MTLRenderPipelineState> bunnyPSO_;
    id<MTLRenderPipelineState> spherePSO_;
    id<MTLRenderPipelineState> fluidDepthPSO_;
    id<MTLRenderPipelineState> fluidThickPSO_;
    id<MTLRenderPipelineState> ssfrCompPSO_;

    // Depth stencil states
    id<MTLDepthStencilState> depthAlwaysWrite_;
    id<MTLDepthStencilState> depthLessWrite_;
    id<MTLDepthStencilState> depthDisabled_;

    // Offscreen targets (Private storage on Apple9)
    id<MTLTexture> bgColorTex_ = nil;
    id<MTLTexture> bgDepthTex_ = nil;
    id<MTLTexture> fluidDepthA_ = nil;
    id<MTLTexture> fluidDepthB_ = nil;
    id<MTLTexture> fluidZTex_ = nil;
    id<MTLTexture> thickTex_ = nil;
    id<MTLTexture> thickTexB_ = nil;
};
