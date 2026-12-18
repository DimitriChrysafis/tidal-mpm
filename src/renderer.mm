#include "renderer.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

static id<MTLComputePipelineState> makeComputePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Missing Metal compute function: %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (err || !pso) {
        fprintf(stderr, "Compute PSO failed (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static simd_float4x4 makeCubePerspective(float nearZ, float farZ) {
    // 90 deg FOV, aspect 1.0, Metal [0, 1] depth
    float zs = farZ / (nearZ - farZ);
    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    m.columns[1] = simd_make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    m.columns[2] = simd_make_float4(0.0f, 0.0f, zs, -1.0f);
    m.columns[3] = simd_make_float4(0.0f, 0.0f, nearZ * zs, 0.0f);
    return m;
}

static simd_float4x4 makeCubeView(simd_float3 eye, simd_float3 dir, simd_float3 right, simd_float3 up) {
    simd_float3 z = -dir;
    simd_float4x4 m;
    m.columns[0] = simd_make_float4(right.x, up.x, z.x, 0.0f);
    m.columns[1] = simd_make_float4(right.y, up.y, z.y, 0.0f);
    m.columns[2] = simd_make_float4(right.z, up.z, z.z, 0.0f);
    m.columns[3] = simd_make_float4(-simd_dot(right, eye), -simd_dot(up, eye), -simd_dot(z, eye), 1.0f);
    return m;
}

FluidRenderer::FluidRenderer(id<MTLDevice> device, id<MTLLibrary> library, MTLPixelFormat colorFormat,
                             const EnvironmentAssets& env)
    : device_(device), colorFormat_(colorFormat), env_(env) {
    for (uint32_t i = 0; i < kMaxInFlight; i++) {
        uniformBufs_[i]    = [device newBufferWithLength:sizeof(RenderUniforms) options:MTLResourceStorageModeShared];
        cullParamsBufs_[i] = [device newBufferWithLength:sizeof(CullParams) options:MTLResourceStorageModeShared];
    }

    coverBuf_   = [device newBufferWithLength:1024 * 1024 * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    coarseBuf_  = [device newBufferWithLength:256 * 256 * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    visibleBuf_ = [device newBufferWithLength:(size_t)MAX_PARTICLES * sizeof(VisibleInstance) options:MTLResourceStorageModePrivate];
    drawArgsBuf_ = [device newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModeShared];

    // Point-sprite indirect draw: { vertexCount = visibleCount, instanceCount = 1, 0, 0 }
    DrawIndirectArgs initDraw = { 0u, 1u, 0u, 0u };
    memcpy(drawArgsBuf_.contents, &initDraw, sizeof(initDraw));

    // Compute PSOs
    markPSO_            = makeComputePSO(device, library, @"mark_spheres");
    buildCoarsePSO_     = makeComputePSO(device, library, @"build_coarse");
    preparePSO_         = makeComputePSO(device, library, @"prepare_spheres");
    smoothH2PSO_        = makeComputePSO(device, library, @"ssfr_smooth_h2");
    smoothV2PSO_        = makeComputePSO(device, library, @"ssfr_smooth_v2");
    smoothFineFusedPSO_ = makeComputePSO(device, library, @"ssfr_smooth_fine_fused");
    thickBlurHPSO_      = makeComputePSO(device, library, @"ssfr_thick_blur_h");
    thickBlurVPSO_      = makeComputePSO(device, library, @"ssfr_thick_blur_v");
    bloomDown0PSO_      = makeComputePSO(device, library, @"cs_bloom_down0");
    bloomDownPSO_       = makeComputePSO(device, library, @"cs_bloom_down");
    bloomUpPSO_         = makeComputePSO(device, library, @"cs_bloom_up");

    // Depth stencil states
    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = YES;
    depthAlwaysWrite_ = [device newDepthStencilStateWithDescriptor:dsd];

    dsd.depthCompareFunction = MTLCompareFunctionLess;
    dsd.depthWriteEnabled = YES;
    depthLessWrite_ = [device newDepthStencilStateWithDescriptor:dsd];

    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = NO;
    depthDisabled_ = [device newDepthStencilStateWithDescriptor:dsd];

    NSError* err = nil;
    const MTLPixelFormat hdrFmt = MTLPixelFormatRGBA16Float;

    // 1. HDRI backdrop (Linear HDR)
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_scene_opaque"];
        rpd.colorAttachments[0].pixelFormat = hdrFmt;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        scenePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "scenePSO error: %s\n", err.localizedDescription.UTF8String);
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_copy_scene"];
        copyScenePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "copyScenePSO error: %s\n", err.localizedDescription.UTF8String);
    }

    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_river"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_river"];
        rpd.colorAttachments[0].pixelFormat = hdrFmt;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        riverPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "riverPSO error: %s\n", err.localizedDescription.UTF8String);
        rpd.vertexFunction = [library newFunctionWithName:@"vs_duck"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_duck"];
        duckPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "duckPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 3. Particle spheres pipeline (Point sprites + conservative depth(greater), Linear HDR)
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_sphere"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_sphere"];
        rpd.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        rpd.colorAttachments[0].pixelFormat = hdrFmt;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        spherePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "spherePSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 4. SSFR fluid depth + kinematic foam splat (Point sprites + conservative depth(greater))
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fluid_depth"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_fluid_depth"];
        rpd.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Float;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        fluidDepthPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "fluidDepthPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 5. SSFR half-res additive thickness splat (Point sprites)
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fluid_thick"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_fluid_thick"];
        rpd.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatR16Float;
        rpd.colorAttachments[0].blendingEnabled = YES;
        rpd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        rpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
        rpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        rpd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        rpd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
        fluidThickPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "fluidThickPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 6. SSFR photorealistic floating sky-water composite (Linear HDR)
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_ssfr_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_ssfr_composite"];
        rpd.colorAttachments[0].pixelFormat = hdrFmt;
        ssfrCompPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "ssfrCompPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 7. Final Unified AgX HDR -> sRGB Tone-Map + Dual-Kawase Bloom pass
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_ssfr_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_tonemap_agx"];
        rpd.colorAttachments[0].pixelFormat = colorFormat_;
        tonemapPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "tonemapPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    bakeEnvCubemap(library);
}

void FluidRenderer::bakeEnvCubemap(id<MTLLibrary> library) {
    constexpr uint32_t CUBE_SZ = 1024;
    MTLTextureDescriptor* cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                     size:CUBE_SZ
                                                                                mipmapped:YES];
    cd.storageMode = MTLStorageModePrivate;
    cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    alpsEnvCube_ = [device_ newTextureWithDescriptor:cd];
    if (!env_.backdrop || !env_.radiance) return;

    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                  width:CUBE_SZ
                                                                                 height:CUBE_SZ
                                                                              mipmapped:NO];
    dd.storageMode = MTLStorageModeMemoryless;
    dd.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> cubeDepth = [device_ newTextureWithDescriptor:dd];

    NSError* err = nil;
    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = [library newFunctionWithName:@"vs_fullscreen"];
    rpd.fragmentFunction = [library newFunctionWithName:@"fs_scene_opaque"];
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> bakePSO = [device_ newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!bakePSO) {
        fprintf(stderr, "Cubemap bake PSO failed: %s\n", err.localizedDescription.UTF8String);
        return;
    }

    struct FaceBasis { simd_float3 dir, right, up; };
    const FaceBasis faces[6] = {
        { simd_make_float3( 1, 0, 0), simd_make_float3( 0, 0,-1), simd_make_float3( 0, 1, 0) }, // +X
        { simd_make_float3(-1, 0, 0), simd_make_float3( 0, 0, 1), simd_make_float3( 0, 1, 0) }, // -X
        { simd_make_float3( 0, 1, 0), simd_make_float3( 1, 0, 0), simd_make_float3( 0, 0,-1) }, // +Y
        { simd_make_float3( 0,-1, 0), simd_make_float3( 1, 0, 0), simd_make_float3( 0, 0, 1) }, // -Y
        { simd_make_float3( 0, 0, 1), simd_make_float3( 1, 0, 0), simd_make_float3( 0, 1, 0) }, // +Z
        { simd_make_float3( 0, 0,-1), simd_make_float3(-1, 0, 0), simd_make_float3( 0, 1, 0) }, // -Z
    };

    simd_float3 eye = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd_float4x4 proj = makeCubePerspective(0.5f, 7500.0f);
    simd_float4x4 invProj = simd_inverse(proj);

    id<MTLCommandQueue> q = [device_ newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBuffer> tmpU = [device_ newBufferWithLength:sizeof(RenderUniforms) * 6 options:MTLResourceStorageModeShared];

    for (uint32_t f = 0; f < 6; f++) {
        simd_float4x4 view = makeCubeView(eye, faces[f].dir, faces[f].right, faces[f].up);
        RenderUniforms u = {};
        u.texel_size      = simd_make_float2(1.0f / (float)CUBE_SZ, 1.0f / (float)CUBE_SZ);
        u.proj            = proj;
        u.inv_proj        = invProj;
        u.view            = view;
        u.inv_view        = simd_inverse(view);
        u.light_params    = simd_make_float4(1.0f, 0.35f, 1.0f, 0.0f);
        u.render_flags    = simd_make_float4(1.0f, 0.0f, 1.0f, 0.0f); // z=1 -> bake mode
        memcpy((uint8_t*)tmpU.contents + f * sizeof(RenderUniforms), &u, sizeof(RenderUniforms));

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = alpsEnvCube_;
        pass.colorAttachments[0].slice = f;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.depthAttachment.texture = cubeDepth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionDontCare;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:bakePSO];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentBuffer:tmpU offset:f * sizeof(RenderUniforms) atIndex:0];
        [enc setFragmentTexture:env_.backdrop atIndex:0];
        [enc setFragmentTexture:env_.radiance atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:alpsEnvCube_];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

void FluidRenderer::allocateTargets(uint32_t w, uint32_t h) {
    texW_ = std::max(1u, w);
    texH_ = std::max(1u, h);
    uint32_t hw = std::max(1u, texW_ >> 1);
    uint32_t hh = std::max(1u, texH_ >> 1);
    uint32_t qw = std::max(1u, texW_ >> 2);
    uint32_t qh = std::max(1u, texH_ >> 2);
    uint32_t ew = std::max(1u, texW_ >> 3);
    uint32_t eh = std::max(1u, texH_ >> 3);

    auto makeTex = [&](MTLPixelFormat fmt, uint32_t tw, uint32_t th, MTLTextureUsage usage,
                       MTLStorageMode storage = MTLStorageModePrivate) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:tw
                                                                                     height:th
                                                                                  mipmapped:NO];
        td.storageMode = storage;
        td.usage = usage;
        return [device_ newTextureWithDescriptor:td];
    };

    const MTLTextureUsage rtRead   = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    const MTLTextureUsage rwTex    = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    cachedView_ = {};
    staticColor_ = makeTex(MTLPixelFormatRGBA16Float, texW_, texH_, rtRead);
    staticDepth_ = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, rtRead);
    bgColorTex_   = makeTex(MTLPixelFormatRGBA16Float, texW_, texH_, rtRead);
    hdrColorTex_  = makeTex(MTLPixelFormatRGBA16Float, texW_, texH_, rtRead);
    bgDepthTex_   = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, rtRead);
    fluidDepthA_  = makeTex(MTLPixelFormatRG32Float, texW_, texH_, rtRead | MTLTextureUsageShaderWrite);
    fluidDepthB_  = makeTex(MTLPixelFormatRG32Float, texW_, texH_, rwTex);
    fluidZTex_    = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, MTLTextureUsageRenderTarget, MTLStorageModeMemoryless);
    thickTex_     = makeTex(MTLPixelFormatR16Float, hw, hh, rtRead | MTLTextureUsageShaderWrite);
    thickTexB_    = makeTex(MTLPixelFormatR16Float, hw, hh, rwTex);
    bloomDown_[0] = makeTex(MTLPixelFormatRGBA16Float, hw, hh, rwTex);
    bloomDown_[1] = makeTex(MTLPixelFormatRGBA16Float, qw, qh, rwTex);
    bloomDown_[2] = makeTex(MTLPixelFormatRGBA16Float, ew, eh, rwTex);
    bloomUp_[1]   = makeTex(MTLPixelFormatRGBA16Float, qw, qh, rwTex);
    bloomUp_[0]   = makeTex(MTLPixelFormatRGBA16Float, hw, hh, rwTex);
}

void FluidRenderer::resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    if (width != texW_ || height != texH_) {
        allocateTargets(width, height);
    }
}

void FluidRenderer::updateUniforms(const RenderUniforms& u, uint32_t frameSlot) {
    memcpy(uniformBufs_[frameSlot % kMaxInFlight].contents, &u, sizeof(RenderUniforms));
}

void FluidRenderer::prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles, uint32_t frameSlot,
                                uint32_t frameIndex, bool markAll) {
    CullParams cp = { numParticles, frameIndex, markAll ? 1u : 0u, 0u };
    memcpy(cullParamsBufs_[frameSlot % kMaxInFlight].contents, &cp, sizeof(cp));
    if (numParticles > 0) {
        [blit fillBuffer:coverBuf_ range:NSMakeRange(0, coverBuf_.length) value:0];
        // Zero vertexCount (bytes 0..4) for point-sprite DrawIndirectArgs {vertexCount, 1, 0, 0}
        [blit fillBuffer:drawArgsBuf_ range:NSMakeRange(0, 4) value:0];
    }
}

void FluidRenderer::encodeCull(id<MTLCommandBuffer> cmdBuf, id<MTLBuffer> posBuf, id<MTLBuffer> visFlagBuf,
                               uint32_t numParticles, uint32_t frameSlot) {
    if (numParticles == 0) return;
    id<MTLBuffer> uBuf = uniformBufs_[frameSlot % kMaxInFlight];
    id<MTLBuffer> cBuf = cullParamsBufs_[frameSlot % kMaxInFlight];

    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];

    // 1. Mark Hi-Z occlusion cover (temporal visible-set pruned!)
    [enc setComputePipelineState:markPSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uBuf offset:0 atIndex:1];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc setBuffer:visFlagBuf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((numParticles + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. Build 256x256 coarse pyramid
    [enc setComputePipelineState:buildCoarsePSO_];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc setBuffer:coarseBuf_ offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3. Prepare & SIMD-compact visible instances + refresh vis_flag
    [enc setComputePipelineState:preparePSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uBuf offset:0 atIndex:1];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc setBuffer:visibleBuf_ offset:0 atIndex:4];
    [enc setBuffer:drawArgsBuf_ offset:0 atIndex:5];
    [enc setBuffer:coarseBuf_ offset:0 atIndex:6];
    [enc setBuffer:visFlagBuf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((numParticles + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
}

void FluidRenderer::encodeRender(id<MTLCommandBuffer> cmdBuf,
                                 MTLRenderPassDescriptor* viewPassDesc,
                                 id<MTLTexture> drawableTex,
                                 const RiverScene& river,
                                 id<MTLBuffer> ducks, id<MTLBuffer> duckArgs,
                                 uint32_t numParticles,
                                 bool fluidMode,
                                 uint32_t frameSlot) {
    uint32_t dw = (uint32_t)drawableTex.width;
    uint32_t dh = (uint32_t)drawableTex.height;
    resize(dw, dh);
    id<MTLBuffer> uBuf = uniformBufs_[frameSlot % kMaxInFlight];

    const auto& u = *static_cast<const RenderUniforms*>(uBuf.contents);
    if (memcmp(&cachedView_, &u.view, sizeof(u.view)) ||
        memcmp(&cachedProj_, &u.proj, sizeof(u.proj)) ||
        memcmp(&cachedRiver_, &river, sizeof(river))) {
        cachedView_ = u.view;
        cachedProj_ = u.proj;
        cachedRiver_ = river;
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = staticColor_;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.depthAttachment.texture = staticDepth_;
        pass.depthAttachment.loadAction = MTLLoadActionDontCare;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:scenePSO_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentTexture:env_.backdrop atIndex:0];
        [enc setFragmentTexture:env_.radiance atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        [enc setRenderPipelineState:riverPSO_];
        [enc setDepthStencilState:depthLessWrite_];
        [enc setVertexBuffer:uBuf offset:0 atIndex:0];
        [enc setVertexBytes:&river length:sizeof(river) atIndex:1];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentBytes:&river length:sizeof(river) atIndex:1];
        [enc setFragmentTexture:alpsEnvCube_ atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:324 instanceCount:RIVER_BOX_COUNT];
        [enc endEncoding];
    }

    auto drawScene = [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:copyScenePSO_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentTexture:staticColor_ atIndex:0];
        [enc setFragmentTexture:staticDepth_ atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (numParticles) {
            [enc setRenderPipelineState:duckPSO_];
            [enc setDepthStencilState:depthLessWrite_];
            [enc setVertexBuffer:uBuf offset:0 atIndex:0];
            [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
            [enc setCullMode:MTLCullModeBack];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:ducks offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:duckArgs indirectBufferOffset:0];
            [enc setCullMode:MTLCullModeNone];
        }
    };

    auto runBloomAndTonemap = [&](id<MTLTexture> hdrSrc) {
        // Dual-Kawase HDR Bloom (3 mip pyramid: half -> quarter -> eighth -> quarter -> half)
        {
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            MTLSize tg = MTLSizeMake(16, 16, 1);
            auto disp = [&](id<MTLTexture> dst) {
                [cenc dispatchThreadgroups:MTLSizeMake(((uint32_t)dst.width + 15u) / 16u,
                                                       ((uint32_t)dst.height + 15u) / 16u, 1)
                     threadsPerThreadgroup:tg];
            };

            [cenc setComputePipelineState:bloomDown0PSO_];
            [cenc setTexture:hdrSrc atIndex:0];
            [cenc setTexture:bloomDown_[0] atIndex:1];
            disp(bloomDown_[0]);

            [cenc setComputePipelineState:bloomDownPSO_];
            [cenc setTexture:bloomDown_[0] atIndex:0];
            [cenc setTexture:bloomDown_[1] atIndex:1];
            disp(bloomDown_[1]);

            [cenc setTexture:bloomDown_[1] atIndex:0];
            [cenc setTexture:bloomDown_[2] atIndex:1];
            disp(bloomDown_[2]);

            [cenc setComputePipelineState:bloomUpPSO_];
            [cenc setTexture:bloomDown_[2] atIndex:0];
            [cenc setTexture:bloomDown_[1] atIndex:1];
            [cenc setTexture:bloomUp_[1] atIndex:2];
            disp(bloomUp_[1]);

            [cenc setTexture:bloomUp_[1] atIndex:0];
            [cenc setTexture:bloomDown_[0] atIndex:1];
            [cenc setTexture:bloomUp_[0] atIndex:2];
            disp(bloomUp_[0]);
            [cenc endEncoding];
        }

        // Unified AgX Tone-Map + Bloom + Vignette -> BGRA8Unorm Drawable
        {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = drawableTex;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:tonemapPSO_];
            [enc setDepthStencilState:depthDisabled_];
            [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
            [enc setFragmentTexture:hdrSrc atIndex:0];
            [enc setFragmentTexture:bloomUp_[0] atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
    };

    if (!fluidMode || numParticles == 0) {
        // Single pass: HDRI backdrop + river + PBR particle droplets
        {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = hdrColorTex_;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.depthAttachment.texture = bgDepthTex_;
            rpd.depthAttachment.loadAction = MTLLoadActionClear;
            rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
            rpd.depthAttachment.clearDepth = 1.0;

            id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
            drawScene(enc);
            if (numParticles > 0) {
                [enc setRenderPipelineState:spherePSO_];
                [enc setDepthStencilState:depthLessWrite_];
                [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
                [enc setVertexBuffer:uBuf offset:0 atIndex:1];
                [enc setFragmentBuffer:uBuf offset:0 atIndex:1];
                [enc setFragmentTexture:alpsEnvCube_ atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
            }
            [enc endEncoding];
        }

        runBloomAndTonemap(hdrColorTex_);
        return;
    }

    // Pass 1: HDRI backdrop + river (Linear HDR)
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = bgColorTex_;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.depthAttachment.texture = bgDepthTex_;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        drawScene(enc);
        [enc endEncoding];
    }

    // Pass 2: Point-Sprite Conservative-Depth Fluid Surface Splat (rg32float)
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = fluidDepthA_;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(1e5, 0.0, 0.0, 0.0);
        rpd.depthAttachment.texture = fluidZTex_;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:fluidDepthPSO_];
        [enc setDepthStencilState:depthLessWrite_];
        [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
        [enc setVertexBuffer:uBuf offset:0 atIndex:1];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
    }

    // Pass 3: Half-Res Point-Sprite Additive Thickness Splat (r16float)
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = thickTex_;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:fluidThickPSO_];
        [enc setDepthStencilState:depthDisabled_];
        [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
        [enc setVertexBuffer:uBuf offset:0 atIndex:1];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
    }

    // Pass 4a: 3-Pass Narrow-Range Depth Filter (H2 -> V2 -> Fused H1+V1 into fluidDepthB_)
    {
        id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake((texW_ + 15u) / 16u, (texH_ + 15u) / 16u, 1);

        [cenc setBuffer:uBuf offset:0 atIndex:0];

        [cenc setComputePipelineState:smoothH2PSO_];
        [cenc setTexture:fluidDepthA_ atIndex:0];
        [cenc setTexture:fluidDepthB_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:smoothV2PSO_];
        [cenc setTexture:fluidDepthB_ atIndex:0];
        [cenc setTexture:fluidDepthA_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:smoothFineFusedPSO_];
        [cenc setTexture:fluidDepthA_ atIndex:0];
        [cenc setTexture:fluidDepthB_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [cenc endEncoding];
    }

    // Pass 4b: Separate Encoder for Half-Res Thickness Blur (overlaps with 4a on Apple9!)
    {
        id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize hgrid = MTLSizeMake((std::max(1u, texW_ >> 1) + 15u) / 16u,
                                    (std::max(1u, texH_ >> 1) + 15u) / 16u, 1);
        [cenc setComputePipelineState:thickBlurHPSO_];
        [cenc setTexture:thickTex_ atIndex:0];
        [cenc setTexture:thickTexB_ atIndex:1];
        [cenc dispatchThreadgroups:hgrid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:thickBlurVPSO_];
        [cenc setTexture:thickTexB_ atIndex:0];
        [cenc setTexture:thickTex_ atIndex:1];
        [cenc dispatchThreadgroups:hgrid threadsPerThreadgroup:tg];
        [cenc endEncoding];
    }

    // Pass 5: Photorealistic Floating Sky-Water Composite into Linear HDR Buffer
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = hdrColorTex_;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:ssfrCompPSO_];
        [enc setDepthStencilState:depthDisabled_];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentTexture:fluidDepthB_ atIndex:0];
        [enc setFragmentTexture:bgColorTex_ atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:2];
        [enc setFragmentTexture:thickTex_ atIndex:3];
        [enc setFragmentTexture:alpsEnvCube_ atIndex:4];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    // Pass 6 + 7: Dual-Kawase HDR Bloom + Unified AgX Tone-Map -> Drawable
    runBloomAndTonemap(hdrColorTex_);
}
