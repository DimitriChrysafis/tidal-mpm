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
                             const EnvironmentAssets& env, uint32_t initialCapacity)
    : device_(device), colorFormat_(colorFormat), env_(env) {
    for (uint32_t i = 0; i < kMaxInFlight; i++) {
        uniformBufs_[i]    = [device newBufferWithLength:sizeof(RenderUniforms) options:MTLResourceStorageModeShared];
        cullParamsBufs_[i] = [device newBufferWithLength:sizeof(CullParams) options:MTLResourceStorageModeShared];
    }

    hiZBuf_         = nil;
    staticCoverBuf_ = nil;
    visibleCap_ = std::max(1u, initialCapacity);
    visibleBuf_     = [device newBufferWithLength:(size_t)visibleCap_ * sizeof(VisibleInstance) options:MTLResourceStorageModePrivate];
    drawArgsBuf_    = [device newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModePrivate];
    thickDrawArgsBuf_ = [device newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModePrivate];
    cullIndBuf_     = [device newBufferWithLength:32 options:MTLResourceStorageModePrivate];
    prevDuckArgs_   = [device newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModePrivate];

    // Compute PSOs
    markPSO_            = makeComputePSO(device, library, @"mark_spheres");
    bakeStaticCoverPSO_ = makeComputePSO(device, library, @"bake_static_cover");
    buildCoarsePSO_     = makeComputePSO(device, library, @"build_coarse");
    cullBinsPSO_        = makeComputePSO(device, library, @"cull_bins");
    finalizeSurvArgsPSO_ = makeComputePSO(device, library, @"finalize_surv_args");
    preparePSO_         = makeComputePSO(device, library, @"prepare_spheres");
    finalizeThickArgsPSO_ = makeComputePSO(device, library, @"finalize_thick_args");
    smoothH2PSO_        = makeComputePSO(device, library, @"ssfr_smooth_h2");
    smoothV2PSO_        = makeComputePSO(device, library, @"ssfr_smooth_v2");
    smoothFineFusedPSO_ = makeComputePSO(device, library, @"ssfr_smooth_fine_fused");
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

    dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsd.depthWriteEnabled = NO;
    depthLessEqualNoWrite_ = [device newDepthStencilStateWithDescriptor:dsd];

    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = NO;
    depthDisabled_ = [device newDepthStencilStateWithDescriptor:dsd];

    NSError* err = nil;
    const MTLPixelFormat hdrFmt = MTLPixelFormatRG11B10Float;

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
        rpd.colorAttachments[0].pixelFormat = hdrFmt;
        rpd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
        rpd.colorAttachments[2].pixelFormat = MTLPixelFormatR32Uint;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

        rpd.colorAttachments[2].writeMask = MTLColorWriteMaskNone;
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_copy_scene_mrt"];
        copySceneBgPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "copySceneBgPSO error: %s\n", err.localizedDescription.UTF8String);

        rpd.vertexFunction = [library newFunctionWithName:@"vs_duck_restore"];
        duckRestoreBgPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "duckRestoreBgPSO error: %s\n", err.localizedDescription.UTF8String);

        rpd.vertexFunction = [library newFunctionWithName:@"vs_duck"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_duck_mrt"];
        duckBgPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "duckBgPSO error: %s\n", err.localizedDescription.UTF8String);

        rpd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        rpd.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        rpd.vertexFunction = [library newFunctionWithName:@"vs_ssfr_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_seed_depth_tbdr"];
        seedDepthTbdrPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "seedDepthTbdrPSO error: %s\n", err.localizedDescription.UTF8String);

        rpd.colorAttachments[2].writeMask = MTLColorWriteMaskAll;
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fluid_depth"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_fluid_depth_mrt"];
        rpd.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        fluidDepthMergedPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "fluidDepthMergedPSO error: %s\n", err.localizedDescription.UTF8String);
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

    // 4. SSFR half-res additive thickness splat (r16float)
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_ssfr_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_downsample_bg_depth_r32"];
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatR16Float;
        rpd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        thickDepthDownsamplePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "thickDepthDownsamplePSO error: %s\n", err.localizedDescription.UTF8String);
        rpd.vertexFunction = [library newFunctionWithName:@"vs_duck_restore"];
        duckThickRestorePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "duckThickRestorePSO error: %s\n", err.localizedDescription.UTF8String);
    }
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
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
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
        u.render_flags    = simd_make_float4(1.0f, 1.0f, 1.0f, 1.0f); // z=1 -> bake mode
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

    MTLTextureDescriptor* fd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:512
                                                                                 height:512
                                                                              mipmapped:NO];
    fd.storageMode = MTLStorageModePrivate;
    fd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    foamLut_ = [device_ newTextureWithDescriptor:fd];
    id<MTLComputePipelineState> foamPSO = makeComputePSO(device_, library, @"bake_foam_lut");
    if (foamPSO) {
        id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
        [cenc setComputePipelineState:foamPSO];
        [cenc setTexture:foamLut_ atIndex:0];
        [cenc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [cenc endEncoding];
    }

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
    staticCoverReady_ = false;
    bgCacheValid_ = false;
    thickCacheValid_ = false;
    hiZPadW_ = (texW_ + 63u) & ~63u;
    hiZPadH_ = (texH_ + 63u) & ~63u;
    hiZFmin2W_ = hiZPadW_ >> 1u;
    hiZFmin2H_ = hiZPadH_ >> 1u;
    hiZCoarseW_ = hiZPadW_ >> 2u;
    hiZCoarseH_ = hiZPadH_ >> 2u;
    hiZSuperW_ = hiZPadW_ >> 4u;
    hiZSuperH_ = hiZPadH_ >> 4u;
    hiZMegaW_ = hiZPadW_ >> 6u;
    hiZMegaH_ = hiZPadH_ >> 6u;
    hiZOffCoarse_ = hiZPadW_ * hiZPadH_;
    hiZOffSuper_ = hiZOffCoarse_ + hiZCoarseW_ * hiZCoarseH_;
    hiZOffMega_ = hiZOffSuper_ + hiZSuperW_ * hiZSuperH_;
    hiZOffFmin2_ = hiZOffMega_ + hiZMegaW_ * hiZMegaH_;
    size_t hiZWords = (size_t)hiZOffFmin2_ + (size_t)hiZFmin2W_ * (size_t)hiZFmin2H_;
    if (hiZWords > hiZCapWords_) {
        id<MTLBuffer> nextHiZ = [device_ newBufferWithLength:hiZWords * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        if (nextHiZ) {
            hiZBuf_ = nextHiZ;
            hiZCapWords_ = hiZWords;
        }
    }
    hiZNeedsClear_ = true;
    size_t staticWords = (size_t)hiZFmin2W_ * (size_t)hiZFmin2H_;
    if (staticWords > staticCoverCapWords_) {
        id<MTLBuffer> nextStatic = [device_ newBufferWithLength:staticWords * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        if (nextStatic) {
            staticCoverBuf_ = nextStatic;
            staticCoverCapWords_ = staticWords;
        }
    }
    staticColor_ = makeTex(MTLPixelFormatRG11B10Float, texW_, texH_, rtRead);
    staticDepth_ = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, rtRead);
    bgColorTex_   = makeTex(MTLPixelFormatRG11B10Float, texW_, texH_, rtRead);
    hdrColorTex_  = makeTex(MTLPixelFormatRG11B10Float, texW_, texH_, rtRead);
    bgDepthR32_   = makeTex(MTLPixelFormatR32Float, texW_, texH_, rtRead);
    fluidDepthA_  = makeTex(MTLPixelFormatR32Uint, texW_, texH_, rtRead | MTLTextureUsageShaderWrite);
    fluidDepthB_  = makeTex(MTLPixelFormatR32Uint, texW_, texH_, rwTex);
    fluidZTex_    = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, MTLTextureUsageRenderTarget, MTLStorageModeMemoryless);
    thickBgDepthTex_ = makeTex(MTLPixelFormatDepth32Float, hw, hh, MTLTextureUsageRenderTarget);
    thickTex_     = makeTex(MTLPixelFormatR16Float, hw, hh, rtRead);
    bloomDown_[0] = makeTex(MTLPixelFormatRG11B10Float, hw, hh, rwTex);
    bloomDown_[1] = makeTex(MTLPixelFormatRG11B10Float, qw, qh, rwTex);
    bloomDown_[2] = makeTex(MTLPixelFormatRG11B10Float, ew, eh, rwTex);
    bloomUp_[1]   = makeTex(MTLPixelFormatRG11B10Float, qw, qh, rwTex);
    bloomUp_[0]   = makeTex(MTLPixelFormatRG11B10Float, hw, hh, rwTex);

    staticPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    staticPassDesc_.colorAttachments[0].texture = staticColor_;
    staticPassDesc_.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    staticPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;
    staticPassDesc_.depthAttachment.texture = staticDepth_;
    staticPassDesc_.depthAttachment.loadAction = MTLLoadActionDontCare;
    staticPassDesc_.depthAttachment.storeAction = MTLStoreActionStore;

    singleHdrPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    singleHdrPassDesc_.colorAttachments[0].texture = hdrColorTex_;
    singleHdrPassDesc_.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    singleHdrPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;
    singleHdrPassDesc_.depthAttachment.texture = fluidZTex_;
    singleHdrPassDesc_.depthAttachment.loadAction = MTLLoadActionDontCare;
    singleHdrPassDesc_.depthAttachment.storeAction = MTLStoreActionDontCare;

    bgPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    bgPassDesc_.colorAttachments[0].texture = bgColorTex_;
    bgPassDesc_.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    bgPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;
    bgPassDesc_.colorAttachments[1].texture = bgDepthR32_;
    bgPassDesc_.colorAttachments[1].loadAction = MTLLoadActionDontCare;
    bgPassDesc_.colorAttachments[1].storeAction = MTLStoreActionStore;
    bgPassDesc_.colorAttachments[2].texture = fluidDepthA_;
    bgPassDesc_.colorAttachments[2].loadAction = MTLLoadActionClear;
    bgPassDesc_.colorAttachments[2].storeAction = MTLStoreActionStore;
    bgPassDesc_.colorAttachments[2].clearColor = MTLClearColorMake(double(0xFFFFFFFFu), 0.0, 0.0, 0.0);
    bgPassDesc_.depthAttachment.texture = fluidZTex_;
    bgPassDesc_.depthAttachment.loadAction = MTLLoadActionDontCare;
    bgPassDesc_.depthAttachment.storeAction = MTLStoreActionDontCare;

    fluidThickPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    fluidThickPassDesc_.colorAttachments[0].texture = thickTex_;
    fluidThickPassDesc_.colorAttachments[0].loadAction = MTLLoadActionClear;
    fluidThickPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;
    fluidThickPassDesc_.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    fluidThickPassDesc_.depthAttachment.texture = thickBgDepthTex_;
    fluidThickPassDesc_.depthAttachment.loadAction = MTLLoadActionDontCare;
    fluidThickPassDesc_.depthAttachment.storeAction = MTLStoreActionStore;

    ssfrCompPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    ssfrCompPassDesc_.colorAttachments[0].texture = hdrColorTex_;
    ssfrCompPassDesc_.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    ssfrCompPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;

    tonemapPassDesc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    tonemapPassDesc_.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    tonemapPassDesc_.colorAttachments[0].storeAction = MTLStoreActionStore;
}

void FluidRenderer::resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    if (width != texW_ || height != texH_) {
        allocateTargets(width, height);
    }
}

void FluidRenderer::ensureCapacity(uint32_t needed) {
    if (needed <= visibleCap_) return;
    id<MTLBuffer> nextBuf = [device_ newBufferWithLength:(size_t)needed * sizeof(VisibleInstance) options:MTLResourceStorageModePrivate];
    if (!nextBuf) {
        fprintf(stderr, "Failed to grow visible instance buffer to %u\n", needed);
        return;
    }
    visibleBuf_ = nextBuf;
    visibleCap_ = needed;
}

void FluidRenderer::setRenderScale(float scale) {
    renderScale_ = std::clamp(scale, 0.50f, 1.0f);
}

void FluidRenderer::scaledExtent(uint32_t dw, uint32_t dh, float scale, uint32_t& outW, uint32_t& outH) {
    float s = std::clamp(scale, 0.50f, 1.0f);
    outW = std::max(2u, ((uint32_t)std::lround((float)dw * s)) & ~1u);
    outH = std::max(2u, ((uint32_t)std::lround((float)dh * s)) & ~1u);
}

void FluidRenderer::updateUniforms(const RenderUniforms& u, uint32_t frameSlot) {
    memcpy(uniformBufs_[frameSlot % kMaxInFlight].contents, &u, sizeof(RenderUniforms));
}

void FluidRenderer::prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles, uint32_t frameSlot,
                                uint32_t frameIndex, bool markAll, const RiverScene& river) {
    uint32_t slot = frameSlot % kMaxInFlight;
    const auto& u = *static_cast<const RenderUniforms*>(uniformBufs_[slot].contents);
    bool useStatic = staticCoverReady_
        && memcmp(&staticCoverView_, &u.view, sizeof(u.view)) == 0
        && memcmp(&staticCoverProj_, &u.proj, sizeof(u.proj)) == 0
        && memcmp(&staticCoverRiver_, &river, sizeof(river)) == 0;
    if (numParticles > 0 && hiZBuf_ && texW_ > 0 && texH_ > 0) {
        if (hiZNeedsClear_ || hiZGen_ >= 255u) {
            hiZGen_ = 1u;
            hiZNeedsClear_ = false;
            [blit fillBuffer:hiZBuf_ range:NSMakeRange(0, hiZBuf_.length) value:0];
        } else {
            hiZGen_++;
        }
        if (!drawArgsInit_) {
            [blit fillBuffer:drawArgsBuf_ range:NSMakeRange(0, sizeof(DrawIndirectArgs)) value:0];
            [blit fillBuffer:thickDrawArgsBuf_ range:NSMakeRange(0, sizeof(DrawIndirectArgs)) value:0];
            drawArgsInit_ = true;
        }
        [blit fillBuffer:cullIndBuf_ range:NSMakeRange(0, cullIndBuf_.length) value:0];
    }
    CullParams cp = {
        numParticles,
        frameIndex,
        (markAll ? 1u : 0u) | (useStatic ? 2u : 0u),
        hiZGen_ << 24u,
        texW_,
        texH_,
        hiZPadW_,
        hiZPadH_,
        hiZCoarseW_,
        hiZCoarseH_,
        hiZSuperW_,
        hiZSuperH_,
        hiZMegaW_,
        hiZMegaH_,
        hiZFmin2W_,
        hiZFmin2H_,
        hiZOffCoarse_,
        hiZOffSuper_,
        hiZOffMega_,
        hiZOffFmin2_,
        maxSubchunks_,
        visibleCap_
    };
    memcpy(cullParamsBufs_[slot].contents, &cp, sizeof(cp));
}

void FluidRenderer::appendCull(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> posBuf, id<MTLBuffer> visReadBuf,
                               id<MTLBuffer> visWriteBuf, id<MTLBuffer> activeBinsBuf, id<MTLBuffer> binBoundsBuf,
                               id<MTLBuffer> b6IndBuf, uint32_t activeBinsCap, uint32_t numParticles, uint32_t frameSlot) {
    if (numParticles == 0 || !hiZBuf_ || hiZMegaW_ == 0 || hiZMegaH_ == 0) return;
    uint32_t needSub = ((numParticles + 255u) >> 8u) + activeBinsCap + 1024u;
    if (needSub > maxSubchunks_) {
        id<MTLBuffer> nextSurv = [device_ newBufferWithLength:(size_t)needSub * 8u options:MTLResourceStorageModePrivate];
        if (!nextSurv) return;
        survivingBuf_ = nextSurv;
        maxSubchunks_ = needSub;
    }
    id<MTLBuffer> uBuf = uniformBufs_[frameSlot % kMaxInFlight];
    id<MTLBuffer> cBuf = cullParamsBufs_[frameSlot % kMaxInFlight];
    static_cast<CullParams*>(cBuf.contents)->max_subchunks = maxSubchunks_;
    static_cast<CullParams*>(cBuf.contents)->visible_cap = visibleCap_;

    [enc setComputePipelineState:markPSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uBuf offset:0 atIndex:1];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:hiZBuf_ offset:0 atIndex:3];
    [enc setBuffer:visReadBuf offset:0 atIndex:7];
    [enc setBuffer:staticCoverBuf_ offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((numParticles + 63u) / 64u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:buildCoarsePSO_];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:hiZBuf_ offset:0 atIndex:3];
    [enc setBuffer:staticCoverBuf_ offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(hiZMegaW_, hiZMegaH_, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:cullBinsPSO_];
    [enc setBuffer:activeBinsBuf offset:0 atIndex:0];
    [enc setBuffer:binBoundsBuf offset:0 atIndex:1];
    [enc setBuffer:uBuf offset:0 atIndex:2];
    [enc setBuffer:cBuf offset:0 atIndex:3];
    [enc setBuffer:hiZBuf_ offset:0 atIndex:4];
    [enc setBuffer:survivingBuf_ offset:0 atIndex:5];
    [enc setBuffer:cullIndBuf_ offset:0 atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:b6IndBuf indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:finalizeSurvArgsPSO_];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:drawArgsBuf_ offset:0 atIndex:5];
    [enc setBuffer:cullIndBuf_ offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [enc setComputePipelineState:preparePSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uBuf offset:0 atIndex:1];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc setBuffer:hiZBuf_ offset:0 atIndex:3];
    [enc setBuffer:visibleBuf_ offset:0 atIndex:4];
    [enc setBuffer:drawArgsBuf_ offset:0 atIndex:5];
    [enc setBuffer:visWriteBuf offset:0 atIndex:7];
    [enc setBuffer:survivingBuf_ offset:0 atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:cullIndBuf_ indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:finalizeThickArgsPSO_];
    [enc setBuffer:drawArgsBuf_ offset:0 atIndex:0];
    [enc setBuffer:thickDrawArgsBuf_ offset:0 atIndex:1];
    [enc setBuffer:cBuf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void FluidRenderer::encodeCull(id<MTLCommandBuffer> cmdBuf, id<MTLBuffer> posBuf, id<MTLBuffer> visReadBuf,
                               id<MTLBuffer> visWriteBuf, id<MTLBuffer> activeBinsBuf, id<MTLBuffer> binBoundsBuf,
                               id<MTLBuffer> b6IndBuf, uint32_t activeBinsCap, uint32_t numParticles, uint32_t frameSlot) {
    if (numParticles == 0) return;
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    appendCull(enc, posBuf, visReadBuf, visWriteBuf, activeBinsBuf, binBoundsBuf, b6IndBuf, activeBinsCap, numParticles, frameSlot);
    [enc endEncoding];
}

void FluidRenderer::encodeRender(id<MTLCommandBuffer> cmdBuf,
                                 id<MTLTexture> drawableTex,
                                 const RiverScene& river,
                                 id<MTLBuffer> ducks, id<MTLBuffer> duckArgs,
                                 uint32_t numParticles,
                                 bool fluidMode,
                                 uint32_t frameSlot) {
    uint32_t dw = (uint32_t)drawableTex.width;
    uint32_t dh = (uint32_t)drawableTex.height;
    uint32_t tw = dw, th = dh;
    scaledExtent(dw, dh, renderScale_, tw, th);
    resize(tw, th);
    id<MTLBuffer> uBuf = uniformBufs_[frameSlot % kMaxInFlight];

    const auto& u = *static_cast<const RenderUniforms*>(uBuf.contents);
    if (memcmp(&cachedView_, &u.view, sizeof(u.view)) ||
        memcmp(&cachedProj_, &u.proj, sizeof(u.proj)) ||
        memcmp(&cachedRiver_, &river, sizeof(river))) {
        cachedView_ = u.view;
        cachedProj_ = u.proj;
        cachedRiver_ = river;
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:staticPassDesc_];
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

        id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        [cenc setComputePipelineState:bakeStaticCoverPSO_];
        [cenc setTexture:staticDepth_ atIndex:0];
        [cenc setBuffer:uBuf offset:0 atIndex:1];
        [cenc setBuffer:staticCoverBuf_ offset:0 atIndex:8];
        [cenc dispatchThreadgroups:MTLSizeMake((hiZFmin2W_ + 15u) / 16u, (hiZFmin2H_ + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [cenc endEncoding];
        staticCoverView_ = u.view;
        staticCoverProj_ = u.proj;
        staticCoverRiver_ = river;
        staticCoverReady_ = true;
        bgCacheValid_ = false;
        thickCacheValid_ = false;
    }

    auto drawDucks = [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:duckPSO_];
        [enc setDepthStencilState:depthLessWrite_];
        [enc setVertexBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentTexture:staticDepth_ atIndex:0];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:ducks offset:0 atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:duckArgs indirectBufferOffset:0];
        [enc setCullMode:MTLCullModeNone];
    };

    auto drawScene = [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:copyScenePSO_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentTexture:staticColor_ atIndex:0];
        [enc setFragmentTexture:staticDepth_ atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (numParticles) drawDucks(enc);
    };

    auto runBloomAndTonemap = [&](id<MTLTexture> hdrSrc, bool skipDown0) {
        // Dual-Kawase HDR Bloom (3 mip pyramid: half -> quarter -> eighth -> quarter -> half)
        {
            id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            MTLSize tg = MTLSizeMake(16, 16, 1);
            auto disp = [&](id<MTLTexture> dst) {
                [cenc dispatchThreadgroups:MTLSizeMake(((uint32_t)dst.width + 15u) / 16u,
                                                       ((uint32_t)dst.height + 15u) / 16u, 1)
                     threadsPerThreadgroup:tg];
            };

            if (!skipDown0) {
                [cenc setComputePipelineState:bloomDown0PSO_];
                [cenc setTexture:hdrSrc atIndex:0];
                [cenc setTexture:bloomDown_[0] atIndex:1];
                disp(bloomDown_[0]);
            }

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
            tonemapPassDesc_.colorAttachments[0].texture = drawableTex;

            id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:tonemapPassDesc_];
            [enc setRenderPipelineState:tonemapPSO_];
            [enc setDepthStencilState:depthDisabled_];
            [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
            [enc setFragmentTexture:hdrSrc atIndex:0];
            [enc setFragmentTexture:bloomUp_[0] atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
    };

    if (numParticles == 0) {
        bgCacheValid_ = false;
        thickCacheValid_ = false;
        runBloomAndTonemap(staticColor_, false);
        return;
    }

    if (!fluidMode) {
        bgCacheValid_ = false;
        thickCacheValid_ = false;
        {
            id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:singleHdrPassDesc_];
            drawScene(enc);
            [enc setRenderPipelineState:spherePSO_];
            [enc setDepthStencilState:depthLessWrite_];
            [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
            [enc setVertexBuffer:uBuf offset:0 atIndex:1];
            [enc setFragmentBuffer:uBuf offset:0 atIndex:1];
            [enc setFragmentTexture:alpsEnvCube_ atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
            [enc endEncoding];
        }

        runBloomAndTonemap(hdrColorTex_, false);
        return;
    }

    bool canIncremental = bgCacheValid_ && prevDuckBuf_ && prevDuckBuf_.length >= ducks.length;
    bgPassDesc_.colorAttachments[0].loadAction = canIncremental ? MTLLoadActionLoad : MTLLoadActionDontCare;
    bgPassDesc_.colorAttachments[1].loadAction = canIncremental ? MTLLoadActionLoad : MTLLoadActionDontCare;
    {
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:bgPassDesc_];
        if (canIncremental) {
            [enc setRenderPipelineState:seedDepthTbdrPSO_];
            [enc setDepthStencilState:depthAlwaysWrite_];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            [enc setRenderPipelineState:duckRestoreBgPSO_];
            [enc setCullMode:MTLCullModeFront];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:uBuf offset:0 atIndex:0];
            [enc setVertexBuffer:prevDuckBuf_ offset:0 atIndex:1];
            [enc setFragmentTexture:staticColor_ atIndex:0];
            [enc setFragmentTexture:staticDepth_ atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:prevDuckArgs_ indirectBufferOffset:0];
        } else {
            [enc setRenderPipelineState:copySceneBgPSO_];
            [enc setDepthStencilState:depthAlwaysWrite_];
            [enc setFragmentTexture:staticColor_ atIndex:0];
            [enc setFragmentTexture:staticDepth_ atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }

        [enc setRenderPipelineState:duckBgPSO_];
        [enc setDepthStencilState:depthLessWrite_];
        [enc setVertexBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentTexture:staticDepth_ atIndex:0];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:ducks offset:0 atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:duckArgs indirectBufferOffset:0];
        [enc setCullMode:MTLCullModeNone];

        [enc setRenderPipelineState:fluidDepthMergedPSO_];
        [enc setDepthStencilState:depthLessWrite_];
        [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
        [enc setVertexBuffer:uBuf offset:0 atIndex:1];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
    }

    bool canThickIncremental = canIncremental && thickCacheValid_;
    fluidThickPassDesc_.depthAttachment.loadAction = canThickIncremental ? MTLLoadActionLoad : MTLLoadActionDontCare;
    {
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:fluidThickPassDesc_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentTexture:bgDepthR32_ atIndex:0];
        if (canThickIncremental) {
            [enc setRenderPipelineState:duckThickRestorePSO_];
            [enc setCullMode:MTLCullModeFront];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:uBuf offset:0 atIndex:0];
            [enc setVertexBuffer:prevDuckBuf_ offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:prevDuckArgs_ indirectBufferOffset:0];
            [enc setVertexBuffer:ducks offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:duckArgs indirectBufferOffset:0];
            [enc setCullMode:MTLCullModeNone];
        } else {
            [enc setRenderPipelineState:thickDepthDownsamplePSO_];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [enc setRenderPipelineState:fluidThickPSO_];
        [enc setDepthStencilState:depthLessEqualNoWrite_];
        [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
        [enc setVertexBuffer:uBuf offset:0 atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:thickDrawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
        thickCacheValid_ = true;
    }

    if (!prevDuckBuf_ || prevDuckBuf_.length < ducks.length) {
        prevDuckBuf_ = [device_ newBufferWithLength:ducks.length options:MTLResourceStorageModePrivate];
    }
    if (prevDuckBuf_) {
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromBuffer:ducks sourceOffset:0 toBuffer:prevDuckBuf_ destinationOffset:0 size:ducks.length];
        [blit copyFromBuffer:duckArgs sourceOffset:0 toBuffer:prevDuckArgs_ destinationOffset:0 size:sizeof(DrawIndirectArgs)];
        [blit endEncoding];
        bgCacheValid_ = true;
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
        [cenc dispatchThreadgroups:MTLSizeMake((texW_ + 7u) / 8u, (texH_ + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(8, 32, 1)];
        [cenc endEncoding];
    }

    // Pass 5: Photorealistic Floating Sky-Water Composite into Linear HDR Buffer
    {
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:ssfrCompPassDesc_];
        [enc setRenderPipelineState:ssfrCompPSO_];
        [enc setDepthStencilState:depthDisabled_];
        [enc setFragmentBuffer:uBuf offset:0 atIndex:0];
        [enc setFragmentTexture:fluidDepthB_ atIndex:0];
        [enc setFragmentTexture:bgColorTex_ atIndex:1];
        [enc setFragmentTexture:bgDepthR32_ atIndex:2];
        [enc setFragmentTexture:thickTex_ atIndex:3];
        [enc setFragmentTexture:alpsEnvCube_ atIndex:4];
        [enc setFragmentTexture:foamLut_ atIndex:5];
        [enc setFragmentTexture:bloomDown_[0] atIndex:6];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    // Pass 6 + 7: Dual-Kawase HDR Bloom + Unified AgX Tone-Map -> Drawable
    runBloomAndTonemap(hdrColorTex_, true);
}
