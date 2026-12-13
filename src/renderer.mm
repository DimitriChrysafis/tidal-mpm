#include "renderer.h"
#include <cstdio>
#include <cstring>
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

FluidRenderer::FluidRenderer(id<MTLDevice> device, id<MTLLibrary> library, MTLPixelFormat colorFormat,
                             const std::vector<MeshVertex>& bunnyVerts)
    : device_(device), colorFormat_(colorFormat) {
    uniformBuf_ = [device newBufferWithLength:sizeof(RenderUniforms) options:MTLResourceStorageModeShared];
    cullParamsBuf_ = [device newBufferWithLength:sizeof(CullParams) options:MTLResourceStorageModeShared];

    coverBuf_ = [device newBufferWithLength:1024 * 1024 * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    coarseBuf_ = [device newBufferWithLength:256 * 256 * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    visibleBuf_ = [device newBufferWithLength:(size_t)MAX_PARTICLES * sizeof(VisibleInstance) options:MTLResourceStorageModePrivate];
    drawArgsBuf_ = [device newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModeShared];

    DrawIndirectArgs initDraw = { 4u, 0u, 0u, 0u };
    memcpy(drawArgsBuf_.contents, &initDraw, sizeof(initDraw));

    bunnyVertCount_ = (uint32_t)bunnyVerts.size();
    size_t vbBytes = std::max<size_t>(sizeof(MeshVertex), bunnyVerts.size() * sizeof(MeshVertex));
    bunnyVertBuf_ = [device newBufferWithLength:vbBytes options:MTLResourceStorageModeShared];
    if (!bunnyVerts.empty()) {
        memcpy(bunnyVertBuf_.contents, bunnyVerts.data(), bunnyVerts.size() * sizeof(MeshVertex));
    }

    // Compute PSOs
    markPSO_        = makeComputePSO(device, library, @"mark_spheres");
    buildCoarsePSO_ = makeComputePSO(device, library, @"build_coarse");
    preparePSO_     = makeComputePSO(device, library, @"prepare_spheres");
    smoothH2PSO_    = makeComputePSO(device, library, @"ssfr_smooth_h2");
    smoothV2PSO_    = makeComputePSO(device, library, @"ssfr_smooth_v2");
    smoothH1PSO_    = makeComputePSO(device, library, @"ssfr_smooth_h1");
    smoothV1PSO_    = makeComputePSO(device, library, @"ssfr_smooth_v1");
    thickBlurHPSO_  = makeComputePSO(device, library, @"ssfr_thick_blur_h");
    thickBlurVPSO_  = makeComputePSO(device, library, @"ssfr_thick_blur_v");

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

    // 1. Scene background + wave-flume raymarcher
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_scene_opaque"];
        rpd.colorAttachments[0].pixelFormat = colorFormat_;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        scenePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "scenePSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 2. Canonical 69k-triangle Stanford Bunny PBR pipeline
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_bunny"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_bunny"];
        rpd.colorAttachments[0].pixelFormat = colorFormat_;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        bunnyPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "bunnyPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 3. Particle spheres pipeline
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_sphere"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_sphere"];
        rpd.colorAttachments[0].pixelFormat = colorFormat_;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        spherePSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "spherePSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 4. SSFR fluid depth + speed splat
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fluid_depth"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_fluid_depth"];
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Float;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        fluidDepthPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "fluidDepthPSO error: %s\n", err.localizedDescription.UTF8String);
    }

    // 5. SSFR half-res additive thickness splat
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_fluid_thick"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_fluid_thick"];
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

    // 6. SSFR photorealistic water composite
    {
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [library newFunctionWithName:@"vs_ssfr_fullscreen"];
        rpd.fragmentFunction = [library newFunctionWithName:@"fs_ssfr_composite"];
        rpd.colorAttachments[0].pixelFormat = colorFormat_;
        ssfrCompPSO_ = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (err) fprintf(stderr, "ssfrCompPSO error: %s\n", err.localizedDescription.UTF8String);
    }
}

void FluidRenderer::allocateTargets(uint32_t w, uint32_t h) {
    texW_ = std::max(1u, w);
    texH_ = std::max(1u, h);
    uint32_t hw = std::max(1u, texW_ >> 1);
    uint32_t hh = std::max(1u, texH_ >> 1);

    auto makeTex = [&](MTLPixelFormat fmt, uint32_t tw, uint32_t th, MTLTextureUsage usage) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:tw
                                                                                     height:th
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = usage;
        return [device_ newTextureWithDescriptor:td];
    };

    bgColorTex_  = makeTex(colorFormat_, texW_, texH_, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    bgDepthTex_  = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    fluidDepthA_ = makeTex(MTLPixelFormatRG32Float, texW_, texH_, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    fluidDepthB_ = makeTex(MTLPixelFormatRG32Float, texW_, texH_, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    fluidZTex_   = makeTex(MTLPixelFormatDepth32Float, texW_, texH_, MTLTextureUsageRenderTarget);
    thickTex_    = makeTex(MTLPixelFormatR16Float, hw, hh, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    thickTexB_   = makeTex(MTLPixelFormatR16Float, hw, hh, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
}

void FluidRenderer::resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    if (width != texW_ || height != texH_) {
        allocateTargets(width, height);
    }
}

void FluidRenderer::updateUniforms(const RenderUniforms& u) {
    memcpy(uniformBuf_.contents, &u, sizeof(RenderUniforms));
}

void FluidRenderer::prepareCull(id<MTLBlitCommandEncoder> blit, uint32_t numParticles) {
    CullParams cp = { numParticles, 0u, 0u, 0u };
    memcpy(cullParamsBuf_.contents, &cp, sizeof(cp));
    if (numParticles > 0) {
        [blit fillBuffer:coverBuf_ range:NSMakeRange(0, coverBuf_.length) value:0];
        [blit fillBuffer:drawArgsBuf_ range:NSMakeRange(4, 4) value:0];
    }
}

void FluidRenderer::appendCull(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> posBuf, uint32_t numParticles) {
    if (numParticles == 0) return;

    // 1. Mark Hi-Z occlusion cover
    [enc setComputePipelineState:markPSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uniformBuf_ offset:0 atIndex:1];
    [enc setBuffer:cullParamsBuf_ offset:0 atIndex:2];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((numParticles + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. Build 256x256 coarse pyramid
    [enc setComputePipelineState:buildCoarsePSO_];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc setBuffer:coarseBuf_ offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3. Prepare & SIMD-compact visible instances
    [enc setComputePipelineState:preparePSO_];
    [enc setBuffer:posBuf offset:0 atIndex:0];
    [enc setBuffer:uniformBuf_ offset:0 atIndex:1];
    [enc setBuffer:cullParamsBuf_ offset:0 atIndex:2];
    [enc setBuffer:coverBuf_ offset:0 atIndex:3];
    [enc setBuffer:visibleBuf_ offset:0 atIndex:4];
    [enc setBuffer:drawArgsBuf_ offset:0 atIndex:5];
    [enc setBuffer:coarseBuf_ offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((numParticles + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void FluidRenderer::encodeRender(id<MTLCommandBuffer> cmdBuf,
                                 MTLRenderPassDescriptor* viewPassDesc,
                                 id<MTLTexture> drawableTex,
                                 id<MTLBuffer> bunnyBuffer,
                                 uint32_t numParticles,
                                 bool fluidMode,
                                 bool drawBunny) {
    uint32_t dw = (uint32_t)drawableTex.width;
    uint32_t dh = (uint32_t)drawableTex.height;
    resize(dw, dh);

    if (!fluidMode || numParticles == 0) {
        // --- Fast Single-Pass Particle Mode ---
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = drawableTex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.89, 0.92, 0.95, 1.0);
        rpd.depthAttachment.texture = bgDepthTex_;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];

        [enc setRenderPipelineState:scenePSO_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (drawBunny && bunnyVertCount_ > 0) {
            [enc setRenderPipelineState:bunnyPSO_];
            [enc setDepthStencilState:depthLessWrite_];
            [enc setCullMode:MTLCullModeBack];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:bunnyVertBuf_ offset:0 atIndex:0];
            [enc setVertexBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc setVertexBuffer:bunnyBuffer offset:0 atIndex:2];
            [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:bunnyVertCount_];
            [enc setCullMode:MTLCullModeNone];
        }

        if (numParticles > 0) {
            [enc setRenderPipelineState:spherePSO_];
            [enc setDepthStencilState:depthLessWrite_];
            [enc setVertexBuffer:visibleBuf_ offset:0 atIndex:0];
            [enc setVertexBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        }

        [enc endEncoding];
        return;
    }

    // --- Photorealistic Native Metal SSFR Pool Water Mode ---
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = bgColorTex_;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.89, 0.92, 0.95, 1.0);
        rpd.depthAttachment.texture = bgDepthTex_;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:scenePSO_];
        [enc setDepthStencilState:depthAlwaysWrite_];
        [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (drawBunny && bunnyVertCount_ > 0) {
            [enc setRenderPipelineState:bunnyPSO_];
            [enc setDepthStencilState:depthLessWrite_];
            [enc setCullMode:MTLCullModeBack];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:bunnyVertBuf_ offset:0 atIndex:0];
            [enc setVertexBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc setVertexBuffer:bunnyBuffer offset:0 atIndex:2];
            [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:bunnyVertCount_];
            [enc setCullMode:MTLCullModeNone];
        }
        [enc endEncoding];
    }

    // Pass 2: Fluid Surface Linear Depth + Speed Splat (rg32float, clipped against Benchy & flume!)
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
        [enc setVertexBuffer:uniformBuf_ offset:0 atIndex:1];
        [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
    }

    // Pass 3: Half-Res Additive Thickness Splat (r16float)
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
        [enc setVertexBuffer:uniformBuf_ offset:0 atIndex:1];
        [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:drawArgsBuf_ indirectBufferOffset:0];
        [enc endEncoding];
    }

    // Pass 4: Single Serial Compute Encoder running 4-pass Adaptive Narrow-Range Filter (H2->V2->H1->V1)
    {
        id<MTLComputeCommandEncoder> cenc = [cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake((texW_ + 15u) / 16u, (texH_ + 15u) / 16u, 1);

        [cenc setBuffer:uniformBuf_ offset:0 atIndex:0];

        [cenc setComputePipelineState:smoothH2PSO_];
        [cenc setTexture:fluidDepthA_ atIndex:0];
        [cenc setTexture:fluidDepthB_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:smoothV2PSO_];
        [cenc setTexture:fluidDepthB_ atIndex:0];
        [cenc setTexture:fluidDepthA_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:smoothH1PSO_];
        [cenc setTexture:fluidDepthA_ atIndex:0];
        [cenc setTexture:fluidDepthB_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [cenc setComputePipelineState:smoothV1PSO_];
        [cenc setTexture:fluidDepthB_ atIndex:0];
        [cenc setTexture:fluidDepthA_ atIndex:1];
        [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        // Half-res separable Gaussian thickness blur (eliminates per-particle overlap mottling)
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

    // Pass 5: Photorealistic Water Composite into Swapchain Drawable
    {
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = drawableTex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:ssfrCompPSO_];
        [enc setDepthStencilState:depthDisabled_];
        [enc setFragmentBuffer:uniformBuf_ offset:0 atIndex:0];
        [enc setFragmentTexture:fluidDepthA_ atIndex:0];
        [enc setFragmentTexture:bgColorTex_ atIndex:1];
        [enc setFragmentTexture:bgDepthTex_ atIndex:2];
        [enc setFragmentTexture:thickTex_ atIndex:3];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
}
