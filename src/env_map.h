#pragma once
#import <Metal/Metal.h>

struct EnvironmentAssets {
    id<MTLTexture> backdrop = nil; // 8k equirect sRGB, clipped above LDR white
    id<MTLTexture> radiance = nil; // 1k equirect linear HDR for clipped highlights
};

EnvironmentAssets loadEnvironment(id<MTLDevice> device, id<MTLCommandQueue> queue);
