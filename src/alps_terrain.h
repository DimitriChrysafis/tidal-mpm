#pragma once
#import <Metal/Metal.h>
#include "shared_types.h"
#include <cstdint>

struct AlpsTerrainAssets {
    id<MTLBuffer> vertexBuffer = nil;
    id<MTLBuffer> indexBuffer = nil;
    id<MTLTexture> detailTex = nil; // 512x512 RGBA16Float: xyz = world normal, w = elevM
    uint32_t indexCount = 0;
};

AlpsTerrainAssets loadSwissAlpsTerrain(id<MTLDevice> device);
