#pragma once
#import <Metal/Metal.h>
#include "shared_types.h"
#include <vector>

struct BunnyAssets {
    std::vector<MeshVertex> vertices;
    id<MTLTexture> sdfTexture; // 64x64x64 R32Float 3D signed distance field in [-0.65, +0.65]^3
};

BunnyAssets loadStanfordBunnyAssets(id<MTLDevice> device);
