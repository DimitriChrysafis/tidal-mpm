#include "alps_terrain.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

static inline float smoothstepf(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static std::vector<uint16_t> readDemFile() {
    NSString* execDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    NSArray<NSString*>* candidates = @[
        @"assets/swiss_alps_dem.u16",
        [execDir stringByAppendingPathComponent:@"../assets/swiss_alps_dem.u16"],
        [execDir stringByAppendingPathComponent:@"assets/swiss_alps_dem.u16"],
    ];
    for (NSString* path in candidates) {
        FILE* f = fopen(path.UTF8String, "rb");
        if (!f) continue;
        std::vector<uint16_t> buf(512u * 512u);
        size_t got = fread(buf.data(), sizeof(uint16_t), buf.size(), f);
        fclose(f);
        if (got == buf.size()) return buf;
    }
    fprintf(stderr, "Warning: assets/swiss_alps_dem.u16 not found, using procedural fallback\n");
    std::vector<uint16_t> fb(512u * 512u, 12000u);
    return fb;
}

AlpsTerrainAssets loadSwissAlpsTerrain(id<MTLDevice> device) {
    AlpsTerrainAssets out;
    constexpr int DEM_N = 512;
    constexpr int MESH_N = 256;
    constexpr float WORLD_SPAN = 6400.0f;
    constexpr float HALF_SPAN = WORLD_SPAN * 0.5f;
    constexpr float BASE_Y = -360.0f;
    constexpr float ELEV_MIN_M = 1200.0f;
    constexpr float ELEV_RANGE_M = 3400.0f;

    std::vector<uint16_t> raw = readDemFile();
    std::vector<float> worldY(DEM_N * DEM_N);
    std::vector<float> elevMeters(DEM_N * DEM_N);

    for (int iz = 0; iz < DEM_N; iz++) {
        float v = (float)iz / (float)(DEM_N - 1);
        float wz = POOL_CENTER_Z + (v - 0.5f) * WORLD_SPAN;
        for (int ix = 0; ix < DEM_N; ix++) {
            float u = (float)ix / (float)(DEM_N - 1);
            float wx = POOL_CENTER_X + (u - 0.5f) * WORLD_SPAN;

            float elevM = ELEV_MIN_M + ((float)raw[iz * DEM_N + ix] / 65535.0f) * ELEV_RANGE_M;

            // Natural Zermatt valley basin far beneath the floating sky-water, with towering peaks around it
            float dxC = wx - POOL_CENTER_X;
            float dzC = wz - POOL_CENTER_Z;
            float rC = std::sqrt(dxC * dxC + dzC * dzC);
            float valleyCarve = smoothstepf(220.0f, 1180.0f, rC);

            float edge = std::min(std::min(u, 1.0f - u), std::min(v, 1.0f - v));
            float outerFade = smoothstepf(0.0f, 0.055f, edge);

            float relM = std::max(0.0f, elevM - 1500.0f);
            float peakBoost = 1.0f + 0.30f * smoothstepf(1400.0f, 2600.0f, relM);
            float hWorld = relM * 0.21f * peakBoost * (0.14f + 0.86f * valleyCarve) * outerFade;

            worldY[iz * DEM_N + ix] = BASE_Y + hWorld;
            elevMeters[iz * DEM_N + ix] = 1560.0f + (hWorld / 0.21f);
        }
    }

    float cellSpan = WORLD_SPAN / (float)(DEM_N - 1);
    std::vector<simd_float4> detailPixels(DEM_N * DEM_N);
    for (int iz = 0; iz < DEM_N; iz++) {
        int zm = std::max(0, iz - 1);
        int zp = std::min(DEM_N - 1, iz + 1);
        float dzSpan = (float)(zp - zm) * cellSpan;
        for (int ix = 0; ix < DEM_N; ix++) {
            int xm = std::max(0, ix - 1);
            int xp = std::min(DEM_N - 1, ix + 1);
            float dxSpan = (float)(xp - xm) * cellSpan;
            float dhdx = (worldY[iz * DEM_N + xp] - worldY[iz * DEM_N + xm]) / dxSpan;
            float dhdz = (worldY[zp * DEM_N + ix] - worldY[zm * DEM_N + ix]) / dzSpan;
            simd_float3 n = simd_normalize(simd_make_float3(-dhdx, 1.0f, -dhdz));
            detailPixels[iz * DEM_N + ix] = simd_make_float4(n.x, n.y, n.z, elevMeters[iz * DEM_N + ix]);
        }
    }

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                  width:DEM_N
                                                                                 height:DEM_N
                                                                              mipmapped:YES];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    out.detailTex = [device newTextureWithDescriptor:td];
    [out.detailTex replaceRegion:MTLRegionMake2D(0, 0, DEM_N, DEM_N)
                     mipmapLevel:0
                       withBytes:detailPixels.data()
                     bytesPerRow:(size_t)DEM_N * sizeof(simd_float4)];
    id<MTLCommandQueue> mipQ = [device newCommandQueue];
    id<MTLCommandBuffer> mipCb = [mipQ commandBuffer];
    id<MTLBlitCommandEncoder> mipBlit = [mipCb blitCommandEncoder];
    [mipBlit generateMipmapsForTexture:out.detailTex];
    [mipBlit endEncoding];
    [mipCb commit];
    [mipCb waitUntilCompleted];

    auto sampleBilinear = [&](const std::vector<float>& grid, float u, float v) -> float {
        float fx = std::clamp(u, 0.0f, 1.0f) * (float)(DEM_N - 1);
        float fz = std::clamp(v, 0.0f, 1.0f) * (float)(DEM_N - 1);
        int x0 = std::min((int)fx, DEM_N - 2);
        int z0 = std::min((int)fz, DEM_N - 2);
        float tx = fx - (float)x0;
        float tz = fz - (float)z0;
        float a = grid[z0 * DEM_N + x0] * (1.0f - tx) + grid[z0 * DEM_N + x0 + 1] * tx;
        float b = grid[(z0 + 1) * DEM_N + x0] * (1.0f - tx) + grid[(z0 + 1) * DEM_N + x0 + 1] * tx;
        return a * (1.0f - tz) + b * tz;
    };

    std::vector<AlpsVertex> verts((size_t)MESH_N * MESH_N);
    for (int iz = 0; iz < MESH_N; iz++) {
        float v = (float)iz / (float)(MESH_N - 1);
        float wz = POOL_CENTER_Z + (v - 0.5f) * WORLD_SPAN;
        int dz = std::clamp((int)std::round(v * (float)(DEM_N - 1)), 0, DEM_N - 1);
        for (int ix = 0; ix < MESH_N; ix++) {
            float u = (float)ix / (float)(MESH_N - 1);
            float wx = POOL_CENTER_X + (u - 0.5f) * WORLD_SPAN;
            int dx = std::clamp((int)std::round(u * (float)(DEM_N - 1)), 0, DEM_N - 1);
            float wy = sampleBilinear(worldY, u, v);
            float em = sampleBilinear(elevMeters, u, v);
            simd_float4 det = detailPixels[dz * DEM_N + dx];

            AlpsVertex& vert = verts[(size_t)iz * MESH_N + ix];
            vert.pos_elev = simd_make_float4(wx, wy, wz, em);
            vert.nrm_uv   = simd_make_float4(det.x, det.y, det.z, (wx - (POOL_CENTER_X - HALF_SPAN)) / WORLD_SPAN);
        }
    }

    std::vector<uint32_t> indices;
    indices.reserve((size_t)(MESH_N - 1) * (MESH_N - 1) * 6);
    for (int iz = 0; iz < MESH_N - 1; iz++) {
        for (int ix = 0; ix < MESH_N - 1; ix++) {
            uint32_t i00 = (uint32_t)(iz * MESH_N + ix);
            uint32_t i10 = i00 + 1;
            uint32_t i01 = i00 + MESH_N;
            uint32_t i11 = i01 + 1;
            // CCW winding facing +Y
            indices.push_back(i00);
            indices.push_back(i01);
            indices.push_back(i10);
            indices.push_back(i10);
            indices.push_back(i01);
            indices.push_back(i11);
        }
    }

    out.vertexBuffer = [device newBufferWithBytes:verts.data()
                                           length:verts.size() * sizeof(AlpsVertex)
                                          options:MTLResourceStorageModeShared];
    out.indexBuffer  = [device newBufferWithBytes:indices.data()
                                           length:indices.size() * sizeof(uint32_t)
                                          options:MTLResourceStorageModeShared];
    out.indexCount   = (uint32_t)indices.size();
    return out;
}
