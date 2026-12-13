#include "bunny_mesh.h"
#include <fstream>
#include <sstream>
#include <string>
#include <cstdio>
#include <cmath>
#include <algorithm>

static NSString* findAssetPath(NSString* filename) {
    NSString* execDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    NSArray<NSString*>* candidates = @[
        [[execDir stringByDeletingLastPathComponent] stringByAppendingPathComponent:[@"assets/" stringByAppendingString:filename]],
        [execDir stringByAppendingPathComponent:[@"assets/" stringByAppendingString:filename]],
        [@"assets/" stringByAppendingString:filename],
    ];
    for (NSString* p in candidates) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) return p;
    }
    return nil;
}

BunnyAssets loadStanfordBunnyAssets(id<MTLDevice> device) {
    BunnyAssets out = {};

    // 1. Load canonical Stanford Bunny OBJ and compute area-weighted smooth normals
    NSString* objPath = findAssetPath(@"bunny.obj");
    if (!objPath) {
        fprintf(stderr, "Missing assets/bunny.obj\n");
        return out;
    }

    std::ifstream in(objPath.UTF8String);
    std::vector<simd_float3> rawVerts;
    std::vector<simd_uint3> faces;
    rawVerts.reserve(36000);
    faces.reserve(70000);

    simd_float3 bmin = simd_make_float3(1e9f, 1e9f, 1e9f);
    simd_float3 bmax = simd_make_float3(-1e9f, -1e9f, -1e9f);

    std::string line;
    while (std::getline(in, line)) {
        if (line.size() < 3) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            float x = 0.0f, y = 0.0f, z = 0.0f;
            ss >> x >> y >> z;
            simd_float3 v = simd_make_float3(x, y, z);
            rawVerts.push_back(v);
            bmin = simd_min(bmin, v);
            bmax = simd_max(bmax, v);
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::string s0, s1, s2;
            ss >> s0 >> s1 >> s2;
            uint32_t i0 = (uint32_t)(std::stoi(s0) - 1);
            uint32_t i1 = (uint32_t)(std::stoi(s1) - 1);
            uint32_t i2 = (uint32_t)(std::stoi(s2) - 1);
            if (i0 < rawVerts.size() && i1 < rawVerts.size() && i2 < rawVerts.size()) {
                faces.push_back(simd_make_uint3(i0, i1, i2));
            }
        }
    }

    simd_float3 center = (bmin + bmax) * 0.5f;
    simd_float3 ext = bmax - bmin;
    float span = std::max({ext.x, ext.y, ext.z, 1e-6f});
    float invScale = 1.0f / span;

    for (auto& v : rawVerts) {
        v = (v - center) * invScale;
    }

    std::vector<simd_float3> vNormals(rawVerts.size(), simd_make_float3(0.0f, 0.0f, 0.0f));
    for (const auto& f : faces) {
        simd_float3 a = rawVerts[f.x];
        simd_float3 b = rawVerts[f.y];
        simd_float3 c = rawVerts[f.z];
        simd_float3 fn = simd_cross(b - a, c - a);
        vNormals[f.x] += fn;
        vNormals[f.y] += fn;
        vNormals[f.z] += fn;
    }
    for (auto& n : vNormals) {
        float l = simd_length(n);
        n = (l > 1e-8f) ? (n / l) : simd_make_float3(0.0f, 1.0f, 0.0f);
    }

    out.vertices.reserve(faces.size() * 3);
    for (const auto& f : faces) {
        uint32_t idx[3] = { f.x, f.y, f.z };
        for (int k = 0; k < 3; k++) {
            simd_float3 p = rawVerts[idx[k]];
            simd_float3 n = vNormals[idx[k]];
            MeshVertex mv;
            mv.position = simd_make_float4(p.x, p.y, p.z, 0.0f);
            mv.normal   = simd_make_float4(n.x, n.y, n.z, 0.0f);
            out.vertices.push_back(mv);
        }
    }

    // 2. Load baked 64x64x64 R32Float Stanford Bunny 3D SDF into a Metal 3D texture
    NSString* sdfPath = findAssetPath(@"bunny_sdf.bin");
    std::vector<float> sdfData((size_t)BUNNY_SDF_DIM * BUNNY_SDF_DIM * BUNNY_SDF_DIM, 1.0f);
    if (sdfPath) {
        std::ifstream sf(sdfPath.UTF8String, std::ios::binary);
        sf.read(reinterpret_cast<char*>(sdfData.data()), sdfData.size() * sizeof(float));
    } else {
        fprintf(stderr, "Missing assets/bunny_sdf.bin\n");
    }

    MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
    td.textureType = MTLTextureType3D;
    td.pixelFormat = MTLPixelFormatR32Float;
    td.width = BUNNY_SDF_DIM;
    td.height = BUNNY_SDF_DIM;
    td.depth = BUNNY_SDF_DIM;
    td.mipmapLevelCount = 1;
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;

    out.sdfTexture = [device newTextureWithDescriptor:td];
    [out.sdfTexture replaceRegion:MTLRegionMake3D(0, 0, 0, BUNNY_SDF_DIM, BUNNY_SDF_DIM, BUNNY_SDF_DIM)
                      mipmapLevel:0
                            slice:0
                        withBytes:sdfData.data()
                      bytesPerRow:BUNNY_SDF_DIM * sizeof(float)
                    bytesPerImage:BUNNY_SDF_DIM * BUNNY_SDF_DIM * sizeof(float)];

    return out;
}
