#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define SHARED_FLOAT2 float2
#define SHARED_FLOAT3 float3
#define SHARED_FLOAT4 float4
#define SHARED_UINT2  uint2
#define SHARED_UINT4  uint4
#define SHARED_INT4   int4
#define SHARED_MAT4   float4x4
#else
#include <stdint.h>
#include <simd/simd.h>
#define SHARED_FLOAT2 simd_float2
#define SHARED_FLOAT3 simd_float3
#define SHARED_FLOAT4 simd_float4
#define SHARED_UINT2  simd_uint2
#define SHARED_UINT4  simd_uint4
#define SHARED_INT4   simd_int4
#define SHARED_MAT4   simd_float4x4
#endif

#define BOX_X 228
#define BOX_Y 246
#define BOX_Z 318

#define BLOCKS_X ((BOX_X + 7) / 8)
#define BLOCKS_Y ((BOX_Y + 7) / 8)
#define BLOCKS_Z ((BOX_Z + 7) / 8)
#define GRID_X (BLOCKS_X * 8)
#define GRID_Y (BLOCKS_Y * 8)
#define GRID_Z (BLOCKS_Z * 8)
#define TOTAL_BLOCKS (BLOCKS_X * BLOCKS_Y * BLOCKS_Z)
#define BRICK_MAP_SIZE (TOTAL_BLOCKS + 4)
#define MAX_BRICKS 24576

#define B6_X (BOX_X / 6)
#define B6_Y (BOX_Y / 6)
#define B6_Z (BOX_Z / 6)
#define NUM_B6 (B6_X * B6_Y * B6_Z)
#define NUM_B6_GROUPS ((NUM_B6 + 1023) / 1024)

#define FP_MULT 1048576.0f
#define INV_FP_MULT (1.0f / FP_MULT)

#define POOL_CENTER_X 180.0f
#define POOL_CENTER_Z 180.0f
#define POOL_WATER_Y 36.0f

#define PLANK_COUNT 8
#define WATERFALL_START 11
#define RIVER_BOX_COUNT 15
#define FLUME_X 114.0f
#define FLUME_Y 112.0f
#define FLUME_Z 169.0f

struct RiverBox {
    SHARED_FLOAT4 center_radius;
    SHARED_FLOAT4 extent_tone;
};

struct RiverScene {
    float cosine, sine, top_z, lip_y;
    int selected, hovered;
    uint32_t snapped;
    float slope;
    SHARED_FLOAT4 velocity;
    RiverBox boxes[RIVER_BOX_COUNT];
};

struct Duck {
    SHARED_FLOAT4 pos_yaw;
    SHARED_FLOAT4 vel_spin;
    float pitch, roll, scale;
    uint32_t style;
};

struct SimParams {
    uint32_t particle_count;
    uint32_t old_count;
    uint32_t frame_index;
    float sim_dt;
    float time_scale;
    float sim_time;
    uint32_t max_recycle;
    uint32_t new_ducks;
    uint32_t duck_seed;
    float mother_bounce;
    float particle_mass;
    uint32_t emit_mode;
    RiverScene river;
};

struct RenderUniforms {
    SHARED_FLOAT2 texel_size;
    float sphere_diameter;
    float half_size;

    SHARED_MAT4 inv_proj;
    SHARED_MAT4 proj;
    SHARED_MAT4 view;
    SHARED_MAT4 inv_view;

    SHARED_FLOAT4 camera_pos_time; // xyz = camera world pos, w = sim_time
    SHARED_FLOAT4 light_params;    // x = intensity, y = rim, z = cos(lightAngle), w = sin(lightAngle)
    SHARED_FLOAT4 render_flags;
};

struct CullParams {
    uint32_t particle_count;
    uint32_t frame_index;
    uint32_t mark_all;
    uint32_t gen_base;
    uint32_t w;
    uint32_t h;
    uint32_t pad_w;
    uint32_t pad_h;
    uint32_t coarse_w;
    uint32_t coarse_h;
    uint32_t super_w;
    uint32_t super_h;
    uint32_t mega_w;
    uint32_t mega_h;
    uint32_t fmin2_w;
    uint32_t fmin2_h;
    uint32_t off_coarse;
    uint32_t off_super;
    uint32_t off_mega;
    uint32_t off_fmin2;
    uint32_t max_subchunks;
    uint32_t visible_cap;
};

struct VisibleInstance {
    SHARED_UINT2 pos;
};

struct DrawIndirectArgs {
    uint32_t vertexCount;
    uint32_t instanceCount;
    uint32_t vertexStart;
    uint32_t baseInstance;
};

struct DispatchIndirectArgs {
    uint32_t threadgroupsPerGridX;
    uint32_t threadgroupsPerGridY;
    uint32_t threadgroupsPerGridZ;
};
