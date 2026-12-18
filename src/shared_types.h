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

// Grid dimensions: 360 x 120 x 360 -> B6: 60 x 20 x 60 = 72,000 bins, 8^3 blocks: 45 x 15 x 45 = 30,375
#define GRID_X 360
#define GRID_Y 120
#define GRID_Z 360

#define BLOCKS_X 45
#define BLOCKS_Y 15
#define BLOCKS_Z 45
#define TOTAL_BLOCKS (BLOCKS_X * BLOCKS_Y * BLOCKS_Z)

#define B6_X 60
#define B6_Y 20
#define B6_Z 60
#define NUM_B6 (B6_X * B6_Y * B6_Z)
#define NUM_B6_GROUPS 71

#define MAX_PARTICLES 6500000
#define DEFAULT_PARTICLES 2200000
#define WAVE_SPAWN_PARTICLES 850000

// 4x area invisible-walled square basin (328 x 328) inside 360 x 120 x 360 domain
#define POOL_MIN_X 16.0f
#define POOL_MAX_X 344.0f
#define POOL_CENTER_X 180.0f

#define POOL_MIN_Z 16.0f
#define POOL_MAX_Z 344.0f
#define POOL_CENTER_Z 180.0f

#define POOL_FLOOR_Y 8.0f
#define POOL_WATER_Y 36.0f
#define POOL_WALL_TOP_Y 41.0f

// Stanford Bunny physical size & 3D SDF half-extent
#define BUNNY_SIZE 44.0f
#define BUNNY_SDF_DIM 64
#define BUNNY_SDF_HALF_EXT 0.65f

#define FP_MULT 1000000.0f
#define INV_FP_MULT 1e-6f

// 6-DOF Rigid-Body Stanford Bunny State (96 bytes, 16-byte aligned)
struct BunnyState {
    SHARED_FLOAT4 pos_scale;   // xyz = world center, w = scale (BUNNY_SIZE)
    SHARED_FLOAT4 quat;        // (x, y, z, w) unit quaternion (body -> world)
    SHARED_FLOAT4 vel_density; // xyz = linear velocity, w = relative density (water = 1.0)
    SHARED_FLOAT4 omega_pad;   // xyz = angular velocity (body frame), w = submerged fraction
    SHARED_FLOAT4 metrics;     // x = avg water surf Y, y = speed, z = impact timer, w = 0
    SHARED_FLOAT4 extra;       // reserved
};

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

struct SimParams {
    uint32_t particle_count;
    uint32_t old_count;
    uint32_t frame_index;
    uint32_t slice_stride;

    uint32_t num_b6;
    uint32_t num_b6_groups;
    uint32_t spawn_mode;
    uint32_t wave_seed;

    float sim_dt;
    float time_scale;
    float sim_time;
    float bunny_density;

    float bunny_enabled;
    float wave_surge;
    float pad2;
    float pad3;
    uint32_t max_recycle;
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
    SHARED_FLOAT4 render_flags;    // x = fluid_mode, y = bunny_material, z = 0, w = 0
};

struct CullParams {
    uint32_t particle_count;
    uint32_t frame_index;
    uint32_t mark_all;
    uint32_t pad0;
};

struct VisibleInstance {
    SHARED_FLOAT3 view_position;
    uint32_t packed_color_rim;
};

struct MeshVertex {
    SHARED_FLOAT4 position;
    SHARED_FLOAT4 normal;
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
