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

// Grid and particle constants (168 x 144 x 264 -> 28 x 24 x 44 = 29,568 B6 bins, 21 x 18 x 33 = 12,474 8^3 blocks)
#define GRID_X 168
#define GRID_Y 144
#define GRID_Z 264

#define BLOCKS_X 21
#define BLOCKS_Y 18
#define BLOCKS_Z 33
#define TOTAL_BLOCKS (BLOCKS_X * BLOCKS_Y * BLOCKS_Z)

#define B6_X 28
#define B6_Y 24
#define B6_Z 44
#define NUM_B6 (B6_X * B6_Y * B6_Z)
#define NUM_B6_GROUPS 29

#define MAX_PARTICLES 2500000
#define DEFAULT_PARTICLES 1650000

// River / indoor wave-flume geometry in grid coordinates
#define FLUME_MIN_X 24.0f
#define FLUME_MAX_X 144.0f
#define FLUME_CENTER_X 84.0f
#define FLUME_HALF_W 60.0f

#define FLUME_FLOOR_Y 10.0f
#define FLUME_WATER_Y 30.0f
#define FLUME_WALL_TOP_Y 56.0f

#define FLUME_MIN_Z 16.0f
#define FLUME_MAX_Z 236.0f
#define FLUME_CENTER_Z 126.0f
#define FLUME_HALF_L 110.0f

// 3DBenchy physical scale (length in grid cells)
#define BENCHY_LENGTH 42.0f

#define FP_MULT 10000000.0f
#define INV_FP_MULT 1e-7f

// 6-DOF Rigid-Body Boat State (128 bytes, 16-byte aligned, GPU-updated & CPU-readable)
struct BoatState {
    SHARED_FLOAT4 pos_scale;      // xyz = CG world position, w = L_s (BENCHY_LENGTH)
    SHARED_FLOAT4 quat;           // (x, y, z, w) unit quaternion (body -> world)
    SHARED_FLOAT4 vel_throttle;   // xyz = linear velocity, w = current prop angular rate (rad/s)
    SHARED_FLOAT4 omega_prop;     // xyz = angular velocity (body frame), w = prop angle (rad)
    SHARED_FLOAT4 rudder_ctrl;    // x = rudder angle (rad), y = integral yaw err, z = target Z, w = thrust
    SHARED_FLOAT4 metrics;        // x = submerged frac, y = roll rad, z = pitch rad, w = yaw rad
    SHARED_FLOAT4 probe_avg;      // xyz = avg water velocity under hull, w = avg surface Y
    SHARED_FLOAT4 extra;          // x = prop wash dU, y = rogue wave phase, z = debug, w = 0
};

struct SimParams {
    uint32_t particle_count;
    uint32_t old_count;
    uint32_t frame_index;
    uint32_t slice_stride;

    uint32_t max_recycle;
    uint32_t num_b6;
    uint32_t num_b6_groups;
    uint32_t pad0;

    float sim_dt;
    float time_scale;
    float sim_time;
    float flow_speed;             // oncoming river speed toward -Z (cells / sim-unit)

    float wave_amp;               // wave paddle amplitude
    float wave_freq;              // wave frequency
    float rogue_wave;             // decaying rogue wave surge impulse [0..1]
    float throttle_cmd;           // user throttle multiplier [0..2.2]

    float steer_cmd;              // manual rudder/heading offset [-0.6..0.6]
    float slope_sin;              // optional slight riverbed tilt
    float slope_cos;
    float boat_enabled;           // 1.0 = active boat FSI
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
    SHARED_FLOAT4 wave_visual;     // x = paddle_z, y = fluid_mode, z = flow_speed, w = hull_color_mode
};

struct CullParams {
    uint32_t particle_count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct VisibleInstance {
    SHARED_FLOAT3 view_position;
    uint32_t packed_color_rim;
};

// Procedural 3DBenchy vertex (64 bytes, 16-byte aligned simd_float3 fields)
struct BenchyVertex {
    SHARED_FLOAT3 position;
    float mat_id;                 // 0=terracotta hull, 1=white cabin/deck, 2=dark trim/glass, 3=brass prop, 4=steel
    SHARED_FLOAT3 normal;
    float part_group;             // 0=static hull/cabin, 1=spinning propeller+shaft, 2=steering rudder
};

// Metal indirect draw arguments matching MTLDrawPrimitivesIndirectArguments
struct DrawIndirectArgs {
    uint32_t vertexCount;
    uint32_t instanceCount;
    uint32_t vertexStart;
    uint32_t baseInstance;
};

// Metal indirect dispatch arguments matching MTLDispatchThreadgroupsIndirectArguments
struct DispatchIndirectArgs {
    uint32_t threadgroupsPerGridX;
    uint32_t threadgroupsPerGridY;
    uint32_t threadgroupsPerGridZ;
};
