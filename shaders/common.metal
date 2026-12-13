#pragma once
#include <metal_stdlib>
#include "shared_types.h"
using namespace metal;

inline float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 quat_inv_rotate(float4 q, float3 v) {
    return quat_rotate(float4(-q.xyz, q.w), v);
}

inline float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

inline float smoothstep01(float x) {
    float t = clamp(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float sd_box(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}

inline float sd_cyl_y(float3 p, float r, float hh) {
    float2 d = float2(length(p.xz) - r, abs(p.y) - hh);
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));
}

// =========================================================================
// Architectural Pillars SDF (used in Demo 3: Fountain Vortex & Pillars)
// 4 sleek cylindrical travertine gallery columns around the central geyser
// =========================================================================

inline float pillars_sdf(float3 p) {
    // Mirror into positive quadrant around pool center (96, y, 96)
    float3 q = float3(fabs(p.x - POOL_CENTER_X), p.y, fabs(p.z - POOL_CENTER_Z));
    // Four columns at (96 ± 40, y in [8, 52], 96 ± 40), radius 9.5
    float d_col = sd_cyl_y(q - float3(40.0f, 30.0f, 40.0f), 9.5f, 22.0f) - 0.5f;
    // Sleek circular fountain nozzle plinth at center (96, y in [8, 15], 96), radius 11.0
    float d_noz = sd_cyl_y(p - float3(POOL_CENTER_X, 11.5f, POOL_CENTER_Z), 11.0f, 3.5f) - 0.4f;
    return min(d_col, d_noz);
}

inline float3 pillars_normal(float3 p) {
    const float e = 0.08f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    return normalize(
        k0 * pillars_sdf(p + k0 * e) +
        k1 * pillars_sdf(p + k1 * e) +
        k2 * pillars_sdf(p + k2 * e) +
        k3 * pillars_sdf(p + k3 * e)
    );
}

// =========================================================================
// Exact Hardware-Trilinear 64^3 3D Signed Distance Field for Stanford Bunny
// =========================================================================

inline float3 world_to_bunny_norm(float3 p_world, BunnyState bunny) {
    float S = bunny.pos_scale.w;
    return quat_inv_rotate(bunny.quat, p_world - bunny.pos_scale.xyz) / S;
}

inline float bunny_sdf_norm(float3 p_norm, texture3d<float, access::sample> sdf_tex) {
    constexpr sampler sdf_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float3 a = abs(p_norm);
    float outside = max(max(a.x, a.y), a.z) - BUNNY_SDF_HALF_EXT;
    if (outside > 0.0f) {
        return length(max(a - float3(BUNNY_SDF_HALF_EXT), 0.0f)) + 0.15f;
    }
    float3 uvw = (p_norm + float3(BUNNY_SDF_HALF_EXT)) * (1.0f / (2.0f * BUNNY_SDF_HALF_EXT));
    return sdf_tex.sample(sdf_samp, uvw, level(0.0f)).r;
}

inline float bunny_sdf_world(float3 p_world, BunnyState bunny, texture3d<float, access::sample> sdf_tex) {
    float3 p_norm = world_to_bunny_norm(p_world, bunny);
    return bunny_sdf_norm(p_norm, sdf_tex) * bunny.pos_scale.w;
}

inline float3 bunny_normal_world(float3 p_world, BunnyState bunny, texture3d<float, access::sample> sdf_tex) {
    float3 p_norm = world_to_bunny_norm(p_world, bunny);
    const float e = 0.018f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    float3 g = k0 * bunny_sdf_norm(p_norm + k0 * e, sdf_tex)
             + k1 * bunny_sdf_norm(p_norm + k1 * e, sdf_tex)
             + k2 * bunny_sdf_norm(p_norm + k2 * e, sdf_tex)
             + k3 * bunny_sdf_norm(p_norm + k3 * e, sdf_tex);
    float gl = length(g);
    float3 n_loc = (gl > 1e-6f) ? (g / gl) : float3(0.0f, 1.0f, 0.0f);
    return quat_rotate(bunny.quat, n_loc);
}

inline float3 bunny_point_velocity(float3 p_world, BunnyState bunny) {
    float3 r_world = p_world - bunny.pos_scale.xyz;
    float3 omega_world = quat_rotate(bunny.quat, bunny.omega_pad.xyz);
    return bunny.vel_density.xyz + cross(omega_world, r_world);
}
