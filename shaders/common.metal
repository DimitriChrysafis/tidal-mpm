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

// Zero-bandwidth particle speed (0..5.4) + kinematic MPM foam (0..1) packing in pos_buf.w
inline float pack_speed_foam(float spd, float foam) {
    uint s8 = uint(clamp(spd * (255.0f / 5.4f), 0.0f, 255.0f));
    uint f8 = uint(clamp(foam * 255.0f, 0.0f, 255.0f));
    return as_type<float>((f8 << 8u) | s8);
}

inline float2 unpack_speed_foam(float w) {
    uint bits = as_type<uint>(w);
    float spd  = float(bits & 0xFFu) * (5.4f / 255.0f);
    float foam = float((bits >> 8u) & 0xFFu) * (1.0f / 255.0f);
    return float2(spd, foam);
}

inline float sd_box(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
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

// =========================================================================
// Shared noise + photographic HDRI environment (Pizzo Pernice, Poly Haven CC0)
// =========================================================================

inline float alps_hash21(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float alps_vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = alps_hash21(i);
    float b = alps_hash21(i + float2(1.0f, 0.0f));
    float c = alps_hash21(i + float2(0.0f, 1.0f));
    float d = alps_hash21(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

inline float alps_ign(float2 px, float frame) {
    return fract(52.9829189f * fract(0.06711056f * px.x + 0.00583715f * px.y + 0.7548777f * frame));
}

// Environment yaw (world = rotY(ENV_YAW) * map), backdrop JPEG white point, sun from the 1k HDR peak
constant float ENV_YAW       = 0.0f;
constant float ENV_LDR_WHITE = 1.1484375f;
constant float ENV_EXPOSURE  = 1.0f;
constant float3 ENV_SUN_MAP  = float3(0.354848f, 0.801376f, -0.481538f);

inline float3 env_rot_y(float3 d, float a) {
    float c = cos(a), s = sin(a);
    return float3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

inline float3 env_sun_dir(float4 lp) {
    float3 s = env_rot_y(normalize(ENV_SUN_MAP), ENV_YAW);
    return normalize(float3(s.x * lp.z - s.z * lp.w, s.y, s.x * lp.w + s.z * lp.z));
}

inline float2 env_equirect_uv(float3 d) {
    return float2(atan2(d.x, -d.z) * (0.5f / M_PI_F) + 0.5f, 0.5f - asin(clamp(d.y, -1.0f, 1.0f)) * (1.0f / M_PI_F));
}

// Backdrop mip for a view whose pixels span `pixel_angle` radians
inline float env_backdrop_lod(float pixel_angle, texture2d<float, access::sample> backdrop) {
    return max(0.0f, log2(max(pixel_angle * float(backdrop.get_height()) * (1.0f / M_PI_F), 1e-4f)));
}

// 8k sRGB backdrop with clipped highlights (sun, glare) restored from the 1k HDR
inline float3 env_radiance(float3 dir_world, float lod, float hdr_cap,
                           texture2d<float, access::sample> backdrop,
                           texture2d<float, access::sample> radiance) {
    constexpr sampler bd_samp(filter::linear, mip_filter::linear, s_address::repeat, t_address::clamp_to_edge);
    constexpr sampler hdr_samp(filter::linear, s_address::repeat, t_address::clamp_to_edge);
    float2 uv = env_equirect_uv(env_rot_y(normalize(dir_world), -ENV_YAW));
    float3 ldr = backdrop.sample(bd_samp, uv, level(lod)).rgb;
    float peak = max(ldr.r, max(ldr.g, ldr.b));
    float3 col = ldr * ENV_LDR_WHITE;
    if (peak > 0.85f) {
        float3 hdr = min(radiance.sample(hdr_samp, uv).rgb, float3(hdr_cap));
        col = mix(col, max(col, hdr), smoothstep(0.85f, 0.98f, peak));
    }
    return col * ENV_EXPOSURE;
}

// Prefiltered environment cubemap lookup (mip chain stands in for roughness)
inline float3 water_alpine_env(float3 rd, float3 sun_dir, float t, float rough,
                               texturecube<float, access::sample> alps_cube,
                               bool include_clouds) {
    constexpr sampler cube_samp(mag_filter::linear, min_filter::linear, mip_filter::linear);
    float mip = clamp(pow(clamp(rough, 0.0f, 1.0f), 0.72f) * 6.5f, 0.0f, 6.5f);
    return alps_cube.sample(cube_samp, rd, level(mip)).rgb;
}

// AgX Filmic Tone Mapping (Troy Sobotka / Blender 4.0 style, preserves snow & sky hues!)
inline float3 agx_tonemap(float3 col, float exposure) {
    const float3x3 to2020 = float3x3(
        float3(0.6274f, 0.0691f, 0.0164f),
        float3(0.3293f, 0.9195f, 0.0880f),
        float3(0.0433f, 0.0113f, 0.8956f)
    );
    const float3x3 inset = float3x3(
        float3(0.8566271533f, 0.1373189729f, 0.1118982129f),
        float3(0.0951212405f, 0.7612419906f, 0.0767994186f),
        float3(0.0482516062f, 0.1014390365f, 0.8113023685f)
    );
    const float3x3 outset = float3x3(
        float3( 1.1271005818f, -0.1413297635f, -0.1413297635f),
        float3(-0.1106066431f,  1.1578237022f, -0.1106066431f),
        float3(-0.0164939387f, -0.0164939387f,  1.2519364066f)
    );
    const float3x3 to709 = float3x3(
        float3( 1.6605f, -0.1246f, -0.0182f),
        float3(-0.5876f,  1.1329f, -0.1006f),
        float3(-0.0728f, -0.0083f,  1.1187f)
    );

    float3 c = max(col * exposure, float3(0.0f));
    c = inset * (to2020 * c);
    c = clamp((log2(max(c, float3(1e-10f))) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    float3 x2 = c * c;
    float3 x4 = x2 * x2;
    c = 15.5f * x4 * x2 - 40.14f * x4 * c + 31.96f * x4
      - 6.868f * x2 * c + 0.4298f * x2 + 0.1191f * c - 0.00232f;
    c = clamp(to709 * (outset * c), 0.0f, 1.0f);
    // Subtle punchy contrast & alpine clarity
    float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    c = mix(float3(luma), c, 1.14f);
    return clamp(c, 0.0f, 1.0f);
}
