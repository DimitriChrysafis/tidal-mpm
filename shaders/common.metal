#pragma once
#include <metal_stdlib>
#include "shared_types.h"
using namespace metal;

inline uint2 pack_q(uint3 q, uint speed9) {
    return uint2(
        (q.x & 0x3FFFFu) | ((q.y & 0x3FFFu) << 18u),
        ((q.y >> 14u) & 15u) | ((q.z & 0x7FFFFu) << 4u) | ((speed9 & 511u) << 23u)
    );
}

inline uint3 unpack_q(uint2 p) {
    return uint3(
        p.x & 0x3FFFFu,
        (p.x >> 18u) | ((p.y & 15u) << 14u),
        (p.y >> 4u) & 0x7FFFFu
    );
}

inline float3 unpack_pos(uint2 p) {
    return float3(unpack_q(p)) * (1.0f / 1024.0f);
}

inline float unpack_speed(uint2 p) {
    return float(p.y >> 23u) * (1.0f / 89.25f);
}

inline uint encode_speed9(float speed) {
    return uint(clamp(round(speed * 89.25f), 0.0f, 511.0f));
}

inline uint3 quantize_pos(float3 position, uint pid, uint seed) {
    float3 t = clamp(position * 1024.0f, float3(0.0f), float3(262143.0f, 262143.0f, 524287.0f));
    float3 lo = floor(t);
    uint3 f = uint3((t - lo) * 1024.0f);
    uint h = (pid * 0x9e3779b9u) ^ seed;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    uint3 r = uint3(h & 1023u, (h >> 10u) & 1023u, (h >> 20u) & 1023u);
    return min(uint3(lo) + select(uint3(0u), uint3(1u), r < f), uint3(262143u, 262143u, 524287u));
}

inline uint3 pack_c_half_hw(half3 b0, half3 b1, half3 b2) {
    half3 m = max(abs(b0), max(abs(b1), abs(b2)));
    half max_b = max(m.x, max(m.y, m.z));
    bool valid = max_b >= 1e-4h;
    uint e16 = min((uint(as_type<ushort>(max_b)) + 0x03FFu) >> 10u, 29u);
    uint exp = valid ? (e16 + 114u) : 0u;
    half inv_h = valid ? as_type<half>(ushort((30u - e16) << 10u)) : 0.0h;
    half3 s0 = b0 * inv_h;
    half3 s1 = b1 * inv_h;
    half3 s2 = b2 * inv_h;
    uint c8_exp = (exp << 24u) | pack_half_to_snorm4x8(half4(0.0h, 0.0h, s2.z, 0.0h));
    uint w2 = pack_half_to_snorm4x8(half4(s0, s1.x));
    uint w3 = pack_half_to_snorm4x8(half4(s1.yz, s2.xy));
    return uint3(c8_exp, w2, w3);
}

inline uint4 pack_vel_cp(float3 vel, uint3 cp) {
    uint vxy = as_type<uint>(half2(half(vel.x), half(vel.y)));
    uint vz = uint(as_type<ushort>(half(vel.z)));
    return uint4(vxy, vz | cp.x, cp.y, cp.z);
}

struct VelCDataH {
    half3 vel;
    half3 c0, c1, c2;
};

inline VelCDataH unpack_vel_c_h(uint4 raw) {
    half2 vxy = as_type<half2>(raw.x);
    half vz = as_type<half>(ushort(raw.y));
    uint e = raw.y >> 24u;
    half scale = (e >= 113u) ? as_type<half>(ushort((e - 112u) << 10u)) : 0.0h;
    half c8 = unpack_snorm4x8_to_half(raw.y).z * scale;
    half4 a = unpack_snorm4x8_to_half(raw.z) * scale;
    half4 b = unpack_snorm4x8_to_half(raw.w) * scale;
    return { half3(vxy.x, vxy.y, vz), a.xyz, half3(a.w, b.xy), half3(b.zw, c8) };
}

inline float sd_box(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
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
inline half3 water_alpine_env_h(half3 rd, half rough,
                                texturecube<half, access::sample> alps_cube) {
    constexpr sampler cube_samp(mag_filter::linear, min_filter::linear, mip_filter::linear);
    half mip = clamp(pow(clamp(rough, 0.0h, 1.0h), 0.72h) * 6.5h, 0.0h, 6.5h);
    return alps_cube.sample(cube_samp, float3(rd), level(float(mip))).rgb;
}

inline half3 agx_tonemap_h(half3 col, half exposure) {
    const half3x3 m_in = half3x3(
        half3(0.5448121h, 0.1404193h, 0.0888171h),
        half3(0.3737974h, 0.7541078h, 0.1788598h),
        half3(0.0813810h, 0.1053967h, 0.7323154h)
    );
    const half3x3 m_out = half3x3(
        half3( 1.9648847h, -0.2993762h, -0.1644011h),
        half3(-0.8559474h,  1.3263981h, -0.2381997h),
        half3(-0.1088373h, -0.0270219h,  1.4025007h)
    );

    half3 c = max(col * exposure, half3(0.0h));
    c = m_in * c;
    c = clamp((log2(max(c, half3(1.7574e-4h))) + 12.47393h) * (1.0h / 16.5h), 0.0h, 1.0h);
    half3 t = c - 0.5h;
    c = (((((15.5h * t + 6.36h) * t - 10.265h) * t - 4.548h) * t + 2.42405h) * t + 1.7404h) * t + 0.291492h;
    c = clamp(m_out * c, 0.0h, 1.0h);
    half luma = dot(c, half3(0.2126h, 0.7152h, 0.0722h));
    return clamp(mix(half3(luma), c, 1.14h), 0.0h, 1.0h);
}
