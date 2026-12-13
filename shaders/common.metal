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
// Shared High-Altitude Swiss Alps Atmosphere, Clouds, Environment & AgX HDR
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

inline float alps_cloud_fbm(float2 p) {
    float v = 0.0f;
    float a = 0.52f;
    const float2x2 rot = float2x2(0.80f, 0.60f, -0.60f, 0.80f);
    for (int i = 0; i < 4; i++) {
        v += a * alps_vnoise(p);
        p = rot * p * 2.05f + float2(11.3f, 7.1f);
        a *= 0.48f;
    }
    return v;
}

inline float alps_ign(float2 px, float frame) {
    return fract(52.9829189f * fract(0.06711056f * px.x + 0.00583715f * px.y + 0.7548777f * frame));
}

struct AtmoResult {
    float3 L;
    float3 T;
};

// Physical single-scattering Rayleigh + Mie alpine atmosphere (4-step fast, crisp dry 3000m Swiss air)
inline AtmoResult alps_atmo(float3 rd, float3 sd, float dist_m, float h0_m, float h1_m) {
    const float3 bR = float3(5.8e-6f, 13.8e-6f, 34.5e-6f);
    const float3 bM = float3(3.4e-6f, 3.0e-6f, 2.8e-6f);
    float mu = dot(rd, sd);
    float g = 0.78f;
    float pR = 0.0596831f * (1.0f + mu * mu);
    float pM = (1.0f - g * g) / (12.56637f * pow(max(1.0f + g * g - 2.0f * g * mu, 1e-3f), 1.5f));

    const int STEPS = 4;
    float ds = dist_m * 0.25f;
    float3 tau = float3(0.0f);
    float3 L = float3(0.0f);
    float inv_sy = 1.0f / max(sd.y, 0.22f);
    for (int i = 0; i < STEPS; i++) {
        float frac = (float(i) + 0.5f) * 0.25f;
        float h = max(0.0f, mix(h0_m, h1_m, frac));
        float r = exp(-h * (1.0f / 8500.0f));
        float m = exp(-h * (1.0f / 1250.0f));
        float3 b = bR * r + bM * m;
        float3 Ts = exp(-(bR * (8500.0f * r) + bM * (1250.0f * m)) * inv_sy);
        L += exp(-tau - b * (ds * 0.5f)) * Ts * (bR * (r * pR) + bM * (m * pM)) * ds;
        tau += b * ds;
    }
    return AtmoResult{ 24.0f * L, exp(-tau) };
}

inline float3 alps_sky_gradient(float3 rd, float3 sun_dir) {
    float y = clamp(rd.y, 0.0f, 1.0f);
    float D = (y > 0.012f) ? min(19500.0f / y, 78000.0f) : 78000.0f;
    AtmoResult a = alps_atmo(rd, sun_dir, D, 3000.0f, 3000.0f + y * D);
    float3 col = a.L;
    // Crisp azure alpine zenith & luminous sunlit horizon
    float zenith_boost = smoothstep(0.08f, 0.72f, y);
    col = mix(col, col * float3(0.74f, 0.90f, 1.24f), zenith_boost * 0.65f);
    float horiz = exp(-fabs(rd.y) * 8.0f);
    col = mix(col, float3(0.72f, 0.88f, 1.04f), horiz * 0.24f);
    float sun_dot = max(dot(rd, sun_dir), 0.0f);
    col += float3(1.0f, 0.93f, 0.80f) * (0.20f * pow(sun_dot, 20.0f));
    return col;
}

inline float3 alps_add_clouds_and_sun(float3 sky, float3 rd, float3 sun_dir, float sim_time, bool include_sun_disc) {
    float3 col = sky;
    if (rd.y > 0.015f) {
        float2 wind = float2(0.018f, 0.008f) * sim_time;
        float2 uv_hi = rd.xz / (rd.y + 0.26f) * 1.15f + wind * 0.55f + float2(3.2f, -1.7f);
        float cirrus = smoothstep(0.56f, 0.84f, alps_cloud_fbm(uv_hi)) * smoothstep(0.04f, 0.22f, rd.y) * 0.30f;
        col = mix(col, float3(1.05f, 1.06f, 1.08f), cirrus);

        float2 uv_c = rd.xz / (rd.y + 0.19f) * 1.45f + wind;
        float d0 = alps_cloud_fbm(uv_c);
        float dens = smoothstep(0.45f, 0.72f, d0) * smoothstep(0.02f, 0.13f, rd.y);
        if (dens > 0.004f) {
            float2 sun_step = normalize(sun_dir.xz + float2(1e-4f)) * 0.11f;
            float d_sun = alps_cloud_fbm(uv_c + sun_step);
            float lit_edge = clamp(0.58f + (d0 - d_sun) * 3.8f, 0.16f, 1.0f);
            float sun_dot = max(dot(rd, sun_dir), 0.0f);
            float silver = pow(sun_dot, 8.0f) * (1.0f - dens * 0.55f) * 0.65f;
            float3 cloud_bright = float3(1.18f, 1.14f, 1.08f) + float3(0.35f, 0.28f, 0.18f) * silver;
            float3 cloud_shadow = float3(0.44f, 0.55f, 0.72f);
            float3 cloud_col = mix(cloud_shadow, cloud_bright, lit_edge);
            cloud_col = mix(float3(0.76f, 0.86f, 0.96f), cloud_col, smoothstep(0.02f, 0.16f, rd.y));
            col = mix(col, cloud_col, clamp(dens * 0.92f, 0.0f, 0.94f));
        }
    }
    if (include_sun_disc) {
        float s = max(dot(rd, sun_dir), 0.0f);
        col += float3(1.0f, 0.96f, 0.86f) * (pow(s, 96.0f) * 0.55f + pow(s, 720.0f) * 4.5f);
    }
    return col;
}

// Shared Sky-Altitude 360 Swiss Alps Cubemap Reflection (real -Y Alps valley, zero fake pool bounce!)
inline float3 water_alpine_env(float3 rd, float3 sun_dir, float t, float rough,
                               texturecube<float, access::sample> alps_cube,
                               bool include_clouds) {
    constexpr sampler cube_samp(mag_filter::linear, min_filter::linear, mip_filter::linear);
    float mip = clamp(pow(clamp(rough, 0.0f, 1.0f), 0.72f) * 5.5f, 0.0f, 5.5f);
    float4 c = alps_cube.sample(cube_samp, rd, level(mip));
    float3 env = c.rgb;
    if (include_clouds && rd.y > 0.015f) {
        float cloud_vis = (1.0f - clamp(c.a, 0.0f, 1.0f)) * (1.0f - smoothstep(2.0f, 5.0f, mip));
        if (cloud_vis > 0.01f) {
            float3 sky_clouds = alps_add_clouds_and_sun(c.rgb, rd, sun_dir, t, false);
            env = mix(c.rgb, sky_clouds, cloud_vis);
        }
    }
    return env;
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

// Fast linear-to-sRGB approx (BGRA8Unorm drawable is non-_sRGB)
inline float3 linear_to_srgb(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    return mix(c * 12.92f, 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f, step(float3(0.0031308f), c));
}
