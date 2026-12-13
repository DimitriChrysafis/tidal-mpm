#pragma once
#include <metal_stdlib>
#include "shared_types.h"
using namespace metal;

// =========================================================================
// Quaternion & 3D Transform Helpers (Hamilton q = (x, y, z, w))
// =========================================================================

inline float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 quat_inv_rotate(float4 q, float3 v) {
    float4 qi = float4(-q.xyz, q.w);
    return quat_rotate(qi, v);
}

inline float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

// =========================================================================
// Wave Paddle & Indoor River Flume Geometry
// =========================================================================

inline float wave_paddle_z(constant SimParams& p) {
    // Oscillating wave-maker wall near upstream end (Z = FLUME_MAX_Z)
    float base_wave = p.wave_amp * 4.5f * sin(p.sim_time * p.wave_freq);
    float rogue = p.rogue_wave * 9.5f * sin(p.rogue_wave * 3.14159265f);
    return FLUME_MAX_Z - 4.0f - base_wave - rogue;
}

// =========================================================================
// Exact Analytical 3DBenchy Hull + Superstructure SDF (Normalized L = 1.0)
// Boat frame O_B: x=starboard, y=up (waterline=0), z=bow (+0.5) / stern (-0.5)
// CG offset from O_B: c_b = (0, -0.025, -0.020) * L_s
// =========================================================================

constant float3 BENCHY_CG_OFFSET_NORM = float3(0.0f, -0.025f, -0.020f);
constant float3 BENCHY_PROP_HUB_NORM  = float3(0.0f, -0.100f, -0.605f);
constant float  BENCHY_PROP_R_NORM    = 0.098f;

inline float smoothstep01(float x) {
    float t = clamp(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Evaluate station half-beam b(z), keel y_k(z), sheer y_s(z) matching procedural mesh loft
inline float3 benchy_station(float z_in) {
    float z = clamp(z_in, -0.50f, 0.50f);
    constexpr float zs[8]  = { -0.50f, -0.40f, -0.20f,  0.00f,  0.20f,  0.35f,  0.45f,  0.50f };
    constexpr float bs[8]  = {  0.240f, 0.258f, 0.258f, 0.255f, 0.238f, 0.198f, 0.128f, 0.022f };
    constexpr float yks[8] = { -0.125f,-0.170f,-0.180f,-0.180f,-0.175f,-0.145f,-0.070f, 0.030f };
    constexpr float yss[8] = {  0.120f, 0.105f, 0.095f, 0.095f, 0.105f, 0.130f, 0.165f, 0.180f };

    int i = 0;
    for (int k = 0; k < 7; k++) {
        if (z >= zs[k]) i = k;
    }
    float t = (z - zs[i]) / max(zs[i + 1] - zs[i], 1e-5f);
    float s = smoothstep01(t);
    return float3(
        mix(bs[i],  bs[i + 1],  s),
        mix(yks[i], yks[i + 1], s),
        mix(yss[i], yss[i + 1], s)
    );
}

inline float benchy_deck_y(float ax, float b, float ys) {
    float r = clamp(ax / max(b, 0.02f), 0.0f, 1.0f);
    return (ys - 0.024f) + 0.024f * (r * r * r);
}

inline float sd_box(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}

inline float sd_cyl_y(float3 p, float r, float hh) {
    float2 d = float2(length(p.xz) - r, abs(p.y) - hh);
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));
}

inline float sd_cyl_z(float3 p, float r, float hh) {
    float2 d = float2(length(p.xy) - r, abs(p.z) - hh);
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));
}

// Signed distance in normalized boat coordinates (origin O_B), negative inside solid Benchy
inline float benchy_sdf_norm(float3 p) {
    // Quick bounding sphere check in normalized coords
    float3 bc = p - float3(0.0f, 0.14f, -0.06f);
    float bdist = length(bc) - 0.85f;
    if (bdist > 0.25f) return bdist;

    // 1. Watertight flared hull loft
    float3 st = benchy_station(p.z);
    float b = st.x;
    float yk = st.y;
    float ys = st.z;
    float yc = 0.5f * (yk + ys);
    float hc = 0.5f * (ys - yk) + 0.006f;

    float s_bow = smoothstep01((p.z - 0.16f) / 0.34f);
    float n_exp = 3.8f - 1.7f * s_bow;
    float up_frac = max(0.0f, (p.y - yc) / max(hc, 0.02f));
    float b_eff = max(0.022f, b * (1.0f + 0.10f * s_bow * up_frac * up_frac));

    float ax = abs(p.x);
    float ay = abs(p.y - yc);
    float nx = ax / b_eff;
    float ny = ay / hc;
    float fn = pow(max(nx, 1e-4f), n_exp) + pow(max(ny, 1e-4f), n_exp);
    float f_val = pow(fn, 1.0f / n_exp) - 1.0f;
    float phi_sec = f_val * min(b_eff, hc);

    float y_deck = benchy_deck_y(ax, b_eff, ys);
    float phi_hull = max(max(phi_sec, p.y - y_deck), max(-p.z - 0.50f, p.z - 0.50f));

    // 2. Superstructure boxes (cargo box, bridge cabin with angled windshield, roof, smokestack, stern box)
    float phi_cargo = sd_box(p - float3(0.0f, 0.115f, 0.19f), float3(0.168f, 0.080f, 0.120f)) - 0.008f;
    float phi_stern = sd_box(p - float3(0.0f, 0.110f, -0.370f), float3(0.172f, 0.075f, 0.085f)) - 0.008f;
    float phi_cab_box = sd_box(p - float3(0.0f, 0.175f, -0.090f), float3(0.192f, 0.125f, 0.120f));
    // Windshield slant plane: z <= 0.03 - 0.375*(y - 0.18)
    float ws_plane = ((p.z - 0.03f) + 0.375f * max(p.y - 0.18f, 0.0f)) * 0.936f;
    float phi_cabin = max(phi_cab_box, ws_plane);
    float phi_roof = sd_box(p - float3(0.0f, 0.318f, -0.090f), float3(0.222f, 0.018f, 0.165f)) - 0.006f;
    float phi_stack = sd_cyl_y(p - float3(0.0f, 0.465f, -0.105f), 0.080f, 0.155f);

    // 3. Stern prop shaft, rudder, and spinning prop disc
    float phi_shaft = sd_cyl_z(p - float3(0.0f, -0.100f, -0.545f), 0.022f, 0.062f);
    float phi_rudder = sd_box(p - float3(0.0f, -0.090f, -0.692f), float3(0.014f, 0.105f, 0.038f));

    float d = min(phi_hull, min(phi_cargo, phi_stern));
    d = min(d, min(phi_cabin, min(phi_roof, phi_stack)));
    d = min(d, min(phi_shaft, phi_rudder));
    return d;
}

inline float3 world_to_benchy_norm(float3 p_world, BoatState boat) {
    float L = boat.pos_scale.w;
    float3 cg_to_p = p_world - boat.pos_scale.xyz;
    float3 p_cg_local = quat_inv_rotate(boat.quat, cg_to_p);
    return p_cg_local / L + BENCHY_CG_OFFSET_NORM;
}

// World-space SDF (in grid cells) and outward unit normal for MPM coupling
inline float benchy_sdf_world(float3 p_world, BoatState boat) {
    float L = boat.pos_scale.w;
    float3 p_norm = world_to_benchy_norm(p_world, boat);
    return benchy_sdf_norm(p_norm) * L;
}

inline float3 benchy_normal_world(float3 p_world, BoatState boat) {
    float3 p_norm = world_to_benchy_norm(p_world, boat);
    const float e = 0.006f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    float3 n_loc = normalize(
        k0 * benchy_sdf_norm(p_norm + k0 * e) +
        k1 * benchy_sdf_norm(p_norm + k1 * e) +
        k2 * benchy_sdf_norm(p_norm + k2 * e) +
        k3 * benchy_sdf_norm(p_norm + k3 * e)
    );
    return quat_rotate(boat.quat, n_loc);
}

inline float3 benchy_point_velocity(float3 p_world, BoatState boat) {
    float3 r_world = p_world - boat.pos_scale.xyz;
    float3 omega_world = quat_rotate(boat.quat, boat.omega_prop.xyz);
    return boat.vel_throttle.xyz + cross(omega_world, r_world);
}
