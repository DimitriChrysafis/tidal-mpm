#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

// =========================================================================
// Fullscreen Studio Wave-Flume / River Basin Raymarcher & Cached Blit
// =========================================================================

struct FullscreenOut {
    float4 pos [[position]];
    float2 uv;
};

vertex FullscreenOut vs_fullscreen(uint vid [[vertex_id]]) {
    constexpr float2 verts[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f),
    };
    float2 p = verts[vid];
    FullscreenOut out;
    out.pos = float4(p, 0.0f, 1.0f);
    out.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    return out;
}

inline float3 rotated_sun_dir(float4 lp) {
    float3 base_sun = normalize(float3(0.45f, 0.78f, 0.42f));
    float ca = lp.z;
    float sa = lp.w;
    return normalize(float3(
        base_sun.x * ca - base_sun.z * sa,
        base_sun.y,
        base_sun.x * sa + base_sun.z * ca
    ));
}

inline float3 studio_sky(float3 rd, float3 sun_dir) {
    float t = clamp(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 horizon = float3(0.91f, 0.94f, 0.97f);
    float3 zenith  = float3(0.62f, 0.75f, 0.89f);
    float3 nadir   = float3(0.82f, 0.85f, 0.89f);
    float3 col = (t > 0.5f) ? mix(horizon, zenith, (t - 0.5f) * 2.0f)
                            : mix(nadir, horizon, t * 2.0f);
    float s = max(dot(rd, sun_dir), 0.0f);
    col += float3(1.0f, 0.98f, 0.94f) * (pow(s, 26.0f) * 0.22f + pow(s, 180.0f) * 0.48f);
    return col;
}

inline float2 intersect_box(float3 ro, float3 rd, float3 bmin, float3 bmax) {
    float3 inv = 1.0f / rd;
    float3 t0 = (bmin - ro) * inv;
    float3 t1 = (bmax - ro) * inv;
    float3 tsm = min(t0, t1);
    float3 tbg = max(t0, t1);
    float tmin = max(max(tsm.x, tsm.y), tsm.z);
    float tmax = min(min(tbg.x, tbg.y), tbg.z);
    return float2(max(tmin, 0.0f), tmax);
}

// Architectural indoor wave-flume / river basin SDF:
// mat 0 = slate riverbed deck, mat 1 = warm brushed concrete/wood outer plinth, mat 2 = upstream wave-maker paddle
inline float2 flume_sdf(float3 p, float paddle_z) {
    // Main basin floor slab (Y in [2.5, 10.0], X in [19, 149], Z in [15, 241])
    float3 floor_c = float3(FLUME_CENTER_X, 6.25f, 128.0f);
    float3 floor_h = float3(65.0f, 3.75f, 113.0f);
    float d_floor = sd_box(p - floor_c, floor_h) - 0.45f;

    // Low sleek outer curbs on port & starboard (keep low Y <= 15 so cutaway waves & Benchy's hull/prop are clearly visible!)
    float3 side_l = float3(FLUME_MIN_X - 2.6f, 11.2f, 128.0f);
    float3 side_r = float3(FLUME_MAX_X + 2.6f, 11.2f, 128.0f);
    float3 side_h = float3(2.4f, 4.0f, 113.0f);
    float d_curb_l = sd_box(p - side_l, side_h) - 0.35f;
    float d_curb_r = sd_box(p - side_r, side_h) - 0.35f;
    float d_curb = min(d_curb_l, d_curb_r);

    // Upstream containment bulkhead behind wave paddle
    float d_back = sd_box(p - float3(FLUME_CENTER_X, 24.0f, FLUME_MAX_Z + 4.5f), float3(65.0f, 18.0f, 3.0f)) - 0.5f;

    // Oscillating upstream wave-maker paddle + actuator rails
    float d_paddle = sd_box(p - float3(FLUME_CENTER_X, 25.5f, paddle_z + 1.8f), float3(58.8f, 15.2f, 1.5f)) - 0.35f;
    float d_rod_l  = sd_cyl_z(p - float3(FLUME_CENTER_X - 30.0f, 29.0f, paddle_z + 6.5f), 1.4f, 5.5f);
    float d_rod_r  = sd_cyl_z(p - float3(FLUME_CENTER_X + 30.0f, 29.0f, paddle_z + 6.5f), 1.4f, 5.5f);
    float d_mech = min(d_paddle, min(d_rod_l, d_rod_r));

    float2 res = float2(d_floor, 0.0f);
    float d_trim = min(d_curb, d_back);
    if (d_trim < res.x) res = float2(d_trim, 1.0f);
    if (d_mech < res.x) res = float2(d_mech, 2.0f);
    return res;
}

inline float3 flume_normal(float3 p, float paddle_z) {
    const float e = 0.08f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    return normalize(
        k0 * flume_sdf(p + k0 * e, paddle_z).x +
        k1 * flume_sdf(p + k1 * e, paddle_z).x +
        k2 * flume_sdf(p + k2 * e, paddle_z).x +
        k3 * flume_sdf(p + k3 * e, paddle_z).x
    );
}

inline float flume_soft_shadow(float3 ro, float3 rd, float paddle_z) {
    float2 hit = intersect_box(ro, rd, float3(15.0f, 0.0f, 10.0f), float3(155.0f, 50.0f, 250.0f));
    if (hit.x >= hit.y || hit.y <= 1.0f || hit.x > 260.0f) return 1.0f;
    float res = 1.0f;
    float t = max(1.0f, hit.x);
    float tmax = min(260.0f, hit.y);
    for (int i = 0; i < 16; i++) {
        float h = flume_sdf(ro + rd * t, paddle_z).x;
        if (h < 0.06f) return 0.36f;
        res = min(res, 7.0f * h / t);
        t += clamp(h, 1.4f, 20.0f);
        if (t > tmax) break;
    }
    return clamp(res, 0.36f, 1.0f);
}

struct SceneFragOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment SceneFragOut fs_scene_opaque(
    FullscreenOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]]
) {
    float2 ndc = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f);
    float4 clip_near = u.inv_proj * float4(ndc, 0.0f, 1.0f);
    float3 view_dir = normalize(clip_near.xyz / clip_near.w);
    float3 ro = u.inv_view[3].xyz;
    float3 rd = normalize((u.inv_view * float4(view_dir, 0.0f)).xyz);

    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.62f, 0.45f, -0.64f));
    float paddle_z = u.wave_visual.x;

    float2 hb = intersect_box(ro, rd, float3(16.0f, 0.5f, 12.0f), float3(152.0f, 48.0f, 248.0f));
    float best_t = 1e5f;
    bool hit_flume = false;
    float hit_mat = 0.0f;

    if (hb.x < hb.y && hb.y > 0.0f) {
        float t = hb.x;
        for (int i = 0; i < 64; i++) {
            float2 h = flume_sdf(ro + rd * t, paddle_z);
            if (h.x < 0.05f) {
                best_t = t;
                hit_flume = true;
                hit_mat = h.y;
                break;
            }
            t += h.x;
            if (t > hb.y) break;
        }
    }

    // Minimalist sunlit studio floor at Y = 0
    bool hit_floor = false;
    if (rd.y < -1e-4f) {
        float tf = (0.0f - ro.y) / rd.y;
        if (tf > 0.0f && tf < best_t && tf < 1400.0f) {
            best_t = tf;
            hit_flume = false;
            hit_floor = true;
        }
    }

    SceneFragOut out;
    if (!hit_flume && !hit_floor) {
        out.color = float4(studio_sky(rd, sun_dir), 1.0f);
        out.depth = 1.0f;
        return out;
    }

    float3 p = ro + rd * best_t;
    float3 col;
    if (hit_floor) {
        float3 sky = studio_sky(rd, sun_dir);
        float sh = flume_soft_shadow(p + float3(0.0f, 0.3f, 0.0f), sun_dir, paddle_z);
        float3 lit = float3(0.89f, 0.91f, 0.94f) * (0.72f + 0.28f * sh);
        float fog = clamp(1.0f - exp(-best_t * 0.0014f), 0.0f, 0.92f);
        col = mix(lit, sky, fog);
    } else {
        float3 n = flume_normal(p, paddle_z);
        float3 albedo;
        float metallic = 0.08f;

        if (hit_mat < 0.5f) {
            // Architectural slate wave-tank bed with subtle hydrodynamic gauge stripes (looks awesome through refracted water!)
            float3 base = float3(0.24f, 0.28f, 0.34f);
            float stripe_x = smoothstep(0.92f, 0.98f, abs(cos((p.x - FLUME_CENTER_X) * 0.1570796f)));
            float stripe_z = smoothstep(0.95f, 0.99f, abs(cos((p.z - FLUME_CENTER_Z) * 0.1570796f)));
            float center_line = smoothstep(1.2f, 0.3f, abs(p.x - FLUME_CENTER_X));
            albedo = mix(base, float3(0.35f, 0.42f, 0.49f), clamp(stripe_x * 0.35f + stripe_z * 0.25f + center_line * 0.40f, 0.0f, 0.55f));
            metallic = 0.08f;
        } else if (hit_mat < 1.5f) {
            // Warm architectural concrete / sandstone tank rim
            float grain = 0.97f + 0.03f * sin(p.z * 0.25f + sin(p.x * 0.35f));
            albedo = float3(0.82f, 0.80f, 0.77f) * grain;
            metallic = 0.05f;
        } else {
            // Brushed aluminum & teal wave-maker paddle
            float ribs = 0.92f + 0.08f * sin(p.x * 0.7f);
            albedo = mix(float3(0.45f, 0.54f, 0.62f), float3(0.20f, 0.58f, 0.66f), smoothstep(22.0f, 36.0f, p.y)) * ribs;
            metallic = 0.42f;
        }

        float diff_a = max(dot(n, sun_dir), 0.0f);
        float diff_b = max(dot(n, fill_dir), 0.0f);
        float sh = (diff_a > 0.02f) ? flume_soft_shadow(p + n * 0.35f, sun_dir, paddle_z) : 1.0f;
        float3 vdir = -rd;
        float3 h_vec = normalize(sun_dir + vdir);
        float spec = pow(max(dot(n, h_vec), 0.0f), mix(36.0f, 96.0f, metallic)) * mix(0.18f, 0.85f, metallic) * sh;
        float fres = pow(1.0f - max(dot(n, vdir), 0.0f), 4.0f);
        float3 env = studio_sky(reflect(rd, n), sun_dir);
        float3 lit = albedo * (float3(0.36f, 0.40f, 0.46f) + float3(1.0f, 0.98f, 0.94f) * diff_a * 0.82f * sh + float3(0.58f, 0.70f, 0.85f) * diff_b * 0.28f);
        col = mix(lit, env, mix(0.03f + 0.10f * fres, 0.32f + 0.35f * fres, metallic)) + float3(1.0f, 0.98f, 0.95f) * spec;
    }

    float vz = (u.view * float4(p, 1.0f)).z;
    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    out.color = float4(col, 1.0f);
    out.depth = hw_depth;
    return out;
}

// =========================================================================
// 3DBenchy + Spinning 3-Blade Brass Propeller + Steering Rudder PBR Shader
// =========================================================================

struct BenchyVsOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 local_pos;
    float mat_id;
};

vertex BenchyVsOut vs_benchy(
    uint vid [[vertex_id]],
    device const BenchyVertex* verts [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    device const BoatState* boats [[buffer(2)]]
) {
    BenchyVertex v = verts[vid];
    BoatState boat = boats[0];

    float3 pos_n = v.position;
    float3 nrm_n = v.normal;

    // Animate spinning 3-blade brass propeller & shaft about shaft centerline (0, -0.100, -0.605)
    if (v.part_group > 0.5f && v.part_group < 1.5f) {
        float ang = boat.omega_prop.w;
        float c = cos(ang);
        float s = sin(ang);
        float3 hub = BENCHY_PROP_HUB_NORM;
        float3 r = pos_n - hub;
        pos_n = hub + float3(r.x * c - r.y * s, r.x * s + r.y * c, r.z);
        nrm_n = float3(nrm_n.x * c - nrm_n.y * s, nrm_n.x * s + nrm_n.y * c, nrm_n.z);
    }
    // Animate steering rudder deflection about vertical stock axis (0, y, -0.668)
    else if (v.part_group > 1.5f) {
        float dr = boat.rudder_ctrl.x;
        float c = cos(dr);
        float s = sin(dr);
        float3 piv = float3(0.0f, 0.0f, -0.668f);
        float3 r = pos_n - piv;
        pos_n = piv + float3(r.x * c + r.z * s, r.y, -r.x * s + r.z * c);
        nrm_n = float3(nrm_n.x * c + nrm_n.z * s, nrm_n.y, -nrm_n.x * s + nrm_n.z * c);
    }

    float L = boat.pos_scale.w;
    float3 p_cg = (pos_n - BENCHY_CG_OFFSET_NORM) * L;
    float3 world_pos = boat.pos_scale.xyz + quat_rotate(boat.quat, p_cg);
    float3 world_nrm = normalize(quat_rotate(boat.quat, nrm_n));

    BenchyVsOut out;
    out.clip_pos = u.proj * u.view * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_nrm;
    out.local_pos = pos_n;
    out.mat_id = v.mat_id;
    return out;
}

fragment float4 fs_benchy(
    BenchyVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    float3 n = normalize(in.world_normal);
    float3 v = normalize(u.camera_pos_time.xyz - in.world_pos);
    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.60f, 0.48f, -0.62f));
    float light_int = u.light_params.x;

    int mid = int(round(in.mat_id));

    // Subtle 3D-printed FDM horizontal layer-line micro-texture on the printed plastic parts!
    float layer_wave = sin(in.local_pos.y * 340.0f);
    float layer_shade = 1.0f + 0.022f * layer_wave;

    float3 albedo;
    float roughness;
    float metallic;

    if (mid == 0) {
        // Iconic 3DBenchy hull color (mode 0 = classic coral-terracotta tugboat, mode 1 = filament cyan-blue, mode 2 = sunset yellow)
        int cm = int(round(u.wave_visual.w));
        if (cm == 1)      albedo = float3(0.14f, 0.56f, 0.88f) * layer_shade;
        else if (cm == 2) albedo = float3(0.95f, 0.72f, 0.14f) * layer_shade;
        else              albedo = float3(0.88f, 0.34f, 0.20f) * layer_shade;
        roughness = 0.34f;
        metallic = 0.04f;
    } else if (mid == 1) {
        // Crisp nautical white filament deck, cargo box, cabin walls & smokestack shaft
        albedo = float3(0.94f, 0.93f, 0.90f) * layer_shade;
        roughness = 0.38f;
        metallic = 0.02f;
    } else if (mid == 2) {
        // Dark nautical navy/slate roof, reflective windshield glass, doorways & chimney bore
        albedo = float3(0.11f, 0.14f, 0.19f);
        roughness = 0.18f;
        metallic = 0.18f;
    } else if (mid == 3) {
        // Polished marine brass spinning 3-blade propeller!
        albedo = float3(0.92f, 0.70f, 0.24f);
        roughness = 0.18f;
        metallic = 0.88f;
    } else {
        // Brushed stainless steel prop shaft & rudder stock
        albedo = float3(0.66f, 0.70f, 0.74f);
        roughness = 0.24f;
        metallic = 0.80f;
    }

    // Subtle wetness sheen near/below waterline (y < 0.04 in Benchy local coords)
    float wet = smoothstep(0.06f, -0.04f, in.local_pos.y);
    roughness = mix(roughness, 0.12f, wet * 0.75f);
    albedo *= mix(1.0f, 0.82f, wet * 0.5f);

    float ndl = max(dot(n, sun_dir), 0.0f);
    float ndl_fill = max(dot(n, fill_dir), 0.0f);
    float ndv = max(dot(n, v), 0.001f);

    float3 h_sun = normalize(sun_dir + v);
    float shininess = mix(180.0f, 18.0f, roughness);
    float spec = pow(max(dot(n, h_sun), 0.0f), shininess) * mix(1.8f, 0.25f, roughness);

    float3 refl = reflect(-v, n);
    float3 env = studio_sky(refl, sun_dir);
    float3 f0 = mix(float3(0.04f), albedo, metallic);
    float3 fres = f0 + (1.0f - f0) * pow(1.0f - ndv, 5.0f);

    // Subtle waterline upward aqua bounce light reflecting off the river surface onto Benchy's flared hull!
    float bounce = clamp(-n.y * 0.5f + 0.5f, 0.0f, 1.0f) * smoothstep(0.35f, -0.10f, in.local_pos.y);
    float3 water_bounce = float3(0.10f, 0.44f, 0.54f) * (0.28f * bounce);

    float3 diff = albedo * (1.0f - metallic) * (
        float3(0.34f, 0.39f, 0.46f)
        + float3(1.00f, 0.97f, 0.92f) * (ndl * 0.92f)
        + float3(0.58f, 0.70f, 0.86f) * (ndl_fill * 0.34f)
        + water_bounce
    );
    float3 spec_col = mix(float3(1.0f, 0.98f, 0.95f), albedo, metallic) * spec;
    float3 col = (diff + env * fres * mix(0.85f, 0.25f, roughness) + spec_col) * light_int;

    // Clean filmic roll-off
    float peak = max(col.r, max(col.g, col.b));
    if (peak > 0.95f) {
        col *= (0.95f + (peak - 0.95f) / (1.0f + (peak - 0.95f) * 0.8f)) / peak;
    }
    return float4(col, 1.0f);
}
