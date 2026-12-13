#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

// =========================================================================
// Sunlit Minimalist Architectural Pool, Pillars & Infinity Studio Raymarcher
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
    float3 zenith  = float3(0.54f, 0.70f, 0.87f);
    float3 nadir   = float3(0.81f, 0.84f, 0.88f);
    float3 col = (t > 0.5f) ? mix(horizon, zenith, (t - 0.5f) * 2.0f)
                            : mix(nadir, horizon, t * 2.0f);
    float s = max(dot(rd, sun_dir), 0.0f);
    col += float3(1.0f, 0.98f, 0.93f) * (pow(s, 28.0f) * 0.22f + pow(s, 220.0f) * 0.55f);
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

// Scene SDF per demo:
// mat 0 = ceramic pool tile interior (or honed studio terrazzo in Demo 0)
// mat 1 = warm travertine rim & outer shell
// mat 2 = fluted travertine architectural columns (Demo 3)
// mat 3 = dark brushed bronze central fountain nozzle (Demo 3)
inline float2 scene_sdf(float3 p, int demo_id) {
    if (demo_id == int(DEMO_SPHERE_COLLISION)) {
        // Sleek low-profile architectural gallery plinth so mid-air colliding water spheres shine unobstructed
        float3 c_out = float3(POOL_CENTER_X, 7.0f, POOL_CENTER_Z);
        float3 h_out = float3(94.0f, 7.0f, 94.0f);
        float d_outer = sd_box(p - c_out, h_out) - 0.45f;

        float3 c_in = float3(POOL_CENTER_X, 16.0f, POOL_CENTER_Z);
        float3 h_in = float3(86.0f, 8.0f, 86.0f); // floor at Y = 8.0, low rim at Y = 14.0
        float d_cavity = sd_box(p - c_in, h_in);

        float d = max(d_outer, -d_cavity);
        bool is_floor = (p.y < 12.8f) &&
                        (fabs(p.x - POOL_CENTER_X) < 86.5f) &&
                        (fabs(p.z - POOL_CENTER_Z) < 86.5f);
        return float2(d, is_floor ? 0.0f : 1.0f);
    }

    // Full freestanding sunlit architectural swimming pool basin (Y in [0, 41], cavity Y >= 8)
    float3 c_out = float3(POOL_CENTER_X, 20.5f, POOL_CENTER_Z);
    float3 h_out = float3(90.0f, 20.5f, 90.0f);
    float d_outer = sd_box(p - c_out, h_out) - 0.55f;

    float3 c_in = float3(POOL_CENTER_X, 28.0f, POOL_CENTER_Z);
    float3 h_in = float3(82.0f, 20.0f, 82.0f);
    float d_cavity = sd_box(p - c_in, h_in);
    float d_basin = max(d_outer, -d_cavity);

    float d_lip_out = sd_box(p - float3(POOL_CENTER_X, 40.3f, POOL_CENTER_Z), float3(91.2f, 1.1f, 91.2f)) - 0.35f;
    float d_lip_in  = sd_box(p - float3(POOL_CENTER_X, 40.3f, POOL_CENTER_Z), float3(81.5f, 3.0f, 81.5f));
    float d_coping  = max(d_lip_out, -d_lip_in);

    float d = min(d_basin, d_coping);
    bool is_interior = (p.y < 39.2f) &&
                       (fabs(p.x - POOL_CENTER_X) < 82.8f) &&
                       (fabs(p.z - POOL_CENTER_Z) < 82.8f);
    float mat = is_interior ? 0.0f : 1.0f;

    if (demo_id == int(DEMO_FOUNTAIN_PILLARS)) {
        float3 q = float3(fabs(p.x - POOL_CENTER_X), p.y, fabs(p.z - POOL_CENTER_Z));
        float d_col = sd_cyl_y(q - float3(40.0f, 30.0f, 40.0f), 9.5f, 22.0f) - 0.5f;
        // Subtle architectural column capital & base rings
        float d_cap = sd_cyl_y(q - float3(40.0f, 51.8f, 40.0f), 11.2f, 1.3f) - 0.35f;
        float d_col_all = min(d_col, d_cap);
        if (d_col_all < d) {
            d = d_col_all;
            mat = 2.0f;
        }
        float d_noz = sd_cyl_y(p - float3(POOL_CENTER_X, 11.5f, POOL_CENTER_Z), 11.0f, 3.5f) - 0.4f;
        if (d_noz < d) {
            d = d_noz;
            mat = 3.0f;
        }
    }

    return float2(d, mat);
}

inline float3 scene_normal(float3 p, int demo_id) {
    const float e = 0.08f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    return normalize(
        k0 * scene_sdf(p + k0 * e, demo_id).x +
        k1 * scene_sdf(p + k1 * e, demo_id).x +
        k2 * scene_sdf(p + k2 * e, demo_id).x +
        k3 * scene_sdf(p + k3 * e, demo_id).x
    );
}

inline float scene_soft_shadow(float3 ro, float3 rd, int demo_id) {
    float max_y = (demo_id == int(DEMO_FOUNTAIN_PILLARS)) ? 56.0f : ((demo_id == int(DEMO_SPHERE_COLLISION)) ? 18.0f : 46.0f);
    float2 hit = intersect_box(ro, rd, float3(0.0f, 0.0f, 0.0f), float3(192.0f, max_y, 192.0f));
    if (hit.x >= hit.y || hit.y <= 1.0f || hit.x > 280.0f) return 1.0f;
    float res = 1.0f;
    float t = max(1.0f, hit.x);
    float tmax = min(280.0f, hit.y);
    for (int i = 0; i < 20; i++) {
        float h = scene_sdf(ro + rd * t, demo_id).x;
        if (h < 0.06f) return 0.34f;
        res = min(res, 7.5f * h / t);
        t += clamp(h, 1.2f, 22.0f);
        if (t > tmax) break;
    }
    return clamp(res, 0.34f, 1.0f);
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

    int demo_id = int(round(u.render_flags.z));
    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.62f, 0.45f, -0.64f));

    float box_top = (demo_id == int(DEMO_FOUNTAIN_PILLARS)) ? 55.0f : ((demo_id == int(DEMO_SPHERE_COLLISION)) ? 16.0f : 44.0f);
    float2 hb = intersect_box(ro, rd, float3(1.0f, 0.0f, 1.0f), float3(191.0f, box_top, 191.0f));
    float best_t = 1e5f;
    bool hit_geo = false;
    float hit_mat = 0.0f;

    if (hb.x < hb.y && hb.y > 0.0f) {
        float t = hb.x;
        for (int i = 0; i < 84; i++) {
            float2 h = scene_sdf(ro + rd * t, demo_id);
            if (h.x < 0.05f) {
                best_t = t;
                hit_geo = true;
                hit_mat = h.y;
                break;
            }
            t += h.x;
            if (t > hb.y) break;
        }
    }

    bool hit_floor = false;
    if (rd.y < -1e-4f) {
        float tf = (0.0f - ro.y) / rd.y;
        if (tf > 0.0f && tf < best_t && tf < 1600.0f) {
            best_t = tf;
            hit_geo = false;
            hit_floor = true;
        }
    }

    SceneFragOut out;
    if (!hit_geo && !hit_floor) {
        out.color = float4(studio_sky(rd, sun_dir), 1.0f);
        out.depth = 1.0f;
        return out;
    }

    float3 p = ro + rd * best_t;
    float3 col;
    if (hit_floor) {
        float3 sky = studio_sky(rd, sun_dir);
        float sh = scene_soft_shadow(p + float3(0.0f, 0.3f, 0.0f), sun_dir, demo_id);
        float3 lit = float3(0.88f, 0.90f, 0.93f) * (0.72f + 0.28f * sh);
        float fog = clamp(1.0f - exp(-best_t * 0.0013f), 0.0f, 0.92f);
        col = mix(lit, sky, fog);
    } else {
        float3 n = scene_normal(p, demo_id);
        float3 albedo;
        float spec_pow = 48.0f;
        float spec_amt = 0.20f;
        float env_amt  = 0.06f;

        if (hit_mat < 0.5f) {
            if (demo_id == int(DEMO_SPHERE_COLLISION)) {
                // Sleek architectural dark-slate terrazzo gallery basin so crystal water spheres refract dramatically
                float tile_sz = 16.0f;
                float2 cell_f = fract(p.xz / tile_sz);
                float seam = smoothstep(0.032f, 0.012f, min(min(cell_f.x, 1.0f - cell_f.x), min(cell_f.y, 1.0f - cell_f.y)));
                float r_cen = length(p.xz - float2(POOL_CENTER_X, POOL_CENTER_Z));
                float ring1 = smoothstep(1.2f, 0.45f, fabs(r_cen - 34.0f));
                float ring2 = smoothstep(1.0f, 0.35f, fabs(r_cen - 62.0f));
                float soft_drop = 1.0f - 0.24f * exp(-(r_cen * r_cen) / (44.0f * 44.0f));
                float3 stone = float3(0.46f, 0.51f, 0.57f) * soft_drop;
                float3 line_col = float3(0.66f, 0.71f, 0.77f);
                albedo = mix(stone, line_col, max(seam * 0.42f, max(ring1, ring2) * 0.48f));
                spec_pow = 84.0f;
                spec_amt = 0.28f;
                env_amt  = 0.12f;
            } else {
                // Crisp architectural swimming-pool ceramic mosaic tiles
                float tile_sz = 10.25f;
                float2 tuv = (fabs(n.y) > 0.6f) ? p.xz : ((fabs(n.x) > 0.6f) ? p.zy : p.xy);
                float2 cell_f = fract(tuv / tile_sz);
                float grout = smoothstep(0.045f, 0.018f, min(min(cell_f.x, 1.0f - cell_f.x), min(cell_f.y, 1.0f - cell_f.y)));
                float2 cid = floor(tuv / tile_sz);
                float shade_var = 0.95f + 0.07f * fract(sin(dot(cid, float2(12.9898f, 78.233f))) * 43758.5453f);
                float3 tile_col = float3(0.56f, 0.73f, 0.80f) * shade_var;
                float3 grout_col = float3(0.32f, 0.45f, 0.52f);
                albedo = mix(tile_col, grout_col, grout * 0.72f);
                if (fabs(n.y) > 0.6f) {
                    float2 dcen = fabs(p.xz - float2(POOL_CENTER_X, POOL_CENTER_Z));
                    float cross_mark = max(
                        smoothstep(2.0f, 1.2f, dcen.x) * smoothstep(14.0f, 12.0f, dcen.y),
                        smoothstep(2.0f, 1.2f, dcen.y) * smoothstep(14.0f, 12.0f, dcen.x)
                    );
                    albedo = mix(albedo, float3(0.18f, 0.35f, 0.46f), cross_mark * 0.50f);
                }
                spec_pow = 64.0f;
                spec_amt = 0.24f;
                env_amt  = 0.09f;
            }
        } else if (hit_mat < 1.5f) {
            // Warm architectural white travertine / limestone pool rim & outer shell
            float grain = 0.97f + 0.03f * sin(p.x * 0.18f + sin(p.z * 0.15f + p.y * 0.25f));
            albedo = float3(0.89f, 0.87f, 0.84f) * grain;
        } else if (hit_mat < 2.5f) {
            // Fluted warm Roman travertine columns (fluting strictly on vertical shaft, smooth honed top cap)
            float2 qxz = float2(fabs(p.x - POOL_CENTER_X) - 40.0f, fabs(p.z - POOL_CENTER_Z) - 40.0f);
            float ang = atan2(qxz.y, qxz.x);
            float side_mask = 1.0f - smoothstep(0.45f, 0.80f, fabs(n.y));
            float flute = 1.0f - side_mask * (0.045f - 0.045f * cos(ang * 16.0f));
            float veins = 0.97f + 0.03f * sin(p.y * 0.42f + sin(p.x * 0.14f + p.z * 0.14f));
            albedo = float3(0.89f, 0.85f, 0.79f) * flute * veins;
            spec_pow = 42.0f;
            spec_amt = 0.20f;
        } else {
            // Dark brushed patinated bronze central fountain nozzle (Demo 3)
            albedo = float3(0.24f, 0.22f, 0.19f);
            spec_pow = 96.0f;
            spec_amt = 0.55f;
            env_amt  = 0.18f;
        }

        float diff_a = max(dot(n, sun_dir), 0.0f);
        float diff_b = max(dot(n, fill_dir), 0.0f);
        float sh = (diff_a > 0.02f) ? scene_soft_shadow(p + n * 0.35f, sun_dir, demo_id) : 1.0f;
        float3 vdir = -rd;
        float3 h_vec = normalize(sun_dir + vdir);
        float spec = pow(max(dot(n, h_vec), 0.0f), spec_pow) * spec_amt * sh;
        float fres = pow(1.0f - max(dot(n, vdir), 0.0f), 4.0f);
        float3 env = studio_sky(reflect(rd, n), sun_dir);
        float3 lit = albedo * (float3(0.36f, 0.40f, 0.46f) + float3(1.0f, 0.98f, 0.94f) * diff_a * 0.82f * sh + float3(0.58f, 0.70f, 0.85f) * diff_b * 0.28f);
        col = mix(lit, env, env_amt + 0.12f * fres) + float3(1.0f, 0.98f, 0.95f) * spec;
    }

    float vz = (u.view * float4(p, 1.0f)).z;
    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    out.color = float4(col, 1.0f);
    out.depth = hw_depth;
    return out;
}

// =========================================================================
// Canonical 69,451-Triangle Stanford Bunny Sculptural PBR Mesh Shader
// =========================================================================

struct BunnyVsOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float3 world_normal;
};

vertex BunnyVsOut vs_bunny(
    uint vid [[vertex_id]],
    device const MeshVertex* verts [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    device const BunnyState* bunnies [[buffer(2)]]
) {
    MeshVertex v = verts[vid];
    BunnyState b = bunnies[0];
    float S = b.pos_scale.w;
    float3 world_pos = b.pos_scale.xyz + quat_rotate(b.quat, v.position.xyz * S);
    float3 world_nrm = normalize(quat_rotate(b.quat, v.normal.xyz));

    BunnyVsOut out;
    out.clip_pos = u.proj * u.view * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_nrm;
    return out;
}

fragment float4 fs_bunny(
    BunnyVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    float3 n = normalize(in.world_normal);
    float3 v = normalize(u.camera_pos_time.xyz - in.world_pos);
    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.60f, 0.48f, -0.62f));
    float light_int = u.light_params.x;

    int mat = int(round(u.render_flags.y));
    float3 albedo;
    float roughness;
    float metallic;

    if (mat == 1) {
        // Warm terracotta clay Stanford Bunny
        albedo = float3(0.84f, 0.42f, 0.28f);
        roughness = 0.36f;
        metallic = 0.03f;
    } else if (mat == 2) {
        // Polished bronze/gold sculptural Stanford Bunny
        albedo = float3(0.92f, 0.72f, 0.34f);
        roughness = 0.18f;
        metallic = 0.88f;
    } else if (mat == 3) {
        // Celadon jade ceramic Stanford Bunny
        albedo = float3(0.42f, 0.72f, 0.60f);
        roughness = 0.16f;
        metallic = 0.06f;
    } else {
        // Classic glossy glazed ivory/white porcelain Stanford Bunny
        albedo = float3(0.95f, 0.93f, 0.89f);
        roughness = 0.14f;
        metallic = 0.04f;
    }

    float wet = smoothstep(POOL_WATER_Y + 3.0f, POOL_WATER_Y - 2.0f, in.world_pos.y);
    roughness = mix(roughness, 0.08f, wet * 0.78f);
    albedo *= mix(1.0f, 0.88f, wet * 0.38f);

    float ndl = max(dot(n, sun_dir), 0.0f);
    float ndl_fill = max(dot(n, fill_dir), 0.0f);
    float ndv = max(dot(n, v), 0.001f);

    float3 h_sun = normalize(sun_dir + v);
    float shininess = mix(240.0f, 24.0f, roughness);
    float spec = pow(max(dot(n, h_sun), 0.0f), shininess) * mix(1.9f, 0.30f, roughness);

    float3 env = studio_sky(reflect(-v, n), sun_dir);
    float3 f0 = mix(float3(0.04f), albedo, metallic);
    float3 fres = f0 + (1.0f - f0) * pow(1.0f - ndv, 5.0f);

    float bounce = clamp(-n.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 water_bounce = float3(0.14f, 0.54f, 0.64f) * (0.28f * bounce);

    float3 diff = albedo * (1.0f - metallic) * (
        float3(0.35f, 0.40f, 0.46f)
        + float3(1.00f, 0.97f, 0.92f) * (ndl * 0.90f)
        + float3(0.58f, 0.70f, 0.86f) * (ndl_fill * 0.34f)
        + water_bounce
    );
    float3 spec_col = mix(float3(1.0f, 0.99f, 0.96f), albedo, metallic) * spec;
    float3 col = (diff + env * fres * mix(0.85f, 0.25f, roughness) + spec_col) * light_int;

    float peak = max(col.r, max(col.g, col.b));
    if (peak > 0.95f) {
        col *= (0.95f + (peak - 0.95f) / (1.0f + (peak - 0.95f) * 0.8f)) / peak;
    }
    return float4(col, 1.0f);
}
