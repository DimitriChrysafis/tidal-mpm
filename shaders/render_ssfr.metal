#include <metal_stdlib>
#include "shared_types.h"
using namespace metal;

inline float fluid_splat_radius(constant RenderUniforms& u) {
    return max(0.78f, u.half_size * 1.48f);
}

inline float linearize_depth(float hw_depth, constant RenderUniforms& u) {
    if (hw_depth >= 0.999999f) return 4000.0f;
    return u.proj[3][2] / (hw_depth + u.proj[2][2]);
}

inline float3 view_pos_from_depth(float2 uv, float d, constant RenderUniforms& u) {
    float ndc_x = uv.x * 2.0f - 1.0f;
    float ndc_y = 1.0f - uv.y * 2.0f;
    return float3(ndc_x * d / u.proj[0][0], ndc_y * d / u.proj[1][1], -d);
}

inline float fast_gauss(float x) {
    return 1.0f / (1.0f + x + 0.5f * x * x);
}

// =========================================================================
// 1. Fluid Surface Depth + Speed Splat (rg32float, clipped by BG scene)
// =========================================================================

struct FluidDepthVsOut {
    float4 clip_pos [[position]];
    float2 uv;
    float view_z [[flat]];
    float speed_norm [[flat]];
};

struct FluidDepthFsOut {
    float2 depth_speed [[color(0)]];
    float depth [[depth(any)]];
};

vertex FluidDepthVsOut vs_fluid_depth(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    constexpr float2 corners[4] = {
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2(-1.0f,  1.0f),
    };
    VisibleInstance inst = visible[iid];
    float2 c = corners[vid];
    float r = fluid_splat_radius(u);
    FluidDepthVsOut out;
    out.clip_pos = u.proj * float4(inst.view_position + float3(c * r, 0.0f), 1.0f);
    out.uv = c;
    out.view_z = inst.view_position.z;
    out.speed_norm = float((inst.packed_color_rim >> 24u) & 0xFFu) * (1.0f / 255.0f);
    return out;
}

fragment FluidDepthFsOut fs_fluid_depth(
    FluidDepthVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(0)]]
) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 1.0f) discard_fragment();
    float nz = sqrt(1.0f - r2);
    float r = fluid_splat_radius(u);
    float vz = in.view_z + nz * r;
    if (vz >= -0.25f) discard_fragment();

    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    uint2 pix = uint2(in.clip_pos.xy);
    float bg_hw = bg_depth_tex.read(pix);
    if (hw_depth >= bg_hw) discard_fragment();

    FluidDepthFsOut out;
    out.depth_speed = float2(-vz, in.speed_norm);
    out.depth = hw_depth;
    return out;
}

// =========================================================================
// 2. Half-Res Additive Thickness Splat (r16float)
// =========================================================================

struct ThickVsOut {
    float4 clip_pos [[position]];
    float2 uv;
    float view_z [[flat]];
};

vertex ThickVsOut vs_fluid_thick(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    constexpr float2 corners[4] = {
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2(-1.0f,  1.0f),
    };
    VisibleInstance inst = visible[iid];
    float2 c = corners[vid];
    float r = fluid_splat_radius(u) * 1.28f;
    ThickVsOut out;
    out.clip_pos = u.proj * float4(inst.view_position + float3(c * r, 0.0f), 1.0f);
    out.uv = c;
    out.view_z = inst.view_position.z;
    return out;
}

fragment float fs_fluid_thick(
    ThickVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(0)]]
) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 1.0f) discard_fragment();
    float r = fluid_splat_radius(u);
    float vz = in.view_z + sqrt(1.0f - r2) * r;
    if (vz >= -0.25f) discard_fragment();

    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    uint2 dims = uint2(bg_depth_tex.get_width(), bg_depth_tex.get_height());
    uint2 bg_pix = min(uint2(in.clip_pos.xy) * 2u, dims - 1u);
    if (hw_depth >= bg_depth_tex.read(bg_pix)) discard_fragment();

    float f = 1.0f - r2;
    return f * f * r * 0.46f;
}

// =========================================================================
// 3. Cinema-Smooth Native Metal Compute Narrow-Range Depth Filter (16x16)
//    Runs H2 -> V2 -> H1 -> V1 with 1-tap early out on empty background pixels
// =========================================================================

inline void narrow_range_compute(
    uint2 gid,
    int2 dir,
    bool coarse,
    texture2d<float, access::read> src_tex,
    texture2d<float, access::write> dst_tex,
    constant RenderUniforms& u
) {
    uint2 dims = uint2(src_tex.get_width(), src_tex.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    float2 c = src_tex.read(gid).rg;
    float d0 = c.x;
    if (d0 > 9e4f) {
        dst_tex.write(float4(1e5f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    int2 pix = int2(gid);
    int2 max_p = int2(dims) - 1;
    float r_world = fluid_splat_radius(u);
    float px_r = clamp(u.proj[1][1] * r_world / (d0 * u.texel_size.y * 2.0f), 1.0f, 20.0f);

    int stride = coarse ? clamp(int(round(px_r * 0.50f)), 1, 6) : 1;
    int taps   = coarse ? 5 : 4;
    float thr  = r_world * (coarse ? 2.95f : 2.50f);
    float sig  = r_world * (coarse ? 1.48f : 1.20f);
    float inv_2sr2 = 0.5f / (sig * sig);
    float inv_2ss2 = 0.5f / (float(taps * taps) * 0.40f);

    float sum_d = d0;
    float sum_s = c.y;
    float sum_w = 1.0f;

    for (int i = 1; i <= taps; i++) {
        int2 off = dir * (i * stride);
        float ws = fast_gauss(float(i * i) * inv_2ss2);

        uint2 qp = uint2(clamp(pix + off, int2(0), max_p));
        float2 sp = src_tex.read(qp).rg;
        if (sp.x < 9e4f) {
            float dp = sp.x - d0;
            if (fabs(dp) < thr) {
                float w = ws * fast_gauss(dp * dp * inv_2sr2);
                sum_d += sp.x * w;
                sum_s += sp.y * w;
                sum_w += w;
            }
        }

        uint2 qn = uint2(clamp(pix - off, int2(0), max_p));
        float2 sn = src_tex.read(qn).rg;
        if (sn.x < 9e4f) {
            float dn = sn.x - d0;
            if (fabs(dn) < thr) {
                float w = ws * fast_gauss(dn * dn * inv_2sr2);
                sum_d += sn.x * w;
                sum_s += sn.y * w;
                sum_w += w;
            }
        }
    }

    float inv_w = 1.0f / sum_w;
    dst_tex.write(float4(sum_d * inv_w, sum_s * inv_w, 0.0f, 0.0f), gid);
}

kernel void ssfr_smooth_h2(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(1, 0), true, src, dst, u); }

kernel void ssfr_smooth_v2(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(0, 1), true, src, dst, u); }

kernel void ssfr_smooth_h1(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(1, 0), false, src, dst, u); }

kernel void ssfr_smooth_v1(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(0, 1), false, src, dst, u); }

// Fast separable Gaussian blur on half-res thickness texture (eliminates particle-overlap mottling!)
inline void thick_blur_compute(
    uint2 gid,
    int2 dir,
    texture2d<float, access::read> src_tex,
    texture2d<float, access::write> dst_tex
) {
    uint2 dims = uint2(src_tex.get_width(), src_tex.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    float c = src_tex.read(gid).r;
    if (c <= 1e-4f) {
        // Still allow gentle 1-tap bleed check? No, keep silhouettes razor crisp!
        dst_tex.write(float4(0.0f), gid);
        return;
    }

    int2 pix = int2(gid);
    int2 max_p = int2(dims) - 1;
    constexpr float weights[6] = { 1.0f, 0.92f, 0.72f, 0.48f, 0.27f, 0.13f };
    float sum_v = c;
    float sum_w = 1.0f;
    for (int i = 1; i <= 5; i++) {
        int2 off = dir * (i * 2);
        float w = weights[i];
        float vp = src_tex.read(uint2(clamp(pix + off, int2(0), max_p))).r;
        if (vp > 1e-4f) { sum_v += vp * w; sum_w += w; }
        float vn = src_tex.read(uint2(clamp(pix - off, int2(0), max_p))).r;
        if (vn > 1e-4f) { sum_v += vn * w; sum_w += w; }
    }
    dst_tex.write(float4(sum_v / sum_w, 0.0f, 0.0f, 0.0f), gid);
}

kernel void ssfr_thick_blur_h(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) { thick_blur_compute(gid, int2(1, 0), src, dst); }

kernel void ssfr_thick_blur_v(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) { thick_blur_compute(gid, int2(0, 1), src, dst); }

// =========================================================================
// 4. Photorealistic Cinema Water Composite
//    High-Contrast Studio Softbox HDRI + Crystal Glass Refraction & Dispersion
//    + Physical Beer-Lambert Absorption + Sunlit Caustics + Natural Foam
// =========================================================================

struct SsfrVsOut {
    float4 pos [[position]];
    float2 uv;
};

vertex SsfrVsOut vs_ssfr_fullscreen(uint vid [[vertex_id]]) {
    constexpr float2 verts[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f),
    };
    float2 p = verts[vid];
    SsfrVsOut out;
    out.pos = float4(p, 0.0f, 1.0f);
    out.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    return out;
}

inline float hash21(float2 p) {
    float3 p3 = fract(float3(p.x, p.y, p.x) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float vnoise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(
        mix(hash21(i), hash21(i + float2(1.0f, 0.0f)), u.x),
        mix(hash21(i + float2(0.0f, 1.0f)), hash21(i + float2(1.0f, 1.0f)), u.x),
        u.y
    );
}

inline float foam_streaks(float2 p) {
    float n1 = vnoise2(p);
    float2 warp = float2((n1 - 0.5f) * 1.4f, (vnoise2(p * 0.7f + float2(4.2f, 11.8f)) - 0.5f) * 1.2f);
    float2 q = p + warp;
    float streak = vnoise2(float2(q.x * 1.85f, q.y * 0.65f));
    float fine = vnoise2(float2(q.x * 3.6f - q.y * 1.4f, q.x * 1.4f + q.y * 2.8f) + float2(9.3f, 17.1f));
    return streak * 0.62f + fine * 0.38f;
}

inline float3 capillary_ripple_grad(float3 wp, float t) {
    float2 p = wp.xz;
    float2 k1 = float2(0.32f,  0.44f);
    float2 k2 = float2(-0.62f, 0.50f);
    float2 k3 = float2(0.88f, -0.76f);

    float2 g = k1 * (cos(dot(p, k1) + t * 1.3f) * 0.32f)
             + k2 * (cos(dot(p, k2) - t * 2.0f) * 0.22f)
             + k3 * (cos(dot(p, k3) + t * 2.7f) * 0.14f);
    return float3(g.x, 0.0f, g.y);
}

inline float water_caustics(float3 bg_wp, float t) {
    float2 p = bg_wp.xz;
    float2 p1 = p * 0.24f;
    float w1 = sin(p1.x * 1.35f + sin(p1.y * 1.15f + t * 1.3f))
             * cos(p1.y * 1.25f + cos(p1.x * 0.95f - t * 1.1f));
    float2 p2 = float2(p.x * 0.72f - p.y * 0.69f, p.x * 0.69f + p.y * 0.72f) * 0.38f + float2(t * 0.25f, -t * 0.35f);
    float w2 = sin(p2.x * 1.42f + cos(p2.y * 1.32f - t * 1.4f))
             * cos(p2.y * 1.18f + sin(p2.x * 1.22f + t * 1.2f));
    float ridge = 1.0f - fabs(w1 + w2) * 0.60f;
    return pow(clamp(ridge, 0.0f, 1.0f), 5.4f);
}

// High-contrast Cinema Studio Softbox + Architectural Skylight HDRI reflection environment
inline float3 water_studio_env(float3 rd, float3 sun_dir) {
    // Rich sky dome with realistic horizon contrast band (creates unmistakable liquid-glass reflections)
    float up = clamp(rd.y, 0.0f, 1.0f);
    float3 sky_horiz = float3(0.88f, 0.94f, 0.99f);
    float3 sky_zen   = float3(0.32f, 0.56f, 0.84f);
    float3 sky_col   = mix(sky_horiz, sky_zen, pow(up, 0.62f));

    // Architectural horizon shadow band just around rd.y ~ [-0.14, +0.06]
    float horiz_band = exp(-pow((rd.y + 0.03f) * 8.5f, 2.0f));
    float3 arch_dark = float3(0.24f, 0.34f, 0.44f);
    float3 env = mix(sky_col, arch_dark, horiz_band * 0.52f);

    // Lower hemisphere studio floor / pool reflection bounce
    if (rd.y < 0.0f) {
        float down = clamp(-rd.y, 0.0f, 1.0f);
        float3 floor_bounce = mix(float3(0.30f, 0.44f, 0.54f), float3(0.62f, 0.72f, 0.80f), pow(down, 0.7f));
        env = mix(env, floor_bounce, smoothstep(0.0f, 0.22f, down));
    }

    // Crisp overhead architectural skylight softbox panels (studio glossy liquid highlights!)
    if (rd.y > 0.22f) {
        float2 sky_uv = rd.xz / max(rd.y, 0.25f);
        float p1 = smoothstep(0.42f, 0.30f, fabs(sky_uv.x - 0.58f)) * smoothstep(0.85f, 0.70f, fabs(sky_uv.y));
        float p2 = smoothstep(0.42f, 0.30f, fabs(sky_uv.x + 0.62f)) * smoothstep(0.85f, 0.70f, fabs(sky_uv.y));
        float panel = max(p1, p2) * smoothstep(0.22f, 0.45f, rd.y);
        env += float3(1.18f, 1.22f, 1.26f) * (panel * 0.58f);
    }

    // Bright crisp sun disk + warm atmospheric aureole
    float s = max(dot(rd, sun_dir), 0.0f);
    env += float3(1.0f, 0.97f, 0.90f) * (pow(s, 24.0f) * 0.32f + pow(s, 260.0f) * 1.95f);
    return env;
}

inline float3 aces_filmic(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

fragment float4 fs_ssfr_composite(
    SsfrVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<float, access::read> fluid_tex [[texture(0)]],
    texture2d<float, access::sample> bg_color_tex [[texture(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(2)]],
    texture2d<float, access::sample> thick_tex [[texture(3)]]
) {
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    uint2 pix = uint2(in.pos.xy);
    uint2 dims = uint2(fluid_tex.get_width(), fluid_tex.get_height());
    int2 max_p = int2(dims) - 1;
    int2 ipix = int2(pix);

    float3 bg_unrefracted = bg_color_tex.sample(lin_samp, in.uv, level(0.0f)).rgb;
    float2 ds = fluid_tex.read(pix).rg;
    float d0 = ds.x;
    if (d0 > 9e4f) {
        return float4(bg_unrefracted, 1.0f);
    }

    int demo_id = int(round(u.render_flags.z));
    bool crystal_air = (demo_id == int(DEMO_SPHERE_COLLISION));

    float2 texel = u.texel_size;
    float r_world = fluid_splat_radius(u);
    float speed_smooth = ds.y;

    float bg_hw = bg_depth_tex.read(pix);
    float d_bg = linearize_depth(bg_hw, u);
    float geo_depth = max(0.0f, d_bg - d0);

    float thick_raw = thick_tex.sample(lin_samp, in.uv, level(0.0f)).r;
    float eff_depth = min(geo_depth, max(thick_raw * 3.3f, 0.22f));

    // Silhouette-safe normal reconstruction
    float3 vp0 = view_pos_from_depth(in.uv, d0, u);
    float thr_n = r_world * 2.5f;

    float d_r = fluid_tex.read(uint2(min(ipix + int2(1, 0), max_p))).x;
    float d_l = fluid_tex.read(uint2(max(ipix - int2(1, 0), int2(0)))).x;
    float d_d = fluid_tex.read(uint2(min(ipix + int2(0, 1), max_p))).x;
    float d_u = fluid_tex.read(uint2(max(ipix - int2(0, 1), int2(0)))).x;

    bool ok_r = (d_r < 9e4f) && (fabs(d_r - d0) < thr_n);
    bool ok_l = (d_l < 9e4f) && (fabs(d_l - d0) < thr_n);
    bool ok_d = (d_d < 9e4f) && (fabs(d_d - d0) < thr_n);
    bool ok_u = (d_u < 9e4f) && (fabs(d_u - d0) < thr_n);

    float3 ddx;
    if (ok_r && ok_l)      ddx = (view_pos_from_depth(in.uv + float2(texel.x, 0.0f), d_r, u) - view_pos_from_depth(in.uv - float2(texel.x, 0.0f), d_l, u)) * 0.5f;
    else if (ok_r)         ddx = view_pos_from_depth(in.uv + float2(texel.x, 0.0f), d_r, u) - vp0;
    else if (ok_l)         ddx = vp0 - view_pos_from_depth(in.uv - float2(texel.x, 0.0f), d_l, u);
    else                   ddx = float3(1.0f, 0.0f, 0.0f);

    float3 ddy;
    if (ok_d && ok_u)      ddy = (view_pos_from_depth(in.uv - float2(0.0f, texel.y), d_u, u) - view_pos_from_depth(in.uv + float2(0.0f, texel.y), d_d, u)) * 0.5f;
    else if (ok_u)         ddy = view_pos_from_depth(in.uv - float2(0.0f, texel.y), d_u, u) - vp0;
    else if (ok_d)         ddy = vp0 - view_pos_from_depth(in.uv + float2(0.0f, texel.y), d_d, u);
    else                   ddy = float3(0.0f, 1.0f, 0.0f);

    float3 n_view = cross(ddx, ddy);
    float n_len = length(n_view);
    n_view = (n_len > 1e-6f) ? (n_view / n_len) : float3(0.0f, 0.0f, 1.0f);
    if (n_view.z < 0.0f) n_view = -n_view;

    // 2-pixel Laplacian for breaking crests & splash filaments
    float d_r2 = fluid_tex.read(uint2(min(ipix + int2(2, 0), max_p))).x;
    float d_l2 = fluid_tex.read(uint2(max(ipix - int2(2, 0), int2(0)))).x;
    float d_d2 = fluid_tex.read(uint2(min(ipix + int2(0, 2), max_p))).x;
    float d_u2 = fluid_tex.read(uint2(max(ipix - int2(0, 2), int2(0)))).x;
    float lap_sum = 0.0f, lap_cnt = 0.0f;
    if (d_r2 < 9e4f && fabs(d_r2 - d0) < thr_n) { lap_sum += d_r2 - d0; lap_cnt += 1.0f; }
    if (d_l2 < 9e4f && fabs(d_l2 - d0) < thr_n) { lap_sum += d_l2 - d0; lap_cnt += 1.0f; }
    if (d_d2 < 9e4f && fabs(d_d2 - d0) < thr_n) { lap_sum += d_d2 - d0; lap_cnt += 1.0f; }
    if (d_u2 < 9e4f && fabs(d_u2 - d0) < thr_n) { lap_sum += d_u2 - d0; lap_cnt += 1.0f; }
    float curvature = (lap_cnt > 1.5f) ? max(0.0f, (lap_sum / lap_cnt) / r_world) : 0.0f;

    float3 world_pos = (u.inv_view * float4(vp0, 1.0f)).xyz;
    float3 v_world = normalize(u.camera_pos_time.xyz - world_pos);
    float t = u.camera_pos_time.w;

    float3 n_world = normalize((u.inv_view * float4(n_view, 0.0f)).xyz);
    // Subtle capillary micro-ripples on active pool water; smooth optical glass on airborne colliding spheres
    float ripple_base = crystal_air ? 0.004f : 0.009f;
    float ripple_amp = (ripple_base + 0.036f * clamp(speed_smooth, 0.0f, 1.0f)) * smoothstep(0.18f, 1.6f, eff_depth);
    n_world = normalize(n_world + capillary_ripple_grad(world_pos, t) * ripple_amp);
    float3 n_view_rip = normalize((u.view * float4(n_world, 0.0f)).xyz);

    float light_int = u.light_params.x;
    float rim_glow  = u.light_params.y;
    float ca = u.light_params.z;
    float sa = u.light_params.w;
    float3 base_sun = normalize(float3(0.45f, 0.78f, 0.42f));
    float3 sun_dir = normalize(float3(base_sun.x * ca - base_sun.z * sa, base_sun.y, base_sun.x * sa + base_sun.z * ca));
    float3 fill_dir = normalize(float3(-0.62f * ca + 0.64f * sa, 0.45f, -0.62f * sa - 0.64f * ca));

    // Foreground-guarded refraction with physical optical chromatic dispersion (R/G/B IOR split)
    float refr_scale = crystal_air ? 0.0058f : 0.0028f;
    float refr_amp = clamp(eff_depth * refr_scale, 0.0016f, crystal_air ? 0.056f : 0.028f);
    float2 refr_off = n_view_rip.xy * float2(-refr_amp, refr_amp);
    float2 refr_uv = clamp(in.uv + refr_off, texel, float2(1.0f) - texel);
    uint2 refr_pix = uint2(clamp(int2(refr_uv * float2(dims)), int2(0), max_p));
    float refr_bg_hw = bg_depth_tex.read(refr_pix);
    float refr_bg_d = linearize_depth(refr_bg_hw, u);

    float final_bg_d = d_bg;
    float final_bg_hw = bg_hw;
    float3 bg_col;
    if (refr_bg_d < d0 + 0.15f) {
        refr_uv = in.uv;
        bg_col = bg_unrefracted;
    } else {
        final_bg_d = refr_bg_d;
        final_bg_hw = refr_bg_hw;
        float disp = crystal_air ? 0.10f : 0.07f;
        float2 uv_r = clamp(in.uv + refr_off * (1.0f + disp), texel, float2(1.0f) - texel);
        float2 uv_b = clamp(in.uv + refr_off * (1.0f - disp), texel, float2(1.0f) - texel);
        bg_col = float3(
            bg_color_tex.sample(lin_samp, uv_r, level(0.0f)).r,
            bg_color_tex.sample(lin_samp, refr_uv, level(0.0f)).g,
            bg_color_tex.sample(lin_samp, uv_b, level(0.0f)).b
        );
    }

    // Animated sunlit underwater caustics on pool floor & submerged Stanford Bunny / pillars
    float refr_geo_depth = max(0.0f, final_bg_d - d0);
    if (final_bg_hw < 0.9992f && refr_geo_depth < 46.0f && refr_geo_depth > 0.14f) {
        float3 bg_vp = view_pos_from_depth(refr_uv, final_bg_d, u);
        float3 bg_wp = (u.inv_view * float4(bg_vp, 1.0f)).xyz;
        float caust = water_caustics(bg_wp, t);
        float depth_fade = smoothstep(0.14f, 1.8f, refr_geo_depth) * exp(-refr_geo_depth * 0.038f);
        float sun_fac = clamp(n_world.y * 0.65f + 0.35f, 0.0f, 1.0f);
        bg_col += float3(0.86f, 0.98f, 1.00f) * (caust * depth_fade * sun_fac * 0.54f * light_int);
    }

    // Physical Beer-Lambert optical absorption (pure crystal spring water in air; luminous sapphire-aqua in deep pool)
    float3 sigma_a = crystal_air ? float3(0.044f, 0.013f, 0.006f) : float3(0.115f, 0.025f, 0.011f);
    float abs_scale = crystal_air ? 0.22f : 0.44f;
    float3 trans = exp(-eff_depth * sigma_a * abs_scale);

    float ndl_sun = max(dot(n_world, sun_dir), 0.0f);
    float ndl_fill = max(dot(n_world, fill_dir), 0.0f);
    float3 deep_tint = crystal_air ? float3(0.05f, 0.24f, 0.36f) : float3(0.025f, 0.30f, 0.44f);
    float3 scatter_col = deep_tint * (0.42f + 0.54f * ndl_sun + 0.22f * ndl_fill) * light_int;

    // Subtle physical sunlit subsurface scattering ONLY on thick backlit wave crests (never cyan-glowing spray!)
    float thin_crest = exp(-eff_depth * 0.18f) * smoothstep(0.55f, 2.8f, eff_depth);
    float back_light = pow(clamp(dot(-v_world, sun_dir) * 0.5f + 0.5f, 0.0f, 1.0f), 3.4f);
    float3 sss = float3(0.05f, 0.42f, 0.52f)
               * (thin_crest * (0.12f + 0.88f * back_light) * (0.45f + 0.55f * clamp(curvature * 1.6f, 0.0f, 1.0f)))
               * (crystal_air ? 0.22f : (0.32f + 0.30f * rim_glow))
               * light_int;

    // Optical internal-reflection rim contrast on crystal water silhouettes
    float ndv = clamp(dot(n_world, v_world), 0.001f, 1.0f);
    float glass_rim = pow(1.0f - ndv, 2.6f);
    float3 body_col = bg_col * trans * mix(1.0f, 0.76f, glass_rim * (crystal_air ? 0.85f : 0.35f))
                    + scatter_col * (1.0f - trans)
                    + sss;

    // Exact Schlick Fresnel (IOR 1.333 -> F0 = 0.0204) + Studio Softbox HDRI reflection + crisp sun glints
    float fresnel = 0.0204f + 0.9796f * pow(1.0f - ndv, 5.0f);
    float3 refl_dir = reflect(-v_world, n_world);
    float3 env_col = water_studio_env(refl_dir, sun_dir) * (0.86f + 0.14f * light_int);

    float3 half_sun = normalize(sun_dir + v_world);
    float ndh = max(dot(n_world, half_sun), 0.0f);
    float spec_sharp = pow(ndh, 640.0f) * 6.5f;
    float spec_broad = pow(ndh, 68.0f) * 0.24f;
    float3 half_fill = normalize(fill_dir + v_world);
    float spec_fill = pow(max(dot(n_world, half_fill), 0.0f), 96.0f) * 0.18f;

    float3 spec_col = float3(1.0f, 0.99f, 0.96f) * (spec_sharp + spec_broad) * light_int
                    + float3(0.84f, 0.93f, 1.0f) * spec_fill * light_int;

    float3 water_col = mix(body_col, env_col, clamp(fresnel * 0.94f, 0.02f, 0.95f)) + spec_col;

    // Natural white-silver aerated foam ONLY on violent breaking crests & fast collision spray
    float crest_cue  = smoothstep(0.28f, 0.76f, curvature);
    float splash_cue = smoothstep(crystal_air ? 0.66f : 0.56f, 0.98f, speed_smooth);
    float spray_cue  = smoothstep(0.55f, 0.92f, speed_smooth) * (1.0f - smoothstep(0.30f, 1.8f, eff_depth));
    float foam_energy = clamp(crest_cue * 0.65f + splash_cue * 0.62f + spray_cue * 0.55f, 0.0f, 1.0f);

    if (foam_energy > 0.10f) {
        float2 f_uv = world_pos.xz * 0.34f + float2(world_pos.y * 0.26f, -t * 1.1f);
        float f_tex = foam_streaks(f_uv);
        float soft_froth = smoothstep(0.62f - foam_energy * 0.40f, 0.86f - foam_energy * 0.24f, f_tex)
                         * smoothstep(0.10f, 0.38f, foam_energy);
        float white_core = smoothstep(0.74f - foam_energy * 0.34f, 0.92f - foam_energy * 0.18f, f_tex)
                         * smoothstep(0.34f, 0.82f, foam_energy);
        float foam_lit = (0.68f + 0.30f * ndl_sun + 0.14f * ndl_fill) * (0.78f + 0.22f * light_int);
        float3 foam_col = mix(float3(0.88f, 0.93f, 0.96f), float3(0.99f, 0.995f, 1.00f), white_core) * foam_lit;
        float foam_alpha = clamp(soft_froth * 0.38f + white_core * 0.42f, 0.0f, 0.76f);
        water_col = mix(water_col, foam_col, foam_alpha);
    }

    // Soft highlight compression preserving sparkling sun glints without flat clipping
    float peak = max(water_col.r, max(water_col.g, water_col.b));
    if (peak > 0.94f) {
        water_col *= (0.94f + (peak - 0.94f) / (1.0f + (peak - 0.94f) * 0.68f)) / peak;
    }

    float edge_alpha = smoothstep(0.0f, 0.18f, eff_depth);
    return float4(mix(bg_unrefracted, water_col, edge_alpha), 1.0f);
}
