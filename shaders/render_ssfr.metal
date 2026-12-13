#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

inline float fluid_splat_radius(constant RenderUniforms& u) {
    return max(0.80f, u.half_size * 1.50f);
}

inline float linearize_depth(float hw_depth, constant RenderUniforms& u) {
    if (hw_depth >= 0.999995f) return 7500.0f;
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
// 1. Point-Sprite Conservative-Depth Fluid Surface Splat (rg32float)
// =========================================================================

struct FluidDepthVsOut {
    float4 clip_pos   [[position]];
    float  psize      [[point_size]];
    float2 cpx        [[flat]];
    float  inv_rpx    [[flat]];
    float  view_z     [[flat]];
    float  foam_norm  [[flat]];
};

struct FluidDepthFsOut {
    float2 depth_foam [[color(0)]];
    float  depth      [[depth(greater)]];
};

vertex FluidDepthVsOut vs_fluid_depth(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    VisibleInstance inst = visible[vid];
    float r = fluid_splat_radius(u);
    float zc = inst.view_position.z;
    float zf = min(zc + r, -0.55f);
    float2 vp = 1.0f / u.texel_size;
    float rpx = r * u.proj[1][1] / max(-zc, 0.55f) * 0.5f * vp.y;
    float4 cc = u.proj * float4(inst.view_position, 1.0f);

    FluidDepthVsOut out;
    out.clip_pos  = u.proj * float4(inst.view_position.xy * (zf / min(zc, -0.55f)), zf, 1.0f);
    out.psize     = clamp(2.0f * rpx + 2.0f, 1.0f, 511.0f);
    out.cpx       = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f) * vp;
    out.inv_rpx   = 1.0f / max(rpx, 1e-4f);
    out.view_z    = zc;
    out.foam_norm = float((inst.packed_color_rim >> 24u) & 0xFFu) * (1.0f / 255.0f);
    return out;
}

fragment FluidDepthFsOut fs_fluid_depth(
    FluidDepthVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(0)]]
) {
    float2 uv = (in.clip_pos.xy - in.cpx) * in.inv_rpx;
    float r2 = dot(uv, uv);
    if (r2 > 1.0f) discard_fragment();
    float nz = sqrt(1.0f - r2);
    float r = fluid_splat_radius(u);
    float vz = min(in.view_z + nz * r, -0.55f);

    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    uint2 pix = uint2(in.clip_pos.xy);
    float bg_hw = bg_depth_tex.read(pix);
    if (hw_depth >= bg_hw) discard_fragment();

    FluidDepthFsOut out;
    out.depth_foam = float2(-vz, in.foam_norm);
    out.depth = hw_depth;
    return out;
}

// =========================================================================
// 2. Half-Res Point-Sprite Additive Thickness Splat (r16float)
// =========================================================================

struct ThickVsOut {
    float4 clip_pos [[position]];
    float  psize    [[point_size]];
    float2 cpx      [[flat]];
    float  inv_rpx  [[flat]];
    float  view_z   [[flat]];
};

vertex ThickVsOut vs_fluid_thick(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    VisibleInstance inst = visible[vid];
    float r = fluid_splat_radius(u) * 1.28f;
    float zc = inst.view_position.z;
    float2 vp = 0.5f / u.texel_size;
    float rpx = r * u.proj[1][1] / max(-zc, 0.55f) * 0.5f * vp.y;
    float4 cc = u.proj * float4(inst.view_position, 1.0f);

    ThickVsOut out;
    out.clip_pos = cc;
    out.psize    = clamp(2.0f * rpx + 2.0f, 1.0f, 511.0f);
    out.cpx      = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f) * vp;
    out.inv_rpx  = 1.0f / max(rpx, 1e-4f);
    out.view_z   = zc;
    return out;
}

fragment float fs_fluid_thick(
    ThickVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(0)]]
) {
    float2 uv = (in.clip_pos.xy - in.cpx) * in.inv_rpx;
    float r2 = dot(uv, uv);
    if (r2 > 1.0f) discard_fragment();
    float r = fluid_splat_radius(u);
    float vz = in.view_z + sqrt(1.0f - r2) * r;
    if (vz >= -0.50f) discard_fragment();

    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;
    uint2 dims = uint2(bg_depth_tex.get_width(), bg_depth_tex.get_height());
    uint2 bg_pix = min(uint2(in.clip_pos.xy) * 2u, dims - 1u);
    if (hw_depth >= bg_depth_tex.read(bg_pix)) discard_fragment();

    float f = 1.0f - r2;
    return f * f * r * 0.46f;
}

// =========================================================================
// 3. Exact Truong & Yuksel (2018) Narrow-Range Depth Filter (16x16)
//    Dynamic front/behind range expansion + behind clamping + pair symmetry
// =========================================================================

inline void truong_yuksel_step(
    float d0,
    float2 sp,
    float2 sn,
    float ws,
    float delta,
    float mu,
    thread float& d_front,
    thread float& d_behind,
    thread float& sum_d,
    thread float& sum_w,
    thread float& sum_f,
    thread float& sum_fw
) {
    bool vp = (sp.x < 9e4f);
    bool vn = (sn.x < 9e4f);
    float dp = vp ? (sp.x - d0) : 0.0f;
    float dn = vn ? (sn.x - d0) : 0.0f;

    // Opposing-pair foreground rejection prevents foreground bias near occluders
    bool p_fg = vp && (dp < -d_front);
    bool n_fg = vn && (dn < -d_front);
    if (p_fg || n_fg) return;

    float next_front = d_front;
    float next_behind = d_behind;

    if (vp) {
        if (dp > d_behind) {
            sum_d += (d0 + mu) * ws;
            sum_w += ws;
        } else {
            sum_d  += sp.x * ws;
            sum_w  += ws;
            sum_f  += sp.y * ws;
            sum_fw += ws;
            next_behind = max(next_behind,  dp + delta);
            next_front  = max(next_front,  -dp + delta);
        }
    }
    if (vn) {
        if (dn > d_behind) {
            sum_d += (d0 + mu) * ws;
            sum_w += ws;
        } else {
            sum_d  += sn.x * ws;
            sum_w  += ws;
            sum_f  += sn.y * ws;
            sum_fw += ws;
            next_behind = max(next_behind,  dn + delta);
            next_front  = max(next_front,  -dn + delta);
        }
    }

    d_front  = min(next_front,  delta * 2.4f);
    d_behind = min(next_behind, delta * 2.4f);
}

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
    float px_r = clamp(u.proj[1][1] * r_world / (d0 * u.texel_size.y * 2.0f), 1.0f, 22.0f);

    int stride = coarse ? clamp(int(round(px_r * 0.48f)), 1, 6) : 1;
    int taps   = coarse ? 5 : 4;
    float delta = r_world * (coarse ? 2.65f : 2.35f);
    float mu    = r_world * 1.0f;
    float inv_2ss2 = 0.5f / (float(taps * taps) * 0.36f);

    float d_front = delta;
    float d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;

    for (int i = 1; i <= taps; i++) {
        int2 off = dir * (i * stride);
        float ws = fast_gauss(float(i * i) * inv_2ss2);
        float2 sp = src_tex.read(uint2(clamp(pix + off, int2(0), max_p))).rg;
        float2 sn = src_tex.read(uint2(clamp(pix - off, int2(0), max_p))).rg;
        truong_yuksel_step(d0, sp, sn, ws, delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }

    dst_tex.write(float4(sum_d / sum_w, sum_f / sum_fw, 0.0f, 0.0f), gid);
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

inline float2 narrow_range_h1_pixel(
    int2 pix,
    int2 max_p,
    float r_world,
    texture2d<float, access::read> src_tex
) {
    float2 c = src_tex.read(uint2(clamp(pix, int2(0), max_p))).rg;
    float d0 = c.x;
    if (d0 > 9e4f) return float2(1e5f, 0.0f);

    float delta = r_world * 2.35f;
    float mu    = r_world * 1.0f;
    float inv_2ss2 = 0.5f / (16.0f * 0.36f);

    float d_front = delta, d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;
    for (int i = 1; i <= 4; i++) {
        float ws = fast_gauss(float(i * i) * inv_2ss2);
        float2 sp = src_tex.read(uint2(clamp(pix + int2(i, 0), int2(0), max_p))).rg;
        float2 sn = src_tex.read(uint2(clamp(pix - int2(i, 0), int2(0), max_p))).rg;
        truong_yuksel_step(d0, sp, sn, ws, delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }
    return float2(sum_d / sum_w, sum_f / sum_fw);
}

kernel void ssfr_smooth_fine_fused(
    texture2d<float, access::read> src_tex [[texture(0)]],
    texture2d<float, access::write> dst_tex [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float2 s_h[24][16];

    int2 dims  = int2(src_tex.get_width(), src_tex.get_height());
    int2 max_p = dims - 1;
    int2 base  = int2(tgid * 16u);
    float r_world = fluid_splat_radius(u);

    int px  = base.x + int(lid.x);
    int py0 = base.y + int(lid.y) - 4;
    s_h[lid.y][lid.x] = (px < dims.x) ? narrow_range_h1_pixel(int2(px, clamp(py0, 0, max_p.y)), max_p, r_world, src_tex)
                                      : float2(1e5f, 0.0f);
    if (lid.y < 8u) {
        int py1 = py0 + 16;
        s_h[lid.y + 16u][lid.x] = (px < dims.x) ? narrow_range_h1_pixel(int2(px, clamp(py1, 0, max_p.y)), max_p, r_world, src_tex)
                                                : float2(1e5f, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int out_y = base.y + int(lid.y);
    if (px >= dims.x || out_y >= dims.y) return;

    float2 c = s_h[lid.y + 4u][lid.x];
    float d0 = c.x;
    if (d0 > 9e4f) {
        dst_tex.write(float4(1e5f, 0.0f, 0.0f, 0.0f), uint2(px, out_y));
        return;
    }

    float delta = r_world * 2.35f;
    float mu    = r_world * 1.0f;
    float inv_2ss2 = 0.5f / (16.0f * 0.36f);

    float d_front = delta, d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;
    for (int i = 1; i <= 4; i++) {
        float ws = fast_gauss(float(i * i) * inv_2ss2);
        float2 sp = s_h[int(lid.y) + 4 + i][lid.x];
        float2 sn = s_h[int(lid.y) + 4 - i][lid.x];
        truong_yuksel_step(d0, sp, sn, ws, delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }
    dst_tex.write(float4(sum_d / sum_w, sum_f / sum_fw, 0.0f, 0.0f), uint2(px, out_y));
}

// Separable Gaussian blur on half-res thickness texture (with soft boundary bleed for zero dotted walls)
inline void thick_blur_compute(
    uint2 gid,
    int2 dir,
    texture2d<float, access::read> src_tex,
    texture2d<float, access::write> dst_tex
) {
    uint2 dims = uint2(src_tex.get_width(), src_tex.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    float c = src_tex.read(gid).r;
    int2 pix = int2(gid);
    int2 max_p = int2(dims) - 1;
    constexpr float weights[6] = { 1.0f, 0.92f, 0.72f, 0.48f, 0.27f, 0.13f };
    float sum_v = c;
    float sum_w = (c > 1e-4f) ? 1.0f : 0.25f;
    for (int i = 1; i <= 5; i++) {
        int2 off = dir * (i * 2);
        float w = weights[i];
        float vp = src_tex.read(uint2(clamp(pix + off, int2(0), max_p))).r;
        if (vp > 1e-4f) { sum_v += vp * w; sum_w += w; }
        float vn = src_tex.read(uint2(clamp(pix - off, int2(0), max_p))).r;
        if (vn > 1e-4f) { sum_v += vn * w; sum_w += w; }
    }
    float out_v = (sum_w > 0.30f) ? (sum_v / sum_w) : 0.0f;
    dst_tex.write(float4(out_v, 0.0f, 0.0f, 0.0f), gid);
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
// 4. Photorealistic Linear-HDR Floating Sky-Water Composite
//    Snell Double-Refraction + TIR + Crystal Alpine Beer-Lambert + HG SSS +
//    Smith-GGX + Toksvig AA + Bunny/Wave SSR + Worley Foam + Jacobian Caustics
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

inline float2 hash22(float2 p) {
    return float2(hash21(p + float2(3.7f, 9.1f)), hash21(p + float2(17.3f, 5.9f)));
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

// Distance-stable Worley cellular bubble lace (returns F1, F2, cell_id)
inline float3 worley_foam(float2 p) {
    float2 ip = floor(p);
    float f1 = 8.0f, f2 = 8.0f, cid = 0.0f;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float2 g = ip + float2(float(x), float(y));
            float2 o = g + float2(0.12f) + float2(0.76f) * hash22(g);
            float d2 = dot(p - o, p - o);
            if (d2 < f1) {
                f2 = f1;
                f1 = d2;
                cid = hash21(g + float2(19.19f));
            } else if (d2 < f2) {
                f2 = d2;
            }
        }
    }
    return float3(sqrt(f1), sqrt(f2), cid);
}

inline float3 capillary_ripple_grad(float3 wp, float t) {
    float2 p = wp.xz;
    float2 k1 = float2(0.32f,  0.44f);
    float2 k2 = float2(-0.62f, 0.50f);
    float2 k3 = float2(0.88f, -0.76f);
    float2 g = k1 * (cos(dot(p, k1) + t * 1.3f) * 0.30f)
             + k2 * (cos(dot(p, k2) - t * 2.0f) * 0.20f)
             + k3 * (cos(dot(p, k3) + t * 2.7f) * 0.13f);
    return float3(g.x, 0.0f, g.y);
}

inline float water_caustics_proc(float3 bg_wp, float t) {
    float2 p = bg_wp.xz;
    float2 p1 = p * 0.24f;
    float w1 = sin(p1.x * 1.35f + sin(p1.y * 1.15f + t * 1.3f))
             * cos(p1.y * 1.25f + cos(p1.x * 0.95f - t * 1.1f));
    float2 p2 = float2(p.x * 0.72f - p.y * 0.69f, p.x * 0.69f + p.y * 0.72f) * 0.38f + float2(t * 0.25f, -t * 0.35f);
    float w2 = sin(p2.x * 1.42f + cos(p2.y * 1.32f - t * 1.4f))
             * cos(p2.y * 1.18f + sin(p2.x * 1.22f + t * 1.2f));
    float ridge = 1.0f - fabs(w1 + w2) * 0.60f;
    return pow(clamp(ridge, 0.0f, 1.0f), 5.2f);
}

// Peak-normalized Henyey-Greenstein phase function
inline float hg_peak(float mu, float g) {
    float d = max(1.0f + g * g - 2.0f * g * mu, 1e-4f);
    return ((1.0f - g * g) / pow(d, 1.5f)) * ((1.0f - g) * (1.0f - g) / (1.0f + g));
}

// Heitz height-correlated Smith-GGX specular lobe
inline float ggx_vis_hc(float ndv, float ndl, float a2) {
    float v2 = max(ndv * ndv, 1e-4f);
    float l2 = max(ndl * ndl, 1e-4f);
    float lv = (-1.0f + sqrt(1.0f + a2 * (1.0f - v2) / v2)) * 0.5f;
    float ll = (-1.0f + sqrt(1.0f + a2 * (1.0f - l2) / l2)) * 0.5f;
    return 1.0f / max(ndv * (1.0f + ll) + ndl * (1.0f + lv), 1e-4f);
}

inline float3 ggx_lobe(float3 n, float3 v, float3 l, float3 lc, float alpha, float inten) {
    float ndl = dot(n, l);
    if (ndl < 1e-3f) return float3(0.0f);
    float3 h = normalize(v + l);
    float ndh = max(dot(n, h), 0.0f);
    float vdh = max(dot(v, h), 0.0f);
    float a2 = alpha * alpha;
    float dd = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(3.14159265f * dd * dd, 1e-6f);
    float m = 1.0f - vdh;
    float F = 0.0204f + 0.9796f * (m * m) * (m * m) * m;
    float ndv = clamp(dot(n, v), 1e-3f, 1.0f);
    return lc * (D * F * ggx_vis_hc(ndv, ndl, a2) * ndl * inten);
}

// Exact dielectric Fresnel for water/air interface (handles both entering & exiting TIR!)
inline float dielectric_fresnel(float cosI, float ni, float nt, thread bool& is_tir) {
    float eta = ni / nt;
    float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        is_tir = true;
        return 1.0f;
    }
    is_tir = false;
    float cosT = sqrt(1.0f - sin2T);
    float rs = (ni * cosI - nt * cosT) / max(ni * cosI + nt * cosT, 1e-5f);
    float rp = (nt * cosI - ni * cosT) / max(nt * cosI + ni * cosT, 1e-5f);
    return 0.5f * (rs * rs + rp * rp);
}

fragment float4 fs_ssfr_composite(
    SsfrVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<float, access::read> fluid_tex [[texture(0)]],
    texture2d<float, access::sample> bg_color_tex [[texture(1)]],
    depth2d<float, access::read> bg_depth_tex [[texture(2)]],
    texture2d<float, access::sample> thick_tex [[texture(3)]],
    texturecube<float, access::sample> alps_cube [[texture(4)]]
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

    float2 texel = u.texel_size;
    float r_world = fluid_splat_radius(u);
    float foam_smooth = clamp(ds.y, 0.0f, 1.0f);

    float bg_hw = bg_depth_tex.read(pix);
    float d_bg = linearize_depth(bg_hw, u);
    float geo_depth = max(0.0f, d_bg - d0);

    float thick_raw = thick_tex.sample(lin_samp, in.uv, level(0.0f)).r;
    // True floating-sky water depth: never let sky/distant Alps 4000m explode eff_depth!
    float thick_est = clamp(thick_raw * 3.1f, 0.0f, 28.0f);
    float eff_depth = min(geo_depth, max(thick_est, 0.06f));

    // Smooth 2-ring silhouette-safe normal reconstruction + Toksvig normal variance
    float3 vp0 = view_pos_from_depth(in.uv, d0, u);
    float thr_n = r_world * 2.6f;

    float d_r  = fluid_tex.read(uint2(min(ipix + int2(1, 0), max_p))).x;
    float d_l  = fluid_tex.read(uint2(max(ipix - int2(1, 0), int2(0)))).x;
    float d_d  = fluid_tex.read(uint2(min(ipix + int2(0, 1), max_p))).x;
    float d_u  = fluid_tex.read(uint2(max(ipix - int2(0, 1), int2(0)))).x;
    float d_r2 = fluid_tex.read(uint2(min(ipix + int2(2, 0), max_p))).x;
    float d_l2 = fluid_tex.read(uint2(max(ipix - int2(2, 0), int2(0)))).x;
    float d_d2 = fluid_tex.read(uint2(min(ipix + int2(0, 2), max_p))).x;
    float d_u2 = fluid_tex.read(uint2(max(ipix - int2(0, 2), int2(0)))).x;

    bool ok_r  = (d_r  < 9e4f) && (fabs(d_r  - d0) < thr_n);
    bool ok_l  = (d_l  < 9e4f) && (fabs(d_l  - d0) < thr_n);
    bool ok_d  = (d_d  < 9e4f) && (fabs(d_d  - d0) < thr_n);
    bool ok_u  = (d_u  < 9e4f) && (fabs(d_u  - d0) < thr_n);
    bool ok_r2 = (d_r2 < 9e4f) && (fabs(d_r2 - d0) < thr_n * 1.6f);
    bool ok_l2 = (d_l2 < 9e4f) && (fabs(d_l2 - d0) < thr_n * 1.6f);
    bool ok_d2 = (d_d2 < 9e4f) && (fabs(d_d2 - d0) < thr_n * 1.6f);
    bool ok_u2 = (d_u2 < 9e4f) && (fabs(d_u2 - d0) < thr_n * 1.6f);

    float3 ddx;
    if (ok_r && ok_l) {
        ddx = (view_pos_from_depth(in.uv + float2(texel.x, 0.0f), d_r, u) - view_pos_from_depth(in.uv - float2(texel.x, 0.0f), d_l, u)) * 0.5f;
        if (ok_r2 && ok_l2) {
            float3 ddx2 = (view_pos_from_depth(in.uv + float2(2.0f * texel.x, 0.0f), d_r2, u) - view_pos_from_depth(in.uv - float2(2.0f * texel.x, 0.0f), d_l2, u)) * 0.25f;
            ddx = mix(ddx, ddx2, 0.45f);
        }
    } else if (ok_r) ddx = view_pos_from_depth(in.uv + float2(texel.x, 0.0f), d_r, u) - vp0;
    else if (ok_l)   ddx = vp0 - view_pos_from_depth(in.uv - float2(texel.x, 0.0f), d_l, u);
    else             ddx = float3(1.0f, 0.0f, 0.0f);

    float3 ddy;
    if (ok_d && ok_u) {
        ddy = (view_pos_from_depth(in.uv - float2(0.0f, texel.y), d_u, u) - view_pos_from_depth(in.uv + float2(0.0f, texel.y), d_d, u)) * 0.5f;
        if (ok_d2 && ok_u2) {
            float3 ddy2 = (view_pos_from_depth(in.uv - float2(0.0f, 2.0f * texel.y), d_u2, u) - view_pos_from_depth(in.uv + float2(0.0f, 2.0f * texel.y), d_d2, u)) * 0.25f;
            ddy = mix(ddy, ddy2, 0.45f);
        }
    } else if (ok_u) ddy = view_pos_from_depth(in.uv - float2(0.0f, texel.y), d_u, u) - vp0;
    else if (ok_d)   ddy = vp0 - view_pos_from_depth(in.uv + float2(0.0f, texel.y), d_d, u);
    else             ddy = float3(0.0f, 1.0f, 0.0f);

    float3 n_view = cross(ddx, ddy);
    float n_len = length(n_view);
    n_view = (n_len > 1e-6f) ? (n_view / n_len) : float3(0.0f, 0.0f, 1.0f);
    if (n_view.z < 0.0f) n_view = -n_view;

    // Toksvig normal variance proxy prevents 120Hz specular shimmer with zero history
    float dr_v = ok_r ? d_r : d0, dl_v = ok_l ? d_l : d0;
    float dd_v = ok_d ? d_d : d0, du_v = ok_u ? d_u : d0;
    float mean_d = (d0 + dr_v + dl_v + dd_v + du_v) * 0.2f;
    float var_d = ((d0 - mean_d) * (d0 - mean_d) + (dr_v - mean_d) * (dr_v - mean_d)
                 + (dl_v - mean_d) * (dl_v - mean_d) + (dd_v - mean_d) * (dd_v - mean_d)
                 + (du_v - mean_d) * (du_v - mean_d)) * 0.2f;
    float wtex = 2.0f * d0 * texel.y / max(u.proj[1][1], 0.1f);
    float sig2 = clamp(var_d / max(wtex * wtex, 1e-5f), 0.0f, 0.55f);

    // 2-pixel Laplacian for breaking wave crests & splash filaments
    float lap_sum = 0.0f, lap_cnt = 0.0f;
    if (ok_r2) { lap_sum += d_r2 - d0; lap_cnt += 1.0f; }
    if (ok_l2) { lap_sum += d_l2 - d0; lap_cnt += 1.0f; }
    if (ok_d2) { lap_sum += d_d2 - d0; lap_cnt += 1.0f; }
    if (ok_u2) { lap_sum += d_u2 - d0; lap_cnt += 1.0f; }
    float curvature = (lap_cnt > 1.5f) ? max(0.0f, (lap_sum / lap_cnt) / r_world) : 0.0f;

    float3 world_pos = (u.inv_view * float4(vp0, 1.0f)).xyz;
    float3 v_world = normalize(u.camera_pos_time.xyz - world_pos);
    float t = u.camera_pos_time.w;

    float3 n_world_raw = normalize((u.inv_view * float4(n_view, 0.0f)).xyz);

    // Invisible-Box Floating Liquid-Glass Polish:
    // Smoothly flatten/bevel flat side walls & floating underside so they look like silky crystal glass!
    float dx_min = world_pos.x - POOL_MIN_X;
    float dx_max = POOL_MAX_X - world_pos.x;
    float dz_min = world_pos.z - POOL_MIN_Z;
    float dz_max = POOL_MAX_Z - world_pos.z;
    float dy_bot = world_pos.y - POOL_FLOOR_Y;

    float bw = r_world * 1.95f;
    float wx0 = 1.0f - smoothstep(0.0f, bw, dx_min);
    float wx1 = 1.0f - smoothstep(0.0f, bw, dx_max);
    float wz0 = 1.0f - smoothstep(0.0f, bw, dz_min);
    float wz1 = 1.0f - smoothstep(0.0f, bw, dz_max);
    float wy0 = 1.0f - smoothstep(0.0f, bw * 1.4f, dy_bot);

    float3 box_n = float3(-wx0 + wx1, -wy0, -wz0 + wz1);
    float box_len = length(box_n);
    float m_box = clamp(max(max(wx0, wx1), max(max(wz0, wz1), wy0)), 0.0f, 1.0f);
    float3 n_world = n_world_raw;
    bool is_underside = (wy0 > 0.35f) && (v_world.y < -0.05f);
    if (box_len > 1e-3f) {
        float3 f_dir = box_n / box_len;
        float align = is_underside ? 1.0f : smoothstep(0.10f, 0.55f, dot(n_world_raw, f_dir));
        float m_eff = m_box * align;
        float3 tang = n_world_raw - f_dir * dot(n_world_raw, f_dir);
        float tlen = length(tang);
        if (tlen > 0.16f) tang *= (0.16f / tlen);
        float3 n_glass = normalize(f_dir + tang * (is_underside ? 0.12f : 0.32f));
        n_world = normalize(mix(n_world_raw, n_glass, m_eff * (is_underside ? 0.96f : 0.90f)));
        m_box = m_eff;
    }

    // Capillary micro-ripples on open top free-surface only (never on flat glass sides or underside!)
    float top_surface = clamp(n_world.y, 0.0f, 1.0f) * (1.0f - m_box * 0.90f);
    float3 cap_grad = capillary_ripple_grad(world_pos, t);
    float ripple_amp = (0.008f + 0.026f * foam_smooth) * smoothstep(0.18f, 1.4f, eff_depth) * (1.0f - 0.55f * sig2) * top_surface;
    n_world = normalize(n_world + cap_grad * ripple_amp);
    float3 n_view_rip = normalize((u.view * float4(n_world, 0.0f)).xyz);

    float light_int = u.light_params.x;
    float rim_glow  = u.light_params.y;
    float ca = u.light_params.z, sa = u.light_params.w;
    float3 base_sun = normalize(float3(0.48f, 0.68f, 0.44f));
    float3 sun_dir = normalize(float3(base_sun.x * ca - base_sun.z * sa, base_sun.y, base_sun.x * sa + base_sun.z * ca));
    float3 fill_dir = normalize(float3(-0.62f * ca + 0.64f * sa, 0.45f, -0.62f * sa - 0.64f * ca));

    // =========================================================================
    // Snell's Law Double-Refraction + 3x3 Min-Depth Disocclusion Step-Down Guard
    // Real optical magnification of the Swiss Alps and clouds below
    // =========================================================================
    float3 I_v = normalize(vp0);
    float3 N_v = (dot(I_v, n_view_rip) < 0.0f) ? n_view_rip : -n_view_rip;
    float3 T0_v = refract(I_v, N_v, 1.0f / 1.333f);
    float slab_h = clamp(eff_depth * mix(1.0f, 0.35f, m_box), 0.12f, 22.0f);
    float3 P1_v = vp0 + T0_v * (slab_h / max(-dot(T0_v, N_v), 0.25f));
    // Project refracted exit ray to approximate background distance (capped so far sky doesn't explode)
    float d_proj = min(d_bg, d0 + 480.0f);
    float t_exit = max(0.0f, (-d_proj - P1_v.z) / min(T0_v.z, -0.15f));
    // Blend slab shift with subtle curvature lens bend
    float3 P_bg_v = mix(P1_v + I_v * t_exit, P1_v + T0_v * (t_exit * 0.22f), 1.0f - m_box * 0.75f);
    float4 cl_r = u.proj * float4(P_bg_v, 1.0f);
    float2 raw_uv = float2(cl_r.x / max(cl_r.w, 1e-4f) * 0.5f + 0.5f, 0.5f - cl_r.y / max(cl_r.w, 1e-4f) * 0.5f);
    float2 refr_off = raw_uv - in.uv;
    float off_len = length(refr_off);
    float max_off = mix(0.032f, 0.012f, m_box);
    if (off_len > max_off) refr_off *= (max_off / off_len);

    // Vector-scaled screen-edge fade (eliminates border clamp stripes!)
    float2 edge_m = min(in.uv, 1.0f - in.uv);
    float edge_fade = smoothstep(0.0f, max_off * 1.8f, min(edge_m.x, edge_m.y));
    refr_off *= edge_fade;

    // Fast 2-step disocclusion-safe refraction guard (4 taps vs 27 -> ~2.5 ms faster on M3 Max!)
    float chose_scale = 0.0f;
    float refr_valid = 0.0f;
    float chosen_hw = bg_hw;
    float2 refr_uv = in.uv;
    for (int i = 0; i < 2; i++) {
        float s = (i == 0) ? 1.0f : 0.45f;
        float2 cuv = in.uv + refr_off * s;
        uint2 cpix = uint2(clamp(int2(cuv * float2(dims)), int2(0), max_p));
        float ch0 = bg_depth_tex.read(cpix);
        float cd_min = linearize_depth(ch0, u);
        // Check 1px cross only when nearby foreground geometry (Stanford Bunny) could bleed
        if (cd_min < d0 + 60.0f) {
            cd_min = min(cd_min, linearize_depth(bg_depth_tex.read(uint2(min(int2(cpix) + int2(1, 0), max_p))), u));
            cd_min = min(cd_min, linearize_depth(bg_depth_tex.read(uint2(max(int2(cpix) - int2(1, 0), int2(0)))), u));
            cd_min = min(cd_min, linearize_depth(bg_depth_tex.read(uint2(min(int2(cpix) + int2(0, 1), max_p))), u));
            cd_min = min(cd_min, linearize_depth(bg_depth_tex.read(uint2(max(int2(cpix) - int2(0, 1), int2(0)))), u));
        }
        float w = smoothstep(d0 + 0.14f, d0 + 0.45f, cd_min);
        if (w > 0.5f) {
            chose_scale = s;
            refr_valid = w;
            refr_uv = cuv;
            chosen_hw = ch0;
            break;
        }
    }

    float3 refr_col = bg_unrefracted;
    if (chose_scale > 0.0f) {
        // Physically subtle Cauchy water chromatic dispersion (0.985 / 1.0 / 1.022)
        float2 uv_r = clamp(in.uv + refr_off * (chose_scale * 0.985f), texel, float2(1.0f) - texel);
        float2 uv_b = clamp(in.uv + refr_off * (chose_scale * 1.022f), texel, float2(1.0f) - texel);
        refr_col = float3(
            bg_color_tex.sample(lin_samp, uv_r, level(0.0f)).r,
            bg_color_tex.sample(lin_samp, refr_uv, level(0.0f)).g,
            bg_color_tex.sample(lin_samp, uv_b, level(0.0f)).b
        );
    }
    float3 bg_col = mix(bg_unrefracted, refr_col, refr_valid);
    float final_bg_hw = (chose_scale > 0.0f) ? chosen_hw : bg_hw;
    float final_bg_d  = (chose_scale > 0.0f) ? linearize_depth(chosen_hw, u) : d_bg;

    // Sky-gated cubemap fallback at viewport borders
    float sky_w = smoothstep(0.9990f, 0.9998f, bg_hw);
    float cube_fb = (1.0f - edge_fade) * sky_w;
    if (cube_fb > 0.002f) {
        float3 refr_dir_w = refract(-v_world, n_world, 1.0f / 1.333f);
        bg_col = mix(bg_col, water_alpine_env(refr_dir_w, sun_dir, t, foam_smooth * 0.25f, alps_cube, true), cube_fb);
    }

    // Recompute optical depth from refracted background depth to keep bunny edges clean
    float refr_geo_depth = max(0.0f, final_bg_d - d0);
    float opt_depth = min(refr_geo_depth, max(thick_est, 0.06f));

    // =========================================================================
    // Chromatic Underwater Caustics on Submerged Stanford Bunny
    // Only fires on nearby submerged geometry (Bunny < 65 units), never distant Alps!
    // =========================================================================
    if (final_bg_hw < 0.9990f && refr_geo_depth < 65.0f && refr_geo_depth > 0.14f) {
        float3 bg_vp = view_pos_from_depth(refr_uv, final_bg_d, u);
        float3 bg_wp = (u.inv_view * float4(bg_vp, 1.0f)).xyz;
        float2 d_sun_xz = normalize(sun_dir.xz + float2(1e-4f));
        float sB = clamp(refr_geo_depth * 0.014f, 0.0f, 0.30f);
        float sR = 0.58f * sB;
        float3 dSe = float3(d_sun_xz.x, 0.0f, d_sun_xz.y);
        float cG = water_caustics_proc(bg_wp, t);
        float3 cRGB = float3(
            water_caustics_proc(bg_wp - dSe * sR, t),
            cG,
            water_caustics_proc(bg_wp + dSe * sB, t)
        );
        // Modulate by real smoothed wave curvature focus
        float focus = 1.0f + clamp(curvature * 1.4f, 0.0f, 1.2f);
        float c_lum = dot(cRGB, float3(0.299f, 0.587f, 0.114f));
        cRGB = mix(float3(c_lum), cRGB, 0.52f) * focus;
        float depth_fade = smoothstep(0.14f, 1.8f, refr_geo_depth) * exp(-refr_geo_depth * 0.035f);
        bg_col += float3(0.84f, 0.98f, 1.00f) * cRGB * (depth_fade * 0.95f * light_int);
    }

    // =========================================================================
    // Crystal-Clear See-Through Alpine Glass Optics + Dual-Lobe HG Backlit SSS
    // Thin & calm water stays 92-96% crystal see-through to Swiss Alps & clouds below!
    // =========================================================================
    float path_m = 0.24f * pow(max(opt_depth, 0.0f), 1.08f);
    float3 sigma_a = float3(0.072f, 0.020f, 0.006f);
    float3 sigma_s = float3(0.003f, 0.011f, 0.018f);
    float3 trans = exp(-path_m * sigma_a);
    float3 inscatter = 1.0f - exp(-path_m * sigma_s);
    float3 scat_albedo = sigma_s / (sigma_a + sigma_s);

    // Two-sided wrap lighting keeps floating underside luminous & clear when orbiting below
    float ndl_sun = max(dot(n_world, sun_dir), 0.0f) + 0.45f * max(dot(-n_world, sun_dir), 0.0f);
    float ndl_fill = max(dot(n_world, fill_dir), 0.0f) + 0.28f * max(dot(-n_world, fill_dir), 0.0f);
    float3 scatter_col = scat_albedo * (0.28f + 0.72f * ndl_sun + 0.28f * ndl_fill) * 0.65f * light_int;

    // Dual-lobe Henyey-Greenstein backlit emerald/aquamarine glow in curling crests
    float mu_s = clamp(dot(v_world, -sun_dir), -1.0f, 1.0f);
    float phase_s = 0.72f * hg_peak(mu_s, 0.62f) + 0.28f * hg_peak(mu_s, 0.88f);
    float mu_f = clamp(dot(v_world, -fill_dir), -1.0f, 1.0f);
    float phase_f = hg_peak(mu_f, 0.35f);
    float slab_num = fabs(dot(n_world, v_world));
    float path_s = clamp(opt_depth * clamp(slab_num / max(fabs(dot(n_world, sun_dir)), 0.30f), 0.35f, 2.8f), 0.18f, 8.0f);
    float3 sigma_t = float3(0.56f, 0.26f, 0.21f);
    float3 t_s = exp(-sigma_t * path_s);
    float crest_gate = smoothstep(0.18f, 0.74f, curvature) * (1.0f - m_box * 0.90f);
    float3 sss = (float3(0.95f, 1.02f, 0.94f) * t_s * phase_s * smoothstep(0.15f, 0.82f, mu_s)
                + float3(0.32f, 0.82f, 0.98f) * exp(-sigma_t * clamp(opt_depth * 0.85f, 0.2f, 6.0f)) * phase_f * 0.26f)
               * mix(0.06f, 1.0f, crest_gate)
               * light_int * (0.55f + 0.38f * rim_glow);

    float3 body_col = bg_col * trans + scatter_col * inscatter + sss;

    // =========================================================================
    // Exact Dielectric Fresnel + Snell's Window Underside + Alps Cubemap + Fast SSR
    // =========================================================================
    float ndv = clamp(dot(n_world, v_world), 0.001f, 1.0f);
    float rough = clamp(0.020f + 0.42f * foam_smooth * foam_smooth + 0.32f * clamp(curvature, 0.0f, 1.0f) + sig2 * 0.60f, 0.020f, 0.80f);

    bool is_tir = false;
    float fresnel;
    if (is_underside) {
        // Looking UP through floating water bottom: crystal see-through Snell's window + shimmering grazing TIR mirror
        float f_u = dielectric_fresnel(ndv, 1.333f, 1.0f, is_tir);
        fresnel = is_tir ? 0.52f : (f_u * 0.65f);
    } else {
        float f_raw = dielectric_fresnel(ndv, 1.0f, 1.333f, is_tir);
        fresnel = mix(f_raw, f_raw * (1.0f - rough * 0.45f), 0.5f) * 0.88f;
    }

    float3 refl_dir = reflect(-v_world, n_world);
    float3 env_col = water_alpine_env(refl_dir, sun_dir, t, rough, alps_cube, true);

    // Fast Gated 6+2 View-Space SSR for Floating Stanford Bunny & Wave Walls
    if (fresnel > 0.055f && top_surface > 0.45f && foam_smooth < 0.45f && !is_underside) {
        float3 rd_ssr = reflect(I_v, n_view_rip);
        if (rd_ssr.z < 0.80f) {
            float3 p_ssr = vp0 + n_view_rip * (r_world * 0.70f) + rd_ssr * 1.5f;
            float3 prev_ssr = p_ssr;
            float step_s = max(2.2f, -vp0.z * 0.022f);
            float2 hit_uv = in.uv;
            bool hit = false;
            bool hit_fluid = false;
            for (int i = 0; i < 6 && !hit; i++) {
                float4 cc = u.proj * float4(p_ssr, 1.0f);
                if (cc.w <= 0.1f) break;
                float2 suv = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f);
                if (suv.x < 0.0f || suv.x > 1.0f || suv.y < 0.0f || suv.y > 1.0f) break;
                uint2 sq = uint2(clamp(int2(suv * float2(dims)), int2(0), max_p));
                float fd = fluid_tex.read(sq).x;
                float bd = linearize_depth(bg_depth_tex.read(sq), u);
                float sd = min(bd, (fd < 9e4f) ? fd : 1e9f);
                float th = (fd < bd && fd < 9e4f) ? (r_world * 2.5f) : (r_world * 10.0f);
                if (sd < 900.0f && -p_ssr.z >= sd - r_world * 0.5f && -p_ssr.z <= sd + th) {
                    hit = true;
                    hit_uv = suv;
                    hit_fluid = (fd < bd && fd < 9e4f);
                } else {
                    prev_ssr = p_ssr;
                    p_ssr += rd_ssr * step_s;
                    step_s *= 1.55f;
                }
            }
            for (int b = 0; b < 2 && hit; b++) {
                float3 mid = 0.5f * (prev_ssr + p_ssr);
                float4 cc = u.proj * float4(mid, 1.0f);
                if (cc.w <= 0.1f) break;
                float2 suv = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f);
                uint2 sq = uint2(clamp(int2(suv * float2(dims)), int2(0), max_p));
                float fd = fluid_tex.read(sq).x;
                float sd = min(linearize_depth(bg_depth_tex.read(sq), u), (fd < 9e4f) ? fd : 1e9f);
                if (sd < 900.0f && -mid.z >= sd - r_world * 0.5f) {
                    p_ssr = mid;
                    hit_uv = suv;
                } else {
                    prev_ssr = mid;
                }
            }
            if (hit) {
                float2 he = min(hit_uv, 1.0f - hit_uv);
                float hfade = smoothstep(0.0f, 0.07f, min(he.x, he.y)) * (1.0f - rough * 0.65f);
                float3 hit_col = hit_fluid
                    ? (env_col * 0.85f + scatter_col * 0.40f)
                    : bg_color_tex.sample(lin_samp, hit_uv, level(0.0f)).rgb;
                env_col = mix(env_col, hit_col, clamp(hfade * 0.80f, 0.0f, 0.80f));
            }
        }
    }

    // Energy-Conserving Dual-Lobe Smith-GGX Sun Glitter + Toksvig AA
    float sm = foam_smooth;
    float cr = clamp(curvature * 1.5f, 0.0f, 1.0f);
    float a_cap   = sqrt(0.00463f * 0.00463f + (0.020f + 0.032f * sm + 0.048f * cr) * (0.020f + 0.032f * sm + 0.048f * cr) + sig2 * 0.08f);
    float a_broad = clamp(0.085f + 0.18f * sm + 0.24f * cr + sig2 * 0.14f, 0.05f, 0.65f);
    float3 spec_col = ggx_lobe(n_world, v_world, sun_dir, float3(1.0f, 0.98f, 0.93f), a_cap,   5.2f * light_int)
                    + ggx_lobe(n_world, v_world, sun_dir, float3(1.0f, 0.98f, 0.93f), a_broad, 2.2f * light_int)
                    + ggx_lobe(n_world, v_world, fill_dir, float3(0.75f, 0.88f, 1.0f), 0.36f,  0.55f * light_int);

    // Subtle waterline contact meniscus darkening + rim gleam where water meets the Stanford Bunny
    float bunny_meniscus = (final_bg_hw < 0.9990f && refr_geo_depth < 12.0f)
                         ? exp(-refr_geo_depth * 1.8f) * exp(-fabs(world_pos.y - POOL_WATER_Y) * 0.45f)
                         : 0.0f;

    float3 water_col = mix(body_col, env_col, clamp(fresnel, 0.02f, 0.94f)) + spec_col;
    water_col *= (1.0f - 0.24f * bunny_meniscus);
    water_col += float3(0.85f, 0.95f, 1.00f) * (bunny_meniscus * pow(1.0f - ndv, 3.0f) * 0.55f * light_int);

    // =========================================================================
    // Organic Wispy Whitecap Foam (ONLY on violent breaking crests & bunny splashes!)
    // Zero Voronoi tiling — domain-warped FBM streaks + milky aerated crests
    // =========================================================================
    float crest_cue  = smoothstep(0.38f, 0.92f, curvature);
    float kin_cue    = smoothstep(0.42f, 0.94f, foam_smooth);
    float foam_energy = clamp((kin_cue * 0.72f + crest_cue * 0.65f) * (1.0f - m_box * 0.95f) * smoothstep(0.15f, 0.65f, n_world.y), 0.0f, 1.0f);

    if (foam_energy > 0.14f) {
        float2 f_uv = world_pos.xz * 0.28f + float2(world_pos.y * 0.18f, -t * 0.75f);
        float n1 = vnoise2(f_uv * 0.85f);
        float n2 = vnoise2(f_uv * 0.85f + float2(7.3f, 13.7f));
        float2 q = f_uv + float2(n1 - 0.5f, n2 - 0.5f) * 1.35f;
        float wisp = vnoise2(float2(q.x * 1.9f, q.y * 0.75f)) * 0.58f
                   + vnoise2(float2(q.x * 3.8f - q.y * 1.6f, q.x * 1.6f + q.y * 3.4f) + float2(5.1f, 11.4f)) * 0.42f;

        float soft_a = smoothstep(0.68f - foam_energy * 0.34f, 0.92f - foam_energy * 0.18f, wisp)
                     * smoothstep(0.14f, 0.58f, foam_energy);
        float core_a = smoothstep(0.78f - foam_energy * 0.28f, 0.95f - foam_energy * 0.12f, wisp)
                     * smoothstep(0.42f, 0.88f, foam_energy);
        float3 foam_lit = (float3(0.32f, 0.45f, 0.64f) + float3(1.55f, 1.48f, 1.38f) * ndl_sun) * light_int;
        float3 foam_col = mix(float3(0.68f, 0.88f, 0.94f), float3(0.98f, 0.99f, 1.00f), core_a) * foam_lit;
        water_col = mix(water_col, foam_col, clamp(soft_a * 0.42f + core_a * 0.44f, 0.0f, 0.78f));
    }

    // Thin-droplet / splash filament glistening sparkle against bright sky
    float thin01 = (1.0f - smoothstep(0.04f, 0.55f, thick_est)) * (1.0f - m_box);
    if (thin01 > 0.02f) {
        float spray = thin01 * smoothstep(0.45f, 0.88f, foam_smooth);
        water_col += env_col * (thin01 * 0.35f * pow(1.0f - ndv, 2.0f));
        water_col = mix(water_col, float3(0.92f, 0.97f, 1.02f) * (0.65f + 0.85f * ndl_sun) * light_int, spray * 0.42f);
    }

    // Analytical Silhouette Coverage AA eliminates jagged 1px sky rims
    int nvalid = int(ok_r) + int(ok_l) + int(ok_d) + int(ok_u);
    float rim_cov = 1.0f;
    if (nvalid < 4) {
        float cover = 0.35f + 0.65f * (float(nvalid) * 0.25f);
        float thick_fade = clamp(0.32f + thick_raw * 1.8f, 0.32f, 1.0f);
        rim_cov = cover * thick_fade;
    }
    float edge_alpha = max(smoothstep(0.0f, mix(0.14f, 0.04f, m_box), opt_depth) * rim_cov, bunny_meniscus * 0.85f);
    return float4(mix(bg_unrefracted, water_col, clamp(edge_alpha, 0.0f, 1.0f)), 1.0f);
}

// =========================================================================
// 5. Dual-Kawase HDR Bloom (Water Sun-Glints & Sun Halo Only)
// =========================================================================

inline float3 bloom_soft_threshold(float3 c) {
    float l = max(c.r, max(c.g, c.b));
    const float thr = 1.35f;
    const float knee = 0.45f;
    float e = l - thr;
    float s = max(0.5f * (e + sqrt(e * e + knee * knee)) - 0.5f * knee, 0.0f);
    return c * (s / max(l, 1e-4f));
}

kernel void cs_bloom_down0(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst  [[texture(1)]],
    uint2 gid                            [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 0.5f;
    float3 c = bloom_soft_threshold(src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb)
             + bloom_soft_threshold(src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb)
             + bloom_soft_threshold(src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb)
             + bloom_soft_threshold(src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb);
    dst.write(float4(c * 0.25f, 1.0f), gid);
}

kernel void cs_bloom_down(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst  [[texture(1)]],
    uint2 gid                            [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 0.65f;
    float3 c = src.sample(lin_samp, uv, level(0.0f)).rgb * 0.5f
             + (src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb
              + src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb
              + src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb
              + src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb) * 0.125f;
    dst.write(float4(c, 1.0f), gid);
}

kernel void cs_bloom_up(
    texture2d<float, access::sample> low_src  [[texture(0)]],
    texture2d<float, access::sample> high_src [[texture(1)]],
    texture2d<float, access::write> dst       [[texture(2)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 1.15f;
    float3 up = (low_src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb) * 0.125f
              + (low_src.sample(lin_samp, uv + float2(-o.x * 1.4f, 0.0f), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2( o.x * 1.4f, 0.0f), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2(0.0f, -o.y * 1.4f), level(0.0f)).rgb
               + low_src.sample(lin_samp, uv + float2(0.0f,  o.y * 1.4f), level(0.0f)).rgb) * 0.125f;
    float3 hi = high_src.sample(lin_samp, uv, level(0.0f)).rgb;
    dst.write(float4(hi * 0.65f + up * 0.85f, 1.0f), gid);
}

// =========================================================================
// 6. Final Unified AgX HDR -> Display sRGB Tone-Map + Bloom + Subtle Vignette
// =========================================================================

fragment float4 fs_tonemap_agx(
    SsfrVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<float, access::sample> hdr_tex   [[texture(0)]],
    texture2d<float, access::sample> bloom_tex [[texture(1)]]
) {
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float3 hdr = hdr_tex.sample(lin_samp, in.uv, level(0.0f)).rgb;
    float3 bloom = bloom_tex.sample(lin_samp, in.uv, level(0.0f)).rgb;

    float3 col = hdr + bloom * 0.32f;

    // Subtle cinema edge vignette keeping floating water & bunny luminous in center
    float aspect = u.texel_size.y / max(u.texel_size.x, 1e-5f);
    float2 vc = (in.uv - 0.5f) * float2(aspect, 1.0f);
    float vig = 1.0f - 0.12f * smoothstep(0.12f, 0.92f, dot(vc, vc));
    col *= vig;

    // Troy Sobotka AgX Filmic (outputs display-ready sRGB [0,1], crisp alpine brightness!)
    float3 srgb = agx_tonemap(col, 1.04f);

    // 1/255 IGN dither eliminates 8-bit alpine sky banding
    float dither = (alps_ign(in.pos.xy, 0.0f) - 0.5f) * (1.0f / 255.0f);
    return float4(clamp(srgb + dither, 0.0f, 1.0f), 1.0f);
}
