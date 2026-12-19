#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

inline float fluid_splat_radius(constant RenderUniforms& u) {
    float s = u.render_flags.w > 0.0f ? u.render_flags.w : 1.0f;
    return max(0.80f * s, u.half_size * 1.50f);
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

inline uint pack_depth_foam(float d, float foam) {
    if (d > 9e4f) return 0xFFFFFFFFu;
    uint d24 = uint(clamp(d * 4096.0f, 0.0f, 16777214.0f));
    uint f8  = uint(clamp(foam * 255.0f + 0.5f, 0.0f, 255.0f));
    return (d24 << 8u) | f8;
}

inline float2 unpack_depth_foam(uint p) {
    if (p >= 0xFFFFFF00u) return float2(1e5f, 0.0f);
    return float2(float(p >> 8u) * (1.0f / 4096.0f), float(p & 0xFFu) * (1.0f / 255.0f));
}

inline float unpack_depth(uint p) {
    return (p >= 0xFFFFFF00u) ? 1e5f : float(p >> 8u) * (1.0f / 4096.0f);
}

struct FluidDepthVsOut {
    float4 clip_pos [[position]];
    float  psize    [[point_size]];
    float  view_z   [[flat]];
    half2  sc_foam  [[flat]];
};

struct FluidDepthMrtFsOut {
    uint  depth_foam [[color(2)]];
};

vertex FluidDepthVsOut vs_fluid_depth(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    uint2 raw = visible[vid].pos;
    float3 view_pos = (u.view * float4(unpack_pos(raw), 1.0f)).xyz;
    float r = fluid_splat_radius(u);
    float zc = view_pos.z;
    FluidDepthVsOut out;
    if (!(zc < -0.5f)) {
        out.clip_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        out.psize    = 0.0f;
        out.view_z   = -1e5f;
        out.sc_foam  = half2(0.0h);
        return out;
    }
    float zf = min(zc + r, -0.55f);
    float inv_neg_zc = 1.0f / max(-zc, 0.55f);
    float rpx = r * u.proj[1][1] * inv_neg_zc * 0.5f / u.texel_size.y;
    float nx = u.proj[0][0] * view_pos.x * inv_neg_zc;
    float ny = u.proj[1][1] * view_pos.y * inv_neg_zc;
    float w_zf = -zf;
    float psize = clamp(2.0f * rpx + 0.5f, 1.0f, 511.0f);

    out.clip_pos = float4(nx * w_zf, ny * w_zf, u.proj[2][2] * zf + u.proj[3][2], w_zf);
    out.psize    = psize;
    out.view_z   = zc;
    out.sc_foam  = half2(half(min(psize / max(rpx, 1e-4f), 65000.0f)), half(saturate(unpack_speed(raw) * 0.35f)));
    return out;
}

fragment FluidDepthMrtFsOut fs_fluid_depth_mrt(
    FluidDepthVsOut in [[stage_in]],
    float2 pc [[point_coord]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    half2 uv = (half2(pc) - 0.5h) * in.sc_foam.x;
    half r2 = dot(uv, uv);
    if (!(r2 <= 1.0h)) discard_fragment();
    float nz = float(sqrt(1.0h - r2));
    float vz = min(in.view_z + nz * fluid_splat_radius(u), -0.55f);
    FluidDepthMrtFsOut out;
    out.depth_foam = pack_depth_foam(-vz, float(in.sc_foam.y));
    return out;
}

// =========================================================================
// 2. Half-Res Point-Sprite Additive Thickness Splat (r16float)
// =========================================================================

struct DepthOnlyOut {
    float depth [[depth(any)]];
};

fragment DepthOnlyOut fs_downsample_bg_depth_r32(
    float4 pos [[position]],
    texture2d<float, access::read> bg_depth_tex [[texture(0)]]
) {
    uint2 dims = uint2(bg_depth_tex.get_width(), bg_depth_tex.get_height());
    uint2 max_p = dims - 1u;
    uint2 base = uint2(pos.xy) * 2u;
    float d00 = bg_depth_tex.read(min(base, max_p)).r;
    float d10 = bg_depth_tex.read(min(base + uint2(1u, 0u), max_p)).r;
    float d01 = bg_depth_tex.read(min(base + uint2(0u, 1u), max_p)).r;
    float d11 = bg_depth_tex.read(min(base + uint2(1u, 1u), max_p)).r;
    float dmax = max(max(d00, d10), max(d01, d11));
    bool tail_x = ((dims.x & 1u) != 0u) && (base.x + 2u == max_p.x);
    bool tail_y = ((dims.y & 1u) != 0u) && (base.y + 2u == max_p.y);
    if (tail_x) {
        dmax = max(dmax, max(bg_depth_tex.read(uint2(max_p.x, min(base.y, max_p.y))).r,
                             bg_depth_tex.read(uint2(max_p.x, min(base.y + 1u, max_p.y))).r));
    }
    if (tail_y) {
        dmax = max(dmax, max(bg_depth_tex.read(uint2(min(base.x, max_p.x), max_p.y)).r,
                             bg_depth_tex.read(uint2(min(base.x + 1u, max_p.x), max_p.y)).r));
        if (tail_x) {
            dmax = max(dmax, bg_depth_tex.read(max_p).r);
        }
    }
    return DepthOnlyOut{ dmax };
}

kernel void finalize_thick_args(
    device uint* draw_args [[buffer(0)]],
    device uint* thick_args [[buffer(1)]],
    constant CullParams& cp [[buffer(2)]]
) {
    uint n = min(draw_args[0], cp.visible_cap);
    draw_args[0] = n;
    thick_args[0] = (n + 3u) >> 2u;
    thick_args[1] = 1u;
    thick_args[2] = 0u;
    thick_args[3] = 0u;
}

struct ThickVsOut {
    float4 clip_pos [[position]];
    float  psize    [[point_size]];
    half2  sc_rad   [[flat]];
};

vertex ThickVsOut vs_fluid_thick(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    uint2 raw = visible[vid << 2u].pos;
    float3 view_pos = (u.view * float4(unpack_pos(raw), 1.0f)).xyz;
    float r0 = fluid_splat_radius(u);
    float r = r0 * 2.0f;
    float zc = view_pos.z;
    ThickVsOut out;
    if (!(zc < -0.5f)) {
        out.clip_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        out.psize    = 0.0f;
        out.sc_rad   = half2(0.0h);
        return out;
    }
    float dc = -zc;
    float df = max(dc - r, 0.501f);
    float inv_dc = 1.0f / dc;
    float nx = u.proj[0][0] * view_pos.x * inv_dc;
    float ny = u.proj[1][1] * view_pos.y * inv_dc;
    float rpx = r * u.proj[1][1] * (1.0f / max(dc, 0.55f)) * 0.25f / u.texel_size.y;
    float psize = clamp(2.0f * rpx + 0.5f, 1.0f, 511.0f);
    float ts = u.render_flags.y > 0.0f ? u.render_flags.y : 1.0f;

    out.clip_pos = float4(nx * df, ny * df, u.proj[2][2] * (-df) + u.proj[3][2], df);
    out.psize    = psize;
    out.sc_rad   = half2(half(min(psize / max(rpx, 1e-4f), 65000.0f)), half(r0 * 0.753664f * ts));
    return out;
}

fragment float fs_fluid_thick(
    ThickVsOut in [[stage_in]],
    float2 pc [[point_coord]]
) {
    half2 uv = (half2(pc) - 0.5h) * in.sc_rad.x;
    half f = max(0.0h, 1.0h - dot(uv, uv));
    return float(f * f * in.sc_rad.y);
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

constant float W_COARSE[5] = {
    1.0f / (1.0f + (1.0f / 18.0f) + 0.5f * (1.0f / 18.0f) * (1.0f / 18.0f)),
    1.0f / (1.0f + (4.0f / 18.0f) + 0.5f * (4.0f / 18.0f) * (4.0f / 18.0f)),
    1.0f / (1.0f + (9.0f / 18.0f) + 0.5f * (9.0f / 18.0f) * (9.0f / 18.0f)),
    1.0f / (1.0f + (16.0f / 18.0f) + 0.5f * (16.0f / 18.0f) * (16.0f / 18.0f)),
    1.0f / (1.0f + (25.0f / 18.0f) + 0.5f * (25.0f / 18.0f) * (25.0f / 18.0f)),
};

constant float W_FINE[4] = {
    1.0f / (1.0f + (1.0f / 11.52f) + 0.5f * (1.0f / 11.52f) * (1.0f / 11.52f)),
    1.0f / (1.0f + (4.0f / 11.52f) + 0.5f * (4.0f / 11.52f) * (4.0f / 11.52f)),
    1.0f / (1.0f + (9.0f / 11.52f) + 0.5f * (9.0f / 11.52f) * (9.0f / 11.52f)),
    1.0f / (1.0f + (16.0f / 11.52f) + 0.5f * (16.0f / 11.52f) * (16.0f / 11.52f)),
};

inline void narrow_range_compute(
    uint2 gid,
    int2 dir,
    bool write_dry,
    texture2d<uint, access::read> src_tex,
    texture2d<uint, access::write> dst_tex,
    constant RenderUniforms& u
) {
    uint2 dims = uint2(src_tex.get_width(), src_tex.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    uint raw0 = src_tex.read(gid).r;
    if (raw0 >= 0xFFFFFF00u) {
        if (write_dry) dst_tex.write(uint4(0xFFFFFFFFu, 0u, 0u, 0u), gid);
        return;
    }

    float2 c = unpack_depth_foam(raw0);
    float d0 = c.x;
    int2 pix = int2(gid);
    int2 max_p = int2(dims) - 1;
    float r_world = fluid_splat_radius(u);
    float px_r = clamp(u.proj[1][1] * r_world / (d0 * u.texel_size.y * 2.0f), 1.0f, 22.0f);

    int stride = clamp(int(round(px_r * 0.48f)), 1, 6);
    float delta = r_world * 2.65f;
    float mu    = r_world;

    float d_front = delta;
    float d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;

    for (int i = 0; i < 5; i++) {
        int2 off = dir * ((i + 1) * stride);
        float2 sp = unpack_depth_foam(src_tex.read(uint2(clamp(pix + off, int2(0), max_p))).r);
        float2 sn = unpack_depth_foam(src_tex.read(uint2(clamp(pix - off, int2(0), max_p))).r);
        truong_yuksel_step(d0, sp, sn, W_COARSE[i], delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }

    dst_tex.write(uint4(pack_depth_foam(sum_d / sum_w, sum_f / sum_fw), 0u, 0u, 0u), gid);
}

kernel void ssfr_smooth_h2(
    texture2d<uint, access::read> src [[texture(0)]],
    texture2d<uint, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(1, 0), true, src, dst, u); }

kernel void ssfr_smooth_v2(
    texture2d<uint, access::read> src [[texture(0)]],
    texture2d<uint, access::write> dst [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) { narrow_range_compute(gid, int2(0, 1), false, src, dst, u); }

inline uint narrow_range_h1_tg(
    threadgroup const uint* row,
    int cx,
    float r_world
) {
    uint raw0 = row[cx];
    if (raw0 >= 0xFFFFFF00u) return 0xFFFFFFFFu;
    float2 c = unpack_depth_foam(raw0);
    float d0 = c.x;

    float delta = r_world * 2.35f;
    float mu    = r_world;

    float d_front = delta, d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;
    for (int i = 0; i < 4; i++) {
        int off = i + 1;
        float2 sp = unpack_depth_foam(row[cx + off]);
        float2 sn = unpack_depth_foam(row[cx - off]);
        truong_yuksel_step(d0, sp, sn, W_FINE[i], delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }
    return pack_depth_foam(sum_d / sum_w, sum_f / sum_fw);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ssfr_smooth_fine_fused(
    texture2d<uint, access::read> src_tex [[texture(0)]],
    texture2d<uint, access::write> dst_tex [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint s_any[8];
    threadgroup uint s_raw[40][16];
    threadgroup uint s_h[40][8];

    int2 dims  = int2(src_tex.get_width(), src_tex.get_height());
    int2 max_p = dims - 1;
    int2 base  = int2(tgid * uint2(8u, 32u));

    int px    = base.x + int(lid.x);
    int out_y = base.y + int(lid.y);
    uint raw_c = (px < dims.x && out_y < dims.y) ? src_tex.read(uint2(px, out_y)).r : 0xFFFFFFFFu;
    bool wet = (raw_c < 0xFFFFFF00u);
    uint sg_wet = simd_any(wet) ? 1u : 0u;
    if (simd_is_first()) s_any[sg] = sg_wet;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((s_any[0] | s_any[1] | s_any[2] | s_any[3] | s_any[4] | s_any[5] | s_any[6] | s_any[7]) == 0u) return;

    s_raw[lid.y + 4u][lid.x + 4u] = (px < dims.x && out_y < dims.y)
        ? raw_c
        : src_tex.read(uint2(clamp(px, 0, max_p.x), clamp(out_y, 0, max_p.y))).r;

    int rx_h = (lid.x < 4u) ? int(lid.x) : int(lid.x + 8u);
    int ry_h = int(lid.y) + 4;
    s_raw[ry_h][rx_h] = src_tex.read(uint2(clamp(base.x - 4 + rx_h, 0, max_p.x),
                                           clamp(base.y - 4 + ry_h, 0, max_p.y))).r;

    uint lin = lid.y * 8u + lid.x;
    if (lin < 128u) {
        int rx_v = int(lin & 15u);
        int r_idx = int(lin >> 4u);
        int ry_v = (r_idx < 4) ? r_idx : (r_idx + 32);
        s_raw[ry_v][rx_v] = src_tex.read(uint2(clamp(base.x - 4 + rx_v, 0, max_p.x),
                                               clamp(base.y - 4 + ry_v, 0, max_p.y))).r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r_world = fluid_splat_radius(u);
    s_h[lid.y][lid.x] = narrow_range_h1_tg(s_raw[lid.y], int(lid.x) + 4, r_world);
    if (lid.y < 8u) {
        s_h[lid.y + 32u][lid.x] = narrow_range_h1_tg(s_raw[lid.y + 32u], int(lid.x) + 4, r_world);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!wet) return;

    float2 c = unpack_depth_foam(s_h[lid.y + 4u][lid.x]);
    float d0 = c.x;

    float delta = r_world * 2.35f;
    float mu    = r_world;

    float d_front = delta, d_behind = delta;
    float sum_d = d0, sum_w = 1.0f;
    float sum_f = c.y, sum_fw = 1.0f;
    for (int i = 0; i < 4; i++) {
        int off = i + 1;
        float2 sp = unpack_depth_foam(s_h[int(lid.y) + 4 + off][lid.x]);
        float2 sn = unpack_depth_foam(s_h[int(lid.y) + 4 - off][lid.x]);
        truong_yuksel_step(d0, sp, sn, W_FINE[i], delta, mu, d_front, d_behind, sum_d, sum_w, sum_f, sum_fw);
    }
    dst_tex.write(uint4(pack_depth_foam(sum_d / sum_w, sum_f / sum_fw), 0u, 0u, 0u), uint2(px, out_y));
}

// =========================================================================
// 4. Photorealistic Linear-HDR Floating Sky-Water Composite
//    Snell Double-Refraction + TIR + Crystal Alpine Beer-Lambert + SSS
// =========================================================================

struct SsfrVsOut {
    float4 pos [[position]];
    float2 uv;
};

inline int mod_pos_i32(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

inline float vnoise2_periodic(float2 p, int px, int py) {
    int2 i0 = int2(floor(p));
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float x0 = float(mod_pos_i32(i0.x, px));
    float x1 = float(mod_pos_i32(i0.x + 1, px));
    float y0 = float(mod_pos_i32(i0.y, py));
    float y1 = float(mod_pos_i32(i0.y + 1, py));
    return mix(
        mix(alps_hash21(float2(x0, y0)), alps_hash21(float2(x1, y0)), u.x),
        mix(alps_hash21(float2(x0, y1)), alps_hash21(float2(x1, y1)), u.x),
        u.y
    );
}

inline int floor_div_i32(int num, int den) {
    return num < 0 ? (num - den + 1) / den : num / den;
}

inline float2 reduce_fine_lattice(int2 i) {
    int a = floor_div_i32(56 * i.x + 28 * i.y, 4816);
    int b = floor_div_i32(-28 * i.x + 72 * i.y, 4816);
    return float2(float(i.x - (72 * a - 28 * b)), float(i.y - (28 * a + 56 * b)));
}

inline float vnoise2_fine_periodic(float2 p) {
    int2 i0 = int2(floor(p));
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(
        mix(alps_hash21(reduce_fine_lattice(i0)), alps_hash21(reduce_fine_lattice(i0 + int2(1, 0))), u.x),
        mix(alps_hash21(reduce_fine_lattice(i0 + int2(0, 1))), alps_hash21(reduce_fine_lattice(i0 + int2(1, 1))), u.x),
        u.y
    );
}

kernel void bake_foam_lut(
    texture2d<float, access::write> out_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= 512u || gid.y >= 512u) return;
    float2 uv = (float2(gid) + 0.5f) * (1.0f / 512.0f);
    float w1 = vnoise2_periodic(uv * 30.0f, 30, 30);
    float w2 = vnoise2_periodic(uv * 30.0f + float2(7.3f, 13.7f), 30, 30);
    float2 q = uv * 20.0f;
    float streak = vnoise2_periodic(float2(q.x * 1.9f, q.y * 0.75f), 38, 15);
    float fine = vnoise2_fine_periodic(float2(q.x * 3.6f - q.y * 1.4f, q.x * 1.4f + q.y * 2.8f) + float2(5.1f, 11.4f));
    out_tex.write(float4(w1, w2, streak * 0.58f + fine * 0.42f, 1.0f), gid);
}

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

// Heitz height-correlated Smith-GGX specular lobe
inline half ggx_vis_hc_h(half ndv, half ndl, half a2) {
    half v2 = max(ndv * ndv, 1e-3h);
    half l2 = max(ndl * ndl, 1e-3h);
    half lv = (-1.0h + sqrt(1.0h + a2 * (1.0h - v2) / v2)) * 0.5h;
    half ll = (-1.0h + sqrt(1.0h + a2 * (1.0h - l2) / l2)) * 0.5h;
    return 1.0h / max(ndv * (1.0h + ll) + ndl * (1.0h + lv), 1e-3h);
}

inline half3 ggx_lobe_h(float3 n, float3 v, float3 l, half3 lc, float alpha, half inten) {
    float ndl = dot(n, l);
    if (ndl < 1e-3f) return half3(0.0h);
    float3 hv = v + l;
    float hlen2 = dot(hv, hv);
    if (hlen2 < 1e-8f) return half3(0.0h);
    float3 h = hv * rsqrt(hlen2);
    float ndh = max(dot(n, h), 0.0f);
    half vdh = half(max(dot(v, h), 0.0f));
    float a2 = alpha * alpha;
    float dd = ndh * ndh * (a2 - 1.0f) + 1.0f;
    half D = half(a2 / max(3.14159265f * dd * dd, 1e-6f));
    half m = 1.0h - vdh;
    half m2 = m * m;
    half F = 0.0204h + 0.9796h * m2 * m2 * m;
    half ndv = half(clamp(dot(n, v), 1e-3f, 1.0f));
    half ndl_h = half(ndl);
    half vis_ndl = ggx_vis_hc_h(ndv, ndl_h, half(a2)) * ndl_h;
    return lc * ((D * F * inten) * vis_ndl);
}

inline half dielectric_fresnel_h(half cosI, half ni, half nt, thread bool& is_tir) {
    half eta = ni / nt;
    half sin2T = eta * eta * max(0.0h, 1.0h - cosI * cosI);
    if (sin2T >= 1.0h) {
        is_tir = true;
        return 1.0h;
    }
    is_tir = false;
    half cosT = sqrt(1.0h - sin2T);
    half rs = (ni * cosI - nt * cosT) / max(ni * cosI + nt * cosT, 1e-3h);
    half rp = (nt * cosI - ni * cosT) / max(nt * cosI + ni * cosT, 1e-3h);
    return 0.5h * (rs * rs + rp * rp);
}

inline half3 bloom_soft_threshold(half3 c) {
    half l = max(c.r, max(c.g, c.b));
    if (!isfinite(l) || l <= 1e-4h) return half3(0.0h);
    if (l > 32.0h) return c * ((l - 1.575h) / l);
    const half thr = 1.35h;
    const half knee = 0.45h;
    half e = l - thr;
    half s = max(0.5h * (e + sqrt(e * e + knee * knee)) - 0.5h * knee, 0.0h);
    return c * (s / l);
}

fragment half4 fs_ssfr_composite(
    SsfrVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<uint, access::read> fluid_tex [[texture(0)]],
    texture2d<half, access::sample> bg_color_tex [[texture(1)]],
    texture2d<float, access::read> bg_depth_tex [[texture(2)]],
    texture2d<half, access::sample> thick_tex [[texture(3)]],
    texturecube<half, access::sample> alps_cube [[texture(4)]],
    texture2d<half, access::sample> foam_lut [[texture(5)]],
    texture2d<half, access::write> bloom_out [[texture(6)]]
) {
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    uint2 pix = uint2(in.pos.xy);
    uint2 dims = uint2(fluid_tex.get_width(), fluid_tex.get_height());
    int2 max_p = int2(dims) - 1;
    int2 ipix = int2(pix);

    half3 bg_unrefracted = bg_color_tex.read(pix).rgb;
    uint packed = fluid_tex.read(pix).r;
    half3 final_col = bg_unrefracted;
    if (packed < 0xFFFFFF00u) {
    float2 ds = unpack_depth_foam(packed);
    float d0 = ds.x;

    float2 texel = u.texel_size;
    float r_world = fluid_splat_radius(u);
    half speed_smooth = half(clamp(ds.y, 0.0f, 1.0f));

    float bg_hw = bg_depth_tex.read(pix).r;
    float d_bg = linearize_depth(bg_hw, u);
    float geo_depth = max(0.0f, d_bg - d0);

    half thick_raw = thick_tex.sample(lin_samp, in.uv, level(0.0f)).r;
    float thick_est = float(clamp(thick_raw * 3.4h, 0.0h, 28.0h));
    float eff_depth = min(geo_depth, max(thick_est, 0.06f));

    // Smooth 2-ring silhouette-safe normal reconstruction + Toksvig normal variance
    float3 vp0 = view_pos_from_depth(in.uv, d0, u);
    float thr_n = r_world * 2.6f;

    float d_r  = unpack_depth(fluid_tex.read(uint2(min(ipix + int2(1, 0), max_p))).r);
    float d_l  = unpack_depth(fluid_tex.read(uint2(max(ipix - int2(1, 0), int2(0)))).r);
    float d_d  = unpack_depth(fluid_tex.read(uint2(min(ipix + int2(0, 1), max_p))).r);
    float d_u  = unpack_depth(fluid_tex.read(uint2(max(ipix - int2(0, 1), int2(0)))).r);
    float d_r2 = unpack_depth(fluid_tex.read(uint2(min(ipix + int2(2, 0), max_p))).r);
    float d_l2 = unpack_depth(fluid_tex.read(uint2(max(ipix - int2(2, 0), int2(0)))).r);
    float d_d2 = unpack_depth(fluid_tex.read(uint2(min(ipix + int2(0, 2), max_p))).r);
    float d_u2 = unpack_depth(fluid_tex.read(uint2(max(ipix - int2(0, 2), int2(0)))).r);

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
    half sig2 = half(clamp(var_d / max(wtex * wtex, 1e-5f), 0.0f, 0.55f));

    float lap_sum = 0.0f, lap_cnt = 0.0f;
    if (ok_r2) { lap_sum += d_r2 - d0; lap_cnt += 1.0f; }
    if (ok_l2) { lap_sum += d_l2 - d0; lap_cnt += 1.0f; }
    if (ok_d2) { lap_sum += d_d2 - d0; lap_cnt += 1.0f; }
    if (ok_u2) { lap_sum += d_u2 - d0; lap_cnt += 1.0f; }
    half curvature = half((lap_cnt > 1.5f) ? max(0.0f, (lap_sum / lap_cnt) / r_world) : 0.0f);

    float3 world_pos = (u.inv_view * float4(vp0, 1.0f)).xyz;
    float3 v_world = normalize(u.camera_pos_time.xyz - world_pos);
    float t = u.camera_pos_time.w;

    float3 n_world_raw = normalize((u.inv_view * float4(n_view, 0.0f)).xyz);

    float edge = min(world_pos.x - 18.8f, 209.2f - world_pos.x);
    half m_box = half((1.0f - smoothstep(0.0f, r_world * 1.95f, edge)) * smoothstep(0.1f, 0.55f, abs(n_world_raw.x)));
    float3 n_world = normalize(mix(n_world_raw, float3(sign(n_world_raw.x), 0.0f, 0.0f), float(m_box) * 0.9f));
    bool is_underside = n_world.y < -0.35f && v_world.y < -0.05f;

    half top_surface = clamp(half(n_world.y), 0.0h, 1.0h) * (1.0h - m_box * 0.90h);
    float3 cap_grad = capillary_ripple_grad(world_pos, t);
    half ripple_amp = (0.026h + 0.052h * speed_smooth) * half(smoothstep(0.18f, 1.4f, eff_depth)) * (1.0h - 0.55h * sig2) * top_surface;
    n_world = normalize(n_world + cap_grad * float(ripple_amp));
    float3 n_view_rip = normalize((u.view * float4(n_world, 0.0f)).xyz);

    half light_int = half(u.light_params.x);
    half rim_glow  = half(u.light_params.y);
    float ca = u.light_params.z, sa = u.light_params.w;
    float3 sun_dir = env_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.62f * ca + 0.64f * sa, 0.45f, -0.62f * sa - 0.64f * ca));

    float3 I_v = normalize(vp0);
    float3 N_v = (dot(I_v, n_view_rip) < 0.0f) ? n_view_rip : -n_view_rip;
    float3 T0_v = refract(I_v, N_v, 1.0f / 1.333f);
    float slab_h = clamp(eff_depth * mix(1.0f, 0.35f, float(m_box)), 0.12f, 22.0f);
    float3 P1_v = vp0 + T0_v * (slab_h / max(-dot(T0_v, N_v), 0.25f));
    float d_proj = min(d_bg, d0 + 480.0f);
    float t_exit = max(0.0f, (-d_proj - P1_v.z) / min(T0_v.z, -0.15f));
    float3 P_bg_v = mix(P1_v + I_v * t_exit, P1_v + T0_v * (t_exit * 0.22f), 1.0f - float(m_box) * 0.75f);
    float4 cl_r = u.proj * float4(P_bg_v, 1.0f);
    float2 raw_uv = float2(cl_r.x / max(cl_r.w, 1e-4f) * 0.5f + 0.5f, 0.5f - cl_r.y / max(cl_r.w, 1e-4f) * 0.5f);
    float2 refr_off = raw_uv - in.uv;
    float off_len = length(refr_off);
    float max_off = mix(0.032f, 0.012f, float(m_box));
    if (off_len > max_off) refr_off *= (max_off / off_len);

    float2 edge_m = min(in.uv, 1.0f - in.uv);
    half edge_fade = half(smoothstep(0.0f, max_off * 1.8f, min(edge_m.x, edge_m.y)));
    refr_off *= float(edge_fade);

    float chose_scale = 0.0f;
    half refr_valid = 0.0h;
    float chosen_hw = bg_hw;
    float2 refr_uv = in.uv;
    for (int i = 0; i < 2; i++) {
        float s = (i == 0) ? 1.0f : 0.45f;
        float2 cuv = in.uv + refr_off * s;
        uint2 cpix = uint2(clamp(int2(cuv * float2(dims)), int2(0), max_p));
        float ch0 = bg_depth_tex.read(cpix).r;
        float cd_min = linearize_depth(ch0, u);
        if (cd_min < d0 + 60.0f) {
            float mh = min(ch0, min(min(bg_depth_tex.read(uint2(min(int2(cpix) + int2(1, 0), max_p))).r,
                                        bg_depth_tex.read(uint2(max(int2(cpix) - int2(1, 0), int2(0)))).r),
                                    min(bg_depth_tex.read(uint2(min(int2(cpix) + int2(0, 1), max_p))).r,
                                        bg_depth_tex.read(uint2(max(int2(cpix) - int2(0, 1), int2(0)))).r)));
            cd_min = linearize_depth(mh, u);
        }
        float w = smoothstep(d0 + 0.14f, d0 + 0.45f, cd_min);
        if (w > 0.5f) {
            chose_scale = s;
            refr_valid = half(w);
            refr_uv = cuv;
            chosen_hw = ch0;
            break;
        }
    }

    half3 refr_col = bg_unrefracted;
    if (chose_scale > 0.0f) {
        float2 uv_r = clamp(in.uv + refr_off * (chose_scale * 0.985f), texel, float2(1.0f) - texel);
        float2 uv_b = clamp(in.uv + refr_off * (chose_scale * 1.022f), texel, float2(1.0f) - texel);
        refr_col = half3(
            bg_color_tex.sample(lin_samp, uv_r, level(0.0f)).r,
            bg_color_tex.sample(lin_samp, refr_uv, level(0.0f)).g,
            bg_color_tex.sample(lin_samp, uv_b, level(0.0f)).b
        );
    }
    half3 bg_col = mix(bg_unrefracted, refr_col, refr_valid);
    float final_bg_hw = (chose_scale > 0.0f) ? chosen_hw : bg_hw;
    float final_bg_d  = (chose_scale > 0.0f) ? linearize_depth(chosen_hw, u) : d_bg;

    half sky_w = half(smoothstep(0.9990f, 0.9998f, bg_hw));
    half cube_fb = (1.0h - edge_fade) * sky_w;
    if (cube_fb > 0.002h) {
        half3 refr_dir_w = half3(refract(-v_world, n_world, 1.0f / 1.333f));
        bg_col = mix(bg_col, water_alpine_env_h(refr_dir_w, speed_smooth * 0.25h, alps_cube), cube_fb);
    }

    float refr_geo_depth = max(0.0f, final_bg_d - d0);
    half opt_depth = half(min(refr_geo_depth, max(thick_est, 0.06f)));

    half3 trans = half3(exp2(-opt_depth * 0.1255145h),
                        exp2(-opt_depth * 0.0334705h),
                        exp2(-opt_depth * 0.0133882h));
    half ndl_sun = saturate(half(dot(n_world, sun_dir)));
    half ndl_fill = saturate(half(dot(n_world, fill_dir)));
    half3 scatter_col = half3(0.03h, 0.34h, 0.48h) * (0.48h + 0.52h * ndl_sun + 0.20h * ndl_fill) * light_int;
    half thin = exp2(-opt_depth * 0.2593966h) * (1.0h - exp2(-opt_depth * 1.6590993h));
    half bl = saturate(half(dot(-v_world, sun_dir)) * 0.5h + 0.5h);
    half back = bl * bl * (0.5877735h + bl * (0.8236904h + bl * (-0.6241839h + bl * 0.2130976h)));
    half crest = min(1.3h, curvature * 2.2h + speed_smooth * 0.42h);
    half3 sss = half3(0.08h, 0.70h, 0.78h) * thin * (0.34h + 0.66h * back) * (0.44h + 0.56h * crest)
              * (0.55h + 0.70h * rim_glow) * light_int;
    half3 body_col = mix(scatter_col, bg_col, trans) + sss;

    half ndv = clamp(half(dot(n_world, v_world)), 0.001h, 1.0h);
    half rough = clamp(0.020h + 0.42h * speed_smooth * speed_smooth + 0.32h * clamp(curvature, 0.0h, 1.0h) + sig2 * 0.60h, 0.020h, 0.80h);

    bool is_tir = false;
    half fresnel;
    if (is_underside) {
        half f_u = dielectric_fresnel_h(ndv, 1.333h, 1.0h, is_tir);
        fresnel = is_tir ? 0.52h : (f_u * 0.65h);
    } else {
        half f_raw = dielectric_fresnel_h(ndv, 1.0h, 1.333h, is_tir);
        fresnel = mix(f_raw, f_raw * (1.0h - rough * 0.45h), 0.5h) * 0.88h;
    }

    half3 refl_dir = half3(reflect(-v_world, n_world));
    half3 env_col = water_alpine_env_h(refl_dir, rough, alps_cube);

    if (fresnel > 0.055h && top_surface > 0.45h && speed_smooth < 0.45h && !is_underside) {
        float3 rd_ssr = reflect(I_v, n_view_rip);
        if (rd_ssr.z < 0.80f) {
            float3 p_ssr = vp0 + n_view_rip * (r_world * 0.70f) + rd_ssr * 1.5f;
            float3 prev_ssr = p_ssr;
            float step_s = max(2.2f, -vp0.z * 0.022f);
            float2 hit_uv = in.uv;
            bool hit = false;
            bool hit_fluid = false;
            for (int i = 0; i < 4 && !hit; i++) {
                float4 cc = u.proj * float4(p_ssr, 1.0f);
                if (cc.w <= 0.1f) break;
                float2 suv = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f);
                if (suv.x < 0.0f || suv.x > 1.0f || suv.y < 0.0f || suv.y > 1.0f) break;
                uint2 sq = uint2(clamp(int2(suv * float2(dims)), int2(0), max_p));
                float fd = unpack_depth(fluid_tex.read(sq).r);
                float bd = linearize_depth(bg_depth_tex.read(sq).r, u);
                float sd = min(bd, (fd < 9e4f) ? fd : 1e9f);
                float th = (fd < bd && fd < 9e4f) ? (r_world * 2.5f) : (r_world * 10.0f);
                if (sd < 900.0f && -p_ssr.z >= sd - r_world * 0.5f && -p_ssr.z <= sd + th) {
                    hit = true;
                    hit_uv = suv;
                    hit_fluid = (fd < bd && fd < 9e4f);
                } else {
                    prev_ssr = p_ssr;
                    p_ssr += rd_ssr * step_s;
                    step_s *= 2.15f;
                }
            }
            for (int b = 0; b < 1 && hit; b++) {
                float3 mid = 0.5f * (prev_ssr + p_ssr);
                float4 cc = u.proj * float4(mid, 1.0f);
                if (cc.w <= 0.1f) break;
                float2 suv = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f);
                uint2 sq = uint2(clamp(int2(suv * float2(dims)), int2(0), max_p));
                float fd = unpack_depth(fluid_tex.read(sq).r);
                float sd = min(linearize_depth(bg_depth_tex.read(sq).r, u), (fd < 9e4f) ? fd : 1e9f);
                if (sd < 900.0f && -mid.z >= sd - r_world * 0.5f) {
                    p_ssr = mid;
                    hit_uv = suv;
                } else {
                    prev_ssr = mid;
                }
            }
            if (hit) {
                float2 he = min(hit_uv, 1.0f - hit_uv);
                half hfade = half(smoothstep(0.0f, 0.07f, min(he.x, he.y))) * (1.0h - rough * 0.65h);
                half3 hit_col = hit_fluid
                    ? (env_col * 0.85h + scatter_col * 0.40h)
                    : bg_color_tex.sample(lin_samp, hit_uv, level(0.0f)).rgb;
                env_col = mix(env_col, hit_col, clamp(hfade * 0.80h, 0.0h, 0.80h));
            }
        }
    }

    float sm = float(speed_smooth);
    float cr = clamp(float(curvature) * 1.5f, 0.0f, 1.0f);
    float a_cap   = sqrt(0.00463f * 0.00463f + (0.020f + 0.032f * sm + 0.048f * cr) * (0.020f + 0.032f * sm + 0.048f * cr) + float(sig2) * 0.08f);
    float a_broad = clamp(0.085f + 0.18f * sm + 0.24f * cr + float(sig2) * 0.14f, 0.05f, 0.65f);
    half3 spec_col = ggx_lobe_h(n_world, v_world, sun_dir, half3(1.0h, 0.98h, 0.93h), a_cap,   5.2h * light_int)
                   + ggx_lobe_h(n_world, v_world, sun_dir, half3(1.0h, 0.98h, 0.93h), a_broad, 2.2h * light_int)
                   + ggx_lobe_h(n_world, v_world, fill_dir, half3(0.75h, 0.88h, 1.0h), 0.36f,  0.55h * light_int);

    half meniscus = (final_bg_hw < 0.9990f && refr_geo_depth < 12.0f)
                        ? exp(half(-refr_geo_depth * 1.8f))
                        : 0.0h;

    half om = 1.0h - ndv;
    half om2 = om * om;
    half3 water_col = mix(body_col, env_col, clamp(fresnel, 0.02h, 0.94h)) + spec_col;
    water_col *= (1.0h - 0.24h * meniscus);
    water_col += half3(0.85h, 0.95h, 1.00h) * (meniscus * (om2 * om) * 0.55h * light_int);

    half crest_cue = smoothstep(0.24h, 0.72h, curvature);
    half cascade = smoothstep(0.78h, 1.0h, speed_smooth) * smoothstep(0.08h, 0.36h, curvature + (1.0h - half(n_world.y)) * 0.55h);
    half spray_cue = smoothstep(0.62h, 0.98h, speed_smooth) * (1.0h - smoothstep(0.35h, 1.8h, half(eff_depth)));
    half foam_energy = saturate(crest_cue * 0.78h + cascade * 0.68h + spray_cue * 0.52h);

    if (foam_energy > 0.08h) {
        constexpr sampler foam_samp(mag_filter::linear, min_filter::linear, address::repeat);
        float2 f_uv = float2(world_pos.x * 0.34f, (world_pos.z - world_pos.y * 0.68f - t * 8.2f) * 0.14f);
        half2 warp = foam_lut.sample(foam_samp, f_uv * (0.85f / 30.0f), level(0.0f)).rg - 0.5h;
        half wisp = foam_lut.sample(foam_samp, (f_uv + float2(warp) * 1.35f) * (1.0f / 20.0f), level(0.0f)).b;

        half soft_a = smoothstep(0.62h - foam_energy * 0.42h, 0.86h - foam_energy * 0.26h, wisp)
                    * smoothstep(0.08h, 0.36h, foam_energy);
        half core_a = smoothstep(0.74h - foam_energy * 0.36h, 0.92h - foam_energy * 0.20h, wisp)
                    * smoothstep(0.32h, 0.82h, foam_energy);
        half lighting = (0.64h + 0.32h * ndl_sun + 0.14h * ndl_fill) * (0.76h + 0.24h * light_int);
        half3 foam_col = mix(half3(0.80h, 0.95h, 0.99h), half3(0.98h, 0.99h, 1.0h), core_a) * lighting;
        water_col = mix(water_col, foam_col, min(soft_a * 0.42h + core_a * 0.40h, 0.76h));
    }

    half thin01 = (1.0h - smoothstep(0.04h, 0.55h, half(thick_est))) * (1.0h - m_box);
    if (thin01 > 0.02h) {
        half spray = thin01 * smoothstep(0.45h, 0.88h, speed_smooth);
        water_col += env_col * (thin01 * 0.35h * om2);
        water_col = mix(water_col, half3(0.92h, 0.97h, 1.02h) * (0.65h + 0.85h * ndl_sun) * light_int, spray * 0.42h);
    }

    int nvalid = int(ok_r) + int(ok_l) + int(ok_d) + int(ok_u);
    half rim_cov = 1.0h;
    if (nvalid < 4) {
        half cover = 0.35h + 0.65h * (half(nvalid) * 0.25h);
        half thick_fade = clamp(0.32h + thick_raw * 1.8h, 0.32h, 1.0h);
        rim_cov = cover * thick_fade;
    }
    half edge_alpha = max(smoothstep(0.0h, mix(0.14h, 0.04h, m_box), opt_depth) * rim_cov, meniscus * 0.85h);
    final_col = mix(bg_unrefracted, water_col, clamp(edge_alpha, 0.0h, 1.0h));
    }

    half3 bsum = quad_sum(bloom_soft_threshold(final_col) * 0.25h);
    if (((pix.x | pix.y) & 1u) == 0u) {
        uint2 bpix = pix >> 1u;
        if (bpix.x < bloom_out.get_width() && bpix.y < bloom_out.get_height()) {
            bloom_out.write(half4(bsum, 1.0h), bpix);
        }
    }
    return half4(final_col, 1.0h);
}

// =========================================================================
// 5. Dual-Kawase HDR Bloom (Water Sun-Glints & Sun Halo Only)
// =========================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void cs_bloom_down0(
    texture2d<half, access::sample> src [[texture(0)]],
    texture2d<half, access::write> dst  [[texture(1)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 0.5f;
    half3 c = bloom_soft_threshold(src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb)
            + bloom_soft_threshold(src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb)
            + bloom_soft_threshold(src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb)
            + bloom_soft_threshold(src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb);
    dst.write(half4(c * 0.25h, 1.0h), gid);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void cs_bloom_down(
    texture2d<half, access::sample> src [[texture(0)]],
    texture2d<half, access::write> dst  [[texture(1)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 0.65f;
    half3 c = src.sample(lin_samp, uv, level(0.0f)).rgb * 0.5h
            + (src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb
             + src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb
             + src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb
             + src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb) * 0.125h;
    dst.write(half4(c, 1.0h), gid);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void cs_bloom_up(
    texture2d<half, access::sample> low_src  [[texture(0)]],
    texture2d<half, access::sample> high_src [[texture(1)]],
    texture2d<half, access::write> dst       [[texture(2)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint2 dims = uint2(dst.get_width(), dst.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 inv = 1.0f / float2(dims);
    float2 uv = (float2(gid) + 0.5f) * inv;
    float2 o = inv * 1.14f;
    half3 up = (low_src.sample(lin_samp, uv + float2(-o.x, -o.y), level(0.0f)).rgb
              + low_src.sample(lin_samp, uv + float2( o.x, -o.y), level(0.0f)).rgb
              + low_src.sample(lin_samp, uv + float2(-o.x,  o.y), level(0.0f)).rgb
              + low_src.sample(lin_samp, uv + float2( o.x,  o.y), level(0.0f)).rgb) * 0.25h;
    half3 hi = high_src.sample(lin_samp, uv, level(0.0f)).rgb;
    dst.write(half4(hi * 0.65h + up * 0.85h, 1.0h), gid);
}

// =========================================================================
// 6. Final Unified AgX HDR -> Display sRGB Tone-Map + Bloom + Subtle Vignette
// =========================================================================

fragment half4 fs_tonemap_agx(
    SsfrVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<half, access::sample> hdr_tex   [[texture(0)]],
    texture2d<half, access::sample> bloom_tex [[texture(1)]]
) {
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    half3 hdr = hdr_tex.sample(lin_samp, in.uv, level(0.0f)).rgb;
    half3 bloom = bloom_tex.sample(lin_samp, in.uv, level(0.0f)).rgb;

    half3 col = hdr + bloom * 0.32h;

    half aspect = half(u.texel_size.y / max(u.texel_size.x, 1e-5f));
    half2 vc = half2(in.uv - 0.5f) * half2(aspect, 1.0h);
    half vig = 1.0h - 0.12h * smoothstep(0.12h, 0.92h, dot(vc, vc));
    col *= vig;

    half3 srgb = agx_tonemap_h(col, 1.04h);

    half dither = half((alps_ign(in.pos.xy, 0.0f) - 0.5f) * (1.0f / 255.0f));
    return half4(clamp(srgb + dither, 0.0h, 1.0h), 1.0h);
}
