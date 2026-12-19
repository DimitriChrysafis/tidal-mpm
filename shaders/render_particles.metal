#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

inline uint depth_key_far(float dist, uint gen_base) {
    return gen_base | ((0x7f800000u - as_type<uint>(dist)) >> 7u);
}

inline uint depth_key_near(float dist, uint gen_base) {
    return gen_base | (((0x7f800000u - as_type<uint>(dist)) + 127u) >> 7u);
}

inline float3 speed_to_color(float value) {
    float3 col0 = float3(0.05f, 0.09f, 0.24f);
    float3 col1 = float3(0.06f, 0.36f, 0.62f);
    float3 col2 = float3(0.08f, 0.68f, 0.78f);
    float3 col3 = float3(0.42f, 0.88f, 0.92f);
    float3 col4 = float3(0.95f, 0.98f, 1.00f);

    if (value < 0.25f) return mix(col0, col1, value * 4.0f);
    if (value < 0.50f) return mix(col1, col2, (value - 0.25f) * 4.0f);
    if (value < 0.78f) return mix(col2, col3, (value - 0.50f) * 3.5714286f);
    return mix(col3, col4, (value - 0.78f) * 4.5454545f);
}

kernel void bake_static_cover(
    texture2d<float, access::read> static_depth [[texture(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    device uint* static_cover [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = static_depth.get_width();
    uint h = static_depth.get_height();
    uint f2w = ((w + 63u) & ~63u) >> 1u;
    uint f2h = ((h + 63u) & ~63u) >> 1u;
    if (gid.x >= f2w || gid.y >= f2h) return;

    uint x0 = gid.x << 1u;
    uint y0 = gid.y << 1u;
    uint key = 0u;
    if (x0 + 1u < w && y0 + 1u < h) {
        float hw00 = static_depth.read(uint2(x0, y0)).r;
        float hw10 = static_depth.read(uint2(x0 + 1u, y0)).r;
        float hw01 = static_depth.read(uint2(x0, y0 + 1u)).r;
        float hw11 = static_depth.read(uint2(x0 + 1u, y0 + 1u)).r;
        float hw_max = max(max(hw00, hw10), max(hw01, hw11));
        if (hw_max < 0.999995f) {
            float d_max = u.proj[3][2] / (hw_max + u.proj[2][2]);
            float d_safe = max(0.05f, d_max * 1.0005f + 0.15f);
            key = (0x7f800000u - as_type<uint>(d_safe)) >> 7u;
        }
    }
    static_cover[gid.y * f2w + gid.x] = key;
}

[[max_total_threads_per_threadgroup(64)]]
kernel void mark_spheres(
    device const uint2* particles [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    constant CullParams& cp [[buffer(2)]],
    device atomic_uint* hiz [[buffer(3)]],
    device const uint* vis_bits [[buffer(7)]],
    device const uint* static_cover [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cp.particle_count) return;

    float v02 = u.view[0][2];
    bool rev = (fabs(v02) >= 0.15f) ? (v02 > 0.0f) : (u.view[2][2] > 0.0f);
    uint pid = rev ? (cp.particle_count - 1u - gid) : gid;

    if ((cp.mark_all & 1u) == 0u && ((vis_bits[pid >> 5u] >> (pid & 31u)) & 1u) == 0u && ((pid + cp.frame_index) & 15u) != 0u) return;

    float radius = (u.render_flags.x > 0.5f) ? (max(0.80f * (u.render_flags.w > 0.0f ? u.render_flags.w : 1.0f), u.half_size * 1.50f) * 0.92f) : u.half_size;
    float3 pos = unpack_pos(particles[pid]);
    float3 view_pos = (u.view * float4(pos, 1.0f)).xyz;
    float d = -view_pos.z;
    if (d <= radius + 0.25f || d >= 3800.0f) return;

    float inv_d = 1.0f / d;
    float fx = u.proj[0][0];
    float fy = u.proj[1][1];
    float nx = fx * view_pos.x * inv_d;
    float ny = fy * view_pos.y * inv_d;
    float rx = fabs(fx) * radius * inv_d;
    float ry = fabs(fy) * radius * inv_d;

    if (nx + rx < -1.0f || nx - rx > 1.0f || ny + ry < -1.0f || ny - ry > 1.0f) return;

    float wf = float(cp.w);
    float hf = float(cp.h);
    float rx_px = rx * wf * 0.5f;
    float ry_px = ry * hf * 0.5f;
    float min_r = min(rx_px, ry_px);
    float cx = (nx * 0.5f + 0.5f) * wf;
    float cy = (0.5f - ny * 0.5f) * hf;
    uint gen_base = cp.gen_base;
    uint max_key = depth_key_far(max(0.05f, d - radius * 0.99f), gen_base);
    uint pw = cp.pad_w;

    int px_i = int(floor(cx));
    int py_i = int(floor(cy));
    if ((cp.mark_all & 2u) != 0u && min_r < 2.0f) {
        int s2x = clamp(px_i >> 1, 0, int(cp.fmin2_w) - 1);
        int s2y = clamp(py_i >> 1, 0, int(cp.fmin2_h) - 1);
        uint sc = static_cover[uint(s2y) * cp.fmin2_w + uint(s2x)];
        if (sc != 0u && (gen_base | sc) >= max_key) return;
    }

    if (min_r < 0.50f) {
        if (px_i >= 0 && px_i < int(cp.w) && py_i >= 0 && py_i < int(cp.h)) {
            float dx = (fabs(float(px_i) + 0.5f - cx) + 0.02f) / max(rx_px, 1e-4f);
            float dy = (fabs(float(py_i) + 0.5f - cy) + 0.02f) / max(ry_px, 1e-4f);
            float r2 = dx * dx + dy * dy;
            if (r2 < 0.985f) {
                uint idx = uint(py_i) * pw + uint(px_i);
                uint cur = atomic_load_explicit(&hiz[idx], memory_order_relaxed);
                if (cur < max_key) {
                    uint key = depth_key_far(max(0.05f, d - radius * sqrt(1.0f - r2) * 0.99f), gen_base);
                    if (cur < key) atomic_fetch_max_explicit(&hiz[idx], key, memory_order_relaxed);
                }
            }
        }
        return;
    }

    if (min_r >= 4.0f) {
        uint cw = cp.coarse_w;
        uint c_off = cp.off_coarse;
        if (min_r >= 16.0f) {
            uint cmx = uint(clamp(int(floor(cx * 0.015625f)), 0, int(cp.mega_w) - 1));
            uint cmy = uint(clamp(int(floor(cy * 0.015625f)), 0, int(cp.mega_h) - 1));
            if (atomic_load_explicit(&hiz[cp.off_mega + cmy * cp.mega_w + cmx], memory_order_relaxed) >= max_key) return;

            uint csx = uint(clamp(int(floor(cx * 0.0625f)), 0, int(cp.super_w) - 1));
            uint csy = uint(clamp(int(floor(cy * 0.0625f)), 0, int(cp.super_h) - 1));
            if (atomic_load_explicit(&hiz[cp.off_super + csy * cp.super_w + csx], memory_order_relaxed) >= max_key) return;
        }

        float cu = cx * 0.25f;
        float cv = cy * 0.25f;
        float cr_x = rx_px * 0.25f;
        float cr_y = ry_px * 0.25f;
        int ccx4 = clamp(int(floor(cu)), 0, int(cw) - 1);
        int ccy4 = clamp(int(floor(cv)), 0, int(cp.coarse_h) - 1);
        if (atomic_load_explicit(&hiz[c_off + uint(ccy4) * cw + uint(ccx4)], memory_order_relaxed) >= max_key) return;

        if (min_r >= 64.0f) {
            float mu = cx * 0.015625f;
            float mv = cy * 0.015625f;
            float mr_x = rx_px * 0.015625f;
            float mr_y = ry_px * 0.015625f;
            uint mw = cp.mega_w;
            int mx0 = max(0, int(ceil(mu - mr_x)));
            int mx1 = min(int(mw) - 1, int(floor(mu + mr_x)) - 1);
            int my0 = max(0, int(ceil(mv - mr_y)));
            int my1 = min(int(cp.mega_h) - 1, int(floor(mv + mr_y)) - 1);
            if (mx0 <= mx1 && my0 <= my1) {
                float inv_mrx = 1.0f / mr_x;
                float inv_mry = 1.0f / mr_y;
                uint m_off = cp.off_mega;
                for (int my = my0; my <= my1; my++) {
                    float dy_far = (fabs(float(my) + 0.5f - mv) + 0.5f) * inv_mry;
                    float dy2 = dy_far * dy_far;
                    if (dy2 >= 0.96f) continue;
                    float x_span = sqrt(0.96f - dy2) * mr_x - 0.5f;
                    if (x_span <= 0.0f) continue;
                    int rx0 = max(mx0, int(ceil(mu - x_span - 0.5f)));
                    int rx1 = min(mx1, int(floor(mu + x_span - 0.5f)));
                    uint row = m_off + uint(my) * mw;
                    for (int mx = rx0; mx <= rx1; mx++) {
                        float dx_far = (fabs(float(mx) + 0.5f - mu) + 0.5f) * inv_mrx;
                        float r2_far = dx_far * dx_far + dy2;
                        if (r2_far >= 0.96f) continue;
                        uint idx = row + uint(mx);
                        uint cur = atomic_load_explicit(&hiz[idx], memory_order_relaxed);
                        if (cur < max_key) {
                            uint key = depth_key_far(max(0.05f, d - radius * sqrt(1.0f - r2_far) * 0.98f), gen_base);
                            if (cur < key) atomic_fetch_max_explicit(&hiz[idx], key, memory_order_relaxed);
                        }
                    }
                }
            }
            if (min_r >= 96.0f) return;
        }

        if (min_r >= 16.0f) {
            float su = cx * 0.0625f;
            float sv = cy * 0.0625f;
            float sr_x = rx_px * 0.0625f;
            float sr_y = ry_px * 0.0625f;
            uint sw = cp.super_w;
            int sx0 = max(0, int(ceil(su - sr_x)));
            int sx1 = min(int(sw) - 1, int(floor(su + sr_x)) - 1);
            int sy0 = max(0, int(ceil(sv - sr_y)));
            int sy1 = min(int(cp.super_h) - 1, int(floor(sv + sr_y)) - 1);
            if (sx0 <= sx1 && sy0 <= sy1) {
                float inv_srx = 1.0f / sr_x;
                float inv_sry = 1.0f / sr_y;
                uint s_off = cp.off_super;
                for (int sy = sy0; sy <= sy1; sy++) {
                    float dy_far = (fabs(float(sy) + 0.5f - sv) + 0.5f) * inv_sry;
                    float dy2 = dy_far * dy_far;
                    if (dy2 >= 0.96f) continue;
                    float x_span = sqrt(0.96f - dy2) * sr_x - 0.5f;
                    if (x_span <= 0.0f) continue;
                    int rx0 = max(sx0, int(ceil(su - x_span - 0.5f)));
                    int rx1 = min(sx1, int(floor(su + x_span - 0.5f)));
                    uint row = s_off + uint(sy) * sw;
                    for (int sx = rx0; sx <= rx1; sx++) {
                        float dx_far = (fabs(float(sx) + 0.5f - su) + 0.5f) * inv_srx;
                        float r2_far = dx_far * dx_far + dy2;
                        if (r2_far >= 0.96f) continue;
                        uint idx = row + uint(sx);
                        uint cur = atomic_load_explicit(&hiz[idx], memory_order_relaxed);
                        if (cur < max_key) {
                            uint key = depth_key_far(max(0.05f, d - radius * sqrt(1.0f - r2_far) * 0.98f), gen_base);
                            if (cur < key) atomic_fetch_max_explicit(&hiz[idx], key, memory_order_relaxed);
                        }
                    }
                }
            }
            if (min_r >= 24.0f) return;
        }

        int cx0 = max(0, int(ceil(cu - cr_x)));
        int cx1 = min(int(cw) - 1, int(floor(cu + cr_x)) - 1);
        int cy0 = max(0, int(ceil(cv - cr_y)));
        int cy1 = min(int(cp.coarse_h) - 1, int(floor(cv + cr_y)) - 1);
        if (cx0 <= cx1 && cy0 <= cy1) {
            float inv_crx = 1.0f / cr_x;
            float inv_cry = 1.0f / cr_y;
            for (int cy_i = cy0; cy_i <= cy1; cy_i++) {
                float dy_far = (fabs(float(cy_i) + 0.5f - cv) + 0.5f) * inv_cry;
                float dy2 = dy_far * dy_far;
                if (dy2 >= 0.96f) continue;
                float x_span = sqrt(0.96f - dy2) * cr_x - 0.5f;
                if (x_span <= 0.0f) continue;
                int rx0 = max(cx0, int(ceil(cu - x_span - 0.5f)));
                int rx1 = min(cx1, int(floor(cu + x_span - 0.5f)));
                uint row = c_off + uint(cy_i) * cw;
                for (int cx_i = rx0; cx_i <= rx1; cx_i++) {
                    float dx_far = (fabs(float(cx_i) + 0.5f - cu) + 0.5f) * inv_crx;
                    float r2_far = dx_far * dx_far + dy2;
                    if (r2_far >= 0.96f) continue;
                    uint idx = row + uint(cx_i);
                    uint cur = atomic_load_explicit(&hiz[idx], memory_order_relaxed);
                    if (cur < max_key) {
                        uint key = depth_key_far(max(0.05f, d - radius * sqrt(1.0f - r2_far) * 0.98f), gen_base);
                        if (cur < key) atomic_fetch_max_explicit(&hiz[idx], key, memory_order_relaxed);
                    }
                }
            }
        }
        if (min_r >= 10.0f) return;
    }

    int px0 = max(0, max(int(ceil(cx - rx_px - 0.52f)), px_i - 8));
    int px1 = min(int(cp.w) - 1, min(int(floor(cx + rx_px - 0.48f)), px_i + 8));
    int py0 = max(0, max(int(ceil(cy - ry_px - 0.52f)), py_i - 8));
    int py1 = min(int(cp.h) - 1, min(int(floor(cy + ry_px - 0.48f)), py_i + 8));
    if (px0 > px1 || py0 > py1) return;

    int ccx = clamp(px_i, px0, px1);
    int ccy = clamp(py_i, py0, py1);
    if (atomic_load_explicit(&hiz[uint(ccy) * pw + uint(ccx)], memory_order_relaxed) >= max_key) return;

    float inv_rx = 1.0f / rx_px;
    float inv_ry = 1.0f / ry_px;
    for (int py = py0; py <= py1; py++) {
        float dy_far = (fabs(float(py) + 0.5f - cy) + 0.02f) * inv_ry;
        float dy2 = dy_far * dy_far;
        if (dy2 >= 0.985f) continue;
        float x_span = sqrt(0.985f - dy2) * rx_px - 0.02f;
        if (x_span <= 0.0f) continue;
        int rx0 = max(px0, int(ceil(cx - x_span - 0.5f)));
        int rx1 = min(px1, int(floor(cx + x_span - 0.5f)));
        uint row = uint(py) * pw;
        for (int px = rx0; px <= rx1; px++) {
            float dx_far = (fabs(float(px) + 0.5f - cx) + 0.02f) * inv_rx;
            float r2_far = dx_far * dx_far + dy2;
            if (r2_far >= 0.985f) continue;
            uint idx = row + uint(px);
            uint cur = atomic_load_explicit(&hiz[idx], memory_order_relaxed);
            if (cur < max_key) {
                uint key = depth_key_far(max(0.05f, d - radius * sqrt(1.0f - r2_far) * 0.99f), gen_base);
                if (cur < key) atomic_fetch_max_explicit(&hiz[idx], key, memory_order_relaxed);
            }
        }
    }
}

kernel void build_coarse(
    constant CullParams& cp [[buffer(2)]],
    device uint* hiz [[buffer(3)]],
    device const uint* static_cover [[buffer(8)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 wg_id [[threadgroup_position_in_grid]]
) {
    threadgroup uint wg_c[256];
    threadgroup uint wg_s[16];
    threadgroup uint wg_s_out[16];

    uint pw = cp.pad_w;
    uint cw = cp.coarse_w;
    uint sw = cp.super_w;
    uint mw = cp.mega_w;
    uint f2w = cp.fmin2_w;
    uint gb = cp.gen_base;
    bool use_static = (cp.mark_all & 2u) != 0u;

    uint midx = wg_id.y * mw + wg_id.x;
    uint mega_in = max(hiz[cp.off_mega + midx], gb);

    uint si = lid >> 4u;
    uint ci = lid & 15u;
    uint lx = ((si & 3u) << 2u) | (ci & 3u);
    uint ly = ((si >> 2u) << 2u) | (ci >> 2u);
    uint cx = (wg_id.x << 4u) + lx;
    uint cy = (wg_id.y << 4u) + ly;
    uint sidx = (cy >> 2u) * sw + (cx >> 2u);
    if (ci == 0u) {
        wg_s[si] = max(hiz[cp.off_super + sidx], gb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint super_in = wg_s[si];
    uint top_push = max(super_in, mega_in);

    uint r0 = (cy << 2u) * pw + (cx << 2u);
    uint r1 = r0 + pw;
    uint r2 = r1 + pw;
    uint r3 = r2 + pw;
    uint s2_0 = (cy << 1u) * f2w + (cx << 1u);
    uint s2_1 = s2_0 + f2w;
    uint st00 = use_static ? static_cover[s2_0] : 0u;
    uint st10 = use_static ? static_cover[s2_0 + 1u] : 0u;
    uint st01 = use_static ? static_cover[s2_1] : 0u;
    uint st11 = use_static ? static_cover[s2_1 + 1u] : 0u;
    uint f00 = max(min(min(hiz[r0], hiz[r0 + 1u]), min(hiz[r1], hiz[r1 + 1u])), gb | st00);
    uint f10 = max(min(min(hiz[r0 + 2u], hiz[r0 + 3u]), min(hiz[r1 + 2u], hiz[r1 + 3u])), gb | st10);
    uint f01 = max(min(min(hiz[r2], hiz[r2 + 1u]), min(hiz[r3], hiz[r3 + 1u])), gb | st01);
    uint f11 = max(min(min(hiz[r2 + 2u], hiz[r2 + 3u]), min(hiz[r3 + 2u], hiz[r3 + 3u])), gb | st11);
    uint m_fine = min(min(f00, f10), min(f01, f11));

    uint c_off = cp.off_coarse + cy * cw + cx;
    uint c_push = max(max(hiz[c_off], gb), top_push);
    uint m = max(m_fine, c_push);
    hiz[c_off] = m;

    uint b2 = cp.off_fmin2 + s2_0;
    hiz[b2] = max(f00, c_push);
    hiz[b2 + 1u] = max(f10, c_push);
    hiz[b2 + f2w] = max(f01, c_push);
    hiz[b2 + f2w + 1u] = max(f11, c_push);

    wg_c[lid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ci == 0u) {
        uint base = si << 4u;
        uint sm = 0xffffffffu;
        for (uint i = 0u; i < 16u; i++) {
            sm = min(sm, wg_c[base + i]);
        }
        sm = max(sm, top_push);
        hiz[cp.off_super + sidx] = sm;
        wg_s_out[si] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint mm = 0xffffffffu;
        for (uint i = 0u; i < 16u; i++) {
            mm = min(mm, wg_s_out[i]);
        }
        hiz[cp.off_mega + midx] = max(mm, mega_in);
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void cull_bins(
    device const uint4* active_bins [[buffer(0)]],
    device const uint2* bin_bounds [[buffer(1)]],
    constant RenderUniforms& u [[buffer(2)]],
    constant CullParams& cp [[buffer(3)]],
    device const uint* hiz [[buffer(4)]],
    device uint2* surviving [[buffer(5)]],
    device atomic_uint* cull_ind [[buffer(7)]],
    uint wg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint4 ab = active_bins[wg_id];
    uint start = ab.y;
    uint end = ab.z;
    if (start >= end) return;
    uint2 bb = bin_bounds[wg_id];
    int3 bb_lo = int3(int(bb.x >> 20u), int((bb.x >> 10u) & 1023u), int(bb.x & 1023u));
    int3 bb_hi = int3(int(bb.y >> 20u), int((bb.y >> 10u) & 1023u), int(bb.y & 1023u));
    if (bb_lo.x > bb_hi.x || bb_lo.y > bb_hi.y || bb_lo.z > bb_hi.z) return;

    float radius = (u.render_flags.x > 0.5f) ? max(0.80f * (u.render_flags.w > 0.0f ? u.render_flags.w : 1.0f), u.half_size * 1.50f) : u.half_size;
    float r = radius + 0.05f;
    float3 lo = float3(bb_lo);
    float3 hi = float3(bb_hi + int3(1));
    float3 bmin = lo - r;
    float3 bmax = hi + r;

    float d_min = 1e30f;
    float d_max = -1e30f;
    float nx0 = 1e30f, nx1 = -1e30f, ny0 = 1e30f, ny1 = -1e30f;
    float fx = u.proj[0][0];
    float fy = u.proj[1][1];
    float abs_fx = fabs(fx);
    float abs_fy = fabs(fy);

    for (uint c = 0u; c < 8u; c++) {
        float3 p = float3((c & 1u) ? bmax.x : bmin.x,
                          (c & 2u) ? bmax.y : bmin.y,
                          (c & 4u) ? bmax.z : bmin.z);
        float3 vp = (u.view * float4(p, 1.0f)).xyz;
        float d = -vp.z;
        d_min = min(d_min, d);
        d_max = max(d_max, d);
        if (d > 0.25f) {
            float inv_d = 1.0f / d;
            float nx = fx * vp.x * inv_d;
            float ny = fy * vp.y * inv_d;
            nx0 = min(nx0, nx); nx1 = max(nx1, nx);
            ny0 = min(ny0, ny); ny1 = max(ny1, ny);
        }
    }

    if (d_max <= 0.25f || d_min > 3800.0f) return;

    bool keep = false;
    if (d_min <= 0.25f) {
        keep = true;
    } else if (!(nx1 < -1.0f || nx0 > 1.0f || ny1 < -1.0f || ny0 > 1.0f)) {
        float wf = float(cp.w);
        float hf = float(cp.h);
        int px0 = max(0, int(floor((nx0 * 0.5f + 0.5f) * wf)));
        int px1 = min(int(cp.w) - 1, int(floor((nx1 * 0.5f + 0.5f) * wf)));
        int py0 = max(0, int(floor((0.5f - ny1 * 0.5f) * hf)));
        int py1 = min(int(cp.h) - 1, int(floor((0.5f - ny0 * 0.5f) * hf)));
        if (px0 <= px1 && py0 <= py1) {
            uint front_key = depth_key_near(max(0.05f, d_min - 0.05f), cp.gen_base);
            int cx0 = px0 >> 2;
            int cx1 = px1 >> 2;
            int cy0 = py0 >> 2;
            int cy1 = py1 >> 2;

            bool higher_occ = false;
            if ((cx1 - cx0) >= 4 || (cy1 - cy0) >= 4) {
                uint sx0 = uint(cx0 >> 2), sx1 = uint(cx1 >> 2);
                uint sy0 = uint(cy0 >> 2), sy1 = uint(cy1 >> 2);
                if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
                    uint mx0 = sx0 >> 2u, mx1 = sx1 >> 2u;
                    uint my0 = sy0 >> 2u, my1 = sy1 >> 2u;
                    higher_occ = true;
                    for (uint my = my0; my <= my1 && higher_occ; my++) {
                        uint mrow = cp.off_mega + my * cp.mega_w;
                        for (uint mx = mx0; mx <= mx1; mx++) {
                            if (hiz[mrow + mx] <= front_key) { higher_occ = false; break; }
                        }
                    }
                }
                if (!higher_occ && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
                    higher_occ = true;
                    for (uint sy = sy0; sy <= sy1 && higher_occ; sy++) {
                        uint srow = cp.off_super + sy * cp.super_w;
                        for (uint sx = sx0; sx <= sx1; sx++) {
                            if (hiz[srow + sx] <= front_key) { higher_occ = false; break; }
                        }
                    }
                }
            }

            if (!higher_occ) {
                if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > 1024) {
                    keep = true;
                } else {
                    float inv_w2 = 2.0f / wf;
                    float inv_h2 = 2.0f / hf;
                    float inv_fx = 1.0f / abs_fx;
                    float inv_fy = 1.0f / abs_fy;
                    float rx_pad = 1.02f * r / d_min + 0.55f * inv_w2 * inv_fx;
                    float ry_pad = 1.02f * r / d_min + 0.55f * inv_h2 * inv_fy;
                    float3 cam = u.inv_view[3].xyz;
                    float3 ax = u.view[0].xyz;
                    float3 ay = u.view[1].xyz;
                    float3 az = u.view[2].xyz;
                    float4 fp0 = (cam.x > hi.x) ? float4(-ax, cam.x - hi.x) : ((cam.x < lo.x) ? float4(ax, lo.x - cam.x) : float4(0.0f));
                    float4 fp1 = (cam.y > hi.y) ? float4(-ay, cam.y - hi.y) : ((cam.y < lo.y) ? float4(ay, lo.y - cam.y) : float4(0.0f));
                    float4 fp2 = (cam.z > hi.z) ? float4(-az, cam.z - hi.z) : ((cam.z < lo.z) ? float4(az, lo.z - cam.z) : float4(0.0f));
                    float4 bp0 = (cam.x > lo.x) ? float4(-ax, cam.x - lo.x) : ((cam.x < hi.x) ? float4(ax, hi.x - cam.x) : float4(0.0f));
                    float4 bp1 = (cam.y > lo.y) ? float4(-ay, cam.y - lo.y) : ((cam.y < hi.y) ? float4(ay, hi.y - cam.y) : float4(0.0f));
                    float4 bp2 = (cam.z > lo.z) ? float4(-az, cam.z - lo.z) : ((cam.z < hi.z) ? float4(az, hi.z - cam.z) : float4(0.0f));

                    float sgn_x = fx > 0.0f ? 1.0f : -1.0f;
                    float sgn_y = fy > 0.0f ? 1.0f : -1.0f;
                    uint cw = cp.coarse_w;
                    uint c_off = cp.off_coarse;
                    bool lane_open = false;
                    int rows = cy1 - cy0 + 1;
                    int cols = cx1 - cx0 + 1;
                    int total = rows * cols;
                    for (int idx = int(lane); idx < total; idx += 32) {
                        int dy_t = idx / cols;
                        int dx_t = idx - dy_t * cols;
                        int cx = cx0 + dx_t;
                        int cy = cy0 + dy_t;
                        uint h = hiz[c_off + uint(cy) * cw + uint(cx)];
                        if (h <= front_key) {
                            float vx0 = ((float(cx * 4) * inv_w2 - 1.0f) / fx);
                            float vx1 = ((float((cx + 1) * 4) * inv_w2 - 1.0f) / fx);
                            float vy0 = ((1.0f - float((cy + 1) * 4) * inv_h2) / fy);
                            float vy1 = ((1.0f - float(cy * 4) * inv_h2) / fy);
                            if (sgn_x < 0.0f) { float t = vx0; vx0 = vx1; vx1 = t; }
                            if (sgn_y < 0.0f) { float t = vy0; vy0 = vy1; vy1 = t; }
                            vx0 -= rx_pad; vx1 += rx_pad;
                            vy0 -= ry_pad; vy1 += ry_pad;

                            float t_min = d_min;
                            float t_exit = 1e30f;
                            if (fp0.w > 0.0f) {
                                float s = max(fp0.x * vx0, fp0.x * vx1) + max(fp0.y * vy0, fp0.y * vy1) - fp0.z;
                                if (s <= 0.0f) continue;
                                t_min = max(t_min, fp0.w / s);
                            }
                            if (fp1.w > 0.0f) {
                                float s = max(fp1.x * vx0, fp1.x * vx1) + max(fp1.y * vy0, fp1.y * vy1) - fp1.z;
                                if (s <= 0.0f) continue;
                                t_min = max(t_min, fp1.w / s);
                            }
                            if (fp2.w > 0.0f) {
                                float s = max(fp2.x * vx0, fp2.x * vx1) + max(fp2.y * vy0, fp2.y * vy1) - fp2.z;
                                if (s <= 0.0f) continue;
                                t_min = max(t_min, fp2.w / s);
                            }
                            if (bp0.w > 0.0f) {
                                float sb = min(bp0.x * vx0, bp0.x * vx1) + min(bp0.y * vy0, bp0.y * vy1) - bp0.z;
                                if (sb > 0.0f) t_exit = min(t_exit, bp0.w / sb);
                            }
                            if (bp1.w > 0.0f) {
                                float sb = min(bp1.x * vx0, bp1.x * vx1) + min(bp1.y * vy0, bp1.y * vy1) - bp1.z;
                                if (sb > 0.0f) t_exit = min(t_exit, bp1.w / sb);
                            }
                            if (bp2.w > 0.0f) {
                                float sb = min(bp2.x * vx0, bp2.x * vx1) + min(bp2.y * vy0, bp2.y * vy1) - bp2.z;
                                if (sb > 0.0f) t_exit = min(t_exit, bp2.w / sb);
                            }
                            if (t_min <= t_exit) {
                                uint t_key = depth_key_near(max(0.05f, t_min - r - 0.02f), cp.gen_base);
                                if (h <= t_key) {
                                    lane_open = true;
                                    break;
                                }
                            }
                        }
                    }
                    keep = simd_any(lane_open);
                }
            }
        }
    }

    if (!keep) return;
    uint count = end - start;
    uint n_sub = (count + 255u) >> 8u;
    uint slot = 0u;
    if (lane == 0u) {
        slot = atomic_fetch_add_explicit(&cull_ind[4], n_sub, memory_order_relaxed);
    }
    slot = simd_broadcast_first(slot);
    uint max_sub = cp.max_subchunks;
    for (uint k = lane; k < n_sub; k += 32u) {
        uint out_i = slot + k;
        if (out_i < max_sub) {
            uint s0 = start + (k << 8u);
            uint s1 = min(end, s0 + 256u);
            surviving[out_i] = uint2(s0, s1);
        }
    }
}

[[max_total_threads_per_threadgroup(1)]]
kernel void finalize_surv_args(
    constant CullParams& cp [[buffer(2)]],
    device uint* draw_args [[buffer(5)]],
    device uint* cull_ind [[buffer(7)]]
) {
    uint n_surv = min(cull_ind[4], cp.max_subchunks);
    cull_ind[0] = n_surv;
    cull_ind[1] = 1u;
    cull_ind[2] = 1u;
    draw_args[0] = 0u;
    draw_args[1] = 1u;
    draw_args[2] = 0u;
    draw_args[3] = 0u;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prepare_spheres(
    device const uint2* particles [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    constant CullParams& cp [[buffer(2)]],
    device const uint* hiz [[buffer(3)]],
    device VisibleInstance* visible [[buffer(4)]],
    device atomic_uint* draw_args [[buffer(5)]],
    device atomic_uint* vis_bits [[buffer(7)]],
    device const uint2* surviving [[buffer(8)]],
    uint wg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    uint2 span = surviving[wg_id];
    uint s0 = span.x;
    uint s1 = span.y;
    uint pid = s0 + lid;
    bool in_range = (pid < s1);
    bool is_visible = in_range;
    uint2 raw_pos = uint2(0u);

    if (in_range) {
        raw_pos = particles[pid];
        float3 pos = unpack_pos(raw_pos);
        float radius = (u.render_flags.x > 0.5f) ? max(0.80f * (u.render_flags.w > 0.0f ? u.render_flags.w : 1.0f), u.half_size * 1.50f) : u.half_size;
        float3 view_pos = (u.view * float4(pos, 1.0f)).xyz;
        float d = -view_pos.z;

        if (d > radius + 0.25f) {
            if (d - radius > 3800.0f) {
                is_visible = false;
            } else {
                float inv_d = 1.0f / d;
                float fx = u.proj[0][0];
                float fy = u.proj[1][1];
                float nx = fx * view_pos.x * inv_d;
                float ny = fy * view_pos.y * inv_d;
                float rx = fabs(fx) * radius * inv_d;
                float ry = fabs(fy) * radius * inv_d;

                if (nx + rx < -1.0f || nx - rx > 1.0f || ny + ry < -1.0f || ny - ry > 1.0f) {
                    is_visible = false;
                } else {
                    float wf = float(cp.w);
                    float hf = float(cp.h);
                    float cx = (nx * 0.5f + 0.5f) * wf;
                    float cy = (0.5f - ny * 0.5f) * hf;
                    float rx_px = rx * wf * 0.5f;
                    float ry_px = ry * hf * 0.5f;

                    int px0 = max(0, int(ceil(cx - rx_px - 0.52f)));
                    int px1 = min(int(cp.w) - 1, int(floor(cx + rx_px - 0.48f)));
                    int py0 = max(0, int(ceil(cy - ry_px - 0.52f)));
                    int py1 = min(int(cp.h) - 1, int(floor(cy + ry_px - 0.48f)));

                    if (px0 > px1 || py0 > py1) {
                        is_visible = false;
                    } else {
                        uint gen_base = cp.gen_base;
                        float d_m01 = d - 0.01f;
                        uint front_key = depth_key_near(max(0.05f, d_m01 - radius), gen_base);

                        uint cx0 = uint(px0) >> 2u;
                        uint cx1 = uint(px1) >> 2u;
                        uint cy0 = uint(py0) >> 2u;
                        uint cy1 = uint(py1) >> 2u;

                        bool higher_occ = false;
                        uint sx0 = cx0 >> 2u;
                        uint sx1 = cx1 >> 2u;
                        uint sy0 = cy0 >> 2u;
                        uint sy1 = cy1 >> 2u;
                        if (sx0 == sx1 && sy0 == sy1) {
                            higher_occ = (hiz[cp.off_super + sy0 * cp.super_w + sx0] > front_key);
                        } else if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
                            uint mx0 = sx0 >> 2u;
                            uint mx1 = sx1 >> 2u;
                            uint my0 = sy0 >> 2u;
                            uint my1 = sy1 >> 2u;
                            higher_occ = true;
                            for (uint my = my0; my <= my1 && higher_occ; my++) {
                                uint mrow = cp.off_mega + my * cp.mega_w;
                                for (uint mx = mx0; mx <= mx1; mx++) {
                                    if (hiz[mrow + mx] <= front_key) { higher_occ = false; break; }
                                }
                            }
                            if (!higher_occ && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
                                higher_occ = true;
                                for (uint sy = sy0; sy <= sy1 && higher_occ; sy++) {
                                    uint srow = cp.off_super + sy * cp.super_w;
                                    for (uint sx = sx0; sx <= sx1; sx++) {
                                        if (hiz[srow + sx] <= front_key) { higher_occ = false; break; }
                                    }
                                }
                            }
                        } else {
                            uint srow0 = cp.off_super + sy0 * cp.super_w;
                            uint srow1 = srow0 + (sy1 != sy0 ? cp.super_w : 0u);
                            bool s00 = hiz[srow0 + sx0] <= front_key;
                            bool s10 = (sx1 != sx0) && hiz[srow0 + sx1] <= front_key;
                            bool s01 = (sy1 != sy0) && hiz[srow1 + sx0] <= front_key;
                            bool s11 = (sx1 != sx0 && sy1 != sy0) && hiz[srow1 + sx1] <= front_key;
                            higher_occ = !(s00 || s10 || s01 || s11);
                        }

                        bool coarse_occ = true;
                        if (!higher_occ) {
                            uint dx_c = cx1 - cx0;
                            uint dy_c = cy1 - cy0;
                            if (dx_c > 8u || dy_c > 8u) {
                                coarse_occ = false;
                            } else if (dx_c <= 1u && dy_c <= 1u) {
                                uint r0 = cp.off_coarse + cy0 * cp.coarse_w;
                                uint r1 = r0 + (dy_c != 0u ? cp.coarse_w : 0u);
                                bool o00 = hiz[r0 + cx0] <= front_key;
                                bool o10 = (dx_c != 0u) && hiz[r0 + cx1] <= front_key;
                                bool o01 = (dy_c != 0u) && hiz[r1 + cx0] <= front_key;
                                bool o11 = (dx_c != 0u && dy_c != 0u) && hiz[r1 + cx1] <= front_key;
                                if (o00 || o10 || o01 || o11) {
                                    coarse_occ = false;
                                    px0 = max(px0, int(((o00 || o01) ? cx0 : cx1) << 2u));
                                    px1 = min(px1, int((((o10 || o11) ? cx1 : cx0) << 2u) + 3u));
                                    py0 = max(py0, int(((o00 || o10) ? cy0 : cy1) << 2u));
                                    py1 = min(py1, int((((o01 || o11) ? cy1 : cy0) << 2u) + 3u));
                                }
                            } else {
                                for (uint cy_i = cy0; cy_i <= cy1 && coarse_occ; cy_i++) {
                                    uint crow = cp.off_coarse + cy_i * cp.coarse_w;
                                    for (uint cx_i = cx0; cx_i <= cx1; cx_i++) {
                                        if (hiz[crow + cx_i] <= front_key) {
                                            coarse_occ = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if (coarse_occ || px0 > px1 || py0 > py1) {
                            is_visible = false;
                        } else if ((px1 - px0) <= 24 && (py1 - py0) <= 24) {
                            float inv_rx = 1.0f / max(rx_px, 1e-4f);
                            float inv_ry = 1.0f / max(ry_px, 1e-4f);
                            bool fmin2_open = true;
                            if ((px1 - px0) > 2 || (py1 - py0) > 2) {
                                uint f2w = cp.fmin2_w;
                                uint f2_off = cp.off_fmin2;
                                int f2x0 = px0 >> 1, f2x1 = px1 >> 1;
                                int f2y0 = py0 >> 1, f2y1 = py1 >> 1;
                                if ((f2x1 - f2x0) <= 1 && (f2y1 - f2y0) <= 1) {
                                    uint br0 = f2_off + uint(f2y0) * f2w;
                                    uint br1 = br0 + (f2y1 != f2y0 ? f2w : 0u);
                                    bool m00 = hiz[br0 + uint(f2x0)] <= front_key;
                                    bool m10 = (f2x1 != f2x0) && hiz[br0 + uint(f2x1)] <= front_key;
                                    bool m01 = (f2y1 != f2y0) && hiz[br1 + uint(f2x0)] <= front_key;
                                    bool m11 = (f2x1 != f2x0 && f2y1 != f2y0) && hiz[br1 + uint(f2x1)] <= front_key;
                                    if (!(m00 || m10 || m01 || m11)) {
                                        fmin2_open = false;
                                    } else {
                                        px0 = max(px0, ((m00 || m01) ? f2x0 : f2x1) << 1);
                                        px1 = min(px1, (((m10 || m11) ? f2x1 : f2x0) << 1) + 1);
                                        py0 = max(py0, ((m00 || m10) ? f2y0 : f2y1) << 1);
                                        py1 = min(py1, (((m01 || m11) ? f2y1 : f2y0) << 1) + 1);
                                    }
                                } else {
                                    int bx2_0 = int(cp.w), bx2_1 = -1, by2_0 = int(cp.h), by2_1 = -1;
                                    for (int fy2 = f2y0; fy2 <= f2y1; fy2++) {
                                        float dy_f2 = max(0.0f, fabs(float(fy2 << 1) + 1.0f - cy) - 0.52f) * inv_ry;
                                        float dy2 = dy_f2 * dy_f2;
                                        if (dy2 >= 1.0f) continue;
                                        float x_span = (1.0f - dy2 * (0.5f + dy2 * (0.125f + 0.0625f * dy2))) * rx_px + 0.025f;
                                        int rx2_0 = max(f2x0, int(ceil((cx - x_span - 1.5f) * 0.5f)));
                                        int rx2_1 = min(f2x1, int(floor((cx + x_span - 0.5f) * 0.5f)));
                                        uint brow = f2_off + uint(fy2) * f2w;
                                        for (int fx2 = rx2_0; fx2 <= rx2_1; fx2++) {
                                            if (hiz[brow + uint(fx2)] <= front_key) {
                                                bx2_0 = min(bx2_0, fx2); bx2_1 = max(bx2_1, fx2);
                                                by2_0 = min(by2_0, fy2); by2_1 = fy2;
                                                fx2 = bx2_1;
                                            }
                                        }
                                    }
                                    if (bx2_1 < 0) {
                                        fmin2_open = false;
                                    } else {
                                        px0 = max(px0, bx2_0 << 1);
                                        px1 = min(px1, (bx2_1 << 1) + 1);
                                        py0 = max(py0, by2_0 << 1);
                                        py1 = min(py1, (by2_1 << 1) + 1);
                                    }
                                }
                            }

                            if (!fmin2_open || px0 > px1 || py0 > py1) {
                                is_visible = false;
                            } else {
                                float r2_sq = radius * radius * 1.0002f;
                                uint pw = cp.pad_w;
                                bool occ = true;
                                for (int py = py0; py <= py1 && occ; py++) {
                                    float dy_near = max(0.0f, fabs(float(py) + 0.5f - cy) - 0.02f) * inv_ry;
                                    float dy2 = dy_near * dy_near;
                                    if (dy2 >= 1.0f) continue;
                                    float x_span = (1.0f - dy2 * (0.5f + dy2 * (0.125f + 0.0625f * dy2))) * rx_px + 0.025f;
                                    int rx0 = max(px0, int(ceil(cx - x_span - 0.5f)));
                                    int rx1 = min(px1, int(floor(cx + x_span - 0.5f)));
                                    uint row = uint(py) * pw;
                                    for (int px = rx0; px <= rx1; px++) {
                                        float dx_near = max(0.0f, fabs(float(px) + 0.5f - cx) - 0.02f) * inv_rx;
                                        float r2_near = dx_near * dx_near + dy2;
                                        if (r2_near >= 1.0f) continue;
                                        uint c = hiz[row + uint(px)];
                                        if (c > gen_base) {
                                            if (c > front_key) continue;
                                            float d_occ = as_type<float>(0x7f800000u - ((c & 0x00FFFFFFu) << 7u));
                                            float dz = d_m01 - d_occ;
                                            if (dz > 0.0f && dz * dz > r2_sq * (1.0f - r2_near)) continue;
                                        }
                                        occ = false;
                                        break;
                                    }
                                }
                                if (occ) is_visible = false;
                            }
                        }
                    }
                }
            }
        } else if (d <= -radius) {
            is_visible = false;
        }
    }

    uint m = uint(simd_vote::vote_t(simd_ballot(is_visible)));
    uint sg_sum = uint(popcount(m));
    uint lane_off = uint(popcount(m & ((1u << simd_lane) - 1u)));
    uint sg_base = 0u;
    if (simd_lane == 0u && sg_sum > 0u) {
        sg_base = atomic_fetch_add_explicit(&draw_args[0], sg_sum, memory_order_relaxed);
        uint base_pid = s0 + (lid & ~31u);
        uint w0 = base_pid >> 5u;
        uint sh = base_pid & 31u;
        if (sh == 0u) {
            atomic_fetch_or_explicit(&vis_bits[w0], m, memory_order_relaxed);
        } else {
            uint lo = m << sh;
            uint hi = m >> (32u - sh);
            if (lo != 0u) atomic_fetch_or_explicit(&vis_bits[w0], lo, memory_order_relaxed);
            if (hi != 0u) atomic_fetch_or_explicit(&vis_bits[w0 + 1u], hi, memory_order_relaxed);
        }
    }
    sg_base = simd_broadcast_first(sg_base);

    if (is_visible) {
        uint slot = sg_base + lane_off;
        if (slot < cp.visible_cap) {
            visible[slot] = VisibleInstance{ raw_pos };
        }
    }
}

struct SphereVsOut {
    float4 clip_pos [[position]];
    float  psize    [[point_size]];
    half2  sc_spd   [[flat]];
};

vertex SphereVsOut vs_sphere(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    uint2 raw = visible[vid].pos;
    float3 view_pos = (u.view * float4(unpack_pos(raw), 1.0f)).xyz;
    float r = u.half_size;
    float zc = view_pos.z;
    SphereVsOut out;
    if (!(zc < -0.5f)) {
        out.clip_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        out.psize    = 0.0f;
        out.sc_spd   = half2(0.0h);
        return out;
    }
    float zf = min(zc + r, -0.501f);
    float inv_neg_zc = 1.0f / max(-zc, 0.501f);
    float rpx = r * u.proj[1][1] * inv_neg_zc * 0.5f / u.texel_size.y;
    float nx = u.proj[0][0] * view_pos.x * inv_neg_zc;
    float ny = u.proj[1][1] * view_pos.y * inv_neg_zc;
    float w_zf = -zf;
    float psize = clamp(2.0f * rpx + 0.5f, 1.0f, 511.0f);

    out.clip_pos = float4(nx * w_zf, ny * w_zf, u.proj[2][2] * zf + u.proj[3][2], w_zf);
    out.psize    = psize;
    out.sc_spd   = half2(half(min(psize / max(rpx, 1e-4f), 65000.0f)), half(unpack_speed(raw)));
    return out;
}

fragment float4 fs_sphere(
    SphereVsOut in [[stage_in]],
    float2 pc [[point_coord]],
    constant RenderUniforms& u [[buffer(1)]],
    texturecube<float, access::sample> alps_cube [[texture(0)]]
) {
    half2 uv = (half2(pc) - 0.5h) * in.sc_spd.x;
    uv.y = -uv.y;
    half r2 = dot(uv, uv);
    if (!(r2 <= 1.0h)) discard_fragment();
    half nz = sqrt(1.0h - r2);

    float speed = float(in.sc_spd.y);
    float norm_spd = clamp((speed - 0.45f) * 0.32786885f, 0.0f, 1.0f);
    half3 color = half3(speed_to_color(norm_spd));
    half3 body_alb = color * color;
    float energy = saturate(speed * 0.36f);
    half light_x = half(u.light_params.x);
    float env_mip = clamp(pow(clamp(energy * 0.5f, 1e-6f, 1.0f), 0.72f) * 6.5f, 0.0f, 6.5f);
    half foam_w = half(smoothstep(0.62f, 0.90f, energy) * 0.85f);
    half spec_e = half(mix(260.0f, 48.0f, energy));
    half spec_s = half(mix(3.2f, 0.45f, energy)) * light_x;

    float2 ndc = float2(in.clip_pos.x * u.texel_size.x * 2.0f - 1.0f,
                        1.0f - in.clip_pos.y * u.texel_size.y * 2.0f);
    float3 v_view = normalize(float3(-ndc.x / u.proj[0][0], -ndc.y / u.proj[1][1], 1.0f));
    half3 v_world = half3((u.inv_view * float4(v_view, 0.0f)).xyz);
    half3 sun_dir = half3(env_sun_dir(u.light_params));
    half3 hv_sun = sun_dir + v_world;
    half hlen2 = dot(hv_sun, hv_sun);
    half3 h_sun = hlen2 > 1e-4h ? (hv_sun * rsqrt(hlen2)) : half3(0.0h, 1.0h, 0.0h);

    half3 n_view = half3(uv.x, uv.y, nz);
    half3 n_world = half3(u.inv_view[0].xyz) * n_view.x
                  + half3(u.inv_view[1].xyz) * n_view.y
                  + half3(u.inv_view[2].xyz) * n_view.z;

    half ndv = clamp(dot(n_world, v_world), 0.001h, 1.0h);
    half ndl = max(dot(n_world, sun_dir), 0.0h);
    half hemi = clamp(n_world.y * 0.5h + 0.5h, 0.0h, 1.0h);
    half cavity = 0.55h + 0.45h * hemi;

    half3 amb = mix(half3(0.14h, 0.26h, 0.42h), half3(0.38h, 0.58h, 0.84h), hemi);
    half3 body = body_alb * cavity * (amb * 0.72h + half3(1.85h, 1.72h, 1.54h) * (ndl * 0.95h)) * light_x;

    half m = 1.0h - ndv;
    half m2 = m * m;
    half fres = 0.0204h + 0.9796h * (m2 * m2 * m);
    half3 refl = reflect(-v_world, n_world);
    constexpr sampler cube_samp(mag_filter::linear, min_filter::linear, mip_filter::linear);
    half3 env = half3(alps_cube.sample(cube_samp, float3(refl), level(env_mip)).rgb);

    half ndh = clamp(dot(n_world, h_sun), 0.0h, 1.0h);
    half spec = (ndh > 0.0h) ? exp2(spec_e * log2(ndh)) * spec_s : 0.0h;

    half3 col = mix(body, env, clamp(fres * 0.92h, 0.04h, 0.94h)) + half3(1.0h, 0.98h, 0.94h) * spec;
    half3 foam_col = half3(0.95h, 0.98h, 1.0h) * (0.48h + 1.05h * ndl) * light_x;
    col = mix(col, foam_col, foam_w);

    return float4(float3(col), 1.0f);
}
