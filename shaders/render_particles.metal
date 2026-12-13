#include <metal_stdlib>
#include "shared_types.h"
using namespace metal;

constant int   TILE_GRID   = 1024;
constant float TILE_GRID_F = 1024.0f;
constant float HALF_GRID_F = 512.0f;

inline uint depth_key(float dist) {
    return 0x7f800000u - as_type<uint>(dist);
}

inline uint pack_unorm8x4(float4 v) {
    float4 c = clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f;
    return (uint(c.x) & 0xFFu)
         | ((uint(c.y) & 0xFFu) << 8u)
         | ((uint(c.z) & 0xFFu) << 16u)
         | ((uint(c.w) & 0xFFu) << 24u);
}

inline float4 unpack_unorm8x4(uint p) {
    return float4(
        float(p & 0xFFu),
        float((p >> 8u) & 0xFFu),
        float((p >> 16u) & 0xFFu),
        float((p >> 24u) & 0xFFu)
    ) * (1.0f / 255.0f);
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

// =========================================================================
// 1. Hi-Z Sphere Occlusion Mark (Front-to-Back over B6-sorted particles)
// =========================================================================

kernel void mark_spheres(
    device const float4* particles [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    constant CullParams& cp [[buffer(2)]],
    device atomic_uint* cover [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cp.particle_count) return;

    float v02 = u.view[0][2];
    bool rev = (fabs(v02) >= 0.15f) ? (v02 > 0.0f) : (u.view[2][2] > 0.0f);
    uint pid = rev ? (cp.particle_count - 1u - gid) : gid;

    float radius = u.half_size;
    float3 pos = particles[pid].xyz;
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

    float tr_x = rx * HALF_GRID_F;
    float tr_y = ry * HALF_GRID_F;
    if (min(tr_x, tr_y) < 0.50f) return;

    float tu = (nx * 0.5f + 0.5f) * TILE_GRID_F;
    float tv = (ny * 0.5f + 0.5f) * TILE_GRID_F;
    int cx_i = int(floor(tu));
    int cy_i = int(floor(tv));
    int tx0 = max(0, max(int(ceil(tu - tr_x)), cx_i - 4));
    int tx1 = min(TILE_GRID - 1, min(int(floor(tu + tr_x)) - 1, cx_i + 3));
    int ty0 = max(0, max(int(ceil(tv - tr_y)), cy_i - 4));
    int ty1 = min(TILE_GRID - 1, min(int(floor(tv + tr_y)) - 1, cy_i + 3));
    if (tx0 > tx1 || ty0 > ty1) return;

    float inv_trx = 1.0f / tr_x;
    float inv_try = 1.0f / tr_y;
    uint max_key = depth_key(max(0.05f, d - radius));

    for (int ty = ty0; ty <= ty1; ty++) {
        float dy_far = (fabs(float(ty) + 0.5f - tv) + 0.5f) * inv_try;
        float dy2 = dy_far * dy_far;
        if (dy2 >= 0.96f) continue;
        uint row = uint(ty) << 10u;
        for (int tx = tx0; tx <= tx1; tx++) {
            float dx_far = (fabs(float(tx) + 0.5f - tu) + 0.5f) * inv_trx;
            float r2_far = dx_far * dx_far + dy2;
            if (r2_far >= 0.96f) continue;
            uint idx = row + uint(tx);
            uint cur = atomic_load_explicit(&cover[idx], memory_order_relaxed);
            if (cur < max_key) {
                uint key = depth_key(max(0.05f, d - radius * sqrt(1.0f - r2_far) * 0.95f));
                if (cur < key) {
                    atomic_fetch_max_explicit(&cover[idx], key, memory_order_relaxed);
                }
            }
        }
    }
}

// =========================================================================
// 2. Coarse 256x256 Hi-Z Pyramid Build
// =========================================================================

kernel void build_coarse(
    device const uint* cover [[buffer(3)]],
    device uint* coarse [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 65536u) return;
    uint cx = gid & 255u;
    uint cy = gid >> 8u;
    uint fx = cx << 2u;
    uint fy = cy << 2u;
    uint m = 0xffffffffu;
    for (uint dy = 0u; dy < 4u; dy++) {
        uint row = ((fy + dy) << 10u) + fx;
        uint m0 = min(cover[row], cover[row + 1u]);
        uint m1 = min(cover[row + 2u], cover[row + 3u]);
        m = min(m, min(m0, m1));
        if (m == 0u) break;
    }
    coarse[gid] = m;
}

// =========================================================================
// 3. Hi-Z Sphere Prepare + SIMD-Group Prefix Compaction (Zero TG Atomics!)
// =========================================================================

kernel void prepare_spheres(
    device const float4* particles [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    constant CullParams& cp [[buffer(2)]],
    device const uint* cover [[buffer(3)]],
    device VisibleInstance* visible [[buffer(4)]],
    device atomic_uint* draw_args [[buffer(5)]],
    device const uint* coarse [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint sg_totals[4];
    threadgroup uint wg_base;

    bool in_range = gid < cp.particle_count;
    bool is_visible = in_range;
    float3 view_pos = float3(0.0f);
    float speed = 0.0f;

    if (in_range) {
        float v02 = u.view[0][2];
        bool rev = (fabs(v02) >= 0.15f) ? (v02 > 0.0f) : (u.view[2][2] > 0.0f);
        uint pid = rev ? (cp.particle_count - 1u - gid) : gid;

        float4 ps = particles[pid];
        speed = ps.w;
        float radius = u.half_size;
        view_pos = (u.view * float4(ps.xyz, 1.0f)).xyz;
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
                    float tu = (nx * 0.5f + 0.5f) * TILE_GRID_F;
                    float tv = (ny * 0.5f + 0.5f) * TILE_GRID_F;
                    float tr_x = rx * HALF_GRID_F;
                    float tr_y = ry * HALF_GRID_F;

                    int tx0 = max(0, int(floor(tu - tr_x)));
                    int tx1 = min(TILE_GRID - 1, int(floor(tu + tr_x)));
                    int ty0 = max(0, int(floor(tv - tr_y)));
                    int ty1 = min(TILE_GRID - 1, int(floor(tv + tr_y)));

                    if (tx0 <= tx1 && ty0 <= ty1) {
                        uint front_key = depth_key(max(0.05f, d - radius - 0.01f));
                        uint cx0 = uint(tx0) >> 2u;
                        uint cx1 = uint(tx1) >> 2u;
                        uint cy0 = uint(ty0) >> 2u;
                        uint cy1 = uint(ty1) >> 2u;
                        bool coarse_occ = true;
                        for (uint cy = cy0; cy <= cy1 && coarse_occ; cy++) {
                            uint crow = cy << 8u;
                            for (uint cx = cx0; cx <= cx1; cx++) {
                                if (coarse[crow + cx] <= front_key) {
                                    coarse_occ = false;
                                    break;
                                }
                            }
                        }

                        if (coarse_occ) {
                            is_visible = false;
                        } else if ((tx1 - tx0) <= 12 && (ty1 - ty0) <= 12) {
                            float inv_trx = 1.0f / max(tr_x, 1e-4f);
                            float inv_try = 1.0f / max(tr_y, 1e-4f);
                            bool occ = true;
                            for (int ty = ty0; ty <= ty1 && occ; ty++) {
                                float dy_near = max(0.0f, max(float(ty) - tv, tv - float(ty + 1))) * inv_try;
                                float dy2 = dy_near * dy_near;
                                if (dy2 >= 1.0f) continue;
                                uint row = uint(ty) << 10u;
                                for (int tx = tx0; tx <= tx1; tx++) {
                                    float dx_near = max(0.0f, max(float(tx) - tu, tu - float(tx + 1))) * inv_trx;
                                    float r2_near = dx_near * dx_near + dy2;
                                    if (r2_near >= 1.0f) continue;
                                    uint c = cover[row + uint(tx)];
                                    if (c > front_key) continue;
                                    uint tile_key = depth_key(max(0.05f, d - radius * sqrt(1.0f - r2_near) - 0.01f));
                                    if (c <= tile_key) {
                                        occ = false;
                                        break;
                                    }
                                }
                            }
                            if (occ) is_visible = false;
                        }
                    }
                }
            }
        } else if (d <= -radius) {
            is_visible = false;
        }
    }

    // Native Apple9 SIMD-group prefix compaction (128 threads = 4 SIMD-groups)
    uint v_flag = is_visible ? 1u : 0u;
    uint lane_off = simd_prefix_exclusive_sum(v_flag);
    uint sg_sum = simd_sum(v_flag);
    if (simd_lane == 0u) {
        sg_totals[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        uint t0 = sg_totals[0];
        uint t1 = sg_totals[1];
        uint t2 = sg_totals[2];
        uint t3 = sg_totals[3];
        sg_totals[0] = 0u;
        sg_totals[1] = t0;
        sg_totals[2] = t0 + t1;
        sg_totals[3] = t0 + t1 + t2;
        uint wg_n = t0 + t1 + t2 + t3;
        wg_base = (wg_n > 0u) ? atomic_fetch_add_explicit(&draw_args[1], wg_n, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_visible) {
        uint slot = wg_base + sg_totals[simd_id] + lane_off;
        float norm_spd = clamp((speed - 0.35f) * 0.42f, 0.0f, 1.0f);
        float3 col = speed_to_color(norm_spd);
        visible[slot] = VisibleInstance{ view_pos, pack_unorm8x4(float4(col, clamp(speed * 0.36f, 0.0f, 1.0f))) };
    }
}

// =========================================================================
// 4. Crisp Velocity-Colored Sphere Billboard Renderer (Particle Mode)
// =========================================================================

struct SphereVsOut {
    float4 clip_pos [[position]];
    float2 uv;
    float view_z [[flat]];
    float3 color [[flat]];
    float rim_scale [[flat]];
};

struct SphereFsOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

constant float3 LIGHT1_SCALED = float3(0.46188022f,  0.46188022f,  0.46188022f);
constant float3 LIGHT2_SCALED = float3(-0.16329932f, 0.32659863f, -0.16329932f);
constant float3 LIGHT3_SCALED = float3(0.0f,        -0.26832816f,  0.13416408f);

vertex SphereVsOut vs_sphere(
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
    float4 color_rim = unpack_unorm8x4(inst.packed_color_rim);
    SphereVsOut out;
    out.clip_pos = u.proj * float4(inst.view_position + float3(c * u.half_size, 0.0f), 1.0f);
    out.uv = c;
    out.view_z = inst.view_position.z;
    out.color = color_rim.rgb;
    out.rim_scale = color_rim.a * u.light_params.y;
    return out;
}

fragment SphereFsOut fs_sphere(
    SphereVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 1.0f) discard_fragment();
    float nz = sqrt(1.0f - r2);
    float3 n = float3(in.uv, nz);

    float vz = in.view_z + nz * u.half_size;
    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;

    float ca = u.light_params.z;
    float sa = u.light_params.w;
    float3 l1 = float3(LIGHT1_SCALED.x * ca - LIGHT1_SCALED.z * sa, LIGHT1_SCALED.y, LIGHT1_SCALED.x * sa + LIGHT1_SCALED.z * ca);
    float3 l2 = float3(LIGHT2_SCALED.x * ca - LIGHT2_SCALED.z * sa, LIGHT2_SCALED.y, LIGHT2_SCALED.x * sa + LIGHT2_SCALED.z * ca);

    float lit = (0.42f + max(0.0f, dot(n, l1)) + max(0.0f, dot(n, l2)) + max(0.0f, dot(n, LIGHT3_SCALED))) * u.light_params.x;
    float rim = (1.0f - nz) * (1.0f - nz) * in.rim_scale;

    SphereFsOut out;
    out.color = float4(in.color * lit + float3(rim), 1.0f);
    out.depth = hw_depth;
    return out;
}
