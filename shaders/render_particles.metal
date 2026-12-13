#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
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
    device const uchar* vis_flag [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cp.particle_count) return;

    float v02 = u.view[0][2];
    bool rev = (fabs(v02) >= 0.15f) ? (v02 > 0.0f) : (u.view[2][2] > 0.0f);
    uint pid = rev ? (cp.particle_count - 1u - gid) : gid;

    // Temporal visible-set pruning: skip ~93.75% of occluded interior particles (rotating 1/16 refresh)
    if (cp.mark_all == 0u && vis_flag[pid] == 0u && ((pid + cp.frame_index) & 15u) != 0u) return;

    float radius = (u.render_flags.x > 0.5f) ? (max(0.80f, u.half_size * 1.50f) * 0.92f) : u.half_size;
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
    device uchar* vis_flag [[buffer(7)]],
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
    float foam  = 0.0f;
    uint pid = 0u;

    if (in_range) {
        float v02 = u.view[0][2];
        bool rev = (fabs(v02) >= 0.15f) ? (v02 > 0.0f) : (u.view[2][2] > 0.0f);
        pid = rev ? (cp.particle_count - 1u - gid) : gid;

        float4 ps = particles[pid];
        float2 sf = unpack_speed_foam(ps.w);
        speed = sf.x;
        foam  = sf.y;
        float radius = (u.render_flags.x > 0.5f) ? max(0.80f, u.half_size * 1.50f) : u.half_size;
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
        vis_flag[pid] = is_visible ? 1u : 0u;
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
        wg_base = (wg_n > 0u) ? atomic_fetch_add_explicit(&draw_args[0], wg_n, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_visible) {
        uint slot = wg_base + sg_totals[simd_id] + lane_off;
        float norm_spd = clamp((speed - 0.35f) * 0.42f, 0.0f, 1.0f);
        float3 col = speed_to_color(max(norm_spd, foam * 0.85f));
        float energy_a = (u.render_flags.x > 0.5f)
                       ? clamp(max(foam, speed * 0.16f), 0.0f, 1.0f)
                       : clamp(max(foam * 0.85f, speed * 0.36f), 0.0f, 1.0f);
        visible[slot] = VisibleInstance{ view_pos, pack_unorm8x4(float4(col, energy_a)) };
    }
}

// =========================================================================
// 4. Sky-Lit PBR Point-Sprite Conservative-Depth Droplet Renderer (Particle Mode)
// =========================================================================

struct SphereVsOut {
    float4 clip_pos [[position]];
    float  psize    [[point_size]];
    float2 cpx      [[flat]];
    float  inv_rpx  [[flat]];
    float3 view_pos [[flat]];
    float3 color    [[flat]];
    float  energy   [[flat]];
};

struct SphereFsOut {
    float4 color [[color(0)]];
    float  depth [[depth(greater)]];
};

vertex SphereVsOut vs_sphere(
    uint vid [[vertex_id]],
    device const VisibleInstance* visible [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    VisibleInstance inst = visible[vid];
    float r = u.half_size;
    float zc = inst.view_position.z;
    float zf = min(zc + r, -0.30f);
    float2 vp = 1.0f / u.texel_size;
    float rpx = r * u.proj[1][1] / max(-zc, 0.30f) * 0.5f * vp.y;
    float4 cc = u.proj * float4(inst.view_position, 1.0f);
    float4 color_rim = unpack_unorm8x4(inst.packed_color_rim);

    SphereVsOut out;
    out.clip_pos = u.proj * float4(inst.view_position.xy * (zf / min(zc, -0.30f)), zf, 1.0f);
    out.psize    = clamp(2.0f * rpx + 2.0f, 1.0f, 511.0f);
    out.cpx      = float2(cc.x / cc.w * 0.5f + 0.5f, 0.5f - cc.y / cc.w * 0.5f) * vp;
    out.inv_rpx  = 1.0f / max(rpx, 1e-4f);
    out.view_pos = inst.view_position;
    out.color    = color_rim.rgb;
    out.energy   = color_rim.a;
    return out;
}

fragment SphereFsOut fs_sphere(
    SphereVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    texturecube<float, access::sample> alps_cube [[texture(0)]]
) {
    float2 uv = (in.clip_pos.xy - in.cpx) * in.inv_rpx;
    uv.y = -uv.y;
    float r2 = dot(uv, uv);
    if (r2 > 1.0f) discard_fragment();
    float nz = sqrt(1.0f - r2);
    float3 n_view = float3(uv, nz);

    float r = u.half_size;
    float3 vp = in.view_pos + n_view * r;
    float vz = min(vp.z, -0.30f);
    float hw_depth = -u.proj[2][2] - u.proj[3][2] / vz;

    float3 n_world = normalize((u.inv_view * float4(n_view, 0.0f)).xyz);
    float3 world_pos = (u.inv_view * float4(vp, 1.0f)).xyz;
    float3 v_world = normalize(u.camera_pos_time.xyz - world_pos);

    float ca = u.light_params.z, sa = u.light_params.w;
    float3 base_sun = normalize(float3(0.48f, 0.68f, 0.44f));
    float3 sun_dir = normalize(float3(base_sun.x * ca - base_sun.z * sa, base_sun.y, base_sun.x * sa + base_sun.z * ca));

    float ndv = clamp(dot(n_world, v_world), 0.001f, 1.0f);
    float ndl = max(dot(n_world, sun_dir), 0.0f);
    float hemi = clamp(n_world.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float cavity = 0.55f + 0.45f * hemi;

    float3 body_albedo = in.color * in.color; // linearize vibrant glacier color
    float3 amb = mix(float3(0.14f, 0.26f, 0.42f), float3(0.38f, 0.58f, 0.84f), hemi);
    float3 body = body_albedo * cavity * (amb * 0.72f + float3(1.85f, 1.72f, 1.54f) * (ndl * 0.95f)) * u.light_params.x;

    float fres = 0.0204f + 0.9796f * pow(1.0f - ndv, 5.0f);
    float3 refl = reflect(-v_world, n_world);
    float3 env = water_alpine_env(refl, sun_dir, u.camera_pos_time.w, in.energy * 0.5f, alps_cube, false);

    float3 h_sun = normalize(sun_dir + v_world);
    float ndh = max(dot(n_world, h_sun), 0.0f);
    float spec = pow(ndh, mix(260.0f, 48.0f, in.energy)) * mix(3.2f, 0.45f, in.energy) * u.light_params.x;

    float3 col = mix(body, env, clamp(fres * 0.92f, 0.04f, 0.94f)) + float3(1.0f, 0.98f, 0.94f) * spec;

    // Crisp sunlit white foam spray droplets on violent splashes
    float foam = smoothstep(0.62f, 0.90f, in.energy);
    float3 foam_col = float3(0.95f, 0.98f, 1.0f) * (0.48f + 1.05f * ndl) * u.light_params.x;
    col = mix(col, foam_col, foam * 0.85f);

    SphereFsOut out;
    out.color = float4(col, 1.0f);
    out.depth = hw_depth;
    return out;
}
