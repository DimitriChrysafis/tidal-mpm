#include "river_sdf.h"
#include "duck_hull.h"
#include "brick_grid.h"

inline uint bin_bounds_mask(float3 center, float r_pos, uint mask, float sim_dt, constant RiverScene& r) {
    uint flags = mask ? 1u : 0u;
    float r_deck = r_pos + (mask ? 0.65f : 0.0f);
    if (center.x - r_deck < 18.8f || center.x + r_deck > 209.2f) flags |= 2u;
    if (center.z - r_deck < r.top_z - 15.35f) flags |= 4u;
    float3 qc = deck_point(center, r);
    if (abs(qc.z) - r_deck < 135.5f && qc.y - r_deck < 0.55f) flags |= 8u;
    float r_box = r_deck + 4.2f * (sim_dt * 3.0f);
    if (center.x - r_box < 3.0f || center.y - r_box < 3.0f || center.z - r_box < 3.0f ||
        center.x + r_box > BOX_X - 4.0f || center.y + r_box > BOX_Y - 4.0f || center.z + r_box > BOX_Z - 4.0f) {
        flags |= 16u;
    }
    return flags;
}

template <int STRIDE_Y, int STRIDE_X>
inline void gather_tile_half(
    threadgroup const half* s_vx,
    threadgroup const half* s_vy,
    threadgroup const half* s_vz,
    int3 base_l,
    float3 d,
    thread float3& vel,
    thread uint3& cp
) {
    half3 hd = half3(d);
    half3 hw0 = 0.5h * (0.5h - hd) * (0.5h - hd);
    half3 hw1 = 0.75h - hd * hd;
    half3 hw2 = 0.5h * (0.5h + hd) * (0.5h + hd);

    int tbase = base_l.x * STRIDE_X + base_l.y * STRIDE_Y + base_l.z;
    half3 hv = half3(0.0h);
    half3 hb0 = half3(0.0h);
    half3 hb1 = half3(0.0h);
    half3 hb2 = half3(0.0h);

    for (int gx = 0; gx < 3; gx++) {
        half wx = (gx == 0) ? hw0.x : ((gx == 1) ? hw1.x : hw2.x);
        int bx0 = tbase + gx * STRIDE_X;
        half3 vx = half3(0.0h);
        for (int gy = 0; gy < 3; gy++) {
            half wxy = wx * ((gy == 0) ? hw0.y : ((gy == 1) ? hw1.y : hw2.y));
            int s = bx0 + gy * STRIDE_Y;
            half3 v0 = half3(s_vx[s],     s_vy[s],     s_vz[s])     * (wxy * hw0.z);
            half3 v1 = half3(s_vx[s + 1], s_vy[s + 1], s_vz[s + 1]) * (wxy * hw1.z);
            half3 v2 = half3(s_vx[s + 2], s_vy[s + 2], s_vz[s + 2]) * (wxy * hw2.z);
            half3 vxy = v0 + v1 + v2;
            vx += vxy;
            hb2 += v2 - v0;
            if (gy == 0) hb1 -= vxy;
            else if (gy == 2) hb1 += vxy;
        }
        hv += vx;
        if (gx == 0) hb0 -= vx;
        else if (gx == 2) hb0 += vx;
    }

    vel = float3(hv);
    half3 cb0 = clamp(hb0 - hd.x * hv, half3(-5.0h), half3(5.0h));
    half3 cb1 = clamp(hb1 - hd.y * hv, half3(-5.0h), half3(5.0h));
    half3 cb2 = clamp(hb2 - hd.z * hv, half3(-5.0h), half3(5.0h));
    cp = pack_c_half_hw(cb0, cb1, cb2);
}

inline void write_bin_bounds_and_origin(
    uint wg_id,
    uint lid,
    threadgroup atomic_uint& wg_min_x,
    threadgroup atomic_uint& wg_min_y,
    threadgroup atomic_uint& wg_min_z,
    threadgroup atomic_uint& wg_max_x,
    threadgroup atomic_uint& wg_max_y,
    threadgroup atomic_uint& wg_max_z,
    device uint* bin_origins,
    device uint2* bin_bounds,
    bool flag_recycle,
    constant RiverScene& river,
    device atomic_uint* recycle_bins
) {
    if (lid != 0u) return;
    uint mnx = atomic_load_explicit(&wg_min_x, memory_order_relaxed);
    if (mnx < 1023u) {
        uint mny = atomic_load_explicit(&wg_min_y, memory_order_relaxed);
        uint mnz = atomic_load_explicit(&wg_min_z, memory_order_relaxed);
        uint mxx = atomic_load_explicit(&wg_max_x, memory_order_relaxed);
        uint mxy = atomic_load_explicit(&wg_max_y, memory_order_relaxed);
        uint mxz = atomic_load_explicit(&wg_max_z, memory_order_relaxed);
        int nx = clamp(int((mnx + mxx + 1u) >> 1u) - 3, 0, BOX_X - 6);
        int ny = clamp(int((mny + mxy + 1u) >> 1u) - 3, 0, BOX_Y - 6);
        int nz = clamp(int((mnz + mxz + 1u) >> 1u) - 3, 0, BOX_Z - 6);
        bin_origins[wg_id] = pack_cell_coord(uint(nx), uint(ny), uint(nz));
        bin_bounds[wg_id]  = uint2(pack_cell_coord(mnx, mny, mnz), pack_cell_coord(mxx, mxy, mxz));

        if (flag_recycle) {
            float3 rlo = float3(mnx, mny, mnz);
            float3 rhi = float3(mxx + 1u, mxy + 1u, mxz + 1u);
            float3 rc = 0.5f * (rlo + rhi);
            float3 rh = 0.5f * (rhi - rlo);
            float3 rqc = deck_point(rc, river);
            float rac = abs(river.cosine);
            float ras = abs(river.sine);
            float rqmin_y = rqc.y - (rh.y * rac + rh.z * ras);
            float rqmax_z = rqc.z + (rh.y * ras + rh.z * rac);
            if (rqmax_z > 132.0f || rlo.y < 4.0f || rlo.x < 16.0f || rhi.x > 212.0f || (rqmin_y < -1.5f && rqmax_z > -136.0f)) {
                uint rslot = atomic_fetch_add_explicit(&recycle_bins[0], 1u, memory_order_relaxed);
                uint rcap = atomic_load_explicit(&recycle_bins[3], memory_order_relaxed);
                if (rslot < rcap) atomic_store_explicit(&recycle_bins[4u + rslot], wg_id, memory_order_relaxed);
            }
        }
    } else {
        bin_bounds[wg_id] = uint2(0x3FFFFFFFu, 0u);
    }
}

inline void reduce_bounds_simd(
    uint3 lmin,
    uint3 lmax,
    uint lane,
    threadgroup atomic_uint& wg_min_x,
    threadgroup atomic_uint& wg_min_y,
    threadgroup atomic_uint& wg_min_z,
    threadgroup atomic_uint& wg_max_x,
    threadgroup atomic_uint& wg_max_y,
    threadgroup atomic_uint& wg_max_z
) {
    uint3 sg_min = uint3(simd_min(lmin.x), simd_min(lmin.y), simd_min(lmin.z));
    uint3 sg_max = uint3(simd_max(lmax.x), simd_max(lmax.y), simd_max(lmax.z));
    if (lane == 0u && sg_min.x < 1023u) {
        atomic_fetch_min_explicit(&wg_min_x, sg_min.x, memory_order_relaxed);
        atomic_fetch_min_explicit(&wg_min_y, sg_min.y, memory_order_relaxed);
        atomic_fetch_min_explicit(&wg_min_z, sg_min.z, memory_order_relaxed);
        atomic_fetch_max_explicit(&wg_max_x, sg_max.x, memory_order_relaxed);
        atomic_fetch_max_explicit(&wg_max_y, sg_max.y, memory_order_relaxed);
        atomic_fetch_max_explicit(&wg_max_z, sg_max.z, memory_order_relaxed);
    }
}

kernel void update_grid(
    device BrickMass* brick_mass      [[buffer(0)]],
    device BrickVel* brick_vel        [[buffer(1)]],
    device BrickVelF16* brick_vel_f16 [[buffer(2)]],
    constant SimParams& params        [[buffer(3)]],
    device const Duck* ducks          [[buffer(4)]],
    device const uint* duck_args      [[buffer(5)]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint wg_id                        [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]]
) {
    uint slot = wg_id;
    uint packed = brick_mass->bricks[slot];
    int bx = int(packed >> 16u);
    int by = int((packed >> 8u) & 255u);
    int bz = int(packed & 255u);

    constant RiverScene& r = params.river;
    float3 center = float3(bx, by, bz) * 8 + 4;
    threadgroup Hulls cache;
    threadgroup uint s_mask[1];
    if (lid == 0u) atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
    if (lid < 32u) {
        uint m = river_mask(center, 7.4f, lane, r);
        if (lane == 0u) s_mask[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = s_mask[0];
    uint nearby = nearby_ducks_precleared(cache, ducks, duck_args[4], lid, 128, center, 6.963f);

    int lz0 = int((lid & 1u) << 2u);
    int ly  = int((lid >> 1u) & 7u);
    int lx  = int(lid >> 4u);
    int gx = bx * 8 + lx;
    int gy = by * 8 + ly;
    int gz0 = bz * 8 + lz0;
    uint loc0 = uint((lx << 6) | (ly << 3) | lz0);
    uint cidx0 = (slot << 9u) | loc0;

    int4 mv = *(device const int4*)&brick_mass->cells[cidx0];
    if (mv.x <= 0 && mv.y <= 0 && mv.z <= 0 && mv.w <= 0) {
        if ((mv.x | mv.y | mv.z | mv.w) != 0) {
            *(device int4*)&brick_mass->cells[cidx0] = int4(0);
            *(device int4*)&brick_vel->bricks[slot].vx[loc0] = int4(0);
            *(device int4*)&brick_vel->bricks[slot].vy[loc0] = int4(0);
            *(device int4*)&brick_vel->bricks[slot].vz[loc0] = int4(0);
        }
        device uint4* dst = (device uint4*)&brick_vel_f16->cells[cidx0];
        dst[0] = uint4(0u);
        dst[1] = uint4(0u);
        return;
    }

    bool on_wall = (bx * 8 < 2 || bx * 8 + 7 > BOX_X - 3 ||
                    by * 8 < 2 || by * 8 + 7 > BOX_Y - 3 ||
                    bz * 8 < 2 || bz * 8 + 7 > BOX_Z - 3);
    float g_step = -0.34f * params.sim_dt;
    float damp = 1.0f - 0.014f * params.time_scale;
    int4 vx4 = *(device const int4*)&brick_vel->bricks[slot].vx[loc0];
    int4 vy4 = *(device const int4*)&brick_vel->bricks[slot].vy[loc0];
    int4 vz4 = *(device const int4*)&brick_vel->bricks[slot].vz[loc0];
    *(device int4*)&brick_mass->cells[cidx0] = int4(0);
    *(device int4*)&brick_vel->bricks[slot].vx[loc0] = int4(0);
    *(device int4*)&brick_vel->bricks[slot].vy[loc0] = int4(0);
    *(device int4*)&brick_vel->bricks[slot].vz[loc0] = int4(0);

    bool simple = (mask == 0u && nearby == 0u && !on_wall);
    half4 out01[2];
    half4 out23[2];
    for (int k = 0; k < 4; k++) {
        int m = mv[k];
        int gz = gz0 + k;
        half4 res = half4(0.0h);
        if (m > 0 && gx < BOX_X && gy < BOX_Y && gz < BOX_Z) {
            float inv_m = 1.0f / float(m);
            half3 vh;
            if (simple) {
                vh = half3(float(vx4[k]) * inv_m, float(vy4[k]) * inv_m + g_step, float(vz4[k]) * inv_m);
                half v2 = dot(vh, vh);
                if (v2 > 36.0h) vh *= 6.0h * rsqrt(v2);
            } else {
                float3 v = float3(float(vx4[k]) * inv_m, float(vy4[k]) * inv_m + g_step, float(vz4[k]) * inv_m);
                float3 p = float3(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
                if (mask) {
                    float4 hit = river_hit(p, deck_point(p, r), mask, 0.75f, r);
                    if (hit.w < 0.75f) {
                        float3 obs = obstacle_velocity(p, r);
                        float vn = dot(v - obs, hit.xyz);
                        if (vn < 0) v = (v - obs - vn * hit.xyz) * damp + obs;
                    }
                }
                if (nearby) collide_ducks(p, v, cache, nearby, params.time_scale, false);
                if (on_wall) {
                    if (gx < 2 || gx > BOX_X - 3) v.x = 0;
                    if (gy < 2 || gy > BOX_Y - 3) v.y = 0;
                    if (gz < 2 || gz > BOX_Z - 3) v.z = 0;
                }
                float v2 = dot(v, v);
                if (v2 > 36) v *= 6 * rsqrt(v2);
                vh = half3(v);
            }
            half mw = (m > int(0.3f * FP_MULT)) ? half(float(m) * INV_FP_MULT) : 0.0h;
            res = half4(vh, mw);
        }
        if (k < 2) out01[k] = res;
        else out23[k - 2] = res;
    }
    device uint4* dst = (device uint4*)&brick_vel_f16->cells[cidx0];
    dst[0] = uint4(as_type<uint2>(out01[0]), as_type<uint2>(out01[1]));
    dst[1] = uint4(as_type<uint2>(out23[0]), as_type<uint2>(out23[1]));
}

inline uint3 finalize_g2p_particle(
    uint p,
    float3 pos,
    float3 vel,
    uint3 cp,
    uint seed,
    uint mask,
    uint bounds_mask,
    threadgroup const Hulls& cache,
    uint nearby,
    constant SimParams& params,
    device uint2* pos_buf,
    device uint4* vel_c_buf
) {

    constant RiverScene& r = params.river;
    float sim_dt = params.sim_dt;
    float ts = params.time_scale;
    float spd2 = dot(vel, vel);
    if (spd2 > 17.64f) { vel *= 4.2f * rsqrt(spd2); spd2 = 17.64f; }
    pos += vel * sim_dt;
    if (nearby) {
        collide_ducks(pos, vel, cache, nearby, ts, true);
        spd2 = dot(vel, vel);
        if (spd2 > 17.64f) { vel *= 4.2f * rsqrt(spd2); spd2 = 17.64f; }
    }
    if (bounds_mask) {
        float3 q = (bounds_mask & (1u | 8u)) ? deck_point(pos, r) : float3(0.0f);
        if (mask) {
            float4 hit = river_hit(pos, q, mask, 0.65f, r);
            if (hit.w < 0.65f) {
                pos += hit.xyz * (0.65f - hit.w);
                float3 obs = obstacle_velocity(pos, r);
                float vn = dot(vel - obs, hit.xyz);
                if (vn < 0) {
                    vel = (vel - obs - vn * hit.xyz) * (1 - 0.02f * ts) + obs;
                }
                if (bounds_mask & 8u) q = deck_point(pos, r);
            }
        }
        if (bounds_mask & 2u) {
            if (pos.x < 18.8f) { pos.x = 18.8f; vel.x = abs(vel.x) * 0.35f; }
            if (pos.x > 209.2f) { pos.x = 209.2f; vel.x = -abs(vel.x) * 0.35f; }
        }
        if ((bounds_mask & 4u) && pos.z < r.top_z - 15.35f) {
            pos.z = r.top_z - 15.35f;
            if (vel.z < 0) vel.z *= -0.35f;
        }
        if ((bounds_mask & 8u) && abs(q.z) < 135.5f && q.y < 0.55f) {
            float3 n = float3(0, r.cosine, r.sine);
            pos += n * (0.55f - q.y);
            vel -= n * (1.15f * min(dot(vel, n), 0.0f));
        }
        if (bounds_mask & 16u) {
            constexpr float3 box(BOX_X, BOX_Y, BOX_Z);
            pos = clamp(pos, float3(2), box - 2.5f);
            float3 next = pos + vel * (sim_dt * 3);
            vel += 0.3f * ts * (clamp(next, float3(3), box - 4) - next);
        }
    }

    float spd_out = bounds_mask ? length(vel) : sqrt(spd2);
    uint3 qp = quantize_pos(pos, p, seed);
    pos_buf[p] = pack_q(qp, encode_speed9(spd_out));
    vel_c_buf[p] = pack_vel_cp(vel, cp);
    return qp >> 10u;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void g2p_sub0(
    device uint2* pos_buf                   [[buffer(0)]],
    device uint4* vel_c_buf                 [[buffer(1)]],
    device const uint4* active_bins         [[buffer(2)]],
    device uint2* bin_bounds                [[buffer(3)]],
    device const BrickVelF16* brick_vel_f16 [[buffer(4)]],
    constant SimParams& params              [[buffer(5)]],
    device const Duck* ducks                [[buffer(6)]],
    device const uint* duck_args            [[buffer(8)]],
    device uint* bin_origins                [[buffer(9)]],
    uint wg_id                              [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    uint4 ab    = active_bins[wg_id];
    uint2 range = uint2(ab.y, ab.z);
    if (range.x >= range.y) return;

    int3 o      = unpack_cell_coord(ab.w);
    int3 origin = o - int3(1);
    int3 o_lo   = max(origin, int3(0));
    uint bx0    = uint(o_lo.x) >> 3u;
    uint by0    = uint(o_lo.y) >> 3u;
    uint bz0    = uint(o_lo.z) >> 3u;

    threadgroup half        s_vx[576];
    threadgroup half        s_vy[576];
    threadgroup half        s_vz[576];
    threadgroup int         s_bbase[8];
    threadgroup Hulls       cache;
    threadgroup atomic_uint wg_min_x, wg_min_y, wg_min_z;
    threadgroup atomic_uint wg_max_x, wg_max_y, wg_max_z;

    if (lid == 0u) {
        atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_x, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_y, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_z, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_x, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_y, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_z, 0u, memory_order_relaxed);
    }
    if (lid < 8u) {
        uint bx = bx0 + ((lid >> 2u) & 1u);
        uint by = by0 + ((lid >> 1u) & 1u);
        uint bz = bz0 + (lid & 1u);
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            uint s1 = brick_vel_f16->map[block_index(int(bx), int(by), int(bz))];
            if (s1 > 0u) bbase = int((s1 - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool grid_in = (origin.x >= 0 && origin.x + 7 < BOX_X &&
                    origin.y >= 0 && origin.y + 7 < BOX_Y &&
                    origin.z >= 0 && origin.z + 7 < BOX_Z);
    int lz0 = int(lid & 7u);
    int ly0 = int((lid >> 3u) & 7u);
    int lx0 = int(lid >> 6u);
    int gy0 = origin.y + ly0;
    int gz0 = origin.z + lz0;
    bool yz_in = grid_in || (gy0 >= 0 && gy0 < BOX_Y && gz0 >= 0 && gz0 < BOX_Z);
    uint slot_base = uint(ly0 * 9 + lz0);

    for (int k = 0; k < 4; k++) {
        int lx = lx0 + k * 2;
        int gx = origin.x + lx;
        half3 v = half3(0.0h);
        if (yz_in && (grid_in || (gx >= 0 && gx < BOX_X))) {
            uint dbx = (uint(gx) >> 3u) - bx0;
            uint dby = (uint(gy0) >> 3u) - by0;
            uint dbz = (uint(gz0) >> 3u) - bz0;
            int bbase = s_bbase[(dbx << 2u) | (dby << 1u) | dbz];
            if (bbase >= 0) {
                v = brick_vel_f16->cells[uint(bbase) | brick_local_index(gx, gy0, gz0)].xyz;
            }
        }
        uint slot = uint(lx * 72) + slot_base;
        s_vx[slot] = v.x;
        s_vy[slot] = v.y;
        s_vz[slot] = v.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 center = float3(o + 3);
    uint nearby = nearby_ducks_precleared(cache, ducks, duck_args[4], lid, 128, center, 10);
    float r_pos = 7.25f + 0.90f * float(nearby);
    uint mask = river_mask(center, r_pos, lane, params.river);
    uint bounds_mask = bin_bounds_mask(center, r_pos, mask, params.sim_dt, params.river);

    uint3 lmin = uint3(1023u);
    uint3 lmax = uint3(0u);
    uint seed = (params.frame_index * 2u) ^ 0x51a7c3d1u;
    for (uint p = range.x + lid; p < range.y; p += 128u) {
        uint3 q    = unpack_q(pos_buf[p]);
        float3 pos = float3(q) * (1.0f / 1024.0f);
        int3 cidx  = int3(q >> 10u);
        float3 d   = float3(q & 1023u) * (1.0f / 1024.0f) - 0.5f;
        int3 base_l = clamp(cidx - int3(1) - origin, int3(0), int3(5));

        float3 vel;
        uint3 cp;
        gather_tile_half<9, 72>(s_vx, s_vy, s_vz, base_l, d, vel, cp);

        uint3 nc = finalize_g2p_particle(p, pos, vel, cp, seed, mask, bounds_mask, cache, nearby,
                                         params, pos_buf, vel_c_buf);
        lmin = min(lmin, nc);
        lmax = max(lmax, nc);
    }

    reduce_bounds_simd(lmin, lmax, lane, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    write_bin_bounds_and_origin(wg_id, lid, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z,
                                bin_origins, bin_bounds, false, params.river, nullptr);
}

inline uint3 g2p_sub1_sample_and_finalize(
    uint p,
    int3 origin,
    threadgroup const half* s_vx,
    threadgroup const half* s_vy,
    threadgroup const half* s_vz,
    device const BrickVelF16* brick_vel_f16,
    uint seed,
    uint mask,
    uint wg_bounds,
    threadgroup const Hulls& cache,
    uint nearby,
    constant SimParams& params,
    device uint2* pos_buf,
    device uint4* vel_c_buf
) {
    uint3 q    = unpack_q(pos_buf[p]);
    float3 pos = float3(q) * (1.0f / 1024.0f);
    int3 cidx  = int3(q >> 10u);
    float3 d   = float3(q & 1023u) * (1.0f / 1024.0f) - 0.5f;

    int3 base_l = cidx - int3(1) - origin;
    bool all_in = ((uint(base_l.x) | uint(base_l.y) | uint(base_l.z)) < 8u);

    float3 vel;
    uint3 cp;
    if (all_in) {
        gather_tile_half<10, 100>(s_vx, s_vy, s_vz, base_l, d, vel, cp);
    } else {
        float3 w0 = 0.5f * (0.5f - d) * (0.5f - d);
        float3 w1 = 0.75f - d * d;
        float3 w2 = 0.5f * (0.5f + d) * (0.5f + d);
        vel = float3(0.0f);
        float3 b0_diff = float3(0.0f), b1_diff = float3(0.0f), b2_diff = float3(0.0f);
        for (int gx = 0; gx < 3; gx++) {
            int rx = cidx.x + gx - 1;
            if (rx < 0 || rx >= BOX_X) continue;
            float wxv = (gx == 0) ? w0.x : ((gx == 1) ? w1.x : w2.x);
            float3 vx = float3(0.0f);
            for (int gy = 0; gy < 3; gy++) {
                int ry = cidx.y + gy - 1;
                if (ry < 0 || ry >= BOX_Y) continue;
                float wxy = wxv * ((gy == 0) ? w0.y : ((gy == 1) ? w1.y : w2.y));
                float3 vxy = float3(0.0f);
                for (int gz = 0; gz < 3; gz++) {
                    int rz = cidx.z + gz - 1;
                    if (rz < 0 || rz >= BOX_Z) continue;
                    uint s1 = brick_vel_f16->map[block_index(rx >> 3, ry >> 3, rz >> 3)];
                    if (s1 == 0u) continue;
                    uint ci = ((s1 - 1u) << 9u) | brick_local_index(rx, ry, rz);
                    float wzv = (gz == 0) ? w0.z : ((gz == 1) ? w1.z : w2.z);
                    float3 vg = (wxy * wzv) * float3(brick_vel_f16->cells[ci].xyz);
                    vxy += vg;
                    if (gz == 0) b2_diff -= vg;
                    else if (gz == 2) b2_diff += vg;
                }
                vx += vxy;
                if (gy == 0) b1_diff -= vxy;
                else if (gy == 2) b1_diff += vxy;
            }
            vel += vx;
            if (gx == 0) b0_diff -= vx;
            else if (gx == 2) b0_diff += vx;
        }
        half3 cb0 = half3(clamp(b0_diff - d.x * vel, float3(-5.0f), float3(5.0f)));
        half3 cb1 = half3(clamp(b1_diff - d.y * vel, float3(-5.0f), float3(5.0f)));
        half3 cb2 = half3(clamp(b2_diff - d.z * vel, float3(-5.0f), float3(5.0f)));
        cp = pack_c_half_hw(cb0, cb1, cb2);
    }

    uint p_bounds = all_in ? wg_bounds : 0x1Fu;
    return finalize_g2p_particle(p, pos, vel, cp, seed, mask, p_bounds, cache, nearby,
                                 params, pos_buf, vel_c_buf);
}

inline void load_tile_box_half(
    uint lid,
    int3 origin,
    uint bx0, uint by0, uint bz0,
    int lx0, int ly0, int lz0,
    int wx, int wy, int wz,
    threadgroup const int* s_bbase,
    device const BrickVelF16* brick_vel_f16,
    threadgroup half* s_vx,
    threadgroup half* s_vy,
    threadgroup half* s_vz
) {
    int wxy = wx * wy;
    if (wxy <= 128) {
        if (int(lid) < wxy) {
            int dy = int(lid) % wy, dx = int(lid) / wy;
            int lx = lx0 + dx, ly = ly0 + dy;
            int gx = origin.x + lx, gy = origin.y + ly;
            bool xy_in = (gx >= 0 && gx < BOX_X && gy >= 0 && gy < BOX_Y);
            int sbase = (lx * 10 + ly) * 10 + lz0;
            int gz0 = origin.z + lz0;
            uint dbxy = ((uint(gx) >> 3u) - bx0) * 3u + ((uint(gy) >> 3u) - by0);
            int dz = 0;
            while (dz < wz) {
                int gz = gz0 + dz;
                if (xy_in && gz >= 0 && gz < BOX_Z) {
                    int bbase = s_bbase[dbxy * 3u + ((uint(gz) >> 3u) - bz0)];
                    if ((gz & 1) == 0 && dz + 1 < wz && gz + 1 < BOX_Z) {
                        if (bbase >= 0) {
                            uint ci = uint(bbase) | brick_local_index(gx, gy, gz);
                            uint4 raw = *(device const uint4*)&brick_vel_f16->cells[ci];
                            half4 v0 = as_type<half4>(raw.xy);
                            half4 v1 = as_type<half4>(raw.zw);
                            int slot = sbase + dz;
                            s_vx[slot] = v0.x; s_vy[slot] = v0.y; s_vz[slot] = v0.z;
                            s_vx[slot + 1] = v1.x; s_vy[slot + 1] = v1.y; s_vz[slot + 1] = v1.z;
                        } else {
                            int slot = sbase + dz;
                            s_vx[slot] = 0.0h; s_vy[slot] = 0.0h; s_vz[slot] = 0.0h;
                            s_vx[slot + 1] = 0.0h; s_vy[slot + 1] = 0.0h; s_vz[slot + 1] = 0.0h;
                        }
                        dz += 2;
                        continue;
                    }
                    half3 v = (bbase >= 0) ? brick_vel_f16->cells[uint(bbase) | brick_local_index(gx, gy, gz)].xyz : half3(0.0h);
                    int slot = sbase + dz;
                    s_vx[slot] = v.x; s_vy[slot] = v.y; s_vz[slot] = v.z;
                } else {
                    int slot = sbase + dz;
                    s_vx[slot] = 0.0h; s_vy[slot] = 0.0h; s_vz[slot] = 0.0h;
                }
                dz += 1;
            }
        }
    } else {
        int box_total = wxy * wz;
        for (int idx = int(lid); idx < box_total; idx += 128) {
            int dz = idx % wz, t = idx / wz;
            int dy = t % wy, dx = t / wy;
            int lx = lx0 + dx, ly = ly0 + dy, lz = lz0 + dz;
            int3 g = origin + int3(lx, ly, lz);
            half3 v = half3(0.0h);
            if (g.x >= 0 && g.x < BOX_X && g.y >= 0 && g.y < BOX_Y && g.z >= 0 && g.z < BOX_Z) {
                uint dbx = (uint(g.x) >> 3u) - bx0;
                uint dby = (uint(g.y) >> 3u) - by0;
                uint dbz = (uint(g.z) >> 3u) - bz0;
                int bbase = s_bbase[(dbx * 3u + dby) * 3u + dbz];
                if (bbase >= 0) {
                    v = brick_vel_f16->cells[uint(bbase) | brick_local_index(g.x, g.y, g.z)].xyz;
                }
            }
            int slot = (lx * 10 + ly) * 10 + lz;
            s_vx[slot] = v.x; s_vy[slot] = v.y; s_vz[slot] = v.z;
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void g2p_sub1(
    device uint2* pos_buf                   [[buffer(0)]],
    device uint4* vel_c_buf                 [[buffer(1)]],
    device const uint4* active_bins         [[buffer(2)]],
    device uint2* bin_bounds                [[buffer(3)]],
    device const BrickVelF16* brick_vel_f16 [[buffer(4)]],
    constant SimParams& params              [[buffer(5)]],
    device const Duck* ducks                [[buffer(6)]],
    device const uint* duck_args            [[buffer(8)]],
    device uint* bin_origins                [[buffer(9)]],
    uint wg_id                              [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    uint4 ab    = active_bins[wg_id];
    uint2 range = uint2(ab.y, ab.z);
    if (range.x >= range.y) return;

    int3 b_orig = unpack_cell_coord(bin_origins[wg_id]);
    int3 origin = b_orig - int3(2);
    int3 o_lo   = max(origin, int3(0));
    uint bx0    = uint(o_lo.x) >> 3u;
    uint by0    = uint(o_lo.y) >> 3u;
    uint bz0    = uint(o_lo.z) >> 3u;
    uint2 bb    = bin_bounds[wg_id];
    int3 bb_lo  = unpack_cell_coord(bb.x);
    int3 bb_hi  = unpack_cell_coord(bb.y);
    int lx0 = max(bb_lo.x - b_orig.x + 1, 0), lx1 = min(bb_hi.x - b_orig.x + 1, 7);
    int ly0 = max(bb_lo.y - b_orig.y + 1, 0), ly1 = min(bb_hi.y - b_orig.y + 1, 7);
    int lz0 = max(bb_lo.z - b_orig.z + 1, 0), lz1 = min(bb_hi.z - b_orig.z + 1, 7);
    bool has_box = (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1);
    int wx = lx1 - lx0 + 3, wy = ly1 - ly0 + 3, wz = lz1 - lz0 + 3;

    threadgroup half        s_vx[1000];
    threadgroup half        s_vy[1000];
    threadgroup half        s_vz[1000];
    threadgroup int         s_bbase[27];
    threadgroup Hulls       cache;
    threadgroup atomic_uint wg_min_x, wg_min_y, wg_min_z;
    threadgroup atomic_uint wg_max_x, wg_max_y, wg_max_z;

    if (lid == 0u) {
        atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_x, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_y, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_z, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_x, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_y, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_z, 0u, memory_order_relaxed);
    }
    if (lid < 27u) {
        uint dx = (lid * 57u) >> 9u;
        uint rem = lid - dx * 9u;
        uint dy = (rem * 171u) >> 9u;
        uint dz = rem - dy * 3u;
        uint bx = bx0 + dx;
        uint by = by0 + dy;
        uint bz = bz0 + dz;
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            uint s1 = brick_vel_f16->map[block_index(int(bx), int(by), int(bz))];
            if (s1 > 0u) bbase = int((s1 - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_box) {
        load_tile_box_half(lid, origin, bx0, by0, bz0, lx0, ly0, lz0, wx, wy, wz,
                           s_bbase, brick_vel_f16, s_vx, s_vy, s_vz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 bb_hi_f = float3(bb_hi + int3(1));
    float3 center = 0.5f * (float3(bb_lo) + bb_hi_f);
    float half_diag = 0.5f * length(bb_hi_f - float3(bb_lo));
    float max_move = 4.2f * params.sim_dt;
    uint nearby = nearby_ducks_precleared(cache, ducks, duck_args[4], lid, 128, center, half_diag + max_move + 0.70f);
    float r_pos = half_diag + max_move + 0.65f + 0.90f * float(nearby);
    uint mask = river_mask(center, r_pos, lane, params.river);
    uint wg_bounds = bin_bounds_mask(center, r_pos, mask, params.sim_dt, params.river);

    uint3 lmin = uint3(1023u);
    uint3 lmax = uint3(0u);
    uint seed = (params.frame_index * 2u + 1u) ^ 0x51a7c3d1u;
    for (uint p = range.x + lid; p < range.y; p += 128u) {
        uint3 nc = g2p_sub1_sample_and_finalize(p, origin, s_vx, s_vy, s_vz, brick_vel_f16, seed, mask, wg_bounds,
                                                cache, nearby, params, pos_buf, vel_c_buf);
        lmin = min(lmin, nc);
        lmax = max(lmax, nc);
    }

    reduce_bounds_simd(lmin, lmax, lane, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    write_bin_bounds_and_origin(wg_id, lid, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z,
                                bin_origins, bin_bounds, false, params.river, nullptr);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void g2p_sub1_hist(
    device uint2* pos_buf                   [[buffer(0)]],
    device uint4* vel_c_buf                 [[buffer(1)]],
    device const uint4* active_bins         [[buffer(2)]],
    device uint2* bin_bounds                [[buffer(3)]],
    device const BrickVelF16* brick_vel_f16 [[buffer(4)]],
    constant SimParams& params              [[buffer(5)]],
    device const Duck* ducks                [[buffer(6)]],
    device atomic_uint* b6_counts           [[buffer(7)]],
    device const uint* duck_args            [[buffer(8)]],
    device uint* bin_origins                [[buffer(9)]],
    device atomic_uint* recycle_bins        [[buffer(10)]],
    uint wg_id                              [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    uint4 ab    = active_bins[wg_id];
    uint2 range = uint2(ab.y, ab.z);
    if (range.x >= range.y) return;

    int3 b_orig = unpack_cell_coord(bin_origins[wg_id]);
    int3 origin = b_orig - int3(2);
    int3 hb     = clamp(int3((uint3(b_orig) * 10923u) >> 16u), int3(0), int3(B6_X - 1, B6_Y - 1, B6_Z - 1));
    int3 o_lo   = max(origin, int3(0));
    uint bx0    = uint(o_lo.x) >> 3u;
    uint by0    = uint(o_lo.y) >> 3u;
    uint bz0    = uint(o_lo.z) >> 3u;
    uint2 bb    = bin_bounds[wg_id];
    int3 bb_lo  = unpack_cell_coord(bb.x);
    int3 bb_hi  = unpack_cell_coord(bb.y);
    int lx0 = max(bb_lo.x - b_orig.x + 1, 0), lx1 = min(bb_hi.x - b_orig.x + 1, 7);
    int ly0 = max(bb_lo.y - b_orig.y + 1, 0), ly1 = min(bb_hi.y - b_orig.y + 1, 7);
    int lz0 = max(bb_lo.z - b_orig.z + 1, 0), lz1 = min(bb_hi.z - b_orig.z + 1, 7);
    bool has_box = (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1);
    int wx = lx1 - lx0 + 3, wy = ly1 - ly0 + 3, wz = lz1 - lz0 + 3;

    threadgroup half        s_vx[1000];
    threadgroup half        s_vy[1000];
    threadgroup half        s_vz[1000];
    threadgroup int         s_bbase[27];
    threadgroup Hulls       cache;
    threadgroup atomic_uint local_hist[27];
    threadgroup atomic_uint wg_min_x, wg_min_y, wg_min_z;
    threadgroup atomic_uint wg_max_x, wg_max_y, wg_max_z;

    if (lid == 0u) {
        atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_x, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_y, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_min_z, 1023u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_x, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_y, 0u, memory_order_relaxed);
        atomic_store_explicit(&wg_max_z, 0u, memory_order_relaxed);
    }
    if (lid < 27u) {
        atomic_store_explicit(&local_hist[lid], 0u, memory_order_relaxed);
        uint dx = (lid * 57u) >> 9u;
        uint rem = lid - dx * 9u;
        uint dy = (rem * 171u) >> 9u;
        uint dz = rem - dy * 3u;
        uint bx = bx0 + dx;
        uint by = by0 + dy;
        uint bz = bz0 + dz;
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            uint s1 = brick_vel_f16->map[block_index(int(bx), int(by), int(bz))];
            if (s1 > 0u) bbase = int((s1 - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_box) {
        load_tile_box_half(lid, origin, bx0, by0, bz0, lx0, ly0, lz0, wx, wy, wz,
                           s_bbase, brick_vel_f16, s_vx, s_vy, s_vz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 bb_hi_f = float3(bb_hi + int3(1));
    float3 center = 0.5f * (float3(bb_lo) + bb_hi_f);
    float half_diag = 0.5f * length(bb_hi_f - float3(bb_lo));
    float max_move = 4.2f * params.sim_dt;
    uint nearby = nearby_ducks_precleared(cache, ducks, duck_args[4], lid, 128, center, half_diag + max_move + 0.70f);
    float r_pos = half_diag + max_move + 0.65f + 0.90f * float(nearby);
    uint mask = river_mask(center, r_pos, lane, params.river);
    uint wg_bounds = bin_bounds_mask(center, r_pos, mask, params.sim_dt, params.river);

    uint3 lmin = uint3(1023u);
    uint3 lmax = uint3(0u);
    uint seed = (params.frame_index * 2u + 1u) ^ 0x51a7c3d1u;
    uint c13 = 0u;
    uint n_iters = (range.y - range.x + 127u) >> 7u;
    for (uint iter = 0u; iter < n_iters; iter++) {
        uint p = range.x + iter * 128u + lid;
        bool valid = (p < range.y);
        bool other = false;
        uint hist_slot = 0u;

        if (valid) {
            uint3 nc = g2p_sub1_sample_and_finalize(p, origin, s_vx, s_vy, s_vz, brick_vel_f16, seed, mask, wg_bounds,
                                                    cache, nearby, params, pos_buf, vel_c_buf);
            lmin = min(lmin, nc);
            lmax = max(lmax, nc);

            int3 nb3 = clamp(int3((nc * 10923u) >> 16u), int3(0), int3(B6_X - 1, B6_Y - 1, B6_Z - 1));
            int3 hd  = nb3 - hb + int3(1);
            if (((uint(hd.x) | uint(hd.y) | uint(hd.z)) < 3u)) {
                hist_slot = uint((hd.x * 3 + hd.y) * 3 + hd.z);
                if (hist_slot == 13u) c13 += 1u;
                else other = true;
            } else {
                uint nbin = uint((nb3.x * B6_Y + nb3.y) * B6_Z + nb3.z);
                atomic_fetch_add_explicit(&b6_counts[nbin], 1u, memory_order_relaxed);
            }
        }

        uint rem = uint(simd_vote::vote_t(simd_ballot(other)));
        while (rem != 0u) {
            uint leader = uint(ctz(rem));
            uint s = simd_broadcast(hist_slot, leader);
            uint m = uint(simd_vote::vote_t(simd_ballot(other && hist_slot == s)));
            if (lane == leader) {
                atomic_fetch_add_explicit(&local_hist[s], uint(popcount(m)), memory_order_relaxed);
            }
            rem &= ~m;
        }
    }
    uint sg_c13 = simd_sum(c13);
    if (lane == 0u && sg_c13 > 0u) {
        atomic_fetch_add_explicit(&local_hist[13], sg_c13, memory_order_relaxed);
    }

    reduce_bounds_simd(lmin, lmax, lane, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 27u) {
        uint c = atomic_load_explicit(&local_hist[lid], memory_order_relaxed);
        if (c > 0u) {
            uint dux = (lid * 57u) >> 9u;
            uint rem = lid - dux * 9u;
            uint duy = (rem * 171u) >> 9u;
            uint duz = rem - duy * 3u;
            int3 nb = hb + int3(int(dux) - 1, int(duy) - 1, int(duz) - 1);
            if (nb.x >= 0 && nb.x < B6_X && nb.y >= 0 && nb.y < B6_Y && nb.z >= 0 && nb.z < B6_Z) {
                uint nbin = uint((nb.x * B6_Y + nb.y) * B6_Z + nb.z);
                atomic_fetch_add_explicit(&b6_counts[nbin], c, memory_order_relaxed);
            }
        }
    }
    write_bin_bounds_and_origin(wg_id, lid, wg_min_x, wg_min_y, wg_min_z, wg_max_x, wg_max_y, wg_max_z,
                                bin_origins, bin_bounds, true, params.river, recycle_bins);
}
