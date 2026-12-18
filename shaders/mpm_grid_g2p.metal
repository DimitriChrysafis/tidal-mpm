#include "river_sdf.h"
#include "duck_hull.h"

inline uint cell_index(int x, int y, int z) {
    return uint(((x * GRID_Y) + y) * GRID_Z + z);
}

inline int3 decode_b6(uint bin) {
    int bz  = int(bin % B6_Z);
    int tmp = int(bin / B6_Z);
    int by  = tmp % B6_Y;
    int bx  = tmp / B6_Y;
    return int3(bx, by, bz);
}

kernel void update_grid(
    device int4* cells                           [[buffer(0)]],
    device const uint* active_blks               [[buffer(1)]],
    constant SimParams& params                   [[buffer(2)]],
    device const Duck* ducks                     [[buffer(3)]],
    device const uint* duck_args                 [[buffer(4)]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]]
) {
    uint b = active_blks[wg_id];
    if (b >= TOTAL_BLOCKS) return;

    int bz  = int(b % BLOCKS_Z);
    int tmp = int(b / BLOCKS_Z);
    int by  = tmp % BLOCKS_Y;
    int bx  = tmp / BLOCKS_Y;

    constant RiverScene& r = params.river;
    float3 center = float3(bx, by, bz) * 8 + 4;
    uint mask = river_mask(center, 7.4f, lane, r);
    threadgroup Hulls cache;
    uint nearby = nearby_ducks(cache, ducks, duck_args[4], lid, 256, center, 6.963f);

    int lz  = int(lid & 7u);
    int ly  = int((lid >> 3u) & 7u);
    int lx0 = int((lid >> 6u) & 3u);

    int gy = by * 8 + ly;
    int gz = bz * 8 + lz;
    float fy = float(gy) + 0.5f;
    float fz = float(gz) + 0.5f;

    float g_step = -0.34f * params.sim_dt;

    for (int pass = 0; pass < 2; pass++) {
        int gx = bx * 8 + lx0 + pass * 4;
        uint cidx = cell_index(gx, gy, gz);
        int4 raw = cells[cidx];
        if (raw.w <= 0) continue;

        float fx = float(gx) + 0.5f;
        float3 p = float3(fx, fy, fz);
        float3 v = float3(raw.xyz) / float(raw.w);
        v.y += g_step;

        if (mask) {
            float4 hit = river_hit(p, deck_point(p, r), mask, 0.75f, r);
            if (hit.w < 0.75f) {
                float3 obs = obstacle_velocity(p, r);
                float vn = dot(v - obs, hit.xyz);
                if (vn < 0) v = (v - obs - vn * hit.xyz) * (1 - 0.014f * params.time_scale) + obs;
            }
        }
        if (nearby) collide_ducks(p, v, cache, nearby, params.time_scale, false);
        if (gx < 2 || gx > BOX_X - 3) v.x = 0;
        if (gy < 2 || gy > BOX_Y - 3) v.y = 0;
        if (gz < 2 || gz > BOX_Z - 3) v.z = 0;
        if (dot(v, v) > 36) v *= 6 * rsqrt(dot(v, v));

        cells[cidx] = int4(int3(round(v * FP_MULT)), raw.w);
    }
}

inline float3 finalize_g2p_particle(
    uint p,
    float3 pos,
    float foam_old,
    float3 vel,
    float3 b0,
    float3 b1,
    float3 b2,
    uint mask,
    threadgroup const Hulls& cache,
    uint nearby,
    constant SimParams& params,
    device float4* pos_buf,
    device half4* vel_buf,
    device half4* c03_buf,
    device half4* c47_buf
) {
    float3 c0 = clamp(4.0f * b0, float3(-20.0f), float3(20.0f));
    float3 c1 = clamp(4.0f * b1, float3(-20.0f), float3(20.0f));
    float3 c2 = clamp(4.0f * b2, float3(-20.0f), float3(20.0f));

    constant RiverScene& r = params.river;
    float sim_dt = params.sim_dt;
    float ts = params.time_scale;
    if (dot(vel, vel) > 17.64f) vel *= 4.2f * rsqrt(dot(vel, vel));
    pos += vel * sim_dt;
    if (nearby) {
        collide_ducks(pos, vel, cache, nearby, ts, true);
        if (dot(vel, vel) > 17.64f) vel *= 4.2f * rsqrt(dot(vel, vel));
    }
    float foam_imp = 0;
    float3 q = deck_point(pos, r);
    if (mask) {
        float4 hit = river_hit(pos, q, mask, 0.65f, r);
        if (hit.w < 0.65f) {
            pos += hit.xyz * (0.65f - hit.w);
            float3 obs = obstacle_velocity(pos, r);
            float vn = dot(vel - obs, hit.xyz);
            if (vn < 0) {
                foam_imp = saturate(-vn * 0.42f);
                vel = (vel - obs - vn * hit.xyz) * (1 - 0.02f * ts) + obs;
            }
            q = deck_point(pos, r);
        }
    }
    if (pos.x < 18.8f) { pos.x = 18.8f; vel.x = abs(vel.x) * 0.35f; }
    if (pos.x > 209.2f) { pos.x = 209.2f; vel.x = -abs(vel.x) * 0.35f; }
    if (pos.z < r.top_z - 15.35f) {
        pos.z = r.top_z - 15.35f;
        if (vel.z < 0) vel.z *= -0.35f;
    }
    if (abs(q.z) < 135.5f && q.y < 0.55f) {
        float3 n = float3(0, r.cosine, r.sine);
        pos += n * (0.55f - q.y);
        vel -= n * (1.15f * min(dot(vel, n), 0.0f));
    }
    constexpr float3 box(BOX_X, BOX_Y, BOX_Z);
    pos = clamp(pos, float3(2), box - 2.5f);
    float3 next = pos + vel * (sim_dt * 3);
    vel += 0.3f * ts * (clamp(next, float3(3), box - 4) - next);

    float spd_out = length(vel);
    float theta = c0.x + c1.y + c2.z;
    float3 omega = float3(c1.z - c2.y, c2.x - c0.z, c0.y - c1.x);
    float om2 = dot(omega, omega);
    float s01 = 0.5f * (c0.y + c1.x), s02 = 0.5f * (c0.z + c2.x), s12 = 0.5f * (c1.z + c2.y);
    float dev2 = max(0.0f, c0.x*c0.x + c1.y*c1.y + c2.z*c2.z + 2.0f*(s01*s01 + s02*s02 + s12*s12) - (theta*theta)*(1.0f/3.0f));
    float e_rot = 1.0f - exp(-om2 * 0.42f);
    float e_str = 1.0f - exp(-dev2 * 0.55f);
    float e_div = 1.0f - exp(-theta * theta * 1.15f);
    float e_inst = clamp(max(e_rot, 0.72f * e_str) * (0.38f + 0.62f * e_div) * clamp(spd_out * 0.36f, 0.0f, 1.0f), 0.0f, 1.0f);
    e_inst = max(e_inst, foam_imp);
    float foam_out = max(e_inst, foam_old * exp(-sim_dt * 0.22f));

    pos_buf[p] = float4(pos, pack_speed_foam(spd_out, foam_out));
    vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), half(c2.z));
    c03_buf[p] = half4(half(c0.x),  half(c1.x),  half(c2.x),  half(c0.y));
    c47_buf[p] = half4(half(c1.y),  half(c2.y),  half(c0.z),  half(c1.z));
    return pos;
}

// -------------------------------------------------------------------------
// G2P Substep 0: Strictly in-tile 8^3 SoA [576] padded tile (zero fallback branch)
// -------------------------------------------------------------------------
kernel void g2p_sub0(
    device float4* pos_buf                       [[buffer(0)]],
    device half4* vel_buf                        [[buffer(1)]],
    device half4* c03_buf                        [[buffer(2)]],
    device half4* c47_buf                        [[buffer(3)]],
    device const uint2* bin_ranges               [[buffer(4)]],
    device const uint* active_b6                 [[buffer(5)]],
    device const int4* cells                     [[buffer(6)]],
    constant SimParams& params                   [[buffer(7)]],
    device const Duck* ducks                     [[buffer(8)]],
    device const uint* duck_args                 [[buffer(10)]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(1);

    threadgroup float s_vx[576];
    threadgroup float s_vy[576];
    threadgroup float s_vz[576];

    for (uint idx = lid; idx < 512u; idx += 128u) {
        int lz = int(idx & 7u);
        int ly = int((idx >> 3u) & 7u);
        int lx = int(idx >> 6u);
        int3 g = origin + int3(lx, ly, lz);
        float3 v = float3(0.0f);
        if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
            int4 c = cells[cell_index(g.x, g.y, g.z)];
            if (c.w > 0) v = float3(c.xyz) * INV_FP_MULT;
        }
        uint slot = uint((lx * 8 + ly) * 9 + lz);
        s_vx[slot] = v.x;
        s_vy[slot] = v.y;
        s_vz[slot] = v.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 center = float3(b * 6 + 3);
    threadgroup Hulls cache;
    uint nearby = nearby_ducks(cache, ducks, duck_args[4], lid, 128, center, 10);
    uint mask = river_mask(center, 7.25f + 0.90f * nearby, lane, params.river);

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float4 pw  = pos_buf[p];
        float3 pos = pw.xyz;
        float foam_old = unpack_speed_foam(pw.w).y;
        int3 cidx  = int3(floor(pos));
        float3 d   = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = clamp(cidx - int3(1) - origin, int3(0), int3(5));

        float3 vel = float3(0.0f);
        float3 b0  = float3(0.0f);
        float3 b1  = float3(0.0f);
        float3 b2  = float3(0.0f);

        for (int gx = 0; gx < 3; gx++) {
            float dx = float(gx - 1) - d.x;
            float wx = w[gx].x;
            int x_off = (base_l.x + gx) * 8;
            for (int gy = 0; gy < 3; gy++) {
                float dy = float(gy - 1) - d.y;
                float wxy = wx * w[gy].y;
                int xy_off = (x_off + base_l.y + gy) * 9 + base_l.z;
                for (int gz = 0; gz < 3; gz++) {
                    float dz = float(gz - 1) - d.z;
                    uint slot = uint(xy_off + gz);
                    float3 gv = float3(s_vx[slot], s_vy[slot], s_vz[slot]);
                    float3 wv = (wxy * w[gz].z) * gv;
                    vel += wv;
                    b0  += wv * dx;
                    b1  += wv * dy;
                    b2  += wv * dz;
                }
            }
        }

        (void)finalize_g2p_particle(p, pos, foam_old, vel, b0, b1, b2, mask, cache, nearby, params,
                                   pos_buf, vel_buf, c03_buf, c47_buf);
    }
}

// -------------------------------------------------------------------------
// G2P Substep 1: Expanded 10^3 SoA [1000] tile + Fused Next-Frame B6 Histogram!
// Cuts tile escape from 11.3% -> 0.02% and eliminates steady-state emit_histogram pass.
// -------------------------------------------------------------------------
kernel void g2p_sub1(
    device float4* pos_buf                       [[buffer(0)]],
    device half4* vel_buf                        [[buffer(1)]],
    device half4* c03_buf                        [[buffer(2)]],
    device half4* c47_buf                        [[buffer(3)]],
    device const uint2* bin_ranges               [[buffer(4)]],
    device const uint* active_b6                 [[buffer(5)]],
    device const int4* cells                     [[buffer(6)]],
    constant SimParams& params                   [[buffer(7)]],
    device const Duck* ducks                     [[buffer(8)]],
    device const uint* duck_args                 [[buffer(10)]],
    device atomic_uint* b6_counts                [[buffer(9)]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(2);

    threadgroup float s_vx[1000];
    threadgroup float s_vy[1000];
    threadgroup float s_vz[1000];
    threadgroup atomic_uint local_hist[27];

    if (lid < 27u) {
        atomic_store_explicit(&local_hist[lid], 0u, memory_order_relaxed);
    }

    for (uint idx = lid; idx < 1000u; idx += 128u) {
        int lx  = int(idx / 100u);
        int rem = int(idx % 100u);
        int ly  = rem / 10;
        int lz  = rem % 10;
        int3 g  = origin + int3(lx, ly, lz);
        float3 v = float3(0.0f);
        if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
            int4 c = cells[cell_index(g.x, g.y, g.z)];
            if (c.w > 0) v = float3(c.xyz) * INV_FP_MULT;
        }
        s_vx[idx] = v.x;
        s_vy[idx] = v.y;
        s_vz[idx] = v.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 center = float3(b * 6 + 3);
    threadgroup Hulls cache;
    uint nearby = nearby_ducks(cache, ducks, duck_args[4], lid, 128, center, 11);
    uint mask = river_mask(center, 8.15f + 0.90f * nearby, lane, params.river);

    uint n_iters = (range.y - range.x + 127u) >> 7u;
    for (uint iter = 0u; iter < n_iters; iter++) {
        uint p = range.x + iter * 128u + lid;
        bool valid = (p < range.y);
        bool in_local = false;
        uint hist_slot = 0u;

        if (valid) {
            float4 pw  = pos_buf[p];
            float3 pos = pw.xyz;
            float foam_old = unpack_speed_foam(pw.w).y;
            int3 cidx  = int3(floor(pos));
            float3 d   = pos - float3(cidx) - 0.5f;

            float3 w[3];
            w[0] = 0.5f * (0.5f - d) * (0.5f - d);
            w[1] = 0.75f - d * d;
            w[2] = 0.5f * (0.5f + d) * (0.5f + d);

            int3 base_l = cidx - int3(1) - origin;
            bool all_in = (base_l.x >= 0 && base_l.x <= 7 &&
                           base_l.y >= 0 && base_l.y <= 7 &&
                           base_l.z >= 0 && base_l.z <= 7);

            float3 vel = float3(0.0f);
            float3 b0  = float3(0.0f);
            float3 b1  = float3(0.0f);
            float3 b2  = float3(0.0f);

            if (all_in) {
                for (int gx = 0; gx < 3; gx++) {
                    float dx = float(gx - 1) - d.x;
                    float wx = w[gx].x;
                    int x_off = (base_l.x + gx) * 10;
                    for (int gy = 0; gy < 3; gy++) {
                        float dy = float(gy - 1) - d.y;
                        float wxy = wx * w[gy].y;
                        int xy_off = (x_off + base_l.y + gy) * 10 + base_l.z;
                        for (int gz = 0; gz < 3; gz++) {
                            float dz = float(gz - 1) - d.z;
                            uint slot = uint(xy_off + gz);
                            float3 gv = float3(s_vx[slot], s_vy[slot], s_vz[slot]);
                            float3 wv = (wxy * w[gz].z) * gv;
                            vel += wv;
                            b0  += wv * dx;
                            b1  += wv * dy;
                            b2  += wv * dz;
                        }
                    }
                }
            } else {
                for (int gx = 0; gx < 3; gx++) {
                    int rx = cidx.x + gx - 1;
                    if (rx < 0 || rx >= GRID_X) continue;
                    float dx = float(gx - 1) - d.x;
                    float wx = w[gx].x;
                    for (int gy = 0; gy < 3; gy++) {
                        int ry = cidx.y + gy - 1;
                        if (ry < 0 || ry >= GRID_Y) continue;
                        float dy = float(gy - 1) - d.y;
                        float wxy = wx * w[gy].y;
                        for (int gz = 0; gz < 3; gz++) {
                            int rz = cidx.z + gz - 1;
                            if (rz < 0 || rz >= GRID_Z) continue;
                            int4 c = cells[cell_index(rx, ry, rz)];
                            if (c.w <= 0) continue;
                            float dz = float(gz - 1) - d.z;
                            float3 wv = (wxy * w[gz].z) * (float3(c.xyz) * INV_FP_MULT);
                            vel += wv;
                            b0  += wv * dx;
                            b1  += wv * dy;
                            b2  += wv * dz;
                        }
                    }
                }
            }

            float3 new_pos = finalize_g2p_particle(p, pos, foam_old, vel, b0, b1, b2, mask, cache, nearby, params,
                                   pos_buf, vel_buf, c03_buf, c47_buf);

            int3 nb3 = clamp(int3(floor(new_pos)) / 6, int3(0), int3(B6_X - 1, B6_Y - 1, B6_Z - 1));
            int3 hd  = nb3 - b + int3(1);
            if (hd.x >= 0 && hd.x <= 2 && hd.y >= 0 && hd.y <= 2 && hd.z >= 0 && hd.z <= 2) {
                in_local = true;
                hist_slot = uint((hd.x * 3 + hd.y) * 3 + hd.z);
            } else {
                uint nbin = uint((nb3.x * B6_Y + nb3.y) * B6_Z + nb3.z);
                atomic_fetch_add_explicit(&b6_counts[nbin], 1u, memory_order_relaxed);
            }
        }

        // Uniform SIMD-coalesced histogram update (fast-path when all particles stay in bin b!)
        ulong m13 = (ulong)simd_ballot(valid && in_local && hist_slot == 13u);
        if (m13 != 0ul) {
            uint first = uint(ctz(m13));
            if (lane == first) {
                atomic_fetch_add_explicit(&local_hist[13], uint(popcount(m13)), memory_order_relaxed);
            }
        }
        if ((ulong)simd_ballot(valid && in_local && hist_slot != 13u) != 0ul) {
            for (uint s = 0u; s < 27u; s++) {
                if (s == 13u) continue;
                ulong m = (ulong)simd_ballot(valid && in_local && hist_slot == s);
                if (m != 0ul) {
                    uint first = uint(ctz(m));
                    if (lane == first) {
                        atomic_fetch_add_explicit(&local_hist[s], uint(popcount(m)), memory_order_relaxed);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 27u) {
        uint c = atomic_load_explicit(&local_hist[lid], memory_order_relaxed);
        if (c > 0u) {
            int dx = int(lid / 9u) - 1;
            int dy = int((lid / 3u) % 3u) - 1;
            int dz = int(lid % 3u) - 1;
            int3 nb = b + int3(dx, dy, dz);
            if (nb.x >= 0 && nb.x < B6_X && nb.y >= 0 && nb.y < B6_Y && nb.z >= 0 && nb.z < B6_Z) {
                uint nbin = uint((nb.x * B6_Y + nb.y) * B6_Z + nb.z);
                atomic_fetch_add_explicit(&b6_counts[nbin], c, memory_order_relaxed);
            }
        }
    }
}
