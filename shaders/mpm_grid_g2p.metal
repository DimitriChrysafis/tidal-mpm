// =========================================================================
// mpm_grid_g2p.metal — Large Pool Grid Update + Exact 3D-SDF Stanford Bunny Coupling & G2P
// =========================================================================
//
// update_grid (indirect dispatch: curr_indirect, threadgroup: 8x8x4 = 256):
//   buffer(0): device int4*                     cells
//   buffer(1): device const uint*               active_blocks
//   buffer(2): constant SimParams&              params
//   buffer(3): constant BunnyState&             bunny
//   texture(0): texture3d<float, access::sample> bunny_sdf_tex
//
// g2p_sub0 / g2p_sub1 (indirect dispatch: b6_indirect, threadgroup: 128):
//   buffer(0): device float4*                   pos_buf
//   buffer(1): device half4*                    vel_buf
//   buffer(2): device half4*                    c03_buf
//   buffer(3): device half4*                    c47_buf
//   buffer(4): device const uint2*              bin_ranges
//   buffer(5): device const uint*               active_b6
//   buffer(6): device const int4*               cells
//   buffer(7): constant SimParams&              params
//   buffer(8): constant BunnyState&             bunny
//   texture(0): texture3d<float, access::sample> bunny_sdf_tex

#include "common.metal"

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

// -------------------------------------------------------------------------
// Update Grid: gravity, exact 3D-SDF Stanford Bunny impact/displacement, solid pool walls
// -------------------------------------------------------------------------
kernel void update_grid(
    device int4* cells                           [[buffer(0)]],
    device const uint* active_blks               [[buffer(1)]],
    constant SimParams& params                   [[buffer(2)]],
    constant BunnyState& bunny                   [[buffer(3)]],
    texture3d<float, access::sample> sdf_tex     [[texture(0)]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]]
) {
    uint b = active_blks[wg_id];
    if (b >= TOTAL_BLOCKS) return;

    int bz  = int(b % BLOCKS_Z);
    int tmp = int(b / BLOCKS_Z);
    int by  = tmp % BLOCKS_Y;
    int bx  = tmp / BLOCKS_Y;

    float ts     = params.time_scale;
    float sim_dt = 0.20f * ts;

    // Workgroup bounding-sphere cull for Stanford Bunny 3D SDF (95%+ blocks skip bunny!)
    float S = bunny.pos_scale.w;
    float3 blk_center = float3(float(bx * 8 + 4), float(by * 8 + 4), float(bz * 8 + 4));
    bool near_bunny = (params.bunny_enabled > 0.5f) && (S > 1.0f) &&
                      (length(blk_center - bunny.pos_scale.xyz) < (0.72f * S + 8.5f));

    int lz  = int(lid & 7u);
    int ly  = int((lid >> 3u) & 7u);
    int lx0 = int((lid >> 6u) & 3u);

    int gy = by * 8 + ly;
    int gz = bz * 8 + lz;
    float fy = float(gy) + 0.5f;
    float fz = float(gz) + 0.5f;

    float g_step = -0.34f * params.gravity_scale * sim_dt;
    bool has_pillars = (params.demo_id == DEMO_FOUNTAIN_PILLARS);
    bool is_spheres  = (params.demo_id == DEMO_SPHERE_COLLISION);
    float wall_min_x = is_spheres ? 10.0f : POOL_MIN_X;
    float wall_max_x = is_spheres ? 182.0f : POOL_MAX_X;
    float wall_min_z = is_spheres ? 10.0f : POOL_MIN_Z;
    float wall_max_z = is_spheres ? 182.0f : POOL_MAX_Z;

    for (int pass = 0; pass < 2; pass++) {
        int gx = bx * 8 + lx0 + pass * 4;
        uint cidx = cell_index(gx, gy, gz);
        int4 raw = cells[cidx];
        if (raw.w <= 0) continue;

        float fx = float(gx) + 0.5f;
        float3 p = float3(fx, fy, fz);
        float3 v = float3(raw.xyz) / float(raw.w);
        v.y += g_step;

        if (has_pillars) {
            // Central upward fountain geyser jet + gentle circular vortex swirl around columns
            float dx_c = fx - POOL_CENTER_X;
            float dz_c = fz - POOL_CENTER_Z;
            float r2_c = dx_c * dx_c + dz_c * dz_c;
            if (r2_c < 144.0f && fy >= 13.5f && fy <= 36.0f) {
                float r_c = sqrt(r2_c);
                float radial_w = smoothstep01(1.0f - r_c / 12.0f);
                float vert_w   = smoothstep01(1.0f - fabs(fy - 22.0f) / 14.0f);
                float target_vy = 3.75f + 1.45f * params.jet_pulse + 0.35f * sin(params.sim_time * 3.8f);
                float blend = clamp(radial_w * vert_w * 0.42f * ts, 0.0f, 0.65f);
                v.y = mix(v.y, target_vy, blend);
                // Slight outward umbrella flare near top of nozzle column
                if (r_c > 0.5f && fy > 26.0f) {
                    float flare = (fy - 26.0f) * 0.035f * radial_w * ts;
                    v.x += (dx_c / r_c) * flare;
                    v.z += (dz_c / r_c) * flare;
                }
            } else if (r2_c > 289.0f && fy < 34.0f) {
                // Gentle swirling vortex circulation around the 4 travertine columns
                float r_c = sqrt(r2_c);
                float swirl = 0.042f * smoothstep01((r_c - 17.0f) / 30.0f) * ts;
                v.x += (-dz_c / r_c) * swirl;
                v.z += ( dx_c / r_c) * swirl;
            }

            // Solid travertine columns & central bronze plinth boundary
            float sd_p = pillars_sdf(p);
            if (sd_p < 0.85f) {
                float3 np = pillars_normal(p);
                float vn = dot(v, np);
                if (vn < 0.0f) v -= vn * np;
                if (sd_p < 0.25f) v += np * ((0.25f - sd_p) * 0.45f * ts);
            }
        }

        if (near_bunny) {
            float sd = bunny_sdf_world(p, bunny, sdf_tex);
            if (sd < 1.15f) {
                float3 n = bunny_normal_world(p, bunny, sdf_tex);
                float3 vb = clamp(bunny_point_velocity(p, bunny), float3(-5.2f), float3(5.2f));
                float3 v_rel = v - vb;
                float vn = dot(v_rel, n);
                if (sd < 0.65f) {
                    if (vn < 0.0f) {
                        v_rel -= vn * n;
                    }
                    // Strong outward crown-splash displacement when falling bunny slams into the pool!
                    float pen = clamp(0.65f - sd, 0.0f, 1.2f);
                    float impact_boost = 0.35f + 0.30f * clamp(length(vb), 0.0f, 4.0f);
                    v_rel += n * (pen * impact_boost * ts);
                    v_rel *= (1.0f - 0.05f * ts);
                    v = v_rel + vb;
                } else {
                    float w_bl = (1.15f - sd) * (0.10f * ts);
                    v = mix(v, vb, w_bl);
                }
            }
        }

        // Solid 4-walled architectural pool boundaries (clean wave reflections off all 4 walls!)
        if (fy <= POOL_FLOOR_Y + 0.5f && v.y < 0.0f) v.y = 0.0f;
        if (fy >= float(GRID_Y - 3) && v.y > 0.0f)   v.y = 0.0f;
        if (fx <= wall_min_x + 0.5f && v.x < 0.0f)   v.x = 0.0f;
        if (fx >= wall_max_x - 0.5f && v.x > 0.0f)   v.x = 0.0f;
        if (fz <= wall_min_z + 0.5f && v.z < 0.0f)   v.z = 0.0f;
        if (fz >= wall_max_z - 0.5f && v.z > 0.0f)   v.z = 0.0f;

        float vlen = length(v);
        if (vlen > 5.4f) v *= (5.4f / vlen);

        cells[cidx] = int4(int3(round(v * FP_MULT)), raw.w);
    }
}

// -------------------------------------------------------------------------
// G2P: SoA 600-element padded threadgroup tile + exact Stanford Bunny particle push-out
// -------------------------------------------------------------------------
inline void g2p_impl(
    device float4* pos_buf,
    device half4* vel_buf,
    device half4* c03_buf,
    device half4* c47_buf,
    device const uint2* bin_ranges,
    device const uint* active_b6,
    device const int4* cells,
    constant SimParams& params,
    constant BunnyState& bunny,
    texture3d<float, access::sample> sdf_tex,
    threadgroup float* s_vx,
    threadgroup float* s_vy,
    threadgroup float* s_vz,
    uint wg_id,
    uint lid,
    bool in_tile_only
) {
    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(1);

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

    float ts     = params.time_scale;
    float sim_dt = 0.20f * ts;
    float S      = bunny.pos_scale.w;
    float3 bin_center = float3(b * 6 + int3(3));
    bool near_bunny = (params.bunny_enabled > 0.5f) && (S > 1.0f) &&
                      (length(bin_center - bunny.pos_scale.xyz) < (0.72f * S + 9.0f));
    bool has_pillars = (params.demo_id == DEMO_FOUNTAIN_PILLARS);
    bool is_spheres  = (params.demo_id == DEMO_SPHERE_COLLISION);
    float wall_min_x = is_spheres ? 10.0f : POOL_MIN_X;
    float wall_max_x = is_spheres ? 182.0f : POOL_MAX_X;
    float wall_min_z = is_spheres ? 10.0f : POOL_MIN_Z;
    float wall_max_z = is_spheres ? 182.0f : POOL_MAX_Z;

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        int3 cidx  = int3(floor(pos));
        float3 d   = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = in_tile_only ||
                      (base_l.x >= 0 && base_l.x <= 5 &&
                       base_l.y >= 0 && base_l.y <= 5 &&
                       base_l.z >= 0 && base_l.z <= 5);

        float3 vel = float3(0.0f);
        float3 b0  = float3(0.0f);
        float3 b1  = float3(0.0f);
        float3 b2  = float3(0.0f);

        if (all_in) {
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

        float3 c0 = clamp(4.0f * b0, float3(-20.0f), float3(20.0f));
        float3 c1 = clamp(4.0f * b1, float3(-20.0f), float3(20.0f));
        float3 c2 = clamp(4.0f * b2, float3(-20.0f), float3(20.0f));

        float vlen = length(vel);
        if (vlen > 5.4f) vel *= (5.4f / vlen);

        pos += vel * sim_dt;

        // Exact 3D-SDF Stanford Bunny particle push-out & splash deflection
        if (near_bunny) {
            float sd = bunny_sdf_world(pos, bunny, sdf_tex);
            if (sd < 0.45f) {
                float3 n = bunny_normal_world(pos, bunny, sdf_tex);
                float push = min(0.45f - sd, 1.15f);
                pos += n * push;
                float3 vb = clamp(bunny_point_velocity(pos, bunny), float3(-5.2f), float3(5.2f));
                float3 v_rel = vel - vb;
                float vn = dot(v_rel, n);
                if (vn < 0.0f) {
                    vel = (v_rel - 1.12f * vn * n) * (1.0f - 0.03f * ts) + vb;
                }
            }
        }

        // Architectural pillar push-out for Demo 3
        if (has_pillars) {
            float sd_p = pillars_sdf(pos);
            if (sd_p < 0.35f) {
                float3 np = pillars_normal(pos);
                pos += np * min(0.35f - sd_p, 1.0f);
                float vn = dot(vel, np);
                if (vn < 0.0f) vel -= 1.08f * vn * np;
            }
        }

        // Solid 4-walled architectural pool containment
        if (pos.x < wall_min_x + 0.35f) {
            pos.x = wall_min_x + 0.35f;
            if (vel.x < 0.0f) vel.x *= -0.15f;
        } else if (pos.x > wall_max_x - 0.35f) {
            pos.x = wall_max_x - 0.35f;
            if (vel.x > 0.0f) vel.x *= -0.15f;
        }
        if (pos.z < wall_min_z + 0.35f) {
            pos.z = wall_min_z + 0.35f;
            if (vel.z < 0.0f) vel.z *= -0.15f;
        } else if (pos.z > wall_max_z - 0.35f) {
            pos.z = wall_max_z - 0.35f;
            if (vel.z > 0.0f) vel.z *= -0.15f;
        }
        if (pos.y < POOL_FLOOR_Y + 0.35f) {
            pos.y = POOL_FLOOR_Y + 0.35f;
            if (vel.y < 0.0f) vel.y *= -0.12f;
        } else if (pos.y > float(GRID_Y - 3)) {
            pos.y = float(GRID_Y - 3);
            if (vel.y > 0.0f) vel.y = 0.0f;
        }

        float spd_out = length(vel);
        if (spd_out > 5.4f) {
            vel *= (5.4f / spd_out);
            spd_out = 5.4f;
        }

        pos_buf[p] = float4(pos, spd_out);
        vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), half(c2.z));
        c03_buf[p] = half4(half(c0.x),  half(c1.x),  half(c2.x),  half(c0.y));
        c47_buf[p] = half4(half(c1.y),  half(c2.y),  half(c0.z),  half(c1.z));
    }
}

kernel void g2p_sub0(
    device float4* pos_buf                       [[buffer(0)]],
    device half4* vel_buf                        [[buffer(1)]],
    device half4* c03_buf                        [[buffer(2)]],
    device half4* c47_buf                        [[buffer(3)]],
    device const uint2* bin_ranges               [[buffer(4)]],
    device const uint* active_b6                 [[buffer(5)]],
    device const int4* cells                     [[buffer(6)]],
    constant SimParams& params                   [[buffer(7)]],
    constant BunnyState& bunny                   [[buffer(8)]],
    texture3d<float, access::sample> sdf_tex     [[texture(0)]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]]
) {
    threadgroup float s_vx[600];
    threadgroup float s_vy[600];
    threadgroup float s_vz[600];
    g2p_impl(pos_buf, vel_buf, c03_buf, c47_buf, bin_ranges, active_b6, cells, params, bunny, sdf_tex, s_vx, s_vy, s_vz, wg_id, lid, true);
}

kernel void g2p_sub1(
    device float4* pos_buf                       [[buffer(0)]],
    device half4* vel_buf                        [[buffer(1)]],
    device half4* c03_buf                        [[buffer(2)]],
    device half4* c47_buf                        [[buffer(3)]],
    device const uint2* bin_ranges               [[buffer(4)]],
    device const uint* active_b6                 [[buffer(5)]],
    device const int4* cells                     [[buffer(6)]],
    constant SimParams& params                   [[buffer(7)]],
    constant BunnyState& bunny                   [[buffer(8)]],
    texture3d<float, access::sample> sdf_tex     [[texture(0)]],
    uint wg_id                                   [[threadgroup_position_in_grid]],
    uint lid                                     [[thread_index_in_threadgroup]]
) {
    threadgroup float s_vx[600];
    threadgroup float s_vy[600];
    threadgroup float s_vz[600];
    g2p_impl(pos_buf, vel_buf, c03_buf, c47_buf, bin_ranges, active_b6, cells, params, bunny, sdf_tex, s_vx, s_vy, s_vz, wg_id, lid, false);
}
