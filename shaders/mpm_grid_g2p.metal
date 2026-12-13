// =========================================================================
// mpm_grid_g2p.metal — Grid Update (Waves, Hull SDF, Prop Wash) & G2P
// =========================================================================
//
// Buffer bindings:
//
// update_grid (indirect dispatch: curr_indirect, threadgroup: 8x8x4 = 256):
//   buffer(0): device int4*        cells         [GRID_X * GRID_Y * GRID_Z]
//   buffer(1): device const uint*  active_blocks [TOTAL_BLOCKS]
//   buffer(2): constant SimParams& params
//   buffer(3): constant BoatState& boat
//
// g2p_sub0 / g2p_sub1 (indirect dispatch: b6_indirect, threadgroup: 128):
//   buffer(0): device float4*       pos_buf
//   buffer(1): device half4*        vel_buf
//   buffer(2): device half4*        c03_buf
//   buffer(3): device half4*        c47_buf
//   buffer(4): device const uint2*  bin_ranges   [NUM_B6] ({start, end})
//   buffer(5): device const uint*   active_b6    [NUM_B6]
//   buffer(6): device const int4*   cells        [GRID_X * GRID_Y * GRID_Z]
//   buffer(7): constant SimParams&  params
//   buffer(8): constant BoatState&  boat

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

inline float3 benchy_bound_center_world(BoatState boat) {
    float L = boat.pos_scale.w;
    return boat.pos_scale.xyz + quat_rotate(boat.quat, (float3(0.0f, 0.14f, -0.06f) - BENCHY_CG_OFFSET_NORM) * L);
}

// -------------------------------------------------------------------------
// Update Grid: gravity, river inflow, oscillating wave-maker paddle,
// flume walls, workgroup-culled 3DBenchy hull SDF, and spinning prop wash
// -------------------------------------------------------------------------
kernel void update_grid(
    device int4* cells             [[buffer(0)]],
    device const uint* active_blks [[buffer(1)]],
    constant SimParams& params     [[buffer(2)]],
    constant BoatState& boat       [[buffer(3)]],
    uint wg_id                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]]
) {
    uint b = active_blks[wg_id];
    if (b >= TOTAL_BLOCKS) return;

    int bz  = int(b % BLOCKS_Z);
    int tmp = int(b / BLOCKS_Z);
    int by  = tmp % BLOCKS_Y;
    int bx  = tmp / BLOCKS_Y;

    float ts     = params.time_scale;
    float sim_dt = 0.20f * ts;

    // Wave-maker paddle state (workgroup-uniform)
    float paddle_z  = wave_paddle_z(params);
    float base_vz   = -0.22f * params.wave_amp * 4.5f * params.wave_freq * cos(params.sim_time * params.wave_freq);
    float rogue_vz  = -2.20f * params.rogue_wave * sin(params.rogue_wave * 3.14159265f);
    float paddle_vz = clamp(base_vz, -2.4f, 1.8f) + rogue_vz;
    bool waves_on   = (params.wave_amp > 0.01f) || (params.rogue_wave > 0.01f);

    // Workgroup-level bounding sphere culling for 3DBenchy hull SDF & prop wake
    float L = boat.pos_scale.w;
    bool boat_on = (params.boat_enabled > 0.5f) && (L > 1.0f);
    float3 blk_center = float3(float(bx * 8 + 4), float(by * 8 + 4), float(bz * 8 + 4));
    const float blk_r = 6.95f;

    bool near_hull = false;
    bool near_prop = false;
    float3 prop_hub  = float3(0.0f);
    float3 z_b       = float3(0.0f, 0.0f, 1.0f);
    float3 jet_dir   = float3(0.0f, 0.0f, -1.0f);
    float R_p        = 0.0f;
    float wake_len   = 0.0f;
    float prop_dU    = boat.extra.x;
    float prop_sign  = (boat.vel_throttle.w >= 0.0f) ? 1.0f : -1.0f;

    if (boat_on) {
        float3 hull_center = benchy_bound_center_world(boat);
        near_hull = (length(blk_center - hull_center) < (0.95f * L + blk_r + 3.0f));

        if (prop_dU > 0.05f) {
            z_b      = quat_rotate(boat.quat, float3(0.0f, 0.0f, 1.0f));
            float3 x_b = quat_rotate(boat.quat, float3(1.0f, 0.0f, 0.0f));
            prop_hub = boat.pos_scale.xyz + quat_rotate(boat.quat, (BENCHY_PROP_HUB_NORM - BENCHY_CG_OFFSET_NORM) * L);
            R_p      = BENCHY_PROP_R_NORM * L;
            wake_len = 2.2f * (2.0f * R_p);
            float3 wake_center = prop_hub - z_b * (0.5f * wake_len);
            float wake_bound_r = sqrt((0.5f * wake_len) * (0.5f * wake_len) + (1.45f * R_p) * (1.45f * R_p));
            near_prop = (length(blk_center - wake_center) < (wake_bound_r + blk_r + 2.0f));

            // Deflect prop wash slightly by rudder angle
            float r_ang = clamp(boat.rudder_ctrl.x, -0.6f, 0.6f);
            jet_dir = normalize(-z_b - x_b * (0.35f * sin(r_ang)));
        }
    }

    int lz  = int(lid & 7u);
    int ly  = int((lid >> 3u) & 7u);
    int lx0 = int((lid >> 6u) & 3u);

    int gy = by * 8 + ly;
    int gz = bz * 8 + lz;
    float fy = float(gy) + 0.5f;
    float fz = float(gz) + 0.5f;

    float g_mag = 0.34f * sim_dt;
    float gx_grav = 0.0f;
    float gy_grav = (params.slope_cos > 0.01f) ? (-g_mag * params.slope_cos) : (-g_mag);
    float gz_grav = (params.slope_cos > 0.01f) ? (-g_mag * params.slope_sin) : 0.0f;

    for (int pass = 0; pass < 2; pass++) {
        int gx = bx * 8 + lx0 + pass * 4;
        uint cidx = cell_index(gx, gy, gz);
        int4 raw = cells[cidx];
        if (raw.w <= 0) continue;

        float3 v = float3(raw.xyz) / float(raw.w);

        // 1. Gravity (+ optional riverbed tilt)
        v += float3(gx_grav, gy_grav, gz_grav);

        // 2. Upstream inflow river current regulation (z > FLUME_MAX_Z - 26)
        if (fz > FLUME_MAX_Z - 26.0f && params.flow_speed > 0.0f) {
            float inflow_w = smoothstep01((fz - (FLUME_MAX_Z - 26.0f)) / 18.0f);
            float k_flow = clamp(0.14f * inflow_w * ts, 0.0f, 0.35f);
            v.z = mix(v.z, -params.flow_speed, k_flow);
            v.x *= (1.0f - clamp(0.06f * inflow_w * ts, 0.0f, 0.20f));
        }

        // 3. Oscillating wave-maker paddle & rogue wave impulse
        if (waves_on) {
            float dist = paddle_z - fz;
            if (fz >= paddle_z - 1.5f) {
                float target_vz = min(paddle_vz, -params.flow_speed);
                if (v.z > target_vz) v.z = target_vz;
                if (fz >= paddle_z) {
                    v.z = min(v.z, paddle_vz - 0.6f * (fz - paddle_z));
                }
            }
            if (dist > -2.0f && dist < 18.0f) {
                float w_z = exp(-max(dist, 0.0f) * 0.16f);
                float depth_frac = smoothstep01((fy - FLUME_FLOOR_Y) / max(FLUME_WATER_Y - FLUME_FLOOR_Y, 1.0f));
                v.z += paddle_vz * w_z * (0.45f + 0.55f * depth_frac) * 0.24f * ts;
                float fwd = max(0.0f, -paddle_vz);
                float lift = (fwd * 0.34f + params.rogue_wave * 0.52f) * w_z * depth_frac;
                v.y += lift * 0.18f * ts;
            }
        }

        float3 cell_pos = float3(float(gx) + 0.5f, fy, fz);

        // 4. Workgroup-culled exact 3DBenchy hull SDF coupling
        if (near_hull) {
            float sd = benchy_sdf_world(cell_pos, boat);
            const float margin = 0.65f;
            if (sd < margin) {
                float3 n = benchy_normal_world(cell_pos, boat);
                float3 v_boat = benchy_point_velocity(cell_pos, boat);
                float3 v_rel = v - v_boat;
                float vn = dot(v_rel, n);
                float pen = margin - sd;
                if (vn < 0.0f) {
                    v_rel -= vn * n;
                }
                v_rel += n * (min(pen, 1.5f) * 0.35f * ts);
                float3 v_tan = v_rel - dot(v_rel, n) * n;
                float drag = clamp(0.08f * ts * smoothstep01(pen / margin), 0.0f, 0.25f);
                v_rel -= v_tan * drag;
                v = v_boat + v_rel;
            }
        }

        // 5. Spinning propeller helical wash jet
        if (near_prop) {
            float3 rel = cell_pos - prop_hub;
            float s = dot(rel, -z_b);
            if (s >= 0.0f && s <= wake_len) {
                float3 r_vec = rel + s * z_b;
                float r_perp = length(r_vec);
                float r_max  = R_p * 1.45f;
                if (r_perp < r_max) {
                    float w_s = (1.0f - smoothstep01(s / wake_len)) * smoothstep01((s + 0.6f) / 1.8f);
                    float w_r = 1.0f - smoothstep01(r_perp / r_max);
                    float swirl_prof = sin(clamp(r_perp / r_max, 0.0f, 1.0f) * 3.14159265f);
                    float3 e_theta = (r_perp > 1e-3f) ? normalize(cross(z_b, r_vec)) * prop_sign : float3(0.0f);
                    float3 v_jet = jet_dir * (prop_dU + params.flow_speed) + e_theta * (0.40f * prop_dU * swirl_prof);
                    float alpha = clamp(0.26f * ts * w_s * (0.35f + 0.65f * w_r), 0.0f, 0.45f);
                    v = mix(v, v_jet, alpha);
                }
            }
        }

        // 6. Flume containment (downstream z <= FLUME_MIN_Z remains open)
        if (float(gy) <= FLUME_FLOOR_Y && v.y < 0.0f) v.y = 0.0f;
        if (gy >= GRID_Y - 4 && v.y > 0.0f) v.y = 0.0f;
        if (float(gx) <= FLUME_MIN_X && v.x < 0.0f) v.x = 0.0f;
        if (float(gx) >= FLUME_MAX_X && v.x > 0.0f) v.x = 0.0f;
        if (float(gz) >= FLUME_MAX_Z - 1.5f && v.z > 0.0f) v.z = 0.0f;
        if (gz <= 2 && v.z < 0.0f) v.z = 0.0f;

        float spd = length(v);
        if (spd > 4.5f) {
            v *= (4.5f / spd);
        }

        cells[cidx] = int4(int3(round(v * FP_MULT)), raw.w);
    }
}

// -------------------------------------------------------------------------
// Shared G2P implementation (SoA s_vx/s_vy/s_vz[600] = 7.2 KB, zero spills)
// -------------------------------------------------------------------------
inline void g2p_bin_body(
    device float4* pos_buf,
    device half4* vel_buf,
    device half4* c03_buf,
    device half4* c47_buf,
    device const uint2* bin_ranges,
    device const uint* active_b6,
    device const int4* cells,
    constant SimParams& params,
    constant BoatState& boat,
    threadgroup float* s_vx,
    threadgroup float* s_vy,
    threadgroup float* s_vz,
    uint wg_id,
    uint lid,
    bool allow_out_of_tile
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

        float3 gv = float3(0.0f);
        if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
            int4 c = cells[cell_index(g.x, g.y, g.z)];
            if (c.w > 0) {
                gv = float3(c.xyz) * INV_FP_MULT;
            }
        }
        uint t = uint((lx * 8 + ly) * 9 + lz);
        s_vx[t] = gv.x;
        s_vy[t] = gv.y;
        s_vz[t] = gv.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float L = boat.pos_scale.w;
    bool near_hull = false;
    if (params.boat_enabled > 0.5f && L > 1.0f) {
        float3 bin_center  = float3(b * 6 + int3(3));
        float3 hull_center = benchy_bound_center_world(boat);
        float pad = allow_out_of_tile ? 9.0f : 7.0f;
        near_hull = (length(bin_center - hull_center) < (0.95f * L + pad));
    }

    float sim_dt = 0.20f * params.time_scale;

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        int3 cidx  = int3(floor(pos));
        float3 d   = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = (base_l.x >= 0 && base_l.x <= 5 &&
                       base_l.y >= 0 && base_l.y <= 5 &&
                       base_l.z >= 0 && base_l.z <= 5);

        float3 vel = float3(0.0f);
        float3 B0  = float3(0.0f);
        float3 B1  = float3(0.0f);
        float3 B2  = float3(0.0f);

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
                        float weight = wxy * w[gz].z;
                        uint t = uint(xy_off + gz);
                        float3 gv = float3(s_vx[t], s_vy[t], s_vz[t]);
                        float3 wv = weight * gv;
                        float3 cd = float3(dx, dy, dz);
                        vel += wv;
                        B0  += wv.x * cd;
                        B1  += wv.y * cd;
                        B2  += wv.z * cd;
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int lx = base_l.x + gx;
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float dx = float(gx - 1) - d.x;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ly = base_l.y + gy;
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float dy = float(gy - 1) - d.y;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int lz = base_l.z + gz;
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        float dz = float(gz - 1) - d.z;
                        float weight = wxy * w[gz].z;
                        float3 gv = float3(0.0f);
                        if (lx >= 0 && lx < 8 && ly >= 0 && ly < 8 && lz >= 0 && lz < 8) {
                            uint t = uint((lx * 8 + ly) * 9 + lz);
                            gv = float3(s_vx[t], s_vy[t], s_vz[t]);
                        } else {
                            int4 c = cells[cell_index(rx, ry, rz)];
                            if (c.w > 0) {
                                gv = float3(c.xyz) * INV_FP_MULT;
                            }
                        }
                        float3 wv = weight * gv;
                        float3 cd = float3(dx, dy, dz);
                        vel += wv;
                        B0  += wv.x * cd;
                        B1  += wv.y * cd;
                        B2  += wv.z * cd;
                    }
                }
            }
        }

        // Cap speed <= 4.2
        float spd = length(vel);
        if (spd > 4.2f) {
            vel *= (4.2f / spd);
            spd = 4.2f;
        }

        // Advect
        pos += vel * sim_dt;

        // Workgroup-culled exact 3DBenchy hull SDF push-out
        if (near_hull) {
            float sd = benchy_sdf_world(pos, boat);
            if (sd < 0.45f) {
                float3 n = benchy_normal_world(pos, boat);
                float push = min(0.45f - sd, 0.90f);
                pos += n * push;
                float3 v_boat = benchy_point_velocity(pos, boat);
                float vn = dot(vel - v_boat, n);
                if (vn < 0.0f) {
                    vel -= vn * n;
                }
                spd = length(vel);
                if (spd > 4.2f) {
                    vel *= (4.2f / spd);
                    spd = 4.2f;
                }
            }
        }

        // Enforce flume floor, side walls, upstream backstop (downstream remains open)
        if (pos.x < FLUME_MIN_X + 0.5f) {
            pos.x = FLUME_MIN_X + 0.5f;
            if (vel.x < 0.0f) vel.x = 0.0f;
        } else if (pos.x > FLUME_MAX_X - 0.5f) {
            pos.x = FLUME_MAX_X - 0.5f;
            if (vel.x > 0.0f) vel.x = 0.0f;
        }
        if (pos.y < FLUME_FLOOR_Y + 0.5f) {
            pos.y = FLUME_FLOOR_Y + 0.5f;
            if (vel.y < 0.0f) vel.y = 0.0f;
        } else if (pos.y > float(GRID_Y) - 3.5f) {
            pos.y = float(GRID_Y) - 3.5f;
            if (vel.y > 0.0f) vel.y = 0.0f;
        }
        if (pos.z > FLUME_MAX_Z - 2.0f) {
            pos.z = FLUME_MAX_Z - 2.0f;
            if (vel.z > 0.0f) vel.z = 0.0f;
        } else if (pos.z < 2.5f) {
            pos.z = 2.5f;
            if (vel.z < 0.0f) vel.z = 0.0f;
        }

        float3 C0 = clamp(4.0f * B0, float3(-16.0f), float3(16.0f));
        float3 C1 = clamp(4.0f * B1, float3(-16.0f), float3(16.0f));
        float3 C2 = clamp(4.0f * B2, float3(-16.0f), float3(16.0f));

        pos_buf[p] = float4(pos, length(vel));
        vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), half(C2.z));
        c03_buf[p] = half4(half(C0.x),  half(C0.y),  half(C0.z),  half(C1.x));
        c47_buf[p] = half4(half(C1.y),  half(C1.z),  half(C2.x),  half(C2.y));
    }
}

kernel void g2p_sub0(
    device float4* pos_buf         [[buffer(0)]],
    device half4* vel_buf          [[buffer(1)]],
    device half4* c03_buf          [[buffer(2)]],
    device half4* c47_buf          [[buffer(3)]],
    device const uint2* bin_ranges [[buffer(4)]],
    device const uint* active_b6   [[buffer(5)]],
    device const int4* cells       [[buffer(6)]],
    constant SimParams& params     [[buffer(7)]],
    constant BoatState& boat       [[buffer(8)]],
    uint wg_id                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float s_vx[600];
    threadgroup float s_vy[600];
    threadgroup float s_vz[600];
    g2p_bin_body(pos_buf, vel_buf, c03_buf, c47_buf, bin_ranges, active_b6, cells,
                 params, boat, s_vx, s_vy, s_vz, wg_id, lid, false);
}

kernel void g2p_sub1(
    device float4* pos_buf         [[buffer(0)]],
    device half4* vel_buf          [[buffer(1)]],
    device half4* c03_buf          [[buffer(2)]],
    device half4* c47_buf          [[buffer(3)]],
    device const uint2* bin_ranges [[buffer(4)]],
    device const uint* active_b6   [[buffer(5)]],
    device const int4* cells       [[buffer(6)]],
    constant SimParams& params     [[buffer(7)]],
    constant BoatState& boat       [[buffer(8)]],
    uint wg_id                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float s_vx[600];
    threadgroup float s_vy[600];
    threadgroup float s_vz[600];
    g2p_bin_body(pos_buf, vel_buf, c03_buf, c47_buf, bin_ranges, active_b6, cells,
                 params, boat, s_vx, s_vy, s_vz, wg_id, lid, true);
}
