// =========================================================================
// boat_fsi.metal — 6-DOF 3DBenchy Rigid-Body Fluid-Structure Interaction
// =========================================================================
//
// Buffer bindings:
//
// update_boat (dispatch: 1 threadgroup x 32 threads = 1 SIMD-group):
//   buffer(0): device BoatState*   boat_buf  [1] (read-write)
//   buffer(1): device const int4*  cells     [GRID_X * GRID_Y * GRID_Z]
//   buffer(2): constant SimParams& params

#include "common.metal"

constant int BULK_WATER_MASS_FP = 7000000; // bulk water surface threshold (ignores thin spray droplets)

inline uint cell_index(int x, int y, int z) {
    return uint(((x * GRID_Y) + y) * GRID_Z + z);
}

struct HullProbe {
    float3 p_norm;      // normalized boat coords (origin O_B)
    float3 n_out_norm;  // approximate outward normal for skin sampling offset
    float  weight;      // normalized buoyancy/drag area weight (sum over 28 probes == 1)
    bool   active;
};

constant float PROBE_STATION_Z[8] = { -0.45f, -0.34f, -0.22f, -0.09f, 0.04f, 0.17f, 0.30f, 0.41f };
constant float PROBE_STATION_W[8] = {  0.90f,  1.10f,  1.20f,  1.22f, 1.18f, 1.06f, 0.88f, 0.66f };

// 28 probes: 8 stations x 3 (port, starboard, keel) + 2 bow flare + 2 transom
inline HullProbe make_hull_probe(uint lane) {
    HullProbe hp;
    hp.p_norm     = float3(0.0f);
    hp.n_out_norm = float3(0.0f, -1.0f, 0.0f);
    hp.weight     = 0.0f;
    hp.active     = (lane < 28u);
    if (!hp.active) return hp;

    // Total raw weight across 28 probes:
    // 8 stations * (0.34 keel + 0.33 port + 0.33 stbd) * PROBE_STATION_W = 8.20
    // + 2 bow flare * 0.28 + 2 transom * 0.26 = 8.20 + 0.56 + 0.52 = 9.28
    const float inv_total_w = 1.0f / 9.28f;

    if (lane < 24u) {
        uint st_idx = lane / 3u;
        uint kind   = lane % 3u; // 0 = keel, 1 = port, 2 = starboard
        float z     = PROBE_STATION_Z[st_idx];
        float sw    = PROBE_STATION_W[st_idx];
        float3 st   = benchy_station(z); // (b, yk, ys)
        float b     = st.x;
        float yk    = st.y;
        float ys    = st.z;

        if (kind == 0u) {
            hp.p_norm     = float3(0.0f, yk + 0.018f, z);
            hp.n_out_norm = float3(((st_idx & 1u) == 0u) ? 1.0f : -1.0f, 0.0f, 0.0f);
            hp.weight     = 0.34f * sw * inv_total_w;
        } else {
            float sx      = (kind == 1u) ? -1.0f : 1.0f;
            hp.p_norm     = float3(sx * 0.96f * b, mix(yk, ys, 0.44f), z);
            hp.n_out_norm = normalize(float3(sx * 0.96f, -0.28f, 0.0f));
            hp.weight     = 0.33f * sw * inv_total_w;
        }
    } else if (lane < 26u) {
        // 2 bow flare probes
        float sx  = (lane == 24u) ? -1.0f : 1.0f;
        float z   = 0.44f;
        float3 st = benchy_station(z);
        hp.p_norm     = float3(sx * 0.90f * st.x, mix(st.y, st.z, 0.60f), z);
        hp.n_out_norm = normalize(float3(sx * 0.65f, -0.15f, 0.75f));
        hp.weight     = 0.28f * inv_total_w;
    } else {
        // 2 transom probes
        float sx  = (lane == 26u) ? -1.0f : 1.0f;
        float z   = -0.49f;
        float3 st = benchy_station(z);
        hp.p_norm     = float3(sx * 0.85f * st.x, mix(st.y, st.z, 0.45f), z);
        hp.n_out_norm = normalize(float3(sx * 0.45f, -0.20f, -0.87f));
        hp.weight     = 0.26f * inv_total_w;
    }

    return hp;
}

struct WaterSample {
    float  surf_y;
    float3 vel;
    bool   found;
};

// Top-down bulk water surface scan outside the displaced hull cavity (never stops on interior air pocket!)
inline WaterSample sample_water_column(float3 p_sample, device const int4* cells) {
    WaterSample ws;
    ws.surf_y = FLUME_FLOOR_Y;
    ws.vel    = float3(0.0f);
    ws.found  = false;

    int ix = clamp(int(floor(p_sample.x)), 2, GRID_X - 3);
    int iz = clamp(int(floor(p_sample.z)), 2, GRID_Z - 3);
    int y_lo = int(FLUME_FLOOR_Y) + 1;
    int y_hi = min(GRID_Y - 3, int(FLUME_WATER_Y) + 26);

    int wet_run = 0;
    float3 v_acc  = float3(0.0f);
    float  v_wsum = 0.0f;

    for (int y = y_hi; y >= y_lo; y--) {
        int4 c0 = cells[cell_index(ix,     y, iz    )];
        int4 c1 = cells[cell_index(ix - 1, y, iz    )];
        int4 c2 = cells[cell_index(ix + 1, y, iz    )];
        int4 c3 = cells[cell_index(ix,     y, iz - 1)];
        int4 c4 = cells[cell_index(ix,     y, iz + 1)];

        float w_avg = 0.40f * float(c0.w) +
                      0.15f * (float(c1.w) + float(c2.w) + float(c3.w) + float(c4.w));

        if (w_avg > float(BULK_WATER_MASS_FP)) {
            wet_run++;
            // Require 2 contiguous vertical bulk cells so stray airborne splash drops never fake surface height
            if (!ws.found && wet_run >= 2) {
                ws.found = true;
                float sub_frac = clamp((w_avg - float(BULK_WATER_MASS_FP)) / 18000000.0f, 0.0f, 0.85f);
                ws.surf_y = float(y + 1) + 0.35f + sub_frac;
            }
            if (ws.found && (ws.surf_y - float(y)) <= 8.0f) {
                float3 v_lvl = float3(0.0f);
                float  m_lvl = 0.0f;
                if (c0.w > BULK_WATER_MASS_FP) { float m = 0.40f * float(c0.w); v_lvl += float3(c0.xyz) * (INV_FP_MULT * m); m_lvl += m; }
                if (c1.w > BULK_WATER_MASS_FP) { float m = 0.15f * float(c1.w); v_lvl += float3(c1.xyz) * (INV_FP_MULT * m); m_lvl += m; }
                if (c2.w > BULK_WATER_MASS_FP) { float m = 0.15f * float(c2.w); v_lvl += float3(c2.xyz) * (INV_FP_MULT * m); m_lvl += m; }
                if (c3.w > BULK_WATER_MASS_FP) { float m = 0.15f * float(c3.w); v_lvl += float3(c3.xyz) * (INV_FP_MULT * m); m_lvl += m; }
                if (c4.w > BULK_WATER_MASS_FP) { float m = 0.15f * float(c4.w); v_lvl += float3(c4.xyz) * (INV_FP_MULT * m); m_lvl += m; }
                if (m_lvl > 0.0f) {
                    v_acc  += (v_lvl / m_lvl);
                    v_wsum += 1.0f;
                }
            }
        } else if (!ws.found) {
            wet_run = 0;
        }
    }

    if (v_wsum > 0.0f) {
        ws.vel = v_acc / v_wsum;
    }
    return ws;
}

inline float wrap_pi(float a) {
    const float pi = 3.14159265f;
    const float two_pi = 6.28318530f;
    a = fmod(a + pi, two_pi);
    if (a < 0.0f) a += two_pi;
    return a - pi;
}

kernel void update_boat(
    device BoatState* boat_buf [[buffer(0)]],
    device const int4* cells   [[buffer(1)]],
    constant SimParams& params [[buffer(2)]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    BoatState boat = boat_buf[0];

    if (params.boat_enabled <= 0.5f) {
        if (lane == 0u) {
            boat.extra.x = 0.0f;
            boat_buf[0]  = boat;
        }
        return;
    }

    float L = (boat.pos_scale.w > 1.0f) ? boat.pos_scale.w : BENCHY_LENGTH;
    float3 pos   = boat.pos_scale.xyz;
    float4 q     = boat.quat;
    if (dot(q, q) < 0.5f || !isfinite(q.w)) {
        q = float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        q = normalize(q);
    }

    float3 vel        = boat.vel_throttle.xyz;
    float  omega_p    = boat.vel_throttle.w;
    float3 omega      = boat.omega_prop.xyz;
    float  prop_angle = boat.omega_prop.w;
    float  rudder_ang = boat.rudder_ctrl.x;
    float  z_int      = boat.rudder_ctrl.y;
    float  target_z   = (boat.rudder_ctrl.z > 20.0f) ? boat.rudder_ctrl.z : 132.0f;
    float  thrust     = boat.rudder_ctrl.w;
    float  prop_dU    = boat.extra.x;

    HullProbe probe = make_hull_probe(lane);
    float3 r_local  = (probe.p_norm - BENCHY_CG_OFFSET_NORM) * L;

    float dt_boat = clamp(0.32f * params.time_scale, 0.0f, 0.36f);
    float h       = 0.5f * dt_boat;

    float  last_sub_frac = boat.metrics.x;
    float3 last_v_water  = boat.probe_avg.xyz;
    float  last_surf_y   = boat.probe_avg.w;

    const float g_boat    = 0.34f;
    const float B_max     = 3.80f * g_boat;
    const float draft_ref = 0.16f * L;
    // Body inertia: X=pitch, Y=yaw, Z=roll
    const float3 I_body   = float3(150.0f, 185.0f, 68.0f);

    for (int sub = 0; sub < 2; sub++) {
        float3 x_b = quat_rotate(q, float3(1.0f, 0.0f, 0.0f));
        float3 y_b = quat_rotate(q, float3(0.0f, 1.0f, 0.0f));
        float3 z_b = quat_rotate(q, float3(0.0f, 0.0f, 1.0f));
        float3 omega_world = quat_rotate(q, omega);

        float3 f_probe   = float3(0.0f);
        float3 tau_probe = float3(0.0f);
        float  w_sub     = 0.0f;
        float  w_wet     = 0.0f;
        float3 w_vwater  = float3(0.0f);
        float  w_surfy   = 0.0f;

        if (probe.active) {
            float3 r_world  = quat_rotate(q, r_local);
            float3 p_world  = pos + r_world;
            float3 n_out    = quat_rotate(q, probe.n_out_norm);
            // Offset sample point well outside displaced hull cavity (keel samples at hull beam + 2.5!)
            float sample_off = (lane < 24u && (lane % 3u) == 0u) ? (0.30f * L) : 3.2f;
            float3 p_sample = p_world + n_out * sample_off;

            WaterSample ws = sample_water_column(p_sample, cells);
            float surf_y = ws.found ? ws.surf_y : FLUME_FLOOR_Y;
            float depth  = max(0.0f, surf_y - p_world.y);
            // Uncapped progressive reserve buoyancy: flared bow & topsides push strongly back to the surface
            float sub_lin = ws.found ? (depth / draft_ref) : 0.0f;
            float sub_i   = clamp(sub_lin + 0.55f * max(0.0f, sub_lin - 0.65f) * max(0.0f, sub_lin - 0.65f), 0.0f, 3.6f);
            float wet_i   = clamp(sub_lin, 0.0f, 1.0f);

            // Extra bow-flare reserve buoyancy so the bow rises cleanly over waves instead of nose-diving
            float bow_boost = (probe.p_norm.z > 0.20f) ? (1.0f + 1.35f * clamp((probe.p_norm.z - 0.20f) / 0.25f, 0.0f, 1.0f)) : 1.0f;
            float3 f_buoy = float3(0.0f, probe.weight * B_max * sub_i * bow_boost, 0.0f);

            // Anisotropic linear + quadratic hydrodynamic drag (stronger keel lateral drag)
            float3 v_p   = vel + cross(omega_world, r_world);
            float3 v_rel = ws.vel - v_p;

            float v_lat  = dot(v_rel, x_b);
            float v_vert = dot(v_rel, y_b);
            float v_long = dot(v_rel, z_b);

            float c_scale = wet_i * probe.weight;
            float f_lat   = c_scale * (1.85f * v_lat  + 0.75f * v_lat  * abs(v_lat));
            float f_vert  = c_scale * (1.55f * v_vert + 0.55f * v_vert * abs(v_vert));
            float f_long  = c_scale * (0.36f * v_long + 0.14f * v_long * abs(v_long));
            float3 f_drag = x_b * f_lat + y_b * f_vert + z_b * f_long;

            // Hydrodynamic bow planing lift when fast river current / waves hit the forward hull
            if (probe.p_norm.z > 0.10f && ws.found && wet_i > 0.05f) {
                float inflow = max(0.0f, -v_long);
                f_buoy.y += probe.weight * wet_i * (0.28f * inflow + 0.14f * inflow * inflow);
            }

            f_probe   = f_buoy + f_drag;
            tau_probe = cross(r_world, f_probe);
            w_sub     = probe.weight * wet_i;
            w_wet     = probe.weight * wet_i;
            w_vwater  = ws.vel * (probe.weight * wet_i);
            w_surfy   = probe.weight * (ws.found ? surf_y : FLUME_WATER_Y);
        }

        // Single SIMD-group reductions across all 28 probes
        float3 F_total    = simd_sum(f_probe);
        float3 T_total    = simd_sum(tau_probe);
        float  sub_frac   = simd_sum(w_sub);
        float  wet_sum    = simd_sum(w_wet);
        float3 v_w_sum    = simd_sum(w_vwater);
        float  surf_y_avg = simd_sum(w_surfy);

        last_sub_frac = sub_frac;
        last_v_water  = (wet_sum > 1e-4f) ? (v_w_sum / wet_sum) : float3(0.0f, 0.0f, -params.flow_speed);
        last_surf_y   = surf_y_avg;

        if (h > 1e-5f) {
            // Gravity
            F_total.y -= g_boat;

            // Active unsinkable free-surface buoyancy restore (holds canonical waterline: keel & prop submerged, deck & bow dry!)
            float target_float_y = surf_y_avg - 0.025f * L;
            float sink_depth = target_float_y - pos.y;
            if (sink_depth > 0.0f) {
                F_total.y += sink_depth * 0.38f + sink_depth * sink_depth * 0.05f - min(vel.y, 0.0f) * 0.50f;
            }
            // Extra bow-tip anti-submersion lift so waves lift the bow instead of flooding over the front tip
            float3 bow_tip_r = quat_rotate(q, (float3(0.0f, 0.12f, 0.46f) - BENCHY_CG_OFFSET_NORM) * L);
            float bow_tip_y = pos.y + bow_tip_r.y;
            float bow_under = (surf_y_avg + 0.035f * L) - bow_tip_y;
            if (bow_under > 0.0f) {
                float3 f_bow_save = float3(0.0f, bow_under * 0.32f, 0.0f);
                F_total += f_bow_save * 0.40f;
                T_total += cross(bow_tip_r, f_bow_save);
            }

            // Gentle metacentric righting guard (lively waves, never capsizes upside-down)
            float3 righting_axis = cross(y_b, float3(0.0f, 1.0f, 0.0f));
            float righting_k = 36.0f + 56.0f * max(0.0f, 0.65f - y_b.y);
            T_total += righting_axis * righting_k;

            // Automatic rudder PD heading controller pointing Benchy upstream (+Z) + steer_cmd
            float yaw = atan2(z_b.x, z_b.z);
            float wall_yaw_bias = 0.0f;
            if (pos.x < 46.0f) {
                wall_yaw_bias = clamp((46.0f - pos.x) * 0.035f, 0.0f, 0.35f);
            } else if (pos.x > 122.0f) {
                wall_yaw_bias = -clamp((pos.x - 122.0f) * 0.035f, 0.0f, 0.35f);
            }
            float target_yaw = clamp(params.steer_cmd + wall_yaw_bias, -0.65f, 0.65f);
            float yaw_err    = wrap_pi(target_yaw - yaw);
            rudder_ang       = clamp(1.35f * yaw_err - 0.55f * omega.y, -0.58f, 0.58f);

            float v_rudder = max(0.45f, params.flow_speed + prop_dU * 0.70f);
            T_total += y_b * (rudder_ang * 28.0f * v_rudder * max(sub_frac, 0.25f));

            // Spinning propeller thrust (throttle_cmd + station-keeping PI around target_z = 132)
            float z_err = target_z - pos.z;
            float base_thrust = 0.22f * params.flow_speed + 0.08f * params.flow_speed * params.flow_speed;
            z_int = clamp(z_int + z_err * h * 0.015f, -0.45f, 0.45f);
            float sk_cmd = clamp(base_thrust + 0.014f * z_err - 0.16f * vel.z + z_int, 0.0f, 1.25f);
            float3 prop_r_world = quat_rotate(q, (BENCHY_PROP_HUB_NORM - BENCHY_CG_OFFSET_NORM) * L);
            float prop_sub = (surf_y_avg + 0.04f * L) - (pos.y + prop_r_world.y);
            float prop_wet = smoothstep01(prop_sub / (0.12f * L));
            thrust = sk_cmd * clamp(params.throttle_cmd, 0.0f, 2.5f) * prop_wet;

            // Keep propeller thrust level/slightly upward so high throttle never drives the bow underwater
            float3 thrust_dir = normalize(float3(z_b.x, max(z_b.y, 0.02f), z_b.z));
            F_total += thrust_dir * thrust;
            T_total += cross(prop_r_world, thrust_dir * (thrust * 0.25f));

            // Propeller spin-up, rotation angle, and wake wash speed dU for update_grid
            float target_omega_p = sqrt(max(thrust, 0.0f) / 0.18f) * 18.0f;
            omega_p    = mix(omega_p, target_omega_p, clamp(1.8f * h, 0.0f, 1.0f));
            prop_angle = fmod(prop_angle + omega_p * (0.0225f * params.time_scale), 6.28318530f);
            prop_dU    = clamp(0.10f * omega_p, 0.0f, 3.2f) * prop_wet;

            // Soft flume containment springs (X in [38, 130], Z in [48, 200], Y >= FLUME_FLOOR_Y + 8)
            if (pos.x < 38.0f)  F_total.x += (38.0f - pos.x) * 0.25f - min(vel.x, 0.0f) * 0.80f;
            if (pos.x > 130.0f) F_total.x += (130.0f - pos.x) * 0.25f - max(vel.x, 0.0f) * 0.80f;
            if (pos.z < 48.0f)  F_total.z += (48.0f - pos.z) * 0.25f - min(vel.z, 0.0f) * 0.80f;
            if (pos.z > 200.0f) F_total.z += (200.0f - pos.z) * 0.25f - max(vel.z, 0.0f) * 0.80f;
            if (pos.y < FLUME_FLOOR_Y + 8.0f) {
                F_total.y += (FLUME_FLOOR_Y + 8.0f - pos.y) * 0.65f - min(vel.y, 0.0f) * 1.00f;
            }

            // Linear integration
            vel += F_total * h;
            vel *= exp(-0.08f * h);
            float vlen = length(vel);
            if (vlen > 3.5f) vel *= (3.5f / vlen);
            pos += vel * h;

            pos.x = clamp(pos.x, 34.0f, 134.0f);
            pos.z = clamp(pos.z, 44.0f, 204.0f);
            pos.y = clamp(pos.y, FLUME_FLOOR_Y + 6.5f, FLUME_WALL_TOP_Y + 18.0f);

            // Angular integration in body frame
            float3 tau_body   = quat_inv_rotate(q, T_total);
            float3 alpha_body = (tau_body - cross(omega, I_body * omega)) / I_body;
            omega += alpha_body * h;
            omega *= exp(-float3(0.45f, 0.55f, 0.38f) * h);
            omega  = clamp(omega, float3(-1.4f), float3(1.4f));

            float4 dq = 0.5f * quat_mul(q, float4(omega, 0.0f));
            q = normalize(q + dq * h);
        }
    }

    if (lane == 0u) {
        float3 x_b = quat_rotate(q, float3(1.0f, 0.0f, 0.0f));
        float3 y_b = quat_rotate(q, float3(0.0f, 1.0f, 0.0f));
        float3 z_b = quat_rotate(q, float3(0.0f, 0.0f, 1.0f));

        float roll  = atan2(-x_b.y, y_b.y);
        float pitch = asin(clamp(z_b.y, -1.0f, 1.0f));
        float yaw   = atan2(z_b.x, z_b.z);

        boat.pos_scale    = float4(pos, L);
        boat.quat         = q;
        boat.vel_throttle = float4(vel, omega_p);
        boat.omega_prop   = float4(omega, prop_angle);
        boat.rudder_ctrl  = float4(rudder_ang, z_int, target_z, thrust);
        boat.metrics      = float4(last_sub_frac, roll, pitch, yaw);
        boat.probe_avg    = float4(last_v_water, last_surf_y);
        boat.extra        = float4(prop_dU, params.rogue_wave, 0.0f, 0.0f);

        boat_buf[0] = boat;
    }
}
