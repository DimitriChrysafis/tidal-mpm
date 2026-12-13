// =========================================================================
// bunny_fsi.metal — 6-DOF Stanford Bunny Splash, Buoyancy & Pool Collision
// =========================================================================
//
// update_bunny (dispatch: 1 threadgroup x 32 threads = 1 SIMD-group):
//   buffer(0): device BunnyState*               bunny_buf [1]
//   buffer(1): device const int4*               cells
//   buffer(2): constant SimParams&              params
//   texture(0): texture3d<float, access::sample> sdf_tex

#include "common.metal"

constant int POOL_BULK_MASS_FP = 5500000;

inline uint cell_index(int x, int y, int z) {
    return uint(((x * GRID_Y) + y) * GRID_Z + z);
}

// 32 volumetric probes distributed inside/on the canonical Stanford Bunny
// (feet/base, haunches, belly, chest, back, head, snout, tail, and both tall ears!)
inline float3 bunny_probe_local(uint lane) {
    constexpr float3 pts[32] = {
        // Base & paws (y ~ -0.44)
        float3(-0.14f, -0.44f,  0.14f), float3( 0.14f, -0.44f,  0.14f),
        float3(-0.18f, -0.44f, -0.14f), float3( 0.18f, -0.44f, -0.14f),
        float3( 0.00f, -0.44f,  0.22f), float3( 0.00f, -0.44f, -0.22f),
        // Lower torso & haunches (y ~ -0.25)
        float3(-0.24f, -0.25f,  0.08f), float3( 0.24f, -0.25f,  0.08f),
        float3(-0.28f, -0.25f, -0.12f), float3( 0.28f, -0.25f, -0.12f),
        float3( 0.00f, -0.25f,  0.26f), float3( 0.00f, -0.25f, -0.28f),
        // Mid torso & tail (y ~ -0.05)
        float3(-0.20f, -0.05f,  0.10f), float3( 0.20f, -0.05f,  0.10f),
        float3(-0.24f, -0.05f, -0.14f), float3( 0.24f, -0.05f, -0.14f),
        float3( 0.00f, -0.05f,  0.24f), float3( 0.34f, -0.15f, -0.04f),
        // Upper back & chest (y ~ +0.12)
        float3(-0.14f,  0.12f,  0.12f), float3( 0.14f,  0.12f,  0.12f),
        float3(-0.18f,  0.12f, -0.10f), float3( 0.18f,  0.12f, -0.10f),
        // Head & cheeks & snout (in Stanford Bunny coords, head sits toward -X/+Y)
        float3(-0.24f,  0.24f,  0.06f), float3(-0.24f,  0.24f, -0.06f),
        float3(-0.36f,  0.20f,  0.00f), float3(-0.16f,  0.30f,  0.00f),
        // Tall iconic ears (y ~ +0.36..+0.46)
        float3(-0.12f,  0.40f,  0.07f), float3(-0.12f,  0.40f, -0.07f),
        float3(-0.04f,  0.46f,  0.08f), float3(-0.04f,  0.46f, -0.08f),
        // Core interior ballast probes
        float3( 0.00f, -0.18f,  0.00f), float3( 0.08f, -0.10f,  0.00f),
    };
    return pts[lane & 31u];
}

struct PoolSample {
    float  surf_y;
    float3 vel;
    bool   found;
};

// Top-down bulk water surface scan outside the bunny cavity
inline PoolSample sample_pool_column(float3 p_sample, device const int4* cells) {
    PoolSample ps;
    ps.surf_y = POOL_FLOOR_Y;
    ps.vel    = float3(0.0f);
    ps.found  = false;

    int ix = clamp(int(floor(p_sample.x)), 2, GRID_X - 3);
    int iz = clamp(int(floor(p_sample.z)), 2, GRID_Z - 3);
    int y_lo = int(POOL_FLOOR_Y) + 1;
    int y_hi = min(GRID_Y - 3, int(POOL_WATER_Y) + 34);

    int wet_run = 0;
    float3 v_acc = float3(0.0f);
    float  v_cnt = 0.0f;

    for (int y = y_hi; y >= y_lo; y--) {
        int4 c0 = cells[cell_index(ix,     y, iz    )];
        int4 c1 = cells[cell_index(ix - 1, y, iz    )];
        int4 c2 = cells[cell_index(ix + 1, y, iz    )];
        int4 c3 = cells[cell_index(ix,     y, iz - 1)];
        int4 c4 = cells[cell_index(ix,     y, iz + 1)];

        float w_avg = 0.40f * float(c0.w) +
                      0.15f * (float(c1.w) + float(c2.w) + float(c3.w) + float(c4.w));

        if (w_avg > float(POOL_BULK_MASS_FP)) {
            wet_run++;
            if (!ps.found && wet_run >= 2) {
                ps.found = true;
                float frac = clamp((w_avg - float(POOL_BULK_MASS_FP)) / 14000000.0f, 0.0f, 0.85f);
                ps.surf_y = float(y + 1) + 0.35f + frac;
            }
            if (ps.found && fabs((float(y) + 0.5f) - p_sample.y) <= 6.0f && c0.w > POOL_BULK_MASS_FP) {
                v_acc += float3(c0.xyz) * INV_FP_MULT;
                v_cnt += 1.0f;
            }
        } else if (!ps.found) {
            wet_run = 0;
        }
    }
    if (v_cnt > 0.0f) ps.vel = v_acc / v_cnt;
    return ps;
}

kernel void update_bunny(
    device BunnyState* bunny_buf                 [[buffer(0)]],
    device const int4* cells                     [[buffer(1)]],
    constant SimParams& params                   [[buffer(2)]],
    texture3d<float, access::sample> sdf_tex     [[texture(0)]],
    uint lane                                    [[thread_index_in_simdgroup]]
) {
    BunnyState b = bunny_buf[0];
    if (params.bunny_enabled <= 0.5f) return;

    float S = (b.pos_scale.w > 1.0f) ? b.pos_scale.w : BUNNY_SIZE;
    float3 pos   = b.pos_scale.xyz;
    float4 q     = normalize(dot(b.quat, b.quat) > 0.5f ? b.quat : float4(0.0f, 0.0f, 0.0f, 1.0f));
    float3 vel   = b.vel_density.xyz;
    float  dens  = clamp(params.bunny_density, 0.35f, 2.20f);
    float3 omega = b.omega_pad.xyz;

    float3 p_loc   = bunny_probe_local(lane);
    float3 r_local = p_loc * S;
    const float w_probe = 1.0f / 32.0f;

    float dt_rb = clamp(0.38f * params.time_scale, 0.0f, 0.40f);
    float h     = 0.5f * dt_rb;

    // Mass proportional to relative density (water = 1.0)
    const float g_val = 0.34f;
    float mass   = max(0.35f, dens);
    float I_diag = 58.0f * mass;

    float last_sub = b.omega_pad.w;
    float last_surf = b.metrics.x;

    for (int sub = 0; sub < 2; sub++) {
        float3 omega_world = quat_rotate(q, omega);
        float3 r_world     = quat_rotate(q, r_local);
        float3 p_world     = pos + r_world;

        // Sample slightly outward horizontally so we read real water outside the displaced bunny cavity
        float3 horiz_dir = float3(r_world.x, 0.0f, r_world.z);
        float hlen = length(horiz_dir);
        float3 out_off = (hlen > 0.5f) ? (horiz_dir / hlen) * 3.8f : float3(3.8f, 0.0f, 0.0f);
        PoolSample ps = sample_pool_column(p_world + out_off, cells);

        float surf_y = ps.found ? ps.surf_y : POOL_WATER_Y;
        float depth  = surf_y - p_world.y;
        float sub_i  = ps.found ? smoothstep01((depth + 2.0f) / 6.0f) : 0.0f;

        float3 f_p   = float3(0.0f);
        float3 tau_p = float3(0.0f);

        if (sub_i > 0.001f) {
            // Exact Archimedes buoyancy: floats when dens < 1.0, sinks when dens > 1.0!
            float f_buoy_y = w_probe * g_val * (1.05f * sub_i);
            f_p.y += f_buoy_y;

            // Hydrodynamic quadratic + linear drag (creates realistic splash deceleration & tumbling!)
            float3 v_p   = vel + cross(omega_world, r_world);
            float3 v_rel = ps.vel - v_p;
            float  vrlen = length(v_rel);
            float3 f_drag = v_rel * (w_probe * sub_i * (0.42f + 0.24f * vrlen));
            f_p += f_drag;

            tau_p += cross(r_world, f_p);
        }

        // Solid pool floor & wall contact per probe (exact landing on feet/haunches!)
        const float k_wall = 0.85f;
        const float c_wall = 0.55f;
        float3 v_p = vel + cross(omega_world, r_world);

        if (p_world.y < POOL_FLOOR_Y + 0.6f) {
            float pen = (POOL_FLOOR_Y + 0.6f) - p_world.y;
            float fn = pen * k_wall - min(v_p.y, 0.0f) * c_wall;
            float3 fc = float3(-v_p.x * 0.22f, fn, -v_p.z * 0.22f) * (w_probe * 6.0f);
            f_p += fc;
            tau_p += cross(r_world, fc);
        }
        if (p_world.x < POOL_MIN_X + 1.0f) {
            float pen = (POOL_MIN_X + 1.0f) - p_world.x;
            float3 fc = float3(pen * k_wall - min(v_p.x, 0.0f) * c_wall, 0.0f, 0.0f) * (w_probe * 6.0f);
            f_p += fc; tau_p += cross(r_world, fc);
        } else if (p_world.x > POOL_MAX_X - 1.0f) {
            float pen = p_world.x - (POOL_MAX_X - 1.0f);
            float3 fc = float3(-(pen * k_wall + max(v_p.x, 0.0f) * c_wall), 0.0f, 0.0f) * (w_probe * 6.0f);
            f_p += fc; tau_p += cross(r_world, fc);
        }
        if (p_world.z < POOL_MIN_Z + 1.0f) {
            float pen = (POOL_MIN_Z + 1.0f) - p_world.z;
            float3 fc = float3(0.0f, 0.0f, pen * k_wall - min(v_p.z, 0.0f) * c_wall) * (w_probe * 6.0f);
            f_p += fc; tau_p += cross(r_world, fc);
        } else if (p_world.z > POOL_MAX_Z - 1.0f) {
            float pen = p_world.z - (POOL_MAX_Z - 1.0f);
            float3 fc = float3(0.0f, 0.0f, -(pen * k_wall + max(v_p.z, 0.0f) * c_wall)) * (w_probe * 6.0f);
            f_p += fc; tau_p += cross(r_world, fc);
        }

        float3 F_tot   = simd_sum(f_p);
        float3 T_tot   = simd_sum(tau_p);
        float  sub_tot = simd_sum(w_probe * sub_i);
        float  sy_avg  = simd_sum(w_probe * surf_y);

        last_sub  = sub_tot;
        last_surf = sy_avg;

        if (h > 1e-5f) {
            // Gravity (scales with bunny mass = relative density)
            F_tot.y -= mass * g_val;

            // Gentle low-CG bottom-heavy stability so a floating bunny tends to settle upright on the water!
            float3 y_b = quat_rotate(q, float3(0.0f, 1.0f, 0.0f));
            T_tot += cross(y_b, float3(0.0f, 1.0f, 0.0f)) * (6.5f * sub_tot);

            vel += (F_tot / mass) * h;
            vel *= exp(-0.025f * h);
            float vl = length(vel);
            if (vl > 4.8f) vel *= (4.8f / vl);
            pos += vel * h;

            pos.x = clamp(pos.x, POOL_MIN_X + 0.35f * S, POOL_MAX_X - 0.35f * S);
            pos.z = clamp(pos.z, POOL_MIN_Z + 0.35f * S, POOL_MAX_Z - 0.35f * S);
            pos.y = clamp(pos.y, POOL_FLOOR_Y + 0.40f * S, float(GRID_Y - 12));

            float3 tau_body = quat_inv_rotate(q, T_tot);
            omega += (tau_body / I_diag) * h;
            omega *= exp(-(0.12f + 0.45f * sub_tot) * h);
            omega = clamp(omega, float3(-1.8f), float3(1.8f));

            q = normalize(q + 0.5f * quat_mul(q, float4(omega, 0.0f)) * h);
        }
    }

    if (lane == 0u) {
        b.pos_scale   = float4(pos, S);
        b.quat        = q;
        b.vel_density = float4(vel, dens);
        b.omega_pad   = float4(omega, last_sub);
        b.metrics     = float4(last_surf, length(vel), b.metrics.z, 0.0f);
        bunny_buf[0]  = b;
    }
}
