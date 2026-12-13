// =========================================================================
// mpm_sort.metal — Pool Basin Emission & B6 Spatial Sort
// =========================================================================
//
// Buffer bindings:
//
// emit_particles (dispatch: ceil(particle_count / 256) x 256):
//   buffer(0): device float4*      pos_buf
//   buffer(1): device half4*       vel_buf
//   buffer(2): device half4*       c03_buf
//   buffer(3): device half4*       c47_buf
//   buffer(4): constant SimParams& params
//
// emit_histogram (dispatch: ceil(particle_count / 256) x 256):
//   buffer(0): device float4*      pos_buf
//   buffer(1): device half4*       vel_buf
//   buffer(2): device half4*       c03_buf
//   buffer(3): device half4*       c47_buf
//   buffer(4): device atomic_uint* b6_counts       [NUM_B6]
//   buffer(5): constant SimParams& params
//
// histogram (dispatch: ceil(particle_count / 256) x 256):
//   buffer(0): device const float4* pos_buf
//   buffer(1): device atomic_uint*  b6_counts      [NUM_B6]
//   buffer(2): constant SimParams&  params
//
// scan_blocks (dispatch: NUM_B6_GROUPS (29) x 256):
//   buffer(0): device const uint*  b6_counts       [NUM_B6]
//   buffer(1): device uint*        b6_offsets      [NUM_B6]
//   buffer(2): device uint4*       group_meta      [NUM_B6_GROUPS + 1]
//   buffer(3): constant SimParams& params
//
// scan_groups (dispatch: 1 x 32):
//   buffer(0): device uint4*       group_meta      [NUM_B6_GROUPS + 1]
//   buffer(1): constant SimParams& params
//
// finalize_bins (dispatch: NUM_B6_GROUPS (29) x 256):
//   buffer(0): device uint*                 b6_counts       [NUM_B6] (reset to 0)
//   buffer(1): device const uint*           b6_offsets      [NUM_B6]
//   buffer(2): device const uint4*          group_meta      [NUM_B6_GROUPS + 1]
//   buffer(3): device uint2*                bin_ranges      [NUM_B6] ({start, end})
//   buffer(4): device uint*                 b6_write_cursor [NUM_B6]
//   buffer(5): device uint*                 active_b6       [NUM_B6] (heavy >= 512 first)
//   buffer(6): device DispatchIndirectArgs* b6_indirect
//   buffer(7): constant SimParams&          params
//
// scatter (dispatch: ceil(particle_count / 256) x 256):
//   buffer(0): device const float4* src_pos
//   buffer(1): device const half4*  src_vel
//   buffer(2): device const half4*  src_c03
//   buffer(3): device const half4*  src_c47
//   buffer(4): device float4*       dst_pos
//   buffer(5): device half4*        dst_vel
//   buffer(6): device half4*        dst_c03
//   buffer(7): device half4*        dst_c47
//   buffer(8): device atomic_uint*  b6_write_cursor [NUM_B6]
//   buffer(9): constant SimParams&  params

#include "common.metal"

constant uint B6_HEAVY_THRESHOLD = 512u;

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float3 hash3_u01(uint a, uint b) {
    uint h0 = pcg_hash(a ^ pcg_hash(b + 0x9e3779b9u));
    uint h1 = pcg_hash(h0 ^ 0x85ebca6bu);
    uint h2 = pcg_hash(h1 ^ 0xc2b2ae35u);
    const float inv = 1.0f / 4294967296.0f;
    return float3(float(h0) * inv, float(h1) * inv, float(h2) * inv);
}

inline int3 b6_coord(float3 pos) {
    int3 c = int3(floor(pos)) / 6;
    return clamp(c, int3(0, 0, 0), int3(B6_X - 1, B6_Y - 1, B6_Z - 1));
}

inline uint b6_index(int3 b) {
    return uint((b.x * B6_Y + b.y) * B6_Z + b.z);
}

inline float3 spawn_box_stratified(
    uint idx,
    uint count,
    float3 bmin,
    float3 bmax,
    uint p,
    uint seed
) {
    float3 s = max(bmax - bmin, float3(1.0f));
    float spacing = pow((s.x * s.y * s.z) / float(max(count, 1u)), 1.0f / 3.0f);
    uint nx = max(1u, uint(round(s.x / spacing)));
    uint ny = max(1u, uint(round(s.y / spacing)));
    uint nz = max(1u, (count + nx * ny - 1u) / (nx * ny));

    uint ix = idx % nx;
    uint iy = (idx / nx) % ny;
    uint iz = min(idx / (nx * ny), nz - 1u);

    float3 jitter = hash3_u01(p, seed);
    return float3(
        bmin.x + (float(ix) + 0.15f + 0.70f * jitter.x) * (s.x / float(nx)),
        bmin.y + (float(iy) + 0.15f + 0.70f * jitter.y) * (s.y / float(ny)),
        bmin.z + (float(iz) + 0.15f + 0.70f * jitter.z) * (s.z / float(nz))
    );
}

inline float3 spawn_sphere_uniform(
    uint idx,
    uint count,
    float3 center,
    float radius,
    uint p,
    uint seed
) {
    // Stratified equal-volume spherical coordinates (exact uniform 3D density)
    uint n = max(count, 1u);
    uint nr = max(1u, uint(round(pow(float(n), 1.0f / 3.0f))));
    uint nt = nr;
    uint np = max(1u, (n + nr * nt - 1u) / (nr * nt));

    uint ir = idx % nr;
    uint it = (idx / nr) % nt;
    uint ip = min(idx / (nr * nt), np - 1u);

    float3 j = hash3_u01(p, seed);
    float u = (float(ir) + 0.15f + 0.70f * j.x) / float(nr);
    float v = (float(it) + 0.15f + 0.70f * j.y) / float(nt);
    float w = (float(ip) + 0.15f + 0.70f * j.z) / float(np);

    float r = radius * pow(clamp(u, 1e-5f, 1.0f), 1.0f / 3.0f);
    float cos_t = 1.0f - 2.0f * clamp(v, 0.0f, 1.0f);
    float sin_t = sqrt(max(0.0f, 1.0f - cos_t * cos_t));
    float phi   = 6.2831853f * w;

    return center + r * float3(sin_t * cos(phi), cos_t, sin_t * sin(phi));
}

inline float3 emit_or_guard_particle(
    uint p,
    device float4* pos_buf,
    device half4* vel_buf,
    device half4* c03_buf,
    device half4* c47_buf,
    constant SimParams& params
) {
    // Initial geometry fill for newly added particles [old_count, particle_count)
    if (p >= params.old_count) {
        uint count = max(params.particle_count - params.old_count, 1u);
        uint idx   = p - params.old_count;
        uint seed  = params.frame_index + 17u + params.collision_variant * 131u;

        float3 pos = float3(POOL_CENTER_X, POOL_WATER_Y, POOL_CENTER_Z);
        float3 vel = float3(0.0f);

        if (params.demo_id == DEMO_SPHERE_COLLISION) {
            // Two crystal-clear spheres of water launching at each other in mid-air
            uint half_c = count >> 1u;
            bool is_right = (idx >= half_c);
            uint local_i  = is_right ? (idx - half_c) : idx;
            uint local_n  = is_right ? (count - half_c) : half_c;

            uint variant = params.collision_variant % 3u;
            float z_off = (variant == 1u) ? 10.5f : 0.0f;
            float y_off = (variant == 1u) ? 3.0f  : 0.0f;
            float spd   = (variant == 2u) ? 3.80f : ((variant == 1u) ? 3.20f : 3.05f);
            float rad   = 30.5f;

            float3 c_left  = float3(POOL_CENTER_X - 36.5f, 54.0f + y_off, POOL_CENTER_Z - z_off);
            float3 c_right = float3(POOL_CENTER_X + 36.5f, 54.0f - y_off, POOL_CENTER_Z + z_off);
            float3 center  = is_right ? c_right : c_left;

            pos = spawn_sphere_uniform(local_i, local_n, center, rad, p, seed);
            vel = is_right ? float3(-spd, 0.16f, -z_off * 0.015f)
                           : float3( spd, 0.16f,  z_off * 0.015f);
        } else if (params.demo_id == DEMO_DOUBLE_DAM) {
            // Two towering water columns at opposite sides of the pool
            uint half_c = count >> 1u;
            bool is_right = (idx >= half_c);
            uint local_i  = is_right ? (idx - half_c) : idx;
            uint local_n  = is_right ? (count - half_c) : half_c;

            float3 bmin = is_right ? float3(POOL_MAX_X - 38.8f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f)
                                   : float3(POOL_MIN_X + 0.8f,  POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
            float3 bmax = is_right ? float3(POOL_MAX_X - 0.8f,  POOL_FLOOR_Y + 66.8f, POOL_MAX_Z - 0.8f)
                                   : float3(POOL_MIN_X + 38.8f, POOL_FLOOR_Y + 66.8f, POOL_MAX_Z - 0.8f);
            pos = spawn_box_stratified(local_i, local_n, bmin, bmax, p, seed);
            vel = is_right ? float3(-0.35f, 0.0f, 0.0f) : float3(0.35f, 0.0f, 0.0f);
        } else if (params.demo_id == DEMO_FOUNTAIN_PILLARS) {
            // Architectural pool surrounding 4 travertine columns & central geyser nozzle
            float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
            float3 bmax = float3(POOL_MAX_X - 0.8f, POOL_FLOOR_Y + 23.0f, POOL_MAX_Z - 0.8f);
            pos = spawn_box_stratified(idx, count, bmin, bmax, p, seed);
            float sd = pillars_sdf(pos);
            if (sd < 0.9f) {
                float3 n = pillars_normal(pos);
                pos += n * (1.2f - sd);
                pos.x = clamp(pos.x, POOL_MIN_X + 1.0f, POOL_MAX_X - 1.0f);
                pos.z = clamp(pos.z, POOL_MIN_Z + 1.0f, POOL_MAX_Z - 1.0f);
                pos.y = clamp(pos.y, POOL_FLOOR_Y + 1.0f, float(GRID_Y - 6));
            }
        } else if (params.demo_id == DEMO_BUNNY_TSUNAMI) {
            // Colossal oncoming tsunami wave wall (73%) + shallow pool floor sheet (27%)
            uint wall_c = (count * 73u) / 100u;
            if (idx < wall_c) {
                float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
                float3 bmax = float3(POOL_MIN_X + 48.0f, POOL_FLOOR_Y + 68.0f, POOL_MAX_Z - 0.8f);
                pos = spawn_box_stratified(idx, wall_c, bmin, bmax, p, seed);
                float h_frac = clamp((pos.y - POOL_FLOOR_Y) / 68.0f, 0.0f, 1.0f);
                vel = float3(1.15f + 0.95f * h_frac, 0.0f, 0.0f);
            } else {
                uint rem_i = idx - wall_c;
                uint rem_n = max(count - wall_c, 1u);
                float3 bmin = float3(POOL_MIN_X + 48.0f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
                float3 bmax = float3(POOL_MAX_X - 0.8f,  POOL_FLOOR_Y + 10.8f, POOL_MAX_Z - 0.8f);
                pos = spawn_box_stratified(rem_i, rem_n, bmin, bmax, p, seed);
            }
        } else {
            // DEMO_BUNNY_POOL: Calm deep architectural pool
            float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
            float3 bmax = float3(POOL_MAX_X - 0.8f, POOL_WATER_Y - 0.2f, POOL_MAX_Z - 0.8f);
            pos = spawn_box_stratified(idx, count, bmin, bmax, p, seed);
        }

        pos_buf[p] = float4(pos, length(vel));
        vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), 0.0h);
        c03_buf[p] = half4(0.0h);
        c47_buf[p] = half4(0.0h);
        return pos;
    }

    float4 cur = pos_buf[p];
    float3 pos = cur.xyz;

    bool invalid = !isfinite(pos.x) || !isfinite(pos.y) || !isfinite(pos.z) ||
                   pos.x < 4.0f || pos.x > float(GRID_X - 4) ||
                   pos.y < 4.0f || pos.y > float(GRID_Y - 4) ||
                   pos.z < 4.0f || pos.z > float(GRID_Z - 4);
    if (invalid) {
        float3 r = hash3_u01(p, params.frame_index);
        pos = float3(
            mix(POOL_MIN_X + 2.0f, POOL_MAX_X - 2.0f, r.x),
            mix(POOL_FLOOR_Y + 2.0f, POOL_FLOOR_Y + 20.0f, r.y),
            mix(POOL_MIN_Z + 2.0f, POOL_MAX_Z - 2.0f, r.z)
        );
        pos_buf[p] = float4(pos, 0.0f);
        vel_buf[p] = half4(0.0h);
        c03_buf[p] = half4(0.0h);
        c47_buf[p] = half4(0.0h);
    }

    return pos;
}

kernel void emit_particles(
    device float4* pos_buf     [[buffer(0)]],
    device half4* vel_buf      [[buffer(1)]],
    device half4* c03_buf      [[buffer(2)]],
    device half4* c47_buf      [[buffer(3)]],
    constant SimParams& params [[buffer(4)]],
    uint p                     [[thread_position_in_grid]]
) {
    if (p >= params.particle_count) return;
    (void)emit_or_guard_particle(p, pos_buf, vel_buf, c03_buf, c47_buf, params);
}

kernel void emit_histogram(
    device float4* pos_buf         [[buffer(0)]],
    device half4* vel_buf          [[buffer(1)]],
    device half4* c03_buf          [[buffer(2)]],
    device half4* c47_buf          [[buffer(3)]],
    device atomic_uint* b6_counts  [[buffer(4)]],
    constant SimParams& params     [[buffer(5)]],
    uint p                         [[thread_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint local_count[27];
    threadgroup int3 s_base_b3[1];

    if (lid < 27u) {
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
    }

    bool valid = (p < params.particle_count);
    int3 b3 = int3(0);
    if (valid) {
        float3 pos = emit_or_guard_particle(p, pos_buf, vel_buf, c03_buf, c47_buf, params);
        b3 = b6_coord(pos);
    }

    if (lid == 0u) {
        s_base_b3[0] = b3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_b3 = s_base_b3[0];
    if (valid) {
        int3 d = b3 - base_b3 + int3(1);
        if (d.x >= 0 && d.x <= 2 && d.y >= 0 && d.y <= 2 && d.z >= 0 && d.z <= 2) {
            uint slot = uint((d.x * 3 + d.y) * 3 + d.z);
            atomic_fetch_add_explicit(&local_count[slot], 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&b6_counts[b6_index(b3)], 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 27u) {
        uint c = atomic_load_explicit(&local_count[lid], memory_order_relaxed);
        if (c > 0u) {
            int dx = int(lid / 9u) - 1;
            int dy = int((lid / 3u) % 3u) - 1;
            int dz = int(lid % 3u) - 1;
            int3 nb = base_b3 + int3(dx, dy, dz);
            if (nb.x >= 0 && nb.x < B6_X && nb.y >= 0 && nb.y < B6_Y && nb.z >= 0 && nb.z < B6_Z) {
                atomic_fetch_add_explicit(&b6_counts[b6_index(nb)], c, memory_order_relaxed);
            }
        }
    }
}

kernel void histogram(
    device const float4* pos_buf  [[buffer(0)]],
    device atomic_uint* b6_counts [[buffer(1)]],
    constant SimParams& params    [[buffer(2)]],
    uint p                        [[thread_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint local_count[27];
    threadgroup int3 s_base_b3[1];

    if (lid < 27u) {
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
    }

    bool valid = (p < params.particle_count);
    int3 b3 = valid ? b6_coord(pos_buf[p].xyz) : int3(0);

    if (lid == 0u) {
        s_base_b3[0] = b3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_b3 = s_base_b3[0];
    if (valid) {
        int3 d = b3 - base_b3 + int3(1);
        if (d.x >= 0 && d.x <= 2 && d.y >= 0 && d.y <= 2 && d.z >= 0 && d.z <= 2) {
            uint slot = uint((d.x * 3 + d.y) * 3 + d.z);
            atomic_fetch_add_explicit(&local_count[slot], 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&b6_counts[b6_index(b3)], 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 27u) {
        uint c = atomic_load_explicit(&local_count[lid], memory_order_relaxed);
        if (c > 0u) {
            int dx = int(lid / 9u) - 1;
            int dy = int((lid / 3u) % 3u) - 1;
            int dz = int(lid % 3u) - 1;
            int3 nb = base_b3 + int3(dx, dy, dz);
            if (nb.x >= 0 && nb.x < B6_X && nb.y >= 0 && nb.y < B6_Y && nb.z >= 0 && nb.z < B6_Z) {
                atomic_fetch_add_explicit(&b6_counts[b6_index(nb)], c, memory_order_relaxed);
            }
        }
    }
}

// Race-free 2-level SIMD exclusive scan over 1024 bins per threadgroup (256 threads x 4 bins).
// Tracks particle counts (.x), heavy bins >= 512 (.y), and light bins 1..511 (.z) in group_meta.
kernel void scan_blocks(
    device const uint* b6_counts [[buffer(0)]],
    device uint* b6_offsets      [[buffer(1)]],
    device uint4* group_meta     [[buffer(2)]],
    constant SimParams& params   [[buffer(3)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint num_sg                  [[simdgroups_per_threadgroup]]
) {
    threadgroup uint4 sg_totals[32];

    uint n_bins = (params.num_b6 > 0u) ? params.num_b6 : NUM_B6;
    uint base   = gid * 1024u + lid * 4u;

    uint c0 = (base + 0u < n_bins) ? b6_counts[base + 0u] : 0u;
    uint c1 = (base + 1u < n_bins) ? b6_counts[base + 1u] : 0u;
    uint c2 = (base + 2u < n_bins) ? b6_counts[base + 2u] : 0u;
    uint c3 = (base + 3u < n_bins) ? b6_counts[base + 3u] : 0u;

    uint s0 = 0u;
    uint s1 = c0;
    uint s2 = c0 + c1;
    uint s3 = s2 + c2;
    uint p_sum = s3 + c3;

    uint h_sum = uint(c0 >= B6_HEAVY_THRESHOLD) + uint(c1 >= B6_HEAVY_THRESHOLD) +
                 uint(c2 >= B6_HEAVY_THRESHOLD) + uint(c3 >= B6_HEAVY_THRESHOLD);
    uint l_sum = uint(c0 > 0u && c0 < B6_HEAVY_THRESHOLD) + uint(c1 > 0u && c1 < B6_HEAVY_THRESHOLD) +
                 uint(c2 > 0u && c2 < B6_HEAVY_THRESHOLD) + uint(c3 > 0u && c3 < B6_HEAVY_THRESHOLD);

    uint sg_p_prefix = simd_prefix_exclusive_sum(p_sum);
    uint sg_p_total  = simd_sum(p_sum);
    uint sg_h_total  = simd_sum(h_sum);
    uint sg_l_total  = simd_sum(l_sum);

    if (lane == 0u) {
        sg_totals[sg] = uint4(sg_p_total, sg_h_total, sg_l_total, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint4 v = (lane < num_sg) ? sg_totals[lane] : uint4(0u);
        uint p_pref  = simd_prefix_exclusive_sum(v.x);
        uint p_grand = simd_sum(v.x);
        uint h_grand = simd_sum(v.y);
        uint l_grand = simd_sum(v.z);
        if (lane < num_sg) {
            sg_totals[lane].x = p_pref;
        }
        if (lane == 0u) {
            group_meta[gid] = uint4(p_grand, h_grand, l_grand, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thread_p_off = sg_totals[sg].x + sg_p_prefix;
    if (base + 0u < n_bins) b6_offsets[base + 0u] = thread_p_off + s0;
    if (base + 1u < n_bins) b6_offsets[base + 1u] = thread_p_off + s1;
    if (base + 2u < n_bins) b6_offsets[base + 2u] = thread_p_off + s2;
    if (base + 3u < n_bins) b6_offsets[base + 3u] = thread_p_off + s3;
}

// Single SIMD-group exclusive scan over NUM_B6_GROUPS (29 <= 32).
// Writes grand totals into group_meta[num_groups]: (.x=particles, .y=heavy, .z=light, .w=total_active).
kernel void scan_groups(
    device uint4* group_meta   [[buffer(0)]],
    constant SimParams& params [[buffer(1)]],
    uint lid                   [[thread_index_in_threadgroup]]
) {
    uint ng = (params.num_b6_groups > 0u) ? params.num_b6_groups : NUM_B6_GROUPS;
    uint4 v = (lid < ng) ? group_meta[lid] : uint4(0u);

    uint px = simd_prefix_exclusive_sum(v.x);
    uint py = simd_prefix_exclusive_sum(v.y);
    uint pz = simd_prefix_exclusive_sum(v.z);

    uint tx = simd_sum(v.x);
    uint ty = simd_sum(v.y);
    uint tz = simd_sum(v.z);

    if (lid < ng) {
        group_meta[lid] = uint4(px, py, pz, 0u);
    }
    if (lid == 0u) {
        group_meta[ng] = uint4(tx, ty, tz, ty + tz);
    }
}

// Builds heavy-first active_b6 (count >= 512 first, then 1..511), initializes bin_ranges &
// b6_write_cursor, resets b6_counts to 0 for the next frame, and writes b6_indirect.
kernel void finalize_bins(
    device uint* b6_counts                 [[buffer(0)]],
    device const uint* b6_offsets          [[buffer(1)]],
    device const uint4* group_meta         [[buffer(2)]],
    device uint2* bin_ranges               [[buffer(3)]],
    device uint* b6_write_cursor           [[buffer(4)]],
    device uint* active_b6                 [[buffer(5)]],
    device DispatchIndirectArgs* b6_ind    [[buffer(6)]],
    constant SimParams& params             [[buffer(7)]],
    uint gid                               [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint num_sg                            [[simdgroups_per_threadgroup]]
) {
    threadgroup uint2 sg_hl[32];

    uint n_bins = (params.num_b6 > 0u) ? params.num_b6 : NUM_B6;
    uint ng     = (params.num_b6_groups > 0u) ? params.num_b6_groups : NUM_B6_GROUPS;
    uint base   = gid * 1024u + lid * 4u;

    uint c[4];
    c[0] = (base + 0u < n_bins) ? b6_counts[base + 0u] : 0u;
    c[1] = (base + 1u < n_bins) ? b6_counts[base + 1u] : 0u;
    c[2] = (base + 2u < n_bins) ? b6_counts[base + 2u] : 0u;
    c[3] = (base + 3u < n_bins) ? b6_counts[base + 3u] : 0u;

    uint h[4], l[4];
    uint h_sum = 0u, l_sum = 0u;
    for (uint k = 0u; k < 4u; k++) {
        h[k] = uint(c[k] >= B6_HEAVY_THRESHOLD);
        l[k] = uint(c[k] > 0u && c[k] < B6_HEAVY_THRESHOLD);
        h_sum += h[k];
        l_sum += l[k];
    }

    uint sg_h_pref  = simd_prefix_exclusive_sum(h_sum);
    uint sg_l_pref  = simd_prefix_exclusive_sum(l_sum);
    uint sg_h_total = simd_sum(h_sum);
    uint sg_l_total = simd_sum(l_sum);

    if (lane == 0u) {
        sg_hl[sg] = uint2(sg_h_total, sg_l_total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint2 v = (lane < num_sg) ? sg_hl[lane] : uint2(0u);
        uint hp = simd_prefix_exclusive_sum(v.x);
        uint lp = simd_prefix_exclusive_sum(v.y);
        if (lane < num_sg) {
            sg_hl[lane] = uint2(hp, lp);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint4 g_off  = group_meta[gid];
    uint4 totals = group_meta[ng];

    if (gid == 0u && lid == 0u) {
        b6_ind->threadgroupsPerGridX = totals.w;
        b6_ind->threadgroupsPerGridY = 1u;
        b6_ind->threadgroupsPerGridZ = 1u;
    }

    uint h_cursor = g_off.y + sg_hl[sg].x + sg_h_pref;
    uint l_cursor = totals.y + g_off.z + sg_hl[sg].y + sg_l_pref;

    for (uint k = 0u; k < 4u; k++) {
        uint idx = base + k;
        if (idx >= n_bins) break;

        uint cnt   = c[k];
        uint start = g_off.x + b6_offsets[idx];
        bin_ranges[idx]      = (cnt > 0u) ? uint2(start, start + cnt) : uint2(0u, 0u);
        b6_write_cursor[idx] = start;
        b6_counts[idx]       = 0u;

        if (h[k] != 0u) {
            active_b6[h_cursor++] = idx;
        } else if (l[k] != 0u) {
            active_b6[l_cursor++] = idx;
        }
    }
}

// 3x3x3 threadgroup pre-aggregated scatter copying all 4 SoA particle buffers (40B/particle).
kernel void scatter(
    device const float4* src_pos         [[buffer(0)]],
    device const half4* src_vel          [[buffer(1)]],
    device const half4* src_c03          [[buffer(2)]],
    device const half4* src_c47          [[buffer(3)]],
    device float4* dst_pos               [[buffer(4)]],
    device half4* dst_vel                [[buffer(5)]],
    device half4* dst_c03                [[buffer(6)]],
    device half4* dst_c47                [[buffer(7)]],
    device atomic_uint* b6_write_cursor  [[buffer(8)]],
    constant SimParams& params           [[buffer(9)]],
    uint p                               [[thread_position_in_grid]],
    uint lid                             [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint local_count[27];
    threadgroup uint local_base[27];
    threadgroup int3 s_base_b3[1];

    if (lid < 27u) {
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
        local_base[lid] = 0u;
    }

    bool valid = (p < params.particle_count);
    float4 p_pos = valid ? src_pos[p] : float4(0.0f);
    int3 b3      = valid ? b6_coord(p_pos.xyz) : int3(0);

    if (lid == 0u) {
        s_base_b3[0] = b3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_b3 = s_base_b3[0];
    bool in_local = false;
    uint slot = 0u;
    uint local_rank = 0u;

    if (valid) {
        int3 d = b3 - base_b3 + int3(1);
        if (d.x >= 0 && d.x <= 2 && d.y >= 0 && d.y <= 2 && d.z >= 0 && d.z <= 2) {
            in_local = true;
            slot = uint((d.x * 3 + d.y) * 3 + d.z);
            local_rank = atomic_fetch_add_explicit(&local_count[slot], 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 27u) {
        uint c = atomic_load_explicit(&local_count[lid], memory_order_relaxed);
        if (c > 0u) {
            int dx = int(lid / 9u) - 1;
            int dy = int((lid / 3u) % 3u) - 1;
            int dz = int(lid % 3u) - 1;
            int3 nb = base_b3 + int3(dx, dy, dz);
            if (nb.x >= 0 && nb.x < B6_X && nb.y >= 0 && nb.y < B6_Y && nb.z >= 0 && nb.z < B6_Z) {
                local_base[lid] = atomic_fetch_add_explicit(&b6_write_cursor[b6_index(nb)], c, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        uint dst_idx = in_local
            ? (local_base[slot] + local_rank)
            : atomic_fetch_add_explicit(&b6_write_cursor[b6_index(b3)], 1u, memory_order_relaxed);

        dst_pos[dst_idx] = p_pos;
        dst_vel[dst_idx] = src_vel[p];
        dst_c03[dst_idx] = src_c03[p];
        dst_c47[dst_idx] = src_c47[p];
    }
}
