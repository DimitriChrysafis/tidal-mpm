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

inline float3 emit_or_guard_particle(
    uint p,
    device float4* pos_buf,
    device half4* vel_buf,
    device half4* c03_buf,
    device half4* c47_buf,
    constant SimParams& params
) {
    // Newly spawned particles: initial tsunami+sheet (spawn_mode==0) or additive wave wall (spawn_mode==1)
    if (p >= params.old_count) {
        uint count = max(params.particle_count - params.old_count, 1u);
        uint idx   = p - params.old_count;
        uint seed  = params.frame_index + params.wave_seed * 131u + 17u;

        float3 pos;
        float3 vel = float3(0.0f);
        float surge = max(0.5f, params.wave_surge);

        if (params.spawn_mode == 1u) {
            float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 14.0f, POOL_MIN_Z + 0.8f);
            float3 bmax = float3(POOL_MIN_X + 34.0f, POOL_FLOOR_Y + 48.0f, POOL_MAX_Z - 0.8f);
            pos = spawn_box_stratified(idx, count, bmin, bmax, p, seed);
            float h_frac = clamp((pos.y - (POOL_FLOOR_Y + 14.0f)) / 34.0f, 0.0f, 1.0f);
            vel = float3((1.35f + 1.05f * h_frac) * surge, -0.15f, 0.0f);
        } else {
            uint wall_c = (count * 75u) / 100u;
            if (idx < wall_c) {
                float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
                float3 bmax = float3(POOL_MIN_X + 44.0f, POOL_FLOOR_Y + 50.0f, POOL_MAX_Z - 0.8f);
                pos = spawn_box_stratified(idx, wall_c, bmin, bmax, p, seed);
                float h_frac = clamp((pos.y - POOL_FLOOR_Y) / 50.0f, 0.0f, 1.0f);
                vel = float3((1.30f + 1.05f * h_frac) * surge, 0.0f, 0.0f);
            } else {
                uint rem_i = idx - wall_c;
                uint rem_n = max(count - wall_c, 1u);
                float3 bmin = float3(POOL_MIN_X + 44.0f, POOL_FLOOR_Y + 0.8f, POOL_MIN_Z + 0.8f);
                float3 bmax = float3(POOL_MAX_X - 0.8f,  POOL_FLOOR_Y + 4.0f, POOL_MAX_Z - 0.8f);
                pos = spawn_box_stratified(rem_i, rem_n, bmin, bmax, p, seed);
            }
        }

        pos_buf[p] = float4(pos, pack_speed_foam(length(vel), 0.0f));
        vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), 0.0h);
        c03_buf[p] = half4(0.0h);
        c47_buf[p] = half4(0.0h);
        return pos;
    }

    // At MAX_PARTICLES cap, Space recycles a strided slice into a new wave without resetting the pool
    if (params.spawn_mode == 2u) {
        const uint stride = 8u;
        uint target_rem = params.wave_seed % stride;
        if ((p % stride) == target_rem) {
            uint slice_n = max((params.particle_count + stride - 1u) / stride, 1u);
            uint idx = p / stride;
            uint seed = params.frame_index + params.wave_seed * 131u + 29u;
            float3 bmin = float3(POOL_MIN_X + 0.8f, POOL_FLOOR_Y + 18.0f, POOL_MIN_Z + 0.8f);
            float3 bmax = float3(POOL_MIN_X + 34.0f, POOL_FLOOR_Y + 52.0f, POOL_MAX_Z - 0.8f);
            float3 pos = spawn_box_stratified(idx, slice_n, bmin, bmax, p, seed);
            float h_frac = clamp((pos.y - (POOL_FLOOR_Y + 18.0f)) / 34.0f, 0.0f, 1.0f);
            float surge = max(0.5f, params.wave_surge);
            float3 vel = float3((1.35f + 1.05f * h_frac) * surge, -0.15f, 0.0f);
            pos_buf[p] = float4(pos, pack_speed_foam(length(vel), 0.0f));
            vel_buf[p] = half4(half(vel.x), half(vel.y), half(vel.z), 0.0h);
            c03_buf[p] = half4(0.0h);
            c47_buf[p] = half4(0.0h);
            return pos;
        }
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
        pos_buf[p] = float4(pos, pack_speed_foam(0.0f, 0.0f));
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
    device uchar* vis_flag         [[buffer(6)]],
    uint p                         [[thread_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint local_count[27];
    threadgroup int3 s_base_b3[1];

    if (lid < 27u) {
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
    }

    bool valid = (p < params.particle_count);
    int3 b3 = int3(0);
    if (valid) {
        bool spawned = (p >= params.old_count) || (params.spawn_mode == 2u && ((p % 8u) == (params.wave_seed % 8u)));
        float3 pos = emit_or_guard_particle(p, pos_buf, vel_buf, c03_buf, c47_buf, params);
        if (spawned) vis_flag[p] = 1u;
        b3 = b6_coord(pos);
    }

    if (lid == 0u) {
        s_base_b3[0] = b3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_b3 = s_base_b3[0];
    bool in_local = false;
    uint slot = 0u;
    if (valid) {
        int3 d = b3 - base_b3 + int3(1);
        if (d.x >= 0 && d.x <= 2 && d.y >= 0 && d.y <= 2 && d.z >= 0 && d.z <= 2) {
            in_local = true;
            slot = uint((d.x * 3 + d.y) * 3 + d.z);
        } else {
            atomic_fetch_add_explicit(&b6_counts[b6_index(b3)], 1u, memory_order_relaxed);
        }
    }

    for (uint s = 0u; s < 27u; s++) {
        ulong m = (ulong)simd_ballot(valid && in_local && slot == s);
        if (m != 0ul) {
            uint cnt = uint(popcount(m));
            uint first = uint(ctz(m));
            if (lane == first) {
                atomic_fetch_add_explicit(&local_count[s], cnt, memory_order_relaxed);
            }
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

// 2-level threadgroup exclusive scan over NUM_B6_GROUPS (up to 256 groups -> 262,144 bins).
// Writes grand totals into group_meta[num_groups]: (.x=particles, .y=heavy, .z=light, .w=total_active).
kernel void scan_groups(
    device uint4* group_meta   [[buffer(0)]],
    constant SimParams& params [[buffer(1)]],
    uint lid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint num_sg                [[simdgroups_per_threadgroup]]
) {
    threadgroup uint4 sg_totals[32];

    uint ng = (params.num_b6_groups > 0u) ? params.num_b6_groups : NUM_B6_GROUPS;
    uint4 v = (lid < ng) ? group_meta[lid] : uint4(0u);

    uint px = simd_prefix_exclusive_sum(v.x);
    uint py = simd_prefix_exclusive_sum(v.y);
    uint pz = simd_prefix_exclusive_sum(v.z);

    uint tx = simd_sum(v.x);
    uint ty = simd_sum(v.y);
    uint tz = simd_sum(v.z);

    if (lane == 0u) {
        sg_totals[sg] = uint4(tx, ty, tz, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint4 s = (lane < num_sg) ? sg_totals[lane] : uint4(0u);
        uint spx = simd_prefix_exclusive_sum(s.x);
        uint spy = simd_prefix_exclusive_sum(s.y);
        uint spz = simd_prefix_exclusive_sum(s.z);
        uint gx = simd_sum(s.x);
        uint gy = simd_sum(s.y);
        uint gz = simd_sum(s.z);
        if (lane < num_sg) {
            sg_totals[lane] = uint4(spx, spy, spz, 0u);
        }
        if (lane == 0u) {
            group_meta[ng] = uint4(gx, gy, gz, gy + gz);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < ng) {
        uint4 off = sg_totals[sg];
        group_meta[lid] = uint4(off.x + px, off.y + py, off.z + pz, 0u);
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

// Deferred-state SIMD-ballot pre-aggregated scatter:
// Copies ONLY pos (16B) + vis_flag (1B) + perm_idx (4B), eliminating 48B/particle vel/C copy!
kernel void scatter(
    device const float4* src_pos         [[buffer(0)]],
    device float4* dst_pos               [[buffer(1)]],
    device uint* perm_buf                [[buffer(2)]],
    device const uchar* src_vis          [[buffer(3)]],
    device uchar* dst_vis                [[buffer(4)]],
    device atomic_uint* b6_write_cursor  [[buffer(5)]],
    constant SimParams& params           [[buffer(6)]],
    uint p                               [[thread_position_in_grid]],
    uint lid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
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
    uchar  p_vis = valid ? src_vis[p] : 1u;
    int3 b3      = valid ? b6_coord(p_pos.xyz) : int3(0);

    if (lid == 0u) {
        s_base_b3[0] = b3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_b3 = s_base_b3[0];
    bool in_local = false;
    uint slot = 0u;
    if (valid) {
        int3 d = b3 - base_b3 + int3(1);
        if (d.x >= 0 && d.x <= 2 && d.y >= 0 && d.y <= 2 && d.z >= 0 && d.z <= 2) {
            in_local = true;
            slot = uint((d.x * 3 + d.y) * 3 + d.z);
        }
    }

    uint local_rank = 0u;
    ulong lowmask = (lane == 0u) ? 0ul : ((1ul << lane) - 1ul);
    for (uint s = 0u; s < 27u; s++) {
        ulong m = (ulong)simd_ballot(valid && in_local && slot == s);
        if (m != 0ul) {
            uint first = uint(ctz(m));
            uint cnt   = uint(popcount(m));
            uint base  = 0u;
            if (lane == first) {
                base = atomic_fetch_add_explicit(&local_count[s], cnt, memory_order_relaxed);
            }
            base = simd_shuffle(base, first);
            if (valid && in_local && slot == s) {
                local_rank = base + uint(popcount(m & lowmask));
            }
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

    uint dst_idx = in_local ? (local_base[slot] + local_rank) : 0u;
    uint my_bin  = valid ? b6_index(b3) : 0xFFFFFFFFu;
    if (simd_sum(uint(valid && !in_local)) > 0u) {
        for (uint t = 0u; t < 32u; t++) {
            uint kt = simd_shuffle(my_bin, t);
            ulong m = (ulong)simd_ballot(valid && !in_local && my_bin == kt);
            if (m != 0ul) {
                uint first = uint(ctz(m));
                uint cnt   = uint(popcount(m));
                uint chunk = 0u;
                if (lane == t && t == first) {
                    chunk = atomic_fetch_add_explicit(&b6_write_cursor[kt], cnt, memory_order_relaxed);
                }
                chunk = simd_shuffle(chunk, t);
                if (valid && !in_local && my_bin == kt && t == first) {
                    dst_idx = chunk + uint(popcount(m & lowmask));
                }
            }
        }
    }

    if (valid) {
        dst_pos[dst_idx]  = p_pos;
        perm_buf[dst_idx] = p;
        dst_vis[dst_idx]  = p_vis;
    }
}
