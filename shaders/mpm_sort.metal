#include "common.metal"

#ifndef P2G_MAX_CHUNK
#define P2G_MAX_CHUNK 3072u
#endif
constant uint B6_HEAVY_THRESHOLD = 512u;
constant uint B6_MAX_CHUNK = P2G_MAX_CHUNK;

inline uint b6_chunks(uint cnt) {
    return (cnt < B6_HEAVY_THRESHOLD) ? 0u : ((cnt + B6_MAX_CHUNK - 1u) / B6_MAX_CHUNK);
}

inline uint pack_bin_origin(uint bin) {
    uint bz = bin % B6_Z;
    uint rem = bin / B6_Z;
    uint by = rem % B6_Y;
    uint bx = rem / B6_Y;
    return ((bx * 6u) << 20u) | ((by * 6u) << 10u) | (bz * 6u);
}

inline int3 b6_coord(uint3 q) {
    int3 c = clamp(int3(q >> 10u), int3(0), int3(BOX_X - 1, BOX_Y - 1, BOX_Z - 1));
    return int3((uint3(c) * 10923u) >> 16u);
}

inline uint b6_index(int3 b) {
    return uint((b.x * B6_Y + b.y) * B6_Z + b.z);
}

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

    uint n_bins = NUM_B6;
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

    uint h_sum = b6_chunks(c0) + b6_chunks(c1) + b6_chunks(c2) + b6_chunks(c3);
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
            group_meta[gid] = uint4(p_grand, h_grand, l_grand, p_grand > 0u ? 1u : 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thread_p_off = sg_totals[sg].x + sg_p_prefix;
    if (base + 0u < n_bins) b6_offsets[base + 0u] = thread_p_off + s0;
    if (base + 1u < n_bins) b6_offsets[base + 1u] = thread_p_off + s1;
    if (base + 2u < n_bins) b6_offsets[base + 2u] = thread_p_off + s2;
    if (base + 3u < n_bins) b6_offsets[base + 3u] = thread_p_off + s3;
}

inline void emit_chunks(device uint4* active_bins, uint b, uint start, uint cnt, uint ch, uint slot) {
    uint origin = pack_bin_origin(b);
    if (ch == 1u) {
        active_bins[slot] = uint4(b, start, start + cnt, origin);
        return;
    }
    uint width = cnt / ch;
    uint rem = cnt % ch;
    uint cs = start;
    for (uint k = 1u; k <= ch; k++) {
        uint ce = start + width * k + (rem * k) / ch;
        active_bins[slot + k - 1u] = uint4(b, cs, ce, origin);
        cs = ce;
    }
}

kernel void finalize_bins(
    device uint* b6_counts         [[buffer(0)]],
    device const uint* b6_offsets  [[buffer(1)]],
    device const uint4* group_meta [[buffer(2)]],
    device uint* b6_write_cursor   [[buffer(3)]],
    device uint4* active_bins      [[buffer(4)]],
    device uint* b6_ind            [[buffer(5)]],
    constant SimParams& params     [[buffer(6)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint num_sg                    [[simdgroups_per_threadgroup]]
) {
    threadgroup uint2 sg_hl[32];
    threadgroup uint3 sg_gs[32];
    threadgroup uint3 sg_total;
    threadgroup uint3 wg_base;
    threadgroup uint4 wg_gs;

    uint3 acc = uint3(0u);
    for (uint g_base = 0u; g_base < NUM_B6_GROUPS; g_base += 256u) {
        uint g = g_base + lid;
        uint4 v = (g < NUM_B6_GROUPS) ? group_meta[g] : uint4(0u);
        uint px = simd_prefix_exclusive_sum(v.x);
        uint py = simd_prefix_exclusive_sum(v.y);
        uint pz = simd_prefix_exclusive_sum(v.z);
        uint sx = simd_sum(v.x);
        uint sy = simd_sum(v.y);
        uint sz = simd_sum(v.z);
        if (lane == 0u) sg_gs[sg] = uint3(sx, sy, sz);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint3 sv = (lane < num_sg) ? sg_gs[lane] : uint3(0u);
            uint spx = simd_prefix_exclusive_sum(sv.x);
            uint spy = simd_prefix_exclusive_sum(sv.y);
            uint spz = simd_prefix_exclusive_sum(sv.z);
            uint tx = simd_sum(sv.x);
            uint ty = simd_sum(sv.y);
            uint tz = simd_sum(sv.z);
            if (lane < num_sg) sg_gs[lane] = uint3(spx, spy, spz);
            if (lane == 0u) sg_total = uint3(tx, ty, tz);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == gid) {
            wg_gs = v;
            wg_base = acc + sg_gs[sg] + uint3(px, py, pz);
        }
        acc += sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint4 gs = wg_gs;
    uint p_base = wg_base.x;
    uint h_base = wg_base.y;
    uint l_base = acc.y + wg_base.z;

    if (gid == 0u && lid == 0u) {
        uint n = acc.y + acc.z;
        uint n4 = (n + 3u) >> 2u;
        b6_ind[0] = n;
        b6_ind[1] = 1u;
        b6_ind[2] = 1u;
        b6_ind[3] = n;
        b6_ind[4] = n4;
        b6_ind[5] = 1u;
        b6_ind[6] = 1u;
        b6_ind[7] = 0u;
    }
    if (gs.w == 0u) return;

    uint n_bins = NUM_B6;
    uint base   = gid * 1024u + lid * 4u;

    uint c[4], h[4], l[4];
    uint h_sum = 0u, l_sum = 0u;
    for (uint k = 0u; k < 4u; k++) {
        uint ck = (base + k < n_bins) ? b6_counts[base + k] : 0u;
        c[k] = ck;
        h[k] = b6_chunks(ck);
        l[k] = uint(ck > 0u && ck < B6_HEAVY_THRESHOLD);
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

    uint h_cursor = h_base + sg_hl[sg].x + sg_h_pref;
    uint l_cursor = l_base + sg_hl[sg].y + sg_l_pref;

    for (uint k = 0u; k < 4u; k++) {
        uint idx = base + k;
        if (idx >= n_bins) break;

        uint cnt   = c[k];
        uint start = p_base + b6_offsets[idx];
        b6_write_cursor[idx] = start;
        b6_counts[idx]       = 0u;

        if (h[k] != 0u) {
            emit_chunks(active_bins, idx, start, cnt, h[k], h_cursor);
            h_cursor += h[k];
        } else if (l[k] != 0u) {
            active_bins[l_cursor++] = uint4(idx, start, start + cnt, pack_bin_origin(idx));
        }
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void scatter(
    device const uint2* src_pos         [[buffer(0)]],
    device uint2* dst_pos               [[buffer(1)]],
    device uint* perm_buf               [[buffer(2)]],
    device const uint* src_vis          [[buffer(3)]],
    device atomic_uint* dst_vis         [[buffer(4)]],
    device atomic_uint* b6_write_cursor [[buffer(5)]],
    constant SimParams& params          [[buffer(6)]],
    uint p                              [[thread_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint local_count[27];
    threadgroup uint local_base[27];
    threadgroup int3 s_base_b3[1];

    if (lid < 27u) {
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
    }

    bool valid = (p < params.particle_count);
    uint2 p_pos = valid ? src_pos[p] : uint2(0u);
    bool p_vis = valid ? (((src_vis[p >> 5u] >> (p & 31u)) & 1u) != 0u) : false;
    int3 b3     = valid ? b6_coord(unpack_q(p_pos)) : int3(0);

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
    uint lowmask = (1u << lane) - 1u;
    bool is13 = valid && in_local && slot == 13u;
    uint m13 = uint(simd_vote::vote_t(simd_ballot(is13)));
    if (m13 != 0u) {
        uint leader13 = uint(ctz(m13));
        uint base13 = 0u;
        if (lane == leader13) {
            base13 = atomic_fetch_add_explicit(&local_count[13], uint(popcount(m13)), memory_order_relaxed);
        }
        base13 = simd_broadcast(base13, leader13);
        if (is13) {
            local_rank = base13 + uint(popcount(m13 & lowmask));
        }
    }
    bool loc_rem = valid && in_local && slot != 13u;
    uint rem = uint(simd_vote::vote_t(simd_ballot(loc_rem)));
    while (rem != 0u) {
        uint leader = uint(ctz(rem));
        uint s = simd_broadcast(slot, leader);
        uint m = uint(simd_vote::vote_t(simd_ballot(loc_rem && slot == s)));
        uint cnt = uint(popcount(m));
        uint base = 0u;
        if (lane == leader) {
            base = atomic_fetch_add_explicit(&local_count[s], cnt, memory_order_relaxed);
        }
        base = simd_broadcast(base, leader);
        if (loc_rem && slot == s) {
            local_rank = base + uint(popcount(m & lowmask));
        }
        rem &= ~m;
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
    bool out_rem = valid && !in_local;
    uint my_bin = out_rem ? b6_index(b3) : 0xFFFFFFFFu;
    uint b0 = simd_min(my_bin);
    if (b0 != 0xFFFFFFFFu) {
        bool m0 = out_rem && (my_bin == b0);
        uint mask0 = uint(simd_vote::vote_t(simd_ballot(m0)));
        uint cnt0 = uint(popcount(mask0));
        uint chunk0 = 0u;
        if (lane == 0u) chunk0 = atomic_fetch_add_explicit(&b6_write_cursor[b0], cnt0, memory_order_relaxed);
        chunk0 = simd_broadcast_first(chunk0);
        if (m0) dst_idx = chunk0 + uint(popcount(mask0 & lowmask));
        out_rem = out_rem && !m0;
        my_bin = out_rem ? my_bin : 0xFFFFFFFFu;
        uint b1 = simd_min(my_bin);
        if (b1 != 0xFFFFFFFFu) {
            bool m1 = out_rem && (my_bin == b1);
            uint mask1 = uint(simd_vote::vote_t(simd_ballot(m1)));
            uint cnt1 = uint(popcount(mask1));
            uint chunk1 = 0u;
            if (lane == 0u) chunk1 = atomic_fetch_add_explicit(&b6_write_cursor[b1], cnt1, memory_order_relaxed);
            chunk1 = simd_broadcast_first(chunk1);
            if (m1) dst_idx = chunk1 + uint(popcount(mask1 & lowmask));
            out_rem = out_rem && !m1;
            if (out_rem) dst_idx = atomic_fetch_add_explicit(&b6_write_cursor[my_bin], 1u, memory_order_relaxed);
        }
    }

    if (valid) {
        dst_pos[dst_idx]  = p_pos;
        perm_buf[dst_idx] = p;
        if (p_vis) {
            atomic_fetch_or_explicit(&dst_vis[dst_idx >> 5u], 1u << (dst_idx & 31u), memory_order_relaxed);
        }
    }
}

kernel void histogram_all(
    device const uint2* pos_buf   [[buffer(0)]],
    device atomic_uint* b6_counts [[buffer(1)]],
    constant SimParams& params    [[buffer(2)]],
    uint p                        [[thread_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    bool valid = (p < params.particle_count);
    uint my_bin = valid ? b6_index(b6_coord(unpack_q(pos_buf[p]))) : 0xFFFFFFFFu;

    uint b0 = simd_min(my_bin);
    bool m0 = valid && (my_bin == b0);
    uint c0 = simd_sum(uint(m0));
    if (lane == 0u && b0 != 0xFFFFFFFFu) atomic_fetch_add_explicit(&b6_counts[b0], c0, memory_order_relaxed);

    bool r1 = valid && !m0;
    uint b1 = simd_min(r1 ? my_bin : 0xFFFFFFFFu);
    bool m1 = r1 && (my_bin == b1);
    uint c1 = simd_sum(uint(m1));
    if (lane == 0u && b1 != 0xFFFFFFFFu) atomic_fetch_add_explicit(&b6_counts[b1], c1, memory_order_relaxed);

    bool r2 = r1 && !m1;
    uint b2 = simd_min(r2 ? my_bin : 0xFFFFFFFFu);
    bool m2 = r2 && (my_bin == b2);
    uint c2 = simd_sum(uint(m2));
    if (lane == 0u && b2 != 0xFFFFFFFFu) atomic_fetch_add_explicit(&b6_counts[b2], c2, memory_order_relaxed);

    if (r2 && !m2) atomic_fetch_add_explicit(&b6_counts[my_bin], 1u, memory_order_relaxed);
}
