#include "river_sdf.h"

inline uint river_bin(float3 p) {
    uint3 b = uint3(p) / 6u;
    return (b.x * B6_Y + b.y) * B6_Z + b.z;
}

kernel void emit_river(device uint2* positions [[buffer(0)]],
                       device uint4* vel_c [[buffer(1)]],
                       device atomic_uint* counts [[buffer(2)]],
                       constant SimParams& params [[buffer(3)]],
                       device atomic_uint* visible [[buffer(4)]],
                       device atomic_uint* recycled [[buffer(5)]],
                       uint id [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constant RiverScene& r = params.river;
    bool steady = params.old_count == params.particle_count;
    uint p = steady ? ((id >> 7) * 2 + (params.frame_index & 1)) * 128 + (id & 127) : id;
    if (!params.max_recycle) p += params.old_count;
    uint seed = (p * 1973u) ^ (params.frame_index * 9277u);
    bool add = p >= params.old_count && p < params.particle_count;
    bool recycle = false;
    float3 old = 0;
    if (p < params.old_count) {
        old = unpack_pos(positions[p]);
        float3 q = deck_point(old, r);
        bool stray = old.y < 4;
        recycle = (q.z > 132 || stray || old.x < 16 || old.x > 212 || (q.y < -1.5f && q.z > -136))
               && (steady || stray || (pcg(seed ^ 26699u ^ 0x9e3779b9u) & 7u) == 0);
    }
    uint total = simd_sum(uint(recycle));
    uint rank = simd_prefix_exclusive_sum(uint(recycle));
    uint base = 0;
    if (lane == 0 && total) base = atomic_fetch_add_explicit(recycled, total, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (!add && (!recycle || base + rank >= params.max_recycle)) return;

    uint x = pcg(seed ^ (add ? 26699u : 0x517cc1b7u)), y = pcg(x), z = pcg(y);
    float3 u = float3(x, y, z) * (1.0f / 4294967296.0f);
    float3 pos, v;
    if (add && (params.emit_mode & 1u) == 1u) {
        float qz = -90.0f + u.z * 78.0f;
        float qy_cap = min(62.0f, max(24.0f, (124.0f + qz * r.sine) / max(r.cosine, 0.5f)));
        float qy_lo = max(12.0f, qy_cap - 24.0f);
        float qy = qy_lo + u.y * (qy_cap - qy_lo);
        pos = float3(36.0f + u.x * 156.0f,
                     FLUME_Y + qy * r.cosine - qz * r.sine,
                     FLUME_Z + qy * r.sine + qz * r.cosine);
        pos = clamp(pos, float3(2.0f), float3(BOX_X - 3, BOX_Y - 3, BOX_Z - 3));
        float v_qy = -2.20f, v_qz = 3.40f;
        v = float3((u.x - 0.5f) * 0.45f,
                   v_qy * r.cosine - v_qz * r.sine,
                   v_qy * r.sine + v_qz * r.cosine);
    } else {
        pos = float3(20.5f + u.x * 187, min(r.lip_y + 1.1f + u.y * 8.2f, 241.0f),
                     max(5.0f, r.top_z - 14.5f + u.z * 14.8f));
        v = float3(0, -0.06f, (1.18f + r.sine * 0.35f) * (1 - 0.12f * abs(u.x * 2 - 1)));
    }
    uint3 qp = quantize_pos(pos, p, params.frame_index ^ 0x51a7c3d1u);
    positions[p] = pack_q(qp, encode_speed9(length(v)));
    vel_c[p] = uint4(as_type<uint>(half2(half(v.x), half(v.y))), uint(as_type<ushort>(half(v.z))), 0u, 0u);
    atomic_fetch_or_explicit(&visible[p >> 5u], 1u << (p & 31u), memory_order_relaxed);
    // G2P already counted all survivors. Move only the recycled entries (unless histogram_all runs next).
    if ((params.emit_mode & 2u) == 0u) {
        if (recycle) atomic_fetch_sub_explicit(counts + river_bin(old), 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + river_bin(float3(qp) * (1.0f / 1024.0f)), 1u, memory_order_relaxed);
    }
}

kernel void recycle_fixup(device uint2* positions [[buffer(0)]],
                          device uint4* vel_c [[buffer(1)]],
                          device atomic_uint* counts [[buffer(2)]],
                          constant SimParams& params [[buffer(3)]],
                          device atomic_uint* visible [[buffer(4)]],
                          device atomic_uint* recycled [[buffer(5)]],
                          device const uint4* active_bins [[buffer(6)]],
                          device const uint* recycle_bins [[buffer(7)]],
                          uint wg_id [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint n_rb = min(recycle_bins[0], recycle_bins[3]);
    if (wg_id >= n_rb || params.max_recycle == 0u) return;
    uint e = recycle_bins[4u + wg_id];
    uint4 ab = active_bins[e];
    uint2 range = uint2(ab.y, ab.z);
    if (range.x >= range.y) return;

    constant RiverScene& r = params.river;
    uint n_iters = (range.y - range.x + 127u) >> 7u;
    for (uint it = 0u; it < n_iters; it++) {
        uint p = range.x + (it << 7u) + lid;
        bool valid = p < range.y;
        bool recycle = false;
        float3 old = 0;
        if (valid) {
            old = unpack_pos(positions[p]);
            float3 q = deck_point(old, r);
            bool stray = old.y < 4.0f;
            recycle = (q.z > 132.0f || stray || old.x < 16.0f || old.x > 212.0f || (q.y < -1.5f && q.z > -136.0f));
        }
        uint total = simd_sum(uint(recycle));
        uint rank = simd_prefix_exclusive_sum(uint(recycle));
        uint base = 0;
        if (lane == 0u && total > 0u) {
            if (atomic_load_explicit(recycled, memory_order_relaxed) < params.max_recycle) {
                base = atomic_fetch_add_explicit(recycled, total, memory_order_relaxed);
            } else {
                base = params.max_recycle;
            }
        }
        base = simd_broadcast_first(base);

        bool did_recycle = false;
        uint old_bin = 0xFFFFFFFFu;
        uint new_bin = 0xFFFFFFFFu;
        if (recycle && base + rank < params.max_recycle) {
            uint seed = (p * 1973u) ^ (params.frame_index * 9277u);
            uint x = pcg(seed ^ 0x517cc1b7u), y = pcg(x), z = pcg(y);
            float3 u = float3(x, y, z) * (1.0f / 4294967296.0f);
            float3 pos = float3(20.5f + u.x * 187.0f, min(r.lip_y + 1.1f + u.y * 8.2f, 241.0f),
                                max(5.0f, r.top_z - 14.5f + u.z * 14.8f));
            float3 v = float3(0, -0.06f, (1.18f + r.sine * 0.35f) * (1.0f - 0.12f * abs(u.x * 2.0f - 1.0f)));
            uint3 qp = quantize_pos(pos, p, params.frame_index ^ 0x51a7c3d1u);
            old_bin = river_bin(old);
            new_bin = river_bin(float3(qp) * (1.0f / 1024.0f));
            positions[p] = pack_q(qp, encode_speed9(length(v)));
            vel_c[p] = uint4(as_type<uint>(half2(half(v.x), half(v.y))), uint(as_type<ushort>(half(v.z))), 0u, 0u);
            atomic_fetch_or_explicit(&visible[p >> 5u], 1u << (p & 31u), memory_order_relaxed);
            did_recycle = (old_bin != new_bin);
        }

        uint ob0 = simd_min(did_recycle ? old_bin : 0xFFFFFFFFu);
        bool om0 = did_recycle && (old_bin == ob0);
        uint ocnt0 = simd_sum(uint(om0));
        if (lane == 0u && ob0 != 0xFFFFFFFFu) atomic_fetch_sub_explicit(counts + ob0, ocnt0, memory_order_relaxed);

        bool orem1 = did_recycle && !om0;
        uint ob1 = simd_min(orem1 ? old_bin : 0xFFFFFFFFu);
        bool om1 = orem1 && (old_bin == ob1);
        uint ocnt1 = simd_sum(uint(om1));
        if (lane == 0u && ob1 != 0xFFFFFFFFu) atomic_fetch_sub_explicit(counts + ob1, ocnt1, memory_order_relaxed);

        if (orem1 && !om1) atomic_fetch_sub_explicit(counts + old_bin, 1u, memory_order_relaxed);

        uint nb0 = simd_min(did_recycle ? new_bin : 0xFFFFFFFFu);
        bool nm0 = did_recycle && (new_bin == nb0);
        uint ncnt0 = simd_sum(uint(nm0));
        if (lane == 0u && nb0 != 0xFFFFFFFFu) atomic_fetch_add_explicit(counts + nb0, ncnt0, memory_order_relaxed);

        bool nrem1 = did_recycle && !nm0;
        uint nb1 = simd_min(nrem1 ? new_bin : 0xFFFFFFFFu);
        bool nm1 = nrem1 && (new_bin == nb1);
        uint ncnt1 = simd_sum(uint(nm1));
        if (lane == 0u && nb1 != 0xFFFFFFFFu) atomic_fetch_add_explicit(counts + nb1, ncnt1, memory_order_relaxed);

        if (nrem1 && !nm1) atomic_fetch_add_explicit(counts + new_bin, 1u, memory_order_relaxed);
    }
}
