#include "river_sdf.h"

inline uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline uint river_bin(float3 p) {
    uint3 b = uint3(p) / 6u;
    return (b.x * B6_Y + b.y) * B6_Z + b.z;
}

kernel void emit_river(device float4* positions [[buffer(0)]],
                       device half4* velocities [[buffer(1)]],
                       device half4* c03 [[buffer(2)]],
                       device half4* c47 [[buffer(3)]],
                       device atomic_uint* counts [[buffer(4)]],
                       constant SimParams& params [[buffer(5)]],
                       device uchar* visible [[buffer(6)]],
                       device atomic_uint* recycled [[buffer(7)]],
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
        old = positions[p].xyz;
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
    float3 pos = float3(20.5f + u.x * 187, min(r.lip_y + 1.1f + u.y * 8.2f, 241.0f),
                        max(5.0f, r.top_z - 14.5f + u.z * 14.8f));
    float3 v = float3(0, -0.06f, (1.18f + r.sine * 0.35f) * (1 - 0.12f * abs(u.x * 2 - 1)));
    positions[p] = float4(pos, pack_speed_foam(length(v), 0));
    velocities[p] = half4(half3(v), 0);
    c03[p] = c47[p] = half4(0);
    visible[p] = 1;
    // G2P already counted all survivors. Move only the recycled entries.
    if (recycle) atomic_fetch_sub_explicit(counts + river_bin(old), 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(counts + river_bin(pos), 1u, memory_order_relaxed);
}
