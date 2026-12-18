#pragma once
#include "common.metal"

struct Hull {
    float3 pos;
    float4 velocity;
    float3 rotation_scale;
};

struct Hulls {
    atomic_uint count;
    Hull hulls[16];
};

inline uint nearby_ducks(threadgroup Hulls& cache, device const Duck* ducks, uint count,
                         uint lid, uint threads, float3 center, float radius) {
    if (lid == 0) atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 1 + lid; i < count; i += threads) {
        Duck d = ducks[i];
        float reach = radius + 1.2f * d.scale;
        if (distance_squared(center, d.pos_yaw.xyz) >= reach * reach) continue;
        uint slot = atomic_fetch_add_explicit(&cache.count, 1u, memory_order_relaxed);
        if (slot < 16) {
            cache.hulls[slot] = {d.pos_yaw.xyz, d.vel_spin, float3(cos(d.pos_yaw.w), sin(d.pos_yaw.w), d.scale)};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return min(16u, atomic_load_explicit(&cache.count, memory_order_relaxed));
}

inline void collide_ducks(thread float3& p, thread float3& v, threadgroup const Hulls& cache,
                          uint count, float ts, bool particle) {
    for (uint i = 0; i < count; ++i) {
        threadgroup const Hull& h = cache.hulls[i];
        float3 rel = p - h.pos;
        float c = h.rotation_scale.x, s = h.rotation_scale.y, scale = h.rotation_scale.z;
        float reach = scale * 1.2f + (particle ? 0.65f : 0.9f);
        if (dot(rel, rel) > reach * reach) continue;
        float3 q = float3(rel.x * c - rel.z * s, rel.y + 0.02f * scale, rel.x * s + rel.z * c + 0.05f * scale);
        float3 inv = 1 / (float3(0.86, 0.58, 1.08) * scale);
        float3 g = q * inv * inv;
        float k = length(q * inv), gl = length(g);
        float sd = k * (k - 1) / max(gl, 1e-4f);
        if (sd >= (particle ? 0.45f : 0.72f)) continue;
        float3 n = gl > 1e-5f ? float3(g.x * c + g.z * s, g.y, g.z * c - g.x * s) / gl : float3(0, 1, 0);
        if (particle) p += n * min(0.45f - sd, 0.9f);
        float3 hull = clamp(h.velocity.xyz + h.velocity.w * float3(rel.z, 0, -rel.x), -3.6f, 3.6f);
        float vn = dot(v - hull, n);
        if (vn >= 0) continue;
        if (particle) v = (v - hull - 1.15f * vn * n) * (1 - 0.03f * ts) + hull;
        else v = mix(v, (v - hull - vn * n) * (1 - 0.05f * ts) + hull, saturate(1 - sd / 0.72f));
    }
}
