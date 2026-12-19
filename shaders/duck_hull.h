#pragma once
#include "common.metal"

struct Hull {
    float4 pos_scale;
    half4 vel_spin;
    half4 cs_invs;
};

struct Hulls {
    atomic_uint count;
    Hull hulls[16];
};

inline uint nearby_ducks_precleared(threadgroup Hulls& cache, device const Duck* ducks, uint count,
                                    uint lid, uint threads, float3 center, float radius) {
    if (count <= 1u) return 0u;
    for (uint i = 1u + lid; i < count; i += threads) {
        Duck d = ducks[i];
        float reach = radius + 1.2f * d.scale;
        if (distance_squared(center, d.pos_yaw.xyz) >= reach * reach) continue;
        uint slot = atomic_fetch_add_explicit(&cache.count, 1u, memory_order_relaxed);
        if (slot < 16u) {
            cache.hulls[slot] = {
                float4(d.pos_yaw.xyz, d.scale),
                half4(d.vel_spin),
                half4(half(cos(d.pos_yaw.w)), half(sin(d.pos_yaw.w)), half(1.0f / d.scale), 0.0h)
            };
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return min(16u, atomic_load_explicit(&cache.count, memory_order_relaxed));
}

inline uint nearby_ducks(threadgroup Hulls& cache, device const Duck* ducks, uint count,
                         uint lid, uint threads, float3 center, float radius) {
    if (count <= 1u) return 0u;
    if (lid == 0u) atomic_store_explicit(&cache.count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return nearby_ducks_precleared(cache, ducks, count, lid, threads, center, radius);
}

inline void collide_ducks(thread float3& p, thread float3& v, threadgroup const Hulls& cache,
                          uint count, float ts, bool particle) {
    for (uint i = 0; i < count; ++i) {
        threadgroup const Hull& h = cache.hulls[i];
        float3 rel = p - h.pos_scale.xyz;
        float scale = h.pos_scale.w;
        float c = float(h.cs_invs.x), s = float(h.cs_invs.y), inv_scale = float(h.cs_invs.z);
        float reach = scale * 1.2f + (particle ? 0.65f : 0.9f);
        if (dot(rel, rel) > reach * reach) continue;
        float3 q = float3(rel.x * c - rel.z * s, rel.y + 0.02f * scale, rel.x * s + rel.z * c + 0.05f * scale);
        float3 inv = float3(1.0f / 0.86f, 1.0f / 0.58f, 1.0f / 1.08f) * inv_scale;
        float3 g = q * inv * inv;
        float k = length(q * inv), gl = length(g);
        float sd = k * (k - 1) / max(gl, 1e-4f);
        if (sd >= (particle ? 0.45f : 0.72f)) continue;
        float3 n = gl > 1e-5f ? float3(g.x * c + g.z * s, g.y, g.z * c - g.x * s) / gl : float3(0, 1, 0);
        if (particle) p += n * min(0.45f - sd, 0.9f);
        float4 hvel = float4(h.vel_spin);
        float3 hull = clamp(hvel.xyz + hvel.w * float3(rel.z, 0, -rel.x), -3.6f, 3.6f);
        float vn = dot(v - hull, n);
        if (vn >= 0) continue;
        if (particle) v = (v - hull - 1.15f * vn * n) * (1 - 0.03f * ts) + hull;
        else v = mix(v, (v - hull - vn * n) * (1 - 0.05f * ts) + hull, saturate(1 - sd / 0.72f));
    }
}
