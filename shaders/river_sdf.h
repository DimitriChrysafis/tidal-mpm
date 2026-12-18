#pragma once
#include "common.metal"

inline uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float3 deck_dir(float3 p, constant RiverScene& r) {
    return float3(p.x, p.y * r.cosine + p.z * r.sine, p.z * r.cosine - p.y * r.sine);
}

inline float3 deck_point(float3 p, constant RiverScene& r) {
    return deck_dir(p - float3(0, FLUME_Y, FLUME_Z), r);
}

inline float3 world_dir(float3 q, constant RiverScene& r) {
    return float3(q.x, q.y * r.cosine - q.z * r.sine, q.z * r.cosine + q.y * r.sine);
}

inline float3 obstacle_velocity(float3 p, constant RiverScene& r) {
    if (r.selected >= 0 && dot(r.velocity.xyz, r.velocity.xyz) > 1e-4f) {
        float3 center = r.boxes[r.selected].center_radius.xyz;
        center = world_dir(float3(center.x, 0, center.z), r) + float3(0, FLUME_Y + 14.5f, FLUME_Z);
        if (distance_squared(center, p) < 48 * 48) return r.velocity.xyz;
    }
    return float3(0);
}

// One lane per rounded box. Each SIMD group shares a conservative tile mask.
inline uint river_mask(float3 center, float radius, uint lane, constant RiverScene& r) {
    uint bit = 0;
    if (lane < RIVER_BOX_COUNT) {
        RiverBox box = r.boxes[lane];
        float3 p = lane < WATERFALL_START ? deck_point(center, r) : center;
        float3 gap = abs(p - box.center_radius.xyz) - box.extent_tone.xyz;
        if (max3(gap.x, gap.y, gap.z) < radius + box.center_radius.w) bit = 1u << lane;
    }
    return simd_or(bit);
}

inline float3 box_normal(float3 p, float3 extent) {
    float3 d = abs(p) - extent;
    float3 n = max(d, 0.0f);
    if (dot(n, n) > 1e-12f) return copysign(normalize(n), p);
    float3 axis = d.x >= max(d.y, d.z) ? float3(1, 0, 0) :
                  d.y >= d.z ? float3(0, 1, 0) : float3(0, 0, 1);
    return copysign(axis, p);
}

inline float4 river_hit(float3 p, float3 q, uint mask, float limit, constant RiverScene& r) {
    float best = limit, second = limit + 0.5f;
    float3 n = float3(0, 1, 0), other = n;
    while (mask) {
        uint i = ctz(mask);
        mask &= mask - 1u;
        RiverBox box = r.boxes[i];
        float3 offset = (i < WATERFALL_START ? q : p) - box.center_radius.xyz;
        float3 ext = box.extent_tone.xyz;
        float3 gap = abs(offset) - ext;
        if (max3(gap.x, gap.y, gap.z) >= second + box.center_radius.w) continue;
        float d = sd_box(offset, ext) - box.center_radius.w;
        if (d >= second) continue;
        float3 normal = box_normal(offset, ext);
        if (i < WATERFALL_START) normal = world_dir(normal, r);
        if (d < best) {
            if (best < limit) {
                second = best;
                other = n;
            }
            best = d;
            n = normal;
        } else {
            second = d;
            other = normal;
        }
    }
    if (second - best < 0.5f) {
        float3 blended = mix(n, other, 0.5f * (1.0f - smoothstep(0.0f, 0.5f, second - best)));
        if (dot(blended, blended) > 1e-8f) n = normalize(blended);
    }
    return float4(n, best);
}
