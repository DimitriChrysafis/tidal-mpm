#include "river_scene.h"
#include <algorithm>
#include <cmath>

void resetPlanks(RiverScene& scene) {
    constexpr float layout[PLANK_COUNT][3] = {
        {34, -58, 0}, {66, -58, 1}, {162, 6, 1}, {194, 6, 0},
        {110, 14, 2}, {48, 70, 2}, {118, 82, 0}, {178, 94, 1}
    };
    for (int i = 0; i < PLANK_COUNT; ++i) {
        scene.boxes[i] = {{layout[i][0], 14.5f, layout[i][1], 0.32f},
                          {15.68f, 14.18f, 4.18f, layout[i][2]}};
    }
    releasePlank(scene);
}

void setRiverSlope(RiverScene& scene, float degrees) {
    scene.slope = std::clamp(degrees, 0.0f, 50.0f);
    float angle = scene.slope * (float(M_PI) / 180.0f);
    scene.cosine = std::cos(angle);
    scene.sine = std::sin(angle);
    float top = FLUME_Y + 138 * scene.sine;
    float z = scene.top_z = FLUME_Z - 138 * scene.cosine;
    float lip = scene.lip_y = std::min(top + 76, 228.0f);
    float low = top - 6.4f;
    scene.boxes[11] = {{FLUME_X, (low + lip) * 0.5f, z - 12, 0.5f},
                       {98.4f, (lip - low) * 0.5f - 0.5f, 13, 0}};
    scene.boxes[12] = {{FLUME_X, lip + 3.6f, z - 21, 0.4f}, {98.4f, 3.6f, 4.5f, 0}};
    for (int i = 0; i < 2; ++i) {
        float x = FLUME_X + (i ? 97.4f : -97.4f);
        scene.boxes[13 + i] = {{x, lip + 3.5f, z - 11.8f, 0.25f}, {1.2f, 3.5f, 13.4f, 1}};
    }
}

RiverScene makeRiver(float slope) {
    RiverScene scene = {};
    resetPlanks(scene);
    scene.boxes[8] = {{FLUME_X, -3.2f, 0, 0.4f}, {97, 3.2f, 138, 0}};
    for (int i = 0; i < 2; ++i) {
        float x = FLUME_X + (i ? 97.4f : -97.4f);
        scene.boxes[9 + i] = {{x, 0.45f, 0, 0.25f}, {1.2f, 1.15f, 138.4f, 1}};
    }
    setRiverSlope(scene, slope);
    return scene;
}

uint32_t recycleRate(float sine, uint32_t particles) {
    float speed = 0.93f * (1.75f + 2.1f * sine);
    if (sine > 0) {
        constexpr float drag = 0.0237f;
        float terminal = 0.34f * sine / drag;
        float time = 256 / std::max(speed, 0.5f * terminal);
        for (int i = 0; i < 6; ++i) {
            float decay = std::exp(-drag * time);
            time -= (terminal * time + (speed - terminal) * (1 - decay) / drag - 256)
                  / (terminal + (speed - terminal) * decay);
        }
        speed = std::min(256 / std::max(time, 0.001f), 4.2f);
    }
    return std::max(10500u, uint32_t(std::ceil(1.15f * particles * 0.4f * speed / 256)));
}

static simd_float3 deckDirection(const RiverScene& r, simd_float3 v) {
    return {v.x, v.y * r.cosine + v.z * r.sine, v.z * r.cosine - v.y * r.sine};
}

DeckRay::DeckRay(const RiverScene& r, simd_float3 eye, simd_float3 ray) {
    origin = deckDirection(r, eye - simd_make_float3(0, FLUME_Y, FLUME_Z));
    direction = deckDirection(r, simd_normalize(ray));
}

int DeckRay::pick(const RiverScene& r, bool movable) const {
    simd_float3 center = deckDirection(r, simd_float3{FLUME_X, r.lip_y + 19.8f - FLUME_Y, r.top_z - 21 - FLUME_Z});
    simd_float3 oc = origin - center;
    float b = simd_dot(oc, direction);
    float disc = b * b - simd_dot(oc, oc) + 17 * 17;
    float best = 1e9f;
    int hit = -1;
    if (disc >= 0 && -b + std::sqrt(disc) > 0) {
        best = -b - std::sqrt(disc);
        if (best < 0) best = -b + std::sqrt(disc);
        hit = mother;
    }
    if (!movable) return hit;
    simd_float3 inv;
    for (int a = 0; a < 3; ++a) inv[a] = std::abs(direction[a]) > 1e-6f ? 1 / direction[a] : 1e9f;
    for (int i = 0; i < PLANK_COUNT; ++i) {
        const RiverBox& box = r.boxes[i];
        simd_float3 delta = box.center_radius.xyz - origin;
        simd_float3 extent = box.extent_tone.xyz + box.center_radius.w + 1.4f;
        simd_float3 t0 = (delta - extent) * inv, t1 = (delta + extent) * inv;
        float near = simd_reduce_max(simd_min(t0, t1));
        float far = simd_reduce_min(simd_max(t0, t1));
        float t = near > 0 ? near : far;
        if (far >= near && t > 0 && t < best) {
            hit = i;
            best = t;
        }
    }
    return hit;
}

bool DeckRay::intersect(simd_float2& point) const {
    if (std::abs(direction.y) < 1e-4f) return false;
    float t = (14.5f - origin.y) / direction.y;
    if (t <= 0) return false;
    point = origin.xz + direction.xz * t;
    return true;
}

void placePlank(RiverScene& r, simd_float2 raw) {
    int i = r.selected;
    if (i < 0 || i >= PLANK_COUNT) return;
    auto& box = r.boxes[i].center_radius;
    simd_float2 point = raw;
    float best = 14;
    bool snapped = false;
    auto trySnap = [&](simd_float2 target, float factor) {
        float dist = simd_distance(raw, target);
        if (dist < best * factor) {
            point = target;
            best = dist;
            snapped = true;
        }
    };
    for (int j = 0; j < PLANK_COUNT; ++j) {
        if (i == j) continue;
        simd_float2 other = r.boxes[j].center_radius.xz;
        if (std::abs(raw.y - other.y) < 11.5f) {
            trySnap(simd_float2{other.x + 32, other.y}, 1);
            trySnap(simd_float2{other.x - 32, other.y}, 1);
        }
        if (std::abs(raw.x - other.x) < 8) {
            trySnap(simd_float2{other.x, other.y - 9}, 0.85f);
            trySnap(simd_float2{other.x, other.y + 9}, 0.85f);
        }
    }
    if (!snapped) {
        if (point.x < 40) point.x = 34;
        if (point.x > 188) point.x = 194;
    }
    auto constrain = [&]() {
        point.x = std::clamp(point.x, 34.0f, 194.0f);
        point.y = std::clamp(point.y, -103.5f, 115.5f);
    };
    constrain();
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < PLANK_COUNT; ++j) {
            if (i == j) continue;
            simd_float2 d = point - r.boxes[j].center_radius.xz;
            float dx = 32 - std::abs(d.x), dz = 9 - std::abs(d.y);
            if (dx <= 0.05f || dz <= 0.05f) continue;
            if (dx < dz) point.x += std::copysign(dx, d.x);
            else point.y += std::copysign(dz, d.y);
        }
        constrain();
    }
    uint32_t mask = 0;
    for (int j = 0; j < PLANK_COUNT; ++j) {
        if (i == j) continue;
        simd_float2 d = simd_abs(point - r.boxes[j].center_radius.xz);
        if (d.x < 31.95f && d.y < 8.95f) return;
        if ((d.y < 0.25f && std::abs(d.x - 32) < 0.35f) || (d.x < 0.25f && std::abs(d.y - 9) < 0.35f))
            mask |= (1u << i) | (1u << j);
    }
    r.snapped = mask;
    simd_float2 delta = point - box.xz;
    box.xz = point;
    simd_float4 v = {delta.x, -delta.y * r.sine, delta.y * r.cosine, 0};
    r.velocity = simd_clamp(v * 0.55f, -2.6f, 2.6f);
}

void releasePlank(RiverScene& r) {
    r.selected = r.hovered = -1;
    r.snapped = 0;
    r.velocity = {};
}
