#pragma once
#include "shared_types.h"

RiverScene makeRiver(float slope = 10.0f);
void setRiverSlope(RiverScene& scene, float degrees);
void resetPlanks(RiverScene& scene);
uint32_t recycleRate(float sine, uint32_t particles);

struct DeckRay {
    simd_float3 origin, direction;

    DeckRay(const RiverScene& scene, simd_float3 eye, simd_float3 ray);
    int pick(const RiverScene& scene, bool movable) const;
    bool intersect(simd_float2& point) const;
    static constexpr int mother = PLANK_COUNT;
};

void placePlank(RiverScene& scene, simd_float2 point);
void releasePlank(RiverScene& scene);
