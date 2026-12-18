#pragma once
#include "shared_types.h"

RiverScene makeRiver(float slope = 10.0f);
void setRiverSlope(RiverScene& scene, float degrees);
void resetPlanks(RiverScene& scene);
uint32_t recycleRate(float sine, uint32_t particles);
