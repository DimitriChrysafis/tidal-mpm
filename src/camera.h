#pragma once
#include <simd/simd.h>

struct OrbitCamera {
    simd_float3 target = simd_make_float3(108.0f, 52.0f, 150.0f);
    float yaw = 0.56f;
    float pitch = -0.34f;
    float distance = 195.0f;
    float minDistance = 24.0f;
    float maxDistance = 580.0f;
    float fovY = 45.0f * (3.14159265f / 180.0f);
    float aspect = 16.0f / 10.0f;
    float nearZ = 0.25f;
    float farZ = 4000.0f;

    bool followBoat = true;
    simd_float3 followOffset = simd_make_float3(0.0f, 4.0f, 0.0f);

    simd_float3 position = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd_float4x4 view = matrix_identity_float4x4;
    simd_float4x4 invView = matrix_identity_float4x4;
    simd_float4x4 proj = matrix_identity_float4x4;
    simd_float4x4 invProj = matrix_identity_float4x4;

    void reset(simd_float3 focusTarget);
    void setAspect(float width, float height);
    void orbit(float dx, float dy);
    void pan(float dx, float dy);
    void zoom(float scrollDelta);
    void moveWASD(float forward, float right, float up, float dt);
    void update(simd_float3 boatPos, float dt);
    void rebuildMatrices();
};
