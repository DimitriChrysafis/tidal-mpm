#pragma once
#include <simd/simd.h>

simd_float4x4 makePerspectiveRH_ZO(float fovY, float aspect, float nearZ, float farZ);

struct OrbitCamera {
    simd_float3 target;
    float yaw, pitch, distance;
    float minDistance = 28.0f;
    float maxDistance = 900.0f;
    float fovY = 3.14159265f / 4;
    float aspect = 16.0f / 10.0f;
    float nearZ = 0.5f;
    float farZ = 7500.0f;

    simd_float3 position = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd_float4x4 view = matrix_identity_float4x4;
    simd_float4x4 invView = matrix_identity_float4x4;
    simd_float4x4 proj = matrix_identity_float4x4;
    simd_float4x4 invProj = matrix_identity_float4x4;

    OrbitCamera() { reset(); }
    void reset();
    simd_float3 ray(simd_float2 ndc) const;
    void setAspect(float width, float height);
    void orbit(float dx, float dy);
    void pan(float dx, float dy);
    void zoom(float scrollDelta);
    void move(float forward, float right, float up, float dt);
    void rebuildMatrices();
};
