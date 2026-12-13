#include "camera.h"
#include <cmath>
#include <algorithm>

static simd_float4x4 makeLookAtRH(simd_float3 eye, simd_float3 center, simd_float3 up) {
    simd_float3 z = simd_normalize(eye - center);
    simd_float3 x = simd_normalize(simd_cross(up, z));
    simd_float3 y = simd_cross(z, x);

    simd_float4x4 m;
    m.columns[0] = simd_make_float4(x.x, y.x, z.x, 0.0f);
    m.columns[1] = simd_make_float4(x.y, y.y, z.y, 0.0f);
    m.columns[2] = simd_make_float4(x.z, y.z, z.z, 0.0f);
    m.columns[3] = simd_make_float4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1.0f);
    return m;
}

// Right-handed perspective projection into Metal clip space z in [0, 1]
static simd_float4x4 makePerspectiveRH_ZO(float fovY, float aspect, float nearZ, float farZ) {
    float ys = 1.0f / std::tan(fovY * 0.5f);
    float xs = ys / std::max(aspect, 0.1f);
    float zs = farZ / (nearZ - farZ);

    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(xs, 0.0f, 0.0f, 0.0f);
    m.columns[1] = simd_make_float4(0.0f, ys, 0.0f, 0.0f);
    m.columns[2] = simd_make_float4(0.0f, 0.0f, zs, -1.0f);
    m.columns[3] = simd_make_float4(0.0f, 0.0f, nearZ * zs, 0.0f);
    return m;
}

void OrbitCamera::reset(simd_float3 focusTarget) {
    target = focusTarget;
    yaw = 0.62f;
    pitch = -0.34f;
    distance = 175.0f;
    followOffset = simd_make_float3(0.0f, 4.0f, 0.0f);
    rebuildMatrices();
}

void OrbitCamera::setAspect(float width, float height) {
    aspect = std::max(0.1f, width / std::max(1.0f, height));
    proj = makePerspectiveRH_ZO(fovY, aspect, nearZ, farZ);
    invProj = simd_inverse(proj);
}

void OrbitCamera::orbit(float dx, float dy) {
    yaw -= dx * 0.0055f;
    pitch = std::clamp(pitch - dy * 0.0055f, -1.48f, 0.98f);
    rebuildMatrices();
}

void OrbitCamera::pan(float dx, float dy) {
    float scale = distance * 0.0014f;
    simd_float3 right = simd_make_float3(invView.columns[0].x, invView.columns[0].y, invView.columns[0].z);
    simd_float3 up = simd_make_float3(invView.columns[1].x, invView.columns[1].y, invView.columns[1].z);
    simd_float3 delta = (-dx * right + dy * up) * scale;
    target += delta;
    followOffset += delta;
    rebuildMatrices();
}

void OrbitCamera::zoom(float scrollDelta) {
    float factor = std::exp(std::clamp(-scrollDelta, -120.0f, 120.0f) * 0.0028f);
    distance = std::clamp(distance * factor, minDistance, maxDistance);
    rebuildMatrices();
}

void OrbitCamera::moveWASD(float forward, float right, float up, float dt) {
    if (forward == 0.0f && right == 0.0f && up == 0.0f) return;
    float spd = 165.0f * std::min(dt, 0.05f);
    simd_float3 fwd = simd_make_float3(-invView.columns[2].x, 0.0f, -invView.columns[2].z);
    float fl = simd_length(fwd);
    if (fl > 1e-4f) fwd /= fl;
    simd_float3 rgt = simd_make_float3(invView.columns[0].x, 0.0f, invView.columns[0].z);
    float rl = simd_length(rgt);
    if (rl > 1e-4f) rgt /= rl;

    simd_float3 delta = (fwd * forward + rgt * right + simd_make_float3(0.0f, up, 0.0f)) * spd;
    target += delta;
    followOffset += delta;
    rebuildMatrices();
}

void OrbitCamera::update(simd_float3 boatPos, float dt) {
    if (followBoat) {
        simd_float3 desired = boatPos + followOffset;
        float alpha = 1.0f - std::exp(-5.0f * std::min(dt, 0.05f));
        target = simd_mix(target, desired, alpha);
    }
    rebuildMatrices();
}

void OrbitCamera::rebuildMatrices() {
    float cp = std::cos(pitch);
    float sp = std::sin(pitch);
    float cy = std::cos(yaw);
    float sy = std::sin(yaw);

    simd_float3 offset = simd_make_float3(
        distance * cp * sy,
        -distance * sp,
        distance * cp * cy
    );
    position = target + offset;
    position.y = std::max(position.y, -280.0f);
    view = makeLookAtRH(position, target, simd_make_float3(0.0f, 1.0f, 0.0f));
    invView = simd_inverse(view);
    proj = makePerspectiveRH_ZO(fovY, aspect, nearZ, farZ);
    invProj = simd_inverse(proj);
}
