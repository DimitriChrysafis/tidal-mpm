#include "common.metal"

struct DuckVertex {
    float4 position [[position]];
    float3 local;
    float3 eye [[flat]];
    float4 depth_plane [[flat]];
    float3 light [[flat]];
    float3 fill [[flat]];
    float4 up_eps [[flat]];
    float3 color [[flat]];
};

vertex DuckVertex vs_duck(uint vid [[vertex_id]], uint idx [[instance_id]],
                          constant RenderUniforms& u [[buffer(0)]], device const Duck* ducks [[buffer(1)]]) {
    constexpr uint indices[] = {0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
                                3,7,6, 3,6,2, 0,4,7, 0,7,3, 1,2,6, 1,6,5};
    constexpr float3 colors[] = {float3(1, 0.84, 0.07), float3(1, 0.76, 0.12),
                                 float3(0.98, 0.42, 0.34), float3(0.32, 0.88, 0.72)};
    uint i = indices[vid];
    float3 corner = float3((i ^ (i >> 1)) & 1, (i >> 1) & 1, i >> 2) * 2 - 1;
    Duck d = ducks[idx];
    float cy = cos(d.pos_yaw.w), sy = sin(d.pos_yaw.w);
    float cp = cos(d.pitch), sp = sin(d.pitch);
    float cr = cos(d.roll), sr = sin(d.roll);
    float3x3 rot = float3x3(float3(cy, 0, -sy), float3(0, 1, 0), float3(sy, 0, cy))
                 * float3x3(float3(1, 0, 0), float3(0, cp, sp), float3(0, -sp, cp))
                 * float3x3(float3(cr, sr, 0), float3(-sr, cr, 0), float3(0, 0, 1));
    float3x3 inv = transpose(rot);
    float3 q = float3(0, 0.31, -0.01) + corner * float3(0.89, 0.90, 1.33);
    float3 center = d.pos_yaw.xyz;
    float3 row = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float vz = dot(row, center) + u.view[3].z;
    float pixel = 2 * u.texel_size.y * max(-vz, 0.5f) / u.proj[1][1];
    DuckVertex out;
    out.position = u.proj * u.view * float4(center + rot * q * d.scale, 1);
    out.local = q;
    out.eye = inv * (u.camera_pos_time.xyz - center) / d.scale;
    out.depth_plane = float4(inv * row * d.scale, vz);
    out.up_eps = float4(inv[1], max(0.035f, 0.30f * pixel) / d.scale);
    out.light = inv * float3(0.452885, 0.785001, 0.422693);
    out.fill = inv * float3(-0.621088, 0.450790, -0.641123);
    out.color = colors[d.style];
    return out;
}

inline float smooth_union(float a, float b, float k) {
    float h = saturate(0.5f + 0.5f * (b - a) / k);
    return mix(b, a, h) - k * h * (1 - h);
}

inline float ellipsoid(float3 p, float3 radii) {
    float3 v = p / radii;
    float k = length(v);
    return k * (k - 1) / max(length(v / radii), 1e-4f);
}

inline float2 duck_sdf(float3 p) {
    float body = ellipsoid(p - float3(0, -0.02, -0.05), float3(0.76, 0.56, 0.96));
    body = smooth_union(body, length(p - float3(0, 0.72, 0.52)) - 0.48f, 0.18f);
    body = smooth_union(body, ellipsoid(p - float3(0, 0.34, -0.92), float3(0.32, 0.28, 0.42)), 0.16f);
    p.x = abs(p.x);
    body = smooth_union(body, ellipsoid(p - float3(0.64, 0.04, -0.08), float3(0.24, 0.34, 0.56)), 0.12f);
    float beak = smooth_union(ellipsoid(p - float3(0, 0.66, 1.02), float3(0.26, 0.12, 0.30)),
                              ellipsoid(p - float3(0, 0.57, 0.96), float3(0.21, 0.09, 0.24)), 0.05f);
    float eye = length(p - float3(0.26, 0.84, 0.84)) - 0.095f;
    if (eye < min(body, beak)) return float2(eye, 2);
    return beak < body ? float2(beak, 1) : float2(body, 0);
}

inline float3 duck_normal(float3 q) {
    constexpr float3 k = float3(1, -1, -1);
    constexpr float e = 0.0173f;
    return normalize(k * duck_sdf(q + k * e).x + k.yyx * duck_sdf(q + k.yyx * e).x
                   + k.yxy * duck_sdf(q + k.yxy * e).x + k.xxx * duck_sdf(q + k.xxx * e).x);
}

struct DuckPixel {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment DuckPixel fs_duck(DuckVertex in [[stage_in]], constant RenderUniforms& u [[buffer(0)]]) {
    float3 q = in.local, rd = normalize(q - in.eye);
    float2 hit = 0;
    for (int i = 0; i < 24; ++i) {
        hit = duck_sdf(q);
        if (hit.x < in.up_eps.w) break;
        q += rd * hit.x;
        if (any(abs(q - float3(0, 0.31, -0.01)) > float3(0.89, 0.9, 1.33))) discard_fragment();
    }
    if (hit.x > in.up_eps.w * 3) discard_fragment();
    float3 n = hit.y == 2 ? normalize(q - float3(copysign(0.26f, q.x), 0.84, 0.84)) : duck_normal(q);
    float nh = saturate(dot(n, normalize(in.light - rd)));
    float3 albedo = in.color;
    float spec = pow(nh, 48.0f) * 0.55f;
    if (hit.y == 1) {
        albedo = float3(0.98, 0.40, 0.06);
        spec = pow(nh, 64.0f) * 0.65f;
    } else if (hit.y == 2) {
        albedo = float3(0.04, 0.04, 0.06);
        spec = pow(nh, 180.0f) * 1.6f;
    }
    float3 lit = albedo * (float3(0.40, 0.42, 0.45) + float3(1, 0.97, 0.90) * saturate(dot(n, in.light)) * 0.88f
                         + float3(0.55, 0.68, 0.85) * saturate(dot(n, in.fill)) * 0.30f);
    float sky = saturate(dot(in.up_eps.xyz, reflect(rd, n)) * 0.5f + 0.5f);
    float3 env = mix(float3(0.76, 0.82, 0.88), float3(0.60, 0.74, 0.88), sky);
    float3 color = mix(lit, env, 0.08f + 0.24f * pow(saturate(1 + dot(n, rd)), 3.5f)) + spec;
    float z = dot(in.depth_plane, float4(q, 1));
    return {float4(pow(max(color, 0.0f), float3(2.2f)), 1), -u.proj[2][2] - u.proj[3][2] / z};
}
