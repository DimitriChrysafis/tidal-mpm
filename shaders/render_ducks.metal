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

vertex float4 vs_duck_restore(uint vid [[vertex_id]], uint idx [[instance_id]],
                              constant RenderUniforms& u [[buffer(0)]],
                              device const Duck* ducks [[buffer(1)]]) {
    constexpr uint indices[] = {0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
                                3,7,6, 3,6,2, 0,4,7, 0,7,3, 1,2,6, 1,6,5};
    uint i = indices[vid];
    float3 corner = float3((i ^ (i >> 1)) & 1, (i >> 1) & 1, i >> 2) * 2.0f - 1.0f;
    Duck d = ducks[idx];
    float cy = cos(d.pos_yaw.w), sy = sin(d.pos_yaw.w);
    float cp = cos(d.pitch), sp = sin(d.pitch);
    float cr = cos(d.roll), sr = sin(d.roll);
    float3x3 rot = float3x3(float3(cy, 0, -sy), float3(0, 1, 0), float3(sy, 0, cy))
                 * float3x3(float3(1, 0, 0), float3(0, cp, sp), float3(0, -sp, cp))
                 * float3x3(float3(cr, sr, 0), float3(-sr, cr, 0), float3(0, 0, 1));
    float3 center = d.pos_yaw.xyz;
    float3 row = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float vz = dot(row, center) + u.view[3].z;
    float pixel = 2.0f * u.texel_size.y * max(-vz, 0.5f) / u.proj[1][1];
    float pad = 3.0f * pixel / max(d.scale, 1e-4f);
    float3 half_ext = float3(0.89f, 0.90f, 1.33f) * 1.08f + pad;
    float3 q = float3(0.0f, 0.31f, -0.01f) + corner * half_ext;
    return u.proj * u.view * float4(center + rot * q * d.scale, 1.0f);
}

inline float smooth_union(float a, float b, float k) {
    float h = saturate(0.5f + 0.5f * (b - a) / k);
    return mix(b, a, h) - k * h * (1 - h);
}

inline float ellipsoid_inv(float3 p, float3 inv_r) {
    float3 v = p * inv_r;
    float k = length(v);
    return k * (k - 1.0f) / max(length(v * inv_r), 1e-4f);
}

inline float duck_dist(float3 p) {
    float body = ellipsoid_inv(p - float3(0, -0.02, -0.05), float3(1.0f / 0.76f, 1.0f / 0.56f, 1.0f / 0.96f));
    body = smooth_union(body, length(p - float3(0, 0.72, 0.52)) - 0.48f, 0.18f);
    body = smooth_union(body, ellipsoid_inv(p - float3(0, 0.34, -0.92), float3(1.0f / 0.32f, 1.0f / 0.28f, 1.0f / 0.42f)), 0.16f);
    p.x = abs(p.x);
    body = smooth_union(body, ellipsoid_inv(p - float3(0.64, 0.04, -0.08), float3(1.0f / 0.24f, 1.0f / 0.34f, 1.0f / 0.56f)), 0.12f);
    float beak = smooth_union(ellipsoid_inv(p - float3(0, 0.66, 1.02), float3(1.0f / 0.26f, 1.0f / 0.12f, 1.0f / 0.30f)),
                              ellipsoid_inv(p - float3(0, 0.57, 0.96), float3(1.0f / 0.21f, 1.0f / 0.09f, 1.0f / 0.24f)), 0.05f);
    float eye = length(p - float3(0.26, 0.84, 0.84)) - 0.095f;
    return min(min(body, beak), eye);
}

inline uint duck_part(float3 p) {
    float body = ellipsoid_inv(p - float3(0, -0.02, -0.05), float3(1.0f / 0.76f, 1.0f / 0.56f, 1.0f / 0.96f));
    body = smooth_union(body, length(p - float3(0, 0.72, 0.52)) - 0.48f, 0.18f);
    body = smooth_union(body, ellipsoid_inv(p - float3(0, 0.34, -0.92), float3(1.0f / 0.32f, 1.0f / 0.28f, 1.0f / 0.42f)), 0.16f);
    p.x = abs(p.x);
    body = smooth_union(body, ellipsoid_inv(p - float3(0.64, 0.04, -0.08), float3(1.0f / 0.24f, 1.0f / 0.34f, 1.0f / 0.56f)), 0.12f);
    float beak = smooth_union(ellipsoid_inv(p - float3(0, 0.66, 1.02), float3(1.0f / 0.26f, 1.0f / 0.12f, 1.0f / 0.30f)),
                              ellipsoid_inv(p - float3(0, 0.57, 0.96), float3(1.0f / 0.21f, 1.0f / 0.09f, 1.0f / 0.24f)), 0.05f);
    float eye = length(p - float3(0.26, 0.84, 0.84)) - 0.095f;
    if (eye < min(body, beak)) return 2u;
    return beak < body ? 1u : 0u;
}

inline float3 duck_normal(float3 q) {
    constexpr float3 k = float3(1, -1, -1);
    constexpr float e = 0.0173f;
    return normalize(k * duck_dist(q + k * e) + k.yyx * duck_dist(q + k.yyx * e)
                   + k.yxy * duck_dist(q + k.yxy * e) + k.xxx * duck_dist(q + k.xxx * e));
}

struct DuckPixel {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

struct DuckMrtPixel {
    float4 color [[color(0)]];
    float bg_depth [[color(1)]];
    float depth [[depth(any)]];
};

inline DuckPixel eval_duck(DuckVertex in, constant RenderUniforms& u,
                           depth2d<float, access::read> static_depth) {
    float3 ro = in.eye;
    float3 rd = normalize(in.local - ro);
    float hit_eps = in.up_eps.w;

    float3 bmin = float3(-0.89f, -0.59f, -1.34f);
    float3 bmax = float3( 0.89f,  1.21f,  1.32f);
    float3 safe_rd = select(rd, select(float3(1e-7f), float3(-1e-7f), rd < 0.0f), abs(rd) < 1e-7f);
    float3 inv_rd = 1.0f / safe_rd;
    float3 t0 = (bmin - ro) * inv_rd;
    float3 t1 = (bmax - ro) * inv_rd;
    float tmin = max3(min(t0.x, t1.x), min(t0.y, t1.y), min(t0.z, t1.z));
    float tmax = min3(max(t0.x, t1.x), max(t0.y, t1.y), max(t0.z, t1.z));
    if (!(tmin < tmax && tmax > 0.0f)) discard_fragment();

    float3 oc1 = ro - float3(0.0f, 0.04f, -0.24f);
    float b1 = dot(oc1, rd);
    float r1 = 1.17f + hit_eps;
    float disc1 = b1 * b1 - (dot(oc1, oc1) - r1 * r1);
    float3 oc2 = ro - float3(0.0f, 0.70f, 0.64f);
    float b2 = dot(oc2, rd);
    float r2 = 0.82f + hit_eps;
    float disc2 = b2 * b2 - (dot(oc2, oc2) - r2 * r2);
    if (!(disc1 >= 0.0f) && !(disc2 >= 0.0f)) discard_fragment();

    float ts_min = 1e9f, ts_max = -1e9f;
    if (disc1 >= 0.0f) {
        float s1 = sqrt(disc1);
        ts_min = min(ts_min, -b1 - s1);
        ts_max = max(ts_max, -b1 + s1);
    }
    if (disc2 >= 0.0f) {
        float s2 = sqrt(disc2);
        ts_min = min(ts_min, -b2 - s2);
        ts_max = max(ts_max, -b2 + s2);
    }
    float t_start = max(max(tmin, ts_min), 0.0f);
    float t_end = min(tmax, ts_max);
    if (!(t_start < t_end)) discard_fragment();

    float3 q_start = ro + rd * t_start;
    float vz_start = dot(in.depth_plane, float4(q_start, 1.0f));
    if (vz_start < -0.5f) {
        float min_hw_depth = -u.proj[2][2] - u.proj[3][2] / vz_start;
        if (min_hw_depth > static_depth.read(uint2(in.position.xy)) + 1e-7f) discard_fragment();
    }

    float t = t_start;
    float last_d = 1e9f;
    bool hit = false;
    for (int i = 0; i < 24; ++i) {
        float d = duck_dist(ro + rd * t);
        last_d = d;
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += max(d, hit_eps);
        if (t > t_end) break;
    }
    if (!hit && last_d < hit_eps * 3.0f) hit = true;
    if (!hit) discard_fragment();

    float3 q = ro + rd * t;
    uint part = duck_part(q);
    float3 n = part == 2u ? normalize(q - float3(copysign(0.26f, q.x), 0.84, 0.84)) : duck_normal(q);
    float3 hv = in.light - rd;
    float hlen2 = dot(hv, hv);
    float nh = hlen2 > 1e-8f ? saturate(dot(n, hv * rsqrt(hlen2))) : 0.0f;
    float h2 = nh * nh, h4 = h2 * h2, h8 = h4 * h4, h16 = h8 * h8, h32 = h16 * h16;
    float3 albedo = in.color;
    float spec;
    if (part == 1u) {
        albedo = float3(0.98, 0.40, 0.06);
        spec = (h32 * h32) * 0.65f;
    } else if (part == 2u) {
        albedo = float3(0.04, 0.04, 0.06);
        float h45 = (h32 * h8 * h4) * nh;
        float h90 = h45 * h45;
        spec = (h90 * h90) * 1.6f;
    } else {
        spec = (h32 * h16) * 0.55f;
    }
    float3 lit = albedo * (float3(0.40, 0.42, 0.45) + float3(1, 0.97, 0.90) * saturate(dot(n, in.light)) * 0.88f
                         + float3(0.55, 0.68, 0.85) * saturate(dot(n, in.fill)) * 0.30f);
    float sky = saturate(dot(in.up_eps.xyz, reflect(rd, n)) * 0.5f + 0.5f);
    float3 env = mix(float3(0.76, 0.82, 0.88), float3(0.60, 0.74, 0.88), sky);
    float om = saturate(1.0f + dot(n, rd));
    float fresnel = om * om * om * sqrt(om);
    float3 color = mix(lit, env, 0.08f + 0.24f * fresnel) + spec;
    float z = dot(in.depth_plane, float4(q, 1));
    if (z >= -0.5f) discard_fragment();
    return {float4(pow(max(color, 0.0f), float3(2.2f)), 1), -u.proj[2][2] - u.proj[3][2] / z};
}

fragment DuckPixel fs_duck(DuckVertex in [[stage_in]], constant RenderUniforms& u [[buffer(0)]],
                           depth2d<float, access::read> static_depth [[texture(0)]]) {
    return eval_duck(in, u, static_depth);
}

fragment DuckMrtPixel fs_duck_mrt(DuckVertex in [[stage_in]], constant RenderUniforms& u [[buffer(0)]],
                                  depth2d<float, access::read> static_depth [[texture(0)]]) {
    DuckPixel p = eval_duck(in, u, static_depth);
    return {p.color, p.depth, p.depth};
}
