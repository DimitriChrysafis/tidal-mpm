#include "river_sdf.h"

struct RiverVertex {
    float4 position [[position]];
    float3 world;
    float3 normal;
    uint index [[flat]];
};

vertex RiverVertex vs_river(uint vid [[vertex_id]], uint index [[instance_id]],
                            constant RenderUniforms& u [[buffer(0)]],
                            constant RiverScene& r [[buffer(1)]]) {
    // Three strips per axis join the flat faces with rounded edges and corners.
    constexpr uint corners[] = {0, 1, 2, 2, 1, 3};
    uint face = vid / 54, cell = (vid / 6) % 9, corner = corners[vid % 6];
    uint axis = face / 2, a = (axis + 1) % 3, b = (axis + 2) % 3;
    uint x = cell % 3 + (corner & 1), y = cell / 3 + (corner >> 1);
    RiverBox box = r.boxes[index];
    float3 n;
    n[axis] = (face & 1) ? 1.0f : -1.0f;
    n[a] = float(x == 3) - float(x == 0);
    n[b] = float(y == 3) - float(y == 0);
    n = normalize(n);
    float3 side;
    side[axis] = sign(n[axis]);
    side[a] = x < 2 ? -1 : 1;
    side[b] = y < 2 ? -1 : 1;
    float3 p = box.center_radius.xyz + side * box.extent_tone.xyz + n * box.center_radius.w;
    if (index < WATERFALL_START) {
        p = world_dir(p, r) + float3(0, FLUME_Y, FLUME_Z);
        n = world_dir(n, r);
    }
    return {u.proj * u.view * float4(p, 1), p, n, index};
}

inline float3 wood(float3 p, uint tone) {
    constexpr float3 colors[] = {float3(0.76, 0.59, 0.38), float3(0.68, 0.46, 0.28), float3(0.52, 0.36, 0.24)};
    p += tone == 0 ? 0.0f : tone == 1 ? 7.0f : 13.0f;
    float w = sin(p.z * 0.9f + sin(p.x * 0.18f + p.y * 0.22f) * 2.2f) * 0.5f + 0.5f;
    return colors[tone] * (0.88f + 0.14f * w + 0.05f * sin(p.z * 3.8f + p.y * 2.4f));
}

fragment float4 fs_river(RiverVertex in [[stage_in]], constant RenderUniforms& u [[buffer(0)]],
                         constant RiverScene& r [[buffer(1)]], texturecube<float> env [[texture(0)]]) {
    float3 n = normalize(in.normal);
    float3 v = normalize(u.camera_pos_time.xyz - in.world);
    float3 l = float3(0.452885, 0.785001, 0.422693);
    float3 fill = float3(-0.621088, 0.450790, -0.641123);
    float3 q = deck_point(in.world, r);
    uint i = in.index;
    uint tone = uint(r.boxes[i].extent_tone.w);
    float3 albedo;
    float metalness = 0.06f;
    if (i < PLANK_COUNT) {
        albedo = wood(q, tone);
        if (tone == 2) metalness = 0.08f;
    } else if (tone == 1) {
        albedo = float3(0.86, 0.84, 0.80);
    } else {
        float3 p = in.world;
        float grain = 0.95f + 0.03f * sin(p.y * 0.45f + sin(p.x * 0.09f) * 1.4f) + 0.02f * sin(p.x * 0.15f + p.z * 0.12f);
        albedo = float3(0.24, 0.27, 0.32) * grain;
        metalness = 0.1f;
    }
    float ao = 1, shadow = 1;
    if (i < WATERFALL_START) {
        float3 d = deck_dir(l, r);
        float3 inv = copysign(1.0f / max(abs(d), 1e-5f), d);
        if (i < PLANK_COUNT) ao = 0.63f + 0.37f * smoothstep(0.0f, 6.0f, q.y);
        for (uint j = 0; j < PLANK_COUNT; ++j) {
            if (j == i) continue;
            float3 delta = r.boxes[j].center_radius.xyz - q;
            float3 size = r.boxes[j].extent_tone.xyz + 0.32f;
            float3 t = delta * inv, span = size * abs(inv);
            float3 entry = t - span, exit = t + span;
            float start = max(0.0f, max3(entry.x, entry.y, entry.z));
            float end = min3(exit.x, exit.y, exit.z);
            shadow = min(shadow, 1.0f - 0.78f * smoothstep(0.0f, 3.0f, end - start));
            ao = min(ao, 0.55f + 0.45f * smoothstep(0.0f, 7.0f, sd_box(delta, size)));
        }
    }
    float rim = saturate(1 - dot(n, v));
    float3 hv = l + v;
    float hlen2 = dot(hv, hv);
    float nh = hlen2 > 1e-8f ? saturate(dot(n, hv * rsqrt(hlen2))) : 0.0f;
    float spec = pow(nh, 40.0f) * mix(0.22f, 0.95f, metalness) * shadow;
    float3 lit = albedo * (float3(0.35, 0.39, 0.44) * ao + float3(1, 0.98, 0.94) * saturate(dot(n, l)) * 0.85f * shadow
                         + float3(0.58, 0.70, 0.84) * saturate(dot(n, fill)) * 0.3f);
    constexpr sampler samp(filter::linear);
    float fr = pow(rim, 4.0f);
    float3 color = mix(lit, env.sample(samp, reflect(-v, n)).rgb, mix(0.03f + 0.12f * fr, 0.40f + 0.42f * fr, metalness)) + spec;
    if (i < PLANK_COUNT) {
        float edge = pow(rim, 2.3f);
        if (r.snapped & (1u << i)) color += float3(0.18, 0.92, 0.62) * (0.14f + 0.60f * edge);
        else if (int(i) == r.selected) color += float3(1, 0.78, 0.22) * (0.12f + 0.55f * edge);
        else if (int(i) == r.hovered) color += float3(0.26, 0.82, 1) * (0.08f + 0.48f * edge);
    }
    return float4(pow(max(color, 0.0f), float3(2.2f)), 1);
}
