#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

// =========================================================================
// Photographic HDRI backdrop + wet Stanford Bunny
// All scene passes output linear HDR into RGBA16Float
// =========================================================================

struct FullscreenOut {
    float4 pos [[position]];
    float2 uv;
};

vertex FullscreenOut vs_fullscreen(uint vid [[vertex_id]]) {
    constexpr float2 verts[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f),
    };
    float2 p = verts[vid];
    FullscreenOut out;
    out.pos = float4(p, 0.0f, 1.0f);
    out.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    return out;
}

inline float3 rotated_sun_dir(float4 lp) {
    return env_sun_dir(lp);
}

struct SceneFragOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

// Infinite HDRI backdrop; bake mode (render_flags.z) feeds the reflection cubemap with a lower sun cap
fragment SceneFragOut fs_scene_opaque(
    FullscreenOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]],
    texture2d<float, access::sample> backdrop [[texture(0)]],
    texture2d<float, access::sample> radiance [[texture(1)]]
) {
    float2 ndc = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f);
    float4 clip_near = u.inv_proj * float4(ndc, 0.0f, 1.0f);
    float3 view_dir = normalize(clip_near.xyz / clip_near.w);
    float3 rd = normalize((u.inv_view * float4(view_dir, 0.0f)).xyz);

    bool bake_mode = (u.render_flags.z > 0.5f);
    float pixel_angle = 2.0f * u.texel_size.y / max(u.proj[1][1], 1e-3f);
    float lod = env_backdrop_lod(pixel_angle, backdrop);

    SceneFragOut out;
    out.color = float4(env_radiance(rd, lod, bake_mode ? 12.0f : 64.0f, backdrop, radiance), 1.0f);
    out.depth = 1.0f;
    return out;
}

// =========================================================================
// Canonical 69,451-Triangle Stanford Bunny Sculptural PBR Mesh Shader
// With Realistic Wet Porcelain Band, Clearcoat Meniscus, Contact AO & HDR
// =========================================================================

struct BunnyVsOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float3 world_normal;
};

vertex BunnyVsOut vs_bunny(
    uint vid [[vertex_id]],
    device const MeshVertex* verts [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]],
    device const BunnyState* bunnies [[buffer(2)]]
) {
    MeshVertex v = verts[vid];
    BunnyState b = bunnies[0];
    float S = b.pos_scale.w;
    float3 world_pos = b.pos_scale.xyz + quat_rotate(b.quat, v.position.xyz * S);
    float3 world_nrm = normalize(quat_rotate(b.quat, v.normal.xyz));

    BunnyVsOut out;
    out.clip_pos = u.proj * u.view * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_nrm;
    return out;
}

fragment float4 fs_bunny(
    BunnyVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    texturecube<float, access::sample> alps_cube [[texture(0)]]
) {
    float3 n = normalize(in.world_normal);
    float3 v = normalize(u.camera_pos_time.xyz - in.world_pos);
    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.60f, 0.48f, -0.62f));
    float light_int = u.light_params.x;
    float t = u.camera_pos_time.w;

    int mat = int(round(u.render_flags.y));
    float3 albedo;
    float roughness;
    float metallic;

    if (mat == 1) {
        // Warm terracotta clay Stanford Bunny (linear)
        albedo = float3(0.66f, 0.17f, 0.08f);
        roughness = 0.36f;
        metallic = 0.03f;
    } else if (mat == 2) {
        // Polished bronze/gold sculptural Stanford Bunny (linear)
        albedo = float3(0.84f, 0.50f, 0.12f);
        roughness = 0.18f;
        metallic = 0.88f;
    } else if (mat == 3) {
        // Celadon jade ceramic Stanford Bunny (linear)
        albedo = float3(0.16f, 0.48f, 0.34f);
        roughness = 0.16f;
        metallic = 0.06f;
    } else {
        // Classic glossy glazed ivory/white porcelain Stanford Bunny (linear)
        albedo = float3(0.84f, 0.80f, 0.74f);
        roughness = 0.16f;
        metallic = 0.04f;
    }

    // Capillary waterline meniscus, porosity darkening & contact AO
    float wl = POOL_WATER_Y
             + 0.14f * sin(dot(in.world_pos.xz, float2(0.32f, 0.44f)) + t * 1.3f)
             + 0.08f * sin(dot(in.world_pos.xz, float2(-0.62f, 0.50f)) - t * 2.0f);
    float dy = in.world_pos.y - wl;
    float horiz = 1.0f - clamp(fabs(n.y), 0.0f, 1.0f);
    float cap_h = mix(0.45f, 1.65f, horiz);
    float wet_below = 1.0f - smoothstep(-0.25f, 0.20f, dy);
    float wet_band  = (dy > 0.0f) ? exp(-dy / cap_h) : 0.0f;
    float wet = clamp(max(wet_below, wet_band * 0.90f), 0.0f, 1.0f) * mix(1.0f, 0.45f, metallic);

    float3 albedo_wet = albedo * float3(0.62f, 0.68f, 0.72f);
    float luma = dot(albedo, float3(0.2126f, 0.7152f, 0.0722f));
    albedo = mix(albedo, clamp(mix(float3(luma), albedo_wet, 1.25f), 0.0f, 1.0f), wet);
    float ao_g = exp(-dy * dy * 4.5f);
    float contact_ao = 1.0f - 0.30f * ao_g * (0.35f + 0.65f * horiz) * (1.0f - 0.5f * metallic);

    float ndl = max(dot(n, sun_dir), 0.0f);
    float ndl_fill = max(dot(n, fill_dir), 0.0f);
    float ndv = max(dot(n, v), 0.001f);

    float3 h_sun = normalize(sun_dir + v);
    float shininess = mix(220.0f, 24.0f, roughness);
    float spec = pow(max(dot(n, h_sun), 0.0f), shininess) * mix(1.05f, 0.25f, roughness);

    float3 r_dir = reflect(-v, n);
    float3 env = water_alpine_env(r_dir, sun_dir, t, roughness, alps_cube, true);
    float3 f0 = mix(float3(0.04f), albedo, metallic);
    float3 fres = f0 + (1.0f - f0) * pow(1.0f - ndv, 5.0f);

    // Upward alpine-water turquoise sky bounce on submerged underside
    float under = pow(clamp(-n.y, 0.0f, 1.0f), 1.4f);
    float near_surf = (dy > 0.0f) ? exp(-dy * 0.14f) : exp(dy * 0.045f);
    float uw_gate = 1.0f - smoothstep(-0.4f, 1.8f, dy);
    float3 under_col = float3(0.18f, 0.54f, 0.68f) * under * near_surf * uw_gate * (0.30f + 0.70f * pow(1.0f - ndv, 3.0f));

    // Glossy water clearcoat film on wet porcelain + meniscus highlight
    float ndh_coat = max(dot(n, h_sun), 0.0f);
    float coat_fres = 0.0204f + 0.9796f * pow(1.0f - ndv, 5.0f);
    float3 coat_col = wet * (env * (0.04f + coat_fres * 1.4f)
                    + float3(1.0f, 0.98f, 0.94f) * pow(ndh_coat, 380.0f) * 1.65f)
                    + ao_g * pow(ndh_coat, 160.0f) * 0.65f * float3(0.88f, 0.96f, 1.0f);

    float3 diff = albedo * (1.0f - metallic) * (
        float3(0.24f, 0.34f, 0.48f)
        + float3(1.85f, 1.72f, 1.54f) * ndl
        + float3(0.45f, 0.60f, 0.82f) * (ndl_fill * 0.38f)
    );
    float3 spec_col = mix(float3(1.0f, 0.98f, 0.94f), albedo, metallic) * spec;
    float3 col = ((diff + env * fres * mix(0.85f, 0.25f, roughness)) * contact_ao
                + spec_col + coat_col + under_col) * light_int;

    return float4(col, 1.0f);
}
