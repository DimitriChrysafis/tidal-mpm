#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

// =========================================================================
// Photographic HDRI backdrop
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

struct BgMrtOut {
    float4 color [[color(0)]];
    float bg_depth [[color(1)]];
    float depth [[depth(any)]];
};

fragment BgMrtOut fs_copy_scene_mrt(float4 pos [[position]],
                                    texture2d<float, access::read> color [[texture(0)]],
                                    depth2d<float, access::read> depth [[texture(1)]]) {
    uint2 p = uint2(pos.xy);
    float d = depth.read(p);
    return {color.read(p), d, d};
}

struct SeedDepthOut {
    float depth [[depth(any)]];
};

fragment SeedDepthOut fs_seed_depth_tbdr(float4 bg_depth [[color(1)]]) {
    return {bg_depth.r};
}

fragment SceneFragOut fs_copy_scene(float4 pos [[position]],
                                    texture2d<float, access::read> color [[texture(0)]],
                                    depth2d<float, access::read> depth [[texture(1)]]) {
    uint2 p = uint2(pos.xy);
    return {color.read(p), depth.read(p)};
}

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
