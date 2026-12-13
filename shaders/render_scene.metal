#include <metal_stdlib>
#include "shared_types.h"
#include "common.metal"
using namespace metal;

// =========================================================================
// High-Altitude Swiss Alps Sky, 3D Terrain, 3D Cloud Sea & Wet Stanford Bunny
// All scene passes output linear HDR into RGBA16Float (no opaque pool floor!)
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
    float3 base_sun = normalize(float3(0.48f, 0.68f, 0.44f));
    float ca = lp.z;
    float sa = lp.w;
    return normalize(float3(
        base_sun.x * ca - base_sun.z * sa,
        base_sun.y,
        base_sun.x * sa + base_sun.z * ca
    ));
}

inline float3 studio_sky(float3 rd, float3 sun_dir, float sim_time, bool bake_mode) {
    float3 base = alps_sky_gradient(rd, sun_dir);
    if (bake_mode) return base;
    // Upper sky sun disc (3D volumetric clouds are rendered in dedicated depth-occluded cs_clouds pass!)
    float s = max(dot(rd, sun_dir), 0.0f);
    return base + float3(1.0f, 0.96f, 0.85f) * (pow(s, 96.0f) * 0.60f + pow(s, 720.0f) * 5.2f);
}

struct SceneFragOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

// Pure open alpine sky — NO opaque pool floor so floating sky-water is 100% see-through!
fragment SceneFragOut fs_scene_opaque(
    FullscreenOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(0)]]
) {
    float2 ndc = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f);
    float4 clip_near = u.inv_proj * float4(ndc, 0.0f, 1.0f);
    float3 view_dir = normalize(clip_near.xyz / clip_near.w);
    float3 rd = normalize((u.inv_view * float4(view_dir, 0.0f)).xyz);

    float3 sun_dir = rotated_sun_dir(u.light_params);
    float t = u.camera_pos_time.w;
    bool bake_mode = (u.render_flags.z > 0.5f);

    SceneFragOut out;
    out.color = float4(studio_sky(rd, sun_dir, t, bake_mode), bake_mode ? 0.0f : 1.0f);
    out.depth = 1.0f;
    return out;
}

// =========================================================================
// Real 3D Zermatt / Matterhorn / Monte Rosa Swiss Alps Terrain Mesh Shader
// Linear HDR output, mipmapped anisotropic DEM, glacial valley river & scree
// =========================================================================

struct AlpsVsOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float2 dem_uv;
    float  elev_m;
};

vertex AlpsVsOut vs_alps(
    uint vid [[vertex_id]],
    device const AlpsVertex* verts [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    AlpsVertex v = verts[vid];
    AlpsVsOut out;
    out.world_pos = v.pos_elev.xyz;
    out.clip_pos  = u.proj * u.view * float4(v.pos_elev.xyz, 1.0f);
    out.dem_uv    = (v.pos_elev.xz - float2(POOL_CENTER_X - 3200.0f, POOL_CENTER_Z - 3200.0f)) * (1.0f / 6400.0f);
    out.elev_m    = v.pos_elev.w;
    return out;
}

inline float alps_ridged_fbm(float2 p) {
    float v = 0.0f;
    float a = 0.52f;
    const float2x2 rot = float2x2(0.80f, 0.60f, -0.60f, 0.80f);
    for (int i = 0; i < 4; i++) {
        float n = 1.0f - fabs(alps_vnoise(p) * 2.0f - 1.0f);
        v += a * (n * n);
        p = rot * p * 2.15f + float2(17.3f, 9.7f);
        a *= 0.48f;
    }
    return v;
}

fragment float4 fs_alps(
    AlpsVsOut in [[stage_in]],
    constant RenderUniforms& u [[buffer(1)]],
    texture2d<float, access::sample> detail_tex [[texture(0)]]
) {
    constexpr sampler aniso_samp(mag_filter::linear, min_filter::linear, mip_filter::linear,
                                 max_anisotropy(8), address::clamp_to_edge);
    float4 det = detail_tex.sample(aniso_samp, clamp(in.dem_uv, float2(0.001f), float2(0.999f)));
    float3 n = normalize(det.xyz);
    float elev = det.w;

    float3 cam_pos = u.camera_pos_time.xyz;
    float3 to_frag = in.world_pos - cam_pos;
    float dist = length(to_frag);
    float3 rd = to_frag / max(dist, 1e-4f);
    float3 sun_dir = rotated_sun_dir(u.light_params);
    float3 fill_dir = normalize(float3(-0.60f, 0.45f, -0.62f));
    float t = u.camera_pos_time.w;

    // Distance-attenuated ridged granite crag & gully relief
    float2 wp_xz = in.world_pos.xz;
    float eps = 2.8f + dist * 0.0025f;
    float r0 = alps_ridged_fbm(wp_xz * 0.011f);
    float rx = alps_ridged_fbm((wp_xz + float2(eps, 0.0f)) * 0.011f);
    float rz = alps_ridged_fbm((wp_xz + float2(0.0f, eps)) * 0.011f);
    float mid_detail = alps_ridged_fbm(wp_xz * 0.040f + float2(5.1f, -3.7f));
    float fine_grain = alps_vnoise(wp_xz * 0.16f + float2(in.world_pos.y * 0.08f, -in.world_pos.y * 0.06f));
    float micro_tex  = alps_vnoise(wp_xz * 0.48f);
    float slope_base = clamp(1.0f - n.y, 0.0f, 1.0f);

    float far_soft = smoothstep(1600.0f, 3600.0f, dist);
    float bump_strength = mix(0.45f, 1.50f, smoothstep(1700.0f, 2600.0f, elev)) * mix(1.0f, 0.42f, far_soft);
    float3 n_shade = normalize(n + float3((r0 - rx) * bump_strength, 0.0f, (r0 - rz) * bump_strength));
    float slope = clamp(1.0f - n_shade.y, 0.0f, 1.0f);

    // Biome 1: Deep natural Swiss alpine pasture & valley meadow (linear albedo)
    float meadow_tex = mid_detail * 0.46f + fine_grain * 0.34f + micro_tex * 0.20f;
    float3 meadow = mix(float3(0.032f, 0.068f, 0.022f), float3(0.085f, 0.138f, 0.042f), meadow_tex);

    // Biome 2: Organic clumped Swiss pine & alpine conifer forest (smooth multi-scale noise, zero square texels)
    float stand_clump = smoothstep(0.34f, 0.66f, alps_vnoise(wp_xz * 0.011f) * 0.65f + fine_grain * 0.35f);
    float canopy_soft = alps_vnoise(wp_xz * 0.14f) * 0.6f + micro_tex * 0.4f;
    float forest_mask = smoothstep(1600.0f, 1770.0f, elev + (r0 - 0.5f) * 200.0f)
                      * (1.0f - smoothstep(2120.0f, 2340.0f, elev + (r0 - 0.5f) * 180.0f))
                      * (1.0f - smoothstep(0.16f, 0.30f, slope_base));
    float3 pine = mix(float3(0.012f, 0.036f, 0.018f), float3(0.034f, 0.072f, 0.028f), mix(canopy_soft, 0.5f, far_soft));
    float3 col_base = mix(meadow, pine, forest_mask * (0.45f + 0.55f * stand_clump));

    // Biome 3: Talus scree fans & stratified dark Matterhorn granite cliffs
    float strata = 0.5f + 0.5f * sin(in.world_pos.y * 0.24f + r0 * 8.5f + mid_detail * 3.0f);
    float3 scree_col = mix(float3(0.095f, 0.090f, 0.082f), float3(0.155f, 0.150f, 0.140f), fine_grain);
    float scree_mask = smoothstep(0.10f, 0.20f, slope) * (1.0f - smoothstep(0.30f, 0.44f, slope)) * smoothstep(0.42f, 0.68f, r0);
    col_base = mix(col_base, scree_col, scree_mask * 0.72f);

    float2 n_xz = (length(n.xz) > 1e-4f) ? normalize(n.xz) : float2(1.0f, 0.0f);
    float wind_exposed = dot(n_xz, float2(-0.62f, -0.78f)) * 0.5f + 0.5f;
    float3 granite_dark  = float3(0.022f, 0.026f, 0.035f);
    float3 granite_light = float3(0.120f, 0.125f, 0.140f);
    float3 granite = mix(granite_dark, granite_light, strata * 0.48f + mid_detail * 0.36f + fine_grain * 0.16f);
    granite *= mix(1.0f, 0.68f, smoothstep(0.60f, 0.90f, wind_exposed) * smoothstep(2350.0f, 3000.0f, elev));
    float rock_mask = max(smoothstep(2080.0f, 2380.0f, elev), smoothstep(0.095f, 0.205f, slope));
    col_base = mix(col_base, granite, rock_mask);

    // Biome 4: Wind-sculpted alpine snowfields, sharp ridges & couloir gullies
    float snow_line = 2340.0f + (r0 - 0.5f) * 320.0f - (1.0f - max(dot(n, sun_dir), 0.0f)) * 200.0f;
    float snow_slope = 1.0f - smoothstep(0.095f, 0.235f, slope - max(elev - 3100.0f, 0.0f) * 0.000045f);
    float lee_bias = mix(0.45f, 1.15f, 1.0f - wind_exposed);
    float snow_mask = smoothstep(snow_line - 140.0f, snow_line + 180.0f, elev) * clamp(snow_slope * lee_bias, 0.0f, 1.0f);
    float couloir = smoothstep(2560.0f, 3400.0f, elev) * smoothstep(0.56f, 0.85f, r0 * 0.72f + mid_detail * 0.28f) * 0.74f;
    snow_mask = clamp(max(snow_mask, couloir), 0.0f, 1.0f);
    float glacier_mask = smoothstep(2520.0f, 3100.0f, elev) * (1.0f - smoothstep(0.04f, 0.16f, slope_base)) * 0.48f;
    float3 snow_albedo = mix(float3(0.72f, 0.78f, 0.86f), float3(0.42f, 0.66f, 0.88f), glacier_mask);
    col_base = mix(col_base, snow_albedo, snow_mask);

    // Crisp alpine sun + sky-blue shadow bounce (linear HDR radiance)
    float3 alps_sun = normalize(float3(sun_dir.x * 1.15f, sun_dir.y * 0.68f, sun_dir.z * 1.05f));
    float ndl = max(dot(n_shade, alps_sun), 0.0f);
    float ndl_fill = max(dot(n_shade, fill_dir), 0.0f);
    float ridge_ao = mix(1.0f, mix(0.58f, 1.08f, clamp(r0 * 0.65f + mid_detail * 0.35f, 0.0f, 1.0f)), mix(1.0f, 0.55f, far_soft));
    float3 sun_col = float3(2.40f, 2.15f, 1.85f) * u.light_params.x;
    float3 sky_amb = mix(float3(0.14f, 0.28f, 0.56f), float3(0.32f, 0.50f, 0.82f), clamp(n_shade.y * 0.5f + 0.5f, 0.0f, 1.0f));
    float3 lit = col_base * ridge_ao * (sky_amb * 0.55f + sun_col * ndl + float3(0.38f, 0.54f, 0.80f) * (ndl_fill * 0.22f));

    // Crisp glacier snow specular sparkle
    if (snow_mask > 0.2f) {
        float3 h_vec = normalize(alps_sun - rd);
        float snow_spec = pow(max(dot(n_shade, h_vec), 0.0f), 48.0f) * 0.45f * snow_mask * ndl * mix(1.0f, 0.45f, far_soft);
        lit += float3(1.0f, 0.97f, 0.92f) * snow_spec;
    }

    // Physical high-altitude Rayleigh + Mie aerial perspective separating distant Alps from floating water
    float atmo_dist = dist * 1.85f;
    AtmoResult atmo = alps_atmo(rd, sun_dir, atmo_dist, 3000.0f, clamp(elev, 1400.0f, 4500.0f));
    float3 col = lit * atmo.T + atmo.L * 0.62f;

    // Soft outer-edge horizon blend into the alpine sky
    float edge_d = max(fabs(in.dem_uv.x - 0.5f), fabs(in.dem_uv.y - 0.5f));
    float edge_blend = smoothstep(0.44f, 0.50f, edge_d);
    if (edge_blend > 0.001f) {
        bool bake_mode = (u.render_flags.z > 0.5f);
        float3 sky = studio_sky(rd, sun_dir, t, bake_mode);
        col = mix(col, sky, edge_blend);
    }

    return float4(col, 1.0f);
}

// =========================================================================
// Half-Res Depth-Occluded 3D Volumetric Cloud Sea (Below & Above Sky-Water!)
// =========================================================================

inline float2 cloud_slab_t(float3 ro, float3 rd, float y0, float y1) {
    float inv = 1.0f / (fabs(rd.y) > 1e-4f ? rd.y : (rd.y >= 0.0f ? 1e-4f : -1e-4f));
    float ta = (y0 - ro.y) * inv;
    float tb = (y1 - ro.y) * inv;
    return float2(min(ta, tb), max(ta, tb));
}

inline float cloud_fbm3(float2 p) {
    const float2x2 rot = float2x2(0.80f, 0.60f, -0.60f, 0.80f);
    float v = 0.55f * alps_vnoise(p);
    p = rot * p * 2.08f + float2(11.3f, 7.1f);
    v += 0.30f * alps_vnoise(p);
    p = rot * p * 2.12f + float2(5.7f, 13.9f);
    v += 0.15f * alps_vnoise(p);
    return v;
}

inline float cloud_fbm2(float2 p) {
    const float2x2 rot = float2x2(0.80f, 0.60f, -0.60f, 0.80f);
    return 0.65f * alps_vnoise(p) + 0.35f * alps_vnoise(rot * p * 2.08f + float2(11.3f, 7.1f));
}

kernel void cs_clouds(
    texture2d<float, access::write> cloud_out [[texture(0)]],
    depth2d<float, access::read> bg_depth     [[texture(1)]],
    constant RenderUniforms& u                [[buffer(0)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    uint2 dims = uint2(cloud_out.get_width(), cloud_out.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    float2 uv = (float2(gid) + 0.5f) / float2(dims);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 clip_near = u.inv_proj * float4(ndc, 0.0f, 1.0f);
    float3 view_dir = normalize(clip_near.xyz / clip_near.w);
    float3 ro = u.inv_view[3].xyz;
    float3 rd = normalize((u.inv_view * float4(view_dir, 0.0f)).xyz);

    uint2 full_dims = uint2(bg_depth.get_width(), bg_depth.get_height());
    uint2 bpix = min(gid * 2u, full_dims - 1u);
    float hw_d = bg_depth.read(bpix);
    float t_scene = 7200.0f;
    if (hw_d < 0.99995f) {
        float vz = -u.proj[3][2] / (hw_d + u.proj[2][2]);
        float cos_a = max(dot(rd, -u.inv_view[2].xyz), 0.1f);
        t_scene = max(0.0f, -vz / cos_a);
    }

    float3 sun_dir = rotated_sun_dir(u.light_params);
    float t = u.camera_pos_time.w;
    float2 wind = float2(0.020f, 0.009f) * t;
    float jit = alps_ign(float2(gid), fract(t * 7.0f));

    float mu = dot(rd, sun_dir);
    float g = 0.58f;
    float hg = (1.0f - g * g) / (4.0f * 3.14159265f * pow(max(1.0f + g * g - 2.0f * g * mu, 0.05f), 1.5f));
    float phase = 0.45f + 2.2f * hg;

    float3 sun_col = float3(1.65f, 1.55f, 1.38f) * u.light_params.x;
    float3 amb_col = float3(0.46f, 0.62f, 0.84f);

    float3 acc = float3(0.0f);
    float T = 1.0f;

    // Slab 0: Lower Swiss alpine cloud sea drifting BELOW the floating water (y in [-270, -75])
    // Slab 1: Upper sunlit Swiss alpine cumulus deck ABOVE the peaks (y in [240, 560])
    for (int s = 0; s < 2; s++) {
        float y0 = (s == 0) ? -270.0f : 240.0f;
        float y1 = (s == 0) ?  -75.0f : 560.0f;
        float freq = (s == 0) ? 0.00135f : 0.00085f;
        float thr  = (s == 0) ? 0.47f : 0.44f;
        float dens_k = (s == 0) ? 0.0024f : 0.0028f;

        if (fabs(rd.y) < 0.006f) continue;
        float2 tt = cloud_slab_t(ro, rd, y0, y1);
        float t0 = max(tt.x, 20.0f);
        float t1 = min(tt.y, min(t_scene, 5600.0f));
        if (t1 <= t0 + 1.0f) continue;

        float dist_fade = smoothstep(0.006f, 0.14f, fabs(rd.y)) * exp(-t0 * 0.00020f);
        float dt = (t1 - t0) * 0.25f;

        for (int i = 0; i < 4; i++) {
            float ts = t0 + (float(i) + jit) * dt;
            float3 p = ro + rd * ts;
            float hn = clamp((p.y - y0) / (y1 - y0), 0.0f, 1.0f);
            float profile = sin(3.14159265f * hn);
            float2 q = p.xz * freq + wind * ((s == 0) ? 0.65f : 1.0f) + float2(float(s) * 19.3f, float(s) * -11.7f);
            float d0 = cloud_fbm3(q);
            float rho = smoothstep(thr, thr + 0.30f, d0) * profile * dist_fade;
            if (rho < 0.005f) continue;

            float od = rho * dt * dens_k;
            float Ti = exp(-od);
            float d_sun = cloud_fbm2(q + sun_dir.xz * (freq * 130.0f));
            float sun_trans = exp(-2.8f * max(d_sun - d0 + 0.06f, 0.0f));
            float powder = 1.0f - 0.55f * exp(-2.4f * od);
            float3 sample_lit = amb_col * mix(0.65f, 1.05f, hn) + sun_col * (sun_trans * powder * phase);
            acc += T * (1.0f - Ti) * sample_lit;
            T *= Ti;
            if (T < 0.03f) break;
        }
        if (T < 0.03f) break;
    }

    cloud_out.write(float4(acc, 1.0f - T), gid);
}

fragment float4 fs_clouds_composite(
    FullscreenOut in [[stage_in]],
    texture2d<float, access::sample> cloud_tex [[texture(0)]]
) {
    constexpr sampler lin_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    return cloud_tex.sample(lin_samp, in.uv, level(0.0f));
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
