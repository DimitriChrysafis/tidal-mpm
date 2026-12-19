#include "river_sdf.h"
#include "brick_grid.h"

inline float random_unit(thread uint& seed) {
    seed = pcg(seed);
    return float(seed) * (1.0f / 4294967296.0f);
}

kernel void prepare_ducks(device Duck* ducks [[buffer(0)]], device uint4* args [[buffer(1)]],
                          constant SimParams& params [[buffer(2)]]) {
    constant RiverScene& r = params.river;
    bool reset = params.frame_index == 1;
    uint start = reset ? 1 : args[0].y;
    uint initial = reset ? 12 : 0;
    uint count = initial + params.new_ducks;
    args[1] = uint4(start + count, 1, 1, 0);
    args[0] = uint4(36, 1, 0, 0);
    for (uint k = 0; k < count; ++k) {
        bool extra = k >= initial;
        uint i = extra ? k - initial : k;
        uint id = extra ? params.duck_seed + i : i;
        uint seed = id * 1973u ^ params.frame_index * 9277u;
        Duck d = {};
        d.scale = 4.6f + (id % 3) * 0.35f;
        d.style = id % 5 == 3 ? 2 : id % 5 == 4 ? 3 : id % 2;
        d.pitch = 0.14f;
        d.pos_yaw.w = (random_unit(seed) - 0.5f) * (extra ? 0.7f : 0.5f);
        if (extra) {
            float x = 26 + (i + random_unit(seed) * 0.75f) * 176 / params.new_ducks;
            d.pos_yaw.xyz = float3(x, r.lip_y + 7.5f + (i % 3) * 1.4f, r.top_z - 12 + random_unit(seed) * 8);
            d.vel_spin.x = (random_unit(seed) - 0.5f) * 0.5f;
            d.vel_spin.yz = float2(-0.15f, 1.35f + random_unit(seed) * 0.45f);
        } else {
            float x = clamp(26 + (i + 0.5f) * (176.0f / 12) + (random_unit(seed) - 0.5f) * 10, 25.0f, 203.0f);
            if (i < 4) {
                d.pos_yaw.xyz = float3(x, r.lip_y + 6.5f + (i % 2) * 1.6f, r.top_z - 11 + i * 2.4f);
                d.vel_spin.yz = float2(-0.12f, 1.35f);
            } else {
                float z = -90.0f + ((i - 4) * 42) % 190;
                d.pos_yaw.xyz = world_dir(float3(x, 11.5f, z), r) + float3(0, FLUME_Y, FLUME_Z);
                d.vel_spin.xyz = world_dir(float3(0, 0, 2.2f + r.sine * 1.2f), r);
                d.pitch = 0.12f;
            }
        }
        ducks[start + k] = d;
    }
}

kernel void update_ducks(device const Duck* ducks [[buffer(0)]], device Duck* output [[buffer(1)]],
                         constant SimParams& params [[buffer(2)]], device atomic_uint* args [[buffer(3)]],
                         device const BrickVelF16* brick_vel_f16 [[buffer(4)]],
                         uint idx [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constant RiverScene& r = params.river;
    if (idx == 0) {
        if (lane == 0) {
            float t = floor(params.sim_time * 60) * 0.045f;
            float bounce = params.mother_bounce;
            float y = r.lip_y + 16.8f + sin(t) * 0.42f + bounce * 6.8f;
            Duck mother = {};
            mother.pos_yaw = float4(FLUME_X, y, r.top_z - 21, sin(t * 0.55f) * 0.14f);
            mother.pitch = -0.14f * bounce + sin(t * 0.8f) * 0.03f;
            mother.roll = sin(t * 1.1f) * 0.045f + bounce * 0.12f * sin(t * 6);
            mother.scale = 15;
            output[0] = mother;
        }
        return;
    }

    Duck d = ducks[idx];
    float3 pos = d.pos_yaw.xyz, vel = d.vel_spin.xyz;
    float yaw = d.pos_yaw.w, spin = d.vel_spin.w;
    int3 center = int3(floor(pos));
    int2 offset = int2(int(lane / 5) - 2, int(lane % 5) - 2);
    int2 xz = clamp(center.xz + offset * max(2, int(round(d.scale * 0.54f))), int2(0), int2(BOX_X - 1, BOX_Z - 1));
    float2 delta = float2(xz - center.xz);
    float weight = 1 / (1 + 0.12f * length_squared(float2(offset)));
    float mass = 0, surface = 0;
    float3 flow = 0;
    if (lane < 25) {
        for (int y = max(0, center.y - 5); y <= min(BOX_Y - 1, center.y + 4); ++y) {
            uint s1 = brick_vel_f16->map[block_index(xz.x >> 3, y >> 3, xz.y >> 3)];
            if (s1 == 0u) continue;
            uint ci = ((s1 - 1u) << 9u) | brick_local_index(xz.x, y, xz.y);
            half4 vm = brick_vel_f16->cells[ci];
            if (vm.w <= 0.0h) continue;
            float m = float(vm.w) * weight;
            mass += m;
            flow += float3(vm.xyz) * m;
            surface = float(y) + 0.65f;
        }
    }
    float2 forward = float2(sin(yaw), cos(yaw));
    float2 right = float2(forward.y, -forward.x);
    float along = dot(delta, forward), across = dot(delta, right);
    float2 h = surface > 0 ? float2(surface, 1) * weight : float2(0);
    float2 mean = simd_sum(h);
    float2 bow = simd_sum(along > 0.4f ? h : float2(0));
    float2 stern = simd_sum(along < -0.4f ? h : float2(0));
    float2 left = simd_sum(across < -0.4f ? h : float2(0));
    float2 starboard = simd_sum(across > 0.4f ? h : float2(0));
    float curl = simd_sum(delta.x * flow.z - delta.y * flow.x);
    flow = simd_sum(flow);
    mass = simd_sum(mass);

    float ts = params.time_scale, dt = 0.36f * ts;
    float pitch = 0, roll = 0;
    float3 q = 0;
    if (lane == 0) {
        vel.y -= 0.30f * dt;
        pitch = clamp(-vel.y * 0.18f, -0.65f, 0.65f);
        roll = clamp(spin * 0.35f, -0.45f, 0.45f);
        if (mass > 0.22f && mean.y > 0) {
            flow /= mass;
            float level = mean.x / mean.y;
            float sub = level + d.scale * 0.16f - pos.y;
            if (sub > -d.scale * 1.15f) {
                vel.y += clamp(sub * 0.48f, -0.35f, 0.85f) * dt;
                vel.y = min(vel.y * (1 - 0.24f * ts), 1.25f);
            }
            vel.xz += (flow.xz - vel.xz) * (0.14f * dt * 2.2f);
            spin += clamp(curl / max(mass * 14, 1.0f), -2.8f, 2.8f) * 0.16f * dt;
            float dh = (stern.y > 0 ? stern.x / stern.y : level) - (bow.y > 0 ? bow.x / bow.y : level);
            float dw = (left.y > 0 ? left.x / left.y : level) - (starboard.y > 0 ? starboard.x / starboard.y : level);
            pitch = clamp(atan2(dh, d.scale * 1.9f) * 1.35f, -0.58f, 0.58f);
            roll = clamp(atan2(dw, d.scale * 1.5f) * 1.35f, -0.55f, 0.55f);
            pitch = clamp(pitch - vel.y * 0.12f, -0.62f, 0.62f);
            roll = clamp(roll + dot(flow.xz - vel.xz, right) * 0.18f, -0.60f, 0.60f);
        }

        if (length_squared(vel) > 14.44f) vel = normalize(vel) * 3.8f;
        pos += vel * dt;
        float radius = d.scale * 0.92f;
        q = deck_point(pos, r);
        float4 hit = river_hit(pos, q, (1u << RIVER_BOX_COUNT) - 1, radius, r);
        if (hit.w < radius) {
            pos += hit.xyz * (radius - hit.w);
            float3 obs = obstacle_velocity(pos, r);
            float3 rel = vel - obs;
            float vn = dot(rel, hit.xyz);
            if (vn < 0) {
                vel = (rel - 1.32f * vn * hit.xyz) * 0.92f + obs;
                spin += (hit.x * rel.z - hit.z * rel.x) * 0.085f;
            }
            q = deck_point(pos, r);
        }
        if (q.z > -135 && q.z < 134 && q.y < d.scale * 0.56f) {
            float3 n = float3(0, r.cosine, r.sine);
            pos += n * (d.scale * 0.56f - q.y);
            vel -= n * (1.28f * min(0.0f, dot(vel, n)));
        }
        float back = r.top_z - 16 + radius * 0.65f;
        if (pos.z < back) { pos.z = back; vel.z = abs(vel.z) * 0.45f; }
        float lo = 18.8f + radius * 0.75f, hi = 209.2f - radius * 0.75f;
        if (pos.x < lo) { pos.x = lo; vel.x = abs(vel.x) * 0.55f; spin += 0.14f; }
        if (pos.x > hi) { pos.x = hi; vel.x = -abs(vel.x) * 0.55f; spin -= 0.14f; }
    }

    uint count = atomic_load_explicit(args + 4, memory_order_relaxed);
    float3 my_pos = simd_broadcast_first(pos);
    float3 my_vel = simd_broadcast_first(vel);
    float my_scale = simd_broadcast_first(d.scale);
    float3 dp = 0, dv = 0;
    float da = 0;
    for (uint j = 1u + lane; j < count; j += 32u) {
        if (j == idx) continue;
        Duck other = ducks[j];
        float3 diff = my_pos - other.pos_yaw.xyz;
        float dist2 = dot(diff, diff), gap = (my_scale + other.scale) * 0.96f;
        if (dist2 >= gap * gap || dist2 < 1e-4f) continue;
        float inv_d = rsqrt(dist2);
        float dist = dist2 * inv_d;
        float3 n = diff * inv_d;
        dp += n * ((gap - dist) * 0.42f);
        float3 rel = my_vel - other.vel_spin.xyz;
        float vn = dot(rel, n);
        if (vn < 0) {
            dv -= n * (vn * 0.65f);
            da += (n.x * rel.z - n.z * rel.x) * 0.06f;
        }
    }
    dp = simd_sum(dp);
    dv = simd_sum(dv);
    da = simd_sum(da);
    if (lane != 0) return;
    pos += dp;
    vel += dv;
    spin += da;

    if (pos.y < 8 || q.z > 158 || pos.z > BOX_Z - 3) return;
    spin = clamp(spin * (1 - 0.10f * ts), -0.95f, 0.95f);
    yaw += spin * dt;
    if (abs(yaw) > M_PI_F) yaw -= copysign(2 * M_PI_F, yaw);
    d.pos_yaw = float4(pos, yaw);
    d.vel_spin = float4(vel, spin);
    d.pitch = mix(d.pitch, pitch, max(0.18f * ts, 0.02f));
    d.roll = mix(d.roll, roll, max(0.18f * ts, 0.02f));
    uint slot = atomic_fetch_add_explicit(args + 1, 1u, memory_order_relaxed);
    output[slot] = d;
}
