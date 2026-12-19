#include "brick_grid.h"

#ifndef P2G1_WG
#define P2G1_WG 256
#endif
#ifndef P2G2_SUB0_WG
#define P2G2_SUB0_WG 128
#endif
#ifndef P2G2_SUB1_WG
#define P2G2_SUB1_WG 128
#endif
#ifndef P2G_MAX_CHUNK
#define P2G_MAX_CHUNK 3072
#endif
#ifndef P2G2_USE_HALF
#define P2G2_USE_HALF 1
#endif

#if P2G_MAX_CHUNK >= 4096
#error "P2G_MAX_CHUNK exceeds 12-bit qps packing"
#endif

typedef half P1T;
typedef half3 P1V3;

#if P2G2_USE_HALF
typedef half P2T;
typedef half2 P2V2;
typedef half3 P2V3;
typedef half4 P2V4;
#else
typedef float P2T;
typedef float2 P2V2;
typedef float3 P2V3;
typedef float4 P2V4;
#endif

inline uint3 load_cell(uint2 r) {
    return uint3(
        (r.x >> 10u) & 255u,
        (r.x >> 28u) | ((r.y & 15u) << 4u),
        (r.y >> 14u) & 511u
    );
}

inline P1V3 load_d1(uint2 r) {
    uint3 f = uint3(r.x, r.x >> 18u, r.y >> 4u) & 1023u;
    return P1V3(float3(f) * (1.0f / 1024.0f) - 0.5f);
}

inline P2V3 load_frac2(uint2 r) {
    uint3 f = uint3(r.x, r.x >> 18u, r.y >> 4u) & 1023u;
    return P2V3(float3(f) * (1.0f / 1024.0f));
}

inline void claim_brick(
    uint bx, uint by, uint bz,
    device BrickMassAtomic* brick_mass,
    device BrickVelMapAtomic* brick_vel_f16,
    device atomic_uint* cur_indirect
) {
    uint bi = block_index(int(bx), int(by), int(bz));
    int cur = atomic_load_explicit(&brick_mass->map[bi], memory_order_relaxed);
    if (cur == 0 && atomic_load_explicit(&brick_mass->hdr[0], memory_order_relaxed) >= MAX_BRICKS) return;
    while (cur == 0) {
        int expected = 0;
        if (atomic_compare_exchange_weak_explicit(
                &brick_mass->map[bi], &expected, -1,
                memory_order_relaxed, memory_order_relaxed)) {
            uint slot = atomic_fetch_add_explicit(&brick_mass->hdr[0], 1u, memory_order_relaxed);
            if (slot < MAX_BRICKS) {
                uint val = slot + 1u;
                atomic_store_explicit(&brick_mass->map[bi], int(val), memory_order_relaxed);
                atomic_store_explicit(&brick_vel_f16->map[bi], val, memory_order_relaxed);
                brick_mass->bricks[slot] = (bx << 16u) | (by << 8u) | bz;
                atomic_fetch_add_explicit(&cur_indirect[0], 1u, memory_order_relaxed);
            } else {
                atomic_store_explicit(&brick_mass->map[bi], 0, memory_order_relaxed);
                atomic_fetch_add_explicit(&brick_mass->hdr[1], 1u, memory_order_relaxed);
            }
            break;
        }
        cur = expected;
    }
}

kernel void alloc_bricks_sub0(
    device const uint4* active_bins         [[buffer(0)]],
    device BrickMassAtomic* brick_mass      [[buffer(1)]],
    device BrickVelMapAtomic* brick_vel_f16 [[buffer(2)]],
    device atomic_uint* cur_indirect        [[buffer(3)]],
    device const uint* b6_ind               [[buffer(4)]],
    uint wg_id                              [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]]
) {
    uint e = (wg_id << 2u) + (lid >> 3u);
    if (e >= b6_ind[3]) return;
    uint4 ab = active_bins[e];
    if (ab.y >= ab.z) return;
    if (e > 0u && active_bins[e - 1u].w == ab.w) return;

    int3 origin = unpack_cell_coord(ab.w) - int3(1);
    uint bx0 = uint(clamp(origin.x, 0, BOX_X - 1)) >> 3u;
    uint bx1 = uint(clamp(origin.x + 7, 0, BOX_X - 1)) >> 3u;
    uint by0 = uint(clamp(origin.y, 0, BOX_Y - 1)) >> 3u;
    uint by1 = uint(clamp(origin.y + 7, 0, BOX_Y - 1)) >> 3u;
    uint bz0 = uint(clamp(origin.z, 0, BOX_Z - 1)) >> 3u;
    uint bz1 = uint(clamp(origin.z + 7, 0, BOX_Z - 1)) >> 3u;

    uint sub = lid & 7u;
    uint bx = bx0 + (sub >> 2u);
    uint by = by0 + ((sub >> 1u) & 1u);
    uint bz = bz0 + (sub & 1u);
    if (bx <= bx1 && by <= by1 && bz <= bz1) {
        claim_brick(bx, by, bz, brick_mass, brick_vel_f16, cur_indirect);
    }
}

kernel void alloc_bricks_sub1(
    device const uint4* active_bins         [[buffer(0)]],
    device BrickMassAtomic* brick_mass      [[buffer(1)]],
    device BrickVelMapAtomic* brick_vel_f16 [[buffer(2)]],
    device atomic_uint* cur_indirect        [[buffer(3)]],
    device const uint* bin_origins          [[buffer(4)]],
    device const uint2* bin_bounds          [[buffer(5)]],
    uint wg_id                              [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]]
) {
    uint4 ab = active_bins[wg_id];
    if (ab.y >= ab.z) return;
    if (lid >= 27u) return;

    int3 o = unpack_cell_coord(bin_origins[wg_id]);
    int3 origin = o - int3(2);
    uint2 bb = bin_bounds[wg_id];
    int3 bb_lo = unpack_cell_coord(bb.x);
    int3 bb_hi = unpack_cell_coord(bb.y);
    int3 lo = max(origin, bb_lo - int3(1));
    int3 hi = min(o + int3(7), bb_hi + int3(1));
    if (lo.x > hi.x || lo.y > hi.y || lo.z > hi.z) return;
    uint bx0 = uint(clamp(lo.x, 0, BOX_X - 1)) >> 3u;
    uint bx1 = uint(clamp(hi.x, 0, BOX_X - 1)) >> 3u;
    uint by0 = uint(clamp(lo.y, 0, BOX_Y - 1)) >> 3u;
    uint by1 = uint(clamp(hi.y, 0, BOX_Y - 1)) >> 3u;
    uint bz0 = uint(clamp(lo.z, 0, BOX_Z - 1)) >> 3u;
    uint bz1 = uint(clamp(hi.z, 0, BOX_Z - 1)) >> 3u;

    uint q = (lid * 171u) >> 9u;
    uint dz = lid - q * 3u;
    uint dx = (q * 171u) >> 9u;
    uint dy = q - dx * 3u;
    uint bx = bx0 + dx;
    uint by = by0 + dy;
    uint bz = bz0 + dz;
    if (bx <= bx1 && by <= by1 && bz <= bz1) {
        claim_brick(bx, by, bz, brick_mass, brick_vel_f16, cur_indirect);
    }
}

kernel void clear_brick_map(
    device BrickMass* brick_mass      [[buffer(0)]],
    device uint* next_indirect        [[buffer(1)]],
    device BrickVelF16* brick_vel_f16 [[buffer(2)]],
    device const uint* prev_indirect  [[buffer(3)]],
    uint gid                          [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        brick_mass->hdr[0] = 0u;
        brick_mass->hdr[1] = 0u;
        next_indirect[0] = 0u;
    }
    uint n = prev_indirect[0];
    for (uint slot = gid; slot < n; slot += 4096u) {
        uint packed = brick_mass->bricks[slot];
        int bx = int(packed >> 16u);
        int by = int((packed >> 8u) & 255u);
        int bz = int(packed & 255u);
        uint bi = block_index(bx, by, bz);
        brick_mass->map[bi] = 0;
        brick_vel_f16->map[bi] = 0u;
    }
}

struct AxisW1 {
    P1V3 x, y, z;
};

inline AxisW1 axis_weights_1(P1V3 d) {
    P1V3 dm = P1T(0.5) - d;
    P1V3 dp = P1T(0.5) + d;
    P1V3 w0 = P1T(0.5) * dm * dm;
    P1V3 w1 = P1T(0.75) - d * d;
    P1V3 w2 = P1T(0.5) * dp * dp;
    return { P1V3(w0.x, w1.x, w2.x), P1V3(w0.y, w1.y, w2.y), P1V3(w0.z, w1.z, w2.z) };
}

inline int f2i_mass(float x) {
    return as_type<int>(x + 8388608.0f) - 0x4B000000;
}

inline int f2i_mass_s(P1T x, float fp_mass) {
    return as_type<int>(fma(float(x), fp_mass, 8388608.0f)) - 0x4B000000;
}

inline uint cell_key8(int3 cell, int3 o) {
    uint3 l = uint3(cell - o);
    return (l.x < 6u && l.y < 6u && l.z < 6u) ? ((l.x * 6u + l.y) * 6u + l.z) : 255u;
}

inline uint cell_key10(int3 cell, int3 o) {
    uint3 l = uint3(cell - o + 1);
    return (l.x < 8u && l.y < 8u && l.z < 8u) ? ((l.x << 6u) | (l.y << 3u) | l.z) : 512u;
}

inline uint quad_slot(uint old_v, uint b, uint nq, uint np) {
    uint r = old_v & 0xFFFFu;
    uint rem = old_v >> 16u;
    uint has_s = rem & 1u;
    uint q_slot = 4u * (b >> 20u) + (r - rem);
    uint p_slot = 4u * nq + 2u * ((b >> 10u) & 1023u) + (r - has_s);
    uint s_slot = 4u * nq + 2u * np + (b & 1023u);
    return (r < has_s) ? s_slot : ((r < rem) ? p_slot : q_slot);
}

inline void perm_store(threadgroup atomic_uint* s_perm, uint slot, uint p, uint start) {
    atomic_fetch_or_explicit(&s_perm[slot >> 1u], (p - start) << ((slot & 1u) << 4u), memory_order_relaxed);
}

inline uint perm_load(threadgroup atomic_uint* s_perm, uint idx, uint start) {
    uint w = atomic_load_explicit(&s_perm[idx >> 1u], memory_order_relaxed);
    return start + ((idx & 1u) != 0u ? (w >> 16u) : (w & 0xFFFFu));
}

inline uint2 perm_load2(threadgroup atomic_uint* s_perm, uint idx, uint start) {
    uint w = atomic_load_explicit(&s_perm[idx >> 1u], memory_order_relaxed);
    return uint2(start + (w & 0xFFFFu), start + (w >> 16u));
}

inline void perm_flush(threadgroup atomic_uint* s_perm, device uint* group_perm, uint start, uint n_words, uint lid) {
    for (uint i = lid; i < n_words; i += P2G1_WG) {
        group_perm[start + i] = atomic_load_explicit(&s_perm[i], memory_order_relaxed);
    }
}

inline void mass_row_tg(threadgroup atomic_int* s_mass, uint row, P1V3 k, float fp_mass) {
    atomic_fetch_add_explicit(&s_mass[row], f2i_mass_s(k.x, fp_mass), memory_order_relaxed);
    atomic_fetch_add_explicit(&s_mass[row + 1u], f2i_mass_s(k.y, fp_mass), memory_order_relaxed);
    atomic_fetch_add_explicit(&s_mass[row + 2u], f2i_mass_s(k.z, fp_mass), memory_order_relaxed);
}

inline void mass_single_tg(threadgroup atomic_int* s_mass, uint lbase, uint sx, uint sy, AxisW1 w, float fp_mass) {
    P1V3 wz = w.z;
    P1V3 x0 = w.y * w.x.x;
    mass_row_tg(s_mass, lbase, wz * x0.x, fp_mass);
    mass_row_tg(s_mass, lbase + sy, wz * x0.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sy, wz * x0.z, fp_mass);
    P1V3 x1 = w.y * w.x.y;
    mass_row_tg(s_mass, lbase + sx, wz * x1.x, fp_mass);
    mass_row_tg(s_mass, lbase + sx + sy, wz * x1.y, fp_mass);
    mass_row_tg(s_mass, lbase + sx + 2u * sy, wz * x1.z, fp_mass);
    P1V3 x2 = w.y * w.x.z;
    mass_row_tg(s_mass, lbase + 2u * sx, wz * x2.x, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + sy, wz * x2.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + 2u * sy, wz * x2.z, fp_mass);
}

inline void mass_pair_tg(threadgroup atomic_int* s_mass, uint lbase, uint sx, uint sy, AxisW1 wa, AxisW1 wb, float fp_mass) {
    P1V3 za = wa.z, zb = wb.z;
    P1V3 a0 = wa.y * wa.x.x, b0 = wb.y * wb.x.x;
    mass_row_tg(s_mass, lbase, za * a0.x + zb * b0.x, fp_mass);
    mass_row_tg(s_mass, lbase + sy, za * a0.y + zb * b0.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sy, za * a0.z + zb * b0.z, fp_mass);
    P1V3 a1 = wa.y * wa.x.y, b1 = wb.y * wb.x.y;
    mass_row_tg(s_mass, lbase + sx, za * a1.x + zb * b1.x, fp_mass);
    mass_row_tg(s_mass, lbase + sx + sy, za * a1.y + zb * b1.y, fp_mass);
    mass_row_tg(s_mass, lbase + sx + 2u * sy, za * a1.z + zb * b1.z, fp_mass);
    P1V3 a2 = wa.y * wa.x.z, b2 = wb.y * wb.x.z;
    mass_row_tg(s_mass, lbase + 2u * sx, za * a2.x + zb * b2.x, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + sy, za * a2.y + zb * b2.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + 2u * sy, za * a2.z + zb * b2.z, fp_mass);
}

inline void mass_quad_tg(threadgroup atomic_int* s_mass, uint lbase, uint sx, uint sy, AxisW1 wa, AxisW1 wb, AxisW1 wc, AxisW1 wd, float fp_mass) {
    P1V3 za = wa.z, zb = wb.z, zc = wc.z, zd = wd.z;
    P1V3 a0 = wa.y * wa.x.x, b0 = wb.y * wb.x.x, c0 = wc.y * wc.x.x, d0 = wd.y * wd.x.x;
    mass_row_tg(s_mass, lbase, za * a0.x + zb * b0.x + zc * c0.x + zd * d0.x, fp_mass);
    mass_row_tg(s_mass, lbase + sy, za * a0.y + zb * b0.y + zc * c0.y + zd * d0.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sy, za * a0.z + zb * b0.z + zc * c0.z + zd * d0.z, fp_mass);
    P1V3 a1 = wa.y * wa.x.y, b1 = wb.y * wb.x.y, c1 = wc.y * wc.x.y, d1 = wd.y * wd.x.y;
    mass_row_tg(s_mass, lbase + sx, za * a1.x + zb * b1.x + zc * c1.x + zd * d1.x, fp_mass);
    mass_row_tg(s_mass, lbase + sx + sy, za * a1.y + zb * b1.y + zc * c1.y + zd * d1.y, fp_mass);
    mass_row_tg(s_mass, lbase + sx + 2u * sy, za * a1.z + zb * b1.z + zc * c1.z + zd * d1.z, fp_mass);
    P1V3 a2 = wa.y * wa.x.z, b2 = wb.y * wb.x.z, c2 = wc.y * wc.x.z, d2 = wd.y * wd.x.z;
    mass_row_tg(s_mass, lbase + 2u * sx, za * a2.x + zb * b2.x + zc * c2.x + zd * d2.x, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + sy, za * a2.y + zb * b2.y + zc * c2.y + zd * d2.y, fp_mass);
    mass_row_tg(s_mass, lbase + 2u * sx + 2u * sy, za * a2.z + zb * b2.z + zc * c2.z + zd * d2.z, fp_mass);
}

inline void mass_global(int3 cidx, AxisW1 w, device BrickMassAtomic* brick_mass, float fp_mass) {
    float3 wx3 = float3(w.x);
    float3 wy3 = float3(w.y);
    float3 wz = float3(w.z) * fp_mass;
    for (int gx = 0; gx < 3; gx++) {
        int rx = cidx.x + gx - 1;
        if (rx < 0 || rx >= BOX_X) continue;
        float wx = wx3[gx];
        for (int gy = 0; gy < 3; gy++) {
            int ry = cidx.y + gy - 1;
            if (ry < 0 || ry >= BOX_Y) continue;
            float wxy = wx * wy3[gy];
            for (int gz = 0; gz < 3; gz++) {
                int rz = cidx.z + gz - 1;
                if (rz < 0 || rz >= BOX_Z) continue;
                int m_fp = f2i_mass(wxy * wz[gz]);
                if (m_fp != 0) {
                    int s1 = atomic_load_explicit(&brick_mass->map[block_index(rx >> 3, ry >> 3, rz >> 3)], memory_order_relaxed);
                    if (s1 > 0) {
                        uint ci = ((uint(s1) - 1u) << 9u) | brick_local_index(rx, ry, rz);
                        atomic_fetch_add_explicit(&brick_mass->cells[ci], m_fp, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

kernel void p2g_1_sub0(
    device const uint2* pos_buf        [[buffer(0)]],
    device uint4* active_bins          [[buffer(1)]],
    device uint* group_perm            [[buffer(2)]],
    device BrickMassAtomic* brick_mass [[buffer(3)]],
    constant SimParams& params         [[buffer(7)]],
    uint wg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint num_sg                        [[simdgroups_per_threadgroup]]
) {
    uint4 ab = active_bins[wg_id];
    uint start = ab.y;
    uint end = ab.z;
    uint count = end - start;
    if (count == 0u) return;

    float fp_mass = FP_MULT * params.particle_mass;
    int ox = int(ab.w >> 20u);
    int oy = int((ab.w >> 10u) & 1023u);
    int oz = int(ab.w & 1023u);
    int3 o = int3(ox, oy, oz);
    int3 o_lo = max(o - int3(1), int3(0));
    uint bx0 = uint(o_lo.x) >> 3u;
    uint by0 = uint(o_lo.y) >> 3u;
    uint bz0 = uint(o_lo.z) >> 3u;

    threadgroup atomic_int s_mass[568];
    threadgroup uint s_base[216];
    threadgroup atomic_uint s_perm[P2G_MAX_CHUNK / 2];
    threadgroup uint s_sg[16];
    threadgroup atomic_uint s_out;
    threadgroup int s_bbase[8];

    uint n_words = (count + 1u) >> 1u;
    for (uint i = lid; i < n_words; i += P2G1_WG) {
        atomic_store_explicit(&s_perm[i], 0u, memory_order_relaxed);
    }
    for (uint i = lid; i < 568u; i += P2G1_WG) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    if (lid == 0u) {
        atomic_store_explicit(&s_out, 0u, memory_order_relaxed);
    }
    if (lid < 8u) {
        uint bx = bx0 + ((lid >> 2u) & 1u);
        uint by = by0 + ((lid >> 1u) & 1u);
        uint bz = bz0 + (lid & 1u);
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            int s1 = atomic_load_explicit(&brick_mass->map[block_index(int(bx), int(by), int(bz))], memory_order_relaxed);
            if (s1 > 0) bbase = int((uint(s1) - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = start + lid; p < end; p += P2G1_WG) {
        uint key = cell_key8(int3(load_cell(pos_buf[p])), o);
        if (key < 216u) {
            atomic_fetch_add_explicit(&s_mass[key], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (lid < 216u) ? uint(atomic_load_explicit(&s_mass[lid], memory_order_relaxed)) : 0u;
    uint qps = ((c >> 2u) << 20u) | (((c >> 1u) & 1u) << 10u) | (c & 1u);
    uint lane_excl = simd_prefix_exclusive_sum(qps);
    uint sg_tot = simd_sum(qps);
    if (lane == 0u) s_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v_sg = (lane < num_sg) ? s_sg[lane] : 0u;
    uint sg_pref = simd_prefix_exclusive_sum(v_sg);
    uint wg_qps = simd_sum(v_sg);
    uint my_sg_base = simd_shuffle(sg_pref, sg);
    if (lid == 0u) active_bins[wg_id].x = wg_qps;
    if (lid < 216u) {
        s_base[lid] = my_sg_base + lane_excl;
        atomic_store_explicit(&s_mass[lid], int((c & 3u) << 16u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nq = wg_qps >> 20u;
    uint np = (wg_qps >> 10u) & 1023u;
    uint ns = wg_qps & 1023u;
    uint n_in = 4u * nq + 2u * np + ns;

    for (uint p = start + lid; p < end; p += P2G1_WG) {
        uint key = cell_key8(int3(load_cell(pos_buf[p])), o);
        uint slot;
        if (key < 216u) {
            uint old_v = uint(atomic_fetch_add_explicit(&s_mass[key], 1, memory_order_relaxed));
            slot = quad_slot(old_v, s_base[key], nq, np);
        } else {
            slot = n_in + atomic_fetch_add_explicit(&s_out, 1u, memory_order_relaxed);
        }
        perm_store(s_perm, slot, p, start);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 216u; i += P2G1_WG) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    perm_flush(s_perm, group_perm, start, n_words, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = lid; qi < nq; qi += P2G1_WG) {
        uint gq = 4u * qi;
        uint2 p01 = perm_load2(s_perm, gq, start);
        uint2 p23 = perm_load2(s_perm, gq + 2u, start);
        uint2 ra = pos_buf[p01.x];
        uint3 l = load_cell(ra) - uint3(o);
        mass_quad_tg(s_mass, l.x * 71u + l.y * 9u + l.z, 71u, 9u,
                     axis_weights_1(load_d1(ra)), axis_weights_1(load_d1(pos_buf[p01.y])),
                     axis_weights_1(load_d1(pos_buf[p23.x])), axis_weights_1(load_d1(pos_buf[p23.y])), fp_mass);
    }
    uint p_base_l = 4u * nq;
    for (uint pi = lid; pi < np; pi += P2G1_WG) {
        uint2 p01 = perm_load2(s_perm, p_base_l + 2u * pi, start);
        uint2 ra = pos_buf[p01.x];
        uint3 l = load_cell(ra) - uint3(o);
        mass_pair_tg(s_mass, l.x * 71u + l.y * 9u + l.z, 71u, 9u,
                     axis_weights_1(load_d1(ra)), axis_weights_1(load_d1(pos_buf[p01.y])), fp_mass);
    }
    uint s_base_l = p_base_l + 2u * np;
    for (uint si = lid; si < ns; si += P2G1_WG) {
        uint2 rs = pos_buf[perm_load(s_perm, s_base_l + si, start)];
        uint3 l = load_cell(rs) - uint3(o);
        mass_single_tg(s_mass, l.x * 71u + l.y * 9u + l.z, 71u, 9u, axis_weights_1(load_d1(rs)), fp_mass);
    }
    uint n_oob = count - n_in;
    if (n_oob > 0u) {
        for (uint oi = lid; oi < n_oob; oi += P2G1_WG) {
            uint2 rs = pos_buf[perm_load(s_perm, n_in + oi, start)];
            mass_global(int3(load_cell(rs)), axis_weights_1(load_d1(rs)), brick_mass, fp_mass);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool interior = (ox >= 1 && ox + 6 < BOX_X && oy >= 1 && oy + 6 < BOX_Y && oz >= 1 && oz + 6 < BOX_Z);
    for (uint idx = lid; idx < 512u; idx += P2G1_WG) {
        uint tx = idx >> 6u;
        uint ty = (idx >> 3u) & 7u;
        uint tz = idx & 7u;
        int m = atomic_load_explicit(&s_mass[tx * 71u + ty * 9u + tz], memory_order_relaxed);
        if (m != 0) {
            int3 g = o + int3(int(tx) - 1, int(ty) - 1, int(tz) - 1);
            if (interior || (g.x >= 0 && g.x < BOX_X && g.y >= 0 && g.y < BOX_Y && g.z >= 0 && g.z < BOX_Z)) {
                uint dbx = (uint(g.x) >> 3u) - bx0;
                uint dby = (uint(g.y) >> 3u) - by0;
                uint dbz = (uint(g.z) >> 3u) - bz0;
                int bbase = s_bbase[(dbx << 2u) | (dby << 1u) | dbz];
                if (bbase >= 0) {
                    atomic_fetch_add_explicit(&brick_mass->cells[uint(bbase) | brick_local_index(g.x, g.y, g.z)], m, memory_order_relaxed);
                }
            }
        }
    }
}

kernel void p2g_1_sub1(
    device const uint2* pos_buf        [[buffer(0)]],
    device uint4* active_bins          [[buffer(1)]],
    device uint* group_perm            [[buffer(2)]],
    device BrickMassAtomic* brick_mass [[buffer(3)]],
    device const uint2* bin_bounds     [[buffer(4)]],
    device const uint* bin_origins     [[buffer(5)]],
    constant SimParams& params         [[buffer(7)]],
    uint wg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint num_sg                        [[simdgroups_per_threadgroup]]
) {
    uint4 ab = active_bins[wg_id];
    uint start = ab.y;
    uint end = ab.z;
    uint count = end - start;
    if (count == 0u) return;

    float fp_mass = FP_MULT * params.particle_mass;
    int3 o = unpack_cell_coord(bin_origins[wg_id]);
    int ox = o.x;
    int oy = o.y;
    int oz = o.z;
    int3 o_lo = max(o - int3(2), int3(0));
    uint bx0 = uint(o_lo.x) >> 3u;
    uint by0 = uint(o_lo.y) >> 3u;
    uint bz0 = uint(o_lo.z) >> 3u;

    threadgroup atomic_int s_mass[1009];
    threadgroup uint s_base[512];
    threadgroup atomic_uint s_perm[P2G_MAX_CHUNK / 2];
    threadgroup uint s_sg[16];
    threadgroup atomic_uint s_out;
    threadgroup int s_bbase[27];

    uint n_words = (count + 1u) >> 1u;
    for (uint i = lid; i < n_words; i += P2G1_WG) {
        atomic_store_explicit(&s_perm[i], 0u, memory_order_relaxed);
    }
    for (uint i = lid; i < 1009u; i += P2G1_WG) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    if (lid == 0u) {
        atomic_store_explicit(&s_out, 0u, memory_order_relaxed);
    }
    if (lid < 27u) {
        uint dx = (lid * 57u) >> 9u;
        uint rem = lid - dx * 9u;
        uint dy = (rem * 171u) >> 9u;
        uint dz = rem - dy * 3u;
        uint bx = bx0 + dx;
        uint by = by0 + dy;
        uint bz = bz0 + dz;
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            int s1 = atomic_load_explicit(&brick_mass->map[block_index(int(bx), int(by), int(bz))], memory_order_relaxed);
            if (s1 > 0) bbase = int((uint(s1) - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = start + lid; p < end; p += P2G1_WG) {
        uint key = cell_key10(int3(load_cell(pos_buf[p])), o);
        if (key < 512u) {
            atomic_fetch_add_explicit(&s_mass[key], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k2 = lid << 1u;
    uint c0 = uint(atomic_load_explicit(&s_mass[k2], memory_order_relaxed));
    uint c1 = uint(atomic_load_explicit(&s_mass[k2 + 1u], memory_order_relaxed));
    uint qps0 = ((c0 >> 2u) << 20u) | (((c0 >> 1u) & 1u) << 10u) | (c0 & 1u);
    uint qps1 = ((c1 >> 2u) << 20u) | (((c1 >> 1u) & 1u) << 10u) | (c1 & 1u);
    uint qps = qps0 + qps1;
    uint lane_excl = simd_prefix_exclusive_sum(qps);
    uint sg_tot = simd_sum(qps);
    if (lane == 0u) s_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v_sg = (lane < num_sg) ? s_sg[lane] : 0u;
    uint sg_pref = simd_prefix_exclusive_sum(v_sg);
    uint wg_qps = simd_sum(v_sg);
    uint my_sg_base = simd_shuffle(sg_pref, sg);
    if (lid == 0u) active_bins[wg_id].x = wg_qps;
    uint base0 = my_sg_base + lane_excl;
    s_base[k2] = base0;
    s_base[k2 + 1u] = base0 + qps0;
    atomic_store_explicit(&s_mass[k2], int((c0 & 3u) << 16u), memory_order_relaxed);
    atomic_store_explicit(&s_mass[k2 + 1u], int((c1 & 3u) << 16u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nq = wg_qps >> 20u;
    uint np = (wg_qps >> 10u) & 1023u;
    uint ns = wg_qps & 1023u;
    uint n_in = 4u * nq + 2u * np + ns;

    for (uint p = start + lid; p < end; p += P2G1_WG) {
        uint key = cell_key10(int3(load_cell(pos_buf[p])), o);
        uint slot;
        if (key < 512u) {
            uint old_v = uint(atomic_fetch_add_explicit(&s_mass[key], 1, memory_order_relaxed));
            slot = quad_slot(old_v, s_base[key], nq, np);
        } else {
            slot = n_in + atomic_fetch_add_explicit(&s_out, 1u, memory_order_relaxed);
        }
        perm_store(s_perm, slot, p, start);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 512u; i += P2G1_WG) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    perm_flush(s_perm, group_perm, start, n_words, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = lid; qi < nq; qi += P2G1_WG) {
        uint gq = 4u * qi;
        uint2 p01 = perm_load2(s_perm, gq, start);
        uint2 p23 = perm_load2(s_perm, gq + 2u, start);
        uint2 ra = pos_buf[p01.x];
        uint3 l = uint3(int3(load_cell(ra)) - o + 1);
        mass_quad_tg(s_mass, l.x * 101u + l.y * 10u + l.z, 101u, 10u,
                     axis_weights_1(load_d1(ra)), axis_weights_1(load_d1(pos_buf[p01.y])),
                     axis_weights_1(load_d1(pos_buf[p23.x])), axis_weights_1(load_d1(pos_buf[p23.y])), fp_mass);
    }
    uint p_base_l = 4u * nq;
    for (uint pi = lid; pi < np; pi += P2G1_WG) {
        uint2 p01 = perm_load2(s_perm, p_base_l + 2u * pi, start);
        uint2 ra = pos_buf[p01.x];
        uint3 l = uint3(int3(load_cell(ra)) - o + 1);
        mass_pair_tg(s_mass, l.x * 101u + l.y * 10u + l.z, 101u, 10u,
                     axis_weights_1(load_d1(ra)), axis_weights_1(load_d1(pos_buf[p01.y])), fp_mass);
    }
    uint s_base_l = p_base_l + 2u * np;
    for (uint si = lid; si < ns; si += P2G1_WG) {
        uint2 rs = pos_buf[perm_load(s_perm, s_base_l + si, start)];
        uint3 l = uint3(int3(load_cell(rs)) - o + 1);
        mass_single_tg(s_mass, l.x * 101u + l.y * 10u + l.z, 101u, 10u, axis_weights_1(load_d1(rs)), fp_mass);
    }
    uint n_oob = count - n_in;
    if (n_oob > 0u) {
        for (uint oi = lid; oi < n_oob; oi += P2G1_WG) {
            uint2 rs = pos_buf[perm_load(s_perm, n_in + oi, start)];
            mass_global(int3(load_cell(rs)), axis_weights_1(load_d1(rs)), brick_mass, fp_mass);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool interior = (ox >= 2 && ox + 7 < BOX_X && oy >= 2 && oy + 7 < BOX_Y && oz >= 2 && oz + 7 < BOX_Z);
    uint2 bb = bin_bounds[wg_id];
    int lx0 = max(int((bb.x >> 20u) & 1023u) - ox + 1, 0);
    int lx1 = min(int((bb.y >> 20u) & 1023u) - ox + 1, 7);
    int ly0 = max(int((bb.x >> 10u) & 1023u) - oy + 1, 0);
    int ly1 = min(int((bb.y >> 10u) & 1023u) - oy + 1, 7);
    int lz0 = max(int(bb.x & 1023u) - oz + 1, 0);
    int lz1 = min(int(bb.y & 1023u) - oz + 1, 7);

    if (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1) {
        uint wx = uint(lx1 - lx0 + 3);
        uint wy = uint(ly1 - ly0 + 3);
        uint wz = uint(lz1 - lz0 + 3);
        uint wyz = wy * wz;
        for (uint col = lid; col < wyz; col += P2G1_WG) {
            uint dy = col / wz;
            uint dz = col - dy * wz;
            uint tx0 = uint(lx0);
            uint ty = uint(ly0) + dy;
            uint tz = uint(lz0) + dz;
            int gy = oy + int(ty) - 2;
            int gz = oz + int(tz) - 2;
            bool yz_in = interior || (gy >= 0 && gy < BOX_Y && gz >= 0 && gz < BOX_Z);
            uint dbyz = yz_in ? (((uint(max(gy, 0)) >> 3u) - by0) * 3u + ((uint(max(gz, 0)) >> 3u) - bz0)) : 0u;
            uint loc_yz = uint(((gy & 7) << 3) | (gz & 7));
            uint si = tx0 * 101u + ty * 10u + tz;
            for (uint dx = 0u; dx < wx; dx++) {
                int m = atomic_load_explicit(&s_mass[si], memory_order_relaxed);
                if (m != 0) {
                    int gx = ox + int(tx0 + dx) - 2;
                    if (interior || (yz_in && gx >= 0 && gx < BOX_X)) {
                        uint dbx = (uint(gx) >> 3u) - bx0;
                        int bbase = s_bbase[dbx * 9u + dbyz];
                        if (bbase >= 0) {
                            atomic_fetch_add_explicit(&brick_mass->cells[uint(bbase) | uint((gx & 7) << 6) | loc_yz], m, memory_order_relaxed);
                        }
                    }
                }
                si += 101u;
            }
        }
    }
}

struct AxisW {
    P2V3 x, y, z;
};

struct Affine {
    P2V3 vc, t0, t1, t2;
};

inline AxisW axis_weights_p(P2V3 frac) {
    P2V3 omf = P2T(1.0) - frac;
    P2V3 w0 = P2T(0.5) * omf * omf;
    P2V3 w2 = P2T(0.5) * frac * frac;
    P2V3 w1 = P2T(1.0) - w0 - w2;
    return { P2V3(w0.x, w1.x, w2.x), P2V3(w0.y, w1.y, w2.y), P2V3(w0.z, w1.z, w2.z) };
}

inline Affine particle_affine(
    VelCDataH vcd, P2V3 frac, P2T raw_density,
    P2T four_dt_visc, P2T four_dt_stiff
) {
    P2T density = max(raw_density, P2T(1e-4));
    P2T volume = P2T(1.0) / density;
    P2T ratio = min(density * P2T(0.25), P2T(3.0));
    P2T r2 = ratio * ratio;
    P2T pressure_x = max(P2T(0.0), r2 * r2 * ratio - P2T(1.0));

    P2T c0 = P2T(vcd.c0.x), c3 = P2T(vcd.c0.y), c6 = P2T(vcd.c0.z);
    P2T c1 = P2T(vcd.c1.x), c4 = P2T(vcd.c1.y), c7 = P2T(vcd.c1.z);
    P2T c2 = P2T(vcd.c2.x), c5 = P2T(vcd.c2.y), c8 = P2T(vcd.c2.z);

    P2T alpha = min(volume * four_dt_visc, P2T(0.45));
    P2T p_diag = (volume * pressure_x) * four_dt_stiff;
    P2T om_a2 = fma(P2T(-2.0), alpha, P2T(1.0));
    P2T a01 = alpha * (c3 + c1);
    P2T a02 = alpha * (c6 + c2);
    P2T a12 = alpha * (c7 + c5);

    P2V3 t0 = P2V3(fma(om_a2, c0, p_diag), c3 - a01, c6 - a02);
    P2V3 t1 = P2V3(c1 - a01, fma(om_a2, c4, p_diag), c7 - a12);
    P2V3 t2 = P2V3(c2 - a02, c5 - a12, fma(om_a2, c8, p_diag));
    P2V3 d = frac - P2V3(P2T(0.5));
    P2V3 vc = fma(-P2V3(d.z), t2, fma(-P2V3(d.y), t1, fma(-P2V3(d.x), t0, P2V3(vcd.vel))));
    return { vc, t0, t1, t2 };
}

inline P2T mass_row(threadgroup const half* s_mass, uint r, P2V3 wz) {
    return P2T(s_mass[r]) * wz.x + P2T(s_mass[r + 1u]) * wz.y + P2T(s_mass[r + 2u]) * wz.z;
}

inline P2T mass_slab(threadgroup const half* s_mass, uint b, uint sy, AxisW w) {
    return w.y.x * mass_row(s_mass, b, w.z)
         + w.y.y * mass_row(s_mass, b + sy, w.z)
         + w.y.z * mass_row(s_mass, b + 2u * sy, w.z);
}

inline P2T density_single(threadgroup const half* s_mass, uint lbase, uint sx, uint sy, AxisW w) {
    return w.x.x * mass_slab(s_mass, lbase, sy, w)
         + w.x.y * mass_slab(s_mass, lbase + sx, sy, w)
         + w.x.z * mass_slab(s_mass, lbase + 2u * sx, sy, w);
}

inline P2V2 mass_row_pair(threadgroup const half* s_mass, uint r, P2V3 wza, P2V3 wzb) {
    P2T m0 = P2T(s_mass[r]), m1 = P2T(s_mass[r + 1u]), m2 = P2T(s_mass[r + 2u]);
    return P2V2(m0 * wza.x + m1 * wza.y + m2 * wza.z,
                m0 * wzb.x + m1 * wzb.y + m2 * wzb.z);
}

inline P2V2 mass_slab_pair(threadgroup const half* s_mass, uint b, uint sy, AxisW wa, AxisW wb) {
    P2V2 r0 = mass_row_pair(s_mass, b, wa.z, wb.z);
    P2V2 r1 = mass_row_pair(s_mass, b + sy, wa.z, wb.z);
    P2V2 r2 = mass_row_pair(s_mass, b + 2u * sy, wa.z, wb.z);
    return P2V2(wa.y.x * r0.x + wa.y.y * r1.x + wa.y.z * r2.x,
                wb.y.x * r0.y + wb.y.y * r1.y + wb.y.z * r2.y);
}

inline P2V2 density_pair(threadgroup const half* s_mass, uint lbase, uint sx, uint sy, AxisW wa, AxisW wb) {
    P2V2 s0 = mass_slab_pair(s_mass, lbase, sy, wa, wb);
    P2V2 s1 = mass_slab_pair(s_mass, lbase + sx, sy, wa, wb);
    P2V2 s2 = mass_slab_pair(s_mass, lbase + 2u * sx, sy, wa, wb);
    return P2V2(wa.x.x * s0.x + wa.x.y * s1.x + wa.x.z * s2.x,
                wb.x.x * s0.y + wb.x.y * s1.y + wb.x.z * s2.y);
}

inline P2V4 mass_row_quad(threadgroup const half* s_mass, uint r, P2V3 wza, P2V3 wzb, P2V3 wzc, P2V3 wzd) {
    P2T m0 = P2T(s_mass[r]), m1 = P2T(s_mass[r + 1u]), m2 = P2T(s_mass[r + 2u]);
    return P2V4(m0 * wza.x + m1 * wza.y + m2 * wza.z,
                m0 * wzb.x + m1 * wzb.y + m2 * wzb.z,
                m0 * wzc.x + m1 * wzc.y + m2 * wzc.z,
                m0 * wzd.x + m1 * wzd.y + m2 * wzd.z);
}

inline P2V4 mass_slab_quad(threadgroup const half* s_mass, uint b, uint sy, AxisW wa, AxisW wb, AxisW wc, AxisW wd) {
    P2V4 r0 = mass_row_quad(s_mass, b, wa.z, wb.z, wc.z, wd.z);
    P2V4 r1 = mass_row_quad(s_mass, b + sy, wa.z, wb.z, wc.z, wd.z);
    P2V4 r2 = mass_row_quad(s_mass, b + 2u * sy, wa.z, wb.z, wc.z, wd.z);
    return P2V4(wa.y.x, wb.y.x, wc.y.x, wd.y.x) * r0
         + P2V4(wa.y.y, wb.y.y, wc.y.y, wd.y.y) * r1
         + P2V4(wa.y.z, wb.y.z, wc.y.z, wd.y.z) * r2;
}

inline P2V4 density_quad(threadgroup const half* s_mass, uint lbase, uint sx, uint sy, AxisW wa, AxisW wb, AxisW wc, AxisW wd) {
    P2V4 s0 = mass_slab_quad(s_mass, lbase, sy, wa, wb, wc, wd);
    P2V4 s1 = mass_slab_quad(s_mass, lbase + sx, sy, wa, wb, wc, wd);
    P2V4 s2 = mass_slab_quad(s_mass, lbase + 2u * sx, sy, wa, wb, wc, wd);
    return P2V4(wa.x.x, wb.x.x, wc.x.x, wd.x.x) * s0
         + P2V4(wa.x.y, wb.x.y, wc.x.y, wd.x.y) * s1
         + P2V4(wa.x.z, wb.x.z, wc.x.z, wd.x.z) * s2;
}

inline void add_mom_tg(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint idx, P2V3 m, float fp_mom
) {
    float3 mf = float3(m) * fp_mom;
    atomic_fetch_add_explicit(&s_px[idx], int(mf.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&s_py[idx], int(mf.y), memory_order_relaxed);
    atomic_fetch_add_explicit(&s_pz[idx], int(mf.z), memory_order_relaxed);
}

inline void scatter_row_single(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint row, P2T wxy, P2V3 txy, P2V3 t2, P2V3 wz, float fp_mom
) {
    add_mom_tg(s_px, s_py, s_pz, row,      (txy - t2) * (wxy * wz.x), fp_mom);
    add_mom_tg(s_px, s_py, s_pz, row + 1u, txy        * (wxy * wz.y), fp_mom);
    add_mom_tg(s_px, s_py, s_pz, row + 2u, (txy + t2) * (wxy * wz.z), fp_mom);
}

inline void scatter_row_pair(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint row,
    P2T wxya, P2V3 txya, P2V3 t2a, P2V3 wza,
    P2T wxyb, P2V3 txyb, P2V3 t2b, P2V3 wzb,
    float fp_mom
) {
    add_mom_tg(s_px, s_py, s_pz, row,      (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x), fp_mom);
    add_mom_tg(s_px, s_py, s_pz, row + 1u, txya         * (wxya * wza.y) + txyb         * (wxyb * wzb.y), fp_mom);
    add_mom_tg(s_px, s_py, s_pz, row + 2u, (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z), fp_mom);
}

inline void scatter_row_quad(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint row,
    P2T wxya, P2V3 txya, P2V3 t2a, P2V3 wza,
    P2T wxyb, P2V3 txyb, P2V3 t2b, P2V3 wzb,
    P2T wxyc, P2V3 txyc, P2V3 t2c, P2V3 wzc,
    P2T wxyd, P2V3 txyd, P2V3 t2d, P2V3 wzd,
    float fp_mom
) {
    P2V3 m0 = (txya - t2a) * (wxya * wza.x);
    m0 = fma(txyb - t2b, P2V3(wxyb * wzb.x), m0);
    m0 = fma(txyc - t2c, P2V3(wxyc * wzc.x), m0);
    m0 = fma(txyd - t2d, P2V3(wxyd * wzd.x), m0);
    add_mom_tg(s_px, s_py, s_pz, row, m0, fp_mom);

    P2V3 m1 = txya * (wxya * wza.y);
    m1 = fma(txyb, P2V3(wxyb * wzb.y), m1);
    m1 = fma(txyc, P2V3(wxyc * wzc.y), m1);
    m1 = fma(txyd, P2V3(wxyd * wzd.y), m1);
    add_mom_tg(s_px, s_py, s_pz, row + 1u, m1, fp_mom);

    P2V3 m2 = (txya + t2a) * (wxya * wza.z);
    m2 = fma(txyb + t2b, P2V3(wxyb * wzb.z), m2);
    m2 = fma(txyc + t2c, P2V3(wxyc * wzc.z), m2);
    m2 = fma(txyd + t2d, P2V3(wxyd * wzd.z), m2);
    add_mom_tg(s_px, s_py, s_pz, row + 2u, m2, fp_mom);
}

inline void scatter_single_tg(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint lbase, uint sx, uint sy, AxisW w, Affine a, float fp_mom
) {
    P2V3 tx0 = a.vc - a.t0;
    scatter_row_single(s_px, s_py, s_pz, lbase,           w.x.x * w.y.x, tx0 - a.t1, a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, lbase + sy,      w.x.x * w.y.y, tx0,        a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, lbase + 2u * sy, w.x.x * w.y.z, tx0 + a.t1, a.t2, w.z, fp_mom);
    uint bx1 = lbase + sx;
    scatter_row_single(s_px, s_py, s_pz, bx1,             w.x.y * w.y.x, a.vc - a.t1, a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, bx1 + sy,        w.x.y * w.y.y, a.vc,        a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, bx1 + 2u * sy,   w.x.y * w.y.z, a.vc + a.t1, a.t2, w.z, fp_mom);
    uint bx2 = bx1 + sx;
    P2V3 tx2 = a.vc + a.t0;
    scatter_row_single(s_px, s_py, s_pz, bx2,             w.x.z * w.y.x, tx2 - a.t1, a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, bx2 + sy,        w.x.z * w.y.y, tx2,        a.t2, w.z, fp_mom);
    scatter_row_single(s_px, s_py, s_pz, bx2 + 2u * sy,   w.x.z * w.y.z, tx2 + a.t1, a.t2, w.z, fp_mom);
}

inline void scatter_pair_tg(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint lbase, uint sx, uint sy, AxisW wa, Affine a, AxisW wb, Affine b, float fp_mom
) {
    P2V3 ta0 = a.vc - a.t0, tb0 = b.vc - b.t0;
    scatter_row_pair(s_px, s_py, s_pz, lbase,           wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, lbase + sy,      wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, lbase + 2u * sy, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z, fp_mom);
    uint bx1 = lbase + sx;
    scatter_row_pair(s_px, s_py, s_pz, bx1,             wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, bx1 + sy,        wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, bx1 + 2u * sy,   wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z, fp_mom);
    uint bx2 = bx1 + sx;
    P2V3 ta2 = a.vc + a.t0, tb2 = b.vc + b.t0;
    scatter_row_pair(s_px, s_py, s_pz, bx2,             wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, bx2 + sy,        wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z, fp_mom);
    scatter_row_pair(s_px, s_py, s_pz, bx2 + 2u * sy,   wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z, fp_mom);
}

inline void scatter_quad_tg(
    threadgroup atomic_int* s_px, threadgroup atomic_int* s_py, threadgroup atomic_int* s_pz,
    uint lbase, uint sx, uint sy,
    P2V3 fa, Affine a, P2V3 fb, Affine b, P2V3 fc, Affine c, P2V3 fd, Affine d,
    float fp_mom
) {
    AxisW wa = axis_weights_p(fa);
    AxisW wb = axis_weights_p(fb);
    AxisW wc = axis_weights_p(fc);
    AxisW wd = axis_weights_p(fd);
    for (uint dx = 0u; dx < 3u; dx++) {
        uint bx = lbase + dx * sx;
        P2T rx = P2T(float(dx) - 1.0f);
        P2T wxa = wa.x[dx]; P2V3 txa = fma(P2V3(rx), a.t0, a.vc);
        P2T wxb = wb.x[dx]; P2V3 txb = fma(P2V3(rx), b.t0, b.vc);
        P2T wxc = wc.x[dx]; P2V3 txc = fma(P2V3(rx), c.t0, c.vc);
        P2T wxd = wd.x[dx]; P2V3 txd = fma(P2V3(rx), d.t0, d.vc);
        for (uint dy = 0u; dy < 3u; dy++) {
            P2T ry = P2T(float(dy) - 1.0f);
            scatter_row_quad(s_px, s_py, s_pz, bx + dy * sy,
                             wxa * wa.y[dy], fma(P2V3(ry), a.t1, txa), a.t2, wa.z,
                             wxb * wb.y[dy], fma(P2V3(ry), b.t1, txb), b.t2, wb.z,
                             wxc * wc.y[dy], fma(P2V3(ry), c.t1, txc), c.t2, wc.z,
                             wxd * wd.y[dy], fma(P2V3(ry), d.t1, txd), d.t2, wd.z,
                             fp_mom);
        }
    }
}

inline void p2g_global(
    uint2 r, VelCDataH vcd,
    device const BrickMass* brick_mass, device BrickVelAtomic* brick_vel,
    P2T four_dt_visc, P2T four_dt_stiff, float fp_mom
) {
    int3 cidx = int3(load_cell(r));
    P2V3 frac = load_frac2(r);
    AxisW w = axis_weights_p(frac);

    float raw_density = 0.0f;
    for (int gx = 0; gx < 3; gx++) {
        int rx = cidx.x + gx - 1;
        if (rx < 0 || rx >= BOX_X) continue;
        float wx = float(w.x[gx]);
        for (int gy = 0; gy < 3; gy++) {
            int ry = cidx.y + gy - 1;
            if (ry < 0 || ry >= BOX_Y) continue;
            float wxy = wx * float(w.y[gy]);
            for (int gz = 0; gz < 3; gz++) {
                int rz = cidx.z + gz - 1;
                if (rz < 0 || rz >= BOX_Z) continue;
                int s1 = brick_mass->map[block_index(rx >> 3, ry >> 3, rz >> 3)];
                if (s1 > 0) {
                    uint ci = ((uint(s1) - 1u) << 9u) | brick_local_index(rx, ry, rz);
                    raw_density += wxy * float(w.z[gz]) * float(brick_mass->cells[ci]);
                }
            }
        }
    }

    Affine a = particle_affine(vcd, frac, P2T(raw_density * INV_FP_MULT), four_dt_visc, four_dt_stiff);
    float3 avc = float3(a.vc), at0 = float3(a.t0), at1 = float3(a.t1), at2 = float3(a.t2);
    for (int gx = 0; gx < 3; gx++) {
        int rx = cidx.x + gx - 1;
        if (rx < 0 || rx >= BOX_X) continue;
        float wx = float(w.x[gx]);
        float3 tx = avc + float(gx - 1) * at0;
        for (int gy = 0; gy < 3; gy++) {
            int ry = cidx.y + gy - 1;
            if (ry < 0 || ry >= BOX_Y) continue;
            float wxy = wx * float(w.y[gy]);
            float3 txy = tx + float(gy - 1) * at1;
            for (int gz = 0; gz < 3; gz++) {
                int rz = cidx.z + gz - 1;
                if (rz < 0 || rz >= BOX_Z) continue;
                int s1 = brick_mass->map[block_index(rx >> 3, ry >> 3, rz >> 3)];
                if (s1 <= 0) continue;
                uint bslot = uint(s1) - 1u;
                uint loc = brick_local_index(rx, ry, rz);
                if (brick_mass->cells[(bslot << 9u) | loc] <= 0) continue;
                float3 m = (txy + float(gz - 1) * at2) * (wxy * float(w.z[gz]) * fp_mom);
                int ix = int(m.x), iy = int(m.y), iz = int(m.z);
                if (ix != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vx[loc], ix, memory_order_relaxed);
                if (iy != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vy[loc], iy, memory_order_relaxed);
                if (iz != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vz[loc], iz, memory_order_relaxed);
            }
        }
    }
}

kernel void p2g_2_sub0(
    device const uint2* pos_buf        [[buffer(0)]],
    device const uint4* vel_c_buf      [[buffer(1)]],
    device const uint4* active_bins    [[buffer(2)]],
    device const uint* group_perm      [[buffer(3)]],
    device const BrickMass* brick_mass [[buffer(4)]],
    device BrickVelAtomic* brick_vel   [[buffer(5)]],
    constant SimParams& params         [[buffer(6)]],
    device const uint* perm_buf        [[buffer(7)]],
    uint wg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]]
) {
    uint4 ab = active_bins[wg_id];
    uint start = ab.y;
    uint end = ab.z;
    uint count = end - start;
    if (count == 0u) return;

    float sim_dt4 = 4.0f * params.sim_dt;
    float fp_mom = FP_MULT * params.particle_mass;
    P2T four_dt_visc = P2T(sim_dt4 * 0.1f);
    P2T four_dt_stiff = P2T(sim_dt4 * 3.0f);

    int ox = int(ab.w >> 20u);
    int oy = int((ab.w >> 10u) & 1023u);
    int oz = int(ab.w & 1023u);
    int3 o = int3(ox, oy, oz);
    int3 o_lo = max(o - int3(1), int3(0));
    uint bx0 = uint(o_lo.x) >> 3u;
    uint by0 = uint(o_lo.y) >> 3u;
    uint bz0 = uint(o_lo.z) >> 3u;
    bool interior = (ox >= 1 && ox + 6 < BOX_X && oy >= 1 && oy + 6 < BOX_Y && oz >= 1 && oz + 6 < BOX_Z);

    threadgroup half s_mass[568];
    threadgroup atomic_int s_px[568];
    threadgroup atomic_int s_py[568];
    threadgroup atomic_int s_pz[568];
    threadgroup int s_bbase[8];

    if (lid < 8u) {
        uint bx = bx0 + ((lid >> 2u) & 1u);
        uint by = by0 + ((lid >> 1u) & 1u);
        uint bz = bz0 + (lid & 1u);
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            int s1 = brick_mass->map[block_index(int(bx), int(by), int(bz))];
            if (s1 > 0) bbase = int((uint(s1) - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ty0 = (lid >> 3u) & 7u;
    uint tz0 = lid & 7u;
    int gy0 = oy + int(ty0) - 1;
    int gz0 = oz + int(tz0) - 1;
    bool yz_in = interior || (gy0 >= 0 && gy0 < BOX_Y && gz0 >= 0 && gz0 < BOX_Z);
    uint base_si = ty0 * 9u + tz0;
    uint tx_init = lid >> 6u;
    uint tx_step = P2G2_SUB0_WG >> 6u;

    for (uint tx = tx_init; tx < 8u; tx += tx_step) {
        uint si = tx * 71u + base_si;
        int gx = ox + int(tx) - 1;
        half m = 0.0h;
        if (interior || (yz_in && gx >= 0 && gx < BOX_X)) {
            uint dbx = (uint(gx) >> 3u) - bx0;
            uint dby = (uint(gy0) >> 3u) - by0;
            uint dbz = (uint(gz0) >> 3u) - bz0;
            int bbase = s_bbase[(dbx << 2u) | (dby << 1u) | dbz];
            if (bbase >= 0) {
                m = half(float(brick_mass->cells[uint(bbase) | brick_local_index(gx, gy0, gz0)]) * INV_FP_MULT);
            }
        }
        s_mass[si] = m;
        atomic_store_explicit(&s_px[si], 0, memory_order_relaxed);
        atomic_store_explicit(&s_py[si], 0, memory_order_relaxed);
        atomic_store_explicit(&s_pz[si], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nq = ab.x >> 20u;
    uint np = (ab.x >> 10u) & 1023u;
    uint ns = ab.x & 1023u;
    uint np_all = 2u * nq + np;
    uint n_in = 2u * np_all + ns;

    for (uint q = lid; q < nq; q += P2G2_SUB0_WG) {
        uint w0 = group_perm[start + 2u * q];
        uint w1 = group_perm[start + 2u * q + 1u];
        uint pa = start + (w0 & 0xFFFFu);
        uint pb = start + (w0 >> 16u);
        uint pc = start + (w1 & 0xFFFFu);
        uint pd = start + (w1 >> 16u);
        uint spa = perm_buf[pa], spb = perm_buf[pb], spc = perm_buf[pc], spd = perm_buf[pd];
        uint2 ra = pos_buf[pa];
        P2V3 fa = load_frac2(ra);
        P2V3 fb = load_frac2(pos_buf[pb]);
        P2V3 fc = load_frac2(pos_buf[pc]);
        P2V3 fd = load_frac2(pos_buf[pd]);
        uint3 l = load_cell(ra) - uint3(o);
        uint lbase = l.x * 71u + l.y * 9u + l.z;
        P2V4 dens = density_quad(s_mass, lbase, 71u, 9u,
                                 axis_weights_p(fa), axis_weights_p(fb), axis_weights_p(fc), axis_weights_p(fd));
        Affine aa = particle_affine(unpack_vel_c_h(vel_c_buf[spa]), fa, dens.x, four_dt_visc, four_dt_stiff);
        Affine abf = particle_affine(unpack_vel_c_h(vel_c_buf[spb]), fb, dens.y, four_dt_visc, four_dt_stiff);
        Affine ac = particle_affine(unpack_vel_c_h(vel_c_buf[spc]), fc, dens.z, four_dt_visc, four_dt_stiff);
        Affine ad = particle_affine(unpack_vel_c_h(vel_c_buf[spd]), fd, dens.w, four_dt_visc, four_dt_stiff);
        scatter_quad_tg(s_px, s_py, s_pz, lbase, 71u, 9u, fa, aa, fb, abf, fc, ac, fd, ad, fp_mom);
    }

    uint p_base_w = start + 2u * nq;
    for (uint pi = lid; pi < np; pi += P2G2_SUB0_WG) {
        uint pair = group_perm[p_base_w + pi];
        uint pa = start + (pair & 0xFFFFu);
        uint pb = start + (pair >> 16u);
        uint2 ra = pos_buf[pa];
        P2V3 fa = load_frac2(ra);
        P2V3 fb = load_frac2(pos_buf[pb]);
        uint3 l = load_cell(ra) - uint3(o);
        uint lbase = l.x * 71u + l.y * 9u + l.z;
        AxisW wa = axis_weights_p(fa);
        AxisW wb = axis_weights_p(fb);
        P2V2 dens = density_pair(s_mass, lbase, 71u, 9u, wa, wb);
        Affine aa = particle_affine(unpack_vel_c_h(vel_c_buf[perm_buf[pa]]), fa, dens.x, four_dt_visc, four_dt_stiff);
        Affine abf = particle_affine(unpack_vel_c_h(vel_c_buf[perm_buf[pb]]), fb, dens.y, four_dt_visc, four_dt_stiff);
        scatter_pair_tg(s_px, s_py, s_pz, lbase, 71u, 9u, wa, aa, wb, abf, fp_mom);
    }

    uint s_base_l = 2u * np_all;
    for (uint si = lid; si < ns; si += P2G2_SUB0_WG) {
        uint idx_l = s_base_l + si;
        uint w = group_perm[start + (idx_l >> 1u)];
        uint p = start + ((idx_l & 1u) != 0u ? (w >> 16u) : (w & 0xFFFFu));
        uint2 rs = pos_buf[p];
        P2V3 frac = load_frac2(rs);
        uint3 l = load_cell(rs) - uint3(o);
        uint lbase = l.x * 71u + l.y * 9u + l.z;
        AxisW aw = axis_weights_p(frac);
        P2T dens = density_single(s_mass, lbase, 71u, 9u, aw);
        Affine af = particle_affine(unpack_vel_c_h(vel_c_buf[perm_buf[p]]), frac, dens, four_dt_visc, four_dt_stiff);
        scatter_single_tg(s_px, s_py, s_pz, lbase, 71u, 9u, aw, af, fp_mom);
    }

    uint n_oob = count - n_in;
    if (n_oob > 0u) {
        for (uint oi = lid; oi < n_oob; oi += P2G2_SUB0_WG) {
            uint idx_l = n_in + oi;
            uint w = group_perm[start + (idx_l >> 1u)];
            uint p = start + ((idx_l & 1u) != 0u ? (w >> 16u) : (w & 0xFFFFu));
            uint sp = perm_buf[p];
            p2g_global(pos_buf[p], unpack_vel_c_h(vel_c_buf[sp]),
                       brick_mass, brick_vel, four_dt_visc, four_dt_stiff, fp_mom);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tx = tx_init; tx < 8u; tx += tx_step) {
        uint si = tx * 71u + base_si;
        if (s_mass[si] > 0.0h) {
            int px = atomic_load_explicit(&s_px[si], memory_order_relaxed);
            int py = atomic_load_explicit(&s_py[si], memory_order_relaxed);
            int pz = atomic_load_explicit(&s_pz[si], memory_order_relaxed);
            if ((px | py | pz) != 0) {
                int gx = ox + int(tx) - 1;
                if (interior || (yz_in && gx >= 0 && gx < BOX_X)) {
                    uint dbx = (uint(gx) >> 3u) - bx0;
                    uint dby = (uint(gy0) >> 3u) - by0;
                    uint dbz = (uint(gz0) >> 3u) - bz0;
                    int bbase = s_bbase[(dbx << 2u) | (dby << 1u) | dbz];
                    if (bbase >= 0) {
                        uint bslot = uint(bbase) >> 9u;
                        uint loc = brick_local_index(gx, gy0, gz0);
                        if (px != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vx[loc], px, memory_order_relaxed);
                        if (py != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vy[loc], py, memory_order_relaxed);
                        if (pz != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vz[loc], pz, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

kernel void p2g_2_sub1(
    device const uint2* pos_buf        [[buffer(0)]],
    device const uint4* vel_c_buf      [[buffer(1)]],
    device const uint4* active_bins    [[buffer(2)]],
    device const uint* group_perm      [[buffer(3)]],
    device const BrickMass* brick_mass [[buffer(4)]],
    device BrickVelAtomic* brick_vel   [[buffer(5)]],
    constant SimParams& params         [[buffer(6)]],
    device const uint2* bin_bounds     [[buffer(7)]],
    device const uint* bin_origins     [[buffer(8)]],
    uint wg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]]
) {
    uint4 ab = active_bins[wg_id];
    uint start = ab.y;
    uint end = ab.z;
    uint count = end - start;
    if (count == 0u) return;

    float sim_dt4 = 4.0f * params.sim_dt;
    float fp_mom = FP_MULT * params.particle_mass;
    P2T four_dt_visc = P2T(sim_dt4 * 0.1f);
    P2T four_dt_stiff = P2T(sim_dt4 * 3.0f);

    int3 o = unpack_cell_coord(bin_origins[wg_id]);
    int ox = o.x;
    int oy = o.y;
    int oz = o.z;
    int3 o_lo = max(o - int3(2), int3(0));
    uint bx0 = uint(o_lo.x) >> 3u;
    uint by0 = uint(o_lo.y) >> 3u;
    uint bz0 = uint(o_lo.z) >> 3u;
    bool interior = (ox >= 2 && ox + 7 < BOX_X && oy >= 2 && oy + 7 < BOX_Y && oz >= 2 && oz + 7 < BOX_Z);

    threadgroup half s_mass[1009];
    threadgroup atomic_int s_px[1009];
    threadgroup atomic_int s_py[1009];
    threadgroup atomic_int s_pz[1009];
    threadgroup int s_bbase[27];

    if (lid < 27u) {
        uint dx = (lid * 57u) >> 9u;
        uint rem = lid - dx * 9u;
        uint dy = (rem * 171u) >> 9u;
        uint dz = rem - dy * 3u;
        uint bx = bx0 + dx;
        uint by = by0 + dy;
        uint bz = bz0 + dz;
        int bbase = -1;
        if (bx < BLOCKS_X && by < BLOCKS_Y && bz < BLOCKS_Z) {
            int s1 = brick_mass->map[block_index(int(bx), int(by), int(bz))];
            if (s1 > 0) bbase = int((uint(s1) - 1u) << 9u);
        }
        s_bbase[lid] = bbase;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 bb = bin_bounds[wg_id];
    int lx0 = max(int((bb.x >> 20u) & 1023u) - ox + 1, 0);
    int lx1 = min(int((bb.y >> 20u) & 1023u) - ox + 1, 7);
    int ly0 = max(int((bb.x >> 10u) & 1023u) - oy + 1, 0);
    int ly1 = min(int((bb.y >> 10u) & 1023u) - oy + 1, 7);
    int lz0 = max(int(bb.x & 1023u) - oz + 1, 0);
    int lz1 = min(int(bb.y & 1023u) - oz + 1, 7);
    bool has_box = (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1);
    uint tx0 = uint(lx0), ty0 = uint(ly0), tz0 = uint(lz0);
    uint wx = uint(lx1 - lx0 + 3), wy = uint(ly1 - ly0 + 3), wz = uint(lz1 - lz0 + 3);
    uint wyz = wy * wz;

    if (has_box) {
        uint slices = (wyz <= (P2G2_SUB1_WG >> 1u)) ? 2u : 1u;
        for (uint idx = lid; idx < slices * wyz; idx += P2G2_SUB1_WG) {
            uint half_id = (idx >= wyz) ? 1u : 0u;
            uint col = idx - half_id * wyz;
            uint dy = col / wz;
            uint dz = col - dy * wz;
            uint dx_mid = wx >> 1u;
            uint dx_lo = (half_id == 1u) ? dx_mid : 0u;
            uint dx_hi = (slices == 2u && half_id == 0u) ? dx_mid : wx;
            int gx0 = ox + int(tx0) - 2;
            int gy = oy + int(ty0 + dy) - 2;
            int gz = oz + int(tz0 + dz) - 2;
            bool yz_in = interior || (gy >= 0 && gy < BOX_Y && gz >= 0 && gz < BOX_Z);
            uint dbyz = yz_in ? (((uint(max(gy, 0)) >> 3u) - by0) * 3u + ((uint(max(gz, 0)) >> 3u) - bz0)) : 0u;
            uint loc_yz = uint(((gy & 7) << 3) | (gz & 7));
            uint si = (tx0 + dx_lo) * 101u + (ty0 + dy) * 10u + (tz0 + dz);
            for (uint dx = dx_lo; dx < dx_hi; dx++) {
                int gx = gx0 + int(dx);
                half m = 0.0h;
                if (interior || (yz_in && gx >= 0 && gx < BOX_X)) {
                    uint dbx = (uint(gx) >> 3u) - bx0;
                    int bbase = s_bbase[dbx * 9u + dbyz];
                    if (bbase >= 0) {
                        m = half(float(brick_mass->cells[uint(bbase) | uint((gx & 7) << 6) | loc_yz]) * INV_FP_MULT);
                    }
                }
                s_mass[si] = m;
                atomic_store_explicit(&s_px[si], 0, memory_order_relaxed);
                atomic_store_explicit(&s_py[si], 0, memory_order_relaxed);
                atomic_store_explicit(&s_pz[si], 0, memory_order_relaxed);
                si += 101u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nq = ab.x >> 20u;
    uint np = (ab.x >> 10u) & 1023u;
    uint ns = ab.x & 1023u;
    uint np_all = 2u * nq + np;
    uint n_in = 2u * np_all + ns;

    for (uint q = lid; q < nq; q += P2G2_SUB1_WG) {
        uint w0 = group_perm[start + 2u * q];
        uint w1 = group_perm[start + 2u * q + 1u];
        uint pa = start + (w0 & 0xFFFFu);
        uint pb = start + (w0 >> 16u);
        uint pc = start + (w1 & 0xFFFFu);
        uint pd = start + (w1 >> 16u);
        uint4 rva = vel_c_buf[pa], rvb = vel_c_buf[pb], rvc = vel_c_buf[pc], rvd = vel_c_buf[pd];
        uint2 ra = pos_buf[pa];
        P2V3 fa = load_frac2(ra);
        P2V3 fb = load_frac2(pos_buf[pb]);
        P2V3 fc = load_frac2(pos_buf[pc]);
        P2V3 fd = load_frac2(pos_buf[pd]);
        uint3 l = uint3(int3(load_cell(ra)) - o + 1);
        uint lbase = l.x * 101u + l.y * 10u + l.z;
        P2V4 dens = density_quad(s_mass, lbase, 101u, 10u,
                                 axis_weights_p(fa), axis_weights_p(fb), axis_weights_p(fc), axis_weights_p(fd));
        Affine aa = particle_affine(unpack_vel_c_h(rva), fa, dens.x, four_dt_visc, four_dt_stiff);
        Affine abf = particle_affine(unpack_vel_c_h(rvb), fb, dens.y, four_dt_visc, four_dt_stiff);
        Affine ac = particle_affine(unpack_vel_c_h(rvc), fc, dens.z, four_dt_visc, four_dt_stiff);
        Affine ad = particle_affine(unpack_vel_c_h(rvd), fd, dens.w, four_dt_visc, four_dt_stiff);
        scatter_quad_tg(s_px, s_py, s_pz, lbase, 101u, 10u, fa, aa, fb, abf, fc, ac, fd, ad, fp_mom);
    }

    uint p_base_w = start + 2u * nq;
    for (uint pi = lid; pi < np; pi += P2G2_SUB1_WG) {
        uint pair = group_perm[p_base_w + pi];
        uint pa = start + (pair & 0xFFFFu);
        uint pb = start + (pair >> 16u);
        uint2 ra = pos_buf[pa];
        P2V3 fa = load_frac2(ra);
        P2V3 fb = load_frac2(pos_buf[pb]);
        uint3 l = uint3(int3(load_cell(ra)) - o + 1);
        uint lbase = l.x * 101u + l.y * 10u + l.z;
        AxisW wa = axis_weights_p(fa);
        AxisW wb = axis_weights_p(fb);
        P2V2 dens = density_pair(s_mass, lbase, 101u, 10u, wa, wb);
        Affine aa = particle_affine(unpack_vel_c_h(vel_c_buf[pa]), fa, dens.x, four_dt_visc, four_dt_stiff);
        Affine abf = particle_affine(unpack_vel_c_h(vel_c_buf[pb]), fb, dens.y, four_dt_visc, four_dt_stiff);
        scatter_pair_tg(s_px, s_py, s_pz, lbase, 101u, 10u, wa, aa, wb, abf, fp_mom);
    }

    uint s_base_l = 2u * np_all;
    for (uint si = lid; si < ns; si += P2G2_SUB1_WG) {
        uint idx_l = s_base_l + si;
        uint w = group_perm[start + (idx_l >> 1u)];
        uint p = start + ((idx_l & 1u) != 0u ? (w >> 16u) : (w & 0xFFFFu));
        uint2 rs = pos_buf[p];
        P2V3 frac = load_frac2(rs);
        uint3 l = uint3(int3(load_cell(rs)) - o + 1);
        uint lbase = l.x * 101u + l.y * 10u + l.z;
        AxisW aw = axis_weights_p(frac);
        P2T dens = density_single(s_mass, lbase, 101u, 10u, aw);
        Affine af = particle_affine(unpack_vel_c_h(vel_c_buf[p]), frac, dens, four_dt_visc, four_dt_stiff);
        scatter_single_tg(s_px, s_py, s_pz, lbase, 101u, 10u, aw, af, fp_mom);
    }

    uint n_oob = count - n_in;
    if (n_oob > 0u) {
        for (uint oi = lid; oi < n_oob; oi += P2G2_SUB1_WG) {
            uint idx_l = n_in + oi;
            uint w = group_perm[start + (idx_l >> 1u)];
            uint p = start + ((idx_l & 1u) != 0u ? (w >> 16u) : (w & 0xFFFFu));
            p2g_global(pos_buf[p], unpack_vel_c_h(vel_c_buf[p]),
                       brick_mass, brick_vel, four_dt_visc, four_dt_stiff, fp_mom);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_box) {
        uint slices = (wyz <= (P2G2_SUB1_WG >> 1u)) ? 2u : 1u;
        for (uint idx = lid; idx < slices * wyz; idx += P2G2_SUB1_WG) {
            uint half_id = (idx >= wyz) ? 1u : 0u;
            uint col = idx - half_id * wyz;
            uint dy = col / wz;
            uint dz = col - dy * wz;
            uint dx_mid = wx >> 1u;
            uint dx_lo = (half_id == 1u) ? dx_mid : 0u;
            uint dx_hi = (slices == 2u && half_id == 0u) ? dx_mid : wx;
            int gx0 = ox + int(tx0) - 2;
            int gy = oy + int(ty0 + dy) - 2;
            int gz = oz + int(tz0 + dz) - 2;
            bool yz_in = interior || (gy >= 0 && gy < BOX_Y && gz >= 0 && gz < BOX_Z);
            uint dbyz = yz_in ? (((uint(max(gy, 0)) >> 3u) - by0) * 3u + ((uint(max(gz, 0)) >> 3u) - bz0)) : 0u;
            uint loc_yz = uint(((gy & 7) << 3) | (gz & 7));
            uint si = (tx0 + dx_lo) * 101u + (ty0 + dy) * 10u + (tz0 + dz);
            for (uint dx = dx_lo; dx < dx_hi; dx++) {
                if (s_mass[si] > 0.0h) {
                    int px = atomic_load_explicit(&s_px[si], memory_order_relaxed);
                    int py = atomic_load_explicit(&s_py[si], memory_order_relaxed);
                    int pz = atomic_load_explicit(&s_pz[si], memory_order_relaxed);
                    if ((px | py | pz) != 0) {
                        int gx = gx0 + int(dx);
                        if (interior || (yz_in && gx >= 0 && gx < BOX_X)) {
                            uint dbx = (uint(gx) >> 3u) - bx0;
                            int bbase = s_bbase[dbx * 9u + dbyz];
                            if (bbase >= 0) {
                                uint bslot = uint(bbase) >> 9u;
                                uint loc = uint((gx & 7) << 6) | loc_yz;
                                if (px != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vx[loc], px, memory_order_relaxed);
                                if (py != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vy[loc], py, memory_order_relaxed);
                                if (pz != 0) atomic_fetch_add_explicit(&brick_vel->bricks[bslot].vz[loc], pz, memory_order_relaxed);
                            }
                        }
                    }
                }
                si += 101u;
            }
        }
    }
}
