// =========================================================================
// mpm_p2g.metal — Sparse Grid Clear & 2-Pass Quadratic B-Spline P2G
// =========================================================================
//
// Buffer bindings:
//
// clear_grid (indirect dispatch: prev_indirect, threadgroup: 8x8x4 = 256):
//   buffer(0): device int4*       cells          [GRID_X * GRID_Y * GRID_Z]
//   buffer(1): device const uint* active_blocks  [TOTAL_BLOCKS]
//   buffer(2): device uint*       dirty          [TOTAL_BLOCKS]
//
// p2g_1_sub0 / p2g_1_sub1 (indirect dispatch: b6_indirect, threadgroup: 128):
//   buffer(0): device const float4* pos_buf
//   buffer(1): device const uint2*  bin_ranges     [NUM_B6] ({start, end})
//   buffer(2): device const uint*   active_b6      [NUM_B6]
//   buffer(3): device atomic_int*   cells_i32      (aliases int4* cells, 4 ints/cell)
//   buffer(4): device atomic_uint*  dirty          [TOTAL_BLOCKS]
//   buffer(5): device uint*         active_blocks  [TOTAL_BLOCKS]
//   buffer(6): device atomic_uint*  indirect_u32   (aliases DispatchIndirectArgs)
//
// p2g_2_sub0 / p2g_2_sub1 (indirect dispatch: b6_indirect, threadgroup: 128):
//   buffer(0): device const float4*         pos_buf
//   buffer(1): device const half4*          vel_buf
//   buffer(2): device const half4*          c03_buf
//   buffer(3): device const half4*          c47_buf
//   buffer(4): device const uint2*          bin_ranges     [NUM_B6] ({start, end})
//   buffer(5): device const uint*           active_b6      [NUM_B6]
//   buffer(6): device atomic_int*           cells_i32      (aliases int4* cells)
//   buffer(7): device DispatchIndirectArgs* other_indirect (reset by wg 0, lid 0)
//   buffer(8): constant SimParams&          params

#include "common.metal"

inline uint cell_index(int x, int y, int z) {
    return uint(((x * GRID_Y) + y) * GRID_Z + z);
}

inline uint block_index(int bx, int by, int bz) {
    return uint(((bx * BLOCKS_Y) + by) * BLOCKS_Z + bz);
}

inline int3 decode_b6(uint bin) {
    int bz  = int(bin % B6_Z);
    int tmp = int(bin / B6_Z);
    int by  = tmp % B6_Y;
    int bx  = tmp / B6_Y;
    return int3(bx, by, bz);
}

inline void mark_block_active(
    uint bidx,
    device atomic_uint* dirty,
    device uint* active_blocks,
    device atomic_uint* indirect_u32
) {
    if (atomic_load_explicit(&dirty[bidx], memory_order_relaxed) == 0u) {
        if (atomic_exchange_explicit(&dirty[bidx], 1u, memory_order_relaxed) == 0u) {
            uint slot = atomic_fetch_add_explicit(&indirect_u32[0], 1u, memory_order_relaxed);
            active_blocks[slot] = bidx;
        }
    }
}

kernel void clear_grid(
    device int4* cells             [[buffer(0)]],
    device const uint* active_blks [[buffer(1)]],
    device uint* dirty             [[buffer(2)]],
    uint wg_id                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]]
) {
    uint b = active_blks[wg_id];
    if (b >= TOTAL_BLOCKS) return;

    int bz  = int(b % BLOCKS_Z);
    int tmp = int(b / BLOCKS_Z);
    int by  = tmp % BLOCKS_Y;
    int bx  = tmp / BLOCKS_Y;

    int lz  = int(lid & 7u);
    int ly  = int((lid >> 3u) & 7u);
    int lx0 = int((lid >> 6u) & 3u);

    int gx0 = bx * 8 + lx0;
    int gx1 = gx0 + 4;
    int gy  = by * 8 + ly;
    int gz  = bz * 8 + lz;

    cells[cell_index(gx0, gy, gz)] = int4(0);
    cells[cell_index(gx1, gy, gz)] = int4(0);

    if (lid == 0u) {
        dirty[b] = 0u;
    }
}

// -------------------------------------------------------------------------
// P2G Pass 1 (Substep 0): 8x8x8 padded 576 threadgroup atomic mass scatter
// -------------------------------------------------------------------------
kernel void p2g_1_sub0(
    device const float4* pos_buf     [[buffer(0)]],
    device const uint2* bin_ranges   [[buffer(1)]],
    device const uint* active_b6     [[buffer(2)]],
    device atomic_int* cells_i32     [[buffer(3)]],
    device atomic_uint* dirty        [[buffer(4)]],
    device uint* active_blocks       [[buffer(5)]],
    device atomic_uint* indirect_u32 [[buffer(6)]],
    uint wg_id                       [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]]
) {
    if (wg_id == 0u && lid == 0u) {
        atomic_store_explicit(&indirect_u32[1], 1u, memory_order_relaxed);
        atomic_store_explicit(&indirect_u32[2], 1u, memory_order_relaxed);
    }

    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(1);

    threadgroup atomic_int s_mass[576];
    threadgroup atomic_uint tg_blk_mask;

    for (uint i = lid; i < 576u; i += 128u) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    if (lid == 0u) {
        atomic_store_explicit(&tg_blk_mask, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        int3 cidx  = int3(floor(pos));
        float3 d   = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = (base_l.x >= 0 && base_l.x <= 5 &&
                       base_l.y >= 0 && base_l.y <= 5 &&
                       base_l.z >= 0 && base_l.z <= 5);

        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 8;
                for (int gy = 0; gy < 3; gy++) {
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 9 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        int m_fp = int(round(wxy * w[gz].z * FP_MULT));
                        if (m_fp != 0) {
                            atomic_fetch_add_explicit(&s_mass[xy_off + gz], m_fp, memory_order_relaxed);
                        }
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        int m_fp = int(round(wxy * w[gz].z * FP_MULT));
                        if (m_fp != 0) {
                            atomic_fetch_add_explicit(&cells_i32[cell_index(rx, ry, rz) * 4u + 3u], m_fp, memory_order_relaxed);
                            mark_block_active(block_index(rx >> 3, ry >> 3, rz >> 3), dirty, active_blocks, indirect_u32);
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_blk = max(origin, int3(0)) >> 3;
    for (uint idx = lid; idx < 512u; idx += 128u) {
        int lz = int(idx & 7u);
        int ly = int((idx >> 3u) & 7u);
        int lx = int(idx >> 6u);

        int m = atomic_load_explicit(&s_mass[(lx * 8 + ly) * 9 + lz], memory_order_relaxed);
        if (m != 0) {
            int3 g = origin + int3(lx, ly, lz);
            if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
                atomic_fetch_add_explicit(&cells_i32[cell_index(g.x, g.y, g.z) * 4u + 3u], m, memory_order_relaxed);
                int3 db = (g >> 3) - base_blk;
                uint bit = 1u << uint((db.x << 2) | (db.y << 1) | db.z);
                atomic_fetch_or_explicit(&tg_blk_mask, bit, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 8u) {
        uint mask = atomic_load_explicit(&tg_blk_mask, memory_order_relaxed);
        if ((mask & (1u << lid)) != 0u) {
            int3 blk = base_blk + int3(int((lid >> 2u) & 1u), int((lid >> 1u) & 1u), int(lid & 1u));
            if (blk.x < BLOCKS_X && blk.y < BLOCKS_Y && blk.z < BLOCKS_Z) {
                mark_block_active(block_index(blk.x, blk.y, blk.z), dirty, active_blocks, indirect_u32);
            }
        }
    }
}

// -------------------------------------------------------------------------
// P2G Pass 1 (Substep 1): 10x10x10 (1000) threadgroup atomic mass scatter
// -------------------------------------------------------------------------
kernel void p2g_1_sub1(
    device const float4* pos_buf     [[buffer(0)]],
    device const uint2* bin_ranges   [[buffer(1)]],
    device const uint* active_b6     [[buffer(2)]],
    device atomic_int* cells_i32     [[buffer(3)]],
    device atomic_uint* dirty        [[buffer(4)]],
    device uint* active_blocks       [[buffer(5)]],
    device atomic_uint* indirect_u32 [[buffer(6)]],
    uint wg_id                       [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]]
) {
    if (wg_id == 0u && lid == 0u) {
        atomic_store_explicit(&indirect_u32[1], 1u, memory_order_relaxed);
        atomic_store_explicit(&indirect_u32[2], 1u, memory_order_relaxed);
    }

    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(2);

    threadgroup atomic_int s_mass[1000];
    threadgroup atomic_uint tg_blk_mask;

    for (uint i = lid; i < 1000u; i += 128u) {
        atomic_store_explicit(&s_mass[i], 0, memory_order_relaxed);
    }
    if (lid == 0u) {
        atomic_store_explicit(&tg_blk_mask, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        int3 cidx  = int3(floor(pos));
        float3 d   = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = (base_l.x >= 0 && base_l.x <= 7 &&
                       base_l.y >= 0 && base_l.y <= 7 &&
                       base_l.z >= 0 && base_l.z <= 7);

        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 10;
                for (int gy = 0; gy < 3; gy++) {
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 10 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        int m_fp = int(round(wxy * w[gz].z * FP_MULT));
                        if (m_fp != 0) {
                            atomic_fetch_add_explicit(&s_mass[xy_off + gz], m_fp, memory_order_relaxed);
                        }
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        int m_fp = int(round(wxy * w[gz].z * FP_MULT));
                        if (m_fp != 0) {
                            atomic_fetch_add_explicit(&cells_i32[cell_index(rx, ry, rz) * 4u + 3u], m_fp, memory_order_relaxed);
                            mark_block_active(block_index(rx >> 3, ry >> 3, rz >> 3), dirty, active_blocks, indirect_u32);
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int3 base_blk = max(origin, int3(0)) >> 3;
    for (uint idx = lid; idx < 1000u; idx += 128u) {
        int lz  = int(idx % 10u);
        int tmp = int(idx / 10u);
        int ly  = tmp % 10;
        int lx  = tmp / 10;

        int m = atomic_load_explicit(&s_mass[idx], memory_order_relaxed);
        if (m != 0) {
            int3 g = origin + int3(lx, ly, lz);
            if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
                atomic_fetch_add_explicit(&cells_i32[cell_index(g.x, g.y, g.z) * 4u + 3u], m, memory_order_relaxed);
                int3 db = (g >> 3) - base_blk;
                uint bit = 1u << uint((db.x * 3 + db.y) * 3 + db.z);
                atomic_fetch_or_explicit(&tg_blk_mask, bit, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 27u) {
        uint mask = atomic_load_explicit(&tg_blk_mask, memory_order_relaxed);
        if ((mask & (1u << lid)) != 0u) {
            int dx = int(lid / 9u);
            int dy = int((lid / 3u) % 3u);
            int dz = int(lid % 3u);
            int3 blk = base_blk + int3(dx, dy, dz);
            if (blk.x < BLOCKS_X && blk.y < BLOCKS_Y && blk.z < BLOCKS_Z) {
                mark_block_active(block_index(blk.x, blk.y, blk.z), dirty, active_blocks, indirect_u32);
            }
        }
    }
}

// -------------------------------------------------------------------------
// Helper: EOS stress + affine momentum tensor
// -------------------------------------------------------------------------
inline float3x3 compute_affine_momentum(
    float density,
    float3x3 C,
    float dt
) {
    const float stiffness    = 2.4f;
    const float rest_density = 2.30f;
    const float viscosity    = 0.14f;

    float volume   = 1.0f / max(density, 0.25f);
    float ratio    = min(density / rest_density, 2.4f);
    float r2       = ratio * ratio;
    // Strictly non-negative pressure prevents tensile clumping / dimples on calm glass surfaces
    float pressure = max(0.0f, stiffness * (r2 * r2 - 1.0f));

    float3x3 stress = viscosity * (C + transpose(C));
    stress[0][0] -= pressure;
    stress[1][1] -= pressure;
    stress[2][2] -= pressure;

    return C + (-4.0f * dt * volume) * stress;
}

inline float3x3 unpack_cmat(float4 c03, float4 c47, float c22) {
    // Columns of C where C_ij = d v_i / d x_j
    return float3x3(
        float3(c03.x, c03.w, c47.z),
        float3(c03.y, c47.x, c47.w),
        float3(c03.z, c47.y, c22)
    );
}

// -------------------------------------------------------------------------
// P2G Pass 2 (Substep 0): EOS + 8x8x8 padded 576 momentum scatter
// -------------------------------------------------------------------------
kernel void p2g_2_sub0(
    device const float4* pos_buf           [[buffer(0)]],
    device const half4* vel_buf            [[buffer(1)]],
    device const half4* c03_buf            [[buffer(2)]],
    device const half4* c47_buf            [[buffer(3)]],
    device const uint2* bin_ranges         [[buffer(4)]],
    device const uint* active_b6           [[buffer(5)]],
    device atomic_int* cells_i32           [[buffer(6)]],
    device DispatchIndirectArgs* other_ind [[buffer(7)]],
    constant SimParams& params             [[buffer(8)]],
    uint wg_id                             [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]]
) {
    if (wg_id == 0u && lid == 0u) {
        other_ind->threadgroupsPerGridX = 0u;
        other_ind->threadgroupsPerGridY = 1u;
        other_ind->threadgroupsPerGridZ = 1u;
    }

    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(1);
    float dt    = 0.20f * params.time_scale;

    threadgroup float      s_mass[576];
    threadgroup atomic_int s_px[576];
    threadgroup atomic_int s_py[576];
    threadgroup atomic_int s_pz[576];

    for (uint idx = lid; idx < 512u; idx += 128u) {
        int lz = int(idx & 7u);
        int ly = int((idx >> 3u) & 7u);
        int lx = int(idx >> 6u);
        int3 g = origin + int3(lx, ly, lz);

        float m = 0.0f;
        if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
            int raw_m = atomic_load_explicit(&cells_i32[cell_index(g.x, g.y, g.z) * 4u + 3u], memory_order_relaxed);
            m = float(raw_m) * INV_FP_MULT;
        }
        uint t = uint((lx * 8 + ly) * 9 + lz);
        s_mass[t] = m;
        atomic_store_explicit(&s_px[t], 0, memory_order_relaxed);
        atomic_store_explicit(&s_py[t], 0, memory_order_relaxed);
        atomic_store_explicit(&s_pz[t], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        float4 v4  = float4(vel_buf[p]);
        float4 c03 = float4(c03_buf[p]);
        float4 c47 = float4(c47_buf[p]);
        float3 vel = v4.xyz;
        float3x3 C = unpack_cmat(c03, c47, v4.w);

        int3 cidx = int3(floor(pos));
        float3 d  = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = (base_l.x >= 0 && base_l.x <= 5 &&
                       base_l.y >= 0 && base_l.y <= 5 &&
                       base_l.z >= 0 && base_l.z <= 5);

        float density = 0.0f;
        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 8;
                for (int gy = 0; gy < 3; gy++) {
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 9 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        density += (wxy * w[gz].z) * s_mass[xy_off + gz];
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        int raw_m = atomic_load_explicit(&cells_i32[cell_index(rx, ry, rz) * 4u + 3u], memory_order_relaxed);
                        density += (wxy * w[gz].z) * (float(raw_m) * INV_FP_MULT);
                    }
                }
            }
        }

        float3x3 affine = compute_affine_momentum(density, C, dt);

        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float dx = float(gx - 1) - d.x;
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 8;
                for (int gy = 0; gy < 3; gy++) {
                    float dy = float(gy - 1) - d.y;
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 9 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        float dz = float(gz - 1) - d.z;
                        float weight = wxy * w[gz].z;
                        float3 mom = clamp(weight * (vel + affine * float3(dx, dy, dz)), float3(-25.0f), float3(25.0f));
                        int3 m_fp  = int3(round(mom * FP_MULT));
                        uint t = uint(xy_off + gz);
                        if (m_fp.x != 0) atomic_fetch_add_explicit(&s_px[t], m_fp.x, memory_order_relaxed);
                        if (m_fp.y != 0) atomic_fetch_add_explicit(&s_py[t], m_fp.y, memory_order_relaxed);
                        if (m_fp.z != 0) atomic_fetch_add_explicit(&s_pz[t], m_fp.z, memory_order_relaxed);
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float dx = float(gx - 1) - d.x;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float dy = float(gy - 1) - d.y;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        float dz = float(gz - 1) - d.z;
                        float weight = wxy * w[gz].z;
                        float3 mom = clamp(weight * (vel + affine * float3(dx, dy, dz)), float3(-25.0f), float3(25.0f));
                        int3 m_fp  = int3(round(mom * FP_MULT));
                        uint base_c = cell_index(rx, ry, rz) * 4u;
                        if (m_fp.x != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 0u], m_fp.x, memory_order_relaxed);
                        if (m_fp.y != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 1u], m_fp.y, memory_order_relaxed);
                        if (m_fp.z != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 2u], m_fp.z, memory_order_relaxed);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 512u; idx += 128u) {
        int lz = int(idx & 7u);
        int ly = int((idx >> 3u) & 7u);
        int lx = int(idx >> 6u);
        uint t = uint((lx * 8 + ly) * 9 + lz);

        int px = atomic_load_explicit(&s_px[t], memory_order_relaxed);
        int py = atomic_load_explicit(&s_py[t], memory_order_relaxed);
        int pz = atomic_load_explicit(&s_pz[t], memory_order_relaxed);

        if ((px | py | pz) != 0) {
            int3 g = origin + int3(lx, ly, lz);
            if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
                uint base_c = cell_index(g.x, g.y, g.z) * 4u;
                if (px != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 0u], px, memory_order_relaxed);
                if (py != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 1u], py, memory_order_relaxed);
                if (pz != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 2u], pz, memory_order_relaxed);
            }
        }
    }
}

// -------------------------------------------------------------------------
// P2G Pass 2 (Substep 1): EOS + 10x10x10 (1000) momentum scatter
// -------------------------------------------------------------------------
kernel void p2g_2_sub1(
    device const float4* pos_buf           [[buffer(0)]],
    device const half4* vel_buf            [[buffer(1)]],
    device const half4* c03_buf            [[buffer(2)]],
    device const half4* c47_buf            [[buffer(3)]],
    device const uint2* bin_ranges         [[buffer(4)]],
    device const uint* active_b6           [[buffer(5)]],
    device atomic_int* cells_i32           [[buffer(6)]],
    device DispatchIndirectArgs* other_ind [[buffer(7)]],
    constant SimParams& params             [[buffer(8)]],
    uint wg_id                             [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]]
) {
    if (wg_id == 0u && lid == 0u) {
        other_ind->threadgroupsPerGridX = 0u;
        other_ind->threadgroupsPerGridY = 1u;
        other_ind->threadgroupsPerGridZ = 1u;
    }

    uint bin    = active_b6[wg_id];
    uint2 range = bin_ranges[bin];
    if (range.x >= range.y) return;

    int3 b      = decode_b6(bin);
    int3 origin = b * 6 - int3(2);
    float dt    = 0.20f * params.time_scale;

    threadgroup float      s_mass[1000];
    threadgroup atomic_int s_px[1000];
    threadgroup atomic_int s_py[1000];
    threadgroup atomic_int s_pz[1000];

    for (uint idx = lid; idx < 1000u; idx += 128u) {
        int lz  = int(idx % 10u);
        int tmp = int(idx / 10u);
        int ly  = tmp % 10;
        int lx  = tmp / 10;
        int3 g  = origin + int3(lx, ly, lz);

        float m = 0.0f;
        if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
            int raw_m = atomic_load_explicit(&cells_i32[cell_index(g.x, g.y, g.z) * 4u + 3u], memory_order_relaxed);
            m = float(raw_m) * INV_FP_MULT;
        }
        s_mass[idx] = m;
        atomic_store_explicit(&s_px[idx], 0, memory_order_relaxed);
        atomic_store_explicit(&s_py[idx], 0, memory_order_relaxed);
        atomic_store_explicit(&s_pz[idx], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = range.x + lid; p < range.y; p += 128u) {
        float3 pos = pos_buf[p].xyz;
        float4 v4  = float4(vel_buf[p]);
        float4 c03 = float4(c03_buf[p]);
        float4 c47 = float4(c47_buf[p]);
        float3 vel = v4.xyz;
        float3x3 C = unpack_cmat(c03, c47, v4.w);

        int3 cidx = int3(floor(pos));
        float3 d  = pos - float3(cidx) - 0.5f;

        float3 w[3];
        w[0] = 0.5f * (0.5f - d) * (0.5f - d);
        w[1] = 0.75f - d * d;
        w[2] = 0.5f * (0.5f + d) * (0.5f + d);

        int3 base_l = cidx - int3(1) - origin;
        bool all_in = (base_l.x >= 0 && base_l.x <= 7 &&
                       base_l.y >= 0 && base_l.y <= 7 &&
                       base_l.z >= 0 && base_l.z <= 7);

        float density = 0.0f;
        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 10;
                for (int gy = 0; gy < 3; gy++) {
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 10 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        density += (wxy * w[gz].z) * s_mass[xy_off + gz];
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        int raw_m = atomic_load_explicit(&cells_i32[cell_index(rx, ry, rz) * 4u + 3u], memory_order_relaxed);
                        density += (wxy * w[gz].z) * (float(raw_m) * INV_FP_MULT);
                    }
                }
            }
        }

        float3x3 affine = compute_affine_momentum(density, C, dt);

        if (all_in) {
            for (int gx = 0; gx < 3; gx++) {
                float dx = float(gx - 1) - d.x;
                float wx = w[gx].x;
                int x_off = (base_l.x + gx) * 10;
                for (int gy = 0; gy < 3; gy++) {
                    float dy = float(gy - 1) - d.y;
                    float wxy = wx * w[gy].y;
                    int xy_off = (x_off + base_l.y + gy) * 10 + base_l.z;
                    for (int gz = 0; gz < 3; gz++) {
                        float dz = float(gz - 1) - d.z;
                        float weight = wxy * w[gz].z;
                        float3 mom = clamp(weight * (vel + affine * float3(dx, dy, dz)), float3(-25.0f), float3(25.0f));
                        int3 m_fp  = int3(round(mom * FP_MULT));
                        uint t = uint(xy_off + gz);
                        if (m_fp.x != 0) atomic_fetch_add_explicit(&s_px[t], m_fp.x, memory_order_relaxed);
                        if (m_fp.y != 0) atomic_fetch_add_explicit(&s_py[t], m_fp.y, memory_order_relaxed);
                        if (m_fp.z != 0) atomic_fetch_add_explicit(&s_pz[t], m_fp.z, memory_order_relaxed);
                    }
                }
            }
        } else {
            for (int gx = 0; gx < 3; gx++) {
                int rx = cidx.x + gx - 1;
                if (rx < 0 || rx >= GRID_X) continue;
                float dx = float(gx - 1) - d.x;
                float wx = w[gx].x;
                for (int gy = 0; gy < 3; gy++) {
                    int ry = cidx.y + gy - 1;
                    if (ry < 0 || ry >= GRID_Y) continue;
                    float dy = float(gy - 1) - d.y;
                    float wxy = wx * w[gy].y;
                    for (int gz = 0; gz < 3; gz++) {
                        int rz = cidx.z + gz - 1;
                        if (rz < 0 || rz >= GRID_Z) continue;
                        float dz = float(gz - 1) - d.z;
                        float weight = wxy * w[gz].z;
                        float3 mom = clamp(weight * (vel + affine * float3(dx, dy, dz)), float3(-25.0f), float3(25.0f));
                        int3 m_fp  = int3(round(mom * FP_MULT));
                        uint base_c = cell_index(rx, ry, rz) * 4u;
                        if (m_fp.x != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 0u], m_fp.x, memory_order_relaxed);
                        if (m_fp.y != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 1u], m_fp.y, memory_order_relaxed);
                        if (m_fp.z != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 2u], m_fp.z, memory_order_relaxed);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 1000u; idx += 128u) {
        int px = atomic_load_explicit(&s_px[idx], memory_order_relaxed);
        int py = atomic_load_explicit(&s_py[idx], memory_order_relaxed);
        int pz = atomic_load_explicit(&s_pz[idx], memory_order_relaxed);

        if ((px | py | pz) != 0) {
            int lz  = int(idx % 10u);
            int tmp = int(idx / 10u);
            int ly  = tmp % 10;
            int lx  = tmp / 10;
            int3 g  = origin + int3(lx, ly, lz);
            if (g.x >= 0 && g.x < GRID_X && g.y >= 0 && g.y < GRID_Y && g.z >= 0 && g.z < GRID_Z) {
                uint base_c = cell_index(g.x, g.y, g.z) * 4u;
                if (px != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 0u], px, memory_order_relaxed);
                if (py != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 1u], py, memory_order_relaxed);
                if (pz != 0) atomic_fetch_add_explicit(&cells_i32[base_c + 2u], pz, memory_order_relaxed);
            }
        }
    }
}
