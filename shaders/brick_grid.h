#pragma once
#include "common.metal"

struct BrickMass {
    int map[BRICK_MAP_SIZE];
    uint bricks[MAX_BRICKS];
    uint hdr[4];
    int cells[MAX_BRICKS * 512];
};

struct BrickMassAtomic {
    atomic_int map[BRICK_MAP_SIZE];
    uint bricks[MAX_BRICKS];
    atomic_uint hdr[4];
    atomic_int cells[MAX_BRICKS * 512];
};

struct BrickVelBlock {
    int vx[512];
    int vy[512];
    int vz[512];
};

struct BrickVel {
    BrickVelBlock bricks[MAX_BRICKS];
};

struct BrickVelBlockAtomic {
    atomic_int vx[512];
    atomic_int vy[512];
    atomic_int vz[512];
};

struct BrickVelAtomic {
    BrickVelBlockAtomic bricks[MAX_BRICKS];
};

struct BrickVelF16 {
    uint map[BRICK_MAP_SIZE];
    half4 cells[MAX_BRICKS * 512];
};

struct BrickVelMapAtomic {
    atomic_uint map[BRICK_MAP_SIZE];
};

inline uint block_index(int bx, int by, int bz) {
    return uint(((bx * BLOCKS_Y) + by) * BLOCKS_Z + bz);
}

inline uint brick_local_index(int x, int y, int z) {
    return uint(((x & 7) << 6) | ((y & 7) << 3) | (z & 7));
}

inline int3 decode_b6(uint bin) {
    int bz  = int(bin % B6_Z);
    int tmp = int(bin / B6_Z);
    int by  = tmp % B6_Y;
    int bx  = tmp / B6_Y;
    return int3(bx, by, bz);
}

inline uint pack_cell_coord(uint x, uint y, uint z) {
    return (x << 20u) | (y << 10u) | z;
}

inline int3 unpack_cell_coord(uint v) {
    return int3(int(v >> 20u), int((v >> 10u) & 1023u), int(v & 1023u));
}
