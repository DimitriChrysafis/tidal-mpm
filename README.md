# tidal-mpm

Native Metal 3.1 / C++20 / Objective-C++ GPU-resident 3D MLS-MPM river rapids simulator for Apple Silicon. Runs up to 16M particles in real time with two-way coupled buoyant ducks, interactive wooden dam planks, screen-space fluid rendering (SSFR), HDR bloom, and AgX tonemapping.

![tidal-mpm rendering 16M fluid particles in river rapids with buoyant ducks](media/hero_16m.jpg)

*16M particles at `1600x1000` (`river_default`, slope 10 deg) with the Pizzo Pernice HDRI environment.*

For the browser-based WebGPU counterpart, see [3d-Volumetric-Fluid-Simulator](https://github.com/DimitriChrysafis/3d-Volumetric-Fluid-Simulator).

## Architecture

- **Sparse brick grid**: `24,576` active `8x8x8` bricks (`12 KiB/brick`: `i32` mass, SoA `i32` velocity, `half4` velocity) mapped across a `228x246x318` cell domain (`29x31x40 = 35,960` block map). Total allocation is `288.4 MiB` vs `408.2 MiB` for an equivalent dense grid, saving `120 MiB`.
- **Packed particle state (`44.4 B/particle`)**:
  - `pos`: `8 B x 2` ping-pong (`18/18/19b` quantized coordinates at `1/1024` cell resolution plus `9b` speed, stochastically dithered)
  - `vel_c`: `16 B` (`half3` velocity plus `snorm8` 3x3 APIC affine matrix with `8b` shared exponent)
  - `group_perm`: `4 B`
  - `vis_bits`: `0.375 B` (`0.125 B x 3` triple-buffered visibility bitmask)
  - `visibleBuf`: `8 B` (`uint2` compacted visible particle instances)
  - `perm` (`4 B` sort permutation) is aliased inside `brickVelF16Buf_` after the brick map (safe between `scatter` and `p2g_2_sub0`, overwritten by `update_grid`).
- **Solver & sorting**: `i32` fixed-point `atomicAdd` (`FP_MULT = 65536`), 2 substeps per frame, and an amortized `6x6x6`-cell spatial sort (`SORT_INTERVAL = 2`, `38x41x53 = 82,574` bins) with single-anchor SIMD-peeled scatter.
- **Culling & TBDR rendering**: Hi-Z occlusion culling with indirect point draws, `MTLStorageModeMemoryless` depth (`fluidZTex_`) for tile-resident fluid depth rasterization, separable depth smoothing, half-res thickness pass, HDR bloom pyramid, and AgX tonemap. Rigid-body rubber ducks are two-way coupled to the MPM grid and raymarched directly into the color and depth buffers.

## Benchmarks

Measured on Apple M3 Max (30-core GPU, 36 GB unified memory), `1600x1000` offscreen target, 4 interleaved rounds across 4 scenes (`river_default`, `river_ducks`, `river_steep`, `river_dam_particles`; 60 measured frames per scene):

| Particles | Frame GPU Time | Throughput | `river_default` | `river_ducks` | `river_steep` | `river_dam_particles` |
|---:|---:|---:|---:|---:|---:|---:|
| 2M | `2.75-4.28 ms` | `237-397 FPS` | `3.63 ms` | `3.76 ms` | `4.28 ms` | `2.75 ms` |
| 8M | `7.26-9.12 ms` | `111-146 FPS` | `8.44 ms` | `7.96 ms` | `9.12 ms` | `7.26 ms` |
| 16M | `13.84-15.91 ms` | `63.0-75.1 FPS` | `15.36 ms` | `14.35 ms` | `15.91 ms` | `13.84 ms` |

*Throughput reflects the 4-round median FPS reported by `--bench-dir`.*

### 16M Pass Breakdown (`river_default`, `15.30 ms` total)

Captured with `MTLCounterSampleBuffer` at `StageBoundary` granularity:

| Stage | GPU Time | Share |
|---|---:|---:|
| `p2g_2` | `4.37 ms` | 27.7% |
| `g2p` | `4.25 ms` | 26.9% |
| `p2g_1` | `2.25 ms` | 14.2% |
| `bg_fluid_depth` | `1.03 ms` | 6.5% |
| `prepare_spheres` | `0.95 ms` | 6.0% |
| `mark_spheres` | `0.68 ms` | 4.3% |
| `scatter` (amortized 0.5x) | `0.66 ms` | 4.1% |
| `fluid_thick` | `0.53 ms` | 3.4% |
| `smooth` (`h2 + v2 + fine`) | `0.46 ms` | 2.9% |
| `update_grid` | `0.23 ms` | 1.5% |
| `misc` (`alloc + clear + cull_bins + hiz + ducks`) | `0.22 ms` | 1.4% |
| `composite + bloom + tonemap` | `0.19 ms` | 1.2% |

*Individual stage durations sum to `15.82 ms`; total frame time is `15.30 ms` because Apple Silicon overlaps vertex/fragment work and SSFR smooth compute with `fluid_thick` fragment execution.*

### Determinism Verification

Frozen simulation-state render replay matches bit-exactly across all 4 scenes (`inf dB` PSNR, `MSE = 0.0000`, `max_abs = 0.0`).

## Build & Run

Requires macOS on Apple Silicon with Xcode Command Line Tools (`clang++`, `metal`, `metallib`).

```sh
make && ./build/tidal-mpm
```

Headless benchmark mode (renders all 4 scenes at `1600x1000` and writes PNGs to the output directory):

```sh
./build/tidal-mpm --bench-dir ./bench-out --bench-particles 16000000
```

## Controls

- **Orbit / pan / zoom**: left-drag, shift-drag or right-drag, scroll wheel
- **Camera move**: arrow keys, `Q` / `E` vertical
- **`M`**: toggle plank move mode (drag wooden planks across the flume; click the mother duck to spawn 8 ducks)
- **`F`**: toggle fluid / particle rendering
- **`G`**: toggle auto render scale
- **`A`**: add 1M particles (up to 16M)
- **`U`**: spawn ducks
- **`S`**: toggle slow mode
- **`P`**: pause / resume
- **`R`**: reset river
- **`Esc`**: quit

## Assets

- `assets/pizzo_pernice_8k.jpg` and `assets/pizzo_pernice_1k.hdr`: Pizzo Pernice equirectangular backdrop and HDR radiance environment map.
