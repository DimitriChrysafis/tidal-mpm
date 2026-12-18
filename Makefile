CXX := xcrun clang++
METAL := xcrun metal
METALLIB := xcrun metallib

CXXFLAGS := -std=c++20 -ObjC++ -O3 -ffast-math -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Isrc
LDFLAGS := -framework Cocoa -framework Metal -framework MetalKit -framework QuartzCore -framework Foundation -framework ImageIO -framework UniformTypeIdentifiers
METALFLAGS := -std=metal3.1 -O3 -ffast-math -Isrc

SRCS := src/main.mm src/river_scene.mm src/camera.mm src/env_map.mm src/simulator.mm src/renderer.mm
OBJS := $(patsubst src/%.mm,build/%.o,$(SRCS))

SHADERS := shaders/mpm_sort.metal shaders/mpm_p2g.metal shaders/mpm_grid_g2p.metal \
           shaders/render_scene.metal shaders/render_particles.metal \
           shaders/render_ssfr.metal shaders/river_scene.metal shaders/river_emit.metal shaders/river_ducks.metal shaders/render_ducks.metal
AIRS := $(patsubst shaders/%.metal,build/%.air,$(SHADERS))

.PHONY: all clean run

all: build/tidal-mpm build/shaders.metallib

build:
	mkdir -p build

build/%.o: src/%.mm $(wildcard src/*.h) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/tidal-mpm: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) $(LDFLAGS) -o $@

build/%.air: shaders/%.metal shaders/common.metal $(wildcard shaders/*.h) src/shared_types.h | build
	$(METAL) $(METALFLAGS) -c $< -o $@

build/shaders.metallib: $(AIRS)
	$(METALLIB) $(AIRS) -o $@

run: all
	./build/tidal-mpm

clean:
	rm -rf build
