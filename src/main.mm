#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "shared_types.h"
#include "benchy_mesh.h"
#include "camera.h"
#include "simulator.h"
#include "renderer.h"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <algorithm>

static id<MTLLibrary> loadShaderLibrary(id<MTLDevice> device) {
    NSError* err = nil;
    NSString* execDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    NSArray<NSString*>* candidates = @[
        [execDir stringByAppendingPathComponent:@"shaders.metallib"],
        @"build/shaders.metallib",
        @"shaders.metallib",
    ];
    for (NSString* path in candidates) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
            NSURL* url = [NSURL fileURLWithPath:path];
            id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
            if (lib) return lib;
            fprintf(stderr, "Failed loading %s: %s\n", path.UTF8String, err.localizedDescription.UTF8String);
        }
    }
    fprintf(stderr, "Could not locate shaders.metallib\n");
    return nil;
}

static bool saveBGRA8TexturePNG(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                id<MTLTexture> tex, const std::string& outPath) {
    uint32_t w = (uint32_t)tex.width;
    uint32_t h = (uint32_t)tex.height;
    size_t bpr = (size_t)w * 4;
    id<MTLBuffer> readBuf = [device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:readBuf
        destinationOffset:0
   destinationBytesPerRow:bpr
 destinationBytesPerImage:bpr * h];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint8_t* src = (const uint8_t*)readBuf.contents;
    std::vector<uint8_t> rgba(bpr * h);
    for (size_t i = 0; i < (size_t)w * h; i++) {
        rgba[i * 4 + 0] = src[i * 4 + 2];
        rgba[i * 4 + 1] = src[i * 4 + 1];
        rgba[i * 4 + 2] = src[i * 4 + 0];
        rgba[i * 4 + 3] = 255;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, bpr, cs,
                                             (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8*)outPath.c_str(),
                                                           (CFIndex)outPath.size(), false);
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = false;
    if (dest && img) {
        CGImageDestinationAddImage(dest, img, nullptr);
        ok = CGImageDestinationFinalize(dest);
    }
    if (dest) CFRelease(dest);
    if (url) CFRelease(url);
    if (img) CGImageRelease(img);
    if (ctx) CGContextRelease(ctx);
    if (cs) CGColorSpaceRelease(cs);
    return ok;
}

static RenderUniforms makeRenderUniforms(const OrbitCamera& cam,
                                         const MLSMPMSimulator& sim,
                                         uint32_t w, uint32_t h,
                                         float radius,
                                         bool fluidMode,
                                         int hullColorMode) {
    RenderUniforms u = {};
    u.texel_size      = simd_make_float2(1.0f / (float)std::max(1u, w), 1.0f / (float)std::max(1u, h));
    u.sphere_diameter = radius * 2.0f;
    u.half_size       = radius;
    u.inv_proj        = cam.invProj;
    u.proj            = cam.proj;
    u.view            = cam.view;
    u.inv_view        = cam.invView;
    u.camera_pos_time = simd_make_float4(cam.position.x, cam.position.y, cam.position.z, sim.simTime);
    u.light_params    = simd_make_float4(1.0f, 0.35f, 1.0f, 0.0f);
    u.wave_visual     = simd_make_float4(sim.currentPaddleZ(), fluidMode ? 1.0f : 0.0f, sim.flowSpeed, (float)hullColorMode);
    return u;
}

// Offscreen GPU benchmark & visual verification harness (renders & exits cleanly, zero lingering processes)
static int runHeadlessVerify(id<MTLDevice> device, id<MTLLibrary> library, const std::string& outDir) {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    std::vector<BenchyVertex> mesh = buildBenchyMesh();
    MLSMPMSimulator sim(device, library);
    FluidRenderer renderer(device, library, MTLPixelFormatBGRA8Unorm, mesh);

    const uint32_t W = 1600, H = 1000;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W height:H mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> offscreenTex = [device newTextureWithDescriptor:td];
    renderer.resize(W, H);

    OrbitCamera cam;
    cam.setAspect((float)W, (float)H);
    cam.followBoat = false;
    cam.target = simd_make_float3(FLUME_CENTER_X, FLUME_WATER_Y + 4.0f, 130.0f);
    cam.yaw = 0.68f;
    cam.pitch = -0.34f;
    cam.distance = 155.0f;
    cam.rebuildMatrices();

    const float radius = 0.68f;
    auto runFrame = [&](bool fluidMode, float dt, double* gpuMsOut) {
        RenderUniforms ru = makeRenderUniforms(cam, sim, W, H, radius, fluidMode, 0);
        renderer.updateUniforms(ru);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        sim.step(cb, dt,
                 [&](id<MTLBlitCommandEncoder> blit, uint32_t n) { renderer.prepareCull(blit, n); },
                 [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> pos, uint32_t n) { renderer.appendCull(enc, pos, n); });
        renderer.encodeRender(cb, nil, offscreenTex, sim.boatBuffer(), sim.numParticles, fluidMode);
        [cb commit];
        [cb waitUntilCompleted];
        if (gpuMsOut) {
            *gpuMsOut = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    };

    // Warmup 90 frames + send a rogue wave so waves, bow spray, and rocking are fully developed!
    for (int f = 0; f < 90; f++) {
        if (f == 45) sim.triggerRogueWave();
        runFrame(true, 1.0f / 60.0f, nullptr);
    }

    // Measure Fluid Mode GPU frame time over 40 frames
    double fluidGpuSum = 0.0;
    for (int f = 0; f < 40; f++) {
        double ms = 0.0;
        runFrame(true, 1.0f / 60.0f, &ms);
        fluidGpuSum += ms;
    }
    double fluidAvgMs = fluidGpuSum / 40.0;
    BoatState b = sim.readBoatState();

    // Shot 1: Wide Fluid Water Mode
    saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/bench_water_wide.png");

    // Shot 2: Close-up 3/4 stern/side view highlighting 3DBenchy, spinning brass propeller, and prop-wash wake!
    cam.target = b.pos_scale.xyz + simd_make_float3(0.0f, 3.5f, -4.0f);
    cam.yaw = 2.38f;
    cam.pitch = -0.24f;
    cam.distance = 68.0f;
    cam.rebuildMatrices();
    runFrame(true, 1.0f / 60.0f, nullptr);
    saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/bench_water_stern_closeup.png");

    // Shot 3: Close-up 3/4 bow view showing flared bow wave & spray!
    cam.target = b.pos_scale.xyz + simd_make_float3(0.0f, 5.0f, 2.0f);
    cam.yaw = 0.52f;
    cam.pitch = -0.22f;
    cam.distance = 72.0f;
    cam.rebuildMatrices();
    runFrame(true, 1.0f / 60.0f, nullptr);
    saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/bench_water_bow_closeup.png");

    // Measure Particle Mode GPU frame time over 40 frames + Shot 4
    cam.target = simd_make_float3(FLUME_CENTER_X, FLUME_WATER_Y + 4.0f, 130.0f);
    cam.yaw = 0.68f;
    cam.pitch = -0.34f;
    cam.distance = 155.0f;
    cam.rebuildMatrices();

    double partGpuSum = 0.0;
    for (int f = 0; f < 40; f++) {
        double ms = 0.0;
        runFrame(false, 1.0f / 60.0f, &ms);
        partGpuSum += ms;
    }
    double partAvgMs = partGpuSum / 40.0;
    saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/bench_particles.png");

    BoatState bEnd = sim.readBoatState();
    printf("BENCH_RESULT particles=%u mesh_tris=%zu res=%ux%u\n",
           sim.numParticles, mesh.size() / 3, W, H);
    printf("GPU_MS fluid=%.2f (%.1f FPS) particles=%.2f (%.1f FPS)\n",
           fluidAvgMs, 1000.0 / std::max(0.1, fluidAvgMs),
           partAvgMs,  1000.0 / std::max(0.1, partAvgMs));
    printf("BOAT pos=(%.2f, %.2f, %.2f) vel=(%.2f, %.2f, %.2f) roll=%.1fdeg pitch=%.1fdeg yaw=%.1fdeg sub=%.2f prop_rad_s=%.1f thrust=%.2f wash_dU=%.2f\n",
           bEnd.pos_scale.x, bEnd.pos_scale.y, bEnd.pos_scale.z,
           bEnd.vel_throttle.x, bEnd.vel_throttle.y, bEnd.vel_throttle.z,
           bEnd.metrics.y * 57.2958f, bEnd.metrics.z * 57.2958f, bEnd.metrics.w * 57.2958f,
           bEnd.metrics.x, bEnd.vel_throttle.w, bEnd.rudder_ctrl.w, bEnd.extra.x);
    return 0;
}

// =========================================================================
// Interactive Native macOS 120Hz MTKView + Floating HUD Controls
// =========================================================================

@interface SimMTKView : MTKView
@property (nonatomic, copy) void (^onMouseDrag)(float dx, float dy, BOOL isPan);
@property (nonatomic, copy) void (^onScroll)(float delta);
@property (nonatomic, copy) void (^onKeyChange)(uint16_t keyCode, BOOL down, NSString* chars);
@end

@implementation SimMTKView {
    NSPoint _lastMouse;
    BOOL _panning;
}

- (BOOL)acceptsFirstResponder { return YES; }

- (void)mouseDown:(NSEvent*)event {
    _lastMouse = [self convertPoint:event.locationInWindow fromView:nil];
    _panning = (event.modifierFlags & NSEventModifierFlagShift) != 0;
}

- (void)rightMouseDown:(NSEvent*)event {
    _lastMouse = [self convertPoint:event.locationInWindow fromView:nil];
    _panning = YES;
}

- (void)mouseDragged:(NSEvent*)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    float dx = (float)(p.x - _lastMouse.x);
    float dy = (float)(_lastMouse.y - p.y);
    _lastMouse = p;
    if (self.onMouseDrag) self.onMouseDrag(dx, dy, _panning);
}

- (void)rightMouseDragged:(NSEvent*)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    float dx = (float)(p.x - _lastMouse.x);
    float dy = (float)(_lastMouse.y - p.y);
    _lastMouse = p;
    if (self.onMouseDrag) self.onMouseDrag(dx, dy, YES);
}

- (void)scrollWheel:(NSEvent*)event {
    if (self.onScroll) {
        float d = (float)(event.hasPreciseScrollingDeltas ? event.scrollingDeltaY * 0.6 : event.scrollingDeltaY * 6.0);
        self.onScroll(d);
    }
}

- (void)keyDown:(NSEvent*)event {
    if (self.onKeyChange) self.onKeyChange(event.keyCode, YES, event.charactersIgnoringModifiers);
}

- (void)keyUp:(NSEvent*)event {
    if (self.onKeyChange) self.onKeyChange(event.keyCode, NO, event.charactersIgnoringModifiers);
}
@end

@interface AppDelegate : NSObject <NSApplicationDelegate, MTKViewDelegate>
@end

@implementation AppDelegate {
    NSWindow* _window;
    SimMTKView* _mtkView;
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    std::unique_ptr<MLSMPMSimulator> _sim;
    std::unique_ptr<FluidRenderer> _renderer;
    OrbitCamera _camera;

    NSTextField* _hudLabel;
    NSButton* _fluidCheck;
    NSButton* _followCheck;
    NSButton* _pauseBtn;
    NSSlider* _throttleSlider;
    NSSlider* _flowSlider;
    NSSlider* _waveSlider;
    NSSlider* _slowSlider;
    NSSlider* _rudderSlider;
    NSSlider* _radiusSlider;

    bool _fluidMode;
    bool _paused;
    float _particleRadius;
    int _hullColorMode;
    bool _keys[256];

    std::chrono::steady_clock::time_point _lastFrameTime;
    std::chrono::steady_clock::time_point _fpsWindowStart;
    int _fpsFrames;
    float _displayedFps;
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) {
        fprintf(stderr, "Metal is not supported on this Mac.\n");
        [NSApp terminate:nil];
        return;
    }
    id<MTLLibrary> library = loadShaderLibrary(_device);
    if (!library) {
        [NSApp terminate:nil];
        return;
    }

    _queue = [_device newCommandQueue];
    std::vector<BenchyVertex> mesh = buildBenchyMesh();
    _sim = std::make_unique<MLSMPMSimulator>(_device, library);
    _renderer = std::make_unique<FluidRenderer>(_device, library, MTLPixelFormatBGRA8Unorm, mesh);

    _fluidMode = true;
    _paused = false;
    _particleRadius = 0.68f;
    _hullColorMode = 0;
    memset(_keys, 0, sizeof(_keys));
    _fpsFrames = 0;
    _displayedFps = 120.0f;
    _lastFrameTime = std::chrono::steady_clock::now();
    _fpsWindowStart = _lastFrameTime;

    NSRect frame = NSMakeRect(0, 0, 1440, 900);
    _window = [[NSWindow alloc] initWithContentRect:frame
                                          styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                     NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    [_window setTitle:@"3DBenchy MLS-MPM River"];
    [_window center];

    _mtkView = [[SimMTKView alloc] initWithFrame:frame device:_device];
    _mtkView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    _mtkView.preferredFramesPerSecond = 120;
    _mtkView.enableSetNeedsDisplay = NO;
    _mtkView.paused = NO;
    _mtkView.delegate = self;
    _mtkView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    _camera.reset(simd_make_float3(FLUME_CENTER_X, FLUME_WATER_Y + 4.0f, 130.0f));
    _camera.setAspect(1440.0f, 900.0f);

    __weak AppDelegate* weakSelf = self;
    _mtkView.onMouseDrag = ^(float dx, float dy, BOOL isPan) {
        AppDelegate* s = weakSelf;
        if (!s) return;
        if (isPan) {
            s->_camera.followBoat = false;
            s->_followCheck.state = NSControlStateValueOff;
            s->_camera.pan(dx, dy);
        } else {
            s->_camera.orbit(dx, dy);
        }
    };
    _mtkView.onScroll = ^(float delta) {
        AppDelegate* s = weakSelf;
        if (!s) return;
        s->_camera.zoom(delta);
    };
    _mtkView.onKeyChange = ^(uint16_t keyCode, BOOL down, NSString* chars) {
        AppDelegate* s = weakSelf;
        if (!s) return;
        if (keyCode < 256) s->_keys[keyCode] = down;
        if (!down) return;
        NSString* c = [chars lowercaseString];
        if ([c isEqualToString:@"f"]) {
            s->_fluidMode = !s->_fluidMode;
            s->_fluidCheck.state = s->_fluidMode ? NSControlStateValueOn : NSControlStateValueOff;
        } else if ([c isEqualToString:@"p"]) {
            s->_paused = !s->_paused;
            s->_pauseBtn.title = s->_paused ? @"Resume (P)" : @"Pause (P)";
        } else if ([c isEqualToString:@" "]) {
            s->_sim->triggerRogueWave();
        } else if ([c isEqualToString:@"c"]) {
            s->_camera.followBoat = !s->_camera.followBoat;
            s->_followCheck.state = s->_camera.followBoat ? NSControlStateValueOn : NSControlStateValueOff;
        } else if ([c isEqualToString:@"r"]) {
            s->_sim->reset(DEFAULT_PARTICLES);
        } else if ([c isEqualToString:@"h"]) {
            s->_hullColorMode = (s->_hullColorMode + 1) % 3;
        } else if ([c isEqualToString:@"m"]) {
            s->_sim->timeScale = (s->_sim->timeScale > 0.35f) ? 0.20f : 1.0f;
            s->_slowSlider.floatValue = s->_sim->timeScale;
        } else if (keyCode == 53) {
            [NSApp terminate:nil];
        }
    };

    [_window setContentView:_mtkView];
    [self buildHUD];
    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_mtkView];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)buildHUD {
    // Top-left compact telemetry pill
    NSVisualEffectView* pill = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(14, 900 - 44, 460, 30)];
    pill.material = NSVisualEffectMaterialHUDWindow;
    pill.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    pill.state = NSVisualEffectStateActive;
    pill.wantsLayer = YES;
    pill.layer.cornerRadius = 8.0;
    pill.autoresizingMask = NSViewMaxXMargin | NSViewMinYMargin;

    _hudLabel = [NSTextField labelWithString:@"120 FPS · 1,650,000 particles"];
    _hudLabel.frame = NSMakeRect(10, 6, 440, 18);
    _hudLabel.font = [NSFont monospacedSystemFontOfSize:11.5 weight:NSFontWeightSemibold];
    _hudLabel.textColor = [NSColor colorWithRed:0.86 green:0.95 blue:0.98 alpha:1.0];
    [pill addSubview:_hudLabel];
    [_mtkView addSubview:pill];

    // Top-right translucent control sidebar
    CGFloat pw = 236.0, ph = 382.0;
    NSVisualEffectView* panel = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(1440 - pw - 14, 900 - ph - 14, pw, ph)];
    panel.material = NSVisualEffectMaterialHUDWindow;
    panel.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    panel.state = NSVisualEffectStateActive;
    panel.wantsLayer = YES;
    panel.layer.cornerRadius = 10.0;
    panel.autoresizingMask = NSViewMinXMargin | NSViewMinYMargin;

    CGFloat y = ph - 32;
    auto addCheck = [&](NSString* title, BOOL on, SEL action) -> NSButton* {
        NSButton* b = [NSButton checkboxWithTitle:title target:self action:action];
        b.frame = NSMakeRect(12, y, pw - 24, 20);
        b.state = on ? NSControlStateValueOn : NSControlStateValueOff;
        [panel addSubview:b];
        y -= 26;
        return b;
    };
    auto addSlider = [&](NSString* label, float minV, float maxV, float curV, SEL action) -> NSSlider* {
        NSTextField* lbl = [NSTextField labelWithString:label];
        lbl.frame = NSMakeRect(12, y, pw - 24, 14);
        lbl.font = [NSFont systemFontOfSize:11 weight:NSFontWeightMedium];
        lbl.textColor = [NSColor colorWithWhite:0.90 alpha:1.0];
        [panel addSubview:lbl];
        y -= 20;
        NSSlider* s = [NSSlider sliderWithValue:curV minValue:minV maxValue:maxV target:self action:action];
        s.frame = NSMakeRect(12, y, pw - 24, 18);
        [panel addSubview:s];
        y -= 22;
        return s;
    };

    _fluidCheck  = addCheck(@"Fluid Water (F)", YES, @selector(onFluidToggle:));
    _followCheck = addCheck(@"Follow Benchy (C)", YES, @selector(onFollowToggle:));
    _throttleSlider = addSlider(@"Prop Throttle", 0.0f, 2.2f, _sim->throttleCmd, @selector(onSliderChanged:));
    _flowSlider     = addSlider(@"River Flow", 0.3f, 2.4f, _sim->flowSpeed, @selector(onSliderChanged:));
    _waveSlider     = addSlider(@"Wave Power", 0.0f, 1.8f, _sim->waveAmp, @selector(onSliderChanged:));
    _slowSlider     = addSlider(@"Slow Mode (M)", 0.05f, 1.0f, _sim->timeScale, @selector(onSliderChanged:));
    _rudderSlider   = addSlider(@"Rudder Steer", -0.45f, 0.45f, _sim->steerCmd, @selector(onSliderChanged:));
    _radiusSlider   = addSlider(@"Particle Radius", 0.35f, 1.40f, _particleRadius, @selector(onSliderChanged:));

    auto addBtn = [&](NSString* title, CGFloat x, CGFloat w, SEL action) -> NSButton* {
        NSButton* b = [NSButton buttonWithTitle:title target:self action:action];
        b.bezelStyle = NSBezelStyleRounded;
        b.frame = NSMakeRect(x, y, w, 24);
        [panel addSubview:b];
        return b;
    };
    addBtn(@"Rogue Wave (Space)", 12, pw - 24, @selector(onRogueWave:));
    y -= 28;
    _pauseBtn = addBtn(@"Pause (P)", 12, (pw - 30) * 0.5, @selector(onPauseToggle:));
    addBtn(@"Reset (R)", 18 + (pw - 30) * 0.5, (pw - 30) * 0.5, @selector(onReset:));

    [_mtkView addSubview:panel];
}

- (void)onFluidToggle:(NSButton*)sender { _fluidMode = (sender.state == NSControlStateValueOn); }
- (void)onFollowToggle:(NSButton*)sender { _camera.followBoat = (sender.state == NSControlStateValueOn); }
- (void)onRogueWave:(id)sender { _sim->triggerRogueWave(); }
- (void)onReset:(id)sender { _sim->reset(DEFAULT_PARTICLES); }
- (void)onPauseToggle:(NSButton*)sender {
    _paused = !_paused;
    _pauseBtn.title = _paused ? @"Resume (P)" : @"Pause (P)";
}

- (void)onSliderChanged:(id)sender {
    _sim->throttleCmd = _throttleSlider.floatValue;
    _sim->flowSpeed   = _flowSlider.floatValue;
    _sim->waveAmp     = _waveSlider.floatValue;
    _sim->timeScale   = _slowSlider.floatValue;
    _sim->steerCmd    = _rudderSlider.floatValue;
    _particleRadius   = _radiusSlider.floatValue;
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
    if (size.width > 0 && size.height > 0) {
        _camera.setAspect((float)size.width, (float)size.height);
        _renderer->resize((uint32_t)size.width, (uint32_t)size.height);
    }
}

- (void)drawInMTKView:(MTKView*)view {
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) return;

    auto now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - _lastFrameTime).count();
    _lastFrameTime = now;
    dt = std::clamp(dt, 0.001f, 0.05f);

    // WASD/QE camera glide
    float fwd = (_keys[13] ? 1.0f : 0.0f) - (_keys[1] ? 1.0f : 0.0f);
    float rgt = (_keys[2]  ? 1.0f : 0.0f) - (_keys[0] ? 1.0f : 0.0f);
    float up  = (_keys[14] ? 1.0f : 0.0f) - (_keys[12] ? 1.0f : 0.0f);
    if (fwd != 0.0f || rgt != 0.0f || up != 0.0f) {
        _camera.followBoat = false;
        _followCheck.state = NSControlStateValueOff;
        _camera.moveWASD(fwd, rgt, up, dt);
    }

    BoatState boat = _sim->readBoatState();
    _camera.update(boat.pos_scale.xyz, dt);

    uint32_t w = (uint32_t)drawable.texture.width;
    uint32_t h = (uint32_t)drawable.texture.height;
    RenderUniforms ru = makeRenderUniforms(_camera, *_sim, w, h, _particleRadius, _fluidMode, _hullColorMode);
    _renderer->updateUniforms(ru);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (!_paused) {
        _sim->step(cb, dt,
                   [&](id<MTLBlitCommandEncoder> blit, uint32_t n) { _renderer->prepareCull(blit, n); },
                   [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> pos, uint32_t n) { _renderer->appendCull(enc, pos, n); });
    } else if (_sim->numParticles > 0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        _renderer->prepareCull(blit, _sim->numParticles);
        [blit endEncoding];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        _renderer->appendCull(enc, _sim->activePosBuffer(), _sim->numParticles);
        [enc endEncoding];
    }

    _renderer->encodeRender(cb, view.currentRenderPassDescriptor, drawable.texture,
                            _sim->boatBuffer(), _sim->numParticles, _fluidMode);
    [cb presentDrawable:drawable];
    [cb commit];

    _fpsFrames++;
    float fpsElapsed = std::chrono::duration<float>(now - _fpsWindowStart).count();
    if (fpsElapsed >= 0.35f) {
        _displayedFps = (float)_fpsFrames / fpsElapsed;
        _fpsFrames = 0;
        _fpsWindowStart = now;
        float rpm = fabsf(boat.vel_throttle.w) * (60.0f / 6.2831853f) * 8.0f;
        _hudLabel.stringValue = [NSString stringWithFormat:@"%.0f FPS · %.2fM pts · Prop %.0f RPM · Roll %+.0f° Pitch %+.0f°",
                                 _displayedFps, (float)_sim->numParticles * 1e-6f, rpm,
                                 boat.metrics.y * 57.2958f, boat.metrics.z * 57.2958f];
    }
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}
@end

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc >= 3 && std::string(argv[1]) == "--bench-dir") {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLLibrary> lib = loadShaderLibrary(dev);
            if (!dev || !lib) return 1;
            return runHeadlessVerify(dev, lib, argv[2]);
        }

        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate* delegate = [[AppDelegate alloc] init];
        [NSApp setDelegate:delegate];
        [NSApp run];
    }
    return 0;
}
