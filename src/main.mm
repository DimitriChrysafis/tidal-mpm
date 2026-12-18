#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "shared_types.h"
#include "env_map.h"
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

    if (cb.status == MTLCommandBufferStatusError) return false;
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
                                         bool fluidMode) {
    RenderUniforms u = {};
    u.texel_size      = simd_make_float2(1.0f / (float)std::max(1u, w), 1.0f / (float)std::max(1u, h));
    u.sphere_diameter = radius * 2.0f;
    u.half_size       = radius;
    u.inv_proj        = cam.invProj;
    u.proj            = cam.proj;
    u.view            = cam.view;
    u.inv_view        = cam.invView;
    u.camera_pos_time = simd_make_float4(cam.position.x, cam.position.y, cam.position.z, sim.simTime);
    u.light_params    = simd_make_float4(1.0f, 0.30f, 1.0f, 0.0f);
    u.render_flags    = simd_make_float4(fluidMode ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
    return u;
}

static int runHeadlessVerify(id<MTLDevice> device, id<MTLLibrary> library, const std::string& outDir) {
    NSError* error = nil;
    NSString* path = [NSString stringWithUTF8String:outDir.c_str()];
    if (![[NSFileManager defaultManager] createDirectoryAtPath:path withIntermediateDirectories:YES attributes:nil error:&error]) {
        fprintf(stderr, "Cannot create benchmark directory: %s\n", error.localizedDescription.UTF8String);
        return 1;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    EnvironmentAssets env = loadEnvironment(device, queue);
    MLSMPMSimulator sim(device, library);
    FluidRenderer renderer(device, library, MTLPixelFormatBGRA8Unorm, env);

    const uint32_t W = 1600, H = 1000;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W height:H mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> offscreenTex = [device newTextureWithDescriptor:td];
    renderer.resize(W, H);

    OrbitCamera cam;
    cam.setAspect((float)W, (float)H);

    uint32_t slot = 0;
    auto runFrames = [&](const char* name, int warmup, bool fluid = true) {
        constexpr int samples = 60;
        double total = 0;
        for (int f = 0; f < warmup + samples; ++f) {
            @autoreleasepool {
                uint32_t s = slot++ % FluidRenderer::kMaxInFlight;
                renderer.updateUniforms(makeRenderUniforms(cam, sim, W, H, 0.78f, fluid), s);
                bool markAll = sim.consumeMarkAllFlag() || f == 0;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                sim.step(cb, 1.0f / 120.0f, s, [&](id<MTLBlitCommandEncoder> blit, uint32_t n) {
                    renderer.prepareCull(blit, n, s, sim.frameIndex(), markAll);
                });
                renderer.encodeCull(cb, sim.activePosBuffer(), sim.activeVisFlagBuffer(), sim.numParticles, s);
                renderer.encodeRender(cb, nil, offscreenTex, sim.river, sim.ducks(), sim.duckArgs(),
                                      sim.numParticles, fluid, s);
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    fprintf(stderr, "Benchmark failed: %s\n", cb.error.localizedDescription.UTF8String);
                    return false;
                }
                if (f >= warmup) total += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        }
        std::string file = outDir + "/" + name + ".png";
        if (!saveBGRA8TexturePNG(device, queue, offscreenTex, file)) {
            fprintf(stderr, "Cannot write %s\n", file.c_str());
            return false;
        }
        printf("TIDAL_MPM %s slope=%.1f particles=%u gpu=%.2fms (%.1f FPS)\n",
               name, sim.river.slope, sim.numParticles, total / samples, 1000 * samples / total);
        return true;
    };

    if (!runFrames("river_default", 320)) return 1;
    sim.spawnDucks(8, true);
    cam.target = simd_make_float3(114, 194, 48);
    cam.yaw = 0.35f;
    cam.pitch = -0.32f;
    cam.distance = 228;
    cam.rebuildMatrices();
    if (!runFrames("river_ducks", 8)) return 1;

    cam.reset();
    setRiverSlope(sim.river, 50);
    sim.resetRiver();
    if (!runFrames("river_steep", 300)) return 1;

    setRiverSlope(sim.river, 0);
    for (int i = 2; i < 6; ++i) {
        sim.river.selected = i;
        placePlank(sim.river, simd_make_float2(35 + 32 * i, -57));
    }
    releasePlank(sim.river);
    sim.resetRiver();
    if (!runFrames("river_dam_particles", 180, false)) return 1;
    return 0;
}

@interface SimMTKView : MTKView
@property (nonatomic, copy) BOOL (^onPointer)(NSEventType type, simd_float2 ndc);
@property (nonatomic, copy) void (^onMouseDrag)(float dx, float dy, BOOL isPan);
@property (nonatomic, copy) void (^onScroll)(float delta);
@property (nonatomic, copy) void (^onKeyChange)(uint16_t keyCode, BOOL down, NSString* chars);
@end

@implementation SimMTKView {
    NSPoint _lastMouse;
    BOOL _panning, _grabbed;
}

- (BOOL)acceptsFirstResponder { return YES; }

- (BOOL)pointAtScene:(NSEvent*)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    NSSize size = self.bounds.size;
    if (!self.onPointer || size.width <= 0 || size.height <= 0) return NO;
    return self.onPointer(event.type, simd_make_float2(2 * p.x / size.width - 1, 2 * p.y / size.height - 1));
}

- (void)mouseMoved:(NSEvent*)event { [self pointAtScene:event]; }

- (void)mouseUp:(NSEvent*)event {
    if (_grabbed) [self pointAtScene:event];
    _grabbed = NO;
}

- (void)mouseDown:(NSEvent*)event {
    [self.window makeFirstResponder:self];
    _lastMouse = [self convertPoint:event.locationInWindow fromView:nil];
    _panning = (event.modifierFlags & NSEventModifierFlagShift) != 0;
    _grabbed = !_panning && [self pointAtScene:event];
}

- (void)rightMouseDown:(NSEvent*)event {
    _lastMouse = [self convertPoint:event.locationInWindow fromView:nil];
    _panning = YES;
}

- (void)mouseDragged:(NSEvent*)event {
    if (_grabbed) {
        [self pointAtScene:event];
        return;
    }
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
    if (!event.isARepeat && self.onKeyChange) self.onKeyChange(event.keyCode, YES, event.charactersIgnoringModifiers);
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
    NSButton* _moveCheck;
    simd_float2 _dragOffset;
    float _normalSpeed;
    NSButton* _pauseBtn;
    NSSlider* _slopeSlider;
    NSSlider* _slowSlider;
    NSSlider* _radiusSlider;

    bool _fluidMode;
    bool _paused;
    float _particleRadius;
    bool _keys[256];

    std::chrono::steady_clock::time_point _lastFrameTime;
    std::chrono::steady_clock::time_point _fpsWindowStart;
    int _fpsFrames;
    float _displayedFps;
    dispatch_semaphore_t _inFlightSem;
    uint32_t _frameSlot;
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) { [NSApp terminate:nil]; return; }
    id<MTLLibrary> library = loadShaderLibrary(_device);
    if (!library) { [NSApp terminate:nil]; return; }

    _queue = [_device newCommandQueue];
    _inFlightSem = dispatch_semaphore_create(FluidRenderer::kMaxInFlight);
    _frameSlot = 0;
    EnvironmentAssets env = loadEnvironment(_device, _queue);
    _sim = std::make_unique<MLSMPMSimulator>(_device, library);
    _renderer = std::make_unique<FluidRenderer>(_device, library, MTLPixelFormatBGRA8Unorm, env);

    _normalSpeed = 1;
    _fluidMode = true;
    _paused = false;
    _particleRadius = 0.78f;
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
    [_window setTitle:@"tidal-mpm | River Rapids"];
    _window.acceptsMouseMovedEvents = YES;
    [_window center];

    _mtkView = [[SimMTKView alloc] initWithFrame:frame device:_device];
    _mtkView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    _mtkView.preferredFramesPerSecond = 120;
    _mtkView.enableSetNeedsDisplay = NO;
    _mtkView.paused = NO;
    _mtkView.delegate = self;
    _mtkView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    _camera.setAspect(1440.0f, 900.0f);

    __weak AppDelegate* weakSelf = self;
    _mtkView.onPointer = ^BOOL(NSEventType type, simd_float2 ndc) {
        AppDelegate* s = weakSelf;
        if (!s || s->_paused) return NO;
        RiverScene& river = s->_sim->river;
        DeckRay ray(river, s->_camera.position, s->_camera.ray(ndc));
        simd_float2 hit;
        if (type == NSEventTypeLeftMouseUp) {
            releasePlank(river);
        } else if (type == NSEventTypeLeftMouseDragged) {
            if (river.selected >= 0 && ray.intersect(hit)) placePlank(river, hit + s->_dragOffset);
        } else {
            int pick = ray.pick(river, s->_moveCheck.state == NSControlStateValueOn);
            river.hovered = pick == DeckRay::mother ? -1 : pick;
            if (type == NSEventTypeLeftMouseDown && pick >= 0) {
                if (pick == DeckRay::mother) {
                    s->_sim->spawnDucks(8, true);
                } else if (ray.intersect(hit)) {
                    river.selected = pick;
                    s->_dragOffset = river.boxes[pick].center_radius.xz - hit;
                } else return NO;
                return YES;
            }
        }
        return NO;
    };
    _mtkView.onMouseDrag = ^(float dx, float dy, BOOL isPan) {
        AppDelegate* s = weakSelf;
        if (!s) return;
        if (isPan) s->_camera.pan(dx, dy);
        else       s->_camera.orbit(dx, dy);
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
        if ([c isEqualToString:@"r"]) {
            [s onResetRiver:nil];
        } else if ([c isEqualToString:@"u"]) {
            [s onSpawnDucks:nil];
        } else if ([c isEqualToString:@"m"]) {
            [s->_moveCheck performClick:nil];
        } else if ([c isEqualToString:@"f"]) {
            [s->_fluidCheck performClick:nil];
        } else if ([c isEqualToString:@"p"]) {
            [s onPauseToggle:nil];
        } else if ([c isEqualToString:@"s"]) {
            if (s->_sim->timeScale > 0.25f) {
                s->_normalSpeed = s->_sim->timeScale;
                s->_sim->timeScale = 0.15f;
            } else {
                s->_sim->timeScale = s->_normalSpeed;
            }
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
    NSVisualEffectView* pill = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(14, 900 - 44, 360, 30)];
    pill.material = NSVisualEffectMaterialHUDWindow;
    pill.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    pill.state = NSVisualEffectStateActive;
    pill.wantsLayer = YES;
    pill.layer.cornerRadius = 8.0;
    pill.autoresizingMask = NSViewMaxXMargin | NSViewMinYMargin;

    _hudLabel = [NSTextField labelWithString:@"River Rapids"];
    _hudLabel.frame = NSMakeRect(10, 6, 340, 18);
    _hudLabel.font = [NSFont monospacedSystemFontOfSize:11.5 weight:NSFontWeightSemibold];
    _hudLabel.textColor = [NSColor colorWithRed:0.88 green:0.96 blue:0.99 alpha:1.0];
    [pill addSubview:_hudLabel];
    [_mtkView addSubview:pill];

    CGFloat pw = 236.0, ph = 322.0;
    NSVisualEffectView* panel = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(1440 - pw - 14, 900 - ph - 14, pw, ph)];
    panel.material = NSVisualEffectMaterialHUDWindow;
    panel.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    panel.state = NSVisualEffectStateActive;
    panel.wantsLayer = YES;
    panel.layer.cornerRadius = 10.0;
    panel.autoresizingMask = NSViewMinXMargin | NSViewMinYMargin;

    CGFloat y = ph - 32;
    _fluidCheck = [NSButton checkboxWithTitle:@"Fluid Rendering (F)" target:self action:@selector(onFluidToggle:)];
    _fluidCheck.frame = NSMakeRect(12, y, pw - 24, 20);
    _fluidCheck.state = NSControlStateValueOn;
    [panel addSubview:_fluidCheck];
    y -= 28;

    _moveCheck = [NSButton checkboxWithTitle:@"Move Planks (M)" target:self action:@selector(onMoveToggle:)];
    _moveCheck.frame = NSMakeRect(12, y, pw - 24, 20);
    [panel addSubview:_moveCheck];
    y -= 28;

    auto addSlider = [&](NSString* label, float minV, float maxV, float curV) -> NSSlider* {
        NSTextField* lbl = [NSTextField labelWithString:label];
        lbl.frame = NSMakeRect(12, y, pw - 24, 14);
        lbl.font = [NSFont systemFontOfSize:11 weight:NSFontWeightMedium];
        lbl.textColor = [NSColor colorWithWhite:0.90 alpha:1.0];
        [panel addSubview:lbl];
        y -= 20;
        NSSlider* s = [NSSlider sliderWithValue:curV minValue:minV maxValue:maxV target:self action:@selector(onSliderChanged:)];
        s.frame = NSMakeRect(12, y, pw - 24, 18);
        [panel addSubview:s];
        y -= 22;
        return s;
    };

    _slopeSlider = addSlider(@"Slope (0° to 50°)", 0, 50, _sim->river.slope);
    _slowSlider = addSlider(@"Slow Mode (S)", 0.05f, 1.0f, _sim->timeScale);
    _radiusSlider = addSlider(@"Particle Radius", 0.30f, 1.60f, _particleRadius);

    auto addBtn = [&](NSString* title, CGFloat x, CGFloat w, SEL action) -> NSButton* {
        NSButton* b = [NSButton buttonWithTitle:title target:self action:action];
        b.bezelStyle = NSBezelStyleRounded;
        b.frame = NSMakeRect(x, y, w, 24);
        [panel addSubview:b];
        return b;
    };
    addBtn(@"Spawn Ducks (U)", 12, pw - 24, @selector(onSpawnDucks:));
    y -= 28;
    addBtn(@"Reset Planks", 12, pw - 24, @selector(onResetPlanks:));
    y -= 28;
    addBtn(@"Reset Camera", 12, pw - 24, @selector(onResetCamera:));
    y -= 28;
    _pauseBtn = addBtn(@"Pause (P)", 12, (pw - 30) * 0.5, @selector(onPauseToggle:));
    addBtn(@"Reset (R)", 18 + (pw - 30) * 0.5, (pw - 30) * 0.5, @selector(onResetRiver:));

    [_mtkView addSubview:panel];
}

- (void)onFluidToggle:(NSButton*)sender {
    _fluidMode = (sender.state == NSControlStateValueOn);
    [_window makeFirstResponder:_mtkView];
}

- (void)onMoveToggle:(NSButton*)sender {
    releasePlank(_sim->river);
    [_window makeFirstResponder:_mtkView];
}

- (void)onSpawnDucks:(id)sender {
    _sim->spawnDucks(5 + arc4random_uniform(6));
    [_window makeFirstResponder:_mtkView];
}

- (void)onResetCamera:(id)sender {
    _camera.reset();
    [_window makeFirstResponder:_mtkView];
}

- (void)onResetPlanks:(id)sender {
    resetPlanks(_sim->river);
    [_window makeFirstResponder:_mtkView];
}

- (void)onResetRiver:(id)sender {
    releasePlank(_sim->river);
    _sim->resetRiver();
    [_window makeFirstResponder:_mtkView];
}

- (void)onPauseToggle:(NSButton*)sender {
    releasePlank(_sim->river);
    _paused = !_paused;
    _pauseBtn.title = _paused ? @"Resume (P)" : @"Pause (P)";
    [_window makeFirstResponder:_mtkView];
}

- (void)onSliderChanged:(id)sender {
    setRiverSlope(_sim->river, std::round(_slopeSlider.floatValue * 2) * 0.5f);
    _sim->timeScale = std::round(_slowSlider.floatValue * 20) * 0.05f;
    _particleRadius = _radiusSlider.floatValue;
    [_window makeFirstResponder:_mtkView];
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
    if (size.width > 0 && size.height > 0) {
        _camera.setAspect((float)size.width, (float)size.height);
        _renderer->resize((uint32_t)size.width, (uint32_t)size.height);
    }
}

- (void)drawInMTKView:(MTKView*)view {
    dispatch_semaphore_wait(_inFlightSem, DISPATCH_TIME_FOREVER);
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        dispatch_semaphore_signal(_inFlightSem);
        return;
    }

    auto now = std::chrono::steady_clock::now();
    float dt = std::clamp(std::chrono::duration<float>(now - _lastFrameTime).count(), 0.001f, 0.05f);
    _lastFrameTime = now;

    float fwd = (_keys[126] ? 1.0f : 0.0f) - (_keys[125] ? 1.0f : 0.0f);
    float rgt = (_keys[124] ? 1.0f : 0.0f) - (_keys[123] ? 1.0f : 0.0f);
    float up  = (_keys[14] ? 1.0f : 0.0f) - (_keys[12] ? 1.0f : 0.0f);
    if (fwd != 0.0f || rgt != 0.0f || up != 0.0f) {
        _camera.move(fwd, rgt, up, dt);
    }

    uint32_t slot = _frameSlot++ % FluidRenderer::kMaxInFlight;
    uint32_t w = (uint32_t)drawable.texture.width;
    uint32_t h = (uint32_t)drawable.texture.height;
    RenderUniforms ru = makeRenderUniforms(_camera, *_sim, w, h, _particleRadius, _fluidMode);
    _renderer->updateUniforms(ru, slot);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    dispatch_semaphore_t sem = _inFlightSem;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull) {
        dispatch_semaphore_signal(sem);
    }];

    if (!_paused || !_sim->numParticles) {
        bool markAll = _sim->consumeMarkAllFlag();
        _sim->step(cb, dt, slot,
                   [&](id<MTLBlitCommandEncoder> blit, uint32_t n) {
                       _renderer->prepareCull(blit, n, slot, _sim->frameIndex(), markAll);
                   });
        _renderer->encodeCull(cb, _sim->activePosBuffer(), _sim->activeVisFlagBuffer(), _sim->numParticles, slot);
    } else if (_sim->numParticles > 0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        _renderer->prepareCull(blit, _sim->numParticles, slot, _sim->frameIndex(), true);
        [blit endEncoding];
        _renderer->encodeCull(cb, _sim->activePosBuffer(), _sim->activeVisFlagBuffer(), _sim->numParticles, slot);
    }

    _renderer->encodeRender(cb, view.currentRenderPassDescriptor, drawable.texture,
                            _sim->river, _sim->ducks(), _sim->duckArgs(),
                            _sim->numParticles, _fluidMode, slot);
    [cb presentDrawable:drawable];
    [cb commit];

    _fpsFrames++;
    float fpsElapsed = std::chrono::duration<float>(now - _fpsWindowStart).count();
    if (fpsElapsed >= 0.35f) {
        _displayedFps = (float)_fpsFrames / fpsElapsed;
        _fpsFrames = 0;
        _fpsWindowStart = now;
        _hudLabel.stringValue = [NSString stringWithFormat:@"%.0f FPS | %.2fM particles | River Rapids %.1f°",
                                 _displayedFps, (float)_sim->numParticles * 1e-6f, _sim->river.slope];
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
