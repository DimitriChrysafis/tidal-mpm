#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "shared_types.h"
#include "bunny_mesh.h"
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

static void setCameraForDemo(OrbitCamera& cam, uint32_t demoId) {
    cam.followBoat = false;
    switch (demoId) {
        case DEMO_SPHERE_COLLISION:
            cam.target = simd_make_float3(POOL_CENTER_X, 50.0f, POOL_CENTER_Z);
            cam.yaw = 0.44f;
            cam.pitch = -0.20f;
            cam.distance = 200.0f;
            break;
        case DEMO_BUNNY_POOL:
            cam.target = simd_make_float3(POOL_CENTER_X, POOL_WATER_Y + 2.0f, POOL_CENTER_Z);
            cam.yaw = 0.62f;
            cam.pitch = -0.44f;
            cam.distance = 220.0f;
            break;
        case DEMO_DOUBLE_DAM:
            cam.target = simd_make_float3(POOL_CENTER_X, 38.0f, POOL_CENTER_Z);
            cam.yaw = 0.46f;
            cam.pitch = -0.38f;
            cam.distance = 235.0f;
            break;
        case DEMO_FOUNTAIN_PILLARS:
            cam.target = simd_make_float3(POOL_CENTER_X, 36.0f, POOL_CENTER_Z);
            cam.yaw = 0.56f;
            cam.pitch = -0.36f;
            cam.distance = 225.0f;
            break;
        case DEMO_BUNNY_TSUNAMI:
            cam.target = simd_make_float3(POOL_CENTER_X + 6.0f, 34.0f, POOL_CENTER_Z);
            cam.yaw = 0.34f;
            cam.pitch = -0.32f;
            cam.distance = 222.0f;
            break;
        default:
            cam.target = simd_make_float3(POOL_CENTER_X, 38.0f, POOL_CENTER_Z);
            cam.yaw = 0.55f;
            cam.pitch = -0.38f;
            cam.distance = 225.0f;
            break;
    }
    cam.rebuildMatrices();
}

static RenderUniforms makeRenderUniforms(const OrbitCamera& cam,
                                         const MLSMPMSimulator& sim,
                                         uint32_t w, uint32_t h,
                                         float radius,
                                         bool fluidMode,
                                         int matMode) {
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
    u.render_flags    = simd_make_float4(fluidMode ? 1.0f : 0.0f, (float)matMode, (float)sim.demoId, 41.0f);
    return u;
}

static int runHeadlessVerify(id<MTLDevice> device, id<MTLLibrary> library, const std::string& outDir) {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    BunnyAssets assets = loadStanfordBunnyAssets(device);
    MLSMPMSimulator sim(device, library, assets.sdfTexture);
    FluidRenderer renderer(device, library, MTLPixelFormatBGRA8Unorm, assets.vertices);

    const uint32_t W = 1600, H = 1000;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W height:H mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> offscreenTex = [device newTextureWithDescriptor:td];
    renderer.resize(W, H);

    OrbitCamera cam;
    cam.setAspect((float)W, (float)H);

    const float radius = 0.72f;
    auto runFrame = [&](bool fluidMode, float dt, double* gpuMsOut) {
        RenderUniforms ru = makeRenderUniforms(cam, sim, W, H, radius, fluidMode, 0);
        renderer.updateUniforms(ru);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        sim.step(cb, dt,
                 [&](id<MTLBlitCommandEncoder> blit, uint32_t n) { renderer.prepareCull(blit, n); },
                 [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> pos, uint32_t n) { renderer.appendCull(enc, pos, n); });
        renderer.encodeRender(cb, nil, offscreenTex, sim.bunnyBuffer(), sim.numParticles, fluidMode, sim.bunnyEnabled);
        [cb commit];
        [cb waitUntilCompleted];
        if (gpuMsOut) *gpuMsOut = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    struct DemoCapture {
        uint32_t id;
        int frames;
        const char* file;
    };
    DemoCapture caps[5] = {
        { DEMO_SPHERE_COLLISION, 34, "demo0_spheres.png" },
        { DEMO_BUNNY_POOL,       50, "demo1_bunny.png" },
        { DEMO_DOUBLE_DAM,       56, "demo2_dam.png" },
        { DEMO_FOUNTAIN_PILLARS, 72, "demo3_fountain.png" },
        { DEMO_BUNNY_TSUNAMI,    42, "demo4_tsunami.png" },
    };

    for (const auto& c : caps) {
        sim.setDemo(c.id);
        setCameraForDemo(cam, c.id);
        double gpuSum = 0.0;
        int timed = 0;
        for (int f = 0; f < c.frames; f++) {
            double ms = 0.0;
            runFrame(true, 1.0f / 60.0f, &ms);
            if (f >= 10) {
                gpuSum += ms;
                timed++;
            }
        }
        saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/" + c.file);
        double avgMs = gpuSum / std::max(1, timed);
        printf("DEMO_%u (%s) particles=%u fluid=%.2fms (%.1f FPS) saved=%s\n",
               c.id, sim.demoName(), sim.numParticles, avgMs, 1000.0 / std::max(0.1, avgMs), c.file);
    }

    // Also capture grazing sphere variant + particle mode check on Demo 0
    sim.setDemo(DEMO_SPHERE_COLLISION);
    sim.triggerDemoAction(); // variant 1: grazing vortex swirl
    setCameraForDemo(cam, DEMO_SPHERE_COLLISION);
    for (int f = 0; f < 30; f++) runFrame(true, 1.0f / 60.0f, nullptr);
    saveBGRA8TexturePNG(device, queue, offscreenTex, outDir + "/demo0_spheres_grazing.png");

    return 0;
}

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
    NSSegmentedControl* _demoPicker;
    NSButton* _fluidCheck;
    NSButton* _actionBtn;
    NSButton* _pauseBtn;
    NSSlider* _densitySlider;
    NSSlider* _heightSlider;
    NSSlider* _slowSlider;
    NSSlider* _radiusSlider;

    bool _fluidMode;
    bool _paused;
    float _particleRadius;
    int _matMode;
    bool _keys[256];

    std::chrono::steady_clock::time_point _lastFrameTime;
    std::chrono::steady_clock::time_point _fpsWindowStart;
    int _fpsFrames;
    float _displayedFps;
}

- (void)selectDemo:(uint32_t)demoId {
    _sim->setDemo(demoId);
    setCameraForDemo(_camera, demoId);
    if (_demoPicker) _demoPicker.selectedSegment = (NSInteger)demoId;
    if (_actionBtn) _actionBtn.title = [NSString stringWithUTF8String:_sim->demoActionLabel()];
    if (_window) [_window makeFirstResponder:_mtkView];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) { [NSApp terminate:nil]; return; }
    id<MTLLibrary> library = loadShaderLibrary(_device);
    if (!library) { [NSApp terminate:nil]; return; }

    _queue = [_device newCommandQueue];
    BunnyAssets assets = loadStanfordBunnyAssets(_device);
    _sim = std::make_unique<MLSMPMSimulator>(_device, library, assets.sdfTexture);
    _renderer = std::make_unique<FluidRenderer>(_device, library, MTLPixelFormatBGRA8Unorm, assets.vertices);

    _fluidMode = true;
    _paused = false;
    _particleRadius = 0.72f;
    _matMode = 0;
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
    [_window setTitle:@"MLS-MPM Photorealistic Fluid Studio (Metal 3)"];
    [_window center];

    _mtkView = [[SimMTKView alloc] initWithFrame:frame device:_device];
    _mtkView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    _mtkView.preferredFramesPerSecond = 120;
    _mtkView.enableSetNeedsDisplay = NO;
    _mtkView.paused = NO;
    _mtkView.delegate = self;
    _mtkView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    _camera.setAspect(1440.0f, 900.0f);
    setCameraForDemo(_camera, DEMO_SPHERE_COLLISION);

    __weak AppDelegate* weakSelf = self;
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
        if ([c isEqualToString:@"1"])      [s selectDemo:DEMO_SPHERE_COLLISION];
        else if ([c isEqualToString:@"2"]) [s selectDemo:DEMO_BUNNY_POOL];
        else if ([c isEqualToString:@"3"]) [s selectDemo:DEMO_DOUBLE_DAM];
        else if ([c isEqualToString:@"4"]) [s selectDemo:DEMO_FOUNTAIN_PILLARS];
        else if ([c isEqualToString:@"5"]) [s selectDemo:DEMO_BUNNY_TSUNAMI];
        else if ([c isEqualToString:@" "]) {
            s->_sim->triggerDemoAction();
        } else if ([c isEqualToString:@"f"]) {
            s->_fluidMode = !s->_fluidMode;
            s->_fluidCheck.state = s->_fluidMode ? NSControlStateValueOn : NSControlStateValueOff;
        } else if ([c isEqualToString:@"p"]) {
            s->_paused = !s->_paused;
            s->_pauseBtn.title = s->_paused ? @"Resume (P)" : @"Pause (P)";
        } else if ([c isEqualToString:@"r"]) {
            s->_sim->resetCurrentDemo();
        } else if ([c isEqualToString:@"h"]) {
            s->_matMode = (s->_matMode + 1) % 4;
        } else if ([c isEqualToString:@"m"]) {
            s->_sim->timeScale = (s->_sim->timeScale > 0.35f) ? 0.18f : 1.0f;
            s->_slowSlider.floatValue = s->_sim->timeScale;
        } else if (keyCode == 53) {
            [NSApp terminate:nil];
        }
    };

    [_window setContentView:_mtkView];
    [self buildHUD];
    [self selectDemo:DEMO_SPHERE_COLLISION];
    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_mtkView];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)buildHUD {
    // Top-left FPS / stats pill
    NSVisualEffectView* pill = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(14, 900 - 44, 410, 30)];
    pill.material = NSVisualEffectMaterialHUDWindow;
    pill.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    pill.state = NSVisualEffectStateActive;
    pill.wantsLayer = YES;
    pill.layer.cornerRadius = 8.0;
    pill.autoresizingMask = NSViewMaxXMargin | NSViewMinYMargin;

    _hudLabel = [NSTextField labelWithString:@"120 FPS | 0.78M particles | Colliding Spheres"];
    _hudLabel.frame = NSMakeRect(10, 6, 390, 18);
    _hudLabel.font = [NSFont monospacedSystemFontOfSize:11.5 weight:NSFontWeightSemibold];
    _hudLabel.textColor = [NSColor colorWithRed:0.88 green:0.96 blue:0.99 alpha:1.0];
    [pill addSubview:_hudLabel];
    [_mtkView addSubview:pill];

    // Clickable 5-Demo Selector Bar right below stats pill
    NSVisualEffectView* demoBar = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(14, 900 - 86, 650, 34)];
    demoBar.material = NSVisualEffectMaterialHUDWindow;
    demoBar.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    demoBar.state = NSVisualEffectStateActive;
    demoBar.wantsLayer = YES;
    demoBar.layer.cornerRadius = 8.0;
    demoBar.autoresizingMask = NSViewMaxXMargin | NSViewMinYMargin;

    NSArray<NSString*>* labels = @[
        @"1. Colliding Spheres",
        @"2. Bunny Pool",
        @"3. Double Dam",
        @"4. Fountain Pillars",
        @"5. Bunny Tsunami"
    ];
    _demoPicker = [NSSegmentedControl segmentedControlWithLabels:labels
                                                    trackingMode:NSSegmentSwitchTrackingSelectOne
                                                          target:self
                                                          action:@selector(onDemoSelected:)];
    _demoPicker.frame = NSMakeRect(6, 5, 638, 24);
    _demoPicker.segmentStyle = NSSegmentStyleRounded;
    _demoPicker.selectedSegment = 0;
    [demoBar addSubview:_demoPicker];
    [_mtkView addSubview:demoBar];

    // Top-right Controls Panel
    CGFloat pw = 236.0, ph = 308.0;
    NSVisualEffectView* panel = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(1440 - pw - 14, 900 - ph - 14, pw, ph)];
    panel.material = NSVisualEffectMaterialHUDWindow;
    panel.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    panel.state = NSVisualEffectStateActive;
    panel.wantsLayer = YES;
    panel.layer.cornerRadius = 10.0;
    panel.autoresizingMask = NSViewMinXMargin | NSViewMinYMargin;

    CGFloat y = ph - 32;
    _fluidCheck = [NSButton checkboxWithTitle:@"Photorealistic Water (F)" target:self action:@selector(onFluidToggle:)];
    _fluidCheck.frame = NSMakeRect(12, y, pw - 24, 20);
    _fluidCheck.state = NSControlStateValueOn;
    [panel addSubview:_fluidCheck];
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

    _slowSlider    = addSlider(@"Slow Mode (M)", 0.05f, 1.0f, _sim->timeScale);
    _radiusSlider  = addSlider(@"Particle Radius", 0.35f, 1.35f, _particleRadius);
    _densitySlider = addSlider(@"Bunny Density (Float <-> Sink)", 0.40f, 1.80f, _sim->bunnyDensity);
    _heightSlider  = addSlider(@"Bunny Drop Height", 52.0f, 98.0f, _sim->dropHeight);

    auto addBtn = [&](NSString* title, CGFloat x, CGFloat w, SEL action) -> NSButton* {
        NSButton* b = [NSButton buttonWithTitle:title target:self action:action];
        b.bezelStyle = NSBezelStyleRounded;
        b.frame = NSMakeRect(x, y, w, 24);
        [panel addSubview:b];
        return b;
    };
    _actionBtn = addBtn(@"Collide Variant (Space)", 12, pw - 24, @selector(onDemoAction:));
    y -= 28;
    addBtn(@"Bunny Material (H)", 12, pw - 24, @selector(onCycleMat:));
    y -= 28;
    _pauseBtn = addBtn(@"Pause (P)", 12, (pw - 30) * 0.5, @selector(onPauseToggle:));
    addBtn(@"Reset Demo (R)", 18 + (pw - 30) * 0.5, (pw - 30) * 0.5, @selector(onResetDemo:));

    [_mtkView addSubview:panel];
}

- (void)onDemoSelected:(NSSegmentedControl*)sender {
    [self selectDemo:(uint32_t)sender.selectedSegment];
}

- (void)onFluidToggle:(NSButton*)sender {
    _fluidMode = (sender.state == NSControlStateValueOn);
    [_window makeFirstResponder:_mtkView];
}

- (void)onDemoAction:(id)sender {
    _sim->triggerDemoAction();
    [_window makeFirstResponder:_mtkView];
}

- (void)onCycleMat:(id)sender {
    _matMode = (_matMode + 1) % 4;
    [_window makeFirstResponder:_mtkView];
}

- (void)onResetDemo:(id)sender {
    _sim->resetCurrentDemo();
    [_window makeFirstResponder:_mtkView];
}

- (void)onPauseToggle:(NSButton*)sender {
    _paused = !_paused;
    _pauseBtn.title = _paused ? @"Resume (P)" : @"Pause (P)";
    [_window makeFirstResponder:_mtkView];
}

- (void)onSliderChanged:(id)sender {
    _sim->timeScale    = _slowSlider.floatValue;
    _particleRadius    = _radiusSlider.floatValue;
    _sim->bunnyDensity = _densitySlider.floatValue;
    _sim->dropHeight   = _heightSlider.floatValue;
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
    float dt = std::clamp(std::chrono::duration<float>(now - _lastFrameTime).count(), 0.001f, 0.05f);
    _lastFrameTime = now;

    float fwd = (_keys[13] ? 1.0f : 0.0f) - (_keys[1] ? 1.0f : 0.0f);
    float rgt = (_keys[2]  ? 1.0f : 0.0f) - (_keys[0] ? 1.0f : 0.0f);
    float up  = (_keys[14] ? 1.0f : 0.0f) - (_keys[12] ? 1.0f : 0.0f);
    if (fwd != 0.0f || rgt != 0.0f || up != 0.0f) {
        _camera.moveWASD(fwd, rgt, up, dt);
    }

    uint32_t w = (uint32_t)drawable.texture.width;
    uint32_t h = (uint32_t)drawable.texture.height;
    RenderUniforms ru = makeRenderUniforms(_camera, *_sim, w, h, _particleRadius, _fluidMode, _matMode);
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
                            _sim->bunnyBuffer(), _sim->numParticles, _fluidMode, _sim->bunnyEnabled);
    [cb presentDrawable:drawable];
    [cb commit];

    _fpsFrames++;
    float fpsElapsed = std::chrono::duration<float>(now - _fpsWindowStart).count();
    if (fpsElapsed >= 0.35f) {
        _displayedFps = (float)_fpsFrames / fpsElapsed;
        _fpsFrames = 0;
        _fpsWindowStart = now;
        _hudLabel.stringValue = [NSString stringWithFormat:@"%.0f FPS | %.2fM particles | %s",
                                 _displayedFps, (float)_sim->numParticles * 1e-6f, _sim->demoName()];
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
