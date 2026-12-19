#include "env_map.h"
#import <ImageIO/ImageIO.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString* findEnvAsset(NSString* filename) {
    NSString* execDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    NSString* rel = [@"assets/" stringByAppendingString:filename];
    NSArray<NSString*>* candidates = @[
        [[execDir stringByDeletingLastPathComponent] stringByAppendingPathComponent:rel],
        [execDir stringByAppendingPathComponent:rel],
        rel,
    ];
    for (NSString* p in candidates) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) return p;
    }
    fprintf(stderr, "Missing %s\n", rel.UTF8String);
    return nil;
}

static id<MTLTexture> loadBackdrop(id<MTLDevice> device, id<MTLBlitCommandEncoder> blit, NSString* path) {
    if (!path) return nil;
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], nullptr);
    if (!src) return nil;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return nil;

    size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    std::vector<uint8_t> px(w * h * 4);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(px.data(), w, h, 8, w * 4, cs,
                                             (uint32_t)kCGImageAlphaNoneSkipLast | (uint32_t)kCGBitmapByteOrder32Big);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                  width:w height:h mipmapped:YES];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    id<MTLBuffer> stage = [device newBufferWithBytes:px.data() length:px.size() options:MTLResourceStorageModeShared];
    [blit copyFromBuffer:stage sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:px.size()
              sourceSize:MTLSizeMake(w, h, 1) toTexture:tex destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    return tex;
}

// Radiance .hdr (new-style RLE RGBE)
static id<MTLTexture> loadRadiance(id<MTLDevice> device, id<MTLBlitCommandEncoder> blit, NSString* path) {
    if (!path) return nil;
    NSData* data = [NSData dataWithContentsOfFile:path];
    const uint8_t* p = (const uint8_t*)data.bytes;
    const uint8_t* end = p + data.length;
    const char* blank = (const char*)memmem(p, data.length, "\n\n", 2);
    if (!blank) return nil;
    p = (const uint8_t*)blank + 2;
    int w = 0, h = 0;
    if (sscanf((const char*)p, "-Y %d +X %d", &h, &w) != 2 || w <= 0 || h <= 0) return nil;
    while (p < end && *p != '\n') p++;
    p++;

    std::vector<uint8_t> scan((size_t)w * 4);
    std::vector<float> rgba((size_t)w * h * 4);
    for (int y = 0; y < h; y++) {
        if (end - p < 4 || p[0] != 2 || p[1] != 2) return nil;
        p += 4;
        for (int c = 0; c < 4; c++) {
            int x = 0;
            while (x < w && p < end) {
                int n = *p++;
                if (n > 128) {
                    n -= 128;
                    memset(&scan[(size_t)c * w + x], *p++, (size_t)std::min(n, w - x));
                } else {
                    memcpy(&scan[(size_t)c * w + x], p, (size_t)std::min(n, w - x));
                    p += n;
                }
                x += n;
            }
        }
        for (int x = 0; x < w; x++) {
            int e = scan[(size_t)3 * w + x];
            float f = e ? std::ldexp(1.0f, e - 136) : 0.0f;
            float* o = &rgba[((size_t)y * w + x) * 4];
            o[0] = scan[x] * f;
            o[1] = scan[(size_t)w + x] * f;
            o[2] = scan[(size_t)2 * w + x] * f;
            o[3] = 1.0f;
        }
    }

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                  width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    size_t bpr = (size_t)w * 16;
    size_t total = bpr * (size_t)h;
    id<MTLBuffer> stage = [device newBufferWithBytes:rgba.data() length:total options:MTLResourceStorageModeShared];
    [blit copyFromBuffer:stage sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:total
              sourceSize:MTLSizeMake(w, h, 1) toTexture:tex destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    return tex;
}

EnvironmentAssets loadEnvironment(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    EnvironmentAssets env;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    env.backdrop = loadBackdrop(device, blit, findEnvAsset(@"pizzo_pernice_8k.jpg"));
    env.radiance = loadRadiance(device, blit, findEnvAsset(@"pizzo_pernice_1k.hdr"));
    if (!env.backdrop || !env.radiance) {
        [blit endEncoding];
        fprintf(stderr, "Failed to load environment map\n");
        return env;
    }
    [blit generateMipmapsForTexture:env.backdrop];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return env;
}
