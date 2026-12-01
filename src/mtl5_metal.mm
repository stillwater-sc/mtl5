// MTL5 -- the Metal runtime's Objective-C++ layer (#1021)
//
// MTL5 is header-only C++, but Metal and Metal Performance Shaders are
// Objective-C APIs. This file is the only Objective-C++ in MTL5: it is built
// into the MTL5::metal library (-DMTL5_WITH_METAL=ON, Apple only) and exposes
// the C functions that include/mtl/interface/metal.hpp declares. A buffer
// crosses the boundary as an opaque pointer: an id<MTLBuffer> retained with
// CFBridgingRetain and released by mtl5_metal_free.
//
// Every function is synchronous: it commits its command buffer and waits for
// it, which is what copy and the operations promise in phase 1 of the design
// (docs/design/accelerator-backend-architecture.md). Each returns 0 on success
// and a nonzero code on failure; mtl5_metal_last_error() describes the last
// failure on the calling thread.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <cstddef>
#include <cstring>
#include <string>

namespace {

thread_local std::string last_error;

int fail(int code, const char* what) {
    last_error = what;
    return code;
}

/// The system's default device and one command queue for it, created once.
struct context {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    context() {
        device = MTLCreateSystemDefaultDevice();
        if (device != nil) queue = [device newCommandQueue];
    }
};

context& ctx() {
    static context c;   // thread-safe initialization
    return c;
}

id<MTLBuffer> buffer_of(const void* b) { return (__bridge id<MTLBuffer>)const_cast<void*>(b); }

/// Commit cb, wait for it, and report a failed command buffer.
int run(id<MTLCommandBuffer> cb, const char* what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        last_error = std::string(what) + ": " +
                     (cb.error != nil ? cb.error.localizedDescription.UTF8String : "command buffer failed");
        return 3;
    }
    return 0;
}

int blit_copy(id<MTLBuffer> src, std::size_t src_off, id<MTLBuffer> dst, std::size_t dst_off,
              std::size_t bytes, const char* what) {
    id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
    [blit endEncoding];
    return run(cb, what);
}

bool host_visible(id<MTLBuffer> b) { return b.storageMode != MTLStorageModePrivate; }

MPSMatrix* matrix(const void* buf, std::size_t off, std::size_t rows, std::size_t cols) {
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:cols * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buffer_of(buf) offset:off descriptor:d];
}

MPSVector* vector(const void* buf, std::size_t off, std::size_t n) {
    MPSVectorDescriptor* d = [MPSVectorDescriptor vectorDescriptorWithLength:n dataType:MPSDataTypeFloat32];
    return [[MPSVector alloc] initWithBuffer:buffer_of(buf) offset:off descriptor:d];
}

} // namespace

extern "C" {

const char* mtl5_metal_last_error() { return last_error.c_str(); }

int mtl5_metal_available() {
    return ctx().device != nil && ctx().queue != nil && MPSSupportsMTLDevice(ctx().device) ? 1 : 0;
}

const char* mtl5_metal_device_name() {
    return ctx().device != nil ? ctx().device.name.UTF8String : "";
}

/// A zero-filled buffer of `bytes` bytes: private storage (device memory) when
/// shared is 0, shared storage when it is 1. nullptr on failure.
void* mtl5_metal_alloc(std::size_t bytes, int shared) {
    if (!mtl5_metal_available()) { fail(1, "mtl5_metal_alloc: no Metal device with MPS support"); return nullptr; }
    const MTLResourceOptions mode = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> b = [ctx().device newBufferWithLength:bytes options:mode];
    if (b == nil) { fail(2, "mtl5_metal_alloc: newBufferWithLength failed"); return nullptr; }
    if (shared) {
        std::memset(b.contents, 0, bytes);
    } else {
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:b range:NSMakeRange(0, bytes) value:0];
        [blit endEncoding];
        if (run(cb, "mtl5_metal_alloc: zero fill") != 0) return nullptr;
    }
    return (void*)CFBridgingRetain(b);
}

void mtl5_metal_free(void* buf) {
    if (buf != nullptr) CFBridgingRelease(buf);
}

/// The host address of a shared buffer's contents; nullptr for private storage.
void* mtl5_metal_contents(const void* buf) {
    id<MTLBuffer> b = buffer_of(buf);
    return host_visible(b) ? b.contents : nullptr;
}

int mtl5_metal_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes) {
    id<MTLBuffer> d = buffer_of(dst);
    if (host_visible(d)) {
        std::memcpy(static_cast<unsigned char*>(d.contents) + dst_off, src, bytes);
        return 0;
    }
    id<MTLBuffer> staging = [ctx().device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
    if (staging == nil) return fail(2, "mtl5_metal_copy_to_buffer: staging allocation failed");
    return blit_copy(staging, 0, d, dst_off, bytes, "mtl5_metal_copy_to_buffer");
}

int mtl5_metal_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes) {
    id<MTLBuffer> s = buffer_of(src);
    if (host_visible(s)) {
        std::memcpy(dst, static_cast<const unsigned char*>(s.contents) + src_off, bytes);
        return 0;
    }
    id<MTLBuffer> staging = [ctx().device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (staging == nil) return fail(2, "mtl5_metal_copy_from_buffer: staging allocation failed");
    const int rc = blit_copy(s, src_off, staging, 0, bytes, "mtl5_metal_copy_from_buffer");
    if (rc != 0) return rc;
    std::memcpy(dst, staging.contents, bytes);
    return 0;
}

int mtl5_metal_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off, std::size_t bytes) {
    return blit_copy(buffer_of(src), src_off, buffer_of(dst), dst_off, bytes, "mtl5_metal_copy_buffer");
}

int mtl5_metal_fill_zero(void* buf, std::size_t off, std::size_t bytes) {
    id<MTLBuffer> b = buffer_of(buf);
    if (host_visible(b)) {
        std::memset(static_cast<unsigned char*>(b.contents) + off, 0, bytes);
        return 0;
    }
    id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:b range:NSMakeRange(off, bytes) value:0];
    [blit endEncoding];
    return run(cb, "mtl5_metal_fill_zero");
}

/// C (m x n, row-major) = op(A) * op(B), with op(A) m x k and op(B) k x n.
/// A is stored row-major as a_rows x a_cols (k x m when trans_a, else m x k),
/// and likewise B. Offsets are in bytes.
int mtl5_metal_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                     const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                     const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                     void* c, std::size_t c_off) {
    MPSMatrixMultiplication* gemm =
        [[MPSMatrixMultiplication alloc] initWithDevice:ctx().device
                                          transposeLeft:(trans_a != 0)
                                         transposeRight:(trans_b != 0)
                                             resultRows:m
                                          resultColumns:n
                                        interiorColumns:k
                                                  alpha:1.0
                                                   beta:0.0];
    id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
    [gemm encodeToCommandBuffer:cb
                     leftMatrix:matrix(a, a_off, a_rows, a_cols)
                    rightMatrix:matrix(b, b_off, b_rows, b_cols)
                   resultMatrix:matrix(c, c_off, m, n)];
    return run(cb, "mtl5_metal_sgemm");
}

/// y (m) = op(A) * x (n), with op(A) m x n. A is stored row-major as
/// a_rows x a_cols (n x m when trans_a, else m x n). Offsets are in bytes.
int mtl5_metal_sgemv(int trans_a, std::size_t m, std::size_t n,
                     const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                     const void* x, std::size_t x_off, void* y, std::size_t y_off) {
    MPSMatrixVectorMultiplication* gemv =
        [[MPSMatrixVectorMultiplication alloc] initWithDevice:ctx().device
                                                    transpose:(trans_a != 0)
                                                         rows:m
                                                      columns:n
                                                        alpha:1.0
                                                         beta:0.0];
    id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
    [gemv encodeToCommandBuffer:cb
                    inputMatrix:matrix(a, a_off, a_rows, a_cols)
                    inputVector:vector(x, x_off, n)
                   resultVector:vector(y, y_off, m)];
    return run(cb, "mtl5_metal_sgemv");
}

} // extern "C"
