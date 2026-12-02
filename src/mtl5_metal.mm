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
#include <mutex>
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

/// Commit cb, wait for it, and report a failed command buffer. A message to
/// nil does nothing and returns zero, so a nil buffer is an error here, not a
/// silent success.
int run(id<MTLCommandBuffer> cb, const char* what) {
    if (cb == nil) return fail(5, what);
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        last_error = std::string(what) + ": " +
                     (cb.error != nil ? cb.error.localizedDescription.UTF8String : "command buffer failed");
        return 3;
    }
    return 0;
}

/// Encode one blit (f receives the encoder), run it and wait. A nil command
/// buffer or encoder is an error: work sent to nil is silently dropped.
template <typename F>
int with_blit(const char* what, F&& f) {
    id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
    if (cb == nil) return fail(5, what);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return fail(5, what);
    f(blit);
    [blit endEncoding];
    return run(cb, what);
}

int blit_copy(id<MTLBuffer> src, std::size_t src_off, id<MTLBuffer> dst, std::size_t dst_off,
              std::size_t bytes, const char* what) {
    return with_blit(what, [&](id<MTLBlitCommandEncoder> blit) {
        [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
    });
}

bool host_visible(id<MTLBuffer> b) { return b.storageMode != MTLStorageModePrivate; }

// On macOS a blit's offsets and size, and a fill's range, must be multiples of
// four bytes. Allocations are rounded up to four bytes (mtl5_metal_alloc), so
// the four-byte window around any range of a buffer lies inside it; an
// unaligned transfer moves that window through a shared staging buffer and
// leaves the bytes around the range as they were.
constexpr std::size_t blit_align = 4;
std::size_t align_down(std::size_t x) { return x & ~(blit_align - 1); }
std::size_t align_up(std::size_t x) { return (x + blit_align - 1) & ~(blit_align - 1); }
bool aligned(std::size_t x) { return x % blit_align == 0; }

/// Copy `bytes` bytes at `off` in buffer b to host memory dst.
int read_bytes(id<MTLBuffer> b, std::size_t off, void* dst, std::size_t bytes, const char* what) {
    if (host_visible(b)) {
        std::memcpy(dst, static_cast<const unsigned char*>(b.contents) + off, bytes);
        return 0;
    }
    const std::size_t lo = align_down(off), hi = align_up(off + bytes);
    id<MTLBuffer> staging = [ctx().device newBufferWithLength:hi - lo options:MTLResourceStorageModeShared];
    if (staging == nil) return fail(2, what);
    const int rc = blit_copy(b, lo, staging, 0, hi - lo, what);
    if (rc != 0) return rc;
    std::memcpy(dst, static_cast<const unsigned char*>(staging.contents) + (off - lo), bytes);
    return 0;
}

/// Serializes the read-modify-write of unaligned private-buffer writes. Two
/// threads writing disjoint bytes that share a four-byte word would otherwise
/// both read the word, and the later write-back would restore the earlier
/// thread's byte. Aligned writes need no lock: they cover whole words, so a
/// write disjoint from one never shares a word with it.
std::mutex unaligned_write_mutex;

/// Copy `bytes` bytes from host memory src to `off` in buffer b.
int write_bytes(id<MTLBuffer> b, std::size_t off, const void* src, std::size_t bytes, const char* what) {
    if (host_visible(b)) {
        std::memcpy(static_cast<unsigned char*>(b.contents) + off, src, bytes);
        return 0;
    }
    const std::size_t lo = align_down(off), hi = align_up(off + bytes);
    id<MTLBuffer> staging = [ctx().device newBufferWithLength:hi - lo options:MTLResourceStorageModeShared];
    if (staging == nil) return fail(2, what);
    if (lo == off && hi == off + bytes) {
        std::memcpy(staging.contents, src, bytes);
        return blit_copy(staging, 0, b, lo, hi - lo, what);
    }
    // Keep the bytes around the range: read the window, patch it, write it back.
    const std::lock_guard<std::mutex> lock(unaligned_write_mutex);
    const int rc = blit_copy(b, lo, staging, 0, hi - lo, what);
    if (rc != 0) return rc;
    std::memcpy(static_cast<unsigned char*>(staging.contents) + (off - lo), src, bytes);
    return blit_copy(staging, 0, b, lo, hi - lo, what);
}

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

// Every exported function drains its own autorelease pool: a C++ caller has
// none, and Metal's temporary objects would otherwise accumulate on its thread.

const char* mtl5_metal_last_error() { return last_error.c_str(); }

int mtl5_metal_available() {
    @autoreleasepool {
        return ctx().device != nil && ctx().queue != nil && MPSSupportsMTLDevice(ctx().device) ? 1 : 0;
    }
}

const char* mtl5_metal_device_name() {
    // The name outlives the pool: it is copied once into a static string.
    static const std::string name = [] {
        @autoreleasepool {
            return std::string(ctx().device != nil ? ctx().device.name.UTF8String : "");
        }
    }();
    return name.c_str();
}

/// A zero-filled buffer of at least `bytes` bytes (rounded up to four, see
/// blit_align): private storage (device memory) when shared is 0, shared
/// storage when it is 1. nullptr on failure.
void* mtl5_metal_alloc(std::size_t bytes, int shared) {
    @autoreleasepool {
        if (!mtl5_metal_available()) { fail(1, "mtl5_metal_alloc: no Metal device with MPS support"); return nullptr; }
        if (bytes > static_cast<std::size_t>(-1) - blit_align) { fail(2, "mtl5_metal_alloc: size overflows"); return nullptr; }
        const std::size_t length = align_up(bytes);
        const MTLResourceOptions mode = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> b = [ctx().device newBufferWithLength:length options:mode];
        if (b == nil) { fail(2, "mtl5_metal_alloc: newBufferWithLength failed"); return nullptr; }
        if (shared) {
            std::memset(b.contents, 0, length);
        } else if (with_blit("mtl5_metal_alloc: zero fill", [&](id<MTLBlitCommandEncoder> blit) {
                       [blit fillBuffer:b range:NSMakeRange(0, length) value:0];
                   }) != 0) {
            return nullptr;
        }
        return (void*)CFBridgingRetain(b);
    }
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
    @autoreleasepool {
        return write_bytes(buffer_of(dst), dst_off, src, bytes, "mtl5_metal_copy_to_buffer");
    }
}

int mtl5_metal_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes) {
    @autoreleasepool {
        return read_bytes(buffer_of(src), src_off, dst, bytes, "mtl5_metal_copy_from_buffer");
    }
}

int mtl5_metal_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off, std::size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> d = buffer_of(dst);
        id<MTLBuffer> s = buffer_of(src);
        if (aligned(dst_off) && aligned(src_off) && aligned(bytes))
            return blit_copy(s, src_off, d, dst_off, bytes, "mtl5_metal_copy_buffer");
        // Unaligned: through host memory, which keeps the bytes around the target.
        std::string tmp(bytes, '\0');
        const int rc = read_bytes(s, src_off, tmp.data(), bytes, "mtl5_metal_copy_buffer");
        if (rc != 0) return rc;
        return write_bytes(d, dst_off, tmp.data(), bytes, "mtl5_metal_copy_buffer");
    }
}

int mtl5_metal_fill_zero(void* buf, std::size_t off, std::size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = buffer_of(buf);
        if (host_visible(b)) {
            std::memset(static_cast<unsigned char*>(b.contents) + off, 0, bytes);
            return 0;
        }
        if (!aligned(off) || !aligned(bytes)) {
            const std::string zeros(bytes, '\0');
            return write_bytes(b, off, zeros.data(), bytes, "mtl5_metal_fill_zero");
        }
        return with_blit("mtl5_metal_fill_zero", [&](id<MTLBlitCommandEncoder> blit) {
            [blit fillBuffer:b range:NSMakeRange(off, bytes) value:0];
        });
    }
}

/// C (m x n, row-major) = op(A) * op(B), with op(A) m x k and op(B) k x n.
/// A is stored row-major as a_rows x a_cols (k x m when trans_a, else m x k),
/// and likewise B. Offsets are in bytes.
int mtl5_metal_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                     const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                     const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                     void* c, std::size_t c_off) {
    @autoreleasepool {
        MPSMatrixMultiplication* gemm =
            [[MPSMatrixMultiplication alloc] initWithDevice:ctx().device
                                              transposeLeft:(trans_a != 0)
                                             transposeRight:(trans_b != 0)
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:1.0
                                                       beta:0.0];
        MPSMatrix* left   = matrix(a, a_off, a_rows, a_cols);
        MPSMatrix* right  = matrix(b, b_off, b_rows, b_cols);
        MPSMatrix* result = matrix(c, c_off, m, n);
        if (gemm == nil || left == nil || right == nil || result == nil)
            return fail(4, "mtl5_metal_sgemm: MPS could not create the multiplication or its matrices");
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgemm: no command buffer");
        [gemm encodeToCommandBuffer:cb leftMatrix:left rightMatrix:right resultMatrix:result];
        return run(cb, "mtl5_metal_sgemm");
    }
}

/// y (m) = op(A) * x (n), with op(A) m x n. A is stored row-major as
/// a_rows x a_cols (n x m when trans_a, else m x n). Offsets are in bytes.
int mtl5_metal_sgemv(int trans_a, std::size_t m, std::size_t n,
                     const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                     const void* x, std::size_t x_off, void* y, std::size_t y_off) {
    @autoreleasepool {
        MPSMatrixVectorMultiplication* gemv =
            [[MPSMatrixVectorMultiplication alloc] initWithDevice:ctx().device
                                                        transpose:(trans_a != 0)
                                                             rows:m
                                                          columns:n
                                                            alpha:1.0
                                                             beta:0.0];
        MPSMatrix* mat = matrix(a, a_off, a_rows, a_cols);
        MPSVector* in  = vector(x, x_off, n);
        MPSVector* out = vector(y, y_off, m);
        if (gemv == nil || mat == nil || in == nil || out == nil)
            return fail(4, "mtl5_metal_sgemv: MPS could not create the multiplication or its operands");
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgemv: no command buffer");
        [gemv encodeToCommandBuffer:cb inputMatrix:mat inputVector:in resultVector:out];
        return run(cb, "mtl5_metal_sgemv");
    }
}

} // extern "C"
