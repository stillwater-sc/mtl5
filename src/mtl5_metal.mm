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
// (docs/design/accelerator-backend-architecture.md). The exception is a call
// made inside a stream's scope (mtl5_metal_stream_enter, #1136): its command
// buffers go to the stream's own queue, committed and not waited for, and
// mtl5_metal_stream_wait waits for them. Each returns 0 on success
// and a nonzero code on failure; mtl5_metal_last_error() describes the last
// failure on the calling thread.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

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

// ---- Streams (#1136) ---------------------------------------------------
//
// A stream is a command queue of its own. Command buffers on one queue run
// in the order they were committed, so a stream's operations run in order,
// and waiting for the last one waits for them all. A command buffer retains
// the buffers it uses, so a temporary may be released as soon as its
// operation is encoded. The calling thread's current stream (enter/leave)
// receives the command buffers of the calls it makes.

struct stream_impl {
    id<MTLCommandQueue>                   queue     = nil;
    NSMutableArray<id<MTLCommandBuffer>>* committed = nil;   // since the last wait
    std::atomic<std::size_t>              commits{0};        // in all, for tests
};

thread_local stream_impl* current = nullptr;
std::atomic<std::size_t>  shared_commits{0};   // on the shared queue, for tests

id<MTLCommandQueue> queue() { return current != nullptr ? current->queue : ctx().queue; }

/// Waits for the stream's committed command buffers, forgets them, and
/// reports the first that failed (3), with its message.
int drain(stream_impl* s, const char* what) {
    if (s->committed.count == 0) return 0;
    [s->committed.lastObject waitUntilCompleted];
    int rc = 0;
    for (id<MTLCommandBuffer> cb in s->committed) {
        if (cb.status == MTLCommandBufferStatusError && rc == 0) {
            last_error = std::string(what) + ": " +
                         (cb.error != nil ? cb.error.localizedDescription.UTF8String : "command buffer failed");
            rc = 3;
        }
    }
    [s->committed removeAllObjects];
    return rc;
}

/// Inside a stream's scope, a call that reads or writes a buffer from the
/// host first waits for the stream, whose work may still use the buffer,
/// then runs as without a stream: its blits, staging included, run and are
/// waited for at once. Outside a scope it does nothing.
struct host_section {
    stream_impl* saved;
    int          rc = 0;
    explicit host_section(const char* what) : saved(current) {
        if (saved != nullptr) {
            rc      = drain(saved, what);
            current = nullptr;
        }
    }
    ~host_section() { current = saved; }
    host_section(const host_section&)            = delete;
    host_section& operator=(const host_section&) = delete;
};

/// Commit cb, wait for it, and report a failed command buffer. A message to
/// nil does nothing and returns zero, so a nil buffer is an error here, not a
/// silent success.
int run(id<MTLCommandBuffer> cb, const char* what) {
    if (cb == nil) return fail(5, what);
    if (current != nullptr) {   // a stream's: committed, waited for at the stream's wait
        [cb commit];
        [current->committed addObject:cb];
        // Counted by the queue it went to, so a test sees a command buffer
        // made from the shared queue inside a scope.
        if (cb.commandQueue == current->queue) ++current->commits;
        else ++shared_commits;
        return 0;
    }
    ++shared_commits;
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
    id<MTLCommandBuffer> cb = [queue() commandBuffer];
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

MPSMatrix* matrix(id<MTLBuffer> b, std::size_t off, std::size_t rows, std::size_t cols,
                  MPSDataType type = MPSDataTypeFloat32) {
    if (b == nil) return nil;
    const std::size_t element = type == MPSDataTypeUInt32 ? sizeof(std::uint32_t) : sizeof(float);
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:cols * element
                                                                  dataType:type];
    return [[MPSMatrix alloc] initWithBuffer:b offset:off descriptor:d];
}

MPSMatrix* matrix(const void* buf, std::size_t off, std::size_t rows, std::size_t cols) {
    return matrix(buffer_of(buf), off, rows, cols);
}

/// A rows x cols float matrix at byte offset off in b, with `stride` floats
/// from one row to the next: a block of a larger row-major matrix.
MPSMatrix* strided(id<MTLBuffer> b, std::size_t off, std::size_t rows, std::size_t cols, std::size_t stride) {
    if (b == nil) return nil;
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:stride * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:b offset:off descriptor:d];
}

id<MTLBuffer> new_buffer(std::size_t bytes, bool shared) {
    return [ctx().device newBufferWithLength:align_up(bytes == 0 ? 1 : bytes)
                                     options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
}

/// Encode to = from^T for n x n matrices: MPSMatrixCopy reads `from` as
/// column-major storage and writes `to` row-major. false if MPS could not
/// create the copy.
bool encode_transpose(id<MTLCommandBuffer> cb, MPSMatrix* from, MPSMatrix* to, std::size_t n) {
    MPSMatrixCopy* copy = [[MPSMatrixCopy alloc] initWithDevice:ctx().device
                                                       copyRows:n
                                                    copyColumns:n
                                           sourcesAreTransposed:YES
                                      destinationsAreTransposed:NO];
    MPSMatrixCopyOffsets origin = {0, 0, 0, 0};
    MPSMatrixCopyDescriptor* d = [MPSMatrixCopyDescriptor descriptorWithSourceMatrix:from
                                                                   destinationMatrix:to
                                                                             offsets:origin];
    if (copy == nil || d == nil) return false;
    [copy encodeToCommandBuffer:cb copyDescriptor:d];
    return true;
}

/// Encode copies of the n diagonal entries of the n x n float matrix at `off`
/// in f into the shared buffer diag. The diagonal is at the same place in
/// either orientation.
bool encode_diagonal(id<MTLCommandBuffer> cb, id<MTLBuffer> f, std::size_t off, std::size_t n, id<MTLBuffer> diag) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return false;
    for (std::size_t i = 0; i < n; ++i)
        [blit copyFromBuffer:f sourceOffset:off + i * (n + 1) * sizeof(float)
                    toBuffer:diag destinationOffset:i * sizeof(float) size:sizeof(float)];
    [blit endEncoding];
    return true;
}

// Copies the triangle of the n x n row-major matrix at (a, a_off) that a
// Cholesky factor leaves alone into (f, f_off): the strictly upper one when the
// factor is lower, the strictly lower one when it is upper. One blit per row.
bool encode_other_triangle(id<MTLCommandBuffer> cb, id<MTLBuffer> a, std::size_t a_off,
                           id<MTLBuffer> f, std::size_t f_off, std::size_t n, bool lower) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t first = lower ? i + 1 : 0;      // first column of row i to copy
        const std::size_t count = lower ? n - 1 - i : i;  // columns to copy
        if (count == 0) continue;
        const std::size_t at = (i * n + first) * sizeof(float);
        [blit copyFromBuffer:a sourceOffset:a_off + at toBuffer:f destinationOffset:f_off + at
                        size:count * sizeof(float)];
    }
    [blit endEncoding];
    return true;
}

// ---- MTL5's own kernels (#1123) -----------------------------------------
//
// MSL compiled at first use, once per process, as the CUDA and HIP backends
// compile theirs with NVRTC and hipRTC. Fast math is off: the row maximum
// tests for a NaN, which fast math may assume away.

constexpr const char* kernels_msl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct rowreduce_shape { uint m, n, a_off, a_rs, a_cs, r_off, op; };

// op 0 the maximum, which keeps a NaN; 1 the sum; 2 the sum of squares.
inline float combine(uint op, float x, float y) {
    if (op != 0u) return x + y;
    if (isnan(x)) return x;
    if (isnan(y)) return y;
    return max(x, y);
}

// One threadgroup of 64 threads reduces one row: each thread a strided share,
// then a tree in threadgroup memory. A maximum starts from the row's first
// element, which a row has (the caller checks n > 0 for the maximum).
kernel void srowreduce(device const float* a [[buffer(0)]], device float* r [[buffer(1)]],
                       constant rowreduce_shape& p [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    float acc = 0.0f;
    if (row < p.m) {
        const uint base = p.a_off + row * p.a_rs;
        if (p.op == 0u) {
            acc = a[base];
            for (uint j = t; j < p.n; j += 64u) acc = combine(0u, acc, a[base + j * p.a_cs]);
        } else if (p.op == 1u) {
            for (uint j = t; j < p.n; j += 64u) acc += a[base + j * p.a_cs];
        } else {
            for (uint j = t; j < p.n; j += 64u) { const float v = a[base + j * p.a_cs]; acc += v * v; }
        }
    }
    partial[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (t < s) partial[t] = combine(p.op, partial[t], partial[t + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u && row < p.m) r[p.r_off + row] = partial[0];
}

struct rowsoftmax_shape { uint m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, masked, offset; };

// y = the softmax of each row of x (#1120), one threadgroup of 64 threads a
// row, in three passes: the maximum, which keeps a NaN; the sum of
// exp(x - max); and y = exp(x - max) / sum. Under a causal mask row i keeps
// its columns j <= i + offset, and the rest of the row is 0 (the caller
// passes masked = 0 for an offset that keeps every column).
//
// Metal assumes that separate buffer arguments do not alias, so the softmax
// in place, of y the same elements as x, has a kernel of its own with the one
// buffer, srowsoftmax_inplace, which reads x through y at y's offset: each
// element is read and then written by the same thread, after the passes that
// read the row. srowsoftmax takes x and y that do not overlap.
inline void softmax_row(device const float* x, uint x_off, device float* y, constant rowsoftmax_shape& p,
                        uint row, uint t, threadgroup float* partial) {
    const uint k = (p.masked == 0u || p.offset >= p.n || row >= p.n - 1u - p.offset) ? p.n : row + p.offset + 1u;
    const uint xb = x_off + row * p.x_rs;
    float mx = x[xb];
    for (uint j = t; j < k; j += 64u) mx = combine(0u, mx, x[xb + j * p.x_cs]);
    partial[t] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (t < s) partial[t] = combine(0u, partial[t], partial[t + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each thread sums its exponentials in blocks of 1024, which it then adds:
    // one running float sum would stop growing at 2^24, and lose terms far
    // smaller than it, on a long row. Nothing wraps in 32 bits.
    float sum = 0.0f;
    const uint span = 64u * 1024u;
    for (uint j0 = t; j0 < k;) {
        const uint j1 = k - j0 > span ? j0 + span : k;
        float part = 0.0f;
        for (uint j = j0; j < j1; j += 64u) part += exp(x[xb + j * p.x_cs] - mx);
        sum += part;
        if (k - j0 <= span) break;
        j0 += span;
    }
    partial[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (t < s) partial[t] += partial[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = partial[0];
    const uint yb = p.y_off + row * p.y_rs;
    for (uint j = t; j < p.n; j += 64u) y[yb + j * p.y_cs] = j < k ? exp(x[xb + j * p.x_cs] - mx) / sum : 0.0f;
}

kernel void srowsoftmax(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                        constant rowsoftmax_shape& p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    softmax_row(x, p.x_off, y, p, row, t, partial);
}

kernel void srowsoftmax_inplace(device float* y [[buffer(1)]], constant rowsoftmax_shape& p [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    softmax_row(y, p.y_off, y, p, row, t, partial);
}

struct rownorm_shape { uint m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, g_off, b_off, op; float eps; };

// The sum of a threadgroup's 64 values, to every thread.
inline float group_sum(float v, uint t, threadgroup float* partial) {
    partial[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (t < s) partial[t] += partial[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// The largest of a threadgroup's 64 values, to every thread.
inline float group_max(float v, uint t, threadgroup float* partial) {
    partial[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (t < s) partial[t] = max(partial[t], partial[t + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// The row's moments, of the row scaled by sc, to every thread: under the
// layer norm (op 0) shift, its first element, and mean, the mean of
// x - shift; under the RMS norm both 0. q is the sum of the squared
// deviations (x - shift) - mean, so a constant row's are exactly 0; the
// layer norm's mean and q are then corrected by the deviations' sum. Each
// thread sums its share in blocks of 1024 terms, as softmax_row does.
inline void norm_moments(device const float* x, uint xb, constant rownorm_shape& p, float sc, uint t,
                         threadgroup float* partial, thread float& shift, thread float& mean, thread float& corr,
                         thread float& q) {
    const uint span = 64u * 1024u;
    shift = p.op == 0u ? x[xb] * sc : 0.0f;
    mean = 0.0f;
    corr = 0.0f;
    if (p.op == 0u) {
        float s = 0.0f;
        for (uint j0 = t; j0 < p.n;) {
            const uint j1 = p.n - j0 > span ? j0 + span : p.n;
            float part = 0.0f;
            for (uint j = j0; j < j1; j += 64u) part += x[xb + j * p.x_cs] * sc - shift;
            s += part;
            if (p.n - j0 <= span) break;
            j0 += span;
        }
        mean = group_sum(s, t, partial) / float(p.n);
    }
    float s = 0.0f, s1 = 0.0f;
    for (uint j0 = t; j0 < p.n;) {
        const uint j1 = p.n - j0 > span ? j0 + span : p.n;
        float part = 0.0f, part1 = 0.0f;
        for (uint j = j0; j < j1; j += 64u) {
            const float d = (x[xb + j * p.x_cs] * sc - shift) - mean;
            part += d * d;
            part1 += d;
        }
        s += part;
        s1 += part1;
        if (p.n - j0 <= span) break;
        j0 += span;
    }
    q = group_sum(s, t, partial);
    if (p.op == 0u) {   // the corrected two-pass algorithm (see mtl::row_layer_norm)
        s1   = group_sum(s1, t, partial);
        corr = s1 / float(p.n);   // apart from mean, whose rounding would lose it
        q    = max(q - s1 * (s1 / float(p.n)), 0.0f);
    }
}

// y = the layer norm (op 0) or the RMS norm (op 1) of each row of x (#1121),
// one threadgroup of 64 threads a row: the moments, then
// y = ((x - shift) - mean) / sqrt(q/n + eps) * g (+ b). As for the softmax,
// the norm in place has its own kernel over the one buffer.
//
// As mtl::row_layer_norm does on the host: a row whose mean, sum of squares
// or q/n + eps overflows, or whose squares underflow, is summed again scaled
// by sc, a power of two near its largest magnitude, with the exponent held in
// [-126, 126] so that sc stays a normal float, and not where eps scaled would
// overflow. A row not rescanned keeps sc = 1. A zero denominator gives b.
inline void norm_row(device const float* x, uint x_off, device float* y, device const float* g,
                     device const float* b, constant rownorm_shape& p, uint row, uint t, threadgroup float* partial) {
    const uint xb = x_off + row * p.x_rs;
    const float big  = 3.402823466e+38f;
    const float tiny = 9.86076132e-32f;   // FLT_MIN / FLT_EPSILON, as two_norm's rescan (#690)
    float sc = 1.0f, eps_s = p.eps, shift, mean, corr, q;
    norm_moments(x, xb, p, sc, t, partial, shift, mean, corr, q);
    if (!(fabs(mean) <= big) || !(q <= big) || !(q / float(p.n) + p.eps <= big) || q < tiny) {
        float a = 0.0f, bad = 0.0f;
        for (uint j = t; j < p.n; j += 64u) {
            const float v = fabs(x[xb + j * p.x_cs]);
            if (v <= big) a = max(a, v);
            else bad = 1.0f;   // a NaN or an infinity keeps the unscaled sums
        }
        a   = group_max(a, t, partial);
        bad = group_sum(bad, t, partial);
        if (bad == 0.0f && a > 0.0f) {   // a row of zeros keeps them too
            int e = 0;
            frexp(a, e);
            e = clamp(e, -126, 126);
            const float s1 = ldexp(1.0f, -e);
            const float es = p.eps * s1 * s1;
            if (es <= big) {
                sc    = s1;
                eps_s = es;
                norm_moments(x, xb, p, sc, t, partial, shift, mean, corr, q);
            }
        }
    }
    const float r   = sqrt(q / float(p.n) + eps_s);
    const float inv = r == 0.0f ? 0.0f : 1.0f / r;
    const uint yb = p.y_off + row * p.y_rs;
    for (uint j = t; j < p.n; j += 64u) {
        const float v = (((x[xb + j * p.x_cs] * sc - shift) - mean) - corr) * inv * g[p.g_off + j];
        y[yb + j * p.y_cs] = p.op == 0u ? v + b[p.b_off + j] : v;
    }
}

struct epilogue_shape {
    uint m, n, c_off, c_rs, c_cs, r_off, r_rs, r_cs, b_off, c_col_major, act, has_b, has_r, has_t, t_pos0, t_len;
    float t_scale;
};

// erfc(x) for float: Numerical Recipes' erfcc, a Chebyshev fit with a
// fractional error below 1.2e-7 everywhere. MSL has no erf.
inline float erfc_f(float x) {
    const float z = fabs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * exp(-z * z - 1.26551223f +
                            t * (1.00002368f +
                            t * (0.37409196f +
                            t * (0.09678418f +
                            t * (-0.18628806f +
                            t * (0.27886807f +
                            t * (-1.13520398f +
                            t * (1.48851587f +
                            t * (-0.82215223f +
                            t * 0.17087277f)))))))));
    return x >= 0.0f ? r : 2.0f - r;
}

// c = act(c + b) + r, element by element (#1122): act is mtl::activation's
// code, 0 none, 1 GELU (erf form), 2 GELU (tanh form), 3 SiLU, each x s(x)
// with s computed without cancellation (see operation/epilogue.hpp) and 0
// where s is 0. b is read only where has_b says so; has_r is 0 for no r, 1
// to add it and 2 to multiply by it, element by element (#1137); with has_t,
// row i is then scaled by its attention temperature (#1137). A
// grid-stride loop over c's elements in its storage order.
kernel void sepilogue(device float* c [[buffer(0)]], device const float* b [[buffer(1)]],
                      device const float* r [[buffer(2)]], constant epilogue_shape& p [[buffer(3)]],
                      uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    // Offsets are in elements, from each buffer's start.
    const uint total = p.m * p.n;
    for (uint k = gid; k < total; k += threads) {
        const uint i = p.c_col_major != 0u ? k % p.m : k / p.n;
        const uint j = p.c_col_major != 0u ? k / p.m : k % p.n;
        const uint ci = p.c_off + i * p.c_rs + j * p.c_cs;
        float v = c[ci];
        if (p.has_b != 0u) v += b[p.b_off + j];
        // A NaN passes through as it is: the arithmetic below need not
        // carry it on every device, as the GLSL and MSL specs allow.
        if (p.act != 0u && !isnan(v)) {
            float z = v;
            if (p.act == 2u) z = 1.5957691216057307f * (v + 0.044715f * v * v * v);
            float s;
            if (p.act == 1u) {
                s = 0.5f * erfc_f(-v * 0.70710678118654752f);
            } else if (z < 0.0f) {
                const float e = exp(z);
                s = e / (1.0f + e);
            } else {
                s = 1.0f / (1.0f + exp(-z));
            }
            v = s == 0.0f ? 0.0f : v * s;
        }
        if (p.has_r == 1u) v += r[p.r_off + i * p.r_rs + j * p.r_cs];
        else if (p.has_r == 2u) v *= r[p.r_off + i * p.r_rs + j * p.r_cs];
        if (p.has_t != 0u) v *= 1.0f + p.t_scale * log(float((p.t_pos0 + i) / p.t_len) + 1.0f);
        c[ci] = v;
    }
}

struct rope_shape {
    uint m, n, x_off, x_rs, x_cs, f_off, head_dim, pos0, has_f, neox;
    float theta_scale, freq_scale, ext_factor, attn_factor, corr_low, corr_high;
};

// Rotary position embedding over the rows of x (mtl::rope, #1137): row r, at
// position pos0 + r, holds n / head_dim heads; pair i of each head, (x[2i],
// x[2i + 1]) or with neox (x[i], x[i + head_dim / 2]), turns by theta_i =
// (pos0 + r) theta_scale^i / f[i] (f[i] = 1 without has_f). The power is
// built by repeated multiplication, as the host and ggml build it; YaRN
// (ext_factor != 0) as operation/rope.hpp gives it. The library compiles in
// safe math mode with the precise functions (pipeline()), so cos, sin, log
// and / are the precise ones. One thread a pair,
// in a grid-stride loop over the m * n / 2 pairs.
kernel void srope(device float* x [[buffer(0)]], device const float* f [[buffer(1)]],
                  constant rope_shape& p [[buffer(2)]],
                  uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    const uint half_dim = p.head_dim / 2, row_pairs = p.n / 2, total = p.m * row_pairs;
    for (uint k = gid; k < total; k += threads) {
        const uint r = k / row_pairs, q = k % row_pairs;
        const uint h = q / half_dim, i = q % half_dim;
        float theta = float(p.pos0 + r);
        for (uint j = 0; j < i; ++j) theta *= p.theta_scale;
        const float te = theta / (p.has_f != 0u ? f[p.f_off + i] : 1.0f);
        const float ti = p.freq_scale * te;
        float t = ti, ms = p.attn_factor;
        if (p.ext_factor != 0.0f) {
            float span = p.corr_high - p.corr_low;
            if (span < 0.001f) span = 0.001f;
            float y = (float(i) - p.corr_low) / span;
            y = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
            const float ramp = (1.0f - y) * p.ext_factor;
            t = ti * (1.0f - ramp) + te * ramp;
            ms *= 1.0f + 0.1f * log(1.0f / p.freq_scale);
        }
        const float c = cos(t) * ms, s = sin(t) * ms;
        const uint a = h * p.head_dim + (p.neox != 0u ? i : 2 * i), o = a + (p.neox != 0u ? half_dim : 1);
        const uint ia = p.x_off + r * p.x_rs + a * p.x_cs, io = p.x_off + r * p.x_rs + o * p.x_cs;
        const float x0 = x[ia], x1 = x[io];
        x[ia] = x0 * c - x1 * s;
        x[io] = x0 * s + x1 * c;
    }
}

// float to binary16 bits, nearest, ties to even, and binary16 bits to
// float, exactly: ggml::float_to_fp16 and fp16_to_float (#1137), in integer
// arithmetic, so subnormals are kept whatever the GPU's half arithmetic does.
inline ushort to_fp16(float f) {
    const uint x = as_type<uint>(f);
    const uint sign = (x >> 16) & 0x8000u, mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) return ushort(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u | ((mag >> 13) & 0x3ffu) : 0u));
    if (mag >= 0x477ff000u) return ushort(sign | 0x7c00u);
    if (mag < 0x38800000u) {
        if (mag <= 0x33000000u) return ushort(sign);
        const uint e = mag >> 23, m = (mag & 0x7fffffu) | 0x800000u, shift = 126u - e;
        uint h = m >> shift;
        const uint rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u) != 0u)) ++h;
        return ushort(sign | h);
    }
    const uint r = mag - 0x38000000u;
    uint h = r >> 13;
    const uint rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return ushort(sign | h);
}
inline float from_fp16(ushort hb) {
    const uint h = hb, sign = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu;
    uint f = h & 0x3ffu;
    if (e == 0x1fu) return as_type<float>(sign | 0x7f800000u | (f << 13));
    if (e != 0u) return as_type<float>(sign | ((e + 112u) << 23) | (f << 13));
    if (f == 0u) return as_type<float>(sign);
    uint b = 113u;
    while ((f & 0x400u) == 0u) { f <<= 1; --b; }
    return as_type<float>(sign | (b << 23) | ((f & 0x3ffu) << 13));
}

struct kvappend_shape {
    uint m, c, k_off, k_rs, k_cs, v_off, v_rs, v_cs, kc_off, vc_off, pos0;
};

// Rows pos0 .. pos0 + m - 1 of the binary16 caches kc and vc (row-major,
// rows of c) = k and v, rounded (#1137). One thread an element, in a
// grid-stride loop.
kernel void skvappend(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                      device ushort* kc [[buffer(2)]], device ushort* vc [[buffer(3)]],
                      constant kvappend_shape& p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    const uint total = p.m * p.c;
    for (uint e = gid; e < total; e += threads) {
        const uint i = e / p.c, j = e % p.c, dst = (p.pos0 + i) * p.c + j;
        kc[p.kc_off + dst] = to_fp16(k[p.k_off + i * p.k_rs + j * p.k_cs]);
        vc[p.vc_off + dst] = to_fp16(v[p.v_off + i * p.v_rs + j * p.v_cs]);
    }
}

struct pixelshuffle_shape {
    uint m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, grid_w, s, y_col_major;
};

// y = the s x s patch merge of the grid of patch rows x (mtl::pixel_shuffle,
// #1148): x is (grid_w grid_h) x n, y m / s^2 x s^2 n. Row r of y, block
// (r % bw, r / bw) with bw = grid_w / s, holds patch (bx s + dx, by s + dy) at
// columns (dy s + dx) n. One thread an element of y, in a grid-stride loop in
// y's storage order, so that writes coalesce.
kernel void spixelshuffle(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                          constant pixelshuffle_shape& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    const uint ss = p.s * p.s, ym = p.m / ss, yn = p.n * ss, bw = p.grid_w / p.s, total = ym * yn;
    for (uint k = gid; k < total; k += threads) {
        const uint r = p.y_col_major != 0u ? k % ym : k / yn, c = p.y_col_major != 0u ? k / ym : k % yn;
        const uint q = c / p.n, j = c % p.n, dy = q / p.s, dx = q % p.s;
        const uint src = ((r % bw) * p.s + dx) + p.grid_w * ((r / bw) * p.s + dy);
        y[p.y_off + r * p.y_rs + c * p.y_cs] = x[p.x_off + src * p.x_rs + j * p.x_cs];
    }
}

struct addrows_shape {
    uint m, n, x_off, x_rs, x_cs, t_off, t_rs, t_cs, y_off, y_rs, y_cs, y_col_major;
};

// y(i, j) = x(i, j) + t(i, j) for the m x n x and y (mtl::add_rows, #1148):
// t is the table, of at least m rows. One thread an element of y, in a
// grid-stride loop in y's storage order. Metal assumes that separate buffer
// arguments do not alias (see srowsoftmax_inplace), so saddrows takes a y
// that overlaps neither x nor t, and y the same elements as x or as t runs
// saddrows_inplace on the one buffer: y = y + the other operand, at t's
// offset and strides, read and then written by the same thread. The sum is
// the same either way round.
kernel void saddrows_inplace(device const float* o [[buffer(1)]], device float* y [[buffer(2)]],
                             constant addrows_shape& p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    const uint total = p.m * p.n;
    for (uint k = gid; k < total; k += threads) {
        const uint i = p.y_col_major != 0u ? k % p.m : k / p.n, j = p.y_col_major != 0u ? k / p.m : k % p.n;
        const uint at = p.y_off + i * p.y_rs + j * p.y_cs;
        y[at] = y[at] + o[p.t_off + i * p.t_rs + j * p.t_cs];
    }
}
kernel void saddrows(device const float* x [[buffer(0)]], device const float* t [[buffer(1)]],
                     device float* y [[buffer(2)]], constant addrows_shape& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    const uint total = p.m * p.n;
    for (uint k = gid; k < total; k += threads) {
        const uint i = p.y_col_major != 0u ? k % p.m : k / p.n, j = p.y_col_major != 0u ? k / p.m : k % p.n;
        y[p.y_off + i * p.y_rs + j * p.y_cs] = x[p.x_off + i * p.x_rs + j * p.x_cs] + t[p.t_off + i * p.t_rs + j * p.t_cs];
    }
}

struct attention_shape {
    uint  m, n_heads, n_kv, hd, pos0, q_off, q_rs, q_cs, o_off, o_rs, o_cs, kc_off, vc_off;
    float scale;
};

// The reduction (op as in combine) of one value from each of 128 threads,
// returned to every thread; partial is free again on return.
inline float reduce128(threadgroup float* partial, uint op, float v, uint t) {
    partial[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (t < s) partial[t] = combine(op, partial[t], partial[t + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// K and V's element at index e: a cache's binary16 bits, or a float. The
// query and the probabilities are rounded to binary16 alongside a binary16
// cache (#1137), and kept as they are alongside float K and V (#1148).
inline float kv_load(device const ushort* p, uint e) { return from_fp16(p[e]); }
inline float kv_load(device const float* p, uint e) { return p[e]; }
inline float kv_round(device const ushort*, float x) { return from_fp16(to_fp16(x)); }
inline float kv_round(device const float*, float x) { return x; }

// s += x with Kahan's compensation c: a long sum near 1 keeps the terms below
// half its ulp that a plain float sum drops one at a time. The library is
// compiled in the safe math mode, so the additions are not reassociated.
inline void kahan_add(thread float& s, thread float& c, float x) {
    const float y = x - c;
    const float t = s + y;
    c = (t - s) - y;
    s = t;
}

// The score of a position: scale times the dot of the query head qs with K's
// head at kh, its elements kcs apart.
template <typename KV>
inline float attention_score(threadgroup const float* qs, device const KV* kh, uint kcs, uint hd, float scale) {
    float dot = 0.0f;
    for (uint d = 0; d < hd; ++d) dot += qs[d] * kv_load(kh, d * kcs);
    return dot * scale;
}

// The operands of attention_rows: Q is m x n_heads * hd and O the same, K and
// V rows of n_kv * hd, each by an offset (in elements) and row and column
// strides. With causal, row i's positions end at pos0 + i (#1137); without,
// every one of the n rows (#1148).
struct attention_rows_shape {
    uint m, n_heads, n_kv, hd, causal, pos0_or_n;
    uint q_off, q_rs, q_cs, k_off, k_rs, k_cs, v_off, v_rs, v_cs, o_off, o_rs, o_cs;
    float scale;
};

// O(i, head h) = softmax_s(scale q . K_s) V_s over row i's positions, query
// head h on KV head h / (n_heads / n_kv). One threadgroup of 128 a (row,
// head), in three passes over the positions: the maximum score, the sum of
// exp(score - max), then 128 positions at a time, their probabilities in
// threadgroup memory and each thread's two output elements (hd <= 256)
// accumulated over them, a partial sum each 128 added to the total. Each
// thread's share of the sum, and each total, is summed with Kahan's
// compensation, so that a long sum near 1 keeps terms below half its ulp.
// The library's precise exp.
template <typename KV>
inline void attention_rows(device const float* q, device const KV* k, device const KV* v, device float* o,
                           thread const attention_rows_shape& p, uint t, uint g, uint groups,
                           threadgroup float* qs, threadgroup float* partial, threadgroup float* ps) {
    const uint group = p.n_heads / p.n_kv;
    for (uint b = g; b < p.m * p.n_heads; b += groups) {
        const uint i = b / p.n_heads, h = b % p.n_heads, ko = h / group * p.hd;
        const uint n_pos = p.causal != 0u ? p.pos0_or_n + i + 1u : p.pos0_or_n;
        device const KV* kb = k + p.k_off + ko * p.k_cs;
        device const KV* vb = v + p.v_off + ko * p.v_cs;
        for (uint d = t; d < p.hd; d += 128u) qs[d] = kv_round(k, q[p.q_off + i * p.q_rs + (h * p.hd + d) * p.q_cs]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = -INFINITY;
        for (uint s = t; s < n_pos; s += 128u)
            mx = combine(0u, mx, attention_score(qs, kb + s * p.k_rs, p.k_cs, p.hd, p.scale));
        mx = reduce128(partial, 0u, mx, t);
        float sum = 0.0f, sum_c = 0.0f;
        for (uint s = t; s < n_pos; s += 128u)
            kahan_add(sum, sum_c, exp(attention_score(qs, kb + s * p.k_rs, p.k_cs, p.hd, p.scale) - mx));
        sum = reduce128(partial, 1u, sum, t);
        const float inv = 1.0f / sum;
        float acc0 = 0.0f, acc1 = 0.0f, acc0_c = 0.0f, acc1_c = 0.0f;
        for (uint s0 = 0; s0 < n_pos; s0 += 128u) {
            const uint s = s0 + t;
            ps[t] = s < n_pos ? kv_round(k, exp(attention_score(qs, kb + s * p.k_rs, p.k_cs, p.hd, p.scale) - mx) * inv)
                              : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint cnt = min(n_pos - s0, 128u);
            float c0 = 0.0f, c1 = 0.0f;
            for (uint j = 0; j < cnt; ++j) {
                device const KV* vh = vb + (s0 + j) * p.v_rs;
                if (t < p.hd) c0 += ps[j] * kv_load(vh, t * p.v_cs);
                if (t + 128u < p.hd) c1 += ps[j] * kv_load(vh, (t + 128u) * p.v_cs);
            }
            kahan_add(acc0, acc0_c, c0);
            kahan_add(acc1, acc1_c, c1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t < p.hd) o[p.o_off + i * p.o_rs + (h * p.hd + t) * p.o_cs] = acc0;
        if (t + 128u < p.hd) o[p.o_off + i * p.o_rs + (h * p.hd + t + 128u) * p.o_cs] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);   // qs is the next (row, head)'s
    }
}

// Causal attention over the binary16 caches (mtl::causal_attention, #1137),
// as operation/attention.hpp gives it: q rounded to binary16, the
// probabilities rounded to binary16 before they weight V. The caches are
// row-major, rows of n_kv * hd.
kernel void sattention(device const float* q [[buffer(0)]], device const ushort* kc [[buffer(1)]],
                       device const ushort* vc [[buffer(2)]], device float* o [[buffer(3)]],
                       constant attention_shape& p [[buffer(4)]],
                       uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                       uint groups [[threadgroups_per_grid]]) {
    threadgroup float qs[256];
    threadgroup float partial[128];
    threadgroup float ps[128];
    const uint row = p.n_kv * p.hd;
    const attention_rows_shape r{p.m, p.n_heads, p.n_kv, p.hd, 1u, p.pos0, p.q_off, p.q_rs, p.q_cs, p.kc_off, row, 1u,
                                 p.vc_off, row, 1u, p.o_off, p.o_rs, p.o_cs, p.scale};
    attention_rows(q, kc, vc, o, r, t, g, groups, qs, partial, ps);
}

// Bidirectional attention over float K and V of n rows (mtl::self_attention,
// #1148): every row attends to every position, nothing rounded. Metal
// assumes buffer arguments do not alias, and the caller passes an O that
// overlaps no operand.
kernel void sself_attention(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                            device const float* v [[buffer(2)]], device float* o [[buffer(3)]],
                            constant attention_rows_shape& p [[buffer(4)]],
                            uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                            uint groups [[threadgroups_per_grid]]) {
    threadgroup float qs[256];
    threadgroup float partial[128];
    threadgroup float ps[128];
    const attention_rows_shape r = p;
    attention_rows(q, k, v, o, r, t, g, groups, qs, partial, ps);
}

kernel void srownorm(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                     constant rownorm_shape& p [[buffer(2)]], device const float* g [[buffer(3)]],
                     device const float* b [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    norm_row(x, p.x_off, y, g, b, p, row, t, partial);
}

kernel void srownorm_inplace(device float* y [[buffer(1)]], constant rownorm_shape& p [[buffer(2)]],
                             device const float* g [[buffer(3)]], device const float* b [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    norm_row(y, p.y_off, y, g, b, p, row, t, partial);
}

// The row reductions, softmax and norms of a row longer than one block
// (#1174), which many threadgroups share. srowreduce, srowsoftmax and
// srownorm give a row to one threadgroup of 64 threads: on the M2 a row of
// 2^25 took 640 ms for the layer norm, against 2.7 ms for 4096 rows of 4096.
// Here a row is cut into blocks of p.block elements (a multiple of 64), each
// its own threadgroup, and the passes are separate dispatches of one serial
// encoder, which Metal runs in order. A block pass writes each block's
// partial results to the scratch s; a row pass, one threadgroup a row,
// combines them into the row's statistics, also in s. The arithmetic is the
// one-threadgroup kernels'; only the order of the sums differs: a block's 64
// shares are added as a tree, then a row's blocks, as each thread's share of
// them, as a tree. Nothing is read back between the passes.

// combine's reduction (op 0 the maximum, keeping a NaN; else the sum) of a
// threadgroup's 64 values, to every thread.
inline float group_combine(uint op, float v, uint t, threadgroup float* partial) {
    partial[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 32u; h > 0u; h >>= 1) {
        if (t < h) partial[t] = combine(op, partial[t], partial[t + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

struct rowreduce_split_shape { uint m, n, a_off, a_rs, a_cs, r_off, op, block, blocks, stage; };

// Stage 0, a threadgroup a block: its reduction into s; stage 1, a
// threadgroup a row: the reduction of its blocks' into r.
kernel void srowreduce_split(device const float* a [[buffer(0)]], device float* r [[buffer(1)]],
                             constant rowreduce_split_shape& p [[buffer(2)]], device float* s [[buffer(3)]],
                             uint idx [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    const uint row = p.stage == 1u ? idx : idx / p.blocks;
    if (row >= p.m) return;   // the whole threadgroup, before any barrier
    const uint base = p.a_off + row * p.a_rs;
    // A maximum starts from the row's first element, a sum from 0.
    float acc = p.op == 0u ? a[base] : 0.0f;
    if (p.stage == 1u) {
        for (uint w = t; w < p.blocks; w += 64u) acc = combine(p.op, acc, s[row * p.blocks + w]);
    } else {
        const uint w = idx - row * p.blocks, j0 = w * p.block;
        const uint j1 = p.n - j0 > p.block ? j0 + p.block : p.n;
        for (uint j = j0 + t; j < j1; j += 64u) {
            const float v = a[base + j * p.a_cs];
            acc = combine(p.op, acc, p.op == 2u ? v * v : v);
        }
    }
    acc = group_combine(p.op, acc, t, partial);
    if (t != 0u) return;
    if (p.stage == 1u) r[p.r_off + row] = acc;
    else s[idx] = acc;
}

struct rowsoftmax_split_shape { uint m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, masked, offset, block, blocks, stage; };

// The softmax of srowsoftmax, in five passes over s, which holds 2 floats a
// row (the maximum, the sum), then one a block of every row:
//   stage 0  each block: its maximum over the row's kept columns;
//   stage 1  each row: the maximum, from its blocks';
//   stage 2  each block: the sum of exp(x - max) over its kept columns;
//   stage 3  each row: the sum, from its blocks';
//   stage 4  each block: y = exp(x - max) / sum, and 0 past the mask.
// In place, x is y at y's offset, as in srowsoftmax_inplace: each element is
// read and then written by the same thread, in stage 4 alone.
inline void softmax_split(device const float* x, uint x_off, device float* y, device float* s,
                          constant rowsoftmax_split_shape& p, uint idx, uint t, threadgroup float* partial) {
    const bool per_row = p.stage == 1u || p.stage == 3u;
    const uint row = per_row ? idx : idx / p.blocks;
    if (row >= p.m) return;   // the whole threadgroup, before any barrier
    const uint xb = x_off + row * p.x_rs;
    const uint k = (p.masked == 0u || p.offset >= p.n || row >= p.n - 1u - p.offset) ? p.n : row + p.offset + 1u;
    device float* part = s + 2u * p.m + row * p.blocks;
    if (per_row) {
        const bool is_max = p.stage == 1u;
        // A row's first element is always kept: the start of its maximum.
        float v = is_max ? x[xb] : 0.0f;
        for (uint w = t; w < p.blocks; w += 64u) v = combine(is_max ? 0u : 1u, v, part[w]);
        v = group_combine(is_max ? 0u : 1u, v, t, partial);
        if (t == 0u) s[2u * row + (is_max ? 0u : 1u)] = v;
        return;
    }
    const uint w = idx - row * p.blocks, j0 = w * p.block;
    const uint j1 = p.n - j0 > p.block ? j0 + p.block : p.n;
    const uint kb = min(j1, k);   // the block's kept columns end here
    if (p.stage == 0u) {
        float mx = x[xb];
        for (uint j = j0 + t; j < kb; j += 64u) mx = combine(0u, mx, x[xb + j * p.x_cs]);
        mx = group_combine(0u, mx, t, partial);
        if (t == 0u) part[w] = mx;
        return;
    }
    const float mx = s[2u * row];
    if (p.stage == 2u) {
        float sum = 0.0f;
        for (uint j = j0 + t; j < kb; j += 64u) sum += exp(x[xb + j * p.x_cs] - mx);
        sum = group_sum(sum, t, partial);
        if (t == 0u) part[w] = sum;
        return;
    }
    const float sum = s[2u * row + 1u];
    const uint yb = p.y_off + row * p.y_rs;
    for (uint j = j0 + t; j < j1; j += 64u) y[yb + j * p.y_cs] = j < k ? exp(x[xb + j * p.x_cs] - mx) / sum : 0.0f;
}

kernel void srowsoftmax_split(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                              constant rowsoftmax_split_shape& p [[buffer(2)]], device float* s [[buffer(3)]],
                              uint idx [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    softmax_split(x, p.x_off, y, s, p, idx, t, partial);
}

kernel void srowsoftmax_split_inplace(device float* y [[buffer(1)]], constant rowsoftmax_split_shape& p [[buffer(2)]],
                                      device float* s [[buffer(3)]], uint idx [[threadgroup_position_in_grid]],
                                      uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    softmax_split(y, p.y_off, y, s, p, idx, t, partial);
}

struct rownorm_split_shape {
    uint m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, g_off, b_off, op;
    float eps;
    uint block, blocks, stage, round;
};

// The layer norm (op 0) and RMS norm (op 1) of srownorm, in passes over s,
// which holds NSTAT floats a row, then NPART a block of every row:
//   stage 0  each block: the sum of x * sc - shift (layer norm), and in
//            round 0 its largest finite magnitude and whether it holds a NaN
//            or an infinity;
//   stage 1  each row: the mean, from its blocks' sums;
//   stage 2  each block: the sums of d and d^2, d = (x * sc - shift) - mean;
//   stage 3  each row: q and the correction, as norm_moments does, and in
//            round 0 whether the row is summed again, scaled, as norm_row
//            decides;
//   stage 4  each block: y = (((x * sc - shift) - mean) - corr) * inv * g (+ b).
// The host encodes stages 0 to 3 twice, round 0 and round 1, then stage 4.
// Round 1 does nothing for a row that round 0 did not mark. In place, x is y
// at y's offset, as in srownorm_inplace: stage 4 alone writes, each element
// after the same thread reads it.
constant uint NSTAT = 8u, NPART = 3u;
constant uint SC = 0u, EPS_S = 1u, SHIFT = 2u, MEAN = 3u, CORR = 4u, INV = 5u, AMAX = 6u, REDO = 7u;

inline void norm_split(device const float* x, uint x_off, device float* y, device const float* g,
                       device const float* b, device float* s, constant rownorm_split_shape& p, uint idx, uint t,
                       threadgroup float* partial) {
    const float big  = 3.402823466e+38f;
    const float tiny = 9.86076132e-32f;   // as norm_row
    const bool per_row = p.stage == 1u || p.stage == 3u;
    const uint row = per_row ? idx : idx / p.blocks;
    if (row >= p.m) return;   // the whole threadgroup, before any barrier
    device float* st = s + row * NSTAT;
    if (p.round == 1u && p.stage < 4u && st[REDO] == 0.0f) return;
    const uint xb = x_off + row * p.x_rs;
    device float* part = s + p.m * NSTAT + row * p.blocks * NPART;

    if (p.stage == 1u) {
        float sum = 0.0f, a = 0.0f, bad = 0.0f;
        for (uint w = t; w < p.blocks; w += 64u) {
            sum += part[w * NPART];
            a = max(a, part[w * NPART + 1u]);
            bad += part[w * NPART + 2u];
        }
        sum = group_sum(sum, t, partial);
        if (p.round == 0u) {
            a   = group_max(a, t, partial);
            bad = group_sum(bad, t, partial);
        }
        if (t == 0u) {
            if (p.round == 0u) {
                st[SC]    = 1.0f;
                st[EPS_S] = p.eps;
                st[AMAX]  = bad == 0.0f ? a : -1.0f;   // -1: keep the unscaled sums
                st[REDO]  = 0.0f;
            }
            st[SHIFT] = p.op == 0u ? x[xb] * st[SC] : 0.0f;
            st[MEAN]  = p.op == 0u ? sum / float(p.n) : 0.0f;
        }
        return;
    }
    if (p.stage == 3u) {
        float q = 0.0f, s1 = 0.0f;
        for (uint w = t; w < p.blocks; w += 64u) {
            q += part[w * NPART];
            s1 += part[w * NPART + 1u];
        }
        q  = group_sum(q, t, partial);
        s1 = group_sum(s1, t, partial);
        if (t != 0u) return;
        const float mean = st[MEAN];
        float corr = 0.0f;
        if (p.op == 0u) {   // the corrected two-pass algorithm (see mtl::row_layer_norm)
            corr = s1 / float(p.n);
            q    = max(q - s1 * (s1 / float(p.n)), 0.0f);
        }
        const float eps_s = st[EPS_S];
        float redo = 0.0f;
        if (p.round == 0u && (!(fabs(mean) <= big) || !(q <= big) || !(q / float(p.n) + p.eps <= big) || q < tiny)) {
            const float a = st[AMAX];
            if (a > 0.0f) {   // no NaN or infinity, and not all zeros
                int e = 0;
                frexp(a, e);
                e = clamp(e, -126, 126);
                const float sc = ldexp(1.0f, -e);
                const float es = p.eps * sc * sc;
                if (es <= big) {
                    st[SC]    = sc;
                    st[EPS_S] = es;
                    redo      = 1.0f;
                }
            }
        }
        st[REDO] = redo;
        const float r = sqrt(q / float(p.n) + eps_s);
        st[CORR] = corr;
        st[INV]  = r == 0.0f ? 0.0f : 1.0f / r;
        return;
    }

    // Stages 0, 2 and 4: the block w of the row, columns [j0, j1).
    const uint w = idx - row * p.blocks, j0 = w * p.block;
    const uint j1 = p.n - j0 > p.block ? j0 + p.block : p.n;
    const float sc = p.round == 0u && p.stage == 0u ? 1.0f : st[SC];
    if (p.stage == 0u) {
        const float shift = p.op == 0u ? x[xb] * sc : 0.0f;
        float sum = 0.0f, a = 0.0f, bad = 0.0f;
        for (uint j = j0 + t; j < j1; j += 64u) {
            const float v = x[xb + j * p.x_cs];
            if (p.op == 0u) sum += v * sc - shift;
            if (p.round == 0u) {
                const float av = fabs(v);
                if (av <= big) a = max(a, av);
                else bad = 1.0f;
            }
        }
        sum = group_sum(sum, t, partial);
        if (p.round == 0u) {
            a   = group_max(a, t, partial);
            bad = group_sum(bad, t, partial);
        }
        if (t == 0u) {
            part[w * NPART]      = sum;
            part[w * NPART + 1u] = a;
            part[w * NPART + 2u] = bad;
        }
        return;
    }
    const float shift = st[SHIFT], mean = st[MEAN];
    if (p.stage == 2u) {
        float q = 0.0f, s1 = 0.0f;
        for (uint j = j0 + t; j < j1; j += 64u) {
            const float d = (x[xb + j * p.x_cs] * sc - shift) - mean;
            q += d * d;
            s1 += d;
        }
        q  = group_sum(q, t, partial);
        s1 = group_sum(s1, t, partial);
        if (t == 0u) {
            part[w * NPART]      = q;
            part[w * NPART + 1u] = s1;
        }
        return;
    }
    // Stage 4.
    const float corr = st[CORR], inv = st[INV];
    const uint yb = p.y_off + row * p.y_rs;
    for (uint j = j0 + t; j < j1; j += 64u) {
        const float v = (((x[xb + j * p.x_cs] * sc - shift) - mean) - corr) * inv * g[p.g_off + j];
        y[yb + j * p.y_cs] = p.op == 0u ? v + b[p.b_off + j] : v;
    }
}

kernel void srownorm_split(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                           constant rownorm_split_shape& p [[buffer(2)]], device const float* g [[buffer(3)]],
                           device const float* b [[buffer(4)]], device float* s [[buffer(5)]],
                           uint idx [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    norm_split(x, p.x_off, y, g, b, s, p, idx, t, partial);
}

kernel void srownorm_split_inplace(device float* y [[buffer(1)]], constant rownorm_split_shape& p [[buffer(2)]],
                                   device const float* g [[buffer(3)]], device const float* b [[buffer(4)]],
                                   device float* s [[buffer(5)]], uint idx [[threadgroup_position_in_grid]],
                                   uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[64];
    norm_split(y, p.y_off, y, g, b, s, p, idx, t, partial);
}
struct blockgemv_shape { uint scheme, rows, cols, row_bytes, w_off, x_off, y_off; };

// y = W x for block-quantized W (#1124): W is rows rows of row_bytes bytes of
// encoded blocks from byte w_off on, in the scheme device_block_scheme_v
// numbers (0 mxint8, 1 mxfp4, 2 q8_0, 3 q4_k, 4 q6_k, 5 q4_0, 6 q5_0, 7 f16,
// 8 bf16). Each weight is decoded as the host decodes it, inside the kernel,
// as the CUDA and HIP kernel does (device_kernel_source.hpp): one
// threadgroup of 128 threads a row, a unit of 32 consecutive weights at a
// time (a row of one-element blocks may end in a shorter one), and a tree in
// threadgroup memory. The binary16 and E8M0 scales are built from their bits.
inline float bg_fp16(device const uchar* p) {
    const uint h = uint(p[0]) | (uint(p[1]) << 8);
    const uint sign = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu;
    uint f = h & 0x3ffu;
    if (e == 0x1fu) return as_type<float>(sign | 0x7f800000u | (f << 13));
    if (e != 0u) return as_type<float>(sign | ((e + 112u) << 23) | (f << 13));
    if (f == 0u) return as_type<float>(sign);
    uint b = 113u;
    while ((f & 0x400u) == 0u) { f <<= 1; --b; }
    return as_type<float>(sign | (b << 23) | ((f & 0x3ffu) << 13));
}
inline float bg_e8m0(uint e) { return e == 0u ? as_type<float>(0x00400000u) : as_type<float>(e << 23); }
inline float bg_e2m1(uint code) {
    const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = m[code & 7u];
    return (code & 8u) != 0u ? -v : v;
}
inline float bg_int8(uchar b) { return float(int(b) - (int(b & 0x80u) << 1)); }
inline float bg_bf16(device const uchar* p) { return as_type<float>((uint(p[0]) | (uint(p[1]) << 8)) << 16); }
// The 4-bit quant of weight t < 32 of a Q4_0 or Q5_0 block's quants qs.
inline uint bg_nibble(device const uchar* qs, uint t) { return t < 16u ? (qs[t] & 15u) : (qs[t - 16u] >> 4); }
inline uint bg_word(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
// The dot of unit u of a row (its weights 32 u to 32 u + n - 1) with x[0, n):
// n is 32, but for a one-element scheme the row's last unit may be shorter.
inline float bg_unit_dot(uint scheme, device const uchar* row, uint u, device const float* x, uint n) {
    float acc = 0.0f;
    if (scheme == 0u) {          // mxint8: 33-byte blocks of 32
        device const uchar* b = row + u * 33u;
        if (b[0] == 255u) return as_type<float>(0x7fc00000u);
        const float scale = bg_e8m0(b[0]);
        for (uint t = 0; t < 32u; ++t) acc += (bg_int8(b[1 + t]) * 0.015625f * scale) * x[t];
    } else if (scheme == 1u) {   // mxfp4: 17-byte blocks of 32
        device const uchar* b = row + u * 17u;
        if (b[0] == 255u) return as_type<float>(0x7fc00000u);
        const float scale = bg_e8m0(b[0]);
        for (uint t = 0; t < 32u; ++t) {
            const uint v = b[1 + (t & 15u)];
            acc += (bg_e2m1(t < 16u ? (v & 15u) : (v >> 4)) * scale) * x[t];
        }
    } else if (scheme == 2u) {   // q8_0: 34-byte blocks of 32
        device const uchar* b = row + u * 34u;
        const float d = bg_fp16(b);
        for (uint t = 0; t < 32u; ++t) acc += (bg_int8(b[2 + t]) * d) * x[t];
    } else if (scheme == 3u) {   // q4_k: 144-byte blocks of 256, unit = sub-block s
        device const uchar* b = row + (u / 8u) * 144u;
        const uint s = u % 8u;
        device const uchar* q = b + 4;
        uint sc, m;
        if (s < 4u) { sc = q[s] & 63u; m = q[s + 4] & 63u; }
        else { sc = (q[s + 4] & 15u) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
        const float d1 = bg_fp16(b) * float(sc), m1 = bg_fp16(b + 2) * float(m);
        device const uchar* qs = b + 16 + (s / 2u) * 32u;
        for (uint t = 0; t < 32u; ++t) {
            const uint v = (s % 2u == 0u) ? (qs[t] & 15u) : (qs[t] >> 4);
            acc += (d1 * float(v) - m1) * x[t];
        }
    } else if (scheme == 5u) {   // q4_0: 18-byte blocks of 32
        device const uchar* b = row + u * 18u;
        const float d = bg_fp16(b);
        for (uint t = 0; t < 32u; ++t) acc += (float(int(bg_nibble(b + 2, t)) - 8) * d) * x[t];
    } else if (scheme == 6u) {   // q5_0: 22-byte blocks of 32
        device const uchar* b = row + u * 22u;
        const float d = bg_fp16(b);
        const uint qh = bg_word(b + 2);
        for (uint t = 0; t < 32u; ++t) acc += (float(int(bg_nibble(b + 6, t) | (((qh >> t) & 1u) << 4)) - 16) * d) * x[t];
    } else if (scheme == 7u) {   // f16: one weight in 2 bytes
        device const uchar* b = row + u * 64u;
        for (uint t = 0; t < n; ++t) acc += bg_fp16(b + 2u * t) * x[t];
    } else if (scheme == 8u) {   // bf16: one weight in 2 bytes
        device const uchar* b = row + u * 64u;
        for (uint t = 0; t < n; ++t) acc += bg_bf16(b + 2u * t) * x[t];
    } else {                     // q6_k: 210-byte blocks of 256, unit = (half h, k)
        device const uchar* b = row + (u / 8u) * 210u;
        const uint r = u % 8u, h = r / 4u, k = r % 4u;
        const float d = bg_fp16(b + 208);
        device const uchar* sc = b + 192 + 8u * h + 2u * k;
        for (uint t = 0; t < 32u; ++t) {
            const uint lo = b[64u * h + t + 32u * (k % 2u)], hi = b[128u + 32u * h + t];
            const int qv = int(((k < 2u) ? (lo & 15u) : (lo >> 4)) | (((hi >> (2u * k)) & 3u) << 4)) - 32;
            acc += (d * bg_int8(sc[t / 16u]) * float(qv)) * x[t];
        }
    }
    return acc;
}
kernel void sblockgemv(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant blockgemv_shape& p [[buffer(3)]],
                       uint i [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float partial[128];
    float acc = 0.0f;
    if (i < p.rows) {
        device const uchar* row = w + p.w_off + i * p.row_bytes;
        for (uint u = t; u < (p.cols + 31u) / 32u; u += 128u)
            acc += bg_unit_dot(p.scheme, row, u, x + p.x_off + 32u * u, min(p.cols - 32u * u, 32u));
    }
    partial[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (t < s) partial[t] += partial[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u && i < p.rows) y[p.y_off + i] = partial[0];
}
struct blockgemm_shape { uint scheme, m, n, k, row_bytes, w_off, x_off, x_rs, x_cs, y_off, y_rs, y_cs; };

// Weight j of a row, decoded alone, with the arithmetic of bg_unit_dot.
inline float bg_weight(uint scheme, device const uchar* row, uint j) {
    const uint t = j % 32u;
    if (scheme == 0u) {          // mxint8
        device const uchar* b = row + (j / 32u) * 33u;
        if (b[0] == 255u) return as_type<float>(0x7fc00000u);
        return bg_int8(b[1 + t]) * 0.015625f * bg_e8m0(b[0]);
    }
    if (scheme == 1u) {          // mxfp4
        device const uchar* b = row + (j / 32u) * 17u;
        if (b[0] == 255u) return as_type<float>(0x7fc00000u);
        const uint v = b[1 + (t & 15u)];
        return bg_e2m1(t < 16u ? (v & 15u) : (v >> 4)) * bg_e8m0(b[0]);
    }
    if (scheme == 2u) {          // q8_0
        device const uchar* b = row + (j / 32u) * 34u;
        return bg_int8(b[2 + t]) * bg_fp16(b);
    }
    if (scheme == 5u) {          // q4_0
        device const uchar* b = row + (j / 32u) * 18u;
        return float(int(bg_nibble(b + 2, t)) - 8) * bg_fp16(b);
    }
    if (scheme == 6u) {          // q5_0
        device const uchar* b = row + (j / 32u) * 22u;
        return float(int(bg_nibble(b + 6, t) | (((bg_word(b + 2) >> t) & 1u) << 4)) - 16) * bg_fp16(b);
    }
    if (scheme == 7u) return bg_fp16(row + 2u * j);   // f16
    if (scheme == 8u) return bg_bf16(row + 2u * j);   // bf16
    if (scheme == 3u) {          // q4_k
        device const uchar* b = row + (j / 256u) * 144u;
        const uint s = (j % 256u) / 32u;
        device const uchar* q = b + 4;
        uint sc, m;
        if (s < 4u) { sc = q[s] & 63u; m = q[s + 4] & 63u; }
        else { sc = (q[s + 4] & 15u) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
        const uint v = b[16 + (s / 2u) * 32u + t];
        return bg_fp16(b) * float(sc) * float((s % 2u == 0u) ? (v & 15u) : (v >> 4)) - bg_fp16(b + 2) * float(m);
    }
    device const uchar* b = row + (j / 256u) * 210u;   // q6_k
    const uint r = (j % 256u) / 32u, h = r / 4u, k = r % 4u;
    const uint lo = b[64u * h + t + 32u * (k % 2u)], hi = b[128u + 32u * h + t];
    const int qv = int(((k < 2u) ? (lo & 15u) : (lo >> 4)) | (((hi >> (2u * k)) & 3u) << 4)) - 32;
    return bg_fp16(b + 208) * bg_int8(b[192u + 8u * h + 2u * k + t / 16u]) * float(qv);
}

// Y(i, :) = row tokens[i] of W, decoded (#1137): an embedding lookup, as the
// CUDA and HIP kernel mtl5_block_gather computes it. Each weight is decoded
// by bg_weight, as sblockgemm decodes it; one threadgroup a row of Y, which
// is addressed by an element offset and a row and a column stride. Every
// token is a row of W: the host checks them before the dispatch.
struct blockgather_shape { uint scheme, count, cols, row_bytes, w_off, y_off, y_rs, y_cs; };
kernel void sblockgather(device const uchar* w [[buffer(0)]], device const uint* tokens [[buffer(1)]],
                         device float* y [[buffer(2)]], constant blockgather_shape& p [[buffer(3)]],
                         uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    if (g >= p.count) return;
    device const uchar* row = w + p.w_off + tokens[g] * p.row_bytes;
    for (uint j = t; j < p.cols; j += 64u) y[p.y_off + g * p.y_rs + j * p.y_cs] = bg_weight(p.scheme, row, j);
}

// Y(i, :) = X(i, :) + row i of W, decoded (mtl::add_rows, #1148), as the
// CUDA and HIP kernel mtl5_block_add_rows computes it. Each weight is decoded
// by bg_weight, as sblockgather decodes it; one threadgroup a row. X and Y
// are m x cols, addressed by an element offset and a row and a column
// stride. Y may be X: each element is read before it is written, by its own
// thread. Y the same elements as X runs sblockaddrows_inplace, on the one
// buffer (Metal assumes that separate buffer arguments do not alias).
struct blockaddrows_shape { uint scheme, m, cols, row_bytes, w_off, x_off, x_rs, x_cs, y_off, y_rs, y_cs; };
kernel void sblockaddrows_inplace(device const uchar* w [[buffer(0)]], device float* y [[buffer(2)]],
                                  constant blockaddrows_shape& p [[buffer(3)]],
                                  uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    if (g >= p.m) return;
    device const uchar* row = w + p.w_off + g * p.row_bytes;
    for (uint j = t; j < p.cols; j += 64u) {
        const uint at = p.y_off + g * p.y_rs + j * p.y_cs;
        y[at] = y[at] + bg_weight(p.scheme, row, j);
    }
}
kernel void sblockaddrows(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]], constant blockaddrows_shape& p [[buffer(3)]],
                          uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    if (g >= p.m) return;
    device const uchar* row = w + p.w_off + g * p.row_bytes;
    for (uint j = t; j < p.cols; j += 64u)
        y[p.y_off + g * p.y_rs + j * p.y_cs] = x[p.x_off + g * p.x_rs + j * p.x_cs] + bg_weight(p.scheme, row, j);
}

// Y (m x n) = W (m x k) X (k x n) for block-quantized W (#1124), as the
// CUDA and HIP kernel mtl5_block_gemm computes it: a threadgroup of 256
// threads a 32 x 32 tile of Y, decoding the tile's weights into threadgroup
// memory 32 steps of k at a time. X and Y are addressed by an element offset
// and a row and a column stride. k is a multiple of 32 but for a one-element
// scheme (f16, bf16), whose last step of k is guarded.
kernel void sblockgemm(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant blockgemm_shape& p [[buffer(3)]],
                       uint2 g [[threadgroup_position_in_grid]], uint2 l2 [[thread_position_in_threadgroup]]) {
    // Position attributes are all vectors or all scalars in one kernel.
    threadgroup float ws[32][33];
    threadgroup float xs[32][33];
    const uint t = l2.x, tr = t / 32u, tc = t % 32u, i0 = g.y * 32u, j0 = g.x * 32u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        for (uint e = t; e < 1024u; e += 256u) {
            const uint r = e / 32u, c = e % 32u;
            ws[r][c] = i0 + r < p.m && k0 + c < p.k ? bg_weight(p.scheme, w + p.w_off + (i0 + r) * p.row_bytes, k0 + c) : 0.0f;
            xs[r][c] = j0 + c < p.n && k0 + r < p.k ? x[p.x_off + (k0 + r) * p.x_rs + (j0 + c) * p.x_cs] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0; l < 32u; ++l) {
            const float b = xs[l][tc];
            for (uint q = 0; q < 4u; ++q) acc[q] += ws[tr + 8u * q][l] * b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint q = 0; q < 4u; ++q) {
        const uint i = i0 + tr + 8u * q, j = j0 + tc;
        if (i < p.m && j < p.n) y[p.y_off + i * p.y_rs + j * p.y_cs] = acc[q];
    }
}
)MSL";

struct blockgemm_shape {
    std::uint32_t scheme, m, n, k, row_bytes, w_off, x_off, x_rs, x_cs, y_off, y_rs, y_cs;
};

struct blockgemv_shape { std::uint32_t scheme, rows, cols, row_bytes, w_off, x_off, y_off; };
struct blockgather_shape { std::uint32_t scheme, count, cols, row_bytes, w_off, y_off, y_rs, y_cs; };

struct rowreduce_shape { std::uint32_t m, n, a_off, a_rs, a_cs, r_off, op; };
struct rowsoftmax_shape { std::uint32_t m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, masked, offset; };
struct rownorm_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, g_off, b_off, op;
    float         eps;
};
struct rowreduce_split_shape { std::uint32_t m, n, a_off, a_rs, a_cs, r_off, op, block, blocks, stage; };
struct rowsoftmax_split_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, masked, offset, block, blocks, stage;
};
struct rownorm_split_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, g_off, b_off, op;
    float         eps;
    std::uint32_t block, blocks, stage, round;
};

/// A row longer than row_block elements is split across threadgroups, a
/// block each (#1174); row_split_runs counts the operations that ran split.
/// Both are for tests, through mtl5_metal_set_row_block and
/// mtl5_metal_row_split_runs. On the M2, 8 * 1024 was faster than 16, 32 and
/// 64 * 1024 for one row of 2^14 to 2^25 elements, and for 8 to 512 rows of
/// 2^14 to 2^16, apart from a few cases of 128 or 256 rows of 2^14 (at most
/// 0.3 ms slower). 4 * 1024 was faster only for rows of 2^25 (up to 15%), and
/// slower for 4096 rows of 2^13, which 8 * 1024 leaves unsplit.
std::atomic<std::size_t> row_block{8 * 1024};
std::atomic<std::size_t> row_split_runs{0};

/// The blocks of a row of n elements, and the scratch floats of m such rows
/// (stats a row, parts a block), or 0 if an index would exceed 32 bits.
struct split_plan {
    std::size_t blocks = 0, floats = 0;
};
split_plan split_plan_of(std::size_t m, std::size_t n, std::size_t block, std::size_t stats, std::size_t parts) {
    constexpr std::size_t u32 = 0xffffffffu;
    split_plan s;
    s.blocks = (n + block - 1) / block;
    if (m > u32 / s.blocks || m * s.blocks > u32 / parts) return {};
    s.floats = m * stats + m * s.blocks * parts;
    if (s.floats > u32) return {};
    return s;
}

/// Encode one pass of a split kernel: groups threadgroups of 64.
void encode_pass(id<MTLComputeCommandEncoder> enc, const void* shape, std::size_t bytes, std::size_t groups) {
    [enc setBytes:shape length:bytes atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

struct epilogue_shape {
    std::uint32_t m, n, c_off, c_rs, c_cs, r_off, r_rs, r_cs, b_off, c_col_major, act, has_b, has_r, has_t, t_pos0,
        t_len;
    float t_scale;
};
struct rope_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, f_off, head_dim, pos0, has_f, neox;
    float         theta_scale, freq_scale, ext_factor, attn_factor, corr_low, corr_high;
};
struct kvappend_shape {
    std::uint32_t m, c, k_off, k_rs, k_cs, v_off, v_rs, v_cs, kc_off, vc_off, pos0;
};
struct attention_shape {
    std::uint32_t m, n_heads, n_kv, hd, pos0, q_off, q_rs, q_cs, o_off, o_rs, o_cs, kc_off, vc_off;
    float         scale;
};
struct attention_rows_shape {
    std::uint32_t m, n_heads, n_kv, hd, causal, pos0_or_n;
    std::uint32_t q_off, q_rs, q_cs, k_off, k_rs, k_cs, v_off, v_rs, v_cs, o_off, o_rs, o_cs;
    float         scale;
};
struct pixelshuffle_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, y_off, y_rs, y_cs, grid_w, s, y_col_major;
};
struct addrows_shape {
    std::uint32_t m, n, x_off, x_rs, x_cs, t_off, t_rs, t_cs, y_off, y_rs, y_cs, y_col_major;
};
struct blockaddrows_shape {
    std::uint32_t scheme, m, cols, row_bytes, w_off, x_off, x_rs, x_cs, y_off, y_rs, y_cs;
};

/// The pipeline of a kernel in kernels_msl, compiled at its first use; nil,
/// with the error in last_error, if it does not compile.
id<MTLComputePipelineState> pipeline(const char* name) {
    static std::mutex                                          lock;
    static id<MTLLibrary>                                      library = nil;
    static std::string                                         library_error;
    static NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines = nil;
    std::lock_guard<std::mutex> guard(lock);
    if (library == nil && library_error.empty()) {
        MTLCompileOptions* o = [MTLCompileOptions new];
        // mathMode is in the macOS 15 and iOS 18 SDKs: an older SDK compiles
        // only the fallback.
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
        if (@available(macOS 15.0, iOS 18.0, *)) {
            // Safe mode alone keeps the fast cos, sin, log and erfc:
            // fastMathEnabled = NO selected the precise ones, and so does this.
            o.mathMode = MTLMathModeSafe;
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* e = nil;
        library = [ctx().device newLibraryWithSource:[NSString stringWithUTF8String:kernels_msl] options:o error:&e];
        if (library == nil)
            library_error = std::string("MTL5's Metal kernels do not compile: ") +
                            (e != nil ? e.localizedDescription.UTF8String : "no error given");
        pipelines = [NSMutableDictionary dictionary];
    }
    if (library == nil) {
        last_error = library_error;
        return nil;
    }
    NSString* key = [NSString stringWithUTF8String:name];
    id<MTLComputePipelineState> p = pipelines[key];
    if (p != nil) return p;
    id<MTLFunction> f = [library newFunctionWithName:key];
    NSError* e = nil;
    if (f != nil) p = [ctx().device newComputePipelineStateWithFunction:f error:&e];
    if (p == nil) {
        last_error = std::string("MTL5's Metal kernel ") + name + " has no pipeline" +
                     (e != nil ? std::string(": ") + e.localizedDescription.UTF8String : std::string());
        return nil;
    }
    pipelines[key] = p;
    return p;
}

MPSVector* vector(const void* buf, std::size_t off, std::size_t n) {
    MPSVectorDescriptor* d = [MPSVectorDescriptor vectorDescriptorWithLength:n dataType:MPSDataTypeFloat32];
    return [[MPSVector alloc] initWithBuffer:buffer_of(buf) offset:off descriptor:d];
}

} // namespace

// The same as in include/mtl/interface/metal_runtime.hpp (#1119).
struct mtl5_metal_block {
    const void* object;
    std::size_t offset, rows, cols, stride;
};

namespace {

// The split forms of the row operations (#1174), for a row longer than
// row_block: the kernels *_split in kernels_msl, their passes encoded in one
// serial encoder, with a private scratch buffer that lives until run returns.
// The arguments are the callers', checked by them.

int srow_reduce_split(int op, std::size_t m, std::size_t n, std::size_t block, const void* a, std::uint32_t a_off,
                      std::uint32_t a_rs, std::uint32_t a_cs, void* r, std::uint32_t r_off) {
    const char* what = "mtl5_metal_srow_reduce";
    const split_plan plan = split_plan_of(m, n, block, 0, 1);
    if (plan.floats == 0) return fail(4, "mtl5_metal_srow_reduce: a split row's scratch exceeds 32 bits");
    id<MTLComputePipelineState> p = pipeline("srowreduce_split");
    if (p == nil) return 4;
    id<MTLBuffer> s = new_buffer(plan.floats * sizeof(float), false);
    if (s == nil) return fail(2, "mtl5_metal_srow_reduce: could not allocate a split row's scratch");
    id<MTLCommandBuffer> cb = [queue() commandBuffer];
    if (cb == nil) return fail(5, what);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return fail(5, what);
    [enc setComputePipelineState:p];
    [enc setBuffer:buffer_of(a) offset:0 atIndex:0];
    [enc setBuffer:buffer_of(r) offset:0 atIndex:1];
    [enc setBuffer:s offset:0 atIndex:3];
    const auto c32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    for (std::uint32_t stage = 0; stage < 2; ++stage) {
        const rowreduce_split_shape shape{c32(m), c32(n),     a_off,           a_rs,  a_cs, r_off, c32(op),
                                          c32(block), c32(plan.blocks), stage};
        encode_pass(enc, &shape, sizeof shape, stage == 1 ? m : m * plan.blocks);
    }
    [enc endEncoding];
    const int rc = run(cb, what);
    if (rc == 0) row_split_runs.fetch_add(1);
    return rc;
}

int srow_softmax_split(std::size_t m, std::size_t n, std::size_t block, bool in_place, const void* x, void* y,
                       rowsoftmax_shape base) {
    const char* what = "mtl5_metal_srow_softmax";
    const split_plan plan = split_plan_of(m, n, block, 2, 1);
    if (plan.floats == 0) return fail(4, "mtl5_metal_srow_softmax: a split row's scratch exceeds 32 bits");
    id<MTLComputePipelineState> p = pipeline(in_place ? "srowsoftmax_split_inplace" : "srowsoftmax_split");
    if (p == nil) return 4;
    id<MTLBuffer> s = new_buffer(plan.floats * sizeof(float), false);
    if (s == nil) return fail(2, "mtl5_metal_srow_softmax: could not allocate a split row's scratch");
    id<MTLCommandBuffer> cb = [queue() commandBuffer];
    if (cb == nil) return fail(5, what);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return fail(5, what);
    [enc setComputePipelineState:p];
    if (!in_place) [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
    [enc setBuffer:buffer_of(y) offset:0 atIndex:1];
    [enc setBuffer:s offset:0 atIndex:3];
    for (std::uint32_t stage = 0; stage < 5; ++stage) {
        const rowsoftmax_split_shape shape{base.m,      base.n,      base.x_off,  base.x_rs, base.x_cs,
                                           base.y_off,  base.y_rs,   base.y_cs,   base.masked, base.offset,
                                           static_cast<std::uint32_t>(block),
                                           static_cast<std::uint32_t>(plan.blocks), stage};
        encode_pass(enc, &shape, sizeof shape, stage == 1 || stage == 3 ? m : m * plan.blocks);
    }
    [enc endEncoding];
    const int rc = run(cb, what);
    if (rc == 0) row_split_runs.fetch_add(1);
    return rc;
}

int srow_norm_split(std::size_t m, std::size_t n, std::size_t block, bool in_place, const void* x, void* y,
                    const void* g, const void* b, rownorm_shape base) {
    const char* what = "mtl5_metal_srow_norm";
    const split_plan plan = split_plan_of(m, n, block, 8, 3);
    if (plan.floats == 0) return fail(4, "mtl5_metal_srow_norm: a split row's scratch exceeds 32 bits");
    id<MTLComputePipelineState> p = pipeline(in_place ? "srownorm_split_inplace" : "srownorm_split");
    if (p == nil) return 4;
    id<MTLBuffer> s = new_buffer(plan.floats * sizeof(float), false);
    if (s == nil) return fail(2, "mtl5_metal_srow_norm: could not allocate a split row's scratch");
    id<MTLCommandBuffer> cb = [queue() commandBuffer];
    if (cb == nil) return fail(5, what);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return fail(5, what);
    [enc setComputePipelineState:p];
    if (!in_place) [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
    [enc setBuffer:buffer_of(y) offset:0 atIndex:1];
    [enc setBuffer:buffer_of(g) offset:0 atIndex:3];
    [enc setBuffer:buffer_of(b) offset:0 atIndex:4];
    [enc setBuffer:s offset:0 atIndex:5];
    const auto pass = [&](std::uint32_t stage, std::uint32_t round) {
        const rownorm_split_shape shape{base.m,     base.n,     base.x_off, base.x_rs, base.x_cs, base.y_off,
                                        base.y_rs,  base.y_cs,  base.g_off, base.b_off, base.op,  base.eps,
                                        static_cast<std::uint32_t>(block),
                                        static_cast<std::uint32_t>(plan.blocks), stage, round};
        encode_pass(enc, &shape, sizeof shape, stage == 1 || stage == 3 ? m : m * plan.blocks);
    };
    // Stages 0 to 3 in two rounds: round 1 rescans only the rows round 0 marked.
    for (std::uint32_t round = 0; round < 2; ++round)
        for (std::uint32_t stage = 0; stage < 4; ++stage) pass(stage, round);
    pass(4, 0);
    [enc endEncoding];
    const int rc = run(cb, what);
    if (rc == 0) row_split_runs.fetch_add(1);
    return rc;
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
    if (buf != nullptr) CFBridgingRelease(buf);   // a command buffer using it keeps it until done
}

// ---- Streams (#1136) ---------------------------------------------------

void* mtl5_metal_stream_create() {
    @autoreleasepool {
        if (!mtl5_metal_available()) { fail(1, "mtl5_metal_stream_create: no Metal device with MPS support"); return nullptr; }
        auto* s = new (std::nothrow) stream_impl;
        if (s == nullptr) { fail(2, "mtl5_metal_stream_create: out of memory"); return nullptr; }
        s->queue     = [ctx().device newCommandQueue];
        s->committed = [NSMutableArray array];
        if (s->queue == nil || s->committed == nil) {
            delete s;
            fail(5, "mtl5_metal_stream_create: newCommandQueue failed");
            return nullptr;
        }
        return s;
    }
}

void mtl5_metal_stream_destroy(void* stream) {
    if (stream == nullptr) return;
    @autoreleasepool {
        auto* s = static_cast<stream_impl*>(stream);
        if (current == s) current = nullptr;
        (void)drain(s, "mtl5_metal_stream_destroy");
        delete s;
    }
}

int mtl5_metal_stream_wait(void* stream) {
    @autoreleasepool {
        return drain(static_cast<stream_impl*>(stream), "stream::wait");
    }
}

int mtl5_metal_stream_ready(const void* stream) {
    @autoreleasepool {
        id<MTLCommandBuffer> last = static_cast<const stream_impl*>(stream)->committed.lastObject;
        return last == nil || last.status >= MTLCommandBufferStatusCompleted ? 1 : 0;
    }
}

void* mtl5_metal_stream_enter(void* stream) {
    void* previous = current;
    current        = static_cast<stream_impl*>(stream);
    return previous;
}

void mtl5_metal_stream_leave(void* previous) { current = static_cast<stream_impl*>(previous); }

void* mtl5_metal_stream_queue(const void* stream) {
    return (__bridge void*)static_cast<const stream_impl*>(stream)->queue;
}

std::size_t mtl5_metal_stream_commits(const void* stream) {
    return static_cast<const stream_impl*>(stream)->commits.load();
}

std::size_t mtl5_metal_shared_commits() { return shared_commits.load(); }

void* mtl5_metal_stream_hold(void* stream) {
    @autoreleasepool {
        auto* s = static_cast<stream_impl*>(stream);
        id<MTLSharedEvent> event = [ctx().device newSharedEvent];
        if (event == nil) { fail(5, "mtl5_metal_stream_hold: newSharedEvent failed"); return nullptr; }
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        if (cb == nil) { fail(5, "mtl5_metal_stream_hold: no command buffer"); return nullptr; }
        [cb encodeWaitForEvent:event value:1];
        [cb commit];
        [s->committed addObject:cb];
        return (void*)CFBridgingRetain(event);
    }
}

void mtl5_metal_stream_release(void* gate) {
    if (gate == nullptr) return;
    @autoreleasepool {
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)gate;
        event.signaledValue = 1;
        CFBridgingRelease(gate);
    }
}

/// The host address of a shared buffer's contents; nullptr for private storage.
void* mtl5_metal_contents(const void* buf) {
    id<MTLBuffer> b = buffer_of(buf);
    return host_visible(b) ? b.contents : nullptr;
}

int mtl5_metal_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes) {
    @autoreleasepool {
        const char* what = "mtl5_metal_copy_to_buffer";
        if (current != nullptr && aligned(dst_off) && aligned(bytes)) {
            // On a stream: the host bytes are copied into a staging buffer now,
            // so src is free when the call returns, and blitted in order.
            if (bytes == 0) return 0;
            id<MTLBuffer> staging = [ctx().device newBufferWithBytes:src length:bytes
                                                             options:MTLResourceStorageModeShared];
            if (staging == nil) return fail(2, what);
            return blit_copy(staging, 0, buffer_of(dst), dst_off, bytes, what);
        }
        const host_section h(what);
        if (h.rc != 0) return h.rc;
        return write_bytes(buffer_of(dst), dst_off, src, bytes, what);
    }
}

int mtl5_metal_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes) {
    @autoreleasepool {
        const host_section h("mtl5_metal_copy_from_buffer");
        if (h.rc != 0) return h.rc;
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
        const host_section h("mtl5_metal_copy_buffer");
        if (h.rc != 0) return h.rc;
        std::string tmp(bytes, '\0');
        const int rc = read_bytes(s, src_off, tmp.data(), bytes, "mtl5_metal_copy_buffer");
        if (rc != 0) return rc;
        return write_bytes(d, dst_off, tmp.data(), bytes, "mtl5_metal_copy_buffer");
    }
}

int mtl5_metal_fill_zero(void* buf, std::size_t off, std::size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = buffer_of(buf);
        if (current != nullptr && aligned(off) && aligned(bytes))   // on a stream: in order, on the GPU
            return with_blit("mtl5_metal_fill_zero", [&](id<MTLBlitCommandEncoder> blit) {
                [blit fillBuffer:b range:NSMakeRange(off, bytes) value:0];
            });
        const host_section h("mtl5_metal_fill_zero");
        if (h.rc != 0) return h.rc;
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
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgemm: no command buffer");
        [gemm encodeToCommandBuffer:cb leftMatrix:left rightMatrix:right resultMatrix:result];
        return run(cb, "mtl5_metal_sgemm");
    }
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i for i < count (#1119), every
/// product encoded into one command buffer and submitted once. Each operand
/// is a row-major block: rows x cols floats at a byte offset in its buffer,
/// `stride` floats from one row to the next. op is the transpose of the
/// stored block when trans_a or trans_b. The caller keeps the results apart
/// from each other and from the inputs.
int mtl5_metal_sgemm_many(std::size_t count, int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                          float alpha, float beta, const mtl5_metal_block* a, const mtl5_metal_block* b,
                          const mtl5_metal_block* c) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sgemm_many";
        if (count == 0 || m == 0 || n == 0) return 0;
        MPSMatrixMultiplication* gemm =
            [[MPSMatrixMultiplication alloc] initWithDevice:ctx().device
                                              transposeLeft:(trans_a != 0)
                                             transposeRight:(trans_b != 0)
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:alpha
                                                       beta:beta];
        if (gemm == nil) return fail(4, "mtl5_metal_sgemm_many: MPS could not create the multiplication");
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        for (std::size_t i = 0; i < count; ++i) {
            MPSMatrix* left   = strided(buffer_of(a[i].object), a[i].offset, a[i].rows, a[i].cols, a[i].stride);
            MPSMatrix* right  = strided(buffer_of(b[i].object), b[i].offset, b[i].rows, b[i].cols, b[i].stride);
            MPSMatrix* result = strided(buffer_of(c[i].object), c[i].offset, c[i].rows, c[i].cols, c[i].stride);
            if (left == nil || right == nil || result == nil)
                return fail(4, "mtl5_metal_sgemm_many: MPS could not create an operand");
            [gemm encodeToCommandBuffer:cb leftMatrix:left rightMatrix:right resultMatrix:result];
        }
        return run(cb, what);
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
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgemv: no command buffer");
        [gemv encodeToCommandBuffer:cb inputMatrix:mat inputVector:in resultVector:out];
        return run(cb, "mtl5_metal_sgemv");
    }
}

std::size_t mtl5_metal_set_row_block(std::size_t block) {
    if (block < 64 || block > 64 * 1024 || block % 64 != 0) return 0;
    return row_block.exchange(block);
}

std::size_t mtl5_metal_row_split_runs() { return row_split_runs.load(); }

/// r (m) = the reduction of each row of the m x n matrix A (#1123): op 0 the
/// maximum, 1 the sum, 2 the sum of squares. A is stored row-major as
/// a_rows x a_cols (n x m when col_major, else m x n). Offsets are in bytes.
/// The maximum of a row with no columns is the caller's to refuse: here n = 0
/// gives r = 0 for every op.
int mtl5_metal_srow_reduce(int op, std::size_t m, std::size_t n, int col_major,
                           const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                           void* r, std::size_t r_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_srow_reduce";
        static_cast<void>(a_rows);
        if (op < 0 || op > 2) return fail(4, "mtl5_metal_srow_reduce: op is not 0, 1 or 2");
        if (m == 0) return 0;
        if (n == 0) return mtl5_metal_fill_zero(r, r_off, m * sizeof(float));
        constexpr std::size_t u32 = 0xffffffffu;
        // The kernel's indices are 32-bit: the last element of A and of r must
        // fit, and a lane's column index, stepping by 64, must not wrap.
        if (m > u32 || n > u32 - 64 || a_cols > u32 || a_off / 4 > u32 || r_off / 4 > u32 - (m - 1) ||
            (m - 1) * (col_major ? 1 : a_cols) + (n - 1) * (col_major ? a_cols : 1) > u32 - a_off / 4)
            return fail(4, "mtl5_metal_srow_reduce: a size or offset exceeds 32 bits");
        if (const std::size_t block = row_block.load(); n > block)
            return srow_reduce_split(op, m, n, block, a, static_cast<std::uint32_t>(a_off / 4),
                                     static_cast<std::uint32_t>(col_major ? 1 : a_cols),
                                     static_cast<std::uint32_t>(col_major ? a_cols : 1), r,
                                     static_cast<std::uint32_t>(r_off / 4));
        id<MTLComputePipelineState> p = pipeline("srowreduce");
        if (p == nil) return 4;
        const rowreduce_shape shape{static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(a_off / 4),
                                    static_cast<std::uint32_t>(col_major ? 1 : a_cols),
                                    static_cast<std::uint32_t>(col_major ? a_cols : 1),
                                    static_cast<std::uint32_t>(r_off / 4), static_cast<std::uint32_t>(op)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(a) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(r) offset:0 atIndex:1];
        [enc setBytes:&shape length:sizeof shape atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// y (rows) = W x (cols) for block-quantized W (#1124): `rows` rows of
/// `row_bytes` bytes of encoded blocks of `scheme` (device_block_scheme_v),
/// decoded inside the kernel sblockgemv. Offsets are in bytes; cols is a
/// multiple of 32, but for a one-element scheme.
int mtl5_metal_sblock_gemv(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes, const void* w,
                           std::size_t w_off, const void* x, std::size_t x_off, void* y, std::size_t y_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sblock_gemv";
        if (scheme < 0 || scheme > 8) return fail(4, "mtl5_metal_sblock_gemv: no kernel decodes the scheme");
        if (rows == 0) return 0;
        if (cols == 0) return mtl5_metal_fill_zero(y, y_off, rows * sizeof(float));
        // One-element schemes (7 f16, 8 bf16) take any cols; the others come in units of 32.
        if (scheme < 7 && cols % 32 != 0) return fail(4, "mtl5_metal_sblock_gemv: cols is not a multiple of 32");
        constexpr std::size_t u32 = 0xffffffffu;
        // The kernel's indices are 32-bit: W's bytes from w_off on, x's and
        // y's elements, and a thread's unit index, stepping by 128.
        const std::size_t bytes = rows * row_bytes;
        if (bytes / rows != row_bytes || rows > u32 || cols > u32 - 128 * 32 || w_off > u32 || bytes > u32 - w_off ||
            x_off / 4 > u32 - cols || y_off / 4 > u32 - rows)
            return fail(4, "mtl5_metal_sblock_gemv: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sblockgemv");
        if (p == nil) return 4;
        const blockgemv_shape shape{static_cast<std::uint32_t>(scheme), static_cast<std::uint32_t>(rows),
                                    static_cast<std::uint32_t>(cols), static_cast<std::uint32_t>(row_bytes),
                                    static_cast<std::uint32_t>(w_off), static_cast<std::uint32_t>(x_off / 4),
                                    static_cast<std::uint32_t>(y_off / 4)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(w) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(x) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// Y(i, :) = row tokens[i] of W, decoded inside the kernel sblockgather
/// (#1137): W has `rows` rows of `row_bytes` bytes of encoded blocks of
/// `scheme`, and `cols` columns; Y is count x cols (cols x count when
/// y_col_major). The tokens are host memory, copied into a shared buffer;
/// each is below rows. Offsets are in bytes.
int mtl5_metal_sblock_gather(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes, const void* w,
                             std::size_t w_off, const std::uint32_t* tokens, std::size_t count, int y_col_major,
                             void* y, std::size_t y_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sblock_gather";
        if (scheme < 0 || scheme > 8) return fail(4, "mtl5_metal_sblock_gather: no kernel decodes the scheme");
        if (count == 0 || cols == 0) return 0;
        for (std::size_t i = 0; i < count; ++i)
            if (tokens[i] >= rows) return fail(4, "mtl5_metal_sblock_gather: a token is not a row of W");
        constexpr std::size_t u32 = 0xffffffffu;
        // The kernel's indices are 32-bit: W's bytes from w_off on, and Y's
        // elements from y_off on.
        const std::size_t bytes = rows * row_bytes, y_rs = y_col_major ? 1 : cols, y_cs = y_col_major ? count : 1;
        if (bytes / rows != row_bytes || rows > u32 || cols > u32 - 64 || count > u32 || w_off > u32 ||
            bytes > u32 - w_off || count > u32 / cols || y_off / 4 > u32 - count * cols)
            return fail(4, "mtl5_metal_sblock_gather: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sblockgather");
        if (p == nil) return 4;
        id<MTLBuffer> tb = new_buffer(count * sizeof(std::uint32_t), true);
        if (tb == nil) return fail(2, "mtl5_metal_sblock_gather: could not allocate the tokens");
        std::memcpy(tb.contents, tokens, count * sizeof(std::uint32_t));
        const blockgather_shape shape{static_cast<std::uint32_t>(scheme),    static_cast<std::uint32_t>(count),
                                      static_cast<std::uint32_t>(cols),      static_cast<std::uint32_t>(row_bytes),
                                      static_cast<std::uint32_t>(w_off),     static_cast<std::uint32_t>(y_off / 4),
                                      static_cast<std::uint32_t>(y_rs),      static_cast<std::uint32_t>(y_cs)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(w) offset:0 atIndex:0];
        [enc setBuffer:tb offset:0 atIndex:1];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// Y (m x n) = W (m x k) X (k x n) for block-quantized W (#1124), decoded
/// inside the kernel sblockgemm. X is stored k x n (n x k when x_col_major)
/// and Y m x n (n x m when y_col_major). Offsets are in bytes; k is a
/// multiple of 32, but for a one-element scheme.
int mtl5_metal_sblock_gemm(int scheme, std::size_t m, std::size_t n, std::size_t k, std::size_t row_bytes,
                           const void* w, std::size_t w_off, int x_col_major, const void* x, std::size_t x_off,
                           int y_col_major, void* y, std::size_t y_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sblock_gemm";
        if (scheme < 0 || scheme > 8) return fail(4, "mtl5_metal_sblock_gemm: no kernel decodes the scheme");
        if (m == 0 || n == 0) return 0;
        if (k == 0) return mtl5_metal_fill_zero(y, y_off, m * n * sizeof(float));
        // One-element schemes (7 f16, 8 bf16) take any k; the others come in units of 32.
        if (scheme < 7 && k % 32 != 0) return fail(4, "mtl5_metal_sblock_gemm: k is not a multiple of 32");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t bytes = m * row_bytes;
        // The kernel's indices are 32-bit: W's bytes, X's and Y's elements,
        // and the edges of the last tiles.
        if (bytes / m != row_bytes || m > u32 - 32 || n > u32 - 32 || k > u32 - 32 || w_off > u32 ||
            bytes > u32 - w_off || k > u32 / n || m > u32 / n || x_off / 4 > u32 - k * n || y_off / 4 > u32 - m * n)
            return fail(4, "mtl5_metal_sblock_gemm: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sblockgemm");
        if (p == nil) return 4;
        const auto c32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const blockgemm_shape shape{c32(scheme), c32(m), c32(n), c32(k), c32(row_bytes), c32(w_off),
                                    c32(x_off / 4), c32(x_col_major ? 1 : n), c32(x_col_major ? k : 1),
                                    c32(y_off / 4), c32(y_col_major ? 1 : n), c32(y_col_major ? m : 1)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(w) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(x) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (m + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// y = the softmax of each row of the m x n matrix x (#1120); under a causal
/// mask (masked != 0), over row i's columns j <= i + offset, with the rest
/// of the row 0. x is stored row-major with x_cols columns (n x m when
/// x_col_major, else m x n), and y likewise. Offsets are in bytes. y may be
/// x, the same elements in the same layout, for the softmax in place, which
/// runs srowsoftmax_inplace on the one buffer; any other overlap is the
/// caller's to avoid.
int mtl5_metal_srow_softmax(std::size_t m, std::size_t n, int masked, std::size_t offset,
                            int x_col_major, const void* x, std::size_t x_off, std::size_t x_cols,
                            int y_col_major, void* y, std::size_t y_off, std::size_t y_cols) {
    @autoreleasepool {
        const char* what = "mtl5_metal_srow_softmax";
        if (m == 0 || n == 0) return 0;
        if (offset >= n) masked = 0;   // keeps every column: no mask, and offset fits
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t x_rs = x_col_major ? 1 : x_cols, x_cs = x_col_major ? x_cols : 1;
        const std::size_t y_rs = y_col_major ? 1 : y_cols, y_cs = y_col_major ? y_cols : 1;
        // The kernel's indices are 32-bit: the last element of x and of y must
        // fit, and a lane's column index, stepping by 64, must not wrap.
        if (m > u32 || n > u32 - 64 || x_cols > u32 || y_cols > u32 || x_off / 4 > u32 || y_off / 4 > u32 ||
            (m - 1) * x_rs + (n - 1) * x_cs > u32 - x_off / 4 || (m - 1) * y_rs + (n - 1) * y_cs > u32 - y_off / 4)
            return fail(4, "mtl5_metal_srow_softmax: a size or offset exceeds 32 bits");
        const bool in_place = x == y && x_off == y_off && x_col_major == y_col_major && x_cols == y_cols;
        const rowsoftmax_shape shape{static_cast<std::uint32_t>(m),        static_cast<std::uint32_t>(n),
                                     static_cast<std::uint32_t>(x_off / 4), static_cast<std::uint32_t>(x_rs),
                                     static_cast<std::uint32_t>(x_cs),     static_cast<std::uint32_t>(y_off / 4),
                                     static_cast<std::uint32_t>(y_rs),     static_cast<std::uint32_t>(y_cs),
                                     static_cast<std::uint32_t>(masked != 0 ? 1 : 0),
                                     static_cast<std::uint32_t>(masked != 0 ? offset : 0)};
        if (const std::size_t block = row_block.load(); n > block)
            return srow_softmax_split(m, n, block, in_place, x, y, shape);
        id<MTLComputePipelineState> p = pipeline(in_place ? "srowsoftmax_inplace" : "srowsoftmax");
        if (p == nil) return 4;
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        if (!in_place) [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:1];
        [enc setBytes:&shape length:sizeof shape atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// y = the layer norm (layer != 0) or the RMS norm (b is not read) of each
/// row of the m x n matrix x (#1121); x and y are stored as in
/// mtl5_metal_srow_softmax, and g and b have n elements. Offsets are in
/// bytes. y may be x, the same elements in the same layout, which runs
/// srownorm_inplace; any other overlap is the caller's to avoid.
int mtl5_metal_srow_norm(int layer, std::size_t m, std::size_t n, float eps,
                         int x_col_major, const void* x, std::size_t x_off, std::size_t x_cols,
                         const void* g, std::size_t g_off, const void* b, std::size_t b_off,
                         int y_col_major, void* y, std::size_t y_off, std::size_t y_cols) {
    @autoreleasepool {
        const char* what = "mtl5_metal_srow_norm";
        if (m == 0 || n == 0) return 0;
        if (layer == 0) {   // RMS norm: b is not read; bind g in its place
            b     = g;
            b_off = g_off;
        }
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t x_rs = x_col_major ? 1 : x_cols, x_cs = x_col_major ? x_cols : 1;
        const std::size_t y_rs = y_col_major ? 1 : y_cols, y_cs = y_col_major ? y_cols : 1;
        // The kernel's indices are 32-bit: the last element of x, y, g and b
        // must fit, and a lane's column index, stepping by 64, must not wrap.
        if (m > u32 || n > u32 - 64 || x_cols > u32 || y_cols > u32 || x_off / 4 > u32 || y_off / 4 > u32 ||
            g_off / 4 > u32 - (n - 1) || b_off / 4 > u32 - (n - 1) ||
            (m - 1) * x_rs + (n - 1) * x_cs > u32 - x_off / 4 || (m - 1) * y_rs + (n - 1) * y_cs > u32 - y_off / 4)
            return fail(4, "mtl5_metal_srow_norm: a size or offset exceeds 32 bits");
        const bool in_place = x == y && x_off == y_off && x_col_major == y_col_major && x_cols == y_cols;
        const rownorm_shape shape{static_cast<std::uint32_t>(m),        static_cast<std::uint32_t>(n),
                                  static_cast<std::uint32_t>(x_off / 4), static_cast<std::uint32_t>(x_rs),
                                  static_cast<std::uint32_t>(x_cs),     static_cast<std::uint32_t>(y_off / 4),
                                  static_cast<std::uint32_t>(y_rs),     static_cast<std::uint32_t>(y_cs),
                                  static_cast<std::uint32_t>(g_off / 4), static_cast<std::uint32_t>(b_off / 4),
                                  static_cast<std::uint32_t>(layer != 0 ? 0 : 1), eps};
        if (const std::size_t block = row_block.load(); n > block)
            return srow_norm_split(m, n, block, in_place, x, y, g, b, shape);
        id<MTLComputePipelineState> p = pipeline(in_place ? "srownorm_inplace" : "srownorm");
        if (p == nil) return 4;
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        if (!in_place) [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:1];
        [enc setBytes:&shape length:sizeof shape atIndex:2];
        [enc setBuffer:buffer_of(g) offset:0 atIndex:3];
        [enc setBuffer:buffer_of(b) offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// c = act(c + b) + r, element by element (#1122): c and r are m x n, stored
/// as in mtl5_metal_srow_softmax; b has n elements; act is mtl::activation's
/// code. b and r may be null (not read). Offsets are in bytes. b or r over
/// c's storage is the caller's to avoid.
int mtl5_metal_sepilogue(std::size_t m, std::size_t n, int act, int c_col_major, void* c, std::size_t c_off,
                         std::size_t c_cols, const void* b, std::size_t b_off, int r_col_major, const void* r,
                         std::size_t r_off, std::size_t r_cols, int r_mul, int has_t, std::size_t t_pos0,
                         std::size_t t_len, float t_scale) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sepilogue";
        if (m == 0 || n == 0) return 0;
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t c_rs = c_col_major ? 1 : c_cols, c_cs = c_col_major ? c_cols : 1;
        const std::size_t r_rs = r_col_major ? 1 : r_cols, r_cs = r_col_major ? r_cols : 1;
        const std::size_t threads = std::min<std::size_t>((m * n + 255) / 256, 65535) * 256;
        // The kernel's indices are 32-bit: the element count plus a grid's
        // step, and the last element of c and r, must fit.
        if (m > u32 || n > u32 || (m * n) / n != m || m * n > u32 - threads || c_cols > u32 ||
            c_off / 4 > u32 || (m - 1) * c_rs + (n - 1) * c_cs > u32 - c_off / 4 ||
            (b != nullptr && b_off / 4 > u32 - (n - 1)) ||
            (r != nullptr && (r_cols > u32 || r_off / 4 > u32 || (m - 1) * r_rs + (n - 1) * r_cs > u32 - r_off / 4)) ||
            (has_t != 0 && (t_len == 0 || t_len > u32 || t_pos0 > u32 - m)))
            return fail(4, "mtl5_metal_sepilogue: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sepilogue");
        if (p == nil) return 4;
        const epilogue_shape shape{static_cast<std::uint32_t>(m),        static_cast<std::uint32_t>(n),
                                   static_cast<std::uint32_t>(c_off / 4), static_cast<std::uint32_t>(c_rs),
                                   static_cast<std::uint32_t>(c_cs),     static_cast<std::uint32_t>(r_off / 4),
                                   static_cast<std::uint32_t>(r_rs),     static_cast<std::uint32_t>(r_cs),
                                   static_cast<std::uint32_t>(b_off / 4),
                                   static_cast<std::uint32_t>(c_col_major != 0), static_cast<std::uint32_t>(act),
                                   static_cast<std::uint32_t>(b != nullptr),
                                   static_cast<std::uint32_t>(r == nullptr ? 0 : r_mul != 0 ? 2 : 1),
                                   static_cast<std::uint32_t>(has_t != 0),
                                   static_cast<std::uint32_t>(has_t != 0 ? t_pos0 : 0),
                                   static_cast<std::uint32_t>(has_t != 0 ? t_len : 1),
                                   t_scale};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        // Absent b and r: c is bound in their place and not read.
        [enc setBuffer:buffer_of(c) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(b != nullptr ? b : c) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(r != nullptr ? r : c) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(threads / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// Rotary position embedding over the rows of x (#1137): x is m x n, stored
/// as in mtl5_metal_srow_softmax; row r is at position pos0 + r; f has
/// head_dim / 2 factors, or is null (every factor 1). Offsets are in bytes.
/// f over x's storage is the caller's to avoid.
int mtl5_metal_srope(std::size_t m, std::size_t n, int x_col_major, void* x, std::size_t x_off, std::size_t x_cols,
                     const void* f, std::size_t f_off, std::size_t head_dim, std::size_t pos0, float theta_scale,
                     int neox, float freq_scale, float ext_factor, float attn_factor, float corr_low,
                     float corr_high) {
    @autoreleasepool {
        const char* what = "mtl5_metal_srope";
        if (m == 0 || n == 0) return 0;
        if (head_dim == 0 || head_dim % 2 != 0 || n % head_dim != 0)
            return fail(4, "mtl5_metal_srope: head_dim must be even, not 0, and divide n");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t x_rs = x_col_major ? 1 : x_cols, x_cs = x_col_major ? x_cols : 1;
        const std::size_t pairs = m * (n / 2);
        const std::size_t threads = std::min<std::size_t>((pairs + 255) / 256, 65535) * 256;
        // The kernel's indices and positions are 32-bit: the pair count plus
        // a grid's step, x's last element and the last position must fit.
        if (m > u32 || n > u32 || pairs / (n / 2) != m || pairs > u32 - threads || x_cols > u32 ||
            x_off / 4 > u32 || (m - 1) * x_rs + (n - 1) * x_cs > u32 - x_off / 4 ||
            (f != nullptr && f_off / 4 > u32 - head_dim / 2) || pos0 > u32 - (m - 1))
            return fail(4, "mtl5_metal_srope: a size, offset or position exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("srope");
        if (p == nil) return 4;
        const rope_shape shape{static_cast<std::uint32_t>(m),          static_cast<std::uint32_t>(n),
                               static_cast<std::uint32_t>(x_off / 4),  static_cast<std::uint32_t>(x_rs),
                               static_cast<std::uint32_t>(x_cs),       static_cast<std::uint32_t>(f_off / 4),
                               static_cast<std::uint32_t>(head_dim),   static_cast<std::uint32_t>(pos0),
                               static_cast<std::uint32_t>(f != nullptr), static_cast<std::uint32_t>(neox != 0),
                               theta_scale, freq_scale, ext_factor, attn_factor, corr_low, corr_high};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        // Absent f: x is bound in its place and not read.
        [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(f != nullptr ? f : x) offset:0 atIndex:1];
        [enc setBytes:&shape length:sizeof shape atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(threads / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

int mtl5_metal_skv_append(std::size_t m, std::size_t c, int k_col_major, const void* k, std::size_t k_off,
                          int v_col_major, const void* v, std::size_t v_off, void* kc, std::size_t kc_off, void* vc,
                          std::size_t vc_off, std::size_t pos0) {
    @autoreleasepool {
        const char* what = "mtl5_metal_skv_append";
        if (m == 0 || c == 0) return 0;
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t total = m * c, threads = std::min<std::size_t>((total + 255) / 256, 65535) * 256;
        // The kernel's indices are 32-bit: the element count plus a grid's
        // step, each operand's last element and the caches' last row.
        if (m > u32 || c > u32 || total / c != m || total > u32 - threads || k_off / 4 > u32 - total ||
            v_off / 4 > u32 - total || pos0 > u32 / c - m || kc_off / 2 > u32 - (pos0 + m) * c ||
            vc_off / 2 > u32 - (pos0 + m) * c)
            return fail(4, "mtl5_metal_skv_append: a size, offset or position exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("skvappend");
        if (p == nil) return 4;
        const auto u = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
        const kvappend_shape shape{u(m), u(c), u(k_off / 4), u(k_col_major ? 1 : c), u(k_col_major ? m : 1),
                                   u(v_off / 4), u(v_col_major ? 1 : c), u(v_col_major ? m : 1), u(kc_off / 2),
                                   u(vc_off / 2), u(pos0)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(k) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(v) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(kc) offset:0 atIndex:2];
        [enc setBuffer:buffer_of(vc) offset:0 atIndex:3];
        [enc setBytes:&shape length:sizeof shape atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(threads / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

int mtl5_metal_spixel_shuffle(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                              int y_col_major, void* y, std::size_t y_off, std::size_t grid_w, std::size_t s) {
    @autoreleasepool {
        const char* what = "mtl5_metal_spixel_shuffle";
        if (m == 0 || n == 0) return 0;
        if (s == 0 || grid_w == 0 || m % grid_w != 0 || grid_w % s != 0 || (m / grid_w) % s != 0)
            return fail(4, "mtl5_metal_spixel_shuffle: the grid is not made of s x s blocks");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t total = m * n, threads = std::min<std::size_t>((total + 255) / 256, 65535) * 256;
        // The kernel's indices are 32-bit: the element count plus a grid's
        // step, y's columns (n s^2), and each operand's last element.
        if (m > u32 || n > u32 || total / n != m || total > u32 - threads || s > 0xffffu || n > u32 / (s * s) ||
            x_off / 4 > u32 - total || y_off / 4 > u32 - total)
            return fail(4, "mtl5_metal_spixel_shuffle: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("spixelshuffle");
        if (p == nil) return 4;
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const std::size_t ym = m / (s * s), yn = n * s * s;
        const pixelshuffle_shape shape{u(m), u(n), u(x_off / 4), u(x_col_major ? 1 : n), u(x_col_major ? m : 1),
                                       u(y_off / 4), u(y_col_major ? 1 : yn), u(y_col_major ? ym : 1), u(grid_w), u(s),
                                       u(y_col_major ? 1 : 0)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:1];
        [enc setBytes:&shape length:sizeof shape atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(threads / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

int mtl5_metal_sadd_rows(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                         std::size_t t_rows, int t_col_major, const void* t, std::size_t t_off, int y_col_major,
                         void* y, std::size_t y_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sadd_rows";
        if (m == 0 || n == 0) return 0;
        if (t_rows < m) return fail(4, "mtl5_metal_sadd_rows: the table has fewer rows than X");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t total = m * n, threads = std::min<std::size_t>((total + 255) / 256, 65535) * 256;
        // The kernel's indices are 32-bit: the element count plus a grid's
        // step, and each operand's last element.
        if (m > u32 || n > u32 || total / n != m || total > u32 - threads || t_rows > u32 / n ||
            x_off / 4 > u32 - total || y_off / 4 > u32 - total || t_off / 4 > u32 - t_rows * n)
            return fail(4, "mtl5_metal_sadd_rows: a size or offset exceeds 32 bits");
        // y the same elements as x, or as t: the in-place kernel, with the
        // other operand in t's place.
        const bool y_is_x = x == y && x_off == y_off && x_col_major == y_col_major;
        const bool y_is_t = t == y && t_off == y_off && t_col_major == y_col_major && (t_col_major == 0 || t_rows == m);
        if (y_is_x && y_is_t) return fail(4, "mtl5_metal_sadd_rows: y is both x and t");
        id<MTLComputePipelineState> p = pipeline(y_is_x || y_is_t ? "saddrows_inplace" : "saddrows");
        if (p == nil) return 4;
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const void*       o      = y_is_t ? x : t;   // the operand read through buffer 1 in place
        const std::size_t o_off  = y_is_t ? x_off : t_off;
        const std::size_t o_rs   = y_is_t ? (x_col_major ? 1 : n) : (t_col_major ? 1 : n);
        const std::size_t o_cs   = y_is_t ? (x_col_major ? m : 1) : (t_col_major ? t_rows : 1);
        const addrows_shape shape{u(m),
                                  u(n),
                                  u(x_off / 4),
                                  u(x_col_major ? 1 : n),
                                  u(x_col_major ? m : 1),
                                  u(o_off / 4),
                                  u(o_rs),
                                  u(o_cs),
                                  u(y_off / 4),
                                  u(y_col_major ? 1 : n),
                                  u(y_col_major ? m : 1),
                                  u(y_col_major ? 1 : 0)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        if (!y_is_x && !y_is_t) [enc setBuffer:buffer_of(x) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(o) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(threads / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

int mtl5_metal_sblock_add_rows(int scheme, std::size_t m, std::size_t cols, std::size_t row_bytes, const void* w,
                               std::size_t w_off, int x_col_major, const void* x, std::size_t x_off,
                               int y_col_major, void* y, std::size_t y_off) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sblock_add_rows";
        if (scheme < 0 || scheme > 8) return fail(4, "mtl5_metal_sblock_add_rows: no kernel decodes the scheme");
        if (m == 0 || cols == 0) return 0;
        constexpr std::size_t u32 = 0xffffffffu;
        // The kernel's indices are 32-bit: W's bytes from w_off on over the m
        // rows read, and X's and Y's elements from their offsets on.
        const std::size_t bytes = m * row_bytes, total = m * cols;
        if (bytes / m != row_bytes || total / m != cols || m > u32 || cols > u32 - 64 || w_off > u32 ||
            bytes > u32 - w_off || total > u32 || x_off / 4 > u32 - total || y_off / 4 > u32 - total)
            return fail(4, "mtl5_metal_sblock_add_rows: a size or offset exceeds 32 bits");
        const bool in_place = x == y && x_off == y_off && x_col_major == y_col_major;
        id<MTLComputePipelineState> p = pipeline(in_place ? "sblockaddrows_inplace" : "sblockaddrows");
        if (p == nil) return 4;
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const blockaddrows_shape shape{u(scheme),
                                       u(m),
                                       u(cols),
                                       u(row_bytes),
                                       u(w_off),
                                       u(x_off / 4),
                                       u(x_col_major ? 1 : cols),
                                       u(x_col_major ? m : 1),
                                       u(y_off / 4),
                                       u(y_col_major ? 1 : cols),
                                       u(y_col_major ? m : 1)};
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(w) offset:0 atIndex:0];
        if (!in_place) [enc setBuffer:buffer_of(x) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(y) offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof shape atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

int mtl5_metal_sattention(std::size_t m, std::size_t n_heads, std::size_t n_kv, std::size_t hd, std::size_t pos0,
                          std::size_t max_ctx, int q_col_major, const void* q, std::size_t q_off, const void* kc,
                          std::size_t kc_off, const void* vc, std::size_t vc_off, int o_col_major, void* o,
                          std::size_t o_off, float scale) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sattention";
        if (m == 0 || n_heads == 0) return 0;
        if (hd == 0 || hd > 256 || n_kv == 0 || n_heads % n_kv != 0)
            return fail(4, "mtl5_metal_sattention: head_dim must be 1 .. 256, and n_kv divide n_heads");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t qc = n_heads * hd, row = n_kv * hd, work = m * n_heads;
        // 32-bit indices: Q's and O's last elements, the caches' last row, the
        // (row, head) count plus a grid's step, and the positions plus the
        // kernel's step of 128, so no loop over them wraps.
        if (m > u32 || qc / hd != n_heads || qc > u32 / m || row / hd != n_kv || max_ctx > u32 / row ||
            q_off / 4 > u32 - m * qc || o_off / 4 > u32 - m * qc || kc_off / 2 > u32 - max_ctx * row ||
            vc_off / 2 > u32 - max_ctx * row || work > u32 - 65535 || m > u32 - 128 || pos0 > u32 - 128 - m)
            return fail(4, "mtl5_metal_sattention: a size, offset or position exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sattention");
        if (p == nil) return 4;
        const auto u = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
        const attention_shape shape{u(m), u(n_heads), u(n_kv), u(hd), u(pos0),
                                    u(q_off / 4), u(q_col_major ? 1 : qc), u(q_col_major ? m : 1),
                                    u(o_off / 4), u(o_col_major ? 1 : qc), u(o_col_major ? m : 1),
                                    u(kc_off / 2), u(vc_off / 2), scale};
        const std::size_t groups = std::min<std::size_t>(work, 65535);
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(q) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(kc) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(vc) offset:0 atIndex:2];
        [enc setBuffer:buffer_of(o) offset:0 atIndex:3];
        [enc setBytes:&shape length:sizeof shape atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

/// Bidirectional attention of q's m rows over every row of k and v (n rows
/// of n_kv * hd floats), inside sself_attention (#1148): query head h on KV
/// head h / (n_heads / n_kv). Offsets are in bytes; o overlaps no operand.
int mtl5_metal_sself_attention(std::size_t m, std::size_t n, std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                               int q_col_major, const void* q, std::size_t q_off, int k_col_major, const void* k,
                               std::size_t k_off, int v_col_major, const void* v, std::size_t v_off,
                               int o_col_major, void* o, std::size_t o_off, float scale) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sself_attention";
        if (m == 0 || n_heads == 0) return 0;
        if (hd == 0 || hd > 256 || n_kv == 0 || n_heads % n_kv != 0 || n == 0)
            return fail(4, "mtl5_metal_sself_attention: head_dim must be 1 .. 256, n_kv divide n_heads, and n be "
                           "at least 1");
        constexpr std::size_t u32 = 0xffffffffu;
        const std::size_t qc = n_heads * hd, kc = n_kv * hd, work = m * n_heads;
        // 32-bit indices: each operand's last element, the (row, head) count
        // plus a grid's step, and the positions plus the kernel's step of 128,
        // so no loop over them wraps.
        if (m > u32 || n > u32 - 128 || qc / hd != n_heads || qc > u32 / m || kc / hd != n_kv || kc > u32 / n ||
            work / m != n_heads || q_off / 4 > u32 - m * qc || o_off / 4 > u32 - m * qc || k_off / 4 > u32 - n * kc ||
            v_off / 4 > u32 - n * kc || work > u32 - 65535)
            return fail(4, "mtl5_metal_sself_attention: a size or offset exceeds 32 bits");
        id<MTLComputePipelineState> p = pipeline("sself_attention");
        if (p == nil) return 4;
        const auto u = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
        const attention_rows_shape shape{u(m), u(n_heads), u(n_kv), u(hd), 0u, u(n),
                                         u(q_off / 4), u(q_col_major ? 1 : qc), u(q_col_major ? m : 1),
                                         u(k_off / 4), u(k_col_major ? 1 : kc), u(k_col_major ? n : 1),
                                         u(v_off / 4), u(v_col_major ? 1 : kc), u(v_col_major ? n : 1),
                                         u(o_off / 4), u(o_col_major ? 1 : qc), u(o_col_major ? m : 1), scale};
        const std::size_t groups = std::min<std::size_t>(work, 65535);
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, what);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return fail(5, what);
        [enc setComputePipelineState:p];
        [enc setBuffer:buffer_of(q) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(k) offset:0 atIndex:1];
        [enc setBuffer:buffer_of(v) offset:0 atIndex:2];
        [enc setBuffer:buffer_of(o) offset:0 atIndex:3];
        [enc setBytes:&shape length:sizeof shape atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return run(cb, what);
    }
}

// ---- Factorizations and solves (#1021 part 2) --------------------------
//
// MPS reads row-major storage. A column-major matrix is its stored transpose:
//   - LU of A^T is not a row-pivoted LU of A, so a column-major A is
//     transposed into row-major scratch, factored there, and transposed back;
//     a solve transposes the factor the same way.
//   - Cholesky needs no transpose: A is symmetric, and the upper factor U of
//     the stored transpose (A^T = U^T U) is U = L^T, which lies in the stored
//     transpose's upper triangle exactly where L lies in A.
// Each factorization is out of place, a into f, which must not overlap, and
// copies the factor's diagonal to `diag` (n floats) for the caller to test.

/// LU with partial pivoting, P*A = L*U. pivots receives n entries: row i was
/// interchanged with row pivots[i]. status receives MPS's status, 0 on success.
int mtl5_metal_sgetrf(int col_major, std::size_t n, const void* a, std::size_t a_off,
                      void* f, std::size_t f_off, std::uint32_t* pivots, float* diag, int* status) {
    @autoreleasepool {
        const char* what = "mtl5_metal_sgetrf";
        // Its pivots, diagonal and status are read on the host: inside a
        // stream's scope, wait for the stream and run as without one.
        const host_section h(what);
        if (h.rc != 0) return h.rc;
        id<MTLBuffer> piv = new_buffer(n * sizeof(std::uint32_t), true);
        id<MTLBuffer> st  = new_buffer(sizeof(MPSMatrixDecompositionStatus), true);
        id<MTLBuffer> dg  = new_buffer(n * sizeof(float), true);
        id<MTLBuffer> scratch = col_major ? new_buffer(n * n * sizeof(float), false) : nil;
        if (piv == nil || st == nil || dg == nil || (col_major && scratch == nil))
            return fail(2, "mtl5_metal_sgetrf: could not allocate the pivots, status or scratch");
        MPSMatrix* src = matrix(a, a_off, n, n);
        MPSMatrix* dst = matrix(f, f_off, n, n);
        MPSMatrix* work = col_major ? matrix(scratch, 0, n, n) : dst;
        MPSMatrix* pm = matrix(piv, 0, 1, n, MPSDataTypeUInt32);
        MPSMatrixDecompositionLU* lu = [[MPSMatrixDecompositionLU alloc] initWithDevice:ctx().device rows:n columns:n];
        if (src == nil || dst == nil || work == nil || pm == nil || lu == nil)
            return fail(4, "mtl5_metal_sgetrf: MPS could not create the decomposition or its matrices");
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgetrf: no command buffer");
        if (col_major) {
            if (!encode_transpose(cb, src, work, n)) return fail(4, "mtl5_metal_sgetrf: no transposing copy");
            [lu encodeToCommandBuffer:cb sourceMatrix:work resultMatrix:work pivotIndices:pm status:st];
            if (!encode_transpose(cb, work, dst, n)) return fail(4, "mtl5_metal_sgetrf: no transposing copy");
        } else {
            [lu encodeToCommandBuffer:cb sourceMatrix:src resultMatrix:dst pivotIndices:pm status:st];
        }
        if (!encode_diagonal(cb, buffer_of(f), f_off, n, dg)) return fail(5, "mtl5_metal_sgetrf: no blit encoder");
        const int rc = run(cb, what);
        if (rc != 0) return rc;
        std::memcpy(pivots, piv.contents, n * sizeof(std::uint32_t));
        std::memcpy(diag, dg.contents, n * sizeof(float));
        *status = static_cast<int>(*static_cast<const MPSMatrixDecompositionStatus*>(st.contents));
        return 0;
    }
}

/// x = A^-1 b from the factor f and pivots of mtl5_metal_sgetrf. x and b are
/// n floats and must not overlap each other or f.
int mtl5_metal_sgetrs(int col_major, std::size_t n, const void* f, std::size_t f_off,
                      const std::uint32_t* pivots, const void* b, std::size_t b_off,
                      void* x, std::size_t x_off) {
    @autoreleasepool {
        id<MTLBuffer> piv = new_buffer(n * sizeof(std::uint32_t), true);
        id<MTLBuffer> scratch = col_major ? new_buffer(n * n * sizeof(float), false) : nil;
        if (piv == nil || (col_major && scratch == nil))
            return fail(2, "mtl5_metal_sgetrs: could not allocate the pivots or scratch");
        std::memcpy(piv.contents, pivots, n * sizeof(std::uint32_t));
        MPSMatrix* fm  = matrix(f, f_off, n, n);
        MPSMatrix* fac = col_major ? matrix(scratch, 0, n, n) : fm;
        MPSMatrix* pm  = matrix(piv, 0, 1, n, MPSDataTypeUInt32);
        MPSMatrix* rhs = matrix(b, b_off, n, 1);
        MPSMatrix* sol = matrix(x, x_off, n, 1);
        MPSMatrixSolveLU* solve = [[MPSMatrixSolveLU alloc] initWithDevice:ctx().device
                                                                 transpose:NO
                                                                     order:n
                                                    numberOfRightHandSides:1];
        if (fm == nil || fac == nil || pm == nil || rhs == nil || sol == nil || solve == nil)
            return fail(4, "mtl5_metal_sgetrs: MPS could not create the solve or its matrices");
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_sgetrs: no command buffer");
        if (col_major && !encode_transpose(cb, fm, fac, n)) return fail(4, "mtl5_metal_sgetrs: no transposing copy");
        [solve encodeToCommandBuffer:cb sourceMatrix:fac rightHandSideMatrix:rhs pivotIndices:pm solutionMatrix:sol];
        return run(cb, "mtl5_metal_sgetrs");
    }
}

/// Cholesky, A = L*L^T, with L where the lower triangle of A is (see above).
/// status receives MPS's status, 0 on success.
///
/// Blocked and right-looking (#1036). MPSMatrixDecompositionCholesky on the
/// whole matrix ran at 5.9 GFLOP/s at n = 2048 on an Apple M2, while MPS's
/// matrix multiply ran at 2700. So MPS factors only the nb x nb diagonal
/// blocks; MPSMatrixSolveTriangular forms the panel below (or, column-major,
/// beside) each one, and MPSMatrixMultiplication updates the trailing matrix,
/// where nearly all the flops are. All of it is one command buffer. The update
/// computes the whole trailing block, not only its lower triangle: the extra
/// flops run on the fast multiply, and splitting it into panels measured no
/// faster. It overwrites the other triangle, which the host Cholesky leaves as
/// it was, so when a and f differ that triangle is copied back from a at the
/// end, one blit per row in the same command buffer (#1104): every backend
/// leaves it untouched. In place (a == f) it is not restored.
///
/// Row-major storage is factored as A = L*L^T. Column-major storage, read
/// row-major, is A^T, which is factored as U^T*U: U lies where L does in A.
int mtl5_metal_spotrf(int col_major, std::size_t n, const void* a, std::size_t a_off,
                      void* f, std::size_t f_off, float* diag, int* status) {
    @autoreleasepool {
        const char* what = "mtl5_metal_spotrf";
        // Its pivots, diagonal and status are read on the host: inside a
        // stream's scope, wait for the stream and run as without one.
        const host_section h(what);
        if (h.rc != 0) return h.rc;
        // Measured on the M2: 64 is fastest up to n = 2048, 128 from 4096 on.
        const std::size_t nb = n >= 4096 ? 128 : 64;
        const std::size_t blocks = (n + nb - 1) / nb;
        const bool lower = col_major == 0;
        // One status buffer per diagonal block: MPS writes each at offset 0.
        std::vector<id<MTLBuffer>> st(blocks);
        for (auto& b : st)
            if ((b = new_buffer(sizeof(MPSMatrixDecompositionStatus), true)) == nil)
                return fail(2, "mtl5_metal_spotrf: could not allocate the status");
        id<MTLBuffer> dg = new_buffer(n * sizeof(float), true);
        // The panel's solve is written to scratch, then copied into place: MPS
        // does not document that the solution may overwrite the right-hand side.
        id<MTLBuffer> work = n > nb ? new_buffer(nb * (n - nb) * sizeof(float), false) : nil;
        if (dg == nil || (n > nb && work == nil))
            return fail(2, "mtl5_metal_spotrf: could not allocate the status or scratch");
        id<MTLBuffer> fb = buffer_of(f);
        id<MTLDevice> dev = ctx().device;
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_spotrf: no command buffer");

        // The rows x cols block at (r, c) of the n x n factor, and a rows x cols
        // matrix at the start of the scratch.
        auto at = [&](std::size_t r, std::size_t c, std::size_t rows, std::size_t cols) {
            return strided(fb, f_off + (r * n + c) * sizeof(float), rows, cols, n);
        };
        auto scratch = [&](std::size_t rows, std::size_t cols) { return strided(work, 0, rows, cols, cols); };
        auto copy = [&](MPSMatrix* from, MPSMatrix* to, std::size_t rows, std::size_t cols) {
            MPSMatrixCopy* c = [[MPSMatrixCopy alloc] initWithDevice:dev copyRows:rows copyColumns:cols
                                                sourcesAreTransposed:NO destinationsAreTransposed:NO];
            MPSMatrixCopyDescriptor* d = [MPSMatrixCopyDescriptor descriptorWithSourceMatrix:from destinationMatrix:to
                                                                                      offsets:(MPSMatrixCopyOffsets){0, 0, 0, 0}];
            if (c == nil || d == nil || from == nil || to == nil) return false;
            [c encodeToCommandBuffer:cb copyDescriptor:d];
            return true;
        };

        if ((a != f || a_off != f_off) && !copy(matrix(a, a_off, n, n), matrix(f, f_off, n, n), n, n))
            return fail(4, "mtl5_metal_spotrf: MPS could not copy the input");
        for (std::size_t k = 0, blk = 0; k < n; k += nb, ++blk) {
            const std::size_t b = std::min(nb, n - k), m = n - k - b;
            MPSMatrix* a11 = at(k, k, b, b);
            MPSMatrixDecompositionCholesky* chol =
                [[MPSMatrixDecompositionCholesky alloc] initWithDevice:dev lower:lower order:b];
            if (a11 == nil || chol == nil) return fail(4, "mtl5_metal_spotrf: MPS could not create the decomposition");
            [chol encodeToCommandBuffer:cb sourceMatrix:a11 resultMatrix:a11 status:st[blk]];
            if (m == 0) break;
            // lower: L21 = A21 * L11^-T, then A22 -= L21 * L21^T.
            // upper: U12 = U11^-T * A12, then A22 -= U12^T * U12.
            MPSMatrix* panel = lower ? at(k + b, k, m, b) : at(k, k + b, b, m);
            MPSMatrix* tmp = lower ? scratch(m, b) : scratch(b, m);
            MPSMatrixSolveTriangular* trsm = [[MPSMatrixSolveTriangular alloc] initWithDevice:dev
                                                                                        right:lower
                                                                                        upper:!lower
                                                                                    transpose:YES
                                                                                         unit:NO
                                                                                        order:b
                                                                       numberOfRightHandSides:m
                                                                                        alpha:1.0];
            MPSMatrixMultiplication* update = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                                transposeLeft:!lower
                                                                               transposeRight:lower
                                                                                   resultRows:m
                                                                                resultColumns:m
                                                                              interiorColumns:b
                                                                                        alpha:-1.0
                                                                                         beta:1.0];
            MPSMatrix* a22 = at(k + b, k + b, m, m);
            if (panel == nil || tmp == nil || trsm == nil || update == nil || a22 == nil)
                return fail(4, "mtl5_metal_spotrf: MPS could not create the panel solve or the update");
            [trsm encodeToCommandBuffer:cb sourceMatrix:a11 rightHandSideMatrix:panel solutionMatrix:tmp];
            if (!copy(tmp, panel, lower ? m : b, lower ? b : m))
                return fail(4, "mtl5_metal_spotrf: MPS could not copy the panel");
            [update encodeToCommandBuffer:cb leftMatrix:panel rightMatrix:panel resultMatrix:a22];
        }
        if ((a != f || a_off != f_off) && !encode_other_triangle(cb, buffer_of(a), a_off, fb, f_off, n, lower))
            return fail(5, "mtl5_metal_spotrf: no blit encoder");
        if (!encode_diagonal(cb, fb, f_off, n, dg)) return fail(5, "mtl5_metal_spotrf: no blit encoder");
        const int rc = run(cb, what);
        if (rc != 0) return rc;
        std::memcpy(diag, dg.contents, n * sizeof(float));
        // A failed block makes every later one meaningless: report the first.
        *status = 0;
        for (std::size_t i = 0; i < blocks && *status == 0; ++i)
            *status = static_cast<int>(*static_cast<const MPSMatrixDecompositionStatus*>(st[i].contents));
        return 0;
    }
}

/// x = A^-1 b from the factor of mtl5_metal_spotrf. x and b are n floats and
/// must not overlap each other or f.
int mtl5_metal_spotrs(int col_major, std::size_t n, const void* f, std::size_t f_off,
                      const void* b, std::size_t b_off, void* x, std::size_t x_off) {
    @autoreleasepool {
        MPSMatrix* fac = matrix(f, f_off, n, n);
        MPSMatrix* rhs = matrix(b, b_off, n, 1);
        MPSMatrix* sol = matrix(x, x_off, n, 1);
        MPSMatrixSolveCholesky* solve = [[MPSMatrixSolveCholesky alloc] initWithDevice:ctx().device
                                                                                 upper:(col_major != 0)
                                                                                 order:n
                                                                numberOfRightHandSides:1];
        if (fac == nil || rhs == nil || sol == nil || solve == nil)
            return fail(4, "mtl5_metal_spotrs: MPS could not create the solve or its matrices");
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_spotrs: no command buffer");
        [solve encodeToCommandBuffer:cb sourceMatrix:fac rightHandSideMatrix:rhs solutionMatrix:sol];
        return run(cb, "mtl5_metal_spotrs");
    }
}

} // extern "C\"
