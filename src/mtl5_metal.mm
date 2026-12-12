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

#include <algorithm>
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
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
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
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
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
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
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
        id<MTLCommandBuffer> cb = [ctx().queue commandBuffer];
        if (cb == nil) return fail(5, "mtl5_metal_spotrs: no command buffer");
        [solve encodeToCommandBuffer:cb sourceMatrix:fac rightHandSideMatrix:rhs solutionMatrix:sol];
        return run(cb, "mtl5_metal_spotrs");
    }
}

} // extern "C\"
