#pragma once
// MTL5 -- runtime::vulkan, the Vulkan runtime tag (#1022)
//
// The tag and its memory operations, apart from the operations in
// vulkan.hpp: runtime.hpp includes this header in a build that links
// MTL5::vulkan (MTL5_HAS_VULKAN), so that runtime::preferred, and with it
// memory_space::device<>, names Vulkan there. It depends on nothing else in
// MTL5. See vulkan.hpp for the backend as a whole.
#if defined(MTL5_HAS_VULKAN)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <mtl/device/stream_fwd.hpp>
#include <mtl/memory/zero_fill.hpp>

extern "C" {
const char* mtl5_vulkan_last_error();
int         mtl5_vulkan_last_error_code();
int         mtl5_vulkan_inject_fault(int site);
int         mtl5_vulkan_inject_fault_after(int site, int skips);
std::size_t mtl5_vulkan_submissions();
double      mtl5_vulkan_set_dispatch_budget(double flops);
std::size_t mtl5_vulkan_sgemm_submissions();
std::size_t mtl5_vulkan_sgemm_split_runs();
std::size_t mtl5_vulkan_sgemm_split_last_slices();
std::size_t mtl5_vulkan_set_split_k(std::size_t workgroups);
std::size_t mtl5_vulkan_set_split_min_steps(std::size_t steps);
std::size_t mtl5_vulkan_set_fence_poll(std::size_t microseconds);
std::size_t mtl5_vulkan_sgemm_staged_submissions();
std::size_t mtl5_vulkan_sgemv_submissions();
std::size_t mtl5_vulkan_sgemmfew_submissions();
std::size_t mtl5_vulkan_transposed_submissions();
std::size_t mtl5_vulkan_sblockgemv_submissions();
std::size_t mtl5_vulkan_row_split_runs();
std::size_t mtl5_vulkan_set_row_block(std::size_t block);
std::size_t mtl5_vulkan_set_few_columns(std::size_t bound);
std::size_t mtl5_vulkan_set_few_min_inner(std::size_t k);
int         mtl5_vulkan_profile(int on);
int         mtl5_vulkan_profile_supported();
void        mtl5_vulkan_profile_read(double* gpu_ms, std::size_t* dispatches, double* host_ms);
const char* mtl5_vulkan_init_error();
int         mtl5_vulkan_available();
const char* mtl5_vulkan_device_name();
std::size_t mtl5_vulkan_max_buffer_bytes();
std::size_t mtl5_vulkan_max_workgroup_count(int dim);
void*       mtl5_vulkan_alloc(std::size_t bytes, int shared);
void        mtl5_vulkan_free(void* buf);
int         mtl5_vulkan_set_device_mapping(int on);
void*       mtl5_vulkan_contents(const void* buf);
int         mtl5_vulkan_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes);
int         mtl5_vulkan_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes);
int         mtl5_vulkan_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off,
                                    std::size_t bytes);
int         mtl5_vulkan_fill_zero(void* buf, std::size_t off, std::size_t bytes);
int         mtl5_vulkan_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                              const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                              const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                              void* c, std::size_t c_off);
int         mtl5_vulkan_srow_reduce(int op, std::size_t m, std::size_t n, int col_major,
                                    const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                                    void* r, std::size_t r_off);
int         mtl5_vulkan_srow_softmax(std::size_t m, std::size_t n, int masked, std::size_t offset,
                                     int x_col_major, const void* x, std::size_t x_off, std::size_t x_rows,
                                     std::size_t x_cols, int y_col_major, void* y, std::size_t y_off,
                                     std::size_t y_rows, std::size_t y_cols);
int         mtl5_vulkan_srow_norm(int layer, std::size_t m, std::size_t n, float eps, int x_col_major,
                                  const void* x, std::size_t x_off, std::size_t x_rows, std::size_t x_cols,
                                  const void* g, std::size_t g_off, const void* b, std::size_t b_off,
                                  int y_col_major, void* y, std::size_t y_off, std::size_t y_rows,
                                  std::size_t y_cols);
/// A matrix for mtl5_vulkan_sgemm_many (#1119), as the product uses it:
/// element (i, j) at the byte offset plus 4 * (i * rs + j * cs) in a buffer.
struct mtl5_vulkan_block {
    const void* object;
    std::size_t offset, rs, cs;
};
int         mtl5_vulkan_sgemm_many(std::size_t count, std::size_t m, std::size_t n, std::size_t k, float alpha,
                                   float beta, const mtl5_vulkan_block* a, const mtl5_vulkan_block* b,
                                   const mtl5_vulkan_block* c);
int         mtl5_vulkan_sblock_gemv(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes,
                                    const void* w, std::size_t w_off, const void* x, std::size_t x_off, void* y,
                                    std::size_t y_off);
int         mtl5_vulkan_skv_append(std::size_t m, std::size_t c, int k_col_major, const void* k,
                                   std::size_t k_off, int v_col_major, const void* v, std::size_t v_off, void* kc,
                                   std::size_t kc_off, void* vc, std::size_t vc_off, std::size_t pos0);
// y = the s x s patch merge of the grid of patch rows x (mtl::pixel_shuffle,
// #1148): x is m x n with m = grid_w grid_h, y m / s^2 x s^2 n. Offsets are in
// bytes; y must not overlap x.
int         mtl5_vulkan_spixel_shuffle(std::size_t m, std::size_t n, int x_col_major, const void* x,
                                       std::size_t x_off, int y_col_major, void* y, std::size_t y_off,
                                       std::size_t grid_w, std::size_t s);
// y(i, j) = x(i, j) + t(i, j) for the m x n x and y (mtl::add_rows, #1148):
// t has t_rows >= m rows. Offsets are in bytes; y may be x or t, but not
// both, and must not overlap them otherwise.
int         mtl5_vulkan_sadd_rows(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                                  std::size_t t_rows, int t_col_major, const void* t, std::size_t t_off,
                                  int y_col_major, void* y, std::size_t y_off);
// y(i, :) = x(i, :) + row i of block-quantized w, decoded (mtl::add_rows,
// #1148). Offsets are in bytes; W's is a multiple of 4. y may be x, and must
// not overlap it otherwise.
int         mtl5_vulkan_sblock_add_rows(int scheme, std::size_t m, std::size_t cols, std::size_t row_bytes,
                                        const void* w, std::size_t w_off, int x_col_major, const void* x,
                                        std::size_t x_off, int y_col_major, void* y, std::size_t y_off);
int         mtl5_vulkan_sattention(std::size_t m, std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                   std::size_t pos0, std::size_t max_ctx, int q_col_major, const void* q,
                                   std::size_t q_off, const void* kc, std::size_t kc_off, const void* vc,
                                   std::size_t vc_off, int o_col_major, void* o, std::size_t o_off, float scale);
// Bidirectional attention of q's m rows over every row of k and v (n rows of
// n_kv * hd floats, #1148). Offsets are in bytes; o must overlap no operand.
int         mtl5_vulkan_sself_attention(std::size_t m, std::size_t n, std::size_t n_heads, std::size_t n_kv,
                                        std::size_t hd, int q_col_major, const void* q, std::size_t q_off,
                                        int k_col_major, const void* k, std::size_t k_off, int v_col_major,
                                        const void* v, std::size_t v_off, int o_col_major, void* o,
                                        std::size_t o_off, float scale);
int         mtl5_vulkan_srope(std::size_t m, std::size_t n, int x_col_major, void* x, std::size_t x_off,
                              std::size_t x_cols, const void* f, std::size_t f_off, std::size_t head_dim,
                              std::size_t pos0, float theta_scale, int neox, float freq_scale, float ext_factor,
                              float attn_factor, float corr_low, float corr_high);
int         mtl5_vulkan_sblock_gather(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes,
                                      const void* w, std::size_t w_off, const std::uint32_t* tokens,
                                      std::size_t count, int y_col_major, void* y, std::size_t y_off);
int         mtl5_vulkan_sblock_gemm(int scheme, std::size_t m, std::size_t n, std::size_t k, std::size_t row_bytes,
                                    const void* w, std::size_t w_off, int x_col_major, const void* x,
                                    std::size_t x_off, int y_col_major, void* y, std::size_t y_off);
int         mtl5_vulkan_sepilogue(std::size_t m, std::size_t n, int act, int c_col_major, void* c,
                                  std::size_t c_off, std::size_t c_rows, std::size_t c_cols, const void* b,
                                  std::size_t b_off, int r_col_major, const void* r, std::size_t r_off,
                                  std::size_t r_rows, std::size_t r_cols, int r_mul, int has_t,
                                  std::size_t t_pos0, std::size_t t_len, float t_scale);
int         mtl5_vulkan_sgemv(int trans_a, std::size_t m, std::size_t n,
                              const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                              const void* x, std::size_t x_off, void* y, std::size_t y_off);
std::size_t mtl5_vulkan_set_factor_block(std::size_t nb);
int         mtl5_vulkan_sgetrf(int col_major, std::size_t n, void* a, std::size_t a_off, std::uint32_t* piv,
                               float* diag, int* status);
int         mtl5_vulkan_spotrf(int col_major, std::size_t n, void* a, std::size_t a_off, const void* upper,
                               std::size_t upper_off, float* diag, int* status);
// Streams (#1136). Inside enter/leave, the calling thread's calls record
// their dispatches and copies into the stream; leave submits them without
// waiting, and stream_wait waits for them. A copy to the host and a
// factorization wait for the stream first. stream_commands counts the
// commands recorded on a stream, off_stream_submissions the submissions made
// outside any; stream_hold submits work that waits until stream_release is
// called on what it returns, for tests (it needs VK_KHR_timeline_semaphore,
// and returns nullptr with code 6 without it).
void*       mtl5_vulkan_stream_create();
void        mtl5_vulkan_stream_destroy(void* stream);
int         mtl5_vulkan_stream_wait(void* stream);
int         mtl5_vulkan_stream_ready(const void* stream);
void*       mtl5_vulkan_stream_enter(void* stream);
void        mtl5_vulkan_stream_leave(void* previous);
void*       mtl5_vulkan_stream_queue(const void* stream);
std::size_t mtl5_vulkan_stream_commands(const void* stream);
std::size_t mtl5_vulkan_stream_pending_frees(const void* stream);
std::size_t mtl5_vulkan_off_stream_submissions();
std::size_t mtl5_vulkan_live_allocations();
void*       mtl5_vulkan_stream_hold(void* stream);
void        mtl5_vulkan_stream_release(void* gate);
}

namespace mtl::runtime {

/// Vulkan compute (#1022). See the top of this header.
struct vulkan {
    static constexpr const char* name = "vulkan";

    /// Only float: MTL5's shaders compute in float, and most of the GPUs this
    /// backend is for (Adreno among them) have no FP64.
    template <typename T> static constexpr bool supports = std::is_same_v<T, float>;

    /// A VkBuffer with its memory (opaque, owned by the allocation that made
    /// it) and a byte offset into it. A value-initialized handle names no
    /// storage.
    template <typename T>
    struct buffer {
        void*       object = nullptr;
        std::size_t offset = 0;   // in bytes
        friend bool operator==(const buffer&, const buffer&) = default;
    };
    template <typename T> using device_handle = buffer<T>;
    template <typename T> using shared_handle = buffer<T>;

    /// Whether Vulkan can run here: an instance, a device with a compute
    /// queue, and MTL5's pipelines on it, not since lost. init_error() says
    /// why not: the initialization error, or the device loss.
    static bool available() { return mtl5_vulkan_available() != 0; }
    static const char* device_name() { return mtl5_vulkan_device_name(); }
    /// The largest operand, in bytes, the shaders can bind
    /// (maxStorageBufferRange): gemm and gemv reject a larger one, and the
    /// factorizations hand it to the host routine. 0 when Vulkan cannot run.
    static std::size_t max_buffer_bytes() { return mtl5_vulkan_max_buffer_bytes(); }
    static const char* init_error() { return mtl5_vulkan_init_error(); }

    template <typename T>
    static buffer<T> offset(buffer<T> h, std::size_t i) { return {h.object, h.offset + i * sizeof(T)}; }

    /// The host address of a shared buffer's element; nullptr for device
    /// memory, which the host does not address. After a device loss Vulkan
    /// no longer guarantees the mapped contents, so host access to shared
    /// memory throws std::runtime_error; pointers taken before the loss must
    /// not be used either.
    template <typename T>
    static T* address(buffer<T> h) {
        auto* base = static_cast<unsigned char*>(mtl5_vulkan_contents(h.object));
        if (base == nullptr && h.object != nullptr && !available())
            throw std::runtime_error(std::string("runtime::vulkan: ") + init_error());
        return base == nullptr ? nullptr : reinterpret_cast<T*>(base + h.offset);
    }

    template <typename T>
    static bool overlaps(buffer<T> a, buffer<T> b, std::size_t bytes) {
        return a.object == b.object && a.offset < b.offset + bytes && b.offset < a.offset + bytes;
    }

    /// Zero-filled: only types whose T{} is zero bytes (zero_fill.hpp).
    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static buffer<T> allocate_device(std::size_t n) { return allocate<T>(n, 0); }
    template <typename T> static void deallocate_device(buffer<T> h, std::size_t) noexcept { mtl5_vulkan_free(h.object); }
    /// The host addresses shared memory through vkMapMemory, whose pointer
    /// Vulkan aligns to minMemoryMapAlignment: at least 64 bytes, so only
    /// types aligned to 64 or less.
    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T> && (alignof(T) <= 64)
    [[nodiscard]] static buffer<T> allocate_shared(std::size_t n) { return allocate<T>(n, 1); }
    template <typename T> static void deallocate_shared(buffer<T> h, std::size_t) noexcept { mtl5_vulkan_free(h.object); }

    /// Host to host: DeviceRuntime requires it; mtl::copy uses memmove there.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memmove(dst, src, bytes); }
    template <typename T>
    static void copy_bytes(buffer<T> dst, const void* src, std::size_t bytes) {
        check(mtl5_vulkan_copy_to_buffer(dst.object, dst.offset, src, bytes));
    }
    template <typename T>
    static void copy_bytes(void* dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_vulkan_copy_from_buffer(dst, src.object, src.offset, bytes));
    }
    template <typename T>
    static void copy_bytes(buffer<T> dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_vulkan_copy_buffer(dst.object, dst.offset, src.object, src.offset, bytes));
    }

    /// Throws for a nonzero code: std::bad_alloc when memory ran out (code 2,
    /// a staging buffer for a copy, say), std::runtime_error with the Vulkan
    /// layer's message for anything else.
    static void check(int rc) {
        if (rc == 0) return;
        if (rc == 2) throw std::bad_alloc();
        throw std::runtime_error(std::string("runtime::vulkan: ") + mtl5_vulkan_last_error());
    }

private:
    template <typename T>
    static buffer<T> allocate(std::size_t n, int shared) {
        if (n == 0) return {};
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        void* b = mtl5_vulkan_alloc(n * sizeof(T), shared);
        if (b == nullptr) {
            // Only memory that ran out is std::bad_alloc (code 2); any other
            // failure, a disabled backend among them, carries Vulkan's message.
            if (mtl5_vulkan_last_error_code() == 2) throw std::bad_alloc();
            throw std::runtime_error(std::string("runtime::vulkan: ") + mtl5_vulkan_last_error());
        }
        return {b, 0};
    }
};

/// The Vulkan backend's profile (#1022): the GPU's time in each dispatch,
/// from timestamps written before and after it, and the host's time in the
/// factorizations' panels and waits. start() clears the totals and turns it
/// on, stop() turns it off, read() takes the totals so far, in milliseconds.
/// Off, the default, nothing is timed. examples/vulkan/vulkan_profile.cpp
/// prints a factorization's profile.
///
/// A dispatch's time runs from when the commands before it are done (a full
/// barrier separates them, so that is when it can start) to when it is done.
/// The time the GPU waits for the host is in no dispatch, so a phase's GPU
/// time against the host's wait for it shows who waits for whom.
struct vulkan_profile {
    /// Where a dispatch ran. `call`: a call of its own (mult, copies).
    /// Otherwise in a factorization (mtl5_vulkan_sgetrf, mtl5_vulkan_spotrf):
    /// `lead`, the first panel's copy to the host; `first`, the first phase of
    /// each panel, which the host waits for; `second`, the rest of its update,
    /// which runs while the host factors the next panel; `tail`, Cholesky's
    /// restoring of the upper triangle.
    enum phase : int { call = 0, lead, first, second, tail, phases };
    /// The shader a dispatch ran: saxpy2d is the factorizations' copies of
    /// panels to and from the host, and of -L21 (and Cholesky's L21^T).
    enum kernel : int { sgemm = 0, sgemm_staged, sgemv, saxpy2d, srowperm, strsm, srowreduce, srowsoftmax, srownorm, sepilogue, sblockgemv, sblockgemm, sblockgather, srope, skvappend, sattention, sgemmfew, spixelshuffle, saddrows, sblockaddrows, sself_attention, kernels };
    /// The host's time in a factorization: its panels (Cholesky's diagonal
    /// blocks); its waits after a first phase, after a panel (for the second
    /// phase), and the others (the first panel's copy, and the end); and the
    /// whole factorization in the backend, without the C++ side's copy of the
    /// input.
    enum host_timer : int { panel = 0, wait_first, wait_second, wait_other, factorization, host_timers };

    double      gpu_ms[phases][kernels]     = {};
    std::size_t dispatches[phases][kernels] = {};
    double      host_ms[host_timers]        = {};

    /// Throws std::runtime_error where the device's compute queue writes no
    /// timestamps, or Vulkan is not available.
    static void start() { vulkan::check(mtl5_vulkan_profile(1)); }
    static void stop() { mtl5_vulkan_profile(0); }
    /// Whether start() can succeed: the device's compute queue writes
    /// timestamps.
    static bool supported() { return mtl5_vulkan_profile_supported() != 0; }
    static vulkan_profile read() {
        // The C function fills flat arrays, copied into the nested ones here.
        constexpr int cells = int(phases) * int(kernels);
        double      gpu[cells]   = {};
        std::size_t count[cells] = {};
        vulkan_profile p;
        mtl5_vulkan_profile_read(gpu, count, p.host_ms);
        for (int ph = 0; ph < phases; ++ph)
            for (int k = 0; k < kernels; ++k) {
                p.gpu_ms[ph][k]     = gpu[ph * int(kernels) + k];
                p.dispatches[ph][k] = count[ph * int(kernels) + k];
            }
        return p;
    }

    /// The GPU's time in a phase, over its kernels.
    double gpu_total(phase ph) const {
        double t = 0;
        for (double k : gpu_ms[ph]) t += k;
        return t;
    }
};

} // namespace mtl::runtime

namespace mtl::device {

/// A Vulkan stream (#1136). The operations given it (mtl/device/stream.hpp)
/// record their dispatches and copies into the stream's command buffers,
/// submit them and return; wait() waits for them. The backend has one queue,
/// which all streams and calls without one share: a stream's work runs in
/// order, after the work submitted before it on any stream, so waiting for a
/// stream can wait for another's. A buffer freed during the stream's calls,
/// such as an operation's temporary, is freed by wait(), since the recorded
/// work may still use it. An upload is staged at the call; a copy to the host
/// and a factorization wait for the stream first, then run at once. A stream
/// is used by one thread at a time. An error in the work throws from wait(),
/// or from a later call that waits for the stream.
template <>
class stream<runtime::vulkan> {
public:
    stream() : s_(mtl5_vulkan_stream_create()) {
        if (s_ == nullptr) runtime::vulkan::check(mtl5_vulkan_last_error_code() != 0 ? mtl5_vulkan_last_error_code() : 1);
    }
    stream(const stream&)            = delete;
    stream& operator=(const stream&) = delete;
    /// Waits for the stream's work and frees what waited for it. An error in
    /// the work is not reported here: call wait() to see it.
    ~stream() { mtl5_vulkan_stream_destroy(s_); }

    /// Waits for every operation enqueued on the stream, then frees the
    /// buffers freed meanwhile. Throws std::runtime_error for work that failed.
    void wait() { runtime::vulkan::check(mtl5_vulkan_stream_wait(s_)); }

    /// Whether wait() would not wait: the work is done, or the device lost.
    [[nodiscard]] bool ready() const noexcept { return mtl5_vulkan_stream_ready(s_) != 0; }

    /// Buffers freed during the stream's calls, which wait() frees.
    [[nodiscard]] std::size_t pending_frees() const noexcept { return mtl5_vulkan_stream_pending_frees(s_); }

    /// The VkQueue, which every stream shares. MTL5 submits to it under a lock
    /// of its own, so submit to it only while no MTL5 call runs.
    [[nodiscard]] void* native_handle() const noexcept { return mtl5_vulkan_stream_queue(s_); }

    /// The commands recorded on the stream, for tests.
    [[nodiscard]] std::size_t commands() const noexcept { return mtl5_vulkan_stream_commands(s_); }

    /// The Vulkan layer's stream, for the mtl5_vulkan_stream_* functions.
    [[nodiscard]] void* state() const noexcept { return s_; }

    /// Makes the stream the calling thread's current one for its lifetime.
    class scope {
    public:
        explicit scope(stream& s) noexcept : previous_(mtl5_vulkan_stream_enter(s.s_)) {}
        ~scope() { mtl5_vulkan_stream_leave(previous_); }
        scope(const scope&)            = delete;
        scope& operator=(const scope&) = delete;

    private:
        void* previous_;
    };

private:
    void* s_;
};

} // namespace mtl::device

#endif // MTL5_HAS_VULKAN
