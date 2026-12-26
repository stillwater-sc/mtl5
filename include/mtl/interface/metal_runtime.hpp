#pragma once
// MTL5 -- runtime::metal, the Metal runtime tag (#1021)
//
// The tag and its memory operations, apart from the operations in
// metal.hpp: runtime.hpp includes this header in a build that links
// MTL5::metal (MTL5_HAS_METAL), so that runtime::preferred, and with it
// memory_space::device<>, names Metal there. It depends on nothing else in
// MTL5. See metal.hpp for the backend as a whole.
#if defined(MTL5_HAS_METAL)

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
const char* mtl5_metal_last_error();
int         mtl5_metal_available();
const char* mtl5_metal_device_name();
void*       mtl5_metal_alloc(std::size_t bytes, int shared);
void        mtl5_metal_free(void* buf);
// Streams (#1136): a command queue of the stream's own. Inside enter/leave,
// the calling thread's calls commit their command buffers to the stream's
// queue without waiting; stream_wait waits for them and returns 3 for one
// that failed. A call that reads or writes a buffer from the host waits for
// the stream first. stream_commits and shared_commits count the command
// buffers committed to a stream and to the shared queue; stream_hold commits
// a command buffer that waits until stream_release is called on what it
// returns. The last three are for tests.
void*       mtl5_metal_stream_create();
void        mtl5_metal_stream_destroy(void* stream);
int         mtl5_metal_stream_wait(void* stream);
int         mtl5_metal_stream_ready(const void* stream);
void*       mtl5_metal_stream_enter(void* stream);
void        mtl5_metal_stream_leave(void* previous);
void*       mtl5_metal_stream_queue(const void* stream);
std::size_t mtl5_metal_stream_commits(const void* stream);
std::size_t mtl5_metal_shared_commits();
void*       mtl5_metal_stream_hold(void* stream);
void        mtl5_metal_stream_release(void* gate);
void*       mtl5_metal_contents(const void* buf);
int         mtl5_metal_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes);
int         mtl5_metal_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes);
int         mtl5_metal_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off,
                                   std::size_t bytes);
int         mtl5_metal_fill_zero(void* buf, std::size_t off, std::size_t bytes);
int         mtl5_metal_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                             const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                             const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                             void* c, std::size_t c_off);
int         mtl5_metal_srow_reduce(int op, std::size_t m, std::size_t n, int col_major,
                                   const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                                   void* r, std::size_t r_off);
int         mtl5_metal_sblock_gemv(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes,
                                   const void* w, std::size_t w_off, const void* x, std::size_t x_off, void* y,
                                   std::size_t y_off);
int         mtl5_metal_sblock_gather(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes,
                                     const void* w, std::size_t w_off, const std::uint32_t* tokens,
                                     std::size_t count, int y_col_major, void* y, std::size_t y_off);
int         mtl5_metal_sblock_gemm(int scheme, std::size_t m, std::size_t n, std::size_t k, std::size_t row_bytes,
                                   const void* w, std::size_t w_off, int x_col_major, const void* x,
                                   std::size_t x_off, int y_col_major, void* y, std::size_t y_off);
int         mtl5_metal_srow_softmax(std::size_t m, std::size_t n, int masked, std::size_t offset,
                                    int x_col_major, const void* x, std::size_t x_off, std::size_t x_cols,
                                    int y_col_major, void* y, std::size_t y_off, std::size_t y_cols);
/// A row-major block of floats for mtl5_metal_sgemm_many (#1119): rows x
/// cols at a byte offset in a buffer, stride floats from row to row.
struct mtl5_metal_block {
    const void* object;
    std::size_t offset, rows, cols, stride;
};
int         mtl5_metal_sgemm_many(std::size_t count, int trans_a, int trans_b, std::size_t m, std::size_t n,
                                  std::size_t k, float alpha, float beta, const mtl5_metal_block* a,
                                  const mtl5_metal_block* b, const mtl5_metal_block* c);
int         mtl5_metal_sepilogue(std::size_t m, std::size_t n, int act, int c_col_major, void* c,
                                 std::size_t c_off, std::size_t c_cols, const void* b, std::size_t b_off,
                                 int r_col_major, const void* r, std::size_t r_off, std::size_t r_cols,
                                 int r_mul, int has_t, std::size_t t_pos0, std::size_t t_len, float t_scale);
int         mtl5_metal_srope(std::size_t m, std::size_t n, int x_col_major, void* x, std::size_t x_off,
                             std::size_t x_cols, const void* f, std::size_t f_off, std::size_t head_dim,
                             std::size_t pos0, float theta_scale, int neox, float freq_scale, float ext_factor,
                             float attn_factor, float corr_low, float corr_high);
int         mtl5_metal_skv_append(std::size_t m, std::size_t c, int k_col_major, const void* k,
                                  std::size_t k_off, int v_col_major, const void* v, std::size_t v_off, void* kc,
                                  std::size_t kc_off, void* vc, std::size_t vc_off, std::size_t pos0);
// y = the s x s patch merge of the grid of patch rows x (mtl::pixel_shuffle,
// #1148): x is m x n with m = grid_w grid_h, y m / s^2 x s^2 n. Offsets are in
// bytes; y must not overlap x.
int         mtl5_metal_spixel_shuffle(std::size_t m, std::size_t n, int x_col_major, const void* x,
                                      std::size_t x_off, int y_col_major, void* y, std::size_t y_off,
                                      std::size_t grid_w, std::size_t s);
// y(i, j) = x(i, j) + t(i, j) for the m x n x and y (mtl::add_rows, #1148):
// t has t_rows >= m rows. Offsets are in bytes; y may be x or t, but not
// both (in place, on one buffer), and must not overlap them otherwise.
int         mtl5_metal_sadd_rows(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                                 std::size_t t_rows, int t_col_major, const void* t, std::size_t t_off,
                                 int y_col_major, void* y, std::size_t y_off);
// y(i, :) = x(i, :) + row i of block-quantized w, decoded (mtl::add_rows,
// #1148): w has rows of row_bytes bytes of encoded blocks of `scheme`
// (device_block_scheme_v), x and y are m x cols. Offsets are in bytes; y may
// be x, and must not overlap it otherwise.
int         mtl5_metal_sblock_add_rows(int scheme, std::size_t m, std::size_t cols, std::size_t row_bytes,
                                       const void* w, std::size_t w_off, int x_col_major, const void* x,
                                       std::size_t x_off, int y_col_major, void* y, std::size_t y_off);
int         mtl5_metal_sattention(std::size_t m, std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                  std::size_t pos0, std::size_t max_ctx, int q_col_major, const void* q,
                                  std::size_t q_off, const void* kc, std::size_t kc_off, const void* vc,
                                  std::size_t vc_off, int o_col_major, void* o, std::size_t o_off, float scale);
// Bidirectional attention of q's m rows over every row of k and v (n rows of
// n_kv * hd floats, #1148). Offsets are in bytes; o must overlap no operand.
int         mtl5_metal_sself_attention(std::size_t m, std::size_t n, std::size_t n_heads, std::size_t n_kv,
                                       std::size_t hd, int q_col_major, const void* q, std::size_t q_off,
                                       int k_col_major, const void* k, std::size_t k_off, int v_col_major,
                                       const void* v, std::size_t v_off, int o_col_major, void* o,
                                       std::size_t o_off, float scale);
// A row longer than the row block (default 8 * 1024) is split across
// threadgroups in the row reductions, softmax and norms (#1174). For tests:
// set_row_block takes a multiple of 64 in [64, 65536] and returns the
// previous block, or 0 for another value; row_split_runs counts the
// operations that ran split.
std::size_t mtl5_metal_set_row_block(std::size_t block);
std::size_t mtl5_metal_row_split_runs();
int         mtl5_metal_srow_norm(int layer, std::size_t m, std::size_t n, float eps,
                                 int x_col_major, const void* x, std::size_t x_off, std::size_t x_cols,
                                 const void* g, std::size_t g_off, const void* b, std::size_t b_off,
                                 int y_col_major, void* y, std::size_t y_off, std::size_t y_cols);
int         mtl5_metal_sgemv(int trans_a, std::size_t m, std::size_t n,
                             const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                             const void* x, std::size_t x_off, void* y, std::size_t y_off);
// Factorizations and solves of an n x n matrix (#1021 part 2). col_major says
// how the matrix is stored; offsets are in bytes. A factorization reads a and
// writes its factor to the separate storage f, and reports the MPS status
// (0 on success) and the factor's diagonal, which the caller tests.
int         mtl5_metal_sgetrf(int col_major, std::size_t n, const void* a, std::size_t a_off,
                              void* f, std::size_t f_off, std::uint32_t* pivots, float* diag, int* status);
int         mtl5_metal_sgetrs(int col_major, std::size_t n, const void* f, std::size_t f_off,
                              const std::uint32_t* pivots, const void* b, std::size_t b_off,
                              void* x, std::size_t x_off);
int         mtl5_metal_spotrf(int col_major, std::size_t n, const void* a, std::size_t a_off,
                              void* f, std::size_t f_off, float* diag, int* status);
int         mtl5_metal_spotrs(int col_major, std::size_t n, const void* f, std::size_t f_off,
                              const void* b, std::size_t b_off, void* x, std::size_t x_off);
}

namespace mtl::runtime {

/// Metal: Apple GPUs (#1021). See the top of this header.
struct metal {
    static constexpr const char* name = "metal";

    /// Only float: Apple GPUs have no FP64.
    template <typename T> static constexpr bool supports = std::is_same_v<T, float>;

    /// An MTLBuffer (opaque, owned by the allocation that made it) and a byte
    /// offset into it. A value-initialized handle names no storage.
    template <typename T>
    struct buffer {
        void*       object = nullptr;
        std::size_t offset = 0;   // in bytes
        friend bool operator==(const buffer&, const buffer&) = default;
    };
    template <typename T> using device_handle = buffer<T>;
    template <typename T> using shared_handle = buffer<T>;

    /// Whether Metal can run here: a device that MPS supports.
    static bool available() { return mtl5_metal_available() != 0; }
    static const char* device_name() { return mtl5_metal_device_name(); }

    template <typename T>
    static buffer<T> offset(buffer<T> h, std::size_t i) { return {h.object, h.offset + i * sizeof(T)}; }

    /// The host address of a shared buffer's element; nullptr for private
    /// storage, which the host cannot address.
    template <typename T>
    static T* address(buffer<T> h) {
        auto* base = static_cast<unsigned char*>(mtl5_metal_contents(h.object));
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
    template <typename T> static void deallocate_device(buffer<T> h, std::size_t) noexcept { mtl5_metal_free(h.object); }
    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static buffer<T> allocate_shared(std::size_t n) { return allocate<T>(n, 1); }
    template <typename T> static void deallocate_shared(buffer<T> h, std::size_t) noexcept { mtl5_metal_free(h.object); }

    /// Host to host: DeviceRuntime requires it; mtl::copy uses memmove there.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memmove(dst, src, bytes); }
    template <typename T>
    static void copy_bytes(buffer<T> dst, const void* src, std::size_t bytes) {
        check(mtl5_metal_copy_to_buffer(dst.object, dst.offset, src, bytes));
    }
    template <typename T>
    static void copy_bytes(void* dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_metal_copy_from_buffer(dst, src.object, src.offset, bytes));
    }
    template <typename T>
    static void copy_bytes(buffer<T> dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_metal_copy_buffer(dst.object, dst.offset, src.object, src.offset, bytes));
    }

    /// Throws std::runtime_error with the Metal layer's message for a nonzero code.
    static void check(int rc) {
        if (rc != 0) throw std::runtime_error(std::string("runtime::metal: ") + mtl5_metal_last_error());
    }

private:
    template <typename T>
    static buffer<T> allocate(std::size_t n, int shared) {
        if (n == 0) return {};
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        void* b = mtl5_metal_alloc(n * sizeof(T), shared);
        if (b == nullptr) throw std::bad_alloc();
        return {b, 0};
    }
};

} // namespace mtl::runtime

namespace mtl::device {

/// A Metal stream (#1136): a command queue of its own, on the system's
/// default device. The operations given it (mtl/device/stream.hpp) commit
/// their command buffers to the queue and return; wait() waits for them.
/// Command buffers on one queue run in the order they were committed, so the
/// operations run in order. A command buffer retains the buffers it uses, so
/// an operation's temporaries are released as it returns, and nothing waits
/// for wait() to be freed. A copy to the host, and a transfer that is not a
/// whole number of four-byte words, wait for the stream first, then run at
/// once. A stream is used by one thread at a time. An error in the work
/// throws from wait(), or from a later call that waits for the stream.
template <>
class stream<runtime::metal> {
public:
    stream() : s_(mtl5_metal_stream_create()) {
        if (s_ == nullptr) runtime::metal::check(1);
    }
    stream(const stream&)            = delete;
    stream& operator=(const stream&) = delete;
    /// Waits for the stream's work. An error in it is not reported here: call
    /// wait() to see it.
    ~stream() { mtl5_metal_stream_destroy(s_); }

    /// Waits for every operation enqueued on the stream. Throws
    /// std::runtime_error with Metal's message for a command buffer that failed.
    void wait() { runtime::metal::check(mtl5_metal_stream_wait(s_)); }

    /// Whether wait() would return at once: the work is done, or has failed.
    [[nodiscard]] bool ready() const noexcept { return mtl5_metal_stream_ready(s_) != 0; }

    /// Frees waiting for wait(): none on Metal, whose command buffers keep
    /// the buffers they use.
    [[nodiscard]] std::size_t pending_frees() const noexcept { return 0; }

    /// The id<MTLCommandQueue>, unretained, for the caller's own command
    /// buffers, ordered with MTL5's.
    [[nodiscard]] void* native_handle() const noexcept { return mtl5_metal_stream_queue(s_); }

    /// The number of command buffers committed to the stream, for tests.
    [[nodiscard]] std::size_t commits() const noexcept { return mtl5_metal_stream_commits(s_); }

    /// The Metal layer's stream, for the mtl5_metal_stream_* functions.
    [[nodiscard]] void* state() const noexcept { return s_; }

    /// Makes the stream the calling thread's current one for its lifetime.
    class scope {
    public:
        explicit scope(stream& s) noexcept : previous_(mtl5_metal_stream_enter(s.s_)) {}
        ~scope() { mtl5_metal_stream_leave(previous_); }
        scope(const scope&)            = delete;
        scope& operator=(const scope&) = delete;

    private:
        void* previous_;
    };

private:
    void* s_;
};

} // namespace mtl::device

#endif // MTL5_HAS_METAL
