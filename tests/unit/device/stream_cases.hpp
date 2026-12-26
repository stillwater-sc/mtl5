#pragma once
// Device operations on a stream (#1136): one set of cases for every backend
// with device::stream<rt>. The including test file defines, before it
// includes this header:
//   - includes <mtl/mtl.hpp> and its backend;
//   - namespace stream_backend { using rt = runtime::<backend>; void require_device(); }
//   - STREAM_TAG, the Catch2 tag of its backend, such as "[cuda]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// Each operation runs twice on copies of the same operands: as it was, which
// waits, and on a stream, waited for once at the end. MTL5's own kernels run
// the same way on either, so their results agree exactly. The vendor
// library's gemm may pick another kernel on another stream, so results that
// pass through it are compared to 1e-5 of their size.
//
// Nothing here depends on how long work takes. That a call returns before
// its work is done is seen behind a gate: a host function on the stream that
// holds it until the test opens it, or a watchdog does after 10 s. A call
// that waited would return only after the watchdog. That work goes on the
// stream, and not on the default stream, is seen by capturing the stream into
// a graph, where the backend has graphs: the capture holds the work, and a
// launch on the default stream meanwhile fails it. Metal counts the command
// buffers committed to the stream and to the shared queue instead.
//
// The including file also defines, in stream_backend, for a stream s:
// enqueue_gate(s, std::atomic<bool>& open), work that holds the stream until
// open; captured_nodes(s, enqueue), the number of nodes, or command buffers,
// enqueue() puts on the stream, which throws when it puts work elsewhere; and
// isolated_frees(s), whether freeing the stream's temporaries never waits for
// another stream's work; and host_path_space, a memory space whose operand
// keeps a product on the host (pinned memory where the backend allocates it);
// and uploads_enqueue, whether a copy from pageable host memory is enqueued
// without waiting for the stream's earlier work.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <chrono>
#include <random>
#include <thread>
#include <vector>

namespace stream_cases {

using namespace mtl;
using stream_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;
using pin  = stream_backend::host_path_space;   // an operand there takes the host path
using strm = device::stream<rt>;

template <typename Space>
using fmat = mat::dense2D<float, mat::parameters<tag::row_major, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, Space>>;
template <typename Space>
using fvec = vec::dense_vector<float, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                      std::size_t, Space>>;
using hmat = fmat<memory_space::host>;
using hvec = fvec<memory_space::host>;

// Entries in [lo, hi].
inline hmat filled(std::size_t m, std::size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    hmat A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = d(gen);
    return A;
}
inline hvec filled_vec(std::size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    hvec x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = d(gen);
    return x;
}

// Whether got equals want, to rel of each element's size (0: exactly).
inline void check_same(const hmat& got, const hmat& want, double rel) {
    bool        same = got.num_rows() == want.num_rows() && got.num_cols() == want.num_cols();
    std::size_t bi = 0, bj = 0;
    for (std::size_t i = 0; i < std::size_t(want.num_rows()) && same; ++i)
        for (std::size_t j = 0; j < std::size_t(want.num_cols()) && same; ++j) {
            const double g = got(i, j), w = want(i, j);
            if (!(std::fabs(g - w) <= rel * (1.0 + std::fabs(w)))) {
                same = false;
                bi   = i;
                bj   = j;
            }
        }
    INFO("first difference at (" << bi << ", " << bj << "): " << got(bi, bj) << " against " << want(bi, bj)
                                 << ", relative tolerance " << rel);
    CHECK(same);
}
inline void check_same(const hvec& got, const hvec& want, double rel) {
    hmat g(got.size(), 1), w(want.size(), 1);
    for (std::size_t i = 0; i < got.size(); ++i) g(i, 0) = got[i];
    for (std::size_t i = 0; i < want.size(); ++i) w(i, 0) = want[i];
    check_same(g, w, rel);
}

// Random q8_0 blocks with finite, normal binary16 scales near 1.
inline std::vector<std::byte> q8_0_blocks(std::size_t blocks, unsigned seed) {
    using S = ggml::q8_0;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> byte(0, 255), mant(0, 1023), ex(13, 16);
    std::vector<std::byte> b(blocks * S::block_bytes);
    for (auto& v : b) v = std::byte(byte(gen));
    for (std::size_t k = 0; k < blocks; ++k) {
        const auto d = static_cast<std::uint16_t>((ex(gen) << 10) | mant(gen));
        b[k * S::block_bytes]     = std::byte(d & 0xff);
        b[k * S::block_bytes + 1] = std::byte(d >> 8);
    }
    return b;
}

// A gate on stream s: the work enqueued after it runs once open() is called,
// or once the watchdog opens it, 10 s on. fired() says whether the watchdog
// did, so a call that waited for its work shows as one that returned late.
class gate {
public:
    // The watchdog first: should it fail to start, nothing is on the stream
    // yet; should the gate then fail to enqueue, the watchdog is stopped.
    explicit gate(strm& s) : s_(s) {
        watchdog_ = std::thread([this] {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!open_.load() && std::chrono::steady_clock::now() < end)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (!open_.load()) {   // fired first, so a call it releases sees it
                fired_ = true;
                open_  = true;
            }
        });
        try {
            stream_backend::enqueue_gate(s, open_);
        } catch (...) {
            open_ = true;
            watchdog_.join();
            throw;
        }
    }
    gate(const gate&)            = delete;
    gate& operator=(const gate&) = delete;
    // The host function reads open_ until it returns: the stream drains
    // before the gate goes.
    ~gate() {
        open();
        watchdog_.join();
        while (!s_.ready()) std::this_thread::yield();
    }
    void open() { open_ = true; }
    [[nodiscard]] bool fired() const { return fired_.load(); }

private:
    strm&             s_;
    std::atomic<bool> open_{false}, fired_{false};
    std::thread       watchdog_;
};

} // namespace stream_cases

TEST_CASE("each operation on a stream gives the result it gives without one (#1136)", "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    const hmat HA = filled(96, 80, 1), HB = filled(80, 64, 2), HC = filled(96, 64, 3), HR = filled(96, 64, 4);
    const hvec hx = filled_vec(80, 5), hb = filled_vec(64, 6), hg = filled_vec(64, 7, 0.5f, 1.5f), hbeta = filled_vec(64, 8);
    const auto A = copy_to<dev>(HA), B = copy_to<dev>(HB), R = copy_to<dev>(HR);
    const auto x = copy_to<dev>(hx), b = copy_to<dev>(hb), g = copy_to<dev>(hg), beta = copy_to<dev>(hbeta);
    strm s;

    SECTION("mult: gemm and gemv") {
        fmat<dev> C1(96, 64), C2(96, 64);
        fvec<dev> y1(96), y2(96);
        mult(A, B, C1);
        mult(A, x, y1);
        mult(A, B, C2, s);
        mult(A, x, y2, s);
        s.wait();
        check_same(to_host(C2), to_host(C1), 1e-5);
        check_same(to_host(y2), to_host(y1), 1e-5);
    }
    SECTION("mult: a block matrix's gemm and gemv") {
        const std::vector<std::byte> bytes = q8_0_blocks(64 * 160 / 32, 9);
        const mat::block_matrix_view<ggml::q8_0> V(64, 160, bytes);
        const mat::block_matrix<ggml::q8_0, dev> W(V);
        const auto X  = copy_to<dev>(filled(160, 24, 10));
        const auto xv = copy_to<dev>(filled_vec(160, 11));
        fmat<dev> Y1(64, 24), Y2(64, 24);
        fvec<dev> y1(64), y2(64);
        mult(W, X, Y1);
        mult(W, xv, y1);
        mult(W, X, Y2, s);
        mult(W, xv, y2, s);
        s.wait();
        check_same(to_host(Y2), to_host(Y1), 0.0);
        check_same(to_host(y2), to_host(y1), 0.0);
    }
    SECTION("row_softmax, plain and causal") {
        fmat<dev> Y1(96, 64), Y2(96, 64), Z1(96, 64), Z2(96, 64);
        const auto X = copy_to<dev>(HC);
        row_softmax(X, Y1);
        row_softmax(X, Z1, causal{3});
        row_softmax(X, Y2, s);
        row_softmax(X, Z2, causal{3}, s);
        s.wait();
        check_same(to_host(Y2), to_host(Y1), 0.0);
        check_same(to_host(Z2), to_host(Z1), 0.0);
    }
    SECTION("row_layer_norm and row_rms_norm") {
        fmat<dev> Y1(96, 64), Y2(96, 64), Z1(96, 64), Z2(96, 64);
        const auto X = copy_to<dev>(HC);
        row_layer_norm(X, g, beta, Y1, 1e-5f);
        row_rms_norm(X, g, Z1, 1e-5f);
        row_layer_norm(X, g, beta, Y2, 1e-5f, s);
        row_rms_norm(X, g, Z2, 1e-5f, s);
        s.wait();
        check_same(to_host(Y2), to_host(Y1), 0.0);
        check_same(to_host(Z2), to_host(Z1), 0.0);
    }
    SECTION("the epilogues") {
        // Each runs on its own copy of C, waiting, then on another, on s.
        const auto run = [&](auto&& op_wait, auto&& op_stream) {
            auto C1 = copy_to<dev>(HC);
            auto C2 = copy_to<dev>(HC);
            op_wait(C1);
            op_stream(C2);
            s.wait();
            check_same(to_host(C2), to_host(C1), 0.0);
        };
        run([&](auto& C) { epilogue(C, b, activation::gelu, R); },
            [&](auto& C) { epilogue(C, b, activation::gelu, R, s); });
        run([&](auto& C) { epilogue(C, b, activation::silu, R, residual_op::mul); },
            [&](auto& C) { epilogue(C, b, activation::silu, R, residual_op::mul, s); });
        run([&](auto& C) { epilogue(C, b, activation::gelu_tanh); },
            [&](auto& C) { epilogue(C, b, activation::gelu_tanh, s); });
        run([&](auto& C) { glu(C, activation::silu, R); }, [&](auto& C) { glu(C, activation::silu, R, s); });
        run([&](auto& C) { bias_add(C, b); }, [&](auto& C) { bias_add(C, b, s); });
        run([&](auto& C) { residual_add(C, R); }, [&](auto& C) { residual_add(C, R, s); });
        run([&](auto& C) { residual_mul(C, R); }, [&](auto& C) { residual_mul(C, R, s); });
    }
    SECTION("copies between the host and the device") {
        fmat<dev> D(96, 64);
        hmat      H(96, 64);
        copy(HC, D, s);
        copy(D, H, s);
        s.wait();
        check_same(H, HC, 0.0);
    }
}

TEST_CASE("operations on one stream run in order, and each call returns before its work is done (#1136)",
          "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // C = A B, then softmax(C) and its RMS norm, each reading the one before.
    // First without a stream, which also compiles the kernels; then once on
    // the stream, which makes its library handle; then behind a gate.
    const std::size_t n = 256;
    const auto A = copy_to<dev>(filled(n, n, 21)), B = copy_to<dev>(filled(n, n, 22));
    const auto g = copy_to<dev>(filled_vec(n, 23, 0.5f, 1.5f));
    fmat<dev> C(n, n), P(n, n), Z(n, n);
    mult(A, B, C);
    row_softmax(C, P);
    row_rms_norm(P, g, Z, 1e-6f);
    const hmat want = to_host(Z);

    fmat<dev> C2(n, n), P2(n, n), Z2(n, n), U(n, n);
    hmat      H(n, n);
    const hmat up = filled(n, n, 24);
    strm s;
    mult(A, B, C2, s);
    s.wait();
    {
        // Declared after the matrices, so it opens, and the watchdog ends,
        // before they go; s.wait() below runs the work.
        gate held(s);
        mult(A, B, C2, s);
        row_softmax(C2, P2, s);
        row_rms_norm(P2, g, Z2, 1e-6f, s);
        if constexpr (stream_backend::uploads_enqueue) copy(up, U, s);
        CHECK_FALSE(held.fired());   // the calls returned with the gate shut
        CHECK_FALSE(s.ready());
        held.open();
        copy(Z2, H, s);
        s.wait();
    }
    CHECK(s.ready());
    check_same(H, want, 1e-5);
    if constexpr (stream_backend::uploads_enqueue) check_same(to_host(U), up, 0.0);
}

TEST_CASE("MTL5's kernels and the vendor library's go on the stream, not on the default stream (#1136)",
          "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // Each operation runs once on the stream first, so its kernels are
    // compiled and the stream's library handle made outside the capture.
    const auto X = copy_to<dev>(filled(64, 96, 41)), B = copy_to<dev>(filled(96, 32, 42));
    const auto g = copy_to<dev>(filled_vec(96, 43, 0.5f, 1.5f));
    fmat<dev> Y(64, 96), C(64, 32);
    strm s;
    const auto on_stream = [&](auto&& enqueue) {
        enqueue();
        s.wait();
        return stream_backend::captured_nodes(s, enqueue);
    };
    CHECK(on_stream([&] { row_softmax(X, Y, s); }) >= 1);             // an MTL5 kernel
    CHECK(on_stream([&] { row_rms_norm(X, g, Y, 1e-6f, s); }) >= 1);  // another
    CHECK(on_stream([&] { mult(X, B, C, s); }) >= 1);                 // the vendor library's gemm
    CHECK(on_stream([&] { copy(X, Y, s); }) >= 1);                    // a device copy
}

TEST_CASE("an operation on a stream that takes the host path waits for the stream's earlier work (#1136)",
          "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // A long gemm, then a small one into shared memory, both on the GPU, then
    // a product with a pinned operand, which runs on the host and reads the
    // small one's result: it must wait for both first.
    const std::size_t n = 2048;
    const auto Ad = copy_to<dev>(filled(n, n, 51)), Bd = copy_to<dev>(filled(n, n, 52));
    fmat<dev> Cd(n, n);
    const auto As = copy_to<shrd>(filled(64, 64, 53)), Bs = copy_to<shrd>(filled(64, 64, 54));
    const auto P  = copy_to<pin>(filled(64, 64, 55));
    fmat<shrd> C1(64, 64), C2(64, 64);
    hmat       D1(64, 64), D2(64, 64);
    mult(As, Bs, C1);
    mult(C1, P, D1);
    strm s;
    mult(Ad, Bd, Cd, s);
    mult(As, Bs, C2, s);
    mult(C2, P, D2, s);   // on the host: C2 is read after the stream's work
    s.wait();
    check_same(D2, D1, 1e-5);

    // C = C * P on the host goes through a temporary in C's shared memory,
    // which the host computes into. Its zero fill must not go on the stream,
    // where it could run after the host's product and erase it.
    mult(C1, P, C1);
    mult(Ad, Bd, Cd, s);   // the stream busy again, ahead of the host-path call
    mult(C2, P, C2, s);
    s.wait();
    check_same(to_host(C2), to_host(C1), 1e-5);
}

TEST_CASE("an aliased operation on a stream in shared memory copies its result back after its work (#1136)",
          "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // y = A * y in shared memory goes through a temporary, which the GPU
    // writes and which is copied back into y. Behind a long gemm on the
    // stream, the copy back must come after the temporary's work: it does,
    // as a copy between two of a runtime's spaces is enqueued on the stream.
    const std::size_t n = 2048;
    const auto Ad = copy_to<dev>(filled(n, n, 61)), Bd = copy_to<dev>(filled(n, n, 62));
    fmat<dev> Cd(n, n);
    const hmat HA = filled(64, 64, 63);
    const hvec Hx = filled_vec(64, 64);
    const auto A = copy_to<shrd>(HA);
    auto       y1 = copy_to<shrd>(Hx);
    auto       y2 = copy_to<shrd>(Hx);
    mult(A, y1, y1);
    strm s;
    mult(Ad, Bd, Cd, s);
    mult(A, y2, y2, s);
    s.wait();
    check_same(to_host(y2), to_host(y1), 1e-5);
}

TEST_CASE("a temporary an operation on a stream needs lives until the stream's wait (#1136)",
          "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // C = C * B goes through a temporary, as C shares storage with an
    // operand. The call frees it on the stream, where the device has a
    // stream-ordered pool, or else leaves it to wait(): either way it
    // outlives its work, and wait() leaves nothing pending.
    const hmat HA = filled(64, 64, 31), HB = filled(64, 64, 32);
    strm s;
    CHECK(s.pending_frees() == 0);
    const auto B = copy_to<dev>(HB);
    auto       C1 = copy_to<dev>(HA);
    auto       C2 = copy_to<dev>(HA);
    mult(C1, B, C1);
    mult(C2, B, C2, s);
    s.wait();
    CHECK(s.pending_frees() == 0);
    check_same(to_host(C2), to_host(C1), 1e-5);

    const auto Bs = copy_to<shrd>(HB);
    auto       Cs1 = copy_to<shrd>(HA);
    auto       Cs2 = copy_to<shrd>(HA);
    mult(Cs1, Bs, Cs1);
    mult(Cs2, Bs, Cs2, s);
    s.wait();
    CHECK(s.pending_frees() == 0);
    check_same(to_host(Cs2), to_host(Cs1), 1e-5);
}

// An operand of another runtime than the stream's is refused at compile
// time: that runtime's work would go on its own default stream.
namespace stream_cases::mismatch {
struct other_runtime {};
struct other_space {
    using runtime = other_runtime;
};
struct other_operand {
    using memory_space = other_space;
};
static_assert(::mtl::detail::fits_stream_v<stream_backend::rt, fmat<dev>, fvec<dev>, hmat, hvec>);
static_assert(!::mtl::detail::fits_stream_v<stream_backend::rt, fmat<dev>, other_operand>);
static_assert(!::mtl::detail::fits_stream_v<other_runtime, fmat<dev>>);
} // namespace stream_cases::mismatch

TEST_CASE("waiting for a stream does not wait for another stream's work (#1136)", "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    // s1's device temporaries come from its own stream-ordered pool and are
    // freed on s1, so its wait() does not wait for the whole device, where s2
    // is held behind a gate, nor for s2's temporary of the same size, which a
    // shared pool could hand s1 once s2 frees it. Without pools, wait()'s free
    // does wait for the whole device.
    const hmat HA = filled(64, 64, 33), HB = filled(64, 64, 34);
    const auto B = copy_to<dev>(HB);
    auto       C1 = copy_to<dev>(HA);
    auto       C2 = copy_to<dev>(HA);
    auto       C3 = copy_to<dev>(HA);
    mult(C1, B, C1);
    strm s2;
    strm s1;
    if (!stream_backend::isolated_frees(s1)) SKIP("the device has no stream-ordered pool");
    {
        const gate held(s2);
        mult(C3, B, C3, s2);   // its temporary, freed on s2 behind the gate
        mult(C2, B, C2, s1);
        s1.wait();
        CHECK_FALSE(held.fired());
    }
    s2.wait();
    check_same(to_host(C2), to_host(C1), 1e-5);
    check_same(to_host(C3), to_host(C1), 1e-5);
}

TEST_CASE("a stream with nothing on it is ready, and waits at once (#1136)", "[stream][1136]" STREAM_TAG) {
    using namespace stream_cases;
    stream_backend::require_device();
    strm s;
    CHECK(s.ready());
    CHECK_NOTHROW(s.wait());
    CHECK(s.native_handle() != nullptr);
}
