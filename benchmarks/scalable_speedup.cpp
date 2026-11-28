// The vector-length-agnostic kernels against the scalar fallback (#427).
//
// Built three ways from the same flags by CI's native-scalable lane and run on
// the same runner:
//   vla     as is: the VLA kernels of simd/scalable.hpp where they apply;
//   scalar  -DMTL5_SIMD_NO_SCALABLE_KERNELS: the one-lane batch fallback;
//   neon    -DHWY_DISABLED_TARGETS=HWY_ALL_SVE: what MTL5_NATIVE_ARCH builds by
//           default on this machine (#720), with a 4-lane NEON batch.
// The GEMM entry runs detail::gemm_blocked, which on a scalable target picks
// the vla_tile copy for the machine's lane count and the scalable micro-kernel
// (#427, second PR).
// A shared runner's timings are rough, so each kernel is the median of 15 runs
// of a loop that takes a few milliseconds.
//
//   scalable_speedup            prints "<kernel> <ms>" per line
//
// Standalone and header-only: compile with -DMTL5_HAS_HIGHWAY and Highway's
// include directory; no library is needed.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <vector>

#include <mtl/simd/algorithm.hpp>
#include <mtl/detail/gemv.hpp>
#include <mtl/detail/gemm_blocked.hpp>

namespace {

volatile double g_sink = 0;

template <typename F>
double median_ms(F&& f, int reps) {
    std::vector<double> t;
    for (int r = 0; r < 15; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < reps; ++k) f();
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <typename T>
void level1(const char* name, int reps) {
    const std::size_t n = 4096;   // 16-32 KB per vector: L1/L2 resident
    std::vector<T> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) { a[i] = T(i % 7) / T(8); b[i] = T(i % 5) / T(4); }
    std::printf("dot/%s %.4f\n", name, median_ms([&] {
        g_sink = g_sink + double(mtl::simd::reduce_dot<T>(a.data(), b.data(), n)); }, reps));
    std::printf("axpy/%s %.4f\n", name, median_ms([&] {
        mtl::simd::axpy<T>(T(1) / T(1024), a.data(), b.data(), n); }, reps));
}

template <typename T>
void gemv(const char* name, int reps) {
    const std::size_t m = 256, n = 256;   // 256-512 KB: L2 resident
    std::vector<T> A(m * n), x(n), y(m);
    for (std::size_t i = 0; i < m * n; ++i) A[i] = T(i % 11) / T(16);
    for (std::size_t j = 0; j < n; ++j) x[j] = T(j % 3) / T(2);
    std::printf("gemv_row/%s %.4f\n", name, median_ms([&] {
        mtl::detail::gemv_rowmajor<T>(m, n, A.data(), n, x.data(), y.data());
        g_sink = g_sink + double(y[0]); }, reps));
    std::printf("gemv_col/%s %.4f\n", name, median_ms([&] {
        mtl::detail::gemv_colmajor<T>(m, n, A.data(), m, x.data(), y.data());
        g_sink = g_sink + double(y[0]); }, reps));
}

template <typename T>
void gemm(const char* name, int reps) {
    const std::size_t n = 192;   // single-threaded, one blocked pass
    std::vector<T> A(n * n), B(n * n), C(n * n);
    for (std::size_t i = 0; i < n * n; ++i) { A[i] = T(i % 13) / T(16); B[i] = T(i % 7) / T(8); }
    std::printf("gemm/%s %.4f\n", name, median_ms([&] {
        mtl::detail::gemm_blocked<T>(n, n, n, T(1), A.data(), std::ptrdiff_t(n), 1,
                                     B.data(), std::ptrdiff_t(n), 1, T(0), C.data(), n);
        g_sink = g_sink + double(C[0]); }, reps));
}

} // namespace

int main() {
    level1<float>("f32", 2000);
    level1<double>("f64", 2000);
    gemv<float>("f32", 50);
    gemv<double>("f64", 50);
    gemm<float>("f32", 2);
    gemm<double>("f64", 2);
    return g_sink == 12345.678 ? 1 : 0;   // keep g_sink observable
}
