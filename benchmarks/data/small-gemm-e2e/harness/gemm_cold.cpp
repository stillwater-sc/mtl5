// gemm_cold: an application's view of C(128x128) = A(128x1024) * B(1024x128),
// float. One process runs N products back to back (N = 1 or 3), each with its
// own A, B and C, with no call before them: nothing is warmed up.
//
//   gemm_cold --engine mtl5|cblas|device|shared --n 1|3
//
// The host inputs are built before the clock starts: they are the
// application's data. Then, timed:
//   start      (device, shared) the runtime's start-up: the first allocation
//              of device memory, which creates the context or device
//   per product
//     alloc    allocate A, B, C in device or shared memory (the host's C is
//              the application's, allocated before the clock)
//     upload   copy A and B from host memory into device memory
//              (shared: the host writes them into shared memory)
//     compute  mult(A, B, C), synchronous
//     drain    copy C into host memory (shared: the host reads it out)
//   total      start + every product
// The results are checked against a double-precision product after the clock
// stops. One line per product and one summary line, for the session scripts.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/memory/copy.hpp>
#if defined(MTL5_HAS_CUDA)
#include <mtl/interface/cuda.hpp>
#endif
#if defined(MTL5_HAS_VULKAN)
#include <mtl/interface/vulkan.hpp>
#endif
#if defined(GEMM_E2E_CBLAS)
extern "C" void cblas_sgemm(int, int, int, int, int, int, float, const float*, int, const float*, int, float,
                            float*, int);
#endif

namespace {

constexpr std::size_t M = 128, K = 1024, N = 128;
using H = mtl::mat::dense2D<float>;
using clk = std::chrono::steady_clock;

double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

void fill(H& X, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) X(i, j) = d(g);
}

double rel_err(const H& A, const H& B, const H& C) {
    double e = 0, r = 0;
    std::vector<double> row(N);
    for (std::size_t i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), 0.0);
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t j = 0; j < N; ++j) row[j] += double(A(i, k)) * B(k, j);
        for (std::size_t j = 0; j < N; ++j) {
            e = std::max(e, std::abs(double(C(i, j)) - row[j]));
            r = std::max(r, std::abs(row[j]));
        }
    }
    return e / r;
}

struct phases { double alloc = 0, upload = 0, compute = 0, drain = 0; double sum() const { return alloc + upload + compute + drain; } };

} // namespace

int main(int argc, char** argv) {
    std::string engine = "mtl5";
    int n = 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--engine") && i + 1 < argc) engine = argv[++i];
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::atoi(argv[++i]);
    }
    if (n < 1 || n > 3) { std::fprintf(stderr, "--n is 1, 2 or 3\n"); return 2; }

    // The application's data, before the clock starts.
    std::vector<H> A, B, C;
    for (int i = 0; i < n; ++i) {
        A.emplace_back(M, K); B.emplace_back(K, N); C.emplace_back(M, N);
        fill(A.back(), 11 + i);
        fill(B.back(), 101 + i);
    }
    std::vector<phases> ph(n);
    double start = 0;
    bool known = true;
    const auto t_all = clk::now();

    if (engine == "mtl5" || engine == "cblas") {
        for (int i = 0; i < n; ++i) {
            // Into the application's C, as the device drains into it.
            H& c = C[i];
            const auto t = clk::now();
            if (engine == "mtl5") {
                mtl::mult(A[i], B[i], c);
            } else {
#if defined(GEMM_E2E_CBLAS)
                cblas_sgemm(101, 111, 111, int(M), int(N), int(K), 1.f, &A[i](0, 0), int(K), &B[i](0, 0), int(N), 0.f,
                            &c(0, 0), int(N));
#else
                known = false;
#endif
            }
            ph[i].compute = us_since(t);
        }
    }
#if defined(MTL5_HAS_DEVICE_BACKEND)
    else if (engine == "device" || engine == "shared") {
        using rt = mtl::runtime::preferred;
        using dev = mtl::memory_space::device<rt>;
        using shr = mtl::memory_space::shared<rt>;
        using D = decltype(mtl::copy_to<dev>(std::declval<const H&>()));
        using S = decltype(mtl::copy_to<shr>(std::declval<const H&>()));
        auto run = [&](auto tag) {
            using X = typename decltype(tag)::type;
            {
                const auto t = clk::now();
                X probe(1, 1);   // the runtime starts at its first allocation
                start = us_since(t);
            }
            std::vector<X> dA, dB, dC;   // kept to the end, as an application keeps them
            for (int i = 0; i < n; ++i) {
                auto t = clk::now();
                dA.emplace_back(M, K); dB.emplace_back(K, N); dC.emplace_back(M, N);
                ph[i].alloc = us_since(t);
                t = clk::now();
                mtl::copy(A[i], dA[i]);
                mtl::copy(B[i], dB[i]);
                ph[i].upload = us_since(t);
                t = clk::now();
                mtl::mult(dA[i], dB[i], dC[i]);
                ph[i].compute = us_since(t);
                t = clk::now();
                mtl::copy(dC[i], C[i]);
                ph[i].drain = us_since(t);
            }
        };
        struct d_t { using type = D; };
        struct s_t { using type = S; };
        if (engine == "device") run(d_t{}); else run(s_t{});
    }
#endif
    else {
        known = false;
    }
    const double total = us_since(t_all);
    if (!known) { std::fprintf(stderr, "engine %s is not in this build\n", engine.c_str()); return 2; }

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        const double e = rel_err(A[i], B[i], C[i]);
        ok &= e < 1e-4;
        std::printf("product engine=%s n=%d i=%d alloc=%.1f upload=%.1f compute=%.1f drain=%.1f sum=%.1f err=%.2e\n",
                    engine.c_str(), n, i + 1, ph[i].alloc, ph[i].upload, ph[i].compute, ph[i].drain, ph[i].sum(), e);
    }
    std::printf("total engine=%s n=%d start=%.1f products=%.1f total=%.1f check=%s\n", engine.c_str(), n, start,
                total - start, total, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
