// gemm_e2e: end-to-end time of C(128x128) = A(128x1024) * B(1024x128), float,
// and of three such products back to back, on the host and on the device
// backend this build links (CUDA or Vulkan).
//
//   gemm_e2e [--reps R] [--warmup W] [--only host|cblas|device]
//
// Every number is wall time (std::chrono::steady_clock) around calls that
// return with their work done, so it includes whatever the runtime does:
// launches, submissions, synchronization.
//
// Phases of one product on a device:
//   alloc     allocate A, B and C in device memory (zero-filled by MTL5)
//   upload    copy A and B from host memory into device memory
//   compute   mult(dA, dB, dC)
//   drain     copy C from device memory into host memory
//   e2e       upload + compute + drain, buffers allocated once
//   e2e+alloc alloc + upload + compute + drain + free, nothing kept
// In shared memory "upload" and "drain" are host copies into and out of the
// shared buffers, which the GPU reads and writes in place.
//
// The first product a process runs is timed separately ("first"): it pays
// runtime start-up, library handles, kernel compilation and the thread pool.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
#if defined(MTL5_HAS_DEVICE_BACKEND)
#include <mtl/device/stream.hpp>
#endif
#if defined(GEMM_E2E_CBLAS)
extern "C" void cblas_sgemm(int, int, int, int, int, int, float, const float*, int, const float*, int, float,
                            float*, int);
#endif

namespace {

constexpr std::size_t M = 128, K = 1024, N = 128;
constexpr double kFlops = 2.0 * M * N * K;
using H = mtl::mat::dense2D<float>;
using clk = std::chrono::steady_clock;

int g_reps = 300, g_warm = 20;

double now_us() { return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count(); }

struct stats { double med, p10, p90, min; };
stats summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[std::min(v.size() - 1, std::size_t(f * (v.size() - 1) + 0.5))]; };
    return {q(0.5), q(0.1), q(0.9), v.front()};
}

void row(const char* engine, const char* what, const stats& s, double flops = kFlops) {
    std::printf("%-22s %-28s med %9.1f us  p10 %9.1f  p90 %9.1f  min %9.1f  | %7.1f GFLOP/s (med)\n", engine, what,
                s.med, s.p10, s.p90, s.min, flops > 0 ? flops / (s.med * 1e3) : 0.0);
}
void row_nf(const char* engine, const char* what, const stats& s) { row(engine, what, s, 0); }

/// Time f() g_reps times after untimed calls: at least g_warm of them, and for
/// at least 0.3 s, so the CPU's and GPU's clocks have ramped up under the load.
stats time_it(const std::function<void()>& f) {
    const double w0 = now_us();
    for (int i = 0; i < g_warm || now_us() - w0 < 3e5; ++i) f();
    std::vector<double> t;
    t.reserve(g_reps);
    for (int i = 0; i < g_reps; ++i) {
        const double t0 = now_us();
        f();
        t.push_back(now_us() - t0);
    }
    return summarize(std::move(t));
}

void fill(H& X, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) X(i, j) = d(g);
}

std::vector<double> reference(const H& A, const H& B) {
    std::vector<double> C(M * N, 0.0);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t k = 0; k < K; ++k) {
            const double a = A(i, k);
            for (std::size_t j = 0; j < N; ++j) C[i * N + j] += a * B(k, j);
        }
    return C;
}

/// Largest |C - ref| / max|ref|, and a failure if it exceeds a float tolerance.
bool check(const char* engine, const H& C, const std::vector<double>& ref) {
    double e = 0, r = 0;
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j) {
            e = std::max(e, std::abs(double(C(i, j)) - ref[i * N + j]));
            r = std::max(r, std::abs(ref[i * N + j]));
        }
    const bool ok = e / r < 1e-4;
    std::printf("%-22s check: max rel err %.2e %s\n", engine, e / r, ok ? "ok" : "FAILED");
    return ok;
}

struct problem {
    H A[3], B[3];
    std::vector<double> ref[3];
    problem() {
        for (int i = 0; i < 3; ++i) {
            A[i] = H(M, K);
            B[i] = H(K, N);
            fill(A[i], 11 + i);
            fill(B[i], 101 + i);
            ref[i] = reference(A[i], B[i]);
        }
    }
};

bool ok_all = true;

// ---------------------------------------------------------------- host
void run_host(const problem& p, const char* name, const std::function<void(const H&, const H&, H&)>& mm) {
    H C(M, N);
    {
        const double t0 = now_us();
        mm(p.A[0], p.B[0], C);
        std::printf("%-22s %-28s %9.1f us\n", name, "first product in process", now_us() - t0);
    }
    ok_all &= check(name, C, p.ref[0]);
    row(name, "compute (C preallocated)", time_it([&] { mm(p.A[0], p.B[0], C); }));
    row(name, "alloc C + compute", time_it([&] {
            H c(M, N);
            mm(p.A[0], p.B[0], c);
        }));
    H Cs[3] = {H(M, N), H(M, N), H(M, N)};
    row(name, "3 products back to back", time_it([&] {
            for (int i = 0; i < 3; ++i) mm(p.A[i], p.B[i], Cs[i]);
        }), 3 * kFlops);
    for (int i = 0; i < 3; ++i) ok_all &= check(name, Cs[i], p.ref[i]);
}

// ---------------------------------------------------------------- device
#if defined(MTL5_HAS_DEVICE_BACKEND)
using rt = mtl::runtime::preferred;
using dev = mtl::memory_space::device<rt>;
using shr = mtl::memory_space::shared<rt>;
using D = decltype(mtl::copy_to<dev>(std::declval<const H&>()));
using S = decltype(mtl::copy_to<shr>(std::declval<const H&>()));
using stream_t = mtl::device::stream<rt>;

/// Host buffers: pageable by default; pinned ones on CUDA for async copies.
#if defined(MTL5_HAS_CUDA)
using pin = mtl::memory_space::pinned<rt>;
using P = decltype(mtl::copy_to<pin>(std::declval<const H&>()));
#endif

template <typename HostM>
void run_device_memory(const problem& p, const char* name, HostM (&hA)[3], HostM (&hB)[3], HostM (&hC)[3]) {
    // One product, phase by phase, buffers allocated once.
    D dA(M, K), dB(K, N), dC(M, N);
    row_nf(name, "alloc A,B,C (device)", time_it([&] {
               D a(M, K), b(K, N), c(M, N);
           }));
    row_nf(name, "upload A,B", time_it([&] {
               mtl::copy(hA[0], dA);
               mtl::copy(hB[0], dB);
           }));
    row(name, "compute", time_it([&] { mtl::mult(dA, dB, dC); }));
    row_nf(name, "drain C", time_it([&] { mtl::copy(dC, hC[0]); }));
    row(name, "e2e (upload+compute+drain)", time_it([&] {
            mtl::copy(hA[0], dA);
            mtl::copy(hB[0], dB);
            mtl::mult(dA, dB, dC);
            mtl::copy(dC, hC[0]);
        }));
    { H c(M, N); mtl::copy(hC[0], c); ok_all &= check(name, c, p.ref[0]); }
    row(name, "e2e + alloc/free", time_it([&] {
            D a(M, K), b(K, N), c(M, N);
            mtl::copy(hA[0], a);
            mtl::copy(hB[0], b);
            mtl::mult(a, b, c);
            mtl::copy(c, hC[0]);
        }));

    // Three products.
    D dAs[3] = {D(M, K), D(M, K), D(M, K)}, dBs[3] = {D(K, N), D(K, N), D(K, N)},
      dCs[3] = {D(M, N), D(M, N), D(M, N)};
    auto verify3 = [&](const char* what) {
        for (int i = 0; i < 3; ++i) {
            H c(M, N);
            mtl::copy(hC[i], c);
            ok_all &= check((std::string(name) + " " + what).c_str(), c, p.ref[i]);
        }
    };
    auto clear3 = [&] { for (int i = 0; i < 3; ++i) mtl::copy(H(M, N), hC[i]); };
    clear3();
    row(name, "x3 serial, each synchronous", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(hA[i], dAs[i]);
                mtl::copy(hB[i], dBs[i]);
                mtl::mult(dAs[i], dBs[i], dCs[i]);
                mtl::copy(dCs[i], hC[i]);
            }
        }), 3 * kFlops);
    verify3("serial");
    stream_t s;
    clear3();
    row(name, "x3 one stream, one wait", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(hA[i], dAs[i], s);
                mtl::copy(hB[i], dBs[i], s);
                mtl::mult(dAs[i], dBs[i], dCs[i], s);
                mtl::copy(dCs[i], hC[i], s);
            }
            s.wait();
        }), 3 * kFlops);
    verify3("1 stream");
#if defined(MTL5_HAS_CUDA)
    stream_t s3[3];
    clear3();
    row(name, "x3 three streams, overlapped", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(hA[i], dAs[i], s3[i]);
                mtl::copy(hB[i], dBs[i], s3[i]);
                mtl::mult(dAs[i], dBs[i], dCs[i], s3[i]);
                mtl::copy(dCs[i], hC[i], s3[i]);
            }
            for (auto& x : s3) x.wait();
        }), 3 * kFlops);
    verify3("3 streams");
#endif
#if defined(MTL5_HAS_VULKAN)
    // Vulkan's copy to host memory waits for the stream, so defer the three
    // drains behind one wait.
    clear3();
    row(name, "x3 one stream, drains last", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(hA[i], dAs[i], s);
                mtl::copy(hB[i], dBs[i], s);
                mtl::mult(dAs[i], dBs[i], dCs[i], s);
            }
            s.wait();
            for (int i = 0; i < 3; ++i) mtl::copy(dCs[i], hC[i]);
        }), 3 * kFlops);
    verify3("drains last");
#endif
}

void run_shared(const problem& p, const char* name) {
    // The GPU reads A and B and writes C in place; the host copies its data in
    // and the result out. No device copies.
    H hC[3] = {H(M, N), H(M, N), H(M, N)};
    S sA[3] = {S(M, K), S(M, K), S(M, K)}, sB[3] = {S(K, N), S(K, N), S(K, N)}, sC[3] = {S(M, N), S(M, N), S(M, N)};
    row_nf(name, "alloc A,B,C (shared)", time_it([&] {
               S a(M, K), b(K, N), c(M, N);
           }));
    row_nf(name, "setup: write A,B", time_it([&] {
               mtl::copy(p.A[0], sA[0]);
               mtl::copy(p.B[0], sB[0]);
           }));
    row(name, "compute", time_it([&] { mtl::mult(sA[0], sB[0], sC[0]); }));
    row_nf(name, "drain: read C", time_it([&] { mtl::copy(sC[0], hC[0]); }));
    row(name, "e2e (write+compute+read)", time_it([&] {
            mtl::copy(p.A[0], sA[0]);
            mtl::copy(p.B[0], sB[0]);
            mtl::mult(sA[0], sB[0], sC[0]);
            mtl::copy(sC[0], hC[0]);
        }));
    ok_all &= check(name, hC[0], p.ref[0]);
    row(name, "e2e + alloc/free", time_it([&] {
            S a(M, K), b(K, N), c(M, N);
            mtl::copy(p.A[0], a);
            mtl::copy(p.B[0], b);
            mtl::mult(a, b, c);
            mtl::copy(c, hC[0]);
        }));
    row(name, "x3 serial, each synchronous", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(p.A[i], sA[i]);
                mtl::copy(p.B[i], sB[i]);
                mtl::mult(sA[i], sB[i], sC[i]);
                mtl::copy(sC[i], hC[i]);
            }
        }), 3 * kFlops);
    for (int i = 0; i < 3; ++i) ok_all &= check(name, hC[i], p.ref[i]);
    stream_t s;
    for (int i = 0; i < 3; ++i) mtl::copy(H(M, N), hC[i]);
    row(name, "x3 writes, 3 mults on 1 stream, reads", time_it([&] {
            for (int i = 0; i < 3; ++i) {
                mtl::copy(p.A[i], sA[i]);
                mtl::copy(p.B[i], sB[i]);
            }
            for (int i = 0; i < 3; ++i) mtl::mult(sA[i], sB[i], sC[i], s);
            s.wait();
            for (int i = 0; i < 3; ++i) mtl::copy(sC[i], hC[i]);
        }), 3 * kFlops);
    for (int i = 0; i < 3; ++i) ok_all &= check(name, hC[i], p.ref[i]);
}

/// The GPU's one-to-one counterpart of the host rows: A, B and C live in the
/// GPU's memory already, and stay there. Each row is the call's wall time, the
/// wait for the GPU included, as the host rows are.
template <typename X>
void run_resident(const problem& p, const char* name) {
    X A[3] = {mtl::copy_to<typename X::memory_space>(p.A[0]), mtl::copy_to<typename X::memory_space>(p.A[1]),
              mtl::copy_to<typename X::memory_space>(p.A[2])};
    X B[3] = {mtl::copy_to<typename X::memory_space>(p.B[0]), mtl::copy_to<typename X::memory_space>(p.B[1]),
              mtl::copy_to<typename X::memory_space>(p.B[2])};
    X C[3] = {X(M, N), X(M, N), X(M, N)};
    auto verify = [&](const char* what, int n) {
        for (int i = 0; i < n; ++i) {
            H c = mtl::to_host(C[i]);
            ok_all &= check((std::string(name) + " " + what).c_str(), c, p.ref[i]);
            mtl::copy(H(M, N), C[i]);
        }
    };
    row(name, "compute, synchronous", time_it([&] { mtl::mult(A[0], B[0], C[0]); }));
    verify("sync", 1);
    row(name, "x3 serial, each synchronous", time_it([&] {
            for (int i = 0; i < 3; ++i) mtl::mult(A[i], B[i], C[i]);
        }), 3 * kFlops);
    verify("serial", 3);
    stream_t s;
    row(name, "x3 one stream, one wait", time_it([&] {
            for (int i = 0; i < 3; ++i) mtl::mult(A[i], B[i], C[i], s);
            s.wait();
        }), 3 * kFlops);
    verify("1 stream", 3);
#if defined(MTL5_HAS_CUDA)
    stream_t s3[3];
    row(name, "x3 three streams", time_it([&] {
            for (int i = 0; i < 3; ++i) mtl::mult(A[i], B[i], C[i], s3[i]);
            for (auto& x : s3) x.wait();
        }), 3 * kFlops);
    verify("3 streams", 3);
#endif
}

void run_device(const problem& p) {
    std::printf("device: %s (%s)\n", std::string(rt::device_name()).c_str(), rt::name);
    {
        // The first product in the process, everything included.
        const double t0 = now_us();
        D a = mtl::copy_to<dev>(p.A[0]), b = mtl::copy_to<dev>(p.B[0]);
        D c(M, N);
        mtl::mult(a, b, c);
        H hc = mtl::to_host(c);
        std::printf("%-22s %-28s %9.1f us\n", "device", "first product in process", now_us() - t0);
        ok_all &= check("device first", hc, p.ref[0]);
    }
    run_resident<D>(p, "resident (device mem)");
    run_resident<S>(p, "resident (shared mem)");
    {
        H hA[3] = {p.A[0], p.A[1], p.A[2]}, hB[3] = {p.B[0], p.B[1], p.B[2]}, hC[3] = {H(M, N), H(M, N), H(M, N)};
        run_device_memory(p, "device, pageable host", hA, hB, hC);
    }
#if defined(MTL5_HAS_CUDA)
    {
        P hA[3] = {mtl::copy_to<pin>(p.A[0]), mtl::copy_to<pin>(p.A[1]), mtl::copy_to<pin>(p.A[2])};
        P hB[3] = {mtl::copy_to<pin>(p.B[0]), mtl::copy_to<pin>(p.B[1]), mtl::copy_to<pin>(p.B[2])};
        P hC[3] = {mtl::copy_to<pin>(H(M, N)), mtl::copy_to<pin>(H(M, N)), mtl::copy_to<pin>(H(M, N))};
        run_device_memory(p, "device, pinned host", hA, hB, hC);
    }
#endif
    run_shared(p, "shared (zero-copy)");
}
#endif

} // namespace

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) g_warm = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    }
    std::printf("C(%zux%zu) = A(%zux%zu) * B(%zux%zu), float, %.1f MFLOP per product; reps %d, warm-up >= %d and 0.3 s\n", M, N,
                M, K, K, N, kFlops / 1e6, g_reps, g_warm);
    const problem p;
    if (only.empty() || only == "host")
        run_host(p, "host mtl5", [](const H& a, const H& b, H& c) { mtl::mult(a, b, c); });
#if defined(GEMM_E2E_CBLAS)
    if (only.empty() || only == "cblas")
        run_host(p, "host " GEMM_E2E_CBLAS, [](const H& a, const H& b, H& c) {
            cblas_sgemm(101, 111, 111, int(M), int(N), int(K), 1.f, &a(0, 0), int(K), &b(0, 0), int(N), 0.f,
                        &c(0, 0), int(N));
        });
#endif
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (only.empty() || only == "device") run_device(p);
#endif
    std::printf("%s\n", ok_all ? "ALL CHECKS OK" : "SOME CHECKS FAILED");
    return ok_all ? 0 : 1;
}
