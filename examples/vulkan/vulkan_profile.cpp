// MTL5 -- where a Vulkan factorization's time goes (#1022)
//
// Factors random matrices in Vulkan device memory with lu_factor and
// cholesky_factor, with the backend's profiling on (runtime::vulkan_profile),
// and prints, per factorization:
//   - the GPU's time in each phase, by shader, and the dispatches;
//   - the host's time in its panels and in each kind of wait.
// A phase's GPU time against the host's wait for it shows who waits for
// whom: after a panel, a wait as long as the second phase's GPU time means the
// GPU was the bound, a short one the host.
//
// Usage: example_vulkan_profile [lu|cholesky|both] [n ...]
//   default: both, at n = 1024, 2048 and 4096. Each order is factored once to
//   warm up, three times without profiling, then three times with it; the
//   profile is the mean of the last three, and the times of both show what
//   the timestamps cost.
//   MTL5_VULKAN_DEVICE chooses the device, as for the backend.
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

using namespace mtl;
using vp = runtime::vulkan_profile;

namespace {

using host_mat = mat::dense2D<float>;
using dev_mat  = mat::dense2D<float, mat::parameters<tag::row_major, detail::c_index, mat::non_fixed::dimensions,
                                                     tag::on_heap, std::size_t,
                                                     memory_space::device<runtime::vulkan>>>;

host_mat random_matrix(std::size_t n, bool spd, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    host_mat A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = u(gen);
    if (spd) {   // symmetric and diagonally dominant
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) A(i, j) = A(j, i);
            A(i, i) = float(n);
        }
    }
    return A;
}

constexpr const char* phase_names[vp::phases]   = {"call", "lead", "first", "second", "tail"};
constexpr const char* kernel_names[vp::kernels] = {"sgemm",   "sgemm_staged", "sgemv",      "saxpy2d",
                                                     "srowperm", "strsm",        "srowreduce", "srowsoftmax",
                                                     "srownorm",  "sepilogue",    "sblockgemv", "sblockgemm",
                                                     "sblockgather", "srope", "skvappend", "sattention", "sgemmfew",
                                                     "spixelshuffle", "saddrows", "sblockaddrows",
                                                     "sself_attention"};
constexpr const char* host_names[vp::host_timers] = {"panels", "wait after a first phase", "wait after a panel",
                                                     "other waits", "factorization in the backend"};

void print(const char* name, std::size_t n, const vp& p, double plain_ms, double wall_ms, int reps) {
    const double r = reps;
    std::printf("\n%s, n = %zu: %.1f ms per factorization, %.1f with profiling (the call, with the C++ side's "
                "copy)\n",
                name, n, plain_ms / r, wall_ms / r);
    std::printf("  GPU, ms (dispatches)\n");
    std::printf("  %-8s", "phase");
    for (const char* k : kernel_names) std::printf(" %18s", k);
    std::printf(" %10s\n", "total");
    for (int ph = 0; ph < vp::phases; ++ph) {
        if (p.gpu_total(static_cast<vp::phase>(ph)) == 0.0) continue;
        std::printf("  %-8s", phase_names[ph]);
        for (int k = 0; k < vp::kernels; ++k) {
            if (p.dispatches[ph][k] == 0) {
                std::printf(" %18s", "-");
                continue;
            }
            char cell[32];
            std::snprintf(cell, sizeof cell, "%.2f (%zu)", p.gpu_ms[ph][k] / r,
                          static_cast<std::size_t>(p.dispatches[ph][k] / static_cast<std::size_t>(reps)));
            std::printf(" %18s", cell);
        }
        std::printf(" %10.2f\n", p.gpu_total(static_cast<vp::phase>(ph)) / r);
    }
    std::printf("  host, ms\n");
    for (int t = 0; t < vp::host_timers; ++t) std::printf("  %-30s %10.2f\n", host_names[t], p.host_ms[t] / r);
}

template <typename Factor>
void profile(const char* name, std::size_t n, bool spd, Factor&& factor) {
    constexpr int reps = 3;
    const host_mat A = random_matrix(n, spd, 1022u + static_cast<unsigned>(n));
    {
        dev_mat D = copy_to<memory_space::device<runtime::vulkan>>(A);
        factor(D);   // warm-up: pipelines, allocations, clocks
    }
    const auto timed = [&] {
        double ms = 0.0;
        for (int i = 0; i < reps; ++i) {
            dev_mat D = copy_to<memory_space::device<runtime::vulkan>>(A);
            const auto t0 = std::chrono::steady_clock::now();
            factor(D);
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return ms;
    };
    const double plain = timed();
    vp::start();
    const double wall = timed();
    const vp p = vp::read();
    vp::stop();
    print(name, n, p, plain, wall, reps);
}

} // namespace

int main(int argc, char** argv) {
    if (!runtime::vulkan::available()) {
        std::printf("no Vulkan device: %s\n", runtime::vulkan::init_error());
        return 0;
    }
    bool lu = true, chol = true;
    std::vector<std::size_t> orders;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "lu") == 0) chol = false;
        else if (std::strcmp(argv[i], "cholesky") == 0) lu = false;
        else if (std::strcmp(argv[i], "both") == 0) lu = chol = true;
        else {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(argv[i], &end, 10);
            if (end == argv[i] || *end != '\0' || v == 0) {
                std::fprintf(stderr, "usage: %s [lu|cholesky|both] [n ...]\n", argv[0]);
                return 2;
            }
            orders.push_back(static_cast<std::size_t>(v));
        }
    }
    if (orders.empty()) orders = {1024, 2048, 4096};

    // The GPU factors at every order, LAPACK linked or not.
    interface::vulkan::lu_gpu_min_order       = 0;
    interface::vulkan::cholesky_gpu_min_order = 0;
    std::printf("device: %s\n", runtime::vulkan::device_name());
    try {
        for (std::size_t n : orders) {
            if (lu)
                profile("LU", n, false, [](dev_mat& D) {
                    std::vector<std::size_t> piv;
                    if (lu_factor(D, piv) != 0) std::printf("  (singular)\n");
                });
            if (chol)
                profile("Cholesky", n, true, [](dev_mat& D) {
                    if (cholesky_factor(D) != 0) std::printf("  (not positive definite)\n");
                });
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
