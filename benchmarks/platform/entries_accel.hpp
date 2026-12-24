#pragma once
// mtl5_bench -- the device backends against the host (#1034).
//
// Area `accel`, registered only in a build that links a device backend
// (MTL5_HAS_DEVICE_BACKEND: Metal, CUDA, HIP or Vulkan), or in the host-only
// build (MTL5_BENCH_ACCEL_HOST, platform.sh's `cpu` variant), which registers
// the host rows alone: a machine with no device runtime then measures the
// same problems on its CPU, as a reference for other machines' GPUs (issue
// 1034). Each operation runs at several
// sizes, and at each size in four memory spaces, so one session holds the CPU
// and the GPU rate of the same problem and the size where the GPU starts to win
// can be read off it:
//
//   host    host memory: the host path in this binary (system BLAS/LAPACK when
//           the build links it, else MTL5's generic code);
//   device  device memory: the GPU operation only. Inputs are put in place in
//           setup(), untimed;
//   shared  shared (managed) memory: the GPU operation, including whatever page
//           migration the driver does (none on an integrated GPU);
//   copy    host memory in and out: copy the inputs to device memory, run the
//           operation, copy the result back. End-to-end offload of one call.
//           The device buffers are allocated once, in setup, so allocation is
//           not timed: a program that offloads repeatedly reuses its buffers.
//
// The entry id carries the size: accel/<op>.n<N>@<space>/<dtype>, so a series
// compares one size in one space. The sizes depend on the class (see
// sizes_mm/sizes_mv); every class shares some sizes with its neighbour.
//
// Device results are checked as the CPU entries are -- copied back to the host
// after the last sample, untimed -- and report GFLOP/s without a %roof: the
// probes measure the CPU's ceilings, not the GPU's.
//
// A type the runtime does not compute in (f64 on Metal), an operation it does
// not run on the device (the factorizations on Vulkan, #1022), or a machine with
// no device, is recorded as skipped with the reason, not as a failure.

#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/vendor_threads.hpp>
#include <mtl/memory/copy.hpp>

#include <benchmarks/platform/common.hpp>
#include <benchmarks/platform/entries_blas.hpp>
#include <benchmarks/platform/entries_dense.hpp>
#include <benchmarks/platform/registry.hpp>

#if defined(MTL5_HAS_DEVICE_BACKEND) || defined(MTL5_BENCH_ACCEL_HOST)
#define MTL5_BENCH_HAS_ACCEL 1

namespace mtl::bench::platform::accel {

#if defined(MTL5_HAS_DEVICE_BACKEND)
using rt = runtime::preferred;
using dev_space = memory_space::device<rt>;
using shr_space = memory_space::shared<rt>;

/// The runtime's name, as runtime::preferred::name ("metal", "cuda", "hip", "vulkan").
inline const char* runtime_name() { return rt::name; }
#else
/// The host-only build: no runtime, and only the host rows.
inline const char* runtime_name() { return "cpu"; }
#endif

/// The toolkit version of the runtime runtime::preferred selects, as the build
/// recorded it (benchmarks/CMakeLists.txt), or "". Each backend's is defined
/// under its own name, so a build linking two backends with
/// MTL5_PREFERRED_RUNTIME still names the toolkit of the runtime it measures.
/// A host-only build has none of them, so returns "".
inline std::string toolkit() {
#if defined(MTL5_HAS_METAL) && defined(MTL5_BENCH_TOOLKIT_METAL)
    if constexpr (std::is_same_v<rt, runtime::metal>) return MTL5_BENCH_TOOLKIT_METAL;
#endif
#if defined(MTL5_HAS_CUDA) && defined(MTL5_BENCH_TOOLKIT_CUDA)
    if constexpr (std::is_same_v<rt, runtime::cuda>) return MTL5_BENCH_TOOLKIT_CUDA;
#endif
#if defined(MTL5_HAS_HIP) && defined(MTL5_BENCH_TOOLKIT_HIP)
    if constexpr (std::is_same_v<rt, runtime::hip>) return MTL5_BENCH_TOOLKIT_HIP;
#endif
#if defined(MTL5_HAS_VULKAN) && defined(MTL5_BENCH_TOOLKIT_VULKAN)
    if constexpr (std::is_same_v<rt, runtime::vulkan>) return MTL5_BENCH_TOOLKIT_VULKAN;
#endif
    return {};
}

/// What the host rows run on: the BLAS vendor MTL5 identifies, else the
/// linked BLAS library's name (Accelerate, which blas_vendor() leaves ""),
/// else MTL5's generic code.
inline std::string host_library() {
#if defined(MTL5_HAS_BLAS)
    if (const char* v = interface::blas_vendor(); v && *v) return v;
#if defined(MTL5_BENCH_BLAS_LIBRARY)
    return MTL5_BENCH_BLAS_LIBRARY;
#else
    return "system BLAS";
#endif
#else
    return "MTL5 generic";
#endif
}

/// The device's name, or "" without one.
inline std::string device_name() {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    return std::string(rt::device_name());
#else
    return {};
#endif
}

/// Matrix and vector sizes per class. Each class shares sizes with its
/// neighbours, so a machine measured at two classes has a common column.
inline std::vector<std::size_t> sizes_mm(size_class c) {
    switch (c) {
    case size_class::small:  return {128, 256};
    case size_class::medium: return {256, 512, 1024, 2048};
    case size_class::large:  return {1024, 2048, 4096};
    }
    return {};
}
inline std::vector<std::size_t> sizes_mv(size_class c) {
    switch (c) {
    case size_class::small:  return {512, 1024};
    case size_class::medium: return {1024, 2048, 4096};
    case size_class::large:  return {4096, 8192};
    }
    return {};
}

enum class space { host, device, shared, copy };

inline const char* to_string(space s) {
    switch (s) {
    case space::host:   return "host";
    case space::device: return "device";
    case space::shared: return "shared";
    case space::copy:   return "copy";
    }
    return "?";
}

/// Where an operation's operands live while it runs: host memory for `host`
/// and `copy` (whose run() moves them), the device for `device`, shared memory
/// for `shared`.
/// One specialization per space, so a host row never forms a device type.
template <space S, typename C> struct operand { using type = C; };
#if defined(MTL5_HAS_DEVICE_BACKEND)
template <typename Space, typename C>
using in_space_t = decltype(copy_to<Space>(std::declval<const C&>()));
template <typename C> struct operand<space::device, C> { using type = in_space_t<dev_space, C>; };
template <typename C> struct operand<space::copy, C>   { using type = in_space_t<dev_space, C>; };
template <typename C> struct operand<space::shared, C> { using type = in_space_t<shr_space, C>; };
#endif
template <space S, typename C>
using operand_t = typename operand<S, C>::type;

/// A container of C's shape in S's operand space, holding a copy of x.
template <space S, typename C>
operand_t<S, C> place(const C& x) {
    if constexpr (S == space::host) return x;
#if defined(MTL5_HAS_DEVICE_BACKEND)
    else if constexpr (S == space::shared) return copy_to<shr_space>(x);
    else return copy_to<dev_space>(x);
#endif
}

/// The device rows are rates without a ceiling (the probes are the CPU's).
inline problem on_device(problem p, space s) {
    if (s != space::host) p.roofline = false;
    return p;
}

// -- gemm -----------------------------------------------------------------------

template <typename T, space S>
problem gemm(std::size_t n) {
    using M = mat::dense2D<T>;
    using MO = operand_t<S, M>;
    struct St { M A, B, C; MO dA, dB, dC; };
    M A = mat_of<T>(n, n, 15), B = mat_of<T>(n, n, 16), C(n, n);
    auto s = std::make_shared<St>(St{A, B, C, place<S>(A), place<S>(B), place<S>(C)});
    problem p{blas::mshape(n), 2.0 * n * n * n, 3.0 * n * n * sizeof(T), [] {}, {}, {}};
    if constexpr (S == space::copy)
        p.run = [s] {
            copy(s->A, s->dA);
            copy(s->B, s->dB);
            mtl::mult(s->dA, s->dB, s->dC);
            copy(s->dC, s->C);
        };
    else
        p.run = [s] { mtl::mult(s->dA, s->dB, s->dC); };
    p.check = [s, n] {
        const M Cres = S == space::copy ? s->C : M(to_host(s->dC));
        return both(blas::sampled<T>(Cres, n, n, [&](std::size_t i, std::size_t k, std::size_t j) {
                        return (long double)s->A(i, k) * s->B(k, j); }, "rel err vs sum|a_ik b_kj| (64 samples)"),
                    blas::freivalds_of<T>(Cres, n, n,
                                          [&](const ldvec& x) { return blas::product_apply(s->A, s->B, x); },
                                          "Freivalds: C x vs A (B x), per (|A||B| x)_i"));
    };
    return on_device(std::move(p), S);
}

// -- gemv -----------------------------------------------------------------------

template <typename T, space S>
problem gemv(std::size_t n) {
    using M = mat::dense2D<T>;
    using V = vec::dense_vector<T>;
    using MO = operand_t<S, M>;
    using VO = operand_t<S, V>;
    struct St { M A; V x, y; MO dA; VO dx, dy; };
    M A = mat_of<T>(n, n, 4);
    V x = vec_of<T>(n, 5), y(n);
    auto s = std::make_shared<St>(St{A, x, y, place<S>(A), place<S>(x), place<S>(y)});
    problem p{vshape(n), 2.0 * n * n, (1.0 * n * n + 2.0 * n) * sizeof(T), [] {}, {}, {}};
    if constexpr (S == space::copy)
        p.run = [s] {
            copy(s->A, s->dA);
            copy(s->x, s->dx);
            mtl::mult(s->dA, s->dx, s->dy);
            copy(s->dy, s->y);
        };
    else
        p.run = [s] { mtl::mult(s->dA, s->dx, s->dy); };
    p.check = [s, n] {
        const V yres = S == space::copy ? s->y : V(to_host(s->dy));
        error_tracker e(tol<T>(n), "componentwise rel err vs |A||x|");
        for (std::size_t i = 0; i < n; ++i) {
            long double ref = 0, abs = 0;
            for (std::size_t j = 0; j < n; ++j) {
                const long double t = (long double)s->A(i, j) * s->x(j);
                ref += t; abs += std::fabs(t);
            }
            e.add(yres(i), ref, abs);
        }
        return e.result();
    };
    return on_device(std::move(p), S);
}

// -- gemm with one column ----------------------------------------------------------

/// C = A B with B and C n x 1 dense2Ds (#1139): one token's projection, as a
/// decoder writes it. A library may run it as a gemv (Vulkan does since
/// #1139; cuBLAS and MPS choose for themselves), so the row shows whether a
/// one-column gemm costs what gemv does.
template <typename T, space S>
problem gemm_col(std::size_t n) {
    using M = mat::dense2D<T>;
    using MO = operand_t<S, M>;
    struct St { M A, B, C; MO dA, dB, dC; };
    M A = mat_of<T>(n, n, 4), B = mat_of<T>(n, 1, 5), C(n, 1);
    auto s = std::make_shared<St>(St{A, B, C, place<S>(A), place<S>(B), place<S>(C)});
    problem p{vshape(n), 2.0 * n * n, (1.0 * n * n + 2.0 * n) * sizeof(T), [] {}, {}, {}};
    if constexpr (S == space::copy)
        p.run = [s] {
            copy(s->A, s->dA);
            copy(s->B, s->dB);
            mtl::mult(s->dA, s->dB, s->dC);
            copy(s->dC, s->C);
        };
    else
        p.run = [s] { mtl::mult(s->dA, s->dB, s->dC); };
    p.check = [s, n] {
        const M Cres = S == space::copy ? s->C : M(to_host(s->dC));
        error_tracker e(tol<T>(n), "componentwise rel err vs |A||b|");
        for (std::size_t i = 0; i < n; ++i) {
            long double ref = 0, abs = 0;
            for (std::size_t j = 0; j < n; ++j) {
                const long double t = (long double)s->A(i, j) * s->B(j, 0);
                ref += t; abs += std::fabs(t);
            }
            e.add(Cres(i, 0), ref, abs);
        }
        return e.result();
    };
    return on_device(std::move(p), S);
}

// -- factorizations ---------------------------------------------------------------
//
// setup() restores the operand from the original (an untimed copy into the
// operand's space); run() factors it. check() brings the factor to the host
// and solves there with the host routine, then takes the backward error
// against the original: a backend's factor must be the host's (the device
// layer's contract), so the host solve reads it correctly.

template <typename T, space S, bool Cholesky>
problem factor(std::size_t n) {
    using M = mat::dense2D<T>;
    using MO = operand_t<S, M>;
    struct St { M A0, A; MO dA; std::vector<std::size_t> piv; vec::dense_vector<T> b, x; };
    M A0 = Cholesky ? dense::spd<T>(n, 103) : mat_of<T>(n, n, 101);
    auto s = std::make_shared<St>(St{A0, A0, place<S>(A0), {}, vec_of<T>(n, Cholesky ? 104 : 102),
                                     vec::dense_vector<T>(n)});
    const double flops = (Cholesky ? 1.0 / 3.0 : 2.0 / 3.0) * dense::n3(n);
    problem p{dense::sq(n), flops, 2.0 * n * n * sizeof(T), {}, {}, {}};
    if constexpr (S == space::copy) {
        p.setup = [s] { s->A = s->A0; };
        p.run = [s] {
            copy(s->A, s->dA);
            if constexpr (Cholesky) mtl::cholesky_factor(s->dA);
            else mtl::lu_factor(s->dA, s->piv);
            copy(s->dA, s->A);
        };
    } else {
        p.setup = [s] {
            if constexpr (S == space::host) s->dA = s->A0;
            else copy(s->A0, s->dA);
        };
        p.run = [s] {
            if constexpr (Cholesky) mtl::cholesky_factor(s->dA);
            else mtl::lu_factor(s->dA, s->piv);
        };
    }
    p.check = [s, n] {
        M F = S == space::copy ? s->A : M(to_host(s->dA));
        if constexpr (Cholesky) mtl::cholesky_solve(F, s->x, s->b);
        else mtl::lu_solve(F, s->piv, s->x, s->b);
        return dense::backward_error<T>(s->A0, s->x, s->b, n);
    };
    return on_device(std::move(p), S);
}

// -- registration -------------------------------------------------------------------

inline std::string op_name(const char* kernel, std::size_t n, space s) {
    return std::string(kernel) + ".n" + std::to_string(n) + "@" + to_string(s);
}

#if defined(MTL5_HAS_DEVICE_BACKEND)
/// Whether the runtime factors a dense2D<T> in its own memory. A backend
/// without device factorizations cannot factor device memory, and would
/// factor shared memory on the host: both are skipped, not timed. Every
/// backend factors since Vulkan's (#1022); the test stays for the next one.
template <typename T>
inline constexpr bool factors_on_device_v =
    interface::device::factor_dispatches_v<void, operand_t<space::device, mat::dense2D<T>>>;
#else
template <typename T>
inline constexpr bool factors_on_device_v = false;   // only the host rows are registered
#endif

/// Why the device cannot hold an n x n matrix of T, or "" when it can. A
/// runtime that caps a buffer (Vulkan's maxStorageBufferRange, 128 MiB on
/// the Adreno 623) cannot run a larger operand on the device: gemv fails and
/// the factorizations would time the host, so the entry is skipped.
#if defined(MTL5_HAS_DEVICE_BACKEND)
/// R's largest buffer in bytes, or 0 when R does not cap one. R is a template
/// parameter so that a runtime without max_buffer_bytes() (CUDA, Metal, HIP)
/// still compiles: the requirement is only checked on instantiation.
template <typename R>
inline std::size_t max_buffer_bytes_of() {
    if constexpr (requires { R::max_buffer_bytes(); }) return R::max_buffer_bytes();
    else return 0;
}
#endif

template <typename T>
inline std::string too_large_for_device([[maybe_unused]] std::size_t n) {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    const std::size_t cap = max_buffer_bytes_of<rt>(), bytes = n * n * sizeof(T);
    if (cap != 0 && bytes > cap)
        return "the " + std::to_string(bytes) + "-byte matrix exceeds " + runtime_name() +
               "'s largest buffer (" + std::to_string(cap) + " bytes)";
#endif
    return {};
}

template <typename T, space S>
void add_space(registry& r, size_class cls, bool device_ok, const std::string& why_not) {
    const char* dt = dtype_name<T>();
    // binds_whole: the kernel binds its matrix in one range on the device, so
    // a matrix past the device's largest binding cannot run. gemm_col does
    // not: Vulkan runs such a product on the gemm, a block of rows at a time
    // (#1139), so its rows time that fallback.
    const auto add = [&](const char* kernel, std::size_t n, problem (*make)(std::size_t), bool binds_whole = true) {
        const std::string op = op_name(kernel, n, S);
        if (S != space::host && !device_ok) { r.skip("accel", op, dt, why_not); return; }
        if (S != space::host && binds_whole) {
            if (const std::string why = too_large_for_device<T>(n); !why.empty()) {
                r.skip("accel", op, dt, why);
                return;
            }
        }
        r.add("accel", op, dt, [make, n](size_class) { return make(n); });
    };
    for (const std::size_t n : sizes_mm(cls)) add("gemm", n, &gemm<T, S>);
    for (const std::size_t n : sizes_mv(cls)) add("gemv", n, &gemv<T, S>);
    for (const std::size_t n : sizes_mv(cls)) add("gemm_col", n, &gemm_col<T, S>, false);
    if constexpr (S == space::host || factors_on_device_v<T>) {
        for (const std::size_t n : sizes_mm(cls)) add("lu", n, &factor<T, S, false>);
        for (const std::size_t n : sizes_mm(cls)) add("cholesky", n, &factor<T, S, true>);
    } else {
        const std::string why = std::string(runtime_name()) + " has no device factorizations yet";
        for (const std::size_t n : sizes_mm(cls)) r.skip("accel", op_name("lu", n, S), dt, why);
        for (const std::size_t n : sizes_mm(cls)) r.skip("accel", op_name("cholesky", n, S), dt, why);
    }
}

#if defined(MTL5_HAS_DEVICE_BACKEND)
template <typename T>
void add_type(registry& r, size_class cls, bool available) {
    constexpr bool supported = rt::template supports<T>;
    const std::string why = !supported ? std::string(runtime_name()) + " does not compute in " + dtype_name<T>()
                                       : std::string("no ") + runtime_name() + " device";
    const bool ok = supported && available;
    add_space<T, space::host>(r, cls, ok, why);
    if constexpr (supported) {
        add_space<T, space::device>(r, cls, ok, why);
        add_space<T, space::shared>(r, cls, ok, why);
        add_space<T, space::copy>(r, cls, ok, why);
    } else {
        // The operand types do not exist for an unsupported type (the
        // allocators reject it), so these are skipped without instantiating.
        for (const space s : {space::device, space::shared, space::copy}) {
            for (const std::size_t n : sizes_mm(cls)) r.skip("accel", op_name("gemm", n, s), dtype_name<T>(), why);
            for (const std::size_t n : sizes_mv(cls)) r.skip("accel", op_name("gemv", n, s), dtype_name<T>(), why);
            for (const std::size_t n : sizes_mv(cls))
                r.skip("accel", op_name("gemm_col", n, s), dtype_name<T>(), why);
            for (const std::size_t n : sizes_mm(cls)) r.skip("accel", op_name("lu", n, s), dtype_name<T>(), why);
            for (const std::size_t n : sizes_mm(cls))
                r.skip("accel", op_name("cholesky", n, s), dtype_name<T>(), why);
        }
    }
}

/// The ids depend on the class (the sizes do), so registration takes it.
inline void register_all(registry& r, size_class cls) {
    const bool available = rt::available();
#if defined(MTL5_HAS_VULKAN) && defined(MTL5_HAS_LAPACK)
    // With LAPACK linked, Vulkan hands every order to the host by default:
    // on the Adreno 623 the GPU never caught up with OpenBLAS (#1022). The
    // device rows are for the GPU, so they time its factorizations; the host
    // rows time LAPACK.
    if constexpr (std::is_same_v<rt, runtime::vulkan>) {
        interface::vulkan::lu_gpu_min_order       = 0;
        interface::vulkan::cholesky_gpu_min_order = 0;
    }
#endif
    add_type<float>(r, cls, available);
    add_type<double>(r, cls, available);
}
#else
/// The host-only build: the host rows of every operation, size and type.
inline void register_all(registry& r, size_class cls) {
    add_space<float, space::host>(r, cls, false, "");
    add_space<double, space::host>(r, cls, false, "");
}
#endif

} // namespace mtl::bench::platform::accel

#endif // MTL5_HAS_DEVICE_BACKEND || MTL5_BENCH_ACCEL_HOST
