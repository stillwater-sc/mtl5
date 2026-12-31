// MTL5 Benchmark Suite -- Policy-based backend comparison
// Build with: cmake -B build -DMTL5_BUILD_BENCHMARKS=ON [-DMTL5_WITH_BLAS=ON ...]
// Run:        ./build/benchmarks/bench_all [--csv out.csv] [--sizes ...] [--sweep ...]
//                                          [--warmup-sizes ...]
//
// When compiled without BLAS/LAPACK, only the native backend is benchmarked.
// When compiled with BLAS/LAPACK enabled, both native and accelerated paths
// are benchmarked side-by-side in the same binary for fair comparison.
//
// Sizes can be given explicitly (--sizes) or generated as a sweep (--sweep).
// The default size set deliberately brackets powers of two with odd and
// 1.5x neighbours so a plain run measures padding / odd-size overhead.

#include <benchmarks/harness/runner.hpp>
#include <benchmarks/harness/sidecar.hpp>
#include <mtl/build_info.hpp>
#include <mtl/detail/thread_pool.hpp>
#include <mtl/simd/batch.hpp>
#include <mtl/util/system_info.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Default size sets: a mix of powers of two, their +/-1 neighbours, and 1.5x
// midpoints, so the out-of-the-box run exercises many non-power-of-2 sizes and
// exposes padding / leading-dimension overhead. Override with --sizes/--sweep.
static const std::vector<std::size_t> kDefaultBlasSizes = {
    48, 64, 65, 96, 128, 129, 192, 255, 256, 257, 384, 512, 513, 768, 1024};
static const std::vector<std::size_t> kDefaultLapackSizes = {
    48, 64, 65, 96, 128, 129, 192, 255, 256, 257, 384, 512};

// Parse an explicit comma-separated size list, e.g. "64,100,256".
static std::vector<std::size_t> parse_sizes(const char* arg) {
    std::vector<std::size_t> sizes;
    std::istringstream ss(arg);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        sizes.push_back(std::stoull(token));
    }
    if (sizes.empty()) throw std::runtime_error("empty size list");
    return sizes;
}

// Parse a sweep spec and expand it to a sorted, de-duplicated size list.
//   START:STOP:STEP    linear, inclusive    (e.g. 16:1024:16  -> 16,32,...,1024)
//   START:STOP:xFACTOR geometric, inclusive (e.g. 16:1024:x2  -> 16,32,...,1024)
// STEP / FACTOR are deliberately free-form so non-power-of-2 sweeps are easy,
// e.g. 33:1024:97 yields only odd, non-power-of-2 sizes.
static std::vector<std::size_t> parse_sweep(const std::string& spec) {
    std::vector<std::string> parts;
    std::istringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ':')) parts.push_back(tok);
    if (parts.size() != 3)
        throw std::runtime_error("sweep must be START:STOP:STEP or START:STOP:xFACTOR (got '" + spec + "')");

    const std::size_t start = std::stoull(parts[0]);
    const std::size_t stop  = std::stoull(parts[1]);
    if (start == 0) throw std::runtime_error("sweep START must be > 0");
    if (stop < start) throw std::runtime_error("sweep STOP must be >= START");

    std::set<std::size_t> uniq;
    if (!parts[2].empty() && (parts[2][0] == 'x' || parts[2][0] == 'X')) {
        const double factor = std::stod(parts[2].substr(1));
        if (factor <= 1.0) throw std::runtime_error("sweep FACTOR must be > 1");
        double n = static_cast<double>(start);
        while (static_cast<std::size_t>(n) <= stop) {
            uniq.insert(static_cast<std::size_t>(n));
            n *= factor;
        }
    } else {
        const std::size_t step = std::stoull(parts[2]);
        if (step == 0) throw std::runtime_error("sweep STEP must be > 0");
        for (std::size_t n = start; n <= stop; n += step) uniq.insert(n);
    }
    return {uniq.begin(), uniq.end()};
}

// One binary == one backend, fixed by the build flags. With no BLAS/LAPACK the
// public mtl:: ops run the generic C++ path; otherwise they dispatch. The label
// (passed via --label, default below) names this build in the output.
#if defined(MTL5_HAS_BLAS) || defined(MTL5_HAS_LAPACK)
static constexpr const char* kDefaultLabel = "blas";
#else
static constexpr const char* kDefaultLabel = "native";
#endif

static void print_build_info(const std::string& label) {
    std::cout << "MTL5 Benchmark Suite\n";
    std::cout << "====================\n";
    std::cout << "Backend (build): " << label << "  [compiled with:";
#ifdef MTL5_HAS_BLAS
    std::cout << " BLAS";
#endif
#ifdef MTL5_HAS_LAPACK
    std::cout << " LAPACK";
#endif
#ifdef MTL5_HAS_HIGHWAY
    std::cout << " Highway";
#endif
#ifdef MTL5_NATIVE_FAST_GEMM
    std::cout << " native-fast-gemm";
#endif
#if !defined(MTL5_HAS_BLAS) && !defined(MTL5_HAS_LAPACK) && !defined(MTL5_NATIVE_FAST_GEMM)
    std::cout << " generic-only";
#endif
    std::cout << " ]\n\n";

    // The facts a later reader needs to interpret an integer arm (#451 phase 4):
    // which SIMD target actually compiled, and whether that target has the int8
    // quad multiply-accumulate. AVX512F does NOT imply it -- only Highway's
    // AVX3_DL target does on x86 -- so a machine with AVX-512 can still be
    // timing the decomposition. Without this line the CSV cannot say which was
    // measured, and the number is uncheckable.
    //
    // PER PAIRING, because support is per pairing and the ISAs disagree about
    // which one they implement: `u8 x i8` is the native form on x86 and the
    // EMULATED one on a Cortex-A78, where the symmetric pairings are native. A
    // single native/decomposed token mislabels at least one arm on every
    // machine measured so far, which is exactly the kind of unrecoverable
    // provenance loss this banner exists to prevent.
    std::cout << "SIMD backend:    " << mtl::simd::backend_name()
              << "   int8 quad dot: " << mtl::simd::quad_dot_support_name() << "\n"
              << "                 u8*i8 "
              << (mtl::simd::has_native_quad_dot_v<std::uint8_t, std::int8_t>
                      ? "native" : "emulated")
              << "   i8*i8 "
              << (mtl::simd::has_native_quad_dot_v<std::int8_t, std::int8_t>
                      ? "native" : "emulated")
              << "   u8*u8 "
              << (mtl::simd::has_native_quad_dot_v<std::uint8_t, std::uint8_t>
                      ? "native" : "emulated")
              << "\n\n";

    // Self-identify the machine so the run is tagged with the hardware, OS, and
    // compiler that produced the numbers (feeds docs/benchmarks/systems.md).
    std::cout << mtl::util::to_string(mtl::util::identify()) << "\n\n";
}

static void print_usage() {
    std::cout <<
        "Usage: bench_all [options]\n"
        "  --csv <file>            Write results to CSV\n"
        "  --sizes <n,n,...>       Explicit sizes for all suites\n"
        "  --blas-sizes <n,...>    Explicit sizes for BLAS suites\n"
        "  --lapack-sizes <n,...>  Explicit sizes for LAPACK suites\n"
        "  --sweep <spec>          Generated sizes for all suites\n"
        "  --blas-sweep <spec>     Generated sizes for BLAS suites\n"
        "  --lapack-sweep <spec>   Generated sizes for LAPACK suites\n"
        "  --int-sizes <n,...>     Explicit sizes for the integer dot suite\n"
        "  --int-sweep <spec>      Generated sizes for the integer dot suite\n"
        "  --suite <name>          Suite or group to run (default: all)\n"
        "  --warmup-sizes <n,...>  Run the suite at these sizes first, unmeasured\n"
        "                          (not with gemm-rect, ewise, eig-small, null-vector)\n"
        "  --label <name>          Backend label recorded in output\n"
        "                          (default: this build's config)\n"
        "\n"
        "Sweep spec:\n"
        "  START:STOP:STEP         linear, inclusive    (e.g. 16:1024:16)\n"
        "  START:STOP:xFACTOR      geometric, inclusive (e.g. 16:1024:x2)\n"
        "  STEP/FACTOR are free-form, so odd sweeps are easy:\n"
        "    33:1024:97       -> only odd, non-power-of-2 sizes\n"
        "    250:1030:x1.01   -> dense sweep bracketing the 256/512/1024 cliffs\n"
        "\n"
        "Suites: all, blas (=l1+l2+l3), lapack,\n"
        "        l1 (dot+nrm2+axpy+scal), l2 (gemv+ger+symv+trmv+trsv), l3 (gemm+trmm+trsm+symm+syrk+syr2k),\n"
        "        gemm-rect (rectangular GEMM shapes: multi-loop 2D grid, #297),\n"
        "        ewise (element-wise vector/matrix expression sweeps, #297),\n"
        "        dot, nrm2, axpy, scal, gemv, ger, symv, trmv, trsv,\n        gemm, trmm, trsm, symm, syrk, syr2k,\n"
        "        lu, qr, cholesky, eig,\n"
        "        eig-small (n = 3..16 eigen_symmetric vs eigen_symmetric_jacobi vs svd, #564; NOT in `all`),\n"
        "        null-vector (2k x 9 / 2k x 12: null_vector vs full and thin svd vs eigensolvers on A^T A, #566; NOT in `all`),\n"
        "        int (=int-dot+int-gemv+int-gemm; NOT in `all` -- it would change existing baselines),\n"
        "        int-dot, int-gemv, int-gemm\n";
}

// The size lists the suites draw from. --sizes and --sweep set every list but
// int_dot; the per-group options set one group.
struct size_lists {
    std::vector<std::size_t> blas;
    std::vector<std::size_t> lapack;
    // The integer suite needs its own sizes: a streaming reduction has to be
    // swept by FOOTPRINT (L1 -> DRAM), which the BLAS list does not reach, and
    // an n x n gemv at those lengths would be n^2 elements.
    std::vector<std::size_t> int_dot;
    std::vector<std::size_t> gemv_int;
    // GEMM is O(n^3): a separate, shorter list so `--suite int` stays runnable.
    std::vector<std::size_t> gemm_int;
};

// Suites whose shapes are fixed in the runner: they take no size list.
static bool suite_has_fixed_shapes(const std::string& suite) {
    return suite == "gemm-rect" || suite == "ewise" || suite == "eig-small" ||
           suite == "null-vector";
}

// Run one suite (or group) into rep. Returns false for an unknown suite name.
static bool run_suite(mtl::bench::reporter& rep, const std::string& label,
                      const std::string& suite, const size_lists& s) {
    if (suite == "all") {
        mtl::bench::run_all(rep, label, s.blas, s.lapack);
    } else if (suite == "int") {
        // Deliberately NOT part of `all`: adding arms to the default run would
        // change every machine's existing CSV and break comparison with the
        // committed baselines. Ask for it.
        std::cout << "=== Integer arms (#451) ===" << std::endl;
        std::cout << "  note: a dot is bandwidth-bound at large n, where int8 moves"
                     " 1 byte/element\n        against fp64's 8. The small sizes"
                     " isolate the instruction; the large\n        ones isolate the"
                     " traffic. Read the curve, not a single ratio." << std::endl;
        mtl::bench::bench_dot_int(rep, label, s.int_dot);
        mtl::bench::bench_gemv_int(rep, label, s.gemv_int);
        mtl::bench::bench_gemm_int(rep, label, s.gemm_int);
    } else if (suite == "int-dot") {
        mtl::bench::bench_dot_int(rep, label, s.int_dot);
    } else if (suite == "int-gemv") {
        mtl::bench::bench_gemv_int(rep, label, s.gemv_int);
    } else if (suite == "int-gemm") {
        mtl::bench::bench_gemm_int(rep, label, s.gemm_int);
    } else if (suite == "blas") {
        std::cout << "=== BLAS Level 1 ===" << std::endl;
        mtl::bench::bench_dot(rep, label, s.blas);
        mtl::bench::bench_nrm2(rep, label, s.blas);
        mtl::bench::bench_axpy(rep, label, s.blas);
        mtl::bench::bench_scal(rep, label, s.blas);
        std::cout << "=== BLAS Level 2 ===" << std::endl;
        mtl::bench::bench_gemv(rep, label, s.blas);
        mtl::bench::bench_ger(rep, label, s.blas);
        mtl::bench::bench_symv(rep, label, s.blas);
        mtl::bench::bench_trmv(rep, label, s.blas);
        mtl::bench::bench_trsv(rep, label, s.blas);
        std::cout << "=== BLAS Level 3 ===" << std::endl;
        mtl::bench::bench_gemm(rep, label, s.blas);
        mtl::bench::bench_trmm(rep, label, s.blas);
        mtl::bench::bench_trsm(rep, label, s.blas);
        mtl::bench::bench_symm(rep, label, s.blas);
        mtl::bench::bench_syrk(rep, label, s.blas);
        mtl::bench::bench_syr2k(rep, label, s.blas);
    } else if (suite == "l1") {
        std::cout << "=== BLAS Level 1 ===" << std::endl;
        mtl::bench::bench_dot(rep, label, s.blas);
        mtl::bench::bench_nrm2(rep, label, s.blas);
        mtl::bench::bench_axpy(rep, label, s.blas);
        mtl::bench::bench_scal(rep, label, s.blas);
    } else if (suite == "l2") {
        std::cout << "=== BLAS Level 2 ===" << std::endl;
        mtl::bench::bench_gemv(rep, label, s.blas);
        mtl::bench::bench_ger(rep, label, s.blas);
        mtl::bench::bench_symv(rep, label, s.blas);
        mtl::bench::bench_trmv(rep, label, s.blas);
        mtl::bench::bench_trsv(rep, label, s.blas);
    } else if (suite == "l3") {
        std::cout << "=== BLAS Level 3 ===" << std::endl;
        mtl::bench::bench_gemm(rep, label, s.blas);
        mtl::bench::bench_trmm(rep, label, s.blas);
        mtl::bench::bench_trsm(rep, label, s.blas);
        mtl::bench::bench_symm(rep, label, s.blas);
        mtl::bench::bench_syrk(rep, label, s.blas);
        mtl::bench::bench_syr2k(rep, label, s.blas);
    } else if (suite == "lapack") {
        std::cout << "=== LAPACK Factorizations ===" << std::endl;
        mtl::bench::bench_lu(rep, label, s.lapack);
        mtl::bench::bench_qr(rep, label, s.lapack);
        mtl::bench::bench_cholesky(rep, label, s.lapack);
        mtl::bench::bench_eigenvalue(rep, label, s.lapack);
    } else if (suite == "dot") {
        mtl::bench::bench_dot(rep, label, s.blas);
    } else if (suite == "nrm2") {
        mtl::bench::bench_nrm2(rep, label, s.blas);
    } else if (suite == "axpy") {
        mtl::bench::bench_axpy(rep, label, s.blas);
    } else if (suite == "scal") {
        mtl::bench::bench_scal(rep, label, s.blas);
    } else if (suite == "gemv") {
        mtl::bench::bench_gemv(rep, label, s.blas);
    } else if (suite == "ger") {
        mtl::bench::bench_ger(rep, label, s.blas);
    } else if (suite == "symv") {
        mtl::bench::bench_symv(rep, label, s.blas);
    } else if (suite == "trmv") {
        mtl::bench::bench_trmv(rep, label, s.blas);
    } else if (suite == "trsv") {
        mtl::bench::bench_trsv(rep, label, s.blas);
    } else if (suite == "gemm") {
        mtl::bench::bench_gemm(rep, label, s.blas);
    } else if (suite == "gemm-rect") {
        mtl::bench::bench_gemm_rect(rep, label);
    } else if (suite == "ewise") {
        mtl::bench::bench_ewise(rep, label);
    } else if (suite == "trmm") {
        mtl::bench::bench_trmm(rep, label, s.blas);
    } else if (suite == "trsm") {
        mtl::bench::bench_trsm(rep, label, s.blas);
    } else if (suite == "symm") {
        mtl::bench::bench_symm(rep, label, s.blas);
    } else if (suite == "syrk") {
        mtl::bench::bench_syrk(rep, label, s.blas);
    } else if (suite == "syr2k") {
        mtl::bench::bench_syr2k(rep, label, s.blas);
    } else if (suite == "lu") {
        mtl::bench::bench_lu(rep, label, s.lapack);
    } else if (suite == "qr") {
        mtl::bench::bench_qr(rep, label, s.lapack);
    } else if (suite == "cholesky") {
        mtl::bench::bench_cholesky(rep, label, s.lapack);
    } else if (suite == "eig") {
        mtl::bench::bench_eigenvalue(rep, label, s.lapack);
    } else if (suite == "eig-small") {
        mtl::bench::bench_eigen_small(rep, label);
    } else if (suite == "null-vector") {
        mtl::bench::bench_null_vector(rep, label);
    } else {
        return false;
    }
    return true;
}

int main(int argc, char* argv[]) {
    size_lists sizes{kDefaultBlasSizes, kDefaultLapackSizes, mtl::bench::kDefaultIntSizes,
                     kDefaultBlasSizes, {128, 256, 512, 1024}};
    // --warmup-sizes (issue 1210): sizes to run the suite at first, unmeasured.
    std::vector<std::size_t> warmup_sizes;
    std::string csv_path;
    std::string suite = "all";
    std::string label = kDefaultLabel;

    try {
        for (int i = 1; i < argc; ++i) {
            auto need_arg = [&](const char* opt) -> const char* {
                if (i + 1 >= argc) throw std::runtime_error(std::string(opt) + " requires an argument");
                return argv[++i];
            };
            if (std::strcmp(argv[i], "--csv") == 0) {
                csv_path = need_arg("--csv");
            } else if (std::strcmp(argv[i], "--sizes") == 0) {
                sizes.blas = sizes.lapack = sizes.gemv_int = sizes.gemm_int = parse_sizes(need_arg("--sizes"));
            } else if (std::strcmp(argv[i], "--blas-sizes") == 0) {
                sizes.blas = sizes.gemv_int = parse_sizes(need_arg("--blas-sizes"));
            } else if (std::strcmp(argv[i], "--lapack-sizes") == 0) {
                sizes.lapack = parse_sizes(need_arg("--lapack-sizes"));
            } else if (std::strcmp(argv[i], "--sweep") == 0) {
                sizes.blas = sizes.lapack = sizes.gemv_int = sizes.gemm_int = parse_sweep(need_arg("--sweep"));
            } else if (std::strcmp(argv[i], "--blas-sweep") == 0) {
                sizes.blas = sizes.gemv_int = parse_sweep(need_arg("--blas-sweep"));
            } else if (std::strcmp(argv[i], "--lapack-sweep") == 0) {
                sizes.lapack = parse_sweep(need_arg("--lapack-sweep"));
            } else if (std::strcmp(argv[i], "--int-sizes") == 0) {
                sizes.int_dot = parse_sizes(need_arg("--int-sizes"));
            } else if (std::strcmp(argv[i], "--int-sweep") == 0) {
                sizes.int_dot = parse_sweep(need_arg("--int-sweep"));
            } else if (std::strcmp(argv[i], "--warmup-sizes") == 0) {
                warmup_sizes = parse_sizes(need_arg("--warmup-sizes"));
            } else if (std::strcmp(argv[i], "--suite") == 0) {
                suite = need_arg("--suite");
            } else if (std::strcmp(argv[i], "--label") == 0) {
                label = need_arg("--label");
            } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
                print_usage();
                return 0;
            } else {
                throw std::runtime_error(std::string("unknown option: ") + argv[i]);
            }
        }
        if (!warmup_sizes.empty() && suite_has_fixed_shapes(suite))
            throw std::runtime_error("--warmup-sizes does not apply to suite " + suite +
                                     ": its shapes are fixed");
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n\n";
        print_usage();
        return 1;
    }

    print_build_info(label);

    // The unmeasured warm-up (issue 1210). The first size a fresh process
    // measures pays for its start: the thread pool's first wake-ups, the first
    // touch of the allocator's pages and of per-thread workspaces, and the
    // clocks ramping up. Three warm-up calls do not cover that on the i7, so a
    // multi-threaded GEMM at the first size read 3-6% low. Running the whole
    // suite at the warm-up sizes into a discarded reporter moves that cost out
    // of the measurement without changing how the measured sizes are timed.
    // Every size list takes the warm-up sizes, so every arm of the suite warms
    // up, the same way for every backend.
    if (!warmup_sizes.empty()) {
        std::cout << "=== Warm-up (not measured) ===" << std::endl;
        mtl::bench::reporter discard;
        size_lists w{warmup_sizes, warmup_sizes, warmup_sizes, warmup_sizes, warmup_sizes};
        if (!run_suite(discard, label, suite, w)) {
            std::cerr << "Unknown suite: " << suite << "\n\n";
            print_usage();
            return 1;
        }
        std::cout << "=== Measured ===" << std::endl;
    }

    mtl::bench::reporter rep;
    if (!run_suite(rep, label, suite, sizes)) {
        std::cerr << "Unknown suite: " << suite << "\n\n";
        print_usage();
        return 1;
    }

    rep.print_table();

    if (!csv_path.empty()) {
        rep.write_csv(csv_path);
        // Write a machine-parseable companion tag beside the CSV so each result
        // set records the exact system it was produced on (key=value lines).
        //
        // PROVENANCE (#442): what CODE and what BUILD produced these numbers, not
        // just what machine. This binary emitted only `label` plus the machine
        // identity for a long time, while bench_blocking_ab emitted the build
        // fields -- so every CSV from the integer suite, including the four-machine
        // data the VNNI conclusions rest on, could not be traced to a commit or a
        // compiler flag. That is the exact failure #442 was written to prevent, and
        // its own text names the precedent: the Zen 4 run was AVX2 when AVX-512 was
        // intended and nothing in the data could say so.
        //
        // `cxx_flags` matters most of the four. It is the build's EFFECT rather
        // than its intent -- MTL5_NATIVE_ARCH adds -march=native through
        // target_compile_options and appears in no CMAKE_CXX_FLAGS variable -- and
        // it decides the SIMD width that every blocking parameter divides by.
        const std::string sysinfo_path = csv_path + ".sysinfo";
        if (std::ofstream si_out{sysinfo_path}) {
            si_out << "label=" << label << "\n";
            // Provenance: which sizes ran unmeasured first, or none.
            si_out << "warmup_sizes=";
            if (warmup_sizes.empty()) si_out << "none";
            for (std::size_t k = 0; k < warmup_sizes.size(); ++k)
                si_out << (k ? "," : "") << warmup_sizes[k];
            si_out << "\n";
            mtl::bench::write_build_keys(si_out, mtl::detail::thread_pool::instance().size());
        }
    }

    return 0;
}
