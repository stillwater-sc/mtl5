// MTL5 Benchmark -- thread scaling of a vendor LAPACK's factorizations (issue 1063)
//
// Times the LAPACK routines MTL5 dispatches its dense factorizations to, called
// directly on column-major buffers (no row-major transpose, no MTL5 region),
// over a grid of orders n and vendor thread counts, with dgemm as the control:
//
//   gemm      dgemm  C = A B                       2 n^3 flops
//   lu        dgetrf                               2/3 n^3
//   cholesky  dpotrf, lower                        1/3 n^3
//   qr        dgeqrf                               4/3 n^3
//   syev      dsyev, eigenvalues only, lower       4/3 n^3 (nominal)
//   svd       dgesdd, singular values only         8/3 n^3 (nominal)
//
// The flop counts are the conventional ones, so the rates compare across n and
// threads, not across operations. The vendor's thread count is set through its
// own process-wide call between cells (openblas_set_num_threads,
// MKL_Set_Num_Threads); BLIS reads BLIS_NUM_THREADS once, so a BLIS build runs
// one thread count per process (--threads with one value).
//
// Usage (MTL5_WITH_BLAS=ON and MTL5_WITH_LAPACK=ON):
//   bench_lapack_threads [--ops gemm,lu,cholesky,qr,syev,svd]
//       [--sizes 256,512,1024,2048,4096] [--threads 1,2,4,8]
//       [--reps 5] [--min-time 0.2] [--csv file] [--label text]
// Each cell reports the median of --reps timed calls; a call shorter than
// --min-time seconds is repeated inside one sample until it is not. The CSV
// is written afresh, with its header: one file per invocation, so that its
// sidecar describes every row. A label may not hold a comma, a quote or a line
// break (it is a CSV field). An empty list, or a CSV that cannot be written,
// is an error (exit 2 and 1). Console output is a table per
// operation: GFLOP/s by n (rows) and threads (columns), and the ratio of the
// last thread count to the first.
//
// With --csv the binary also writes the CSV's sidecar (<csv>.sysinfo): the
// build's keys, the vendor and its configuration, and the thread variables in
// the environment. benchmarks/run_lapack_threads.ps1 adds the run's keys
// (preflight, pinning, clock policy). pool_size is 1: no MTL5 pool runs here.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <mtl/build_info.hpp>
#include <benchmarks/harness/sidecar.hpp>

#if defined(MTL5_HAS_BLAS) && defined(MTL5_HAS_LAPACK)
#include <mtl/interface/blas.hpp>
#include <mtl/interface/lapack.hpp>
#include <mtl/interface/vendor_threads.hpp>

#if defined(MTL5_BLAS_VENDOR_OPENBLAS)
extern "C" void openblas_set_num_threads(int);
extern "C" char* openblas_get_config(void);
extern "C" char* openblas_get_corename(void);
#elif defined(MTL5_BLAS_VENDOR_MKL)
extern "C" void MKL_Set_Num_Threads(int);
#endif

namespace {

using clk = std::chrono::steady_clock;
namespace la = mtl::interface::lapack;
namespace bl = mtl::interface::blas;

std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        // The whole token, in range: atoi would read "4junk" as 4.
        char* end = nullptr;
        errno = 0;
        const long x = std::strtol(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0' || errno == ERANGE || x <= 0 || x > INT_MAX) {
            std::fprintf(stderr, "bench_lapack_threads: '%s' is not a positive integer\n", tok.c_str());
            std::exit(2);
        }
        v.push_back(static_cast<int>(x));
    }
    if (v.empty()) {
        std::fprintf(stderr, "bench_lapack_threads: '%s' needs at least one value\n", s.c_str());
        std::exit(2);
    }
    return v;
}

std::vector<std::string> parse_words(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) v.push_back(tok);
    if (v.empty()) {
        std::fprintf(stderr, "bench_lapack_threads: '%s' needs at least one value\n", s.c_str());
        std::exit(2);
    }
    return v;
}

/// Sets the vendor's thread count for the calls that follow; false when this
/// build cannot change it at run time.
bool set_vendor_threads(int t) {
#if defined(MTL5_BLAS_VENDOR_OPENBLAS)
    openblas_set_num_threads(t);
    return true;
#elif defined(MTL5_BLAS_VENDOR_MKL)
    MKL_Set_Num_Threads(t);
    return true;
#else
    (void)t;
    return false;
#endif
}

/// A deterministic n x n column-major matrix with entries in [-1, 1].
std::vector<double> general(int n, unsigned seed) {
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    std::uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
    for (double& v : a) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        v = static_cast<double>(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    }
    return a;
}

/// Symmetric, and with n on the diagonal symmetric positive definite.
std::vector<double> symmetric(int n, unsigned seed, bool spd) {
    std::vector<double> a = general(n, seed);
    const std::size_t N = static_cast<std::size_t>(n);
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t i = j + 1; i < N; ++i) a[j * N + i] = a[i * N + j];
    if (spd)
        for (std::size_t i = 0; i < N; ++i) a[i * N + i] += n;
    return a;
}

template <typename T>
std::string join(const std::vector<T>& v) {
    std::ostringstream os;
    for (std::size_t i = 0; i < v.size(); ++i) os << (i ? ";" : "") << v[i];
    return os.str();
}

double flops(const std::string& op, double n) {
    const double n3 = n * n * n;
    if (op == "gemm") return 2.0 * n3;
    if (op == "lu") return 2.0 / 3.0 * n3;
    if (op == "cholesky") return 1.0 / 3.0 * n3;
    if (op == "qr") return 4.0 / 3.0 * n3;
    if (op == "syev") return 4.0 / 3.0 * n3;
    if (op == "svd") return 8.0 / 3.0 * n3;
    return 0.0;
}

/// One operation at one order: the input, the work buffer it is copied into
/// before each call, and the call itself.
struct cell {
    std::string op;
    int n;
    std::vector<double> A0, A, B, C, tau, w, work, U, VT;
    std::vector<int> ipiv, iwork;
    int lwork = 0;

    cell(std::string op_, int n_) : op(std::move(op_)), n(n_) {
        const std::size_t N = static_cast<std::size_t>(n);
        if (op == "cholesky") A0 = symmetric(n, 103, true);
        else if (op == "syev") A0 = symmetric(n, 105, false);
        else A0 = general(n, 101);
        A = A0;
        if (op == "gemm") { B = general(n, 102); C.assign(N * N, 0.0); }
        if (op == "lu") ipiv.assign(N, 0);
        if (op == "qr") {
            tau.assign(N, 0.0);
            double q = 0; la::geqrf(n, n, A.data(), n, tau.data(), &q, -1);
            lwork = std::max(1, static_cast<int>(q)); work.assign(lwork, 0.0);
        }
        if (op == "syev") {
            w.assign(N, 0.0);
            double q = 0; la::syev('N', 'L', n, A.data(), n, w.data(), &q, -1);
            lwork = std::max(1, static_cast<int>(q)); work.assign(lwork, 0.0);
        }
        if (op == "svd") {
            w.assign(N, 0.0); iwork.assign(8 * N, 0); U.assign(1, 0.0); VT.assign(1, 0.0);
            double q = 0;
            la::gesdd('N', n, n, A.data(), n, w.data(), U.data(), 1, VT.data(), 1, &q, -1, iwork.data());
            lwork = std::max(1, static_cast<int>(q)); work.assign(lwork, 0.0);
        }
    }

    void reset() { if (op != "gemm") std::copy(A0.begin(), A0.end(), A.begin()); }

    int run() {
        switch (op[0]) {
        case 'g': bl::gemm('N', 'N', n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n); return 0;
        case 'l': return la::getrf(n, n, A.data(), n, ipiv.data());
        case 'c': return la::potrf('L', n, A.data(), n);
        case 'q': return la::geqrf(n, n, A.data(), n, tau.data(), work.data(), lwork);
        default:
            if (op == "syev") return la::syev('N', 'L', n, A.data(), n, w.data(), work.data(), lwork);
            return la::gesdd('N', n, n, A.data(), n, w.data(), U.data(), 1, VT.data(), 1,
                             work.data(), lwork, iwork.data());
        }
    }

    /// Seconds per call: the median of `reps` samples, each of enough calls to
    /// last `min_time` (the copy of A0 before each call is not timed).
    double time(int reps, double min_time) {
        reset();
        if (int info = run(); info != 0) {
            std::fprintf(stderr, "bench_lapack_threads: %s n=%d returned info=%d\n", op.c_str(), n, info);
            std::exit(1);
        }
        std::vector<double> samples;
        for (int r = 0; r < reps; ++r) {
            double busy = 0.0;
            int calls = 0;
            while (busy < min_time || calls == 0) {
                reset();
                const auto t0 = clk::now();
                run();
                busy += std::chrono::duration<double>(clk::now() - t0).count();
                ++calls;
            }
            samples.push_back(busy / calls);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
};

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> ops = {"gemm", "lu", "cholesky", "qr", "syev", "svd"};
    std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
    std::vector<int> threads = {1, 2, 4, 8};
    int reps = 5;
    double min_time = 0.2;
    std::string csv, label;
    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "bench_lapack_threads: %s needs a value\n", f); std::exit(2); }
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "--ops")) ops = parse_words(need("--ops"));
        else if (!std::strcmp(argv[i], "--sizes")) sizes = parse_ints(need("--sizes"));
        else if (!std::strcmp(argv[i], "--threads")) threads = parse_ints(need("--threads"));
        else if (!std::strcmp(argv[i], "--reps")) {
            const std::string v = need("--reps");
            const std::vector<int> r = parse_ints(v);
            if (r.size() != 1) {
                std::fprintf(stderr, "bench_lapack_threads: --reps '%s' is not one positive integer\n", v.c_str());
                return 2;
            }
            reps = r.front();
        }
        else if (!std::strcmp(argv[i], "--min-time")) {
            const std::string v = need("--min-time");
            char* end = nullptr;
            min_time = std::strtod(v.c_str(), &end);
            // inf would never be reached, and NaN never compares: a finite s >= 0 only.
            if (end == v.c_str() || *end != '\0' || !std::isfinite(min_time) || min_time < 0.0) {
                std::fprintf(stderr, "bench_lapack_threads: --min-time '%s' is not a finite number >= 0\n", v.c_str());
                return 2;
            }
        }
        else if (!std::strcmp(argv[i], "--csv")) csv = need("--csv");
        else if (!std::strcmp(argv[i], "--label")) label = need("--label");
        else {
            std::fprintf(stderr, "usage: bench_lapack_threads [--ops list] [--sizes list] [--threads list]"
                                 " [--reps k] [--min-time s] [--csv file] [--label text]\n");
            return std::strcmp(argv[i], "--help") == 0 ? 0 : 2;
        }
    }
    if (label.empty()) label = "lapack-threads";  // the CSV's label column and the sidecar's agree
    if (label.find_first_of(",\"\r\n") != std::string::npos) {
        std::fprintf(stderr, "bench_lapack_threads: --label '%s' holds a comma, a quote or a line break,"
                             " which a CSV field cannot hold unquoted\n", label.c_str());
        return 2;
    }
    for (const auto& op : ops)
        if (flops(op, 1.0) == 0.0) { std::fprintf(stderr, "bench_lapack_threads: unknown op '%s'\n", op.c_str()); return 2; }
    if (threads.size() > 1 && !set_vendor_threads(threads.front())) {
        std::fprintf(stderr, "bench_lapack_threads: this vendor's threads cannot be set at run time;"
                             " give one --threads value and set its environment variable\n");
        return 2;
    }

    const char* vendor = mtl::interface::blas_vendor();
    std::printf("vendor=%s commit=%s label=%s\n", *vendor ? vendor : "unidentified",
                mtl::build_git_commit, label.c_str());
#if defined(MTL5_BLAS_VENDOR_OPENBLAS)
    std::printf("openblas_config=%s core=%s\n", openblas_get_config(), openblas_get_corename());
#endif

    if (!csv.empty()) {
        std::ofstream si{csv + ".sysinfo"};
        if (si) {
            si << "label=" << label << "\n"
               << "benchmark=bench_lapack_threads\n";
            mtl::bench::write_build_keys(si, 1);
            si << "blas_vendor=" << vendor << "\n";
#if defined(MTL5_BLAS_VENDOR_OPENBLAS)
            si << "openblas_config=" << openblas_get_config() << "\n"
               << "openblas_core=" << openblas_get_corename() << "\n";
#endif
            si << "ops=" << join(ops) << "\n"
               << "sizes=" << join(sizes) << "\n"
               << "threads=" << join(threads) << "\n"
               << "reps=" << reps << "\n"
               << "min_time=" << min_time << "\n";
            for (const char* name : {"OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                     "BLIS_NUM_THREADS", "OPENBLAS_CORETYPE", "MKL_DYNAMIC",
                                     "MKL_ENABLE_INSTRUCTIONS"})
                if (const char* v = std::getenv(name)) si << "env_" << name << '=' << v << "\n";
            si.close();  // the writes are checked once flushed
        }
        if (si.fail()) {
            std::fprintf(stderr, "bench_lapack_threads: cannot write %s.sysinfo\n", csv.c_str());
            std::remove((csv + ".sysinfo").c_str());
            return 1;
        }
    }

    std::ofstream out;
    if (!csv.empty()) {
        out.open(csv, std::ios::trunc);
        if (!(out << "label,vendor,op,n,threads,seconds,gflops\n")) {
            std::fprintf(stderr, "bench_lapack_threads: cannot write %s\n", csv.c_str());
            std::remove((csv + ".sysinfo").c_str());  // no sidecar without its CSV
            return 1;
        }
    }

    for (const auto& op : ops) {
        std::map<std::pair<int, int>, double> rate;
        for (int n : sizes) {
            cell c(op, n);
            for (int t : threads) {
                set_vendor_threads(t);
                const double s = c.time(reps, min_time);
                const double g = flops(op, n) / s * 1e-9;
                rate[{n, t}] = g;
                if (!csv.empty()) out << label << ',' << vendor << ',' << op << ',' << n << ',' << t << ','
                             << s << ',' << g << '\n';
            }
        }
        std::printf("\n%s (GFLOP/s)\n%8s", op.c_str(), "n");
        for (int t : threads) std::printf(" %8s", ("t" + std::to_string(t)).c_str());
        std::printf(" %8s\n", ("t" + std::to_string(threads.back()) + "/t" + std::to_string(threads.front())).c_str());
        for (int n : sizes) {
            std::printf("%8d", n);
            for (int t : threads) std::printf(" %8.2f", rate[{n, t}]);
            std::printf(" %7.2fx\n", rate[{n, threads.back()}] / rate[{n, threads.front()}]);
        }
        std::fflush(stdout);
    }
    if (!csv.empty()) {
        out.close();
        if (out.fail()) {
            std::fprintf(stderr, "bench_lapack_threads: writing %s failed\n", csv.c_str());
            return 1;
        }
    }
    return 0;
}

#else
int main() {
    std::printf("bench_lapack_threads: needs MTL5_WITH_BLAS=ON and MTL5_WITH_LAPACK=ON\n");
    return 0;
}
#endif
