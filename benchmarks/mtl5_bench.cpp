// mtl5_bench -- the platform benchmark (#721).
//
// One binary that characterizes a machine's linear-algebra capability as MTL5
// sees it, the same way on every machine: probe the machine's ceilings (FMA
// peak, triad bandwidth), run every registered operation at a fixed problem
// size, check every result, and report each rate as a percentage of the
// roofline for that operation's arithmetic intensity.
//
//   mtl5_bench [--class small|medium|large] [--json out.json] [--label name]
//              [--filter substr] [--list]
//   mtl5_bench --count area/op/dtype [--class small|medium|large]
//
// --count runs ONE entry once, untimed, for an instruction counter: setup()
// and a warm-up run, setup() again, then run() inside
// mtl5_bench_counted_region(), and check(). Under
//   valgrind --tool=callgrind --toggle-collect=mtl5_bench_counted_region
// only that call is counted, so setup, the warm-up and the check are not.
// No probes and no output files. Default class: small. It is what the
// instruction-count gate runs (benchmarks/regression/, #944). The line it
// prints says whether MTL5_ENABLE_BLOCKING_OVERRIDE is compiled in: the gate
// pins the GEMM blocking through it, so its counts do not depend on the
// runner's caches.
//
// --json writes the results and, beside them, out.json.sysinfo: the machine,
// the build (commit, flags, SIMD target) and the thread count, the same
// provenance keys bench_all writes (#442), so benchmarks/check_sidecars.sh can
// hold a committed result to it.
//
// Exit status: 0 if every check passed, 1 if any check failed, an entry threw,
// or the JSON or its sidecar could not be written; 2 on a usage error. A
// failed check prints FAIL in place of the rate's verdict and still reports
// the timing, so a fast wrong kernel is visible.
//
// The build is the backend (benchmarks/README.md): build this binary once per
// configuration -- native, native-fast, BLAS -- and run each.

#include <benchmarks/platform/entries_accel.hpp>
#include <benchmarks/platform/entries_blas.hpp>
#include <benchmarks/platform/entries_dense.hpp>
#include <benchmarks/platform/entries_direct.hpp>
#include <benchmarks/platform/entries_sparse.hpp>
#include <benchmarks/platform/entries_iterative.hpp>
#include <benchmarks/platform/entries_mixed.hpp>
#include <benchmarks/platform/probes.hpp>
#include <benchmarks/platform/registry.hpp>
#include <benchmarks/platform/run.hpp>

#include <mtl/build_info.hpp>
#include <mtl/detail/thread_pool.hpp>
#include <mtl/interface/vendor_threads.hpp>
#include <mtl/simd/batch.hpp>
#include <mtl/util/system_info.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace bp = mtl::bench::platform;

namespace {

// A device build is named by its runtime (#1034): its accel entries are what
// it is run for, whatever host library it also links.
#if defined(MTL5_HAS_DEVICE_BACKEND)
constexpr const char* kDefaultLabel = bp::accel::rt::name;
#elif defined(MTL5_BENCH_ACCEL_HOST)
// The host-only accel build (issue 1034): the reference for other machines' GPUs.
constexpr const char* kDefaultLabel = "cpu";
#elif defined(MTL5_HAS_BLAS)
constexpr const char* kDefaultLabel = "blas";
#elif defined(MTL5_NATIVE_FAST_GEMM) && defined(MTL5_HAS_HIGHWAY)
constexpr const char* kDefaultLabel = "native-fast";
#else
constexpr const char* kDefaultLabel = "native";
#endif

void usage(std::ostream& os) {
    os << "usage: mtl5_bench [--class small|medium|large] [--json FILE] [--card FILE]\n"
          "                  [--label NAME] [--machine NAME] [--filter SUBSTR] [--samples] [--list]\n"
          "  --class    problem sizes (default: medium)\n"
          "  --json     write results to FILE and provenance to FILE.sysinfo\n"
          "  --card     write a markdown capability card to FILE\n"
          "  --label    build label recorded in the output (default: from the build)\n"
          "  --machine  machine name for the card and the records (default: the CPU brand)\n"
          "  --baseline FILE.json from the same build at fewer threads (normally 1):\n"
          "             report each entry's speedup and parallel efficiency against it\n"
          "  --filter   run only entries whose area/op/dtype contains SUBSTR\n"
          "  --samples  also write each result's sorted timed samples (samples_s) to the JSON\n"
          "  --list     print the registered entries and exit\n"
          "       mtl5_bench --count AREA/OP/DTYPE [--class small|medium|large]\n"
          "  --count    run that one entry once, untimed, for an instruction counter\n"
          "             (callgrind --toggle-collect=mtl5_bench_counted_region); default class small\n";
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
        case '"':  o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n";  break;
        case '\t': o += "\\t";  break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                o += buf;
            } else {
                o += c;
            }
        }
    }
    return o;
}

/// JSON numbers cannot be inf or nan.
std::string num(double v) {
    if (!(v == v) || v > 1e300 || v < -1e300) return "null";
    std::ostringstream os;
    os << std::setprecision(6) << v;
    return os.str();
}

std::string id_of(const bp::entry& e) { return e.area + "/" + e.op + "/" + e.dtype; }

} // namespace

/// The one call `--count` measures. extern "C" and never inlined, so that
/// callgrind's --toggle-collect can name it exactly; the asm barrier keeps the
/// compiler from treating it as pure. Everything run() does is counted,
/// whatever it inlines or calls.
extern "C"
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void mtl5_bench_counted_region(const std::function<void()>& run) {
    run();
#if !defined(_MSC_VER)
    __asm__ __volatile__("" ::: "memory");
#endif
}

namespace {

/// --count: one entry, run once, untimed. 0 if its check passed, 1 if not.
int count_entry(const bp::entry& e, bp::size_class cls) {
    try {
        bp::problem p = e.make(cls);
        p.setup(); p.run();      // warm-up: lazy initialization is not counted
        p.setup();
        mtl5_bench_counted_region(p.run);
        const bp::check_result c = p.check();
        std::cout << "count " << id_of(e) << " " << p.shape << " class=" << bp::to_string(cls)
                  << " check=" << (c.ok ? "ok" : "FAIL") << " error=" << c.error
                  << " tolerance=" << c.tolerance
#if defined(MTL5_ENABLE_BLOCKING_OVERRIDE)
                  << " blocking_override=on"
#else
                  << " blocking_override=off"
#endif
                  << "\n";
        return c.ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "count " << id_of(e) << " threw: " << ex.what() << "\n";
        return 1;
    }
}

/// A --baseline run: its thread count and each entry's median, read back from
/// the JSON this program writes (its own format, so a small scanner suffices).
struct baseline {
    unsigned threads = 0;
    std::string cls;   // the size class it ran at: medians compare only within one
    std::map<std::string, double> median;   // "area/op/dtype" -> seconds
};

std::string json_string_after(const std::string& s, const std::string& key, std::size_t& pos) {
    const std::string k = "\"" + key + "\": \"";
    const std::size_t a = s.find(k, pos);
    if (a == std::string::npos) return {};
    const std::size_t b = s.find('"', a + k.size());
    pos = b;
    return s.substr(a + k.size(), b - a - k.size());
}

bool read_baseline(const std::string& path, baseline& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    const std::size_t t = s.find("\"threads\": ");
    if (t == std::string::npos) return false;
    out.threads = static_cast<unsigned>(std::strtoul(s.c_str() + t + 11, nullptr, 10));
    std::size_t cp = 0;
    out.cls = json_string_after(s, "class", cp);
    std::size_t pos = s.find("\"results\"");
    while (pos != std::string::npos) {
        const std::size_t start = s.find("{\"area\": \"", pos);
        if (start == std::string::npos) break;
        pos = start;
        const std::string area = json_string_after(s, "area", pos);
        const std::string op = json_string_after(s, "op", pos);
        const std::string dtype = json_string_after(s, "dtype", pos);
        const std::size_t m = s.find("\"median_s\": ", pos);
        if (m == std::string::npos) break;
        const double v = std::strtod(s.c_str() + m + 12, nullptr);   // "null" parses as 0
        if (v > 0.0) out.median[area + "/" + op + "/" + dtype] = v;
        pos = m;
    }
    return out.threads > 0;
}

/// The detected BLAS vendor's thread count for a call made outside an MTL5
/// region, as text: "0" without a vendor, else the count, or `unknown` when
/// the vendor can't say. BLIS reports -1 when its per-loop ways
/// (BLIS_JC_NT, ...) are set instead of one total; that is not a count, so
/// the JSON gets null and the sidecar and banner "unknown" (#754).
std::string blas_vendor_threads_text(const char* unknown) {
    const int t = mtl::interface::blas_vendor_threads();
    if (*mtl::interface::blas_vendor() && t < 1) return unknown;
    return std::to_string(t);
}

/// Returns false if the file could not be opened or a write failed.
bool write_json(const std::string& path, const std::string& label, const std::string& machine,
                bp::size_class cls, const bp::probe_results& pr, const std::vector<bp::record>& rs,
                const std::vector<bp::skipped_entry>& skipped) {
    std::ofstream os(path);
    if (!os) return false;
    os << "{\n"
       << "  \"schema\": \"mtl5-bench/1\",\n"
       << "  \"label\": \"" << json_escape(label) << "\",\n"
       << "  \"machine\": \"" << json_escape(machine) << "\",\n"
       << "  \"class\": \"" << bp::to_string(cls) << "\",\n"
       << "  \"simd_backend\": \"" << json_escape(mtl::simd::backend_name()) << "\",\n"
       << "  \"probes\": {\n"
       << "    \"threads\": " << pr.threads << ",\n"
       << "    \"blas_vendor\": \"" << json_escape(mtl::interface::blas_vendor()) << "\",\n"
       << "    \"blas_vendor_threads\": " << blas_vendor_threads_text("null") << ",\n"
       << "    \"fma_peak_f64_gflops\": " << num(pr.fma_peak_f64_gflops) << ",\n"
       << "    \"fma_peak_f32_gflops\": " << num(pr.fma_peak_f32_gflops) << ",\n"
       << "    \"build_fma_peak_f64_gflops\": " << num(pr.build_fma_peak_f64_gflops) << ",\n"
       << "    \"build_fma_peak_f32_gflops\": " << num(pr.build_fma_peak_f32_gflops) << ",\n"
       << "    \"hw_fma_isa\": \"" << json_escape(pr.hw_isa) << "\",\n"
       << "    \"hw_fma_peak_f64_gflops\": " << num(pr.hw_fma_peak_f64_gflops) << ",\n"
       << "    \"hw_fma_peak_f32_gflops\": " << num(pr.hw_fma_peak_f32_gflops) << ",\n"
       << "    \"triad_gbytes_per_s\": " << num(pr.triad_gbytes_per_s) << ",\n"
       << "    \"read_gbytes_per_s\": " << num(pr.read_gbytes_per_s) << ",\n"
       << "    \"update_gbytes_per_s\": " << num(pr.update_gbytes_per_s) << ",\n"
       << "    \"bandwidth_gbytes_per_s\": " << num(pr.bandwidth_gbytes_per_s()) << ",\n"
       << "    \"triad_array_bytes\": " << pr.triad_array_bytes << ",\n"
       << "    \"last_level_cache_bytes\": " << bp::last_level_cache_bytes() << "\n"
       << "  },\n"
       << "  \"results\": [\n";
    for (std::size_t i = 0; i < rs.size(); ++i) {
        const auto& r = rs[i];
        os << "    {\"area\": \"" << json_escape(r.area) << "\", \"op\": \"" << json_escape(r.op)
           << "\", \"dtype\": \"" << json_escape(r.dtype) << "\", \"shape\": \"" << json_escape(r.shape)
           << "\", \"version\": " << r.version
           << ",\n     \"median_s\": " << num(r.median_s) << ", \"min_s\": " << num(r.min_s)
           << ", \"samples\": " << r.samples
           << ", \"p10_s\": " << num(r.p10_s) << ", \"p25_s\": " << num(r.p25_s)
           << ", \"p75_s\": " << num(r.p75_s) << ", \"p90_s\": " << num(r.p90_s)
           << ", \"max_s\": " << num(r.max_s)
           << ", \"flops\": " << num(r.flops) << ", \"bytes\": " << num(r.bytes)
           << ",\n     \"gflops\": " << num(r.gflops) << ", \"gbytes_per_s\": " << num(r.gbytes_per_s)
           << ", \"roofline_gflops\": " << num(r.roofline_gflops)
           << ", \"roofline_pct\": " << (r.no_roofline() ? std::string("null") : num(r.roofline_pct))
           << ", \"cache_resident\": " << (r.cache_resident ? "true" : "false")
           << ", \"suspect_model\": " << (r.suspect_model ? "true" : "false")
           << ", \"speedup\": " << num(r.speedup) << ", \"efficiency\": " << num(r.efficiency)
           << ",\n     \"check\": {\"ok\": " << (r.check.ok ? "true" : "false")
           << ", \"error\": " << num(r.check.error) << ", \"tolerance\": " << num(r.check.tolerance)
           << ", \"metric\": \"" << json_escape(r.check.what) << "\"}";
        if (!r.error.empty()) os << ", \"exception\": \"" << json_escape(r.error) << "\"";
        if (!r.sorted_samples.empty()) {
            os << ",\n     \"samples_s\": [";
            for (std::size_t k = 0; k < r.sorted_samples.size(); ++k)
                os << (k ? ", " : "") << num(r.sorted_samples[k]);
            os << "]";
        }
        os << "}" << (i + 1 < rs.size() ? "," : "") << "\n";
    }
    os << "  ],\n  \"skipped\": [";
    for (std::size_t i = 0; i < skipped.size(); ++i) {
        const auto& k = skipped[i];
        os << (i ? ",\n" : "\n") << "    {\"area\": \"" << json_escape(k.area) << "\", \"op\": \""
           << json_escape(k.op) << "\", \"dtype\": \"" << json_escape(k.dtype) << "\", \"reason\": \""
           << json_escape(k.reason) << "\"}";
    }
    os << (skipped.empty() ? "]\n}\n" : "\n  ]\n}\n");
    os.flush();
    return static_cast<bool>(os);
}

/// Returns false if the file could not be opened or a write failed.
bool write_sidecar(const std::string& path, const std::string& label, const std::string& machine,
                   bp::size_class cls, const bp::probe_results& pr) {
    std::ofstream si(path);
    if (!si) return false;
    si << "label=" << label << "\n"
       << "machine=" << machine << "\n"
       << "benchmark=mtl5_bench\n"
       << "class=" << bp::to_string(cls) << "\n"
       << mtl::util::to_keyvals(mtl::util::identify())
       << "simd_backend=" << mtl::simd::backend_name() << "\n"
       << "git_commit=" << mtl::build_git_commit << "\n"
       << "git_dirty=" << mtl::build_git_dirty << "\n"
       << "cxx_flags=" << mtl::build_cxx_flags << "\n"
       << "cmake_build_type=" << mtl::build_cmake_type << "\n"
       << "pool_size=" << pr.threads << "\n"
       << "blas_vendor=" << mtl::interface::blas_vendor() << "\n"
       << "blas_vendor_threads=" << blas_vendor_threads_text("unknown") << "\n"
#if defined(MTL5_BENCH_HAS_ACCEL)
       << "accel_runtime=" << bp::accel::runtime_name() << "\n"
       << "accel_device=" << bp::accel::device_name() << "\n"
       << "accel_toolkit=" << bp::accel::toolkit() << "\n"
       << "accel_host_library=" << bp::accel::host_library() << "\n"
#endif
       ;
    si.flush();
    return static_cast<bool>(si);
}

/// A string as a markdown table cell: `|` escaped, so a shape such as
/// "|v| <= 15" stays in one cell instead of adding two columns (#758).
std::string md_cell(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        if (ch == '|') out += "\\|";
        else out += ch;
    }
    return out;
}

/// Median of a sorted, non-empty list.
double median_sorted(const std::vector<double>& v) {
    const auto n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// A markdown capability card: one run's machine, build, ceilings and results,
/// in the form docs/benchmarks/systems.md publishes. Area rows are grouped and
/// summarized (median and best %roof), so a reader sees where the build reaches
/// the machine and where it does not without reading every row.
bool write_card(const std::string& path, const std::string& label, const std::string& machine,
                bp::size_class cls, const bp::probe_results& pr, const std::vector<bp::record>& rs,
                const std::vector<bp::skipped_entry>& skipped) {
    std::ofstream md(path);
    if (!md) return false;
    const auto si = mtl::util::identify();
    md << std::fixed;
    md << "## " << machine << " -- " << md_cell(label) << ", " << pr.threads
       << (pr.threads == 1 ? " thread" : " threads") << ", class " << bp::to_string(cls) << "\n\n"
       << "| | |\n|---|---|\n"
       << "| CPU | " << md_cell(si.cpu.brand.empty() ? "unknown" : si.cpu.brand) << " (" << si.cpu.arch
       << ", " << si.cpu.logical_cores << " logical cores) |\n"
       << "| OS | " << md_cell(si.os.name + " " + si.os.version) << " |\n"
       << "| compiler | " << md_cell(si.compiler.name + " " + si.compiler.version) << " |\n"
       << "| build | `" << mtl::build_cxx_flags << "`, SIMD " << mtl::simd::backend_name() << " |\n"
       << "| commit | `" << mtl::build_git_commit << "`" << (std::string(mtl::build_git_dirty) == "1" ? " (dirty)" : "")
       << " |\n" << std::setprecision(1)
       << "| FMA peak (ceiling) | f64 " << pr.fma_peak_f64_gflops << " GFLOP/s, f32 " << pr.fma_peak_f32_gflops
       << " GFLOP/s |\n"
       << "| ... hardware, " << pr.hw_isa << " | f64 " << pr.hw_fma_peak_f64_gflops << ", f32 "
       << pr.hw_fma_peak_f32_gflops << " GFLOP/s |\n"
       << "| ... this build, " << mtl::simd::backend_name() << " | f64 " << pr.build_fma_peak_f64_gflops
       << ", f32 " << pr.build_fma_peak_f32_gflops << " GFLOP/s |\n"
       << "| bandwidth | read " << pr.read_gbytes_per_s << ", update " << pr.update_gbytes_per_s
       << ", triad " << pr.triad_gbytes_per_s << " GB/s (ceiling " << pr.bandwidth_gbytes_per_s() << ") |\n"
       << "| last-level cache | " << (bp::last_level_cache_bytes() >> 20) << " MiB |\n\n";

    // Per-area summary.
    bool scaled = false;
    for (const auto& r : rs) scaled |= r.speedup == r.speedup;
    md << "| area | entries | median %roof | best %roof | failed checks |"
       << (scaled ? " median parallel efficiency |\n|---|---:|---:|---:|---:|---:|\n" : "\n|---|---:|---:|---:|---:|\n");
    std::vector<std::string> areas;
    for (const auto& r : rs)
        if (std::find(areas.begin(), areas.end(), r.area) == areas.end()) areas.push_back(r.area);
    for (const auto& a : areas) {
        std::vector<double> pct, eff;
        int failed = 0;
        std::size_t entries = 0;
        for (const auto& r : rs)
            if (r.area == a) {
                if (!r.no_roofline()) pct.push_back(r.roofline_pct);
                if (r.efficiency == r.efficiency) eff.push_back(r.efficiency);
                ++entries;
                failed += !(r.check.ok && r.error.empty());
            }
        std::sort(pct.begin(), pct.end());
        md << "| " << md_cell(a) << " | " << entries << " | " << std::setprecision(0);
        if (pct.empty()) md << "n/a | n/a";
        else md << median_sorted(pct) << "% | " << pct.back() << "%";
        md << " | " << failed << " |";
        if (scaled) {
            std::sort(eff.begin(), eff.end());
            if (eff.empty()) md << " n/a |";
            else md << " " << median_sorted(eff) * 100.0 << "% |";
        }
        md << "\n";
    }

    md << "\n| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |"
       << (scaled ? " speedup (efficiency) |\n|---|---|---|---|---:|---:|---:|---:|---|---:|\n"
                  : "\n|---|---|---|---|---:|---:|---:|---:|---|\n");
    bool any_cached = false, any_suspect = false;
    for (const auto& r : rs) {
        const bool ok = r.check.ok && r.error.empty();
        any_cached |= r.cache_resident;
        any_suspect |= r.suspect_model;
        md << "| " << md_cell(r.area) << " | " << md_cell(r.op) << " | " << md_cell(r.dtype) << " | " << md_cell(r.shape) << " | "
           << std::setprecision(3) << r.median_s * 1e3 << " ms | " << std::setprecision(2) << r.gflops
           << " | " << r.gbytes_per_s << " | " << std::setprecision(0);
        if (r.no_roofline()) md << "n/a";
        else md << r.roofline_pct << "%" << (r.cache_resident ? "\\*" : r.suspect_model ? " !" : "");
        md << " | " << (ok ? "ok" : "**FAIL**") << " |";
        if (scaled) {
            if (r.speedup == r.speedup)
                md << " " << std::setprecision(1) << r.speedup << "x (" << std::setprecision(0)
                   << r.efficiency * 100.0 << "%) |";
            else md << " n/a |";
        }
        md << "\n";
    }
    if (any_cached)
        md << "\n\\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.\n";
    if (any_suspect)
        md << "\n! more than " << std::setprecision(0) << bp::kSuspectRooflinePct
           << "% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.\n";
    if (!skipped.empty()) {
        // One line per reason, so twenty reference entries missing one
        // library read as one fact, not twenty rows.
        md << "\nSkipped in this build:\n\n";
        std::vector<std::string> reasons;
        for (const auto& k : skipped)
            if (std::find(reasons.begin(), reasons.end(), k.reason) == reasons.end()) reasons.push_back(k.reason);
        for (const auto& why : reasons) {
            md << "- " << md_cell(why) << ":";
            const char* sep = " ";
            for (const auto& k : skipped)
                if (k.reason == why) { md << sep << "`" << k.area << "/" << k.op << "/" << k.dtype << "`"; sep = ", "; }
            md << "\n";
        }
    }
    md << "\n";
    md.flush();
    return static_cast<bool>(md);
}

} // namespace

int main(int argc, char** argv) {
    bp::size_class cls = bp::size_class::medium;
    bool class_given = false;
    std::string json_path, card_path, filter, machine, baseline_path, count_id, label = kDefaultLabel;
    bool list = false, keep_samples = false;
    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::cerr << flag << " needs a value\n"; usage(std::cerr); std::exit(2); }
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "--class")) {
            const std::string c = need("--class");
            class_given = true;
            if (c == "small") cls = bp::size_class::small;
            else if (c == "medium") cls = bp::size_class::medium;
            else if (c == "large") cls = bp::size_class::large;
            else { std::cerr << "unknown class '" << c << "'\n"; usage(std::cerr); return 2; }
        } else if (!std::strcmp(argv[i], "--json"))   json_path = need("--json");
        else if (!std::strcmp(argv[i], "--card"))   card_path = need("--card");
        else if (!std::strcmp(argv[i], "--label"))  label = need("--label");
        else if (!std::strcmp(argv[i], "--machine")) machine = need("--machine");
        else if (!std::strcmp(argv[i], "--baseline")) baseline_path = need("--baseline");
        else if (!std::strcmp(argv[i], "--filter")) filter = need("--filter");
        else if (!std::strcmp(argv[i], "--list"))   list = true;
        else if (!std::strcmp(argv[i], "--samples")) keep_samples = true;
        else if (!std::strcmp(argv[i], "--count"))  count_id = need("--count");
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { usage(std::cout); return 0; }
        else { std::cerr << "unknown argument '" << argv[i] << "'\n"; usage(std::cerr); return 2; }
    }

    bp::registry reg;
    bp::blas::register_all(reg);
    bp::dense::register_all(reg);
    bp::sparse_entries::register_all(reg);
    bp::direct_entries::register_all(reg);
    bp::iterative::register_all(reg);
    bp::mixed::register_all(reg);
#if defined(MTL5_BENCH_HAS_ACCEL)
    // The accel ids carry their sizes, which depend on the class: register for
    // the class this invocation measures (--count defaults to small).
    bp::accel::register_all(reg, class_given || count_id.empty() ? cls : bp::size_class::small);
#endif

    if (!count_id.empty()) {
        for (const auto& e : reg.entries())
            if (id_of(e) == count_id) return count_entry(e, class_given ? cls : bp::size_class::small);
        std::cerr << "no entry is named '" << count_id << "' (see --list)\n";
        return 2;
    }

    std::vector<const bp::entry*> selected;
    for (const auto& e : reg.entries())
        if (filter.empty() || id_of(e).find(filter) != std::string::npos) selected.push_back(&e);

    std::vector<bp::skipped_entry> skipped;
    for (const auto& k : reg.skipped())
        if (filter.empty() || (k.area + "/" + k.op + "/" + k.dtype).find(filter) != std::string::npos)
            skipped.push_back(k);

    if (list) {
        for (const auto* e : selected) std::cout << id_of(*e) << "\n";
        return 0;
    }
    // A filter that matches only skipped entries (f64 on Vulkan, a matrix over
    // the device's largest buffer) still runs, so the skips and their reasons
    // are printed and written; only a filter that matches nothing is an error.
    if (selected.empty() && skipped.empty()) { std::cerr << "no entry matches '" << filter << "'\n"; return 2; }

    if (machine.empty()) {
        machine = mtl::util::identify().cpu.brand;
        if (machine.empty()) machine = "unknown machine";
    }
    const unsigned threads = static_cast<unsigned>(mtl::detail::thread_pool::instance().size());
    baseline base;
    if (!baseline_path.empty()) {
        if (!read_baseline(baseline_path, base)) {
            std::cerr << "error: could not read a baseline from " << baseline_path << "\n";
            return 2;
        }
        if (base.cls != bp::to_string(cls)) {
            // Different problem sizes: a "speedup" would compare unrelated work.
            std::cerr << "error: baseline " << baseline_path << " is class '" << base.cls << "', this run is '"
                      << bp::to_string(cls) << "'\n";
            return 2;
        }
        if (base.threads == threads) {
            std::cerr << "warning: baseline " << baseline_path << " ran at the same thread count (" << threads
                      << "); scaling is not reported\n";
            base.median.clear();
        }
    }
    std::cout << "mtl5_bench  label=" << label << "  class=" << bp::to_string(cls)
              << "  simd=" << mtl::simd::backend_name() << "  threads=" << threads
              << (*mtl::interface::blas_vendor() ? std::string("  ") + mtl::interface::blas_vendor() +
                                                         "_threads=" +
                                                         blas_vendor_threads_text("unknown")
                                                   : std::string())
              << "  commit=" << mtl::build_git_commit << "\n\n";

    std::cout << "probing the machine..." << std::flush;
    const bp::probe_results pr = bp::run_probes(threads);
    std::cout << "\r" << std::fixed << std::setprecision(1)
              << "probe  fma peak f64 " << std::setw(8) << pr.fma_peak_f64_gflops << " GFLOP/s"
              << "   (hardware " << pr.hw_isa << " " << pr.hw_fma_peak_f64_gflops
              << ", this build " << pr.build_fma_peak_f64_gflops << ")\n"
              << "probe  fma peak f32 " << std::setw(8) << pr.fma_peak_f32_gflops << " GFLOP/s"
              << "   (hardware " << pr.hw_isa << " " << pr.hw_fma_peak_f32_gflops
              << ", this build " << pr.build_fma_peak_f32_gflops << ")\n"
              << "probe  read         " << std::setw(8) << pr.read_gbytes_per_s << " GB/s\n"
              << "probe  update       " << std::setw(8) << pr.update_gbytes_per_s << " GB/s\n"
              << "probe  triad        " << std::setw(8) << pr.triad_gbytes_per_s << " GB/s  ("
              << (pr.triad_array_bytes >> 20) << " MiB arrays)\n\n";

    std::cout << std::left << std::setw(12) << "area" << std::setw(26) << "op" << std::setw(8) << "type"
              << std::setw(30) << "shape" << std::right << std::setw(11) << "median"
              << std::setw(11) << "GFLOP/s" << std::setw(10) << "GB/s" << std::setw(9) << "%roof"
              << "  check\n";

    std::vector<bp::record> results;
    int failures = 0;
    for (const auto* e : selected) {
        bp::record r = bp::run_entry(*e, cls, pr, keep_samples);
        if (const auto it = base.median.find(id_of(*e)); it != base.median.end() && r.median_s > 0.0) {
            r.speedup = it->second / r.median_s;
            r.efficiency = r.speedup / (double(threads) / double(base.threads));
        }
        const bool ok = r.check.ok && r.error.empty();
        failures += !ok;
        std::ostringstream t;
        t << std::fixed << std::setprecision(r.median_s < 1e-3 ? 1 : 2)
          << (r.median_s < 1e-3 ? r.median_s * 1e6 : r.median_s * 1e3) << (r.median_s < 1e-3 ? "us" : "ms");
        std::cout << std::left << std::setw(12) << r.area << std::setw(26) << r.op << std::setw(8) << r.dtype
                  << std::setw(30) << r.shape << std::right << std::setw(11) << t.str()
                  << std::fixed << std::setprecision(2) << std::setw(11) << r.gflops
                  << std::setw(10) << r.gbytes_per_s << std::setprecision(0) << std::setw(8);
        if (r.no_roofline()) std::cout << "n/a" << "   ";
        else std::cout << r.roofline_pct << (r.cache_resident ? "%* " : r.suspect_model ? "%! " : "%  ");
        std::cout << (ok ? "ok" : "FAIL");
        if (r.speedup == r.speedup)
            std::cout << std::setprecision(1) << "  x" << r.speedup << std::setprecision(0) << " ("
                      << r.efficiency * 100.0 << "% eff.)";
        if (!ok) {
            std::cout << "  (" << (r.error.empty() ? r.check.what : r.error) << ": "
                      << std::scientific << std::setprecision(2) << r.check.error << " > "
                      << r.check.tolerance << ")" << std::fixed;
        }
        std::cout << "\n" << std::flush;
        results.push_back(std::move(r));
    }

    for (const auto& k : skipped)
        std::cout << std::left << std::setw(12) << k.area << std::setw(26) << k.op << std::setw(8) << k.dtype
                  << "skipped: " << k.reason << "\n" << std::right;

    bool any_cached = false, any_suspect = false;
    for (const auto& r : results) { any_cached |= r.cache_resident; any_suspect |= r.suspect_model; }
    if (any_cached)
        std::cout << "\n* working set fits in the last-level cache ("
                  << (bp::last_level_cache_bytes() >> 20)
                  << " MiB): a cache rate, shown as a % of the DRAM roofline\n";
    if (any_suspect)
        std::cout << "\n! more than " << std::setprecision(0) << bp::kSuspectRooflinePct
                  << "% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong\n";

    if (!json_path.empty()) {
        // A result without its sidecar is the provenance loss check_sidecars.sh
        // exists to prevent, so a failed write of EITHER file fails the run.
        const bool json_ok = write_json(json_path, label, machine, cls, pr, results, skipped);
        const bool side_ok = json_ok && write_sidecar(json_path + ".sysinfo", label, machine, cls, pr);
        if (!json_ok || !side_ok) {
            std::cerr << "\nerror: could not write " << (json_ok ? json_path + ".sysinfo" : json_path) << "\n";
            return 1;
        }
        std::cout << "\nwrote " << json_path << " and " << json_path << ".sysinfo\n";
    }
    if (!card_path.empty()) {
        if (!write_card(card_path, label, machine, cls, pr, results, skipped)) {
            std::cerr << "\nerror: could not write " << card_path << "\n";
            return 1;
        }
        std::cout << "wrote " << card_path << "\n";
    }
    std::cout << "\n" << results.size() - failures << " of " << results.size() << " checks passed";
    if (!skipped.empty()) std::cout << ", " << skipped.size() << " entries skipped";
    std::cout << "\n";
    return failures == 0 ? 0 : 1;
}
