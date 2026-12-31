// The peak model without a profile must stay what the published results were
// measured against, and a profile must be used correctly or refused.

#include <cstdint>
#include <cstdio>
#include <string>

#include <ppe/profile.hpp>

namespace {

int failures = 0;

void check(const char* what, bool ok) {
    if (!ok) ++failures;
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
}

/// Two kinds of core, as tool_topology writes them for an i7-12700K.
const std::string hybrid = R"({
  "schema": "ppe.machine_profile", "schema_version": 1, "name": "A \"hybrid\" CPU",
  "l3_bytes": null,
  "cores": [
    {"role": "", "cpu_ids": [0, 1, 2, 3], "measured_on_cpu": 0,
     "clock_ghz": {"value": 4.89, "status": "measured", "source": "perf_event", "note": ""},
     "fma_units": {"value": 2, "status": "measured", "source": "perf_event", "note": ""},
     "isa": {"name": "x86-64 AVX2+FMA", "vector_bits": 256, "fma": true}},
    {"role": "", "cpu_ids": [4, 5], "measured_on_cpu": 4,
     "clock_ghz": {"value": 3.75, "status": "claimed", "source": "cpufreq", "note": "denied"},
     "fma_units": {"value": 1, "status": "measured", "source": "perf_event", "note": ""},
     "isa": {"name": "x86-64 AVX2+FMA", "vector_bits": 256, "fma": true}}
  ]
})";

std::string replaced(std::string s, const std::string& from, const std::string& to) {
    const std::size_t at = s.find(from);
    if (at == std::string::npos) { check(("test text has: " + from).c_str(), false); return s; }
    return s.replace(at, from.size(), to);
}

bool refused(const std::string& text, const std::vector<int>& cpus) {
    ppe::machine m;
    m.ghz = 1.25;
    std::string error;
    return !ppe::parse_machine(text, cpus, m, error) && !error.empty() && m.ghz == 1.25;
}

}  // namespace

int main() {
    std::printf("Without a profile, the published constants:\n");
    const ppe::machine d;
    check("fp64 16, fp32 32", ppe::ops_per_cycle<double>(d) == 16.0 && ppe::ops_per_cycle<float>(d) == 32.0);
    check("int64 8, int32 16", ppe::ops_per_cycle<std::int64_t>(d) == 8.0 && ppe::ops_per_cycle<std::int32_t>(d) == 16.0);
    check("int16 32, int8 32", ppe::ops_per_cycle<std::int16_t>(d) == 32.0 && ppe::ops_per_cycle<std::int8_t>(d) == 32.0);
#ifdef __FLT16_MAX__
    check("fp16 32, the fp32 ceiling", ppe::ops_per_cycle<_Float16>(d) == 32.0);
#endif
    check("fp64 peak is 80 GOP/s at 5.0 GHz", ppe::peak_gops<double>(d) == 80.0);

    std::printf("With a profile:\n");
    ppe::machine m;
    std::string error;
    check("the first kind of core is read", ppe::parse_machine(hybrid, {2, 3}, m, error));
    check("its clock and units are used", m.ghz == 4.89 && m.fma_units == 2.0 && m.note.empty());
    check("the second kind of core is read", ppe::parse_machine(hybrid, {4}, m, error));
    check("one FMA unit halves fp64 only", ppe::ops_per_cycle<double>(m) == 8.0 && ppe::ops_per_cycle<std::int32_t>(m) == 16.0);
    check("a claimed clock is used and named as a claim", m.ghz == 3.75 && m.note.find("claim") != std::string::npos);
    const std::string unknown = R"({"value": null, "status": "not_detected", "source": "", "note": "x"})";
    const std::string units1 = R"({"value": 1, "status": "measured", "source": "perf_event", "note": ""})";
    check("an unknown unit count is assumed, and said to be",
          ppe::parse_machine(replaced(hybrid, units1, unknown), {4}, m, error) && m.fma_units == 2.0 &&
              m.note.find("assuming 2") != std::string::npos);
    const std::string clock2 = R"({"value": 3.75, "status": "claimed", "source": "cpufreq", "note": "denied"})";
    check("an unknown clock is left for the caller",
          ppe::parse_machine(replaced(hybrid, clock2, unknown), {4}, m, error) && m.ghz == 0.0);

#if defined(__linux__)
    check("the CPUs this process may run on are known", !ppe::allowed_cpus().empty());
#endif

    std::printf("Refused, with a reason and the model untouched:\n");
    check("CPUs of two kinds", refused(hybrid, {3, 4}));
    check("a CPU the profile does not list", refused(hybrid, {9}));
    check("two kinds, and the platform names no CPU", refused(hybrid, {}));
    check("another schema version", refused(replaced(hybrid, "_version\": 1", "_version\": 2"), {0}));
    check("another kind of file", refused(R"({"schema": "other"})", {0}));
    check("an unknown vector width", refused(replaced(hybrid, "\"vector_bits\": 256", "\"vector_bits\": null"), {0}));
    check("no cores", refused(R"({"schema": "ppe.machine_profile", "schema_version": 1, "cores": []})", {0}));
    check("a cut-off file", refused(hybrid.substr(0, hybrid.size() / 2), {0}));
    check("text after the end", refused(hybrid + "x", {0}));
    check("an empty file", refused("", {0}));
    ppe::machine untouched;
    error.clear();
    check("a directory instead of a file", !ppe::load_machine(".", {0}, untouched, error) && !error.empty());
    check("deep nesting", refused(std::string(100000, '['), {0}));

    std::printf("%s\n", failures == 0 ? "PASS" : "FAILED");
    return failures == 0 ? 0 : 1;
}
