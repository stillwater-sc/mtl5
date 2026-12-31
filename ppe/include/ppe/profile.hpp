#pragma once
// PPE -- read a machine profile into the peak model.
//
// peak.hpp describes one core. A machine profile is a JSON file that describes
// the machine at hand: `tool_topology --profile-json` in stillwater-sc/ppe writes
// it. Only the file format is shared, so this study still builds and runs on its
// own, and still works with no profile at all.
//
// The reader below is written out rather than depended on, for the same reason.
// It knows as much JSON as that file uses.

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#if defined(__linux__)
#  include <sched.h>
#endif

#include <ppe/peak.hpp>

namespace ppe {

namespace json {

/// One JSON value. Asking for a missing member gives a null value.
struct value {
    enum class kind { null, boolean, number, string, array, object };
    kind type = kind::null;
    bool flag = false;
    double number = 0.0;
    std::string text;
    std::vector<value> items;
    std::map<std::string, value> members;

    const value& operator[](const std::string& key) const {
        static const value none;
        const auto it = members.find(key);
        return it == members.end() ? none : it->second;
    }
    bool is(kind k) const { return type == k; }
};

class reader {
public:
    explicit reader(const std::string& text) : s_(text) {}

    /// The whole text as one value; false when it is not well formed.
    bool read(value& out) { return parse(out, 0) && (skip(), i_ == s_.size()); }

private:
    static constexpr int max_depth = 32;
    const std::string& s_;
    std::size_t i_ = 0;

    void skip() { while (i_ < s_.size() && std::string(" \t\r\n").find(s_[i_]) != std::string::npos) ++i_; }
    bool take(char c) { skip(); if (i_ < s_.size() && s_[i_] == c) { ++i_; return true; } return false; }
    bool word(const char* w) {
        const std::string t = w;
        if (s_.compare(i_, t.size(), t) != 0) return false;
        i_ += t.size();
        return true;
    }

    bool parse_string(std::string& out) {
        if (!take('"')) return false;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                c = s_[i_++];
                if (c == 'u') {                       // names only: keep a placeholder
                    if (i_ + 4 > s_.size()) return false;
                    i_ += 4;
                    c = '?';
                } else if (c == 'n') c = '\n';
                else if (c == 't') c = '\t';
                else if (c == 'r') c = '\r';
            }
            out += c;
        }
        return take('"');
    }

    bool parse(value& out, int depth) {
        if (depth > max_depth) return false;
        skip();
        if (i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '{') {
            out.type = value::kind::object;
            ++i_;
            if (take('}')) return true;
            do {
                std::string key;
                if (!parse_string(key) || !take(':') || !parse(out.members[key], depth + 1)) return false;
            } while (take(','));
            return take('}');
        }
        if (c == '[') {
            out.type = value::kind::array;
            ++i_;
            if (take(']')) return true;
            do {
                out.items.emplace_back();
                if (!parse(out.items.back(), depth + 1)) return false;
            } while (take(','));
            return take(']');
        }
        if (c == '"') { out.type = value::kind::string; return parse_string(out.text); }
        if (c == 't') { out.type = value::kind::boolean; out.flag = true; return word("true"); }
        if (c == 'f') { out.type = value::kind::boolean; return word("false"); }
        if (c == 'n') return word("null");
        if (c != '-' && (c < '0' || c > '9')) return false;
        char* end = nullptr;
        out.type = value::kind::number;
        out.number = std::strtod(s_.c_str() + i_, &end);
        i_ = static_cast<std::size_t>(end - s_.c_str());
        return std::isfinite(out.number);
    }
};

}  // namespace json

/// The CPUs this process may run on. Empty where the platform does not say.
inline std::vector<int> allowed_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    // The call fails with EINVAL while the set is smaller than the kernel's, and
    // cpu_set_t stops at 1024 CPUs, so grow it.
    for (int count = 1024; count <= (1 << 20); count *= 2) {
        cpu_set_t* set = CPU_ALLOC(static_cast<std::size_t>(count));
        if (set == nullptr) break;
        const std::size_t bytes = CPU_ALLOC_SIZE(static_cast<std::size_t>(count));
        CPU_ZERO_S(bytes, set);
        const bool ok = ::sched_getaffinity(0, bytes, set) == 0;
        const bool too_small = !ok && errno == EINVAL;
        for (int c = 0; ok && c < count; ++c) {
            if (CPU_ISSET_S(static_cast<std::size_t>(c), bytes, set)) cpus.push_back(c);
        }
        CPU_FREE(set);
        if (!too_small) break;
    }
#endif
    return cpus;
}

/// Take the entry for `cpus` from the profile's text. False with a reason when
/// the profile cannot be used; `out` is then unchanged.
///
/// `out.ghz` is 0 when the profile has no clock. The caller must then supply one.
inline bool parse_machine(const std::string& text, const std::vector<int>& cpus,
                          machine& out, std::string& error) {
    using kind = json::value::kind;
    json::value root;
    if (!json::reader(text).read(root)) { error = "not a well-formed JSON file"; return false; }
    if (root["schema"].text != "ppe.machine_profile") { error = "not a PPE machine profile"; return false; }
    if (!root["schema_version"].is(kind::number) || root["schema_version"].number != 1.0) {
        error = "a profile version this program does not know (it reads version 1)";
        return false;
    }
    const std::vector<json::value>& cores = root["cores"].items;
    if (cores.empty()) { error = "the profile describes no cores"; return false; }

    // The entry must follow from where this process may run. Taking the CPU it
    // happens to be on would name one kind of core and then measure another.
    const json::value* entry = nullptr;
    if (cpus.empty()) {
        if (cores.size() > 1) { error = "several kinds of core, and this platform does not say which one runs this"; return false; }
        entry = &cores.front();
    }
    for (const int cpu : cpus) {
        const json::value* found = nullptr;
        for (const json::value& k : cores) {
            for (const json::value& id : k["cpu_ids"].items) {
                if (id.is(kind::number) && id.number == cpu) found = &k;
            }
        }
        if (found == nullptr) {
            error = "the profile does not list cpu " + std::to_string(cpu) + "; is it from this machine?";
            return false;
        }
        if (entry != nullptr && entry != found) {
            error = "this process may run on several kinds of core; pin it to one with taskset";
            return false;
        }
        entry = found;
    }

    const auto positive = [](const json::value& v) { return v.is(kind::number) && v.number > 0.0; };
    const json::value& isa = (*entry)["isa"];
    if (!positive(isa["vector_bits"]) || !isa["fma"].is(kind::boolean)) {
        error = "the profile does not know this core's vector width or whether it has FMA";
        return false;
    }

    machine m;
    m.source = "machine profile of " + root["name"].text;
    m.vector_bits = isa["vector_bits"].number;
    m.ops_per_fma = isa["fma"].flag ? 2.0 : 1.0;

    const json::value& units = (*entry)["fma_units"];
    if (positive(units["value"])) m.fma_units = units["value"].number;
    else m.note = "the FMA unit count was not detected; assuming 2";

    const json::value& clock = (*entry)["clock_ghz"];
    m.ghz = positive(clock["value"]) ? clock["value"].number : 0.0;
    if (m.ghz > 0.0 && clock["status"].text != "measured") {
        m.note += std::string(m.note.empty() ? "" : "; ") + "the clock is the OS's claim, not a measurement";
    }
    out = m;
    return true;
}

inline bool load_machine(const std::string& path, const std::vector<int>& cpus,
                         machine& out, std::string& error) {
    std::ifstream in(path);
    if (!in) { error = "cannot open the file"; return false; }
    std::string text;
    try {   // libstdc++ opens a directory and throws on the first read
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    } catch (const std::exception& e) {
        error = std::string("cannot read the file: ") + e.what();
        return false;
    }
    return parse_machine(text, cpus, out, error);
}

}  // namespace ppe
