#pragma once
// Small statistics helpers for the benchmark harness.

#include <limits>
#include <vector>

namespace mtl::bench {

/// Median of a sorted vector; NaN if it is empty.
inline double median_sorted(const std::vector<double>& v) {
    const auto n = v.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace mtl::bench
