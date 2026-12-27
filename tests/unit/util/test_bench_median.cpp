#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include <benchmarks/harness/stats.hpp>

using mtl::bench::median_sorted;

TEST_CASE("median_sorted", "[util][bench]") {
    REQUIRE(std::isnan(median_sorted({})));
    REQUIRE(median_sorted({5.0}) == 5.0);
    REQUIRE(median_sorted({1.0, 2.0, 10.0}) == 2.0);
    REQUIRE(median_sorted({1.0, 2.0, 10.0, 20.0}) == 6.0);
}
