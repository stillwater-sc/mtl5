#pragma once
// MTL5 -- the kinds of row reduction (#1123), shared by operation/row_reduce.hpp
// and the device backends.

namespace mtl {

/// Which reduction a row reduction computes: the row maximum, the row sum or
/// the row sum of squares. The values are the device kernels' codes.
enum class row_reduction : int { max = 0, sum = 1, sum_squares = 2 };

} // namespace mtl
