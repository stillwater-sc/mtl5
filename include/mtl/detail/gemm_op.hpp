#pragma once
// MTL5 -- gemm_op: whether a batched gemm uses an operand as it is or
// transposed (#1119). Its own header, so the GPU backends can name it
// without the operation's.

namespace mtl {

/// How mult_batched and mult_strided_batched use each A_i or B_i: as it is,
/// or transposed (not conjugated).
enum class gemm_op { none, trans };

} // namespace mtl
