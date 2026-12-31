#pragma once
// PPE -- a stated per-type peak model, so "efficiency" means something.
//
// Peak here is the SINGLE-CORE rate at which the machine could retire the
// 2*m*n*k operations a GEMM performs, given what the ISA offers for that type.
// It is a model. It is written down in full so a reader can disagree with a
// specific number rather than with the word "peak", and every measurement is
// checked against it -- a result above 100% means the MODEL is wrong, not that
// the kernel is superhuman, and the driver says so loudly.
//
// Two earlier attempts and why they were discarded, because the failures are
// instructive:
//
//   1. A first model put int64 at 2 ops/cycle (scalar imul). Measurements hit
//      119% of it. AVX2 has no 64-bit SIMD multiply, but the compiler emulates
//      one from 32-bit pieces, so the real ceiling is higher than "scalar".
//      Corrected to 8 ops/cycle (4 lanes x mul+add).
//
//   2. A probe that MEASURED achievable rate looked more honest but was worse:
//      with literal operands the compiler folded the loop away and it reported
//      3.8 million GOP/s; once the operands were made opaque it reported 17.7
//      GOP/s for fp64, BELOW the 37 GOP/s the GEMM kernels actually achieve,
//      because the accumulator array did not stay in vector registers. A probe
//      that is beaten by the thing it is meant to bound is not a ceiling either.
//      Writing a portable probe that reliably reaches vector peak is its own
//      project; the ISA model is the honest tool at this scope.
//
// Target: Alder Lake P-core, AVX2 + FMA + AVX-VNNI, no AVX-512.
//
//   fp64   2 FMA units x 4 lanes x 2 ops per FMA            = 16 ops/cycle
//   fp32   2 FMA units x 8 lanes x 2                        = 32
//   fp16   no native arithmetic without AVX512-FP16: operands convert to fp32
//          and back, so fp32 is the CEILING and the conversions are extra work
//          on top -- expect a large shortfall, that is the point       = 32
//   int8   no integer FMA. Accumulating in int32 means widening; the realistic
//          vector path is the int16 multiply, so modelled as int16     = 32
//   int16  vpmullw, 16 lanes, paired with an add                       = 32
//   int32  vpmulld, 8 lanes (2 uops, roughly 1/cycle), plus an add     = 16
//   int64  no 64-bit SIMD multiply before AVX-512DQ; emulated from 32-bit
//          pieces across 4 lanes                                       = 8
//
// Those are the numbers when nothing is known about the machine, and the default
// values of `machine` below. A machine profile (--machine, see profile.hpp)
// replaces the unit count, the vector width and the clock with detected ones;
// the structure of the table stays the same. The unit count applies to the
// floating-point rows only: a second FMA pipe is not a second integer multiplier.

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace ppe {

/// What the peak model multiplies. The defaults are the Alder Lake P-core above.
struct machine {
    double fma_units   = 2.0;
    double vector_bits = 256.0;
    double ops_per_fma = 2.0;      ///< 1 on a machine without fused multiply-add
    double ghz         = 5.0;      ///< sustained single-core clock
    std::string source = "built-in Alder Lake P-core model";
    std::string note;              ///< anything assumed or claimed, for the report
};

/// Operations per cycle the ISA can retire for this operand type, under the
/// model documented above.
template <typename TA>
double ops_per_cycle(const machine& m) {
    const auto lanes = [&](double element_bits) { return m.vector_bits / element_bits; };

    if constexpr (std::is_same_v<TA, double>)             return m.fma_units * lanes(64) * m.ops_per_fma;
    else if constexpr (std::is_same_v<TA, float>)         return m.fma_units * lanes(32) * m.ops_per_fma;
    else if constexpr (std::is_same_v<TA, std::int64_t>)  return lanes(64) * 2.0;
    else if constexpr (std::is_same_v<TA, std::int32_t>)  return lanes(32) * 2.0;
    else if constexpr (std::is_same_v<TA, std::int16_t>)  return lanes(16) * 2.0;
    else if constexpr (std::is_same_v<TA, std::int8_t>)   return lanes(16) * 2.0;  // as int16
    else return m.fma_units * lanes(32) * m.ops_per_fma;  // _Float16 -> fp32 path
}

/// Modelled single-core peak in GOP/s.
template <typename TA>
double peak_gops(const machine& m) {
    return ops_per_cycle<TA>(m) * m.ghz;
}

}  // namespace ppe
