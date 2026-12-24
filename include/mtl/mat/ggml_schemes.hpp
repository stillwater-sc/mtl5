#pragma once
// MTL5 -- GGML's block-quantization formats as BlockSchemes (#1124).
//
// Ported from ggml (MIT License, The ggml authors); see THIRD_PARTY_NOTICES.md.
// The byte layouts are ggml's block_q8_0, block_q4_0, block_q5_0, block_q4_K,
// block_q6_K and its F16 and BF16 element types
// (ggml/src/ggml-common.h), so a GGUF tensor of these types is viewed in place
// by block_matrix_view. The decoders follow ggml's dequantize_row_* in
// ggml/src/ggml-quants.c, including the order of the float operations, so
// they match ggml bit for bit where the compiler does not fuse a multiply and
// an add.
//
//   q8_0  32 weights in 34 bytes:  x = d * q,                     q in [-128, 127]
//   q4_0  32 weights in 18 bytes:  x = d * (q - 8),               q in [0, 15]
//   q5_0  32 weights in 22 bytes:  x = d * (q - 16),              q in [0, 31]
//   f16   one binary16 weight in 2 bytes, bf16 one bfloat16 weight in 2 bytes
//   q4_k 256 weights in 144 bytes: x = d * sc[s] * q - dmin * m[s], q in [0, 15],
//         8 sub-blocks of 32, sc and m 6-bit, packed into 12 bytes
//   q6_k 256 weights in 210 bytes: x = d * sc[s] * (q - 32),       q 6-bit,
//         16 sub-blocks of 16, sc int8
//
// The scales d and dmin are IEEE binary16, little-endian, as GGUF stores them.
//
// MTL5 keeps these formats in-tree, where #629 had left GGML's to their
// consumer, because the device kernels of #1124 decode them inside the
// kernel: a device kernel cannot call a scheme's host decode, so the formats
// the GPU products take are MTL5's own. Their correctness is pinned to the
// ggml layout above.

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace mtl::ggml {

/// IEEE binary16 bits to float, exactly: normal, subnormal, signed zero,
/// infinity and NaN (with its payload).
constexpr float fp16_to_float(std::uint16_t h) noexcept {
    const std::uint32_t x = h;
    const std::uint32_t sign = (x & 0x8000u) << 16;
    const std::uint32_t exponent = (x >> 10) & 0x1fu;
    std::uint32_t fraction = x & 0x3ffu;
    if (exponent == 0x1fu) return std::bit_cast<float>(sign | 0x7f800000u | (fraction << 13));
    if (exponent != 0) return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
    if (fraction == 0) return std::bit_cast<float>(sign);
    // A subnormal binary16 (fraction * 2^-24) is a normal binary32: shift the
    // leading one to the implicit bit, lowering the exponent.
    std::uint32_t biased = 113;   // 127 - 15 + 1
    while ((fraction & 0x400u) == 0) {
        fraction <<= 1;
        --biased;
    }
    return std::bit_cast<float>(sign | (biased << 23) | ((fraction & 0x3ffu) << 13));
}

/// float to IEEE binary16 bits, rounded to nearest, ties to even (#1137):
/// overflow to infinity, gradual underflow to subnormals and signed zero, NaN
/// kept quiet with the top of its payload.
constexpr std::uint16_t float_to_fp16(float f) noexcept {
    const std::uint32_t x    = std::bit_cast<std::uint32_t>(f);
    const auto          sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const std::uint32_t mag  = x & 0x7fffffffu;
    if (mag >= 0x7f800000u)   // infinity, or NaN: quiet, the payload's top bits
        return static_cast<std::uint16_t>(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u | ((mag >> 13) & 0x3ffu) : 0u));
    if (mag >= 0x477ff000u) return static_cast<std::uint16_t>(sign | 0x7c00u);   // rounds past 65504
    if (mag < 0x38800000u) {                                                    // below 2^-14: subnormal
        if (mag <= 0x33000000u) return sign;   // at most 2^-25, which ties to the even 0
        const std::uint32_t e = mag >> 23, m = (mag & 0x7fffffu) | 0x800000u;
        const std::uint32_t shift = 126u - e;   // 14..23: m * 2^(e - 150) in units of 2^-24
        std::uint32_t       h = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u) != 0)) ++h;   // a carry makes the smallest normal
        return static_cast<std::uint16_t>(sign | h);
    }
    // Normal: rebias 127 to 15 and round the 13 bits dropped; a carry out of
    // the fraction raises the exponent, to infinity at the top.
    const std::uint32_t r = mag - 0x38000000u;
    std::uint32_t       h = r >> 13;
    const std::uint32_t rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0)) ++h;
    return static_cast<std::uint16_t>(sign | h);
}

namespace detail {
inline std::uint8_t byte_at(const std::byte* p, std::size_t i) noexcept { return static_cast<std::uint8_t>(p[i]); }
inline std::int8_t  int8_at(const std::byte* p, std::size_t i) noexcept {
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(p[i]));
}
/// The little-endian binary16 at byte i, as a float.
inline float fp16_at(const std::byte* p, std::size_t i) noexcept {
    return fp16_to_float(static_cast<std::uint16_t>(byte_at(p, i) | (byte_at(p, i + 1) << 8)));
}
} // namespace detail

/// Q8_0: a binary16 scale d, then 32 int8 quants. 34 bytes.
struct q8_0 {
    static constexpr std::size_t block_size  = 32;
    static constexpr std::size_t block_bytes = 2 + 32;

    /// Element j < block_size of the block at src (asserted, #826).
    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        return static_cast<float>(detail::int8_at(src, 2 + j)) * detail::fp16_at(src, 0);
    }
    static void decode(const std::byte* src, float* dst) noexcept {
        const float d = detail::fp16_at(src, 0);
        for (std::size_t j = 0; j < block_size; ++j) dst[j] = static_cast<float>(detail::int8_at(src, 2 + j)) * d;
    }
};

/// Q4_0: a binary16 scale d, then 16 bytes of 4-bit quants, weight j < 16
/// the low nibble of byte j and weight j + 16 its high nibble: x = d * (q -
/// 8). 18 bytes, 32 weights (#1138).
struct q4_0 {
    static constexpr std::size_t block_size  = 32;
    static constexpr std::size_t block_bytes = 2 + 16;

    /// Element j < block_size (asserted, #826).
    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        const std::uint8_t byte = detail::byte_at(src, 2 + j % 16);
        const int q = (j < 16 ? (byte & 0x0f) : (byte >> 4)) - 8;
        return static_cast<float>(q) * detail::fp16_at(src, 0);
    }
    static void decode(const std::byte* src, float* dst) noexcept {
        const float d = detail::fp16_at(src, 0);
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint8_t byte = detail::byte_at(src, 2 + j);
            dst[j]      = static_cast<float>((byte & 0x0f) - 8) * d;
            dst[j + 16] = static_cast<float>((byte >> 4) - 8) * d;
        }
    }
};

/// Q5_0: a binary16 scale d, 4 bytes qh of the quants' fifth bits (weight j's
/// is bit j of qh, little-endian), then 16 bytes of their low 4 bits, laid out
/// as Q4_0's: x = d * (q - 16). 22 bytes, 32 weights (#1138).
struct q5_0 {
    static constexpr std::size_t block_size  = 32;
    static constexpr std::size_t block_bytes = 2 + 4 + 16;

    static std::uint32_t high_bits(const std::byte* src) noexcept {
        return static_cast<std::uint32_t>(detail::byte_at(src, 2)) | (static_cast<std::uint32_t>(detail::byte_at(src, 3)) << 8)
             | (static_cast<std::uint32_t>(detail::byte_at(src, 4)) << 16)
             | (static_cast<std::uint32_t>(detail::byte_at(src, 5)) << 24);
    }
    /// Element j < block_size (asserted, #826).
    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        const std::uint8_t byte = detail::byte_at(src, 6 + j % 16);
        const int low = j < 16 ? (byte & 0x0f) : (byte >> 4);
        const int q   = (low | static_cast<int>(((high_bits(src) >> j) & 1u) << 4)) - 16;
        return static_cast<float>(q) * detail::fp16_at(src, 0);
    }
    static void decode(const std::byte* src, float* dst) noexcept {
        const float         d  = detail::fp16_at(src, 0);
        const std::uint32_t qh = high_bits(src);
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint8_t byte = detail::byte_at(src, 6 + j);
            const int x0 = ((byte & 0x0f) | static_cast<int>(((qh >> j) & 1u) << 4)) - 16;
            const int x1 = ((byte >> 4) | static_cast<int>(((qh >> (j + 16)) & 1u) << 4)) - 16;
            dst[j]      = static_cast<float>(x0) * d;
            dst[j + 16] = static_cast<float>(x1) * d;
        }
    }
};

/// F16: one IEEE binary16 weight, little-endian, as GGUF's F16 tensors store
/// them: a block scheme of one element (#1138).
struct f16 {
    static constexpr std::size_t block_size  = 1;
    static constexpr std::size_t block_bytes = 2;

    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        static_cast<void>(j);
        return detail::fp16_at(src, 0);
    }
    static void decode(const std::byte* src, float* dst) noexcept { dst[0] = detail::fp16_at(src, 0); }
};

/// bfloat16 bits to float, exactly: the top half of a binary32, as ggml's
/// ggml_bf16_to_fp32 widens them (NaN payloads kept).
constexpr float bf16_to_float(std::uint16_t h) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

/// BF16: one bfloat16 weight, little-endian, as GGUF's BF16 tensors store
/// them: a block scheme of one element (#1138).
struct bf16 {
    static constexpr std::size_t block_size  = 1;
    static constexpr std::size_t block_bytes = 2;

    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        static_cast<void>(j);
        return bf16_to_float(static_cast<std::uint16_t>(detail::byte_at(src, 0) | (detail::byte_at(src, 1) << 8)));
    }
    static void decode(const std::byte* src, float* dst) noexcept { dst[0] = decode_element(src, 0); }
};

/// Q4_K: binary16 d and dmin, 12 bytes of packed 6-bit scales and mins, then
/// 128 bytes of 4-bit quants. 144 bytes, 256 weights in 8 sub-blocks of 32.
struct q4_k {
    static constexpr std::size_t block_size  = 256;
    static constexpr std::size_t block_bytes = 2 + 2 + 12 + 128;

    /// The 6-bit scale and min of sub-block s < 8 (get_scale_min_k4):
    ///   bytes 0-3:  scale s (low 6 bits), high 2 bits of scale s+4
    ///   bytes 4-7:  min s (low 6 bits), high 2 bits of min s+4
    ///   bytes 8-11: low 4 bits of scale s+4 | low 4 bits of min s+4 << 4
    static void scale_min(const std::byte* src, std::size_t s, std::uint8_t& sc, std::uint8_t& m) noexcept {
        const std::byte* q = src + 4;
        if (s < 4) {
            sc = static_cast<std::uint8_t>(detail::byte_at(q, s) & 63);
            m  = static_cast<std::uint8_t>(detail::byte_at(q, s + 4) & 63);
        } else {
            sc = static_cast<std::uint8_t>((detail::byte_at(q, s + 4) & 0x0f) | ((detail::byte_at(q, s - 4) >> 6) << 4));
            m  = static_cast<std::uint8_t>((detail::byte_at(q, s + 4) >> 4) | ((detail::byte_at(q, s) >> 6) << 4));
        }
    }

    /// Element j < block_size (asserted, #826): sub-block s = j / 32. Each 32
    /// bytes of quants hold two sub-blocks, the low nibbles then the high.
    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        const std::size_t s = j / 32, l = j % 32;
        std::uint8_t sc = 0, m = 0;
        scale_min(src, s, sc, m);
        const float d1 = detail::fp16_at(src, 0) * static_cast<float>(sc);
        const float m1 = detail::fp16_at(src, 2) * static_cast<float>(m);
        const std::uint8_t byte = detail::byte_at(src, 16 + (s / 2) * 32 + l);
        const int q = (s % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
        return d1 * static_cast<float>(q) - m1;
    }
    static void decode(const std::byte* src, float* dst) noexcept {
        const float d = detail::fp16_at(src, 0), dmin = detail::fp16_at(src, 2);
        const std::byte* q = src + 16;
        for (std::size_t s = 0; s < 8; s += 2) {
            std::uint8_t sc = 0, m = 0;
            scale_min(src, s, sc, m);
            const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
            scale_min(src, s + 1, sc, m);
            const float d2 = d * static_cast<float>(sc), m2 = dmin * static_cast<float>(m);
            for (std::size_t l = 0; l < 32; ++l) *dst++ = d1 * static_cast<float>(detail::byte_at(q, l) & 0x0f) - m1;
            for (std::size_t l = 0; l < 32; ++l) *dst++ = d2 * static_cast<float>(detail::byte_at(q, l) >> 4) - m2;
            q += 32;
        }
    }
};

/// Q6_K: 128 bytes of the quants' low 4 bits (ql), 64 of their high 2 bits
/// (qh), 16 int8 sub-block scales, then a binary16 d. 210 bytes, 256
/// weights in 16 sub-blocks of 16.
struct q6_k {
    static constexpr std::size_t block_size  = 256;
    static constexpr std::size_t block_bytes = 128 + 64 + 16 + 2;

    /// Element j < block_size (asserted, #826). In half h = j / 128, weight
    /// l + 32 k (l < 32, k < 4) takes its low bits from nibble k / 2 of
    /// ql[64 h + l + 32 (k % 2)], its high bits from bits 2k and 2k + 1 of
    /// qh[32 h + l], and its scale from scales[8 h + l / 16 + 2 k].
    static float decode_element(const std::byte* src, std::size_t j) noexcept {
        assert(j < block_size);
        const std::size_t h = j / 128, r = j % 128, k = r / 32, l = r % 32;
        const std::uint8_t lo = detail::byte_at(src, 64 * h + l + 32 * (k % 2));
        const std::uint8_t hi = detail::byte_at(src, 128 + 32 * h + l);
        const int q = (((k < 2) ? (lo & 0x0f) : (lo >> 4)) | (((hi >> (2 * k)) & 3) << 4)) - 32;
        const float d = detail::fp16_at(src, 208);
        return d * static_cast<float>(detail::int8_at(src, 192 + 8 * h + l / 16 + 2 * k)) * static_cast<float>(q);
    }
    static void decode(const std::byte* src, float* dst) noexcept {
        const float d = detail::fp16_at(src, 208);
        const std::byte* ql = src;
        const std::byte* qh = src + 128;
        const std::byte* sc = src + 192;
        for (std::size_t n = 0; n < block_size; n += 128) {
            for (std::size_t l = 0; l < 32; ++l) {
                const std::size_t is = l / 16;
                const int q1 = ((detail::byte_at(ql, l) & 0x0f) | (((detail::byte_at(qh, l) >> 0) & 3) << 4)) - 32;
                const int q2 = ((detail::byte_at(ql, l + 32) & 0x0f) | (((detail::byte_at(qh, l) >> 2) & 3) << 4)) - 32;
                const int q3 = ((detail::byte_at(ql, l) >> 4) | (((detail::byte_at(qh, l) >> 4) & 3) << 4)) - 32;
                const int q4 = ((detail::byte_at(ql, l + 32) >> 4) | (((detail::byte_at(qh, l) >> 6) & 3) << 4)) - 32;
                dst[l]      = d * static_cast<float>(detail::int8_at(sc, is + 0)) * static_cast<float>(q1);
                dst[l + 32] = d * static_cast<float>(detail::int8_at(sc, is + 2)) * static_cast<float>(q2);
                dst[l + 64] = d * static_cast<float>(detail::int8_at(sc, is + 4)) * static_cast<float>(q3);
                dst[l + 96] = d * static_cast<float>(detail::int8_at(sc, is + 6)) * static_cast<float>(q4);
            }
            dst += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
};

} // namespace mtl::ggml
