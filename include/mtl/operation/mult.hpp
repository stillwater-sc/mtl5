#pragma once
// MTL5 -- Matrix multiplication: mat*vec and mat*mat into pre-allocated output
// Optional BLAS dispatch when MTL5_HAS_BLAS is defined and types qualify.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/math/accumulator_traits.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/detail/wrapping_arithmetic.hpp>
#include <mtl/detail/scalar_chain.hpp>
#include <mtl/detail/column_sweep.hpp>
#include <mtl/interface/dispatch_traits.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/interface/interleave_rows.hpp>
#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/view/transposed_view.hpp>
#include <mtl/vec/dense_vector.hpp>
// The pool is NOT part of the native-fast-GEMM option. Threading the generic
// row loop is orthogonal to routing through the blocked/SIMD kernels (#446), and
// every other threaded operation header -- dot, axpy, scale, norms, lu,
// cholesky -- includes it unconditionally.
#include <mtl/detail/thread_pool.hpp>
#include <mtl/detail/dispatch_trace.hpp>   // MTL5_DISPATCH_HIT, a test hook (#944)
#include <vector>
#ifdef MTL5_HAS_BLAS
#include <mtl/interface/blas.hpp>
#endif
#include <mtl/interface/device_dispatch.hpp>   // the accelerator backends (#1017)
#ifdef MTL5_NATIVE_FAST_GEMM
#include <mtl/detail/gemm_blocked.hpp>
#include <mtl/detail/gemv.hpp>
#endif

namespace mtl {

namespace detail {

// row_major_contiguous_v: interface/dispatch_traits.hpp.

/// The default-accumulator mat*vec rows [rb, re), W rows per pass over x, one
/// accumulator each (#749, #772). W independent chains instead of one serial
/// reduction hide the add latency a single row is bound by. Each row sums the
/// same terms in ascending c with the same expression as the one-row loop, so
/// y is bit-identical for every W; W only sets the speed. The rows left over
/// go to W / 2, and so on down to W = 1, which is the one-row loop.
///
/// The accumulators are an array indexed only by the pack K, never by a run-time
/// index, so the compiler keeps each one in a register.
template <std::size_t W, typename M, typename VIn, typename VOut>
void mult_rows_interleaved(const M& A, const VIn& x, VOut& y,
                           std::size_t rb, std::size_t re) {
    static_assert(W >= 1);
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    assert(re <= static_cast<std::size_t>(A.num_rows()));
    using Result = typename VOut::value_type;
    using size_type = typename M::size_type;
    using y_size = typename VOut::size_type;
    const size_type ncols = A.num_cols();
    std::size_t r = rb;
    [&]<std::size_t... K>(std::index_sequence<K...>) {
        for (; re - r >= W; r += W) {
            Result acc[W] = {(static_cast<void>(K), math::zero<Result>())...};
            // GCC on x86-64, a contiguous column-major A: the block's column
            // loop is sweep_fixed_rows<W>, the same terms in the same order,
            // with GCC's loop vectorizer off (#898; row_kernel_fixed_rows_v).
            // Every other case runs the loop below, unchanged.
            if constexpr (row_kernel_fixed_rows_v<Result, M>) {
                // keep_scalar (#776) applies only to a row-major A, so the old
                // loop's calls were no-ops on this column-major path, and
                // sweep_fixed_rows needs none (issue 926). Should keep_scalar
                // ever cover a column-major A, this stops the build.
                static_assert(!keep_scalar_v<Result, M, W>);
                if (static_cast<std::size_t>(ncols) >= row_kernel_fixed_rows_min_columns) {
                    sweep_fixed_rows<W>(acc, A.data(), static_cast<std::size_t>(A.num_rows()), r, 0,
                                        static_cast<std::size_t>(ncols),
                                        [&](std::size_t c) -> decltype(auto) { return x(static_cast<size_type>(c)); },
                                        [](const Result& t, const auto& aij, const auto& xc) {
                                            return generic_fma<Result>(t, aij, xc);
                                        });
                } else {
                    for (size_type c = 0; c < ncols; ++c) {
                        const auto& xc = x(c);
                        ((acc[K] = generic_fma<Result>(acc[K], A(static_cast<size_type>(r + K), c), xc)), ...);
                        (keep_scalar<keep_scalar_v<Result, M, W>>(acc[K]), ...);   // #776
                    }
                }
            } else {
                for (size_type c = 0; c < ncols; ++c) {
                    const auto& xc = x(c);
                    ((acc[K] = generic_fma<Result>(acc[K], A(static_cast<size_type>(r + K), c), xc)), ...);
                    (keep_scalar<keep_scalar_v<Result, M, W>>(acc[K]), ...);   // #776
                }
            }
            ((y(static_cast<y_size>(r + K)) = acc[K]), ...);
        }
    }(std::make_index_sequence<W>{});
    if constexpr (W > 1) {
        if (r < re) mult_rows_interleaved<W / 2>(A, x, y, r, re);
    }
}

/// The default-accumulator mat*vec rows [rb, re) on a contiguous column-major
/// A, S rows per strip (#777; see detail/column_sweep.hpp). Row r sums
/// generic_fma<Result>(acc, A(r, c), x(c)) for c ascending from zero, as the
/// one-row loop does, so y is bit-identical to it.
///
/// C columns per pass (#884, see column_sweep_columns), and a strip of at most
/// column_sweep_fixed_rows rows in registers (strip_columns). C = 1 is the
/// sweep as #777 wrote it, kept for bench_column_sweep: one column per pass,
/// every strip at run time. The bits are the same for any C.
template <std::size_t S, std::size_t C = column_sweep_columns, typename M, typename VIn, typename VOut>
void mult_rows_column_sweep(const M& A, const VIn& x, VOut& y,
                            std::size_t rb, std::size_t re) {
    static_assert(S >= 1);
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    assert(re <= static_cast<std::size_t>(A.num_rows()));
    using Result = typename VOut::value_type;
    using size_type = typename M::size_type;
    using y_size = typename VOut::size_type;
    const std::size_t m = static_cast<std::size_t>(A.num_rows());
    const size_type ncols = A.num_cols();
    const auto* a = A.data();
    Result acc[S];
    for (std::size_t r0 = rb; r0 < re; r0 += S) {
        const std::size_t rr = std::min(S, re - r0);
        for (std::size_t l = 0; l < rr; ++l) acc[l] = math::zero<Result>();
        const auto x_at = [&](std::size_t c) -> decltype(auto) { return x(static_cast<size_type>(c)); };
        const auto fma = [](const Result& t, const auto& aij, const auto& xc) { return generic_fma<Result>(t, aij, xc); };
        if (column_sweep_unrolled<C, std::remove_cvref_t<decltype(*a)>>(m))
            strip_columns<C>(acc, a, m, r0, rr, 0, static_cast<std::size_t>(ncols), x_at, fma);
        else
            sweep_columns<1>(acc, a, m, r0, rr, 0, static_cast<std::size_t>(ncols), x_at, fma);
        for (std::size_t l = 0; l < rr; ++l) y(static_cast<y_size>(r0 + l)) = acc[l];
    }
}

/// Generic mat*vec over the OUTPUT ROW RANGE [rb, re): the loop body of
/// `mult_generic` below, split out so a threaded caller can hand one contiguous
/// band of rows to each worker (#446).
///
/// Each y(r) is an independent dot product read out of A and x and written
/// nowhere else, so a partition of [0, num_rows()) into bands computes exactly
/// the values the whole-range call would, in exactly the same summation order --
/// the result is bit-identical to the serial loop, not merely close to it.
/// Preconditions the serial call already had: y must not alias A or x.
///
/// The dimension assertions are `mult`'s, restated. They are not redundant
/// paperwork: with assertions live they are also the only place the optimizer
/// learns that these extents agree, and losing them across the extra call layer
/// this refactor introduced measured as a 1.8x slowdown of the serial kernel on
/// a class-typed scalar (-O2 without NDEBUG; every optimized CMake config
/// defines NDEBUG and was unaffected). A row band is a band of the SAME matrices,
/// so every equality still holds inside it.
template <typename Accumulator = void, Matrix M, Vector VIn, Vector VOut>
void mult_generic_rows(const M& A, const VIn& x, VOut& y,
                       std::size_t rb, std::size_t re) {
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    assert(re <= static_cast<std::size_t>(A.num_rows()));
    using Result = typename VOut::value_type;
    using size_type = typename M::size_type;
    if constexpr (std::is_void_v<Accumulator> && column_sweep_v<Result, M>) {
        // #777; at most column_sweep_gemv_row_kernel_rows rows, the row
        // kernel (#884). The same bits either way.
        // A wide column stride takes the C = 1 instantiation, #777's loop
        // itself: run through the C = 8 one, the same loop measured 20-25%
        // slower at n = 1024-4096 where GCC kept it out of line.
        const std::size_t m = static_cast<std::size_t>(A.num_rows());
        if (m > column_sweep_gemv_row_kernel_rows &&
            column_sweep_unrolled<column_sweep_columns, typename M::value_type>(m))
            mult_rows_column_sweep<column_strip_rows<Result>>(A, x, y, rb, re);
        else if (m > column_sweep_gemv_row_kernel_rows)
            mult_rows_column_sweep<column_strip_rows<Result>, 1>(A, x, y, rb, re);
        else
            interface::with_interleave_rows<Result, interface::kernel::gemv>([&](auto w) {
                mult_rows_interleaved<decltype(w)::value>(A, x, y, rb, re);
            });
    } else if constexpr (std::is_void_v<Accumulator>) {
        interface::with_interleave_rows<Result, interface::kernel::gemv>([&](auto w) {
            mult_rows_interleaved<decltype(w)::value>(A, x, y, rb, re);
        });
    } else {
        const size_type ncols = A.num_cols();
        using Value = std::common_type_t<typename M::value_type, typename VIn::value_type>;
        using AT = math::accumulator_traits<Accumulator, Value>;
        for (std::size_t r = rb; r < re; ++r) {
            Accumulator acc{};
            AT::clear(acc);
            for (size_type c = 0; c < ncols; ++c) {
                AT::add_product(acc, static_cast<Value>(A(static_cast<size_type>(r), c)),
                                     static_cast<Value>(x(c)));
            }
            y(static_cast<typename VOut::size_type>(r)) = AT::template value<Result>(acc);
        }
    }
}

/// Generic mat*vec: y = A * x. With an explicit `Accumulator`, each y element is
/// summed in that precision and rounded out (fused convert) to y's element type.
///
/// Stays SERIAL by name: two GEMM tests use this as the naive reference kernel a
/// fast path is compared against, and a reference that silently threads is no
/// longer a reference. `mult_generic_par` is the threading entry point.
template <typename Accumulator = void, Matrix M, Vector VIn, Vector VOut>
void mult_generic(const M& A, const VIn& x, VOut& y) {
    mult_generic_rows<Accumulator>(A, x, y, std::size_t{0},
                                   static_cast<std::size_t>(A.num_rows()));
}

/// Sparse CSR mat*vec over the OUTPUT ROW RANGE [rb, re): the loop body of
/// `mult_sparse_csr` below, split out for the threaded caller exactly as the
/// dense kernels are.
///
/// Each y(r) reads only row r's slice of the CSR arrays and writes only y(r), so
/// a partition into row bands is bit-identical to the serial loop. The GATHER
/// from x is what makes this safe to parallelize and its transpose not: reads of
/// x(indices[k]) may collide across bands, and concurrent reads are not a race.
/// y must not alias x.
///
/// The assertions are `mult`'s, restated -- see `mult_generic_rows` for why that
/// matters beyond documentation.
template <typename Accumulator = void, typename V, typename P, typename VIn, typename VOut>
void mult_sparse_csr_rows(const mat::compressed2D<V, P>& A, const VIn& x, VOut& y,
                          std::size_t rb, std::size_t re) {
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    assert(re <= static_cast<std::size_t>(A.num_rows()));
    using Result = typename VOut::value_type;
    using size_type = typename mat::compressed2D<V, P>::size_type;
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    if constexpr (std::is_void_v<Accumulator>) {
        for (std::size_t r = rb; r < re; ++r) {
            auto acc = math::zero<Result>();
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                acc = generic_fma<Result>(acc, data[k], x(indices[k]));
            y(r) = acc;
        }
    } else {
        using Value = std::common_type_t<V, typename VIn::value_type>;
        using AT = math::accumulator_traits<Accumulator, Value>;
        for (std::size_t r = rb; r < re; ++r) {
            Accumulator acc{};
            AT::clear(acc);
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                AT::add_product(acc, static_cast<Value>(data[k]), static_cast<Value>(x(indices[k])));
            y(r) = AT::template value<Result>(acc);
        }
    }
}

/// Sparse CSR mat*vec: y = A * x, iterating only stored nonzeros. Mirrors
/// mat::operator*(compressed2D, dense_vector)'s traversal but adds
/// Accumulator support (accumulator_traits), so mixed-precision / quire
/// accumulation works on sparse matrices too, not just dense ones.
///
/// Serial; `mult_sparse_csr_par` is the threading entry point.
///
/// THIS LOOP IS DUPLICATED from `mult_sparse_csr_rows` above, deliberately, and
/// the duplication is worth more than it costs. Expressing it as a whole-range
/// call to the row-range kernel -- the shape the dense path uses -- measured 6.5%
/// SLOWER here (0.004396s -> 0.004681s, n=200000 nnz=2.4M, min of 5): starting
/// the loop at a parameter rather than a literal 0 costs the optimizer something
/// on the `starts[r] / starts[r+1]` pair the CSR traversal indexes with, and the
/// restated assertions that recovered the dense case did not recover this one.
/// That 6.5% lands on `dense_vector<double>` SpMV at MTL5_NUM_THREADS=1, which is
/// the default and is the inner loop of every Krylov iteration in itl/ -- the one
/// place in this file where a few percent is not a rounding error. The threaded
/// path has no such constraint: it is already paying for a pool handoff.
///
/// Keep the two bodies in step. They are the same arithmetic, and a test asserts
/// they agree exactly.
template <typename Accumulator = void, typename V, typename P, typename VIn, typename VOut>
void mult_sparse_csr(const mat::compressed2D<V, P>& A, const VIn& x, VOut& y) {
    using Result = typename VOut::value_type;
    using size_type = typename mat::compressed2D<V, P>::size_type;
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    const std::size_t nrows = A.num_rows();
    if constexpr (std::is_void_v<Accumulator>) {
        for (std::size_t r = 0; r < nrows; ++r) {
            auto acc = math::zero<Result>();
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                acc = generic_fma<Result>(acc, data[k], x(indices[k]));
            y(r) = acc;
        }
    } else {
        using Value = std::common_type_t<V, typename VIn::value_type>;
        using AT = math::accumulator_traits<Accumulator, Value>;
        for (std::size_t r = 0; r < nrows; ++r) {
            Accumulator acc{};
            AT::clear(acc);
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                AT::add_product(acc, static_cast<Value>(data[k]), static_cast<Value>(x(indices[k])));
            y(r) = AT::template value<Result>(acc);
        }
    }
}

/// Sparse CSR mat*vec with the output rows spread over the pool.
///
/// `mat::operator*(compressed2D, dense_vector)` has threaded this same traversal
/// for any value type since #221; this is the accumulator-aware entry point
/// catching up, so `mult(compressed2D, x, y)` and `A * x` no longer disagree
/// about whether a sparse matvec uses the machine.
///
/// GRAIN IS AVERAGED, and for a sparse matrix that is an approximation rather
/// than a measurement: a row's cost is its own nnz, so contiguous bands sized off
/// nnz/nrows balance well for a banded or roughly regular matrix and badly for a
/// power-law one, where a handful of dense rows can dominate a band. Averaging is
/// what the operator* path already does, and the alternative -- partitioning on
/// the prefix sum of `starts` so each band holds equal nnz -- changes which rows
/// land together without changing any result, so it is a pure scheduling
/// improvement that belongs behind a measurement rather than in this change.
template <typename Accumulator = void, typename V, typename P, typename VIn, typename VOut>
void mult_sparse_csr_par(const mat::compressed2D<V, P>& A, const VIn& x, VOut& y) {
    if constexpr (interface::ThreadableDenseVector<VIn> &&
                  interface::ThreadableDenseVector<VOut>) {
        const std::size_t nrows = static_cast<std::size_t>(A.num_rows());
        const std::size_t nnz   = A.ref_data().size();
        const std::size_t avg   = nrows ? std::max(std::size_t{1}, nnz / nrows) : std::size_t{1};
        const std::size_t grain = interface::row_grain<V>(avg);
        auto& pool = ::mtl::parallel::pool();
        if (pool.size() > 1 && nrows >= grain * 2) {
            pool.parallel_for(nrows, grain,
                [&](std::size_t b, std::size_t e) {
                    mult_sparse_csr_rows<Accumulator>(A, x, y, b, e);
                });
            return;
        }
    }
    mult_sparse_csr<Accumulator>(A, x, y);
}

/// Sparse (CSR) x dense mat*mat over the OUTPUT ROW RANGE [rb, re) of C (#550):
/// C.row(r) = sum over A's stored entries (k, v) of row r, in ascending k, of
/// v * B.row(k). Each C(r, c) is zero + v_k0*B(k0,c) + v_k1*B(k1,c) + ... -- the
/// dense product's order with A's unstored (zero) terms left out, so it equals
/// the dense result whenever those terms are exact zeros. B and C row-major
/// dense; C must not alias B.
template <typename V, typename P, typename MB, typename MC>
void mult_sparse_csr_dense_rows(const mat::compressed2D<V, P>& A, const MB& B, MC& C,
                                std::size_t rb, std::size_t re) {
    using Result = typename MC::value_type;
    using size_type = typename MC::size_type;
    const size_type ncols = C.num_cols();
    if (ncols == 0)
        return;
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    for (std::size_t r = rb; r < re; ++r) {
        Result* crow = &C(static_cast<size_type>(r), 0);
        for (size_type c = 0; c < ncols; ++c)
            crow[c] = math::zero<Result>();
        for (auto k = starts[r]; k < starts[r + 1]; ++k) {
            const auto v = data[k];
            const auto* brow = &B(static_cast<typename MB::size_type>(indices[k]), 0);
            for (size_type c = 0; c < ncols; ++c)
                crow[c] = generic_fma<Result>(crow[c], v, brow[c]);
        }
    }
}

/// Sparse (CSR) A times any B into any dense C (issue 886): column-major
/// dense B or C, a compressed B, and mult<Accumulator>. For each C(r, c), the
/// stored entries (k, v) of A's row r in ascending k, so the terms and their
/// order are mult_generic_rows' with A's unstored zeros left out (exactly
/// the dense result when those terms are exact zeros, as for
/// mult_sparse_csr_dense_rows). mult_generic_rows read A(r, k) by binary
/// search for every (r, c, k): O(m n K log nnz).
template <typename Accumulator, typename V, typename P, typename MB, typename MC>
void mult_sparse_csr_any(const mat::compressed2D<V, P>& A, const MB& B, MC& C) {
    using Result = typename MC::value_type;
    using size_type = typename MC::size_type;
    const size_type ncols = C.num_cols();
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    for (size_type r = 0; r < C.num_rows(); ++r) {
        for (size_type c = 0; c < ncols; ++c) {
            if constexpr (std::is_void_v<Accumulator>) {
                auto acc = math::zero<Result>();
                for (auto k = starts[r]; k < starts[r + 1]; ++k)
                    acc = generic_fma<Result>(acc, data[k], B(static_cast<typename MB::size_type>(indices[k]),
                                                              static_cast<typename MB::size_type>(c)));
                C(r, c) = acc;
            } else {
                using Value = std::common_type_t<V, typename MB::value_type>;
                using AT = math::accumulator_traits<Accumulator, Value>;
                Accumulator acc{};
                AT::clear(acc);
                for (auto k = starts[r]; k < starts[r + 1]; ++k)
                    AT::add_product(acc, static_cast<Value>(data[k]),
                                    static_cast<Value>(B(static_cast<typename MB::size_type>(indices[k]),
                                                         static_cast<typename MB::size_type>(c))));
                C(r, c) = AT::template value<Result>(acc);
            }
        }
    }
}

/// `mult_sparse_csr_dense_rows` over all rows, threaded over row bands like
/// `mult_sparse_csr_par` (each output row is one band's, so the result does not
/// depend on the thread count).
template <typename V, typename P, typename MB, typename MC>
void mult_sparse_csr_dense_par(const mat::compressed2D<V, P>& A, const MB& B, MC& C) {
    const std::size_t nrows = static_cast<std::size_t>(A.num_rows());
    if constexpr (interface::ThreadableDenseMatrix<MB> && interface::ThreadableDenseMatrix<MC>) {
        const std::size_t nnz   = A.ref_data().size();
        const std::size_t avg   = nrows ? std::max(std::size_t{1}, nnz / nrows) : std::size_t{1};
        const std::size_t grain = interface::row_grain<V>(avg * static_cast<std::size_t>(C.num_cols()));
        auto& pool = ::mtl::parallel::pool();
        if (pool.size() > 1 && nrows >= grain * 2) {
            pool.parallel_for(nrows, grain,
                [&](std::size_t b, std::size_t e) {
                    mult_sparse_csr_dense_rows(A, B, C, b, e);
                });
            return;
        }
    }
    mult_sparse_csr_dense_rows(A, B, C, std::size_t{0}, nrows);
}

/// Generic mat*mat over the OUTPUT ROW RANGE [rb, re) of C -- the mat*mat
/// counterpart of `mult_generic_rows` above, with the same bit-identity argument:
/// C(r, c) is written by whichever band owns row r, out of an inner k loop that
/// does not depend on the band. C must not alias A or B. The assertions are
/// `mult`'s, restated here for the reason given on the mat*vec overload above.
template <typename Accumulator = void, Matrix MA, Matrix MB, Matrix MC>
void mult_generic_rows(const MA& A, const MB& B, MC& C,
                       std::size_t rb, std::size_t re) {
    assert(A.num_cols() == B.num_rows());
    assert(A.num_rows() == C.num_rows());
    assert(B.num_cols() == C.num_cols());
    assert(re <= static_cast<std::size_t>(C.num_rows()));
    using Result = typename MC::value_type;
    using size_type = typename MC::size_type;
    const size_type ncols = C.num_cols();
    const typename MA::size_type kdim = A.num_cols();
    if constexpr (std::is_void_v<Accumulator> && row_major_contiguous_v<MB> && row_major_contiguous_v<MC>) {
        // Row-major B and C: the i-k-j form (#549). C's row is the accumulator
        // and each k adds a * B.row(k) to it -- an independent, contiguous inner
        // loop the compiler vectorizes, where the dot-product form below walks B
        // down a column. Every C(r, c) is still built as zero, then
        // + A(r,0)*B(0,c), + A(r,1)*B(1,c), ... in ascending k with the same
        // generic_fma, so the result is bit-identical to the i-j-k loop.
        if (ncols == 0)
            return;
        for (std::size_t rr = rb; rr < re; ++rr) {
            const size_type r = static_cast<size_type>(rr);
            Result* crow = &C(r, 0);
            for (size_type c = 0; c < ncols; ++c)
                crow[c] = math::zero<Result>();
            for (typename MA::size_type k = 0; k < kdim; ++k) {
                const auto a = A(r, k);
                const auto* brow = &B(static_cast<typename MB::size_type>(k), 0);
                for (size_type c = 0; c < ncols; ++c)
                    crow[c] = generic_fma<Result>(crow[c], a, brow[c]);
            }
        }
    } else if constexpr (std::is_void_v<Accumulator>) {
        for (std::size_t rr = rb; rr < re; ++rr) {
            const size_type r = static_cast<size_type>(rr);
            for (size_type c = 0; c < ncols; ++c) {
                auto acc = math::zero<Result>();
                for (typename MA::size_type k = 0; k < kdim; ++k) {
                    acc = generic_fma<Result>(acc, A(r, k), B(k, c));
                }
                C(r, c) = acc;
            }
        }
    } else {
        using Value = std::common_type_t<typename MA::value_type, typename MB::value_type>;
        using AT = math::accumulator_traits<Accumulator, Value>;
        for (std::size_t rr = rb; rr < re; ++rr) {
            const size_type r = static_cast<size_type>(rr);
            for (size_type c = 0; c < ncols; ++c) {
                Accumulator acc{};
                AT::clear(acc);
                for (typename MA::size_type k = 0; k < kdim; ++k) {
                    AT::add_product(acc, static_cast<Value>(A(r, k)), static_cast<Value>(B(k, c)));
                }
                C(r, c) = AT::template value<Result>(acc);   // fused convert to C's type
            }
        }
    }
}

/// Generic mat*mat: C = A * B.
///
/// With `Accumulator = void` (default) each C element is summed in C's own value
/// type (unchanged). With an explicit `Accumulator`, the inner product is summed
/// in that precision via mtl::math::accumulator_traits and the result is rounded
/// out (fused convert) to C's element type on store -- the Element -> Accumulate
/// -> Result model, with the result type inferred from C.
///
/// Serial, for the same reason as the mat*vec overload: this is the naive triple
/// loop tests compare a fast path against.
template <typename Accumulator = void, Matrix MA, Matrix MB, Matrix MC>
void mult_generic(const MA& A, const MB& B, MC& C) {
    mult_generic_rows<Accumulator>(A, B, C, std::size_t{0},
                                   static_cast<std::size_t>(C.num_rows()));
}

/// Whether `mult<Acc>` takes the packed-panel kernel below (#587): hardware
/// arithmetic operands and an accumulator of at most 32 bytes.
///
/// The column walk only costs a kernel that is waiting on memory. A software
/// element type such as a posit, or a large accumulator such as a quire, is
/// compute-bound, so packing has nothing to win there. Measured at n = 128, one
/// thread: posit<32,2> plain and fma moved within 1%, and quire<double> ran 5%
/// slower packed. (Identical posit code also swung +-5% between builds with code
/// placement alone, so differences that small need an aligned rebuild before
/// they mean anything.) Those keep the dot-product loop.
/// False for `Accumulator = void`, which has its own kernels.
template <typename Accumulator, typename MA, typename MB>
inline constexpr bool acc_panel_gemm_v = [] {
    if constexpr (std::is_void_v<Accumulator>)
        return false;
    else
        return std::is_arithmetic_v<std::common_type_t<typename MA::value_type,
                                                       typename MB::value_type>> &&
               sizeof(Accumulator) <= 32;
}();

/// Columns of C an accumulator GEMM computes per pass over a row of A (#587).
/// Eight independent accumulators hide the add latency of a cheap one; wider
/// ones get four, since eight x87 long doubles already spill the register stack.
template <typename Accumulator>
inline constexpr std::size_t acc_panel_width = sizeof(Accumulator) <= 8 ? 8 : 4;

/// One row of C, columns [j0, j0 + W), against a packed panel of W columns of B.
/// `panel[k * Nr + jj]` holds B(k, j0 + jj) in the operands' common type.
template <std::size_t W, std::size_t Nr, typename Accumulator, typename AT, typename Value,
          typename MA, typename MC>
void mult_acc_panel_row(const MA& A, MC& C, std::size_t r, std::size_t j0,
                        std::size_t kdim, const Value* panel) {
    using Result = typename MC::value_type;
    Accumulator acc[W]{};
    const auto ra = static_cast<typename MA::size_type>(r);
    for (std::size_t jj = 0; jj < W; ++jj)
        AT::clear(acc[jj]);
    for (std::size_t k = 0; k < kdim; ++k) {
        const Value a = static_cast<Value>(A(ra, static_cast<typename MA::size_type>(k)));
        const Value* p = panel + k * Nr;
        for (std::size_t jj = 0; jj < W; ++jj)
            AT::add_product(acc[jj], a, p[jj]);
    }
    const auto rc = static_cast<typename MC::size_type>(r);
    for (std::size_t jj = 0; jj < W; ++jj)
        C(rc, static_cast<typename MC::size_type>(j0 + jj)) = AT::template value<Result>(acc[jj]);
}

/// Accumulator-typed mat*mat over the OUTPUT ROW RANGE [rb, re) of C, through a
/// packed panel of B (#587). This is what `mult<Acc>` runs on dense operands
/// when `acc_panel_gemm_v` holds.
///
/// The dot-product form in `mult_generic_rows` reads B(k, c) down a column for
/// every C(r, c). Once B leaves cache every term of a row-major B misses, and at
/// n = 1024 that bound `mult<double>` at 546 MMAC/s against 7447 for the default
/// i-k-j kernel. Here a panel of `acc_panel_width` columns of B is copied once,
/// k-major and already converted to `Value`, and every row of the band sweeps it
/// with one accumulator per column: the k loop is unit-stride, and the columns'
/// accumulators are independent chains the core overlaps.
///
/// BIT-IDENTICAL to `mult_generic_rows`, by construction rather than by luck:
/// each C(r, c) still gets `clear`, then `add_product(A(r,k), B(k,c))` for
/// k = 0, 1, ..., K-1 in ascending order, then one `value<Result>`. Only the
/// interleaving between DIFFERENT entries changes, and no entry reads another's
/// accumulator. The packed value is `static_cast<Value>(B(k, c))`, the same
/// conversion the reference applies per term. So every accumulator, rounding
/// ones included, gives the same C, at every thread count (#446, #584).
///
/// Packing costs O(K * N) per row band against O(band * K * N) work. The panel
/// holds K * min(nr, N) values: a ragged last panel is packed at its own width,
/// so a narrow C (one column, long K) does not reserve nr columns it never uses.
template <typename Accumulator, Matrix MA, Matrix MB, Matrix MC>
void mult_acc_panel_rows(const MA& A, const MB& B, MC& C,
                         std::size_t rb, std::size_t re) {
    assert(A.num_cols() == B.num_rows());
    assert(A.num_rows() == C.num_rows());
    assert(B.num_cols() == C.num_cols());
    assert(re <= static_cast<std::size_t>(C.num_rows()));
    using Value = std::common_type_t<typename MA::value_type, typename MB::value_type>;
    using AT = math::accumulator_traits<Accumulator, Value>;
    constexpr std::size_t nr = acc_panel_width<Accumulator>;
    const std::size_t ncols = static_cast<std::size_t>(C.num_cols());
    const std::size_t kdim  = static_cast<std::size_t>(A.num_cols());
    if (ncols == 0 || rb >= re)
        return;
    std::vector<Value> panel(kdim * std::min(nr, ncols));
    for (std::size_t j0 = 0; j0 < ncols; j0 += nr) {
        const std::size_t w = std::min(nr, ncols - j0);   // also the panel's stride
        for (std::size_t k = 0; k < kdim; ++k)
            for (std::size_t jj = 0; jj < w; ++jj)
                panel[k * w + jj] = static_cast<Value>(
                    B(static_cast<typename MB::size_type>(k),
                      static_cast<typename MB::size_type>(j0 + jj)));
        for (std::size_t r = rb; r < re; ++r) {
            if (w == nr)   // full panel: a compile-time width the loops unroll on
                mult_acc_panel_row<nr, nr, Accumulator, AT>(A, C, r, j0, kdim, panel.data());
            else
                [&]<std::size_t... W>(std::index_sequence<W...>) {
                    // the ragged last panel, 1 .. nr-1 columns wide, packed at stride w
                    ((w == W + 1 ? mult_acc_panel_row<W + 1, W + 1, Accumulator, AT>(
                                       A, C, r, j0, kdim, panel.data())
                                 : void()), ...);
                }(std::make_index_sequence<nr - 1>{});
        }
    }
}

// -- Threaded generic kernels (#446) -----------------------------------------
//
// These are the generic loops above with their output rows spread over the pool
// -- NOT a reroute into `gemm_blocked`. That distinction is the whole point.
// Blocking pays for itself through cache tiles plus a vectorized micro-kernel,
// and Highway vectorizes float/double lanes; it cannot help a software-emulated
// scalar, and the blocked kernel measured ~3.4x SLOWER than the generic one for
// such a type. Threading is the separable half: it parallelizes whichever kernel
// runs, vectorized or not.
//
// Both fall back to the serial loop when the operands are not plain dense
// storage, so this is always correct and only sometimes faster.
//
// One exception to "the generic loops above": a mat*mat with an explicit
// accumulator runs `mult_acc_panel_rows`, which packs B into column panels so the
// k loop stops walking B down a column (#587). It computes the same terms in the
// same order per entry, so the bit-identity argument is unchanged. It is not the
// blocked kernel, and it is limited to hardware element types and small
// accumulators (`acc_panel_gemm_v`): a software scalar or a quire keeps the
// generic loop.
//
// WHY THE SERIAL CASE IS DECIDED HERE and not left to `parallel_for`, which
// already runs a single `body(0, n)` when the pool is serial or the problem is
// below the grain: because reaching the loop through the pool's callback COSTS
// something even when nothing is dispatched. `mult` asserts the three dimension
// equalities on entry, and with assertions live those give the optimizer facts
// about the loop bounds -- facts that do not survive being handed to a kernel as
// an opaque [b, e) pair from inside a lambda. Measured on a class-typed scalar,
// GEMM n=384, one thread: 0.117s calling the loop directly against 0.211s
// through the pool's serial path, for identical arithmetic. So the serial case
// calls exactly what it called before this change and the wrapper disappears;
// only a genuinely parallel run pays for the indirection, and it has 4x to spend.
// The `mm >= grain * 2` test duplicates `parallel_for`'s own -- deliberately,
// since agreeing with it is what makes this a pure fast path rather than a
// second policy.

/// mat*vec: y = A * x, output rows partitioned across the pool when A, x and y
/// are plain dense storage and there is more than one chunk's worth of work.
/// Bit-identical to `mult_generic` in every case.
template <typename Accumulator = void, Matrix M, Vector VIn, Vector VOut>
void mult_generic_par(const M& A, const VIn& x, VOut& y) {
    if constexpr (interface::ThreadableDenseMatrix<M> &&
                  interface::ThreadableDenseVector<VIn> &&
                  interface::ThreadableDenseVector<VOut>) {
        const std::size_t mm = static_cast<std::size_t>(A.num_rows());
        const std::size_t nn = static_cast<std::size_t>(A.num_cols());
        // One output row costs nn multiply-adds.
        const std::size_t grain = interface::row_grain<typename M::value_type>(nn);
        auto& pool = ::mtl::parallel::pool();
        if (pool.size() > 1 && mm >= grain * 2) {
            pool.parallel_for(mm, grain,
                [&](std::size_t b, std::size_t e) {
                    mult_generic_rows<Accumulator>(A, x, y, b, e);
                });
            return;
        }
    }
    mult_generic<Accumulator>(A, x, y);
}

/// mat*mat: C = A * B, output rows of C partitioned across the pool when A, B and
/// C are plain dense storage and there is more than one chunk's worth of work.
/// Bit-identical to `mult_generic` in every case.
template <typename Accumulator = void, Matrix MA, Matrix MB, Matrix MC>
void mult_generic_par(const MA& A, const MB& B, MC& C) {
    if constexpr (interface::ThreadableDenseMatrix<MA> &&
                  interface::ThreadableDenseMatrix<MB> &&
                  interface::ThreadableDenseMatrix<MC>) {
        const std::size_t mm = static_cast<std::size_t>(C.num_rows());
        const std::size_t nn = static_cast<std::size_t>(C.num_cols());
        const std::size_t kk = static_cast<std::size_t>(A.num_cols());
        // One output row of C costs N*K multiply-adds.
        const std::size_t grain = interface::row_grain<typename MC::value_type>(nn * kk);
        auto& pool = ::mtl::parallel::pool();
        if (pool.size() > 1 && mm >= grain * 2) {
            pool.parallel_for(mm, grain,
                [&](std::size_t b, std::size_t e) {
                    if constexpr (acc_panel_gemm_v<Accumulator, MA, MB>)
                        mult_acc_panel_rows<Accumulator>(A, B, C, b, e);
                    else
                        mult_generic_rows<Accumulator>(A, B, C, b, e);
                });
            return;
        }
        if constexpr (acc_panel_gemm_v<Accumulator, MA, MB>) {
            // An explicit accumulator takes the packed-panel kernel serially too
            // (#587); bit-identical to mult_generic, which stays the reference.
            mult_acc_panel_rows<Accumulator>(A, B, C, std::size_t{0}, mm);
            return;
        }
    }
    mult_generic<Accumulator>(A, B, C);
}


/// Transposed sparse CSR mat*vec: y = A^T * x, O(nnz), scatter into y.
/// Mirrors mat::operator*(transposed_view<compressed2D>, dense_vector) but
/// adds Accumulator support so mixed-precision / quire accumulation works
/// on transposed sparse matvecs too. Scatter pattern means each y(j)
/// receives contributions from multiple rows r, so accumulation is done
/// per-output-element rather than per-row.
///
/// STAYS SERIAL, and the scatter is exactly why (#446 follow-up). The forward
/// kernel above threads because a row band owns its output elements outright;
/// here row r contributes to y(indices[k]) for every stored column, so two bands
/// racing to update the same y(j) is the normal case, not an edge one. The fixes
/// both cost something this kernel is not willing to pay: atomics do not exist
/// for a custom number type and would not be deterministic if they did, and
/// per-thread privatization needs O(threads * y.size()) accumulators -- already
/// the expensive part here, since a configuration-3 super-accumulator is one to
/// two orders of magnitude larger per element than the value type -- and changes
/// the summation grouping, which forfeits the bit-identity every other threaded
/// path in this file guarantees. Threading this wants a different algorithm (a
/// CSC view, or a symbolic split of the output range), not a partition of this
/// loop.
template <typename Accumulator = void, typename V, typename P, typename VIn, typename VOut>
void mult_sparse_csr_transposed(const mat::view::transposed_view<mat::compressed2D<V, P>>& At,
                                 const VIn& x, VOut& y) {
    using Result = typename VOut::value_type;
    using size_type = typename mat::compressed2D<V, P>::size_type;
    const auto& A = At.base();
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    const std::size_t nrows = A.num_rows();
    for (typename VOut::size_type i = 0; i < y.size(); ++i)
        y(i) = math::zero<Result>();
    if constexpr (std::is_void_v<Accumulator>) {
        for (std::size_t r = 0; r < nrows; ++r)
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                y(indices[k]) = generic_fma<Result>(y(indices[k]), data[k], x(r));
    } else {
        using Value = std::common_type_t<V, typename VIn::value_type>;
        using AT = math::accumulator_traits<Accumulator, Value>;
        std::vector<Accumulator> accs(y.size());
        for (auto& a : accs) AT::clear(a);
        for (std::size_t r = 0; r < nrows; ++r)
            for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                AT::add_product(accs[indices[k]], static_cast<Value>(data[k]), static_cast<Value>(x(r)));
        for (typename VOut::size_type j = 0; j < y.size(); ++j)
            y(j) = AT::template value<Result>(accs[j]);
    }
}

} // namespace detail

/// mat*vec multiply into pre-allocated y: y = A * x.
///
/// Mixed precision: pass an explicit `Accumulator` to sum each y element in a
/// precision distinct from the operand element type; the result is rounded out to
/// y's element type. Default `Accumulator = void` keeps the BLAS / native-fast /
/// generic dispatch unchanged.
/// mat*vec multiply for a transposed sparse view: y = A^T * x, O(nnz).
/// Mirrors mat::operator*(transposed_view<compressed2D>, dense_vector) but
/// adds Accumulator support for mixed-precision / quire accumulation.
///
/// Vectors only: a matrix B (trans(S) * B through mat::operator*) takes the
/// matrix-matrix mult below (#824).
namespace detail {

/// y = op(x) through a temporary, then copied into y element by element, so a
/// y that is a view keeps writing its buffer (#833). For a y that shares
/// storage with an input, which the kernels would overwrite while reading.
template <typename VOut, typename F>
void mult_via_temporary(VOut& y, F&& compute) {
    using value_type = std::remove_cvref_t<typename VOut::value_type>;
    vec::dense_vector<value_type> t(y.size());
    compute(t);
    for (std::size_t i = 0; i < static_cast<std::size_t>(y.size()); ++i) y(i) = t(i);
}

/// Whether M's element access starts at 1: a dense2D with f_index, or a view
/// that passes its indices through to one, such as trans(A) or upper(A)
/// (issue 1133). Every kernel below addresses its operands from index 0.
template <typename M>
inline constexpr bool one_based_v = index_base_of<std::remove_cvref_t<M>>() != 0;

/// A dense2D's elements seen from index 0: a non-owning dense2D over the same
/// storage, in the same orientation and memory space, read-only for an input.
/// dense2D stores no padding, so (rows, cols, data()) is the same layout. The
/// view shares the operand's storage, so the overlap checks still see it, and
/// it is a dense2D, so BLAS and the SIMD kernels still take it.
template <typename V, typename P>
auto zero_based_view(const mat::dense2D<V, P>& A) {
    using params = mat::parameters<typename P::orientation, c_index, mat::non_fixed::dimensions, tag::read_only,
                                   typename P::size_type, ::mtl::detail::memory_space_of_t<P>>;
    return mat::dense2D<V, params>(static_cast<typename params::size_type>(A.num_rows()),
                                   static_cast<typename params::size_type>(A.num_cols()), A.data());
}
template <typename V, typename P>
    requires (!std::is_same_v<typename P::storage, tag::read_only>)
auto zero_based_view(mat::dense2D<V, P>& A) {
    using params = mat::parameters<typename P::orientation, c_index, mat::non_fixed::dimensions, tag::on_heap,
                                   typename P::size_type, ::mtl::detail::memory_space_of_t<P>>;
    return mat::dense2D<V, params>(static_cast<typename params::size_type>(A.num_rows()),
                                   static_cast<typename params::size_type>(A.num_cols()), A.data());
}

/// Any other one-based input (a view over a one-based dense2D) seen from index
/// 0: element (r, c) is m(r + b, c + b). It is a view of m, so the overlap
/// checks see m's storage through base(), and it declares its own base.
template <typename M>
class zero_based_indices {
public:
    using value_type = typename M::value_type;
    using size_type  = typename M::size_type;
    static constexpr std::size_t index_base = 0;

    explicit zero_based_indices(const M& m) : m_(m) {}
    value_type operator()(size_type r, size_type c) const { return m_(r + b, c + b); }
    size_type num_rows() const { return m_.num_rows(); }
    size_type num_cols() const { return m_.num_cols(); }
    size_type size() const { return m_.size(); }
    const M& base() const { return m_; }

private:
    static constexpr auto b = static_cast<size_type>(index_base_of<M>());
    const M& m_;
};

/// An operand of mult as the kernels take it: itself, unless it is one-based
/// (one_based_v), in which case get() sees the same elements from index 0.
/// It holds references to the operand, so it lives only for the call.
template <typename M>
struct zero_based_operand {
    M& m;
    explicit zero_based_operand(M& x) : m(x) {}
    M& get() { return m; }
};
template <typename M>
    requires (one_based_v<M>)
struct zero_based_operand<const M> {
    zero_based_indices<M> v;
    explicit zero_based_operand(const M& x) : v(x) {}
    zero_based_operand(const zero_based_operand&) = delete;
    const auto& get() { return v; }
};
template <typename V, typename P>
    requires (P::index_type::base != 0)
struct zero_based_operand<const mat::dense2D<V, P>> {
    decltype(zero_based_view(std::declval<const mat::dense2D<V, P>&>())) v;
    explicit zero_based_operand(const mat::dense2D<V, P>& x) : v(zero_based_view(x)) {}
    zero_based_operand(const zero_based_operand&) = delete;
    const auto& get() { return v; }
};
template <typename V, typename P>
    requires (P::index_type::base != 0 && !std::is_same_v<typename P::storage, tag::read_only>)
struct zero_based_operand<mat::dense2D<V, P>> {
    decltype(zero_based_view(std::declval<mat::dense2D<V, P>&>())) v;
    explicit zero_based_operand(mat::dense2D<V, P>& x) : v(zero_based_view(x)) {}
    zero_based_operand(const zero_based_operand&) = delete;
    auto& get() { return v; }
};

/// Whether an operand is, or views, a lazy expression: an expression type, or a
/// view (anything with base(): trans, hermitian, the triangular and banded
/// views) whose base is one. storage_overlaps finds no storage behind an
/// expression, so such an operand that reads C is not seen to alias it
/// (issue 886): auto E = C + C; gemmt(1, S, trans(E), 0, C).
template <typename T>
constexpr bool holds_expression() {
    if constexpr (traits::is_expression_v<T>) {
        return true;
    } else if constexpr (requires(const T& t) { t.base(); }) {
        return holds_expression<std::remove_cvref_t<decltype(std::declval<const T&>().base())>>();
    } else {
        return false;
    }
}
template <typename T>
inline constexpr bool holds_expression_v = holds_expression<std::remove_cvref_t<T>>();

/// An owning dense copy of a matrix operand, in its own element type: what an
/// expression operand is evaluated into before a kernel that writes C runs.
///
/// A sparse expression is densified too: mult(S + S, B, C) or mult(2.0 * S,
/// B, C) with a compressed2D S allocates an m x k dense2D, where the operand
/// was once read lazily. That is the chosen trade (issue 909, option a): the
/// copy is what lets storage_overlaps see the operand's storage, so that
/// mult(S, C + C, C) cannot read C while writing it (issue 886). A caller with
/// a large sparse expression forms the sparse matrix itself first (there is
/// no expression-to-compressed2D evaluation): a copy of S with its values
/// scaled for 2.0 * S, or an inserter for a sum. A compressed2D operand is
/// not copied.
///
/// The copy is zero-based, whatever A's index base (issue 1133).
template <typename M>
mat::dense2D<typename M::value_type> dense_copy(const M& A) {
    using SZ = typename M::size_type;
    constexpr auto b = static_cast<SZ>(index_base_of<M>());
    mat::dense2D<typename M::value_type> D(A.num_rows(), A.num_cols());
    for (SZ r = 0; r < A.num_rows(); ++r)
        for (SZ c = 0; c < A.num_cols(); ++c)
            D(r, c) = A(r + b, c + b);
    return D;
}

} // namespace detail

namespace traits {
/// The adaptor has its operand's category.
template <typename M>
struct category<::mtl::detail::zero_based_indices<M>> {
    using type = category_t<M>;
};
} // namespace traits

/// y = A^T x for a transposed compressed2D. A y that shares storage with x or
/// with the matrix's values is computed through a temporary, in every build
/// (#840).
template <typename Accumulator = void, typename V, typename P, Vector VIn, Vector VOut>
void mult(const mat::view::transposed_view<mat::compressed2D<V, P>>& At, const VIn& x, VOut& y) {
    assert(At.num_cols() == x.size());
    assert(At.num_rows() == y.size());
    if (detail::storage_overlaps(y, x) || detail::storage_overlaps(y, At)) {
        detail::mult_via_temporary(y, [&](auto& t) { mult<Accumulator>(At, x, t); });
        return;
    }
    detail::mult_sparse_csr_transposed<Accumulator>(At, x, y);
}

/// y = A x. Every kernel writes y while it still reads x and A (the column-major
/// gemv zeroes y first), so a y that shares storage with either -- the same
/// vector, a vector over part of the same buffer, over a compressed matrix's
/// values, or over the matrix behind a view -- is computed through a temporary,
/// in every build (#840). It was a debug-only assert, and it saw
/// only the same object.
template <typename Accumulator = void, Matrix M, Vector VIn, Vector VOut>
void mult(const M& A, const VIn& x, VOut& y) {
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    // A lazy expression operand (A + A, 2 * A, ...), or a view of one, is
    // evaluated once into a dense matrix first, as the matrix-matrix mult
    // does (issue 886): storage_overlaps can't see the storage behind it, so
    // a y over that storage was written while the kernel still read it. The
    // copy reads the expression from its index base (issue 1133).
    if constexpr (detail::holds_expression_v<M>) {
        const auto Am = detail::dense_copy(A);
        mult<Accumulator>(Am, x, y);
        return;
    } else if constexpr (detail::one_based_v<M>) {
        // A one-based A is multiplied through a zero-based view of its
        // elements: every path below addresses A from index 0 (issue 1133).
        detail::zero_based_operand<const M> a(A);
        mult<Accumulator>(a.get(), x, y);
        return;
    } else {
#ifdef MTL5_HAS_DEVICE_BACKEND
    // Operands all in one backend's memory run on its device (#1017); the
    // backend handles aliasing itself, since the host's overlap check cannot
    // read every runtime's handles.
    if constexpr (interface::device::gemv_dispatches_v<Accumulator, M, VIn, VOut>) {
        interface::device::gemv(A, x, y);
        return;
    }
#endif
    if (detail::storage_overlaps(y, x) || detail::storage_overlaps(y, A)) {
        detail::mult_via_temporary(y, [&](auto& t) { mult<Accumulator>(A, x, t); });
        return;
    }

    if constexpr (interface::is_compressed2D_v<M>) {
        detail::mult_sparse_csr_par<Accumulator>(A, x, y);
        return;
    } else if constexpr (!interface::accumulator_allows_blas_v<Accumulator>) {
        MTL5_DISPATCH_HIT(gemv_generic);
        detail::mult_generic_par<Accumulator>(A, x, y);
        return;
    } else {

#ifdef MTL5_HAS_BLAS
    // One element type, as the gemm's gate requires: ?gemv takes a float or
    // a double matrix with vectors of its own type, so a float matrix with
    // double vectors takes the generic kernel (it did not compile).
    if constexpr (interface::BlasDenseMatrix<M> &&
                  interface::BlasDenseVector<VIn> &&
                  interface::BlasDenseVector<VOut> &&
                  std::is_same_v<typename M::value_type, typename VIn::value_type> &&
                  std::is_same_v<typename M::value_type, typename VOut::value_type>) {
        using T = typename M::value_type;
        // BLAS takes int dimensions: a larger matrix takes the paths below,
        // as symv, syrk, symm, ger and trmv do (issue 886); the cast truncated.
        const auto imax = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (static_cast<std::size_t>(A.num_rows()) <= imax && static_cast<std::size_t>(A.num_cols()) <= imax) {
        int m = static_cast<int>(A.num_rows());
        int n = static_cast<int>(A.num_cols());
        T alpha = math::one<T>();
        T beta  = math::zero<T>();
        // An empty A (#693): BLAS returns without touching y when either
        // dimension is 0, but y = A*x over an empty inner dimension is 0, as the
        // generic path makes it. Set it here and skip the call.
        MTL5_DISPATCH_HIT(gemv_blas);
        if (m == 0 || n == 0) {
            for (std::size_t i = 0; i < y.size(); ++i) y(i) = math::zero<T>();
            return;
        }
        // BLAS requires lda >= max(1, leading extent), even for an empty A.
        if constexpr (interface::is_row_major_v<M>) {
            // Row-major: A_row is A_col^T, so y = A_row * x => y = A_col^T * x
            // BLAS: gemv('T', n, m, ..., A_data, n, x, 1, ..., y, 1)
            interface::blas::gemv('T', n, m, alpha,
                                  A.data(), std::max(1, n), x.data(), 1,
                                  beta, y.data(), 1);
        } else {
            interface::blas::gemv('N', m, n, alpha,
                                  A.data(), std::max(1, m), x.data(), 1,
                                  beta, y.data(), 1);
        }
        return;
        }
    }
#endif
#ifdef MTL5_NATIVE_FAST_GEMM
    // Native SIMD GEMV: preferred over the generic scalar loop for dense
    // contiguous lane types when no external BLAS handled it above.
    //
    // Gated on the Simd* concepts, not the Blas* ones, so the integer lanes are
    // reachable (#451 phase 0). There is no external ?gemv for int32, so this
    // native path is the only one they can take; the BLAS branch above is
    // unreachable for them and needs no extra guard. The result is exact mod
    // 2^32 and bit-identical across lane counts and thread partitions -- the
    // per-row partitioning below is already order-preserving.
    if constexpr (interface::SimdDenseMatrix<M> &&
                  interface::SimdDenseVector<VIn> &&
                  interface::SimdDenseVector<VOut> &&
                  std::is_same_v<typename M::value_type, typename VIn::value_type> &&
                  std::is_same_v<typename M::value_type, typename VOut::value_type>) {
        using T = typename M::value_type;
        MTL5_DISPATCH_HIT(gemv_simd);
        const std::size_t mm = A.num_rows();
        const std::size_t nn = A.num_cols();
        if constexpr (interface::is_row_major_v<M>) {
            // Parallelize over output rows: each y[i] is an independent dot, so
            // the result is bit-identical across thread counts. Grain balances
            // ~64K flops per chunk. Serial by default (MTL5_NUM_THREADS=1).
            const std::size_t grain = interface::row_grain<T>(nn);
            const T* Ap = A.data();
            const T* xp = x.data();
            T* yp = y.data();
            ::mtl::parallel::pool().parallel_for(mm, grain,
                [&](std::size_t b, std::size_t e) {
                    detail::gemv_rowmajor<T>(e - b, nn, Ap + b * nn, nn, xp, yp + b);
                });
        } else {
            // Partition over output rows: each y[i] accumulates its columns in
            // the same order regardless of the row sub-block, so the result is
            // bit-identical across thread counts. The column stride (lda = mm) is
            // preserved for the sub-block; A + b offsets to row b.
            const std::size_t grain = interface::row_grain<T>(nn);
            const T* Ap = A.data();
            const T* xp = x.data();
            T* yp = y.data();
            ::mtl::parallel::pool().parallel_for(mm, grain,
                [&](std::size_t b, std::size_t e) {
                    detail::gemv_colmajor<T>(e - b, nn, Ap + b, mm, xp, yp + b);
                });
        }
        return;
    }
#endif
    // Everything the accelerated paths could not take -- every software-emulated
    // format among them -- lands here, and lands here THREADED (#446).
    MTL5_DISPATCH_HIT(gemv_generic);
    detail::mult_generic_par(A, x, y);
    }
    }
}

namespace detail {

/// Whether mult<Accumulator>(A, B, C), mat*mat, calls ?gemm: dense float or
/// double operands of one element type under the default accumulator, in any
/// mix of orientations (#849; before, only A, B and C of one orientation did).
/// Nested conditions, not one conjunction: `&&` in a constant expression
/// still instantiates every operand it names, and the value types are only
/// looked at once the operands are known dense.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_blas_v = [] {
#ifdef MTL5_HAS_BLAS
    if constexpr (interface::accumulator_allows_blas_v<Accumulator> &&
                  interface::BlasDenseMatrix<MA> && interface::BlasDenseMatrix<MB> &&
                  interface::BlasDenseMatrix<MC>)
        return std::is_same_v<typename MA::value_type, typename MC::value_type> &&
               std::is_same_v<typename MB::value_type, typename MC::value_type>;
    else
        return false;
#else
    return false;
#endif
}();

} // namespace detail

namespace detail {

/// Whether M is a dense2D in host memory: its elements are data()[0, size())
/// with no padding, in either orientation, so one row or one column of it is
/// a contiguous vector (#1161).
template <typename M>
inline constexpr bool host_dense2D_v = false;
template <typename V, typename P>
inline constexpr bool host_dense2D_v<mat::dense2D<V, P>> =
    std::is_same_v<::mtl::detail::memory_space_of_t<P>, memory_space::host>;

/// The elements of a host dense2D with one row or one column, as a vector
/// over its storage: read-only for an input, writing through for C.
template <typename V, typename P>
auto as_vector(const mat::dense2D<V, P>& M) {
    using params = vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::read_only, std::size_t>;
    return vec::dense_vector<V, params>(static_cast<std::size_t>(M.size()), M.data());
}
template <typename V, typename P>
    requires (!std::is_same_v<typename P::storage, tag::read_only>)
auto as_vector(mat::dense2D<V, P>& M) {
    return vec::dense_vector<V>(static_cast<std::size_t>(M.size()), M.data());
}

/// A host dense2D's transpose, read-only over the same storage: a row-major
/// r x c buffer is the column-major c x r transpose (#1161).
template <typename V, typename P>
auto transposed_storage(const mat::dense2D<V, P>& M) {
    using other  = std::conditional_t<std::is_same_v<typename P::orientation, tag::row_major>, tag::col_major,
                                      tag::row_major>;
    using params = mat::parameters<other, c_index, mat::non_fixed::dimensions, tag::read_only, typename P::size_type>;
    return mat::dense2D<V, params>(static_cast<typename params::size_type>(M.num_cols()),
                                   static_cast<typename params::size_type>(M.num_rows()), M.data());
}

/// C = op(A, B) through a temporary of C's own type, then copy-assigned into C,
/// which writes a non-owning C's buffer in place (#833). For a C that shares
/// storage with an input: the kernels write C while they still read A and B.
template <typename MC, typename F>
void mult_mat_via_temporary(MC& C, F&& compute) {
    MC t(C.num_rows(), C.num_cols());
    compute(t);
    C = t;
}


/// Whether mult can route an aliased C through mult_mat_via_temporary: C's
/// type can be made at C's size and copy-assigned. Every matrix mult writes
/// can (dense2D, compressed2D).
template <typename MC>
inline constexpr bool mult_mat_temporary_ok_v =
    std::is_constructible_v<MC, typename MC::size_type, typename MC::size_type> &&
    std::is_copy_assignable_v<MC>;

} // namespace detail

/// mat*mat multiply into pre-allocated C: C = A * B.
///
/// Mixed precision: pass an explicit `Accumulator` to sum each C element in a
/// precision distinct from the operand element type (e.g. `mult<float>(A, B, C)`
/// with bfloat16 A/B accumulates in fp32); the accumulator is rounded out to C's
/// element type on store, so C's type selects the output precision. The default
/// `Accumulator = void` keeps the BLAS / native-fast / generic dispatch
/// unchanged. The mixed path is the generic kernel (scalar; SIMD is #165).
template <typename Accumulator = void, Matrix MA, Matrix MB, Matrix MC>
void mult(const MA& A, const MB& B, MC& C) {
    assert(A.num_cols() == B.num_rows());
    assert(A.num_rows() == C.num_rows());
    assert(B.num_cols() == C.num_cols());
    // One-based operands are multiplied through zero-based views of their
    // elements: every path below addresses them from index 0 (issue 1133).
    // An expression is left to the dense copy below, which reads it from its
    // base, so that the overlap checks see the copy's storage.
    if constexpr ((detail::one_based_v<MA> && !detail::holds_expression_v<MA>) ||
                  (detail::one_based_v<MB> && !detail::holds_expression_v<MB>) ||
                  detail::one_based_v<MC>) {
        detail::zero_based_operand<const MA> a(A);
        detail::zero_based_operand<const MB> b(B);
        detail::zero_based_operand<MC> c(C);
        mult<Accumulator>(a.get(), b.get(), c.get());
        return;
    }
#ifdef MTL5_HAS_DEVICE_BACKEND
    // Operands all in one backend's memory run on its device (#1017); the
    // backend handles aliasing itself.
    if constexpr (interface::device::gemm_dispatches_v<Accumulator, MA, MB, MC>) {
        interface::device::gemm(A, B, C);
        return;
    }
#endif
    // Nothing to write: before an expression operand is evaluated (a 200000 x
    // 200000 S + S with a 200000 x 0 C would build 320 GB, issue 886).
    if (C.num_rows() == 0 || C.num_cols() == 0) return;
    // A lazy expression operand (C + C, 2 * A, ...), or a view of one, is
    // evaluated once into a dense matrix of its own element type first:
    // storage_overlaps can't see the storage behind it, so
    // f(S, C + C, ..., C) read C while writing it -- mult(S, C + C, C) gave
    // [[8,12],[22,32]] for [[8,12],[8,12]] (issue 886) -- and a product read
    // each element of the expression many times.
    if constexpr (detail::holds_expression_v<MA>) {
        const auto Am = detail::dense_copy(A);
        return mult<Accumulator>(Am, B, C);
    }
    if constexpr (detail::holds_expression_v<MB>) {
        const auto Bm = detail::dense_copy(B);
        return mult<Accumulator>(A, Bm, C);
    }
    // Every kernel writes C while it still reads A and B, so a C that shares
    // storage with either -- the same matrix, as in mult(A, B, A), or a matrix
    // over part of the same buffer -- is computed through a temporary, in every
    // build (#855), as the matrix-vector mult does (#840). It was a debug-only
    // assert that saw only the same object.
    if constexpr (detail::mult_mat_temporary_ok_v<MC>) {
        if (detail::storage_overlaps(C, A) || detail::storage_overlaps(C, B)) {
            detail::mult_mat_via_temporary(C, [&](MC& t) { mult<Accumulator>(A, B, t); });
            return;
        }
    } else {
        assert(!detail::storage_overlaps(C, A) && "mult: C must not alias A");
        assert(!detail::storage_overlaps(C, B) && "mult: C must not alias B");
    }

    // Sparse (CSR) x row-major dense (#550): walk A's stored entries instead of
    // reading A(r, k) by binary search for every (r, c, k).
    if constexpr (std::is_void_v<Accumulator> && interface::is_compressed2D_v<MA> &&
                  detail::row_major_contiguous_v<MB> && detail::row_major_contiguous_v<MC>) {
        detail::mult_sparse_csr_dense_par(A, B, C);
        return;
    }
    // Sparse (CSR) A with any other B, or an Accumulator, into a dense C
    // (issue 886): still walk A's stored entries.
    if constexpr (interface::is_compressed2D_v<MA> && !interface::is_compressed2D_v<MC>) {
        detail::mult_sparse_csr_any<Accumulator>(A, B, C);
        return;
    }

    if constexpr (!interface::accumulator_allows_blas_v<Accumulator>) {
#ifdef MTL5_NATIVE_FAST_GEMM
        // SIMD widening fast path (#176): float operands accumulated in fp64
        // through the blocked GEMM, reusing the micro-kernel's widening load.
        // Restricted to the float->double case on dense contiguous matrices;
        // every other custom accumulator uses the generic scalar kernel below.
        if constexpr (std::is_same_v<Accumulator, double> &&
                      std::is_same_v<typename MA::value_type, float> &&
                      std::is_same_v<typename MB::value_type, float> &&
                      std::is_same_v<typename MC::value_type, double> &&
                      interface::BlasDenseMatrix<MA> &&
                      interface::BlasDenseMatrix<MB> &&
                      interface::BlasDenseMatrix<MC>) {
            const std::size_t M = A.num_rows();
            const std::size_t N = B.num_cols();
            const std::size_t K = A.num_cols();
            const std::ptrdiff_t a_rs = interface::is_row_major_v<MA> ? static_cast<std::ptrdiff_t>(A.num_cols()) : 1;
            const std::ptrdiff_t a_cs = interface::is_row_major_v<MA> ? 1 : static_cast<std::ptrdiff_t>(A.num_rows());
            const std::ptrdiff_t b_rs = interface::is_row_major_v<MB> ? static_cast<std::ptrdiff_t>(B.num_cols()) : 1;
            const std::ptrdiff_t b_cs = interface::is_row_major_v<MB> ? 1 : static_cast<std::ptrdiff_t>(B.num_rows());
            const unsigned nthreads = detail::gemm_default_threads();
            MTL5_DISPATCH_HIT(gemm_blocked);
            if constexpr (interface::is_row_major_v<MC>) {
                detail::gemm_blocked<double, float>(M, N, K, math::one<double>(),
                                                    A.data(), a_rs, a_cs,
                                                    B.data(), b_rs, b_cs,
                                                    math::zero<double>(), C.data(), N, nthreads);
            } else {
                detail::gemm_blocked<double, float>(N, M, K, math::one<double>(),
                                                    B.data(), b_cs, b_rs,
                                                    A.data(), a_cs, a_rs,
                                                    math::zero<double>(), C.data(), M, nthreads);
            }
            return;
        }
#endif
#ifdef MTL5_NATIVE_FAST_GEMM
        // The integer analogue: 8- or 16-bit operands accumulated in 32 bits
        // through the same blocked nest and the same widening load.
        //
        // This is the WIDEN-ON-LOAD path, not the hardware quad product. It
        // promotes narrow operands into int32 lanes and does an ordinary
        // multiply-add, so it captures the memory-traffic win -- an int8 GEMM
        // reads an eighth of the bytes of an fp64 one -- but not `vpdpbusd`.
        //
        // That kernel now exists: see `mult_quad` below, which is FASTER here
        // (1.26x symmetric, 1.64x for u8 x i8) even on a machine that only
        // emulates the instruction. This path is deliberately NOT rerouted to
        // it -- both are correct for an (i8,i8) pair, so switching silently
        // would destroy the within-machine control the benchmark needs, and
        // nothing in a timing can tell the two apart afterwards. The default
        // moves when there is a measurement behind it.
        //
        // Same signedness on both operands and the accumulator, matching
        // batch::load_widen: a mixed pair is a question about the caller's
        // intent, not something to guess at.
        if constexpr (std::is_integral_v<Accumulator> &&
                      simd::is_lane_v<Accumulator> &&
                      std::is_same_v<typename MC::value_type, Accumulator> &&
                      std::is_same_v<typename MA::value_type, typename MB::value_type> &&
                      std::is_integral_v<typename MA::value_type> &&
                      (sizeof(typename MA::value_type) < sizeof(Accumulator)) &&
                      (std::is_signed_v<typename MA::value_type> ==
                       std::is_signed_v<Accumulator>) &&
                      interface::SimdDenseMatrix<MC> &&
                      interface::ContiguousMatrixData<MA> &&
                      interface::ContiguousMatrixData<MB>) {
            using TAB = typename MA::value_type;
            const std::size_t M = A.num_rows();
            const std::size_t N = B.num_cols();
            const std::size_t K = A.num_cols();
            const std::ptrdiff_t a_rs = interface::is_row_major_v<MA> ? static_cast<std::ptrdiff_t>(A.num_cols()) : 1;
            const std::ptrdiff_t a_cs = interface::is_row_major_v<MA> ? 1 : static_cast<std::ptrdiff_t>(A.num_rows());
            const std::ptrdiff_t b_rs = interface::is_row_major_v<MB> ? static_cast<std::ptrdiff_t>(B.num_cols()) : 1;
            const std::ptrdiff_t b_cs = interface::is_row_major_v<MB> ? 1 : static_cast<std::ptrdiff_t>(B.num_rows());
            const unsigned nthreads = detail::gemm_default_threads();
            MTL5_DISPATCH_HIT(gemm_blocked);
            if constexpr (interface::is_row_major_v<MC>) {
                detail::gemm_blocked<Accumulator, TAB>(M, N, K, math::one<Accumulator>(),
                                                       A.data(), a_rs, a_cs,
                                                       B.data(), b_rs, b_cs,
                                                       math::zero<Accumulator>(), C.data(), N, nthreads);
            } else {
                detail::gemm_blocked<Accumulator, TAB>(N, M, K, math::one<Accumulator>(),
                                                       B.data(), b_cs, b_rs,
                                                       A.data(), a_cs, a_rs,
                                                       math::zero<Accumulator>(), C.data(), M, nthreads);
            }
            return;
        }
#endif
        // Custom accumulator: external BLAS / native-fast GEMM use hardware-fixed
        // accumulation, so route to the accumulator-aware generic kernel -- which
        // still partitions its output rows across the pool (#446).
        MTL5_DISPATCH_HIT(gemm_generic);
        detail::mult_generic_par<Accumulator>(A, B, C);
        return;
    } else {

    // One column of C, or one row, is a matrix-vector product (#1161): C = A b,
    // or C^T = B^T a^T. The gemm kernels have little to work with there: the
    // generic i-k-j loop updates one element of C at every k, a chain of loads
    // and stores, and ran 10 to 40 times slower than mult(A, x, y) at 4096.
    // Without BLAS or the native-fast GEMM, the generic gemv sums each
    // element in the generic gemm's order, so the bits agree where the
    // compiler does not contract (see docs/performance/ikj-gemm-and-crs-dense.md).
    // The BLAS and SIMD builds take their gemv rather than their gemm, each
    // summing in its own order. Only host memory: a dense2D in a device
    // space keeps its own path.
    if constexpr (detail::host_dense2D_v<MB> && detail::host_dense2D_v<MC>) {
        if (C.num_cols() == 1) {
            auto y = detail::as_vector(C);
            mult(A, detail::as_vector(B), y);
            return;
        }
        // One row only for built-in arithmetic types: the matrix-vector
        // kernels form B(k, c) * a(k), the gemm's terms with the factors
        // swapped, which a scalar type whose product does not commute
        // would compute differently.
        if constexpr (detail::host_dense2D_v<MA> && std::is_arithmetic_v<typename MA::value_type> &&
                      std::is_arithmetic_v<typename MB::value_type>) {
            if (C.num_rows() == 1) {
                auto y = detail::as_vector(C);
                mult(detail::transposed_storage(B), detail::as_vector(A), y);
                return;
            }
        }
    }

#ifdef MTL5_HAS_BLAS
    // ?gemm takes one element type, so mixed operands (float A, double B and C)
    // take the generic kernel, as on the native-fast path below (#824: they
    // did not compile here). Any mix of orientations goes to ?gemm (#849): a
    // row-major r x c buffer is the column-major c x r transpose, which ?gemm
    // reads through its 'T' flag. is_row_major_v needs M::orientation, which
    // compressed2D and transposed_view do not have; the trait is false for
    // them, so it is only named once the operands are known dense.
    if constexpr (detail::gemm_dispatches_blas_v<Accumulator, MA, MB, MC>) {
        using T = typename MC::value_type;
        // BLAS takes int dimensions: a larger product takes the paths below
        // (issue 886); the casts truncated.
        const auto imax = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (static_cast<std::size_t>(A.num_rows()) <= imax && static_cast<std::size_t>(B.num_cols()) <= imax &&
            static_cast<std::size_t>(A.num_cols()) <= imax) {
        int m = static_cast<int>(A.num_rows());
        int n = static_cast<int>(B.num_cols());
        int k = static_cast<int>(A.num_cols());
        T alpha = math::one<T>();
        T beta  = math::zero<T>();
        // A leading dimension must be >= max(1, rows) even when that operand
        // is empty: BLIS rejects k == 0 with ld 0 and leaves C untouched,
        // where OpenBLAS accepts it and zeroes C.
        auto ld = [](int d) { return d < 1 ? 1 : d; };
        MTL5_DISPATCH_HIT(gemm_blas);
        constexpr bool ra = interface::is_row_major_v<MA>;
        constexpr bool rb = interface::is_row_major_v<MB>;
        if constexpr (interface::is_row_major_v<MC>) {
            // ?gemm writes a column-major C, and a row-major C is the
            // column-major C^T = B^T A^T (n x m, ldc = n). A row-major B's
            // buffer is B^T (n x k, ld n) as it stands; a column-major one is
            // B (k x n, ld k), read transposed. Likewise A^T: row-major A is
            // A^T (k x m, ld k), column-major A is A (m x k, ld m).
            interface::blas::gemm(rb ? 'N' : 'T', ra ? 'N' : 'T', n, m, k, alpha,
                                  B.data(), ld(rb ? n : k), A.data(), ld(ra ? k : m),
                                  beta, C.data(), ld(n));
        } else {
            // A column-major A is A (m x k, ld m); a row-major one is A^T
            // (k x m, ld k), read transposed. Likewise B: column-major is B
            // (k x n, ld k), row-major is B^T (n x k, ld n).
            interface::blas::gemm(ra ? 'T' : 'N', rb ? 'T' : 'N', m, n, k, alpha,
                                  A.data(), ld(ra ? k : m), B.data(), ld(rb ? n : k),
                                  beta, C.data(), ld(m));
        }
        return;
        }
    }
#endif
#ifdef MTL5_NATIVE_FAST_GEMM
    // Native blocked GEMM: preferred over the generic triple loop for dense
    // contiguous matrices when no external BLAS handled it above.
    //
    // Gated on the Simd concepts, so int32 matrices reach the blocked nest too.
    // There is no external ?gemm for int32, so the BLAS branch above cannot have
    // taken them, and the generic triple loop is what they were falling to.
    if constexpr (interface::SimdDenseMatrix<MA> &&
                  interface::SimdDenseMatrix<MB> &&
                  interface::SimdDenseMatrix<MC> &&
                  std::is_same_v<typename MA::value_type, typename MC::value_type> &&
                  std::is_same_v<typename MB::value_type, typename MC::value_type>) {
        using T = typename MC::value_type;
        const std::size_t M = A.num_rows();
        const std::size_t N = B.num_cols();
        const std::size_t K = A.num_cols();
        // Tightly-packed dense layout: ld = ncols (row-major) or nrows (col-major).
        const std::ptrdiff_t a_rs = interface::is_row_major_v<MA> ? static_cast<std::ptrdiff_t>(A.num_cols()) : 1;
        const std::ptrdiff_t a_cs = interface::is_row_major_v<MA> ? 1 : static_cast<std::ptrdiff_t>(A.num_rows());
        const std::ptrdiff_t b_rs = interface::is_row_major_v<MB> ? static_cast<std::ptrdiff_t>(B.num_cols()) : 1;
        const std::ptrdiff_t b_cs = interface::is_row_major_v<MB> ? 1 : static_cast<std::ptrdiff_t>(B.num_rows());
        const unsigned nthreads = detail::gemm_default_threads();
        MTL5_DISPATCH_HIT(gemm_blocked);
        if constexpr (interface::is_row_major_v<MC>) {
            detail::gemm_blocked<T>(M, N, K, math::one<T>(),
                                    A.data(), a_rs, a_cs,
                                    B.data(), b_rs, b_cs,
                                    math::zero<T>(), C.data(), N, nthreads);
        } else {
            // Col-major C: compute C^T = B^T * A^T into the same buffer, viewed as
            // a row-major N x M matrix (ld = M). Pack picks up B^T/A^T by swapping
            // each operand's strides.
            detail::gemm_blocked<T>(N, M, K, math::one<T>(),
                                    B.data(), b_cs, b_rs,
                                    A.data(), a_cs, a_rs,
                                    math::zero<T>(), C.data(), M, nthreads);
        }
        return;
    }
#endif
    // Same as the mat*vec tail: whatever the blocked/BLAS gates rejected still
    // gets its output rows spread over the pool (#446).
    MTL5_DISPATCH_HIT(gemm_generic);
    detail::mult_generic_par(A, B, C);
    }
}

/// C = A * B through the QUAD MULTIPLY-ACCUMULATE micro-kernel -- VNNI
/// `vpdpbusd` on x86, `SDOT`/`UDOT` on NEON (#451 phase 5).
///
/// WHY THIS IS A SEPARATE ENTRY POINT and not a silent upgrade inside `mult`.
/// Both kernels are correct for an `(i8, i8)` pair, so making `mult` choose
/// between them would mean the same call measures a different thing on different
/// machines -- and the benchmark README already warns that nothing in a timing
/// distinguishes `vpdpbusd` from its decomposition. The whole reason to build
/// this kernel was to find out what the instruction is worth, and that needs
/// both arms compilable in ONE binary so they can be compared within a machine.
/// The programme has paid for a missing within-machine control once already: the
/// instruction's share looked like 1.42x from a single Zen 4 run and came out at
/// ~1.2x once an i7 could run both arms decomposed. So `mult` is unchanged, this
/// is explicit, and the default flips later with data behind it.
///
/// The operand pair must be one the hardware op accepts -- `(i8,i8)`, `(u8,i8)`
/// or `(u8,u8)`, accumulating in the matching 32-bit type. `(i8,u8)` is rejected
/// rather than reordered: unlike a dot product a GEMM is NOT symmetric in its
/// operands, so there is no argument swap that fixes it for the caller, and
/// `(u8,i8)` -- unsigned activations against signed weights -- is the shape
/// quantized inference actually produces.
///
/// Falls back to the accumulator-aware generic loop when the matrices are not
/// dense and contiguous, so this is always correct, never merely fast. One case
/// is worth naming: COLUMN-MAJOR C is computed as C^T = B^T A^T, which swaps the
/// operand order, and `(u8,i8)` swapped is `(i8,u8)` -- not a pairing the
/// instruction has. That combination therefore takes the generic loop. The
/// symmetric pairs are unaffected.
template <typename Accumulator, Matrix MA, Matrix MB, Matrix MC>
void mult_quad(const MA& A, const MB& B, MC& C) {
    assert(A.num_cols() == B.num_rows());
    assert(A.num_rows() == C.num_rows());
    assert(B.num_cols() == C.num_cols());
    // As in mult: a C sharing storage with A or B goes through a temporary (#855).
    if constexpr (detail::mult_mat_temporary_ok_v<MC>) {
        if (detail::storage_overlaps(C, A) || detail::storage_overlaps(C, B)) {
            detail::mult_mat_via_temporary(C, [&](MC& t) { mult_quad<Accumulator>(A, B, t); });
            return;
        }
    } else {
        assert(!detail::storage_overlaps(C, A) && "mult_quad: C must not alias A");
        assert(!detail::storage_overlaps(C, B) && "mult_quad: C must not alias B");
    }

    using TA = typename MA::value_type;
    using TB = typename MB::value_type;
#ifdef MTL5_NATIVE_FAST_GEMM
    // The layout gate comes FIRST, and `orientation` is part of it. `Matrix` does
    // not require that alias -- a sparse matrix and a transposed view both lack
    // it -- and `interface::is_row_major_v` has no default, so naming it outside
    // a discarded branch turns "falls back to the generic loop" into a hard
    // compile error for exactly the types the fallback exists for.
    if constexpr (interface::SimdDenseMatrix<MC> &&
                  interface::ContiguousMatrixData<MA> &&
                  interface::ContiguousMatrixData<MB> &&
                  std::is_same_v<typename MC::value_type, Accumulator> &&
                  requires { typename MA::orientation;
                             typename MB::orientation;
                             typename MC::orientation; }) {
    // Row-major C keeps the operand order, so the pair is (TA, TB); col-major C
    // computes C^T = B^T A^T and therefore needs (TB, TA) to be a pairing too.
    constexpr bool row_major_c = interface::is_row_major_v<MC>;
    constexpr bool kernel_ok = row_major_c ? detail::is_quad_gemm<Accumulator, TA, TB>()
                                           : detail::is_quad_gemm<Accumulator, TB, TA>();
    if constexpr (kernel_ok) {
        const std::size_t M = A.num_rows();
        const std::size_t N = B.num_cols();
        const std::size_t K = A.num_cols();
        const std::ptrdiff_t a_rs = interface::is_row_major_v<MA> ? static_cast<std::ptrdiff_t>(A.num_cols()) : 1;
        const std::ptrdiff_t a_cs = interface::is_row_major_v<MA> ? 1 : static_cast<std::ptrdiff_t>(A.num_rows());
        const std::ptrdiff_t b_rs = interface::is_row_major_v<MB> ? static_cast<std::ptrdiff_t>(B.num_cols()) : 1;
        const std::ptrdiff_t b_cs = interface::is_row_major_v<MB> ? 1 : static_cast<std::ptrdiff_t>(B.num_rows());
        const unsigned nthreads = detail::gemm_default_threads();
        constexpr auto kern = detail::gemm_kernel::quad;   // asked for out loud
        if constexpr (row_major_c) {
            detail::gemm_blocked<Accumulator, TA, TB, kern>(
                M, N, K, math::one<Accumulator>(),
                A.data(), a_rs, a_cs, B.data(), b_rs, b_cs,
                math::zero<Accumulator>(), C.data(), N, nthreads);
        } else {
            detail::gemm_blocked<Accumulator, TB, TA, kern>(
                N, M, K, math::one<Accumulator>(),
                B.data(), b_cs, b_rs, A.data(), a_cs, a_rs,
                math::zero<Accumulator>(), C.data(), M, nthreads);
        }
        return;
    }
    }
#endif
    static_assert(simd::QuadPair<TA, TB>,
                  "mult_quad takes an 8-bit operand pair the hardware op accepts -- "
                  "(i8,i8), (u8,i8) or (u8,u8). (i8,u8) is absent on purpose: a GEMM "
                  "is not symmetric in its operands, so swapping is the caller's "
                  "decision, not this function's");
    detail::mult_generic_par<Accumulator>(A, B, C);
}

#ifdef MTL5_HAS_DEVICE_BACKEND
/// mult for operands in device memory (#1017): Metal private buffers, CUDA
/// device memory. They are not Matrix or Vector, which need host element
/// access, so the overloads above do not take them; these hand them to their
/// backend. Operands in shared memory are host-accessible, take the overloads
/// above, and reach the backend from there.
template <typename Accumulator = void, typename MA, typename MB, typename MC>
    requires (interface::device::gemm_dispatches_v<Accumulator, MA, MB, MC>
              && !(Matrix<MA> && Matrix<MB> && Matrix<MC>))
void mult(const MA& A, const MB& B, MC& C) {
    assert(A.num_cols() == B.num_rows());
    assert(A.num_rows() == C.num_rows());
    assert(B.num_cols() == C.num_cols());
    interface::device::gemm(A, B, C);
}

template <typename Accumulator = void, typename M, typename VIn, typename VOut>
    requires (interface::device::gemv_dispatches_v<Accumulator, M, VIn, VOut>
              && !(Matrix<M> && Vector<VIn> && Vector<VOut>))
void mult(const M& A, const VIn& x, VOut& y) {
    assert(A.num_cols() == x.size());
    assert(A.num_rows() == y.size());
    interface::device::gemv(A, x, y);
}
#endif

} // namespace mtl
