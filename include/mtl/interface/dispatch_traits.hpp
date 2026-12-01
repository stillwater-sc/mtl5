#pragma once
// MTL5 -- Compile-time traits for BLAS/LAPACK dispatch decisions
// Used by operation files to select hardware-accelerated paths when available.

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <complex>
#include <mtl/tag/orientation.hpp>
#include <mtl/mat/compressed2D.hpp>
#include <mtl/mtl_fwd.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/simd/batch.hpp>

namespace mtl::interface {

/// True for scalar types supported by standard BLAS/LAPACK (float, double).
template <typename T>
inline constexpr bool is_blas_scalar_v =
    std::is_same_v<T, float> || std::is_same_v<T, double>;

/// True for complex scalar types backed by LAPACK (complex<float>, complex<double>).
/// These route Hermitian eigensolves to cheev/zheev.
template <typename T>
inline constexpr bool is_lapack_complex_v = false;
template <typename T>
inline constexpr bool is_lapack_complex_v<std::complex<T>> = is_blas_scalar_v<T>;

/// Whether the requested accumulator policy permits a hardware-fixed BLAS /
/// native-fast path. External BLAS/LAPACK (and the blocked native GEMM)
/// accumulate inner products in a fixed precision and cannot honor a
/// caller-selected accumulator or result type, so ANY non-default accumulator
/// (`Accumulator != void`) MUST fall to the native (generic) kernel -- even for
/// float/double operands (e.g. a double accumulator over float storage). The
/// default `void` selects today's accelerated dispatch. Operations gate their
/// BLAS path on this predicate.
template <typename Accumulator>
inline constexpr bool accumulator_allows_blas_v = std::is_void_v<Accumulator>;

// -- Where the data lives (#223) ----------------------------------------------
//
// Every fast path in this header hands data() to code that runs on the host:
// a BLAS or LAPACK routine, an mtl::simd kernel, or the thread pool. Before
// #223 every container's storage was host memory, so "has data()" implied
// "the host may read data()". A container now carries a memory space
// (Parameters::memory_space), and the dispatch ladders can key on it: the
// host-path concepts below require host-resident data, and each device
// backend (#225) adds its own concepts keyed on the runtime its operands
// belong to (#1017).

/// The memory space of a container type: M::memory_space where M names one,
/// otherwise memory_space::host, as for expressions, views and user types,
/// which all address host memory.
template <typename M>
using memory_space_t = ::mtl::detail::memory_space_of_t<std::remove_cvref_t<M>>;

/// Whether host code, and so every dispatch target in this header, may read
/// M's elements.
template <typename M>
inline constexpr bool host_resident_v = memory_space_t<M>::host_accessible;

/// Whether M's elements live in memory space Space.
template <typename M, typename Space>
inline constexpr bool in_memory_space_v = std::is_same_v<memory_space_t<M>, Space>;

/// The device runtime M's elements belong to (#1017): R for a container in
/// memory_space::device<R>, shared<R> or pinned<R>; runtime::none for host
/// memory, expressions, views and user types.
template <typename M>
using runtime_of_t = ::mtl::detail::runtime_of_space_t<memory_space_t<M>>;

/// Whether every operand belongs to one device runtime (#1017). Host operands
/// (runtime::none) do not count as a runtime: a device backend's concept
/// requires this, and device accessibility, so an operand of one runtime never
/// reaches another runtime's library.
template <typename M, typename... Ms>
inline constexpr bool same_runtime_v =
    !std::is_same_v<runtime_of_t<M>, ::mtl::runtime::none>
    && (std::is_same_v<runtime_of_t<M>, runtime_of_t<Ms>> && ...);

/// Whether runtime R's devices can compute in T (#1017): false for double on a
/// device without FP64. False for runtime::none, which has no devices.
template <typename R, typename T>
inline constexpr bool runtime_supports_v = [] {
    if constexpr (::mtl::DeviceRuntime<R>) return static_cast<bool>(R::template supports<T>);
    else return false;
}();

/// Concept satisfied by dense matrix types eligible for BLAS/LAPACK dispatch.
/// Requires: float/double value_type, host-resident contiguous data() pointer,
/// num_rows/num_cols.
template <typename M>
concept BlasDenseMatrix =
    is_blas_scalar_v<typename M::value_type> && host_resident_v<M> &&
    requires(const M& m) {
        { m.data() } -> std::convertible_to<const typename M::value_type*>;
        { m.num_rows() };
        { m.num_cols() };
    };

/// Concept satisfied by dense matrix types eligible for complex-Hermitian
/// LAPACK dispatch (cheev/zheev). Same shape as BlasDenseMatrix but for a
/// complex<float/double> value_type. The caller is responsible for the matrix
/// actually being Hermitian; only the storage/scalar shape is checked here.
template <typename M>
concept BlasHermitianMatrix =
    is_lapack_complex_v<typename M::value_type> && host_resident_v<M> &&
    requires(const M& m) {
        { m.data() } -> std::convertible_to<const typename M::value_type*>;
        { m.num_rows() };
        { m.num_cols() };
    };

/// True when a vector type's storage is CONTIGUOUS -- `data()[i]` IS element i.
///
/// Every fast path below hands `data()` to a kernel that walks it with unit
/// stride, so this is a precondition of dispatching there at all. Asking only
/// for `data()` and `size()` did not establish it: `vec::strided_vector_ref`
/// supplies both while storing element i at `data()[i * stride()]`, so it was
/// accepted by `BlasDenseVector` and every operation gated on it read the wrong
/// elements and returned a confident wrong answer. Measured on a stride-2 view:
/// `dot_real` gave 14 where the answer is 44. A column of a row-major matrix is
/// exactly such a view, which is the case that makes this worth catching.
///
/// A type qualifies when it either has no stride notion at all -- `data()` and
/// `size()` are then the whole layout, which is what these concepts always
/// assumed -- or pins its stride to 1 at COMPILE time, as `vec::dense_vector`
/// does with `static constexpr size_type stride() { return 1; }`.
///
/// A runtime stride cannot qualify: `strided_vector_ref::stride()` is an
/// instance value, so no concept can admit only its unit-stride objects. Those
/// types take the generic element-wise loop instead, which indexes through
/// `operator()` and is correct for any stride. That costs a stride-1
/// `strided_vector_ref` its fast path -- the right side to err on, and
/// recoverable later with a runtime `stride() == 1` check at the call sites if
/// it ever measures.
template <typename V>
concept ContiguousVector =
    host_resident_v<V> &&                        // host code walks data() (#223)
    (!requires(const V& v) { v.stride(); } ||    // no stride notion
     requires { requires V::stride() == 1; });   // ... or unit stride, statically

/// Concept satisfied by dense vector types eligible for BLAS dispatch.
/// Requires: float/double value_type, contiguous unit-stride storage, size().
template <typename V>
concept BlasDenseVector =
    is_blas_scalar_v<typename V::value_type> &&
    ContiguousVector<V> &&
    requires(const V& v) {
        { v.data() } -> std::convertible_to<const typename V::value_type*>;
        { v.size() };
    };

/// Concept satisfied by dense vector types eligible for MTL5's OWN SIMD kernels.
///
/// Strictly wider than `BlasDenseVector`: same storage shape (contiguous
/// `data()`, `size()`), but the value type only has to be a lane `mtl::simd`
/// can hold -- float, double, int32_t, uint32_t -- rather than a type an
/// external BLAS has a symbol for. The two are distinct on purpose: there is no
/// `sdot` for int32, so the integer lanes are reachable ONLY through the native
/// path, and gating them on the BLAS predicate is what kept them on the generic
/// scalar loop (#451).
template <typename V>
concept SimdDenseVector =
    simd::is_lane_v<typename V::value_type> &&
    ContiguousVector<V> &&
    requires(const V& v) {
        { v.data() } -> std::convertible_to<const typename V::value_type*>;
        { v.size() };
    };

/// Concept satisfied by dense vector types whose element type is not a lane but
/// can be WIDENED into one by a dot-product accumulate -- 16-bit integers, as of
/// #451 phase 2.
///
/// Separate from `SimdDenseVector` because these types are operands, not lanes:
/// `batch<std::int16_t>` does not exist, and the only kernel that accepts them
/// is `reduce_dot_widen`, which never materializes one.
template <typename V>
concept SimdNarrowVector =
    simd::is_widenable_v<typename V::value_type> &&
    ContiguousVector<V> &&
    requires(const V& v) {
        { v.data() } -> std::convertible_to<const typename V::value_type*>;
        { v.size() };
    };

/// Concept satisfied by dense vector types of an 8-bit element that the quad
/// multiply-accumulate can widen into a 32-bit lane (#451 phase 3).
///
/// Distinct from `SimdNarrowVector` because the operations differ in more than
/// width: the pairwise op takes two operands of the SAME type, while the quad op
/// accepts three PAIRINGS, one of them mixed-signedness -- and that mixed one is
/// the native instruction. So the pairing, not the element type alone, decides
/// what is dispatchable; see `mtl::quad_int_dot`.
template <typename V>
concept SimdQuadVector =
    simd::is_quad_widenable_v<typename V::value_type> &&
    ContiguousVector<V> &&
    requires(const V& v) {
        { v.data() } -> std::convertible_to<const typename V::value_type*>;
        { v.size() };
    };

/// Storage shape only: contiguous `data()` plus dimensions, with NO constraint
/// on the element type.
///
/// Needed where the element type is constrained separately and is not a lane at
/// all -- the widening GEMM's operands are 8- or 16-bit, narrower than anything
/// `batch<>` holds, so `SimdDenseMatrix` cannot describe them. Splitting the
/// layout requirement from the type requirement keeps each predicate saying one
/// thing.
template <typename M>
concept ContiguousMatrixData =
    host_resident_v<M> &&                        // host code walks data() (#223)
    requires(const M& m) {
        { m.data() } -> std::convertible_to<const typename M::value_type*>;
        { m.num_rows() };
        { m.num_cols() };
    };

/// Concept satisfied by dense matrix types eligible for MTL5's own SIMD
/// kernels -- `BlasDenseMatrix` widened to every `mtl::simd` lane type, for the
/// same reason as `SimdDenseVector`.
template <typename M>
concept SimdDenseMatrix =
    simd::is_lane_v<typename M::value_type> && host_resident_v<M> &&
    requires(const M& m) {
        { m.data() } -> std::convertible_to<const typename M::value_type*>;
        { m.num_rows() };
        { m.num_cols() };
    };

// -- Threading eligibility ---------------------------------------------------
//
// "May this be handed to OpenBLAS / a SIMD micro-kernel?" and "may this be split
// across cores?" are DIFFERENT questions, and `is_blas_scalar_v` used to answer
// both (#446). It has to answer the first: `cblas_dgemm` needs real doubles, and
// `batch<>` needs a lane the ISA has. It has no business answering the second --
// a row partition hands each worker a disjoint set of output elements and calls
// the SAME per-element code the serial loop would, whatever that element type is.
//
// The cost of conflating them was that every emulated format -- posit, cfloat,
// lns, the dd/qd cascades -- ran its dense GEMV/GEMM on one core. Measured on an
// i7 with 12 cores, GEMM n=64: `double` 0.00038s -> 0.00016s from 1 to 4 threads,
// while `posit<32,2>` sat at 1.107s -> 1.115s and `cfloat<32,8>` at 0.157s ->
// 0.140s. Those are the formats that run 100x-6000x a native flop, i.e. exactly
// where the cores were worth having. `mat::operator*(compressed2D,
// dense_vector)` had already been threading its row loop for any value type; the
// concepts below say the same thing for the dense path.

/// Concept satisfied by dense matrix types whose OUTPUT ROWS may be partitioned
/// across threads: the storage shape only, with NO constraint on the element type.
///
/// Structurally identical to `ContiguousMatrixData` today, and deliberately a
/// separate name: the two record different reasons. `ContiguousMatrixData` says
/// "a kernel may walk `data()` with a stride"; this says "distinct rows are
/// distinct objects, so distinct threads may write them". Requiring `data()` is
/// not because the threaded generic kernel uses the pointer -- it indexes through
/// `operator()` like the serial one -- but because owning contiguous storage is
/// the cheap, conservative proxy for "plain dense matrix, element access is a
/// pure read, no lazily-populated or shared internal state". Expression templates
/// and views, which may have either, are excluded and stay serial.
template <typename M>
concept ThreadableDenseMatrix = ContiguousMatrixData<M>;

/// Concept satisfied by dense vector types usable as an operand or an output of a
/// row-partitioned kernel. Same reasoning as `ThreadableDenseMatrix`, plus the
/// `ContiguousVector` stride check that every other dense-shape concept here
/// carries.
template <typename V>
concept ThreadableDenseVector =
    ContiguousVector<V> &&
    requires(const V& v) {
        { v.data() } -> std::convertible_to<const typename V::value_type*>;
        { v.size() };
    };

/// Iteration units that make one parallel chunk worth dispatching, for element
/// type `T`.
///
/// A chunk must hold enough work to amortize the pool's condition-variable
/// handoff, and "enough" is a WALL-CLOCK quantity, so counting operations only
/// works if you know what an operation costs. 65536 is the budget the native
/// paths have always used, and it is right for a type whose multiply-add is one
/// instruction.
///
/// A class-type scalar is not that type. Its multiply-add is at minimum a
/// non-inlined call, and for the software-emulated formats this predicate exists
/// to serve it measures 100x-6000x a `double` flop (#446). Charging them the same
/// 65536 units per chunk asks for hundreds of times more wall-clock per chunk
/// than the handoff needs, and the cost is paid in PARALLELISM, not overhead:
/// `parallel_for` caps the team at `n / grain` chunks, so a posit GEMM at n=64
/// (4096 units per output row -> grain 16) would form 4 chunks and leave half of
/// an 8-way pool idle on a problem that already takes a second. 1024 units keeps
/// the chunk far above the handoff cost for any emulated format while letting the
/// small-n case fill the pool.
///
/// `std::is_arithmetic_v` is the split because it is exactly the line between
/// "the hardware does this" and "software does this". `std::complex<double>` is
/// class-typed and lands on the smaller budget -- a few times too small rather
/// than orders of magnitude too large, which is the safe side to miss on.
template <typename T>
inline constexpr std::size_t parallel_chunk_units =
    std::is_arithmetic_v<T> ? std::size_t{65536} : std::size_t{1024};

/// Grain (in output rows) for a kernel that partitions over rows, given the work
/// each row costs in iteration units -- `num_cols()` for a GEMV, `N*K` for a
/// GEMM. At least 1, and 1 for a zero-width row (nothing to balance).
template <typename T>
inline constexpr std::size_t row_grain(std::size_t units_per_row) {
    return units_per_row ? std::max(std::size_t{1}, parallel_chunk_units<T> / units_per_row)
                         : std::size_t{1};
}

/// Check if a matrix type uses row-major orientation.
template <typename M>
inline constexpr bool is_row_major_v =
    std::is_same_v<typename M::orientation, tag::row_major>;

/// The BLAS ?trsm / ?trmm description of the left-side problem A X = B (or
/// B := A B) on dense buffers that may be row-major (#724). A row-major m x n
/// buffer IS the column-major n x m transpose, so:
///   - a row-major B turns A X = B into X^T A^T = B^T: side 'R', and the
///     dimensions are B^T's (n x m, ld = n);
///   - a row-major A is the column-major buffer A^T: op flips ('N' <-> 'T') and
///     the stored triangle flips with it (A lower is A^T upper).
struct blas_triangular_call {
    char side, uplo, trans;
    int  m, n, ldb;
};
template <typename MA, typename MB>
blas_triangular_call blas_triangular_describe(bool upper, std::size_t m, std::size_t n) {
    const bool a_rm = interface::is_row_major_v<MA>;
    const bool b_rm = interface::is_row_major_v<MB>;
    const bool buf_upper = a_rm ? !upper : upper;
    // side L needs op(buf) = A; side R needs op(buf) = A^T. buf is A or A^T.
    const bool transpose = b_rm ? !a_rm : a_rm;
    const int mi = static_cast<int>(m), ni = static_cast<int>(n);
    if (b_rm)
        return {'R', buf_upper ? 'U' : 'L', transpose ? 'T' : 'N', ni, mi, std::max(1, ni)};
    return {'L', buf_upper ? 'U' : 'L', transpose ? 'T' : 'N', mi, ni, std::max(1, mi)};
}

/// For a symmetric operand whose LOWER triangle holds the data: the uplo that
/// names that triangle in the column-major view of its buffer. A row-major
/// buffer is the transpose, whose upper triangle is the matrix's lower one.
template <typename M>
constexpr char blas_lower_uplo() { return is_row_major_v<M> ? 'U' : 'L'; }

/// Check if a matrix type is a sparse compressed2D (for sparse solver dispatch).
template <typename M>
inline constexpr bool is_compressed2D_v = false;

template <typename Value, typename Params>
inline constexpr bool is_compressed2D_v<mat::compressed2D<Value, Params>> = true;

/// True for sparse matrices with BLAS-compatible scalar types (float/double).
/// These can be dispatched to SuiteSparse external solvers.
template <typename M>
inline constexpr bool is_suitesparse_eligible_v =
    is_compressed2D_v<M> && is_blas_scalar_v<typename M::value_type>;

/// True for vec::dense_vector<double, P>, the only vector type the SuiteSparse
/// bindings (umfpack_solve, cholmod_solve, spqr_solve) take.
template <typename V>
inline constexpr bool is_dense_vector_double_v = false;

template <typename Params>
inline constexpr bool is_dense_vector_double_v<vec::dense_vector<double, Params>> = true;

/// True when the sparse solve dispatch can call a SuiteSparse binding:
/// compressed2D<double> with dense_vector<double> x and b. Every other operand
/// (float, or another vector type) takes the native sparse solver (#850); the
/// bindings take only double.
template <typename M, typename VecX, typename VecB>
inline constexpr bool suitesparse_solve_dispatches_v =
    is_compressed2D_v<std::remove_cvref_t<M>>
    && std::is_same_v<typename std::remove_cvref_t<M>::value_type, double>
    && is_dense_vector_double_v<std::remove_cvref_t<VecX>>
    && is_dense_vector_double_v<std::remove_cvref_t<VecB>>
    && host_resident_v<VecX> && host_resident_v<VecB>;   // SuiteSparse runs on the host (#223)

} // namespace mtl::interface

namespace mtl::detail {

/// Row-major storage with contiguous rows: `data()` and a row-major
/// orientation. False (not an error) for views without an orientation.
template <typename M>
inline constexpr bool row_major_contiguous_v = [] {
    if constexpr (interface::ContiguousMatrixData<M> && requires { typename M::orientation; })
        return interface::is_row_major_v<M>;
    else
        return false;
}();


/// Row block of the blocked trsm and trmm on the native-fast path (#724): the
/// diagonal blocks run in the row loop, everything else in the blocked GEMM, so
/// the row loop's share of the flops is about triangular_block / m.
inline constexpr std::size_t triangular_block = 64;

} // namespace mtl::detail
