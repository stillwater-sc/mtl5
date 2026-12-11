#pragma once
// MTL5 -- Native KLU: BTF + block-wise Gilbert-Peierls LU
//
// A header-only, value-type-generic KLU sparse direct solver (cf. the external
// SuiteSparse binding in mtl/interface/klu.hpp, which is double-only). The
// algorithm follows Davis & Palamadai Natarajan, "Algorithm 907: KLU", ACM
// TOMS 2010:
//
//   1. Permute A to Block Triangular Form: B = P*A*Q is block upper triangular
//      with a zero-free diagonal (mtl::sparse::ordering::block_triangular_form).
//   2. Factor each diagonal block B_bb with the existing left-looking
//      Gilbert-Peierls sparse LU (sparse_lu_numeric).
//   3. Solve A*x = b by block back-substitution over the block structure.
//
// Solve derivation. With B = P*A*Q block upper triangular, A*x = b becomes
//   B*y = c,   c[i] = b[p[i]],   x[q[j]] = y[j].
// Because B is block UPPER triangular (nonzeros B[i,j] only when the block of i
// is <= the block of j), we solve the last block first and work upward: for
// block b,  B_bb * y_b = c_b - sum_{b' > b} B_{b,b'} * y_{b'}.
//
// Each diagonal block is ordered with AMD on A+A^T (KLU's default), the matrix is
// row-equilibrated before factorization, and native_klu_refactor reuses a prior
// factorization's structure + pivots for fast repeated solves of a fixed pattern.
// Iterative refinement remains out of scope here.
//
// Reference: Davis, "Direct Methods for Sparse Linear Systems", SIAM 2006;
//            Davis & Palamadai Natarajan, "Algorithm 907: KLU", ACM TOMS 2010.

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <type_traits>

#include <mtl/concepts/scalar.hpp>
#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/inserter.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/sparse/factorization/sparse_lu.hpp>
#include <mtl/sparse/ordering/amd.hpp>
#include <mtl/sparse/ordering/dulmage_mendelsohn.hpp>
#include <mtl/sparse/util/permutation.hpp>

namespace mtl::sparse::factorization {

/// Numeric KLU factorization: BTF permutation, the permuted matrix B = P*A*Q
/// (block upper triangular), the per-new-index block id, and a left-looking LU
/// factorization of each diagonal block.
namespace detail {
/// A non-owning view of m consecutive Values, with the size() and operator()
/// lu_numeric::solve takes for its vectors.
template <typename Value>
struct klu_slice {
    Value* p;
    std::size_t m;
    std::size_t size() const { return m; }
    Value& operator()(std::size_t i) const { return p[i]; }
    using value_type = Value;
};
} // namespace detail

template <typename Value>
struct klu_numeric {
    ordering::btf_result          btf;            ///< row/col permutations + blocks
    mat::compressed2D<Value>      B;              ///< P*(R*A)*Q, block upper triangular
    std::vector<std::size_t>      block_of;       ///< new index -> block id
    std::vector<lu_numeric<Value>> block_numeric; ///< LU of each diagonal block
    std::vector<Value>            row_scale;      ///< r[orig row]; empty = unscaled
                                                  ///< (factored R*A, so solve scales b)
    std::size_t                   num_perturbed = 0; ///< total perturbed pivots across blocks (0 = clean)

    /// Whether a 1x1 block's factor is a single nonzero L and U entry, which
    /// solve() and solve_transpose() divide by in place. A zero (which the
    /// triangular solves reject) takes their path.
    static bool one_by_one(const lu_numeric<Value>& bn) {
        return bn.has_factor() && bn.factorL().values.size() == 1 && bn.factorU().values.size() == 1 &&
               bn.factorL().values.front() != Value{0} && bn.factorU().values.back() != Value{0};
    }

    std::size_t num_rows() const { return btf.row_perm.size(); }
    std::size_t num_cols() const { return num_rows(); }
    std::size_t nblocks()  const { return btf.nblocks(); }

    /// A cheap reciprocal condition estimate: min |u_kk| / max |u_kk| over the
    /// diagonals of every block's U, as SuiteSparse's klu_rcond. O(n). A crude
    /// first check, not a bound. 1 for n = 0; NaN if a pivot is NaN.
    Value rcond() const {
        if (num_rows() == 0) return Value{1};
        Value lo{0}, hi{0};
        bool seen = false;
        for (const auto& bn : block_numeric)
            if (!detail::lu_fold_pivots(bn.factorU(), lo, hi, seen)) return lo;   // NaN
        return seen ? lo / hi : Value{1};
    }

    /// The reciprocal pivot growth, as SuiteSparse's klu_rgrowth: the minimum,
    /// over the columns j of every diagonal block, of max |B_bb(:, j)| /
    /// max |U_b(:, j)|, capped at 1. B is the row-scaled, permuted matrix that
    /// was factored. Near 1 means the pivots fit the values; a tiny value means
    /// they do not, typically after native_klu_refactor kept a pivot that the
    /// new values made tiny, and the solve cannot be trusted: factor afresh.
    /// O(nnz(B) + nnz(U)). 1 for n = 0; NaN if B or U holds a NaN.
    Value rgrowth() const {
        using std::abs;
        const std::size_t n = num_rows();
        if (n == 0) return Value{1};
        // amax[j]: the largest |B(i, j)| with i in j's diagonal block.
        std::vector<Value> amax(n, Value{0});
        const auto& rp  = B.ref_major();
        const auto& ci  = B.ref_minor();
        const auto& dat = B.ref_data();
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = rp[i]; k < rp[i + 1]; ++k) {
                const std::size_t j = ci[k];
                const Value a = abs(dat[k]);
                if (!(a == a)) return a;   // a NaN coupling too: solve() reads it
                if (block_of[j] != block_of[i]) continue;
                if (a > amax[j]) amax[j] = a;
            }
        Value g{1};
        for (std::size_t blk = 0; blk < nblocks(); ++blk) {
            const auto& bn = block_numeric[blk];
            const std::size_t r0 = btf.blocks[blk];
            // U's column k is the block's column col_perm[k].
            g = detail::lu_rgrowth(bn.factorU(),
                                   [&](std::size_t k) { return amax[r0 + bn.symbolic.col_perm[k]]; }, g);
            if (!(g == g)) return g;
        }
        return g;
    }

    /// Solve A*x = b via block back-substitution. x and b have the dimension of
    /// the original matrix A.
    template <typename VecX, typename VecB>
    void solve(VecX& x, const VecB& b) const {
        const std::size_t n = num_rows();
        if (static_cast<std::size_t>(x.size()) != n ||
            static_cast<std::size_t>(b.size()) != n) {
            throw std::invalid_argument(
                "klu_numeric::solve: vector size mismatch");
        }

        // c[i] = (R*b)[p[i]]; y is updated in place to the final solution per
        // block. We factored R*A, so the RHS is row-scaled by the same R; the
        // resulting x solves the original A*x = b unchanged (no x unscaling).
        std::vector<Value> y(n);
        const bool scaled = !row_scale.empty();
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t orow = btf.row_perm[i];
            Value bi = static_cast<Value>(b(orow));
            y[i] = scaled ? row_scale[orow] * bi : bi;
        }

        const auto& rp  = B.ref_major();
        const auto& ci  = B.ref_minor();
        const auto& dat = B.ref_data();

        // Back-substitution: last block first. One workspace for every block
        // (issue 908: two dense_vectors per block, and lu_numeric::solve's
        // own, cost 12x a plain LU solve on 1x1 blocks); rhs and the block's
        // solution are slices of y, through a span-like view.
        std::vector<Value> w;
        for (std::size_t blk = nblocks(); blk-- > 0; ) {
            const std::size_t r0 = btf.blocks[blk];
            const std::size_t r1 = btf.blocks[blk + 1];
            const std::size_t m  = r1 - r0;

            detail::klu_slice<Value> rhs{y.data() + r0, m};
            for (std::size_t i = r0; i < r1; ++i) {
                Value val = y[i];
                for (std::size_t k = rp[i]; k < rp[i + 1]; ++k) {
                    const std::size_t j = ci[k];
                    if (block_of[j] > blk)          // coupling to a solved block
                        val -= dat[k] * y[j];
                    // block_of[j] == blk: part of the diagonal block (handled by
                    //   the block LU below). block_of[j] < blk: impossible for
                    //   block-upper-triangular B.
                }
                y[i] = val;   // rhs, in place: row i reads y only outside the block
            }

            const auto& bn = block_numeric[blk];
            if (m == 1 && one_by_one(bn)) {
                // A 1x1 block: the two triangular solves reduce to
                // (rhs / L(0,0)) / U(0,0), divided here as they divide it, so
                // the bits are the same.
                y[r0] = (y[r0] / bn.factorL().values.front()) / bn.factorU().values.back();
                continue;
            }
            bn.solve(rhs, rhs, w);   // reads all of rhs (into w) before it writes
        }

        // x[q[j]] = y[j]
        for (std::size_t j = 0; j < n; ++j)
            x(btf.col_perm[j]) = static_cast<typename VecX::value_type>(y[j]);
    }

    /// Solve A^T x = b (the transpose, not the conjugate transpose). With
    /// B = P R A Q, A^T = Q B^T P R^{-1}, so B^T y = Q^T b with y = P R^{-1} x.
    /// B^T is block LOWER triangular: the first block is solved first, and its
    /// coupling is subtracted from the later blocks' right-hand sides. Each
    /// block's transposed solve is lu_numeric::solve_transpose, with one
    /// workspace for every block and 1x1 blocks divided in place, as solve()
    /// does (issue 1105). It is what condest() needs, and what an adjoint
    /// (sensitivity) solve needs.
    template <typename VecX, typename VecB>
    void solve_transpose(VecX& x, const VecB& b) const {
        const std::size_t n = num_rows();
        if (static_cast<std::size_t>(x.size()) != n || static_cast<std::size_t>(b.size()) != n)
            throw std::invalid_argument("klu_numeric::solve_transpose: vector size mismatch");
        std::vector<Value> y(n);
        for (std::size_t j = 0; j < n; ++j) y[j] = static_cast<Value>(b(btf.col_perm[j]));
        const auto& rp  = B.ref_major();
        const auto& ci  = B.ref_minor();
        const auto& dat = B.ref_data();
        std::vector<Value> w;
        for (std::size_t blk = 0; blk < nblocks(); ++blk) {
            const std::size_t r0 = btf.blocks[blk];
            const std::size_t r1 = btf.blocks[blk + 1];
            const auto& bn = block_numeric[blk];
            if (r1 - r0 == 1 && one_by_one(bn)) {
                // U^T then L^T, divided as lu_numeric::solve_transpose divides,
                // so the bits are the same.
                y[r0] = (y[r0] / bn.factorU().values.back()) / bn.factorL().values.front();
            } else {
                detail::klu_slice<Value> part{y.data() + r0, r1 - r0};
                bn.solve_transpose(part, part, w);   // reads all of part (into w) before it writes
            }
            // Row i of this block couples to the later blocks' columns j: in
            // B^T that is column i, so y_j -= B(i, j) y_i.
            for (std::size_t i = r0; i < r1; ++i)
                for (std::size_t k = rp[i]; k < rp[i + 1]; ++k)
                    if (block_of[ci[k]] > blk) y[ci[k]] -= dat[k] * y[i];
        }
        // y_i = x[p[i]] / r[p[i]]
        const bool scaled = !row_scale.empty();
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t orow = btf.row_perm[i];
            x(orow) = static_cast<typename VecX::value_type>(scaled ? row_scale[orow] * y[i] : y[i]);
        }
    }

    /// An estimate of the 1-norm condition number ||A||_1 ||A^{-1}||_1, as
    /// SuiteSparse's klu_condest: Hager's method with Higham's refinements
    /// (detail::inverse_norm1_estimate in sparse_lu.hpp), from at most 11
    /// solves with A and A^T. A lower bound, exact or within a factor of 3 in
    /// practice. `A` is the matrix factored, unscaled: the row scaling is
    /// undone by the solves. 1 for n = 0; NaN if A or a solve holds a NaN.
    /// \throws std::invalid_argument if A's dimensions are not n x n.
    template <typename Parameters>
    Value condest(const mat::compressed2D<Value, Parameters>& A) const {
        const std::size_t n = num_rows();
        if (A.num_rows() != n || A.num_cols() != n)
            throw std::invalid_argument("klu_numeric::condest: matrix dimensions do not match the factorization");
        if (n == 0) return Value{1};
        return detail::condest_1(A, [&](auto& y, const auto& x) { solve(y, x); },
                                    [&](auto& z, const auto& x) { solve_transpose(z, x); });
    }
};

/// Options of native_klu_refactor's checked form (issue 946).
template <typename Value>
struct klu_refactor_options {
    /// The smallest rgrowth() the refactorization may have. 0, the default,
    /// checks nothing. Otherwise a smaller growth (or a NaN) throws
    /// klu_growth_error, so that an analyze-once, factor-many loop (a SPICE
    /// transient) can catch it and call native_klu_factor afresh. KLU's own
    /// guidance is that a growth near 1 is good; a threshold such as 1e-8
    /// rejects only a refactorization whose kept pivots no longer fit.
    Value min_rgrowth{};
};

/// Thrown by native_klu_refactor when the refactorization's rgrowth() is below
/// klu_refactor_options::min_rgrowth. `rgrowth` is the measured growth.
struct klu_growth_error : std::runtime_error {
    double rgrowth;
    klu_growth_error(const std::string& what, double g) : std::runtime_error(what), rgrowth(g) {}
};

/// Factor A using native KLU: BTF, then a left-looking LU of each diagonal
/// block with threshold partial pivoting.
///
/// The optional leading `Accumulator` selects the per-block numeric accumulator
/// policy (see sparse_lu's accumulator_traits): the default `void` accumulates
/// in `Value` (ordinary arithmetic), while `native_klu_factor<Acc>(A)` injects
/// an exact/extended-precision accumulator (e.g. a super-accumulator) for the
/// inner products of every block.
///
/// The optional `pivot_perturb` (default 0 = off) enables opt-in zero-pivot
/// perturbation in each block's LU (see sparse_lu_numeric): a pivot that
/// cancellation has driven below `pivot_perturb * ||column||` is replaced by that
/// floor instead of failing. This keeps a low-precision factorization going on
/// stiff blocks; `klu_numeric::num_perturbed` reports how many pivots were
/// perturbed, and the result is meant to be cleaned up by iterative refinement.
///
/// \throws std::invalid_argument if A is not square.
/// \throws std::runtime_error    if A is structurally singular (no perfect
///                               matching) or a diagonal block is numerically
///                               singular and perturbation is off (or the block's
///                               pivot column is numerically zero).
template <typename Accumulator = void, typename Value, typename Parameters>
    requires OrderedField<Value>
klu_numeric<Value> native_klu_factor(
    const mat::compressed2D<Value, Parameters>& A,
    Value threshold = Value{1},
    bool scale = true,
    Value pivot_perturb = Value{0})
{
    // void (the default) accumulates in Value, as the former `Accumulator = Value` did.
    using Acc = std::conditional_t<std::is_void_v<Accumulator>, Value, Accumulator>;
    using std::abs;  // ADL for custom number types
    if (A.num_rows() != A.num_cols()) {
        throw std::invalid_argument("native_klu_factor: matrix must be square");
    }
    if (!(threshold > Value{0} && threshold <= Value{1})) {
        throw std::invalid_argument("native_klu_factor: threshold must be in (0, 1]");
    }
    const std::size_t n = A.num_rows();

    klu_numeric<Value> result;
    if (n == 0) {
        result.btf.blocks = {0};
        return result;
    }

    // BTF is structural; scaling does not change the pattern, so compute it on A.
    result.btf = ordering::block_triangular_form(A);
    if (result.btf.structurally_singular) {
        throw std::runtime_error(
            "native_klu_factor: matrix is structurally singular");
    }

    // Row scaling (KLU default): r[i] = 1 / max_j |A(i,j)|. Equilibrating the
    // rows keeps threshold partial pivoting close to the fill-reducing order on
    // badly-scaled indefinite blocks, which otherwise inflates fill. We factor
    // R*A and row-scale the RHS in solve(); x is unchanged.
    if (scale) {
        const auto& rp  = A.ref_major();
        const auto& ci  = A.ref_minor();
        const auto& dat = A.ref_data();
        result.row_scale.assign(n, Value{1});
        for (std::size_t r = 0; r < n; ++r) {
            Value m = Value{0};
            for (std::size_t k = rp[r]; k < rp[r + 1]; ++k) {
                Value a = abs(dat[k]);
                if (a > m) m = a;
            }
            if (m > Value{0}) result.row_scale[r] = Value{1} / m;
        }
    }

    // Build B = P*(R*A)*Q. New column of old column c is q_inv[c].
    auto q_inv = util::invert_permutation(result.btf.col_perm);
    {
        const auto& rp  = A.ref_major();
        const auto& ci  = A.ref_minor();
        const auto& dat = A.ref_data();
        result.B = util::detail::csr_from_rows<Value, mat::parameters<>>(n, n, A.nnz(), [&](std::size_t i, auto& buf) {
            const std::size_t orow = result.btf.row_perm[i];
            const Value s = scale ? result.row_scale[orow] : Value{1};
            for (std::size_t k = rp[orow]; k < rp[orow + 1]; ++k)
                buf.emplace_back(q_inv[ci[k]], s * dat[k]);
        });
    }

    // new index -> block id
    result.block_of.assign(n, 0);
    for (std::size_t blk = 0; blk < result.btf.nblocks(); ++blk)
        for (std::size_t k = result.btf.blocks[blk];
             k < result.btf.blocks[blk + 1]; ++k)
            result.block_of[k] = blk;

    // Factor each diagonal block.
    const auto& Brp  = result.B.ref_major();
    const auto& Bci  = result.B.ref_minor();
    const auto& Bdat = result.B.ref_data();
    result.block_numeric.reserve(result.btf.nblocks());
    // Reusable raw-CSR workspace for block extraction. Building each block
    // directly with a two-pass counting sort avoids the inserter's per-entry
    // hashing/sorting/finalization and the per-block allocation churn (notable
    // over the many blocks of a reducible matrix).
    std::vector<std::size_t> bstart, bind;
    std::vector<Value>       bval;
    for (std::size_t blk = 0; blk < result.btf.nblocks(); ++blk) {
        const std::size_t r0 = result.btf.blocks[blk];
        const std::size_t r1 = result.btf.blocks[blk + 1];
        const std::size_t m  = r1 - r0;

        // pass 1: count diagonal-block entries per local row
        bstart.assign(m + 1, 0);
        for (std::size_t i = r0; i < r1; ++i)
            for (std::size_t k = Brp[i]; k < Brp[i + 1]; ++k) {
                std::size_t j = Bci[k];
                if (j >= r0 && j < r1) ++bstart[(i - r0) + 1];
            }
        for (std::size_t t = 0; t < m; ++t) bstart[t + 1] += bstart[t];
        std::size_t bnnz = bstart[m];
        bind.resize(bnnz);
        bval.resize(bnnz);
        // pass 2: scatter. B's rows are column-sorted (built sorted), so each
        // block row's slot fills in ascending block-column order.
        for (std::size_t i = r0; i < r1; ++i) {
            std::size_t d = bstart[i - r0];
            for (std::size_t k = Brp[i]; k < Brp[i + 1]; ++k) {
                std::size_t j = Bci[k];
                if (j >= r0 && j < r1) { bind[d] = j - r0; bval[d] = Bdat[k]; ++d; }
            }
        }
        mat::compressed2D<Value> block(m, m, bnnz, bstart.data(), bind.data(), bval.data());

        // Per-block fill-reducing ordering: AMD on the block's symmetric
        // structure A+A^T for non-trivial blocks (KLU's default), natural
        // ordering for tiny blocks where the setup would be pure overhead
        // (singletons are common in circuit matrices). AMD-on-(A+A^T) is used
        // rather than COLAMD-on-(A^T*A) because on indefinite/unsymmetric
        // circuit blocks threshold pivoting deviates from a column ordering and
        // fill explodes; the symmetrized ordering keeps fill near-minimal (#133).
        lu_symbolic sym = (m > 4) ? sparse_lu_symbolic(block, ordering::amd{})
                                  : sparse_lu_symbolic(block);
        result.block_numeric.push_back(
            sparse_lu_numeric<Acc>(block, sym, threshold, pivot_perturb));
        result.num_perturbed += result.block_numeric.back().num_perturbed;
    }

    return result;
}

/// Refactorize a matrix with the SAME sparsity pattern as a prior native KLU
/// factorization, reusing its BTF permutation, per-block orderings, and per-block
/// pivot sequences -- recomputing only the numeric values. This is the analyze-
/// once / factor-many fast path: BTF, the per-block fill-reducing orderings, the
/// reach DFS, and per-block pivot search are all skipped (each block goes through
/// sparse_lu_refactor). Row scaling is recomputed for the new values.
///
/// Intended for repeated solves of a fixed circuit-matrix pattern with changing
/// values (SPICE transient analysis; the mp-spice mixed-precision study).
///
/// A reused pivot that the new values make exactly zero throws. One they make
/// tiny but not zero does NOT: the refactorization returns normally, with
/// num_perturbed 0, and its solve can be wrong in every digit (issue 946: a
/// 2 x 2 block pivoted on 2, refactored with 1e-20 in its place). Check
/// `rgrowth()` on the result -- near 1 is good, a tiny value means the kept
/// pivots no longer fit -- and call native_klu_factor afresh when it fails.
/// `rcond()` is a cheaper, cruder check, and `condest(A)` an estimate of the
/// condition number itself. The overload taking klu_refactor_options makes the
/// growth check and throws klu_growth_error.
///
/// \throws std::invalid_argument if A's dimensions do not match `prev`, or A has
///                               an entry outside the prior BTF and factor pattern.
/// \throws std::runtime_error    if a reused pivot is exactly zero for the new
///                               values (prior pivot sequence invalid).
template <typename Value, typename Parameters>
    requires OrderedField<Value>
klu_numeric<Value> native_klu_refactor(
    const mat::compressed2D<Value, Parameters>& A,
    const klu_numeric<Value>& prev)
{
    using std::abs;
    const std::size_t n = prev.num_rows();
    if (A.num_rows() != n || A.num_cols() != n) {
        throw std::invalid_argument(
            "native_klu_refactor: matrix dimensions do not match prior factorization");
    }
    if (prev.btf.col_perm.size() != n || prev.block_of.size() != n ||
        prev.block_numeric.size() != prev.btf.nblocks()) {
        throw std::invalid_argument(
            "native_klu_refactor: prior factorization is internally inconsistent");
    }

    klu_numeric<Value> result;
    if (n == 0) { result.btf.blocks = {0}; return result; }

    // Reuse the symbolic structure from the prior factorization.
    result.btf      = prev.btf;
    result.block_of = prev.block_of;
    const bool scale = !prev.row_scale.empty();

    // Recompute row scaling for the new values (structural choice unchanged).
    if (scale) {
        const auto& rp  = A.ref_major();
        const auto& dat = A.ref_data();
        result.row_scale.assign(n, Value{1});
        for (std::size_t r = 0; r < n; ++r) {
            Value m = Value{0};
            for (std::size_t k = rp[r]; k < rp[r + 1]; ++k) {
                Value a = abs(dat[k]);
                if (a > m) m = a;
            }
            if (m > Value{0}) result.row_scale[r] = Value{1} / m;
        }
    }

    // Rebuild B = P*(R*A)*Q (same pattern, new values).
    auto q_inv = util::invert_permutation(result.btf.col_perm);
    {
        const auto& rp  = A.ref_major();
        const auto& ci  = A.ref_minor();
        const auto& dat = A.ref_data();
        result.B = util::detail::csr_from_rows<Value, mat::parameters<>>(n, n, A.nnz(), [&](std::size_t i, auto& buf) {
            const std::size_t orow = result.btf.row_perm[i];
            const Value s = scale ? result.row_scale[orow] : Value{1};
            for (std::size_t k = rp[orow]; k < rp[orow + 1]; ++k) {
                const std::size_t j = q_inv[ci[k]];
                // Below the block diagonal, the solve never reads an entry: the
                // prior BTF does not hold A's pattern (issue 864). A changed
                // pattern inside a diagonal block is caught by sparse_lu_refactor.
                if (result.block_of[j] < result.block_of[i]) {
                    throw std::invalid_argument(
                        "native_klu_refactor: A has an entry in row "
                        + std::to_string(orow) + ", column " + std::to_string(ci[k])
                        + " below the prior block triangular form; factor it afresh");
                }
                buf.emplace_back(j, s * dat[k]);
            }
        });
    }

    // Refactor each diagonal block, reusing the prior block's pattern + pivots.
    const auto& Brp  = result.B.ref_major();
    const auto& Bci  = result.B.ref_minor();
    const auto& Bdat = result.B.ref_data();
    result.block_numeric.reserve(result.btf.nblocks());
    std::vector<std::size_t> bstart, bind;
    std::vector<Value>       bval;
    for (std::size_t blk = 0; blk < result.btf.nblocks(); ++blk) {
        const std::size_t r0 = result.btf.blocks[blk];
        const std::size_t r1 = result.btf.blocks[blk + 1];
        const std::size_t m  = r1 - r0;

        if (m == 1) {
            // A 1x1 block (issue 908): sparse_lu_refactor_in_place computes
            // L = {1} and U = {a} for its one entry a, and throws on a == 0;
            // done here without forming the block matrix, its CSC copy and
            // the refactor's workspaces. A zero or missing entry, or a prior
            // block of another pattern, takes the general path (and its error).
            const auto& pb = prev.block_numeric[blk];
            std::size_t ka = Brp[r0 + 1];   // the entry's position, if stored (an index: no operator& on Value)
            for (std::size_t k = Brp[r0]; k < Brp[r0 + 1]; ++k)
                if (Bci[k] == r0) ka = k;
            if (ka != Brp[r0 + 1] && Bdat[ka] != Value{0} && pb.has_factor() &&
                pb.factorL().values.size() == 1 && pb.factorU().values.size() == 1) {
                lu_numeric<Value> nb = pb;
                nb.set_factor_values(std::vector<Value>{Value{1}}, std::vector<Value>{Bdat[ka]});
                nb.num_perturbed = 0;   // as the refactor: no perturbation
                result.block_numeric.push_back(std::move(nb));
                continue;
            }
        }

        bstart.assign(m + 1, 0);
        for (std::size_t i = r0; i < r1; ++i)
            for (std::size_t k = Brp[i]; k < Brp[i + 1]; ++k) {
                std::size_t j = Bci[k];
                if (j >= r0 && j < r1) ++bstart[(i - r0) + 1];
            }
        for (std::size_t t = 0; t < m; ++t) bstart[t + 1] += bstart[t];
        std::size_t bnnz = bstart[m];
        bind.resize(bnnz);
        bval.resize(bnnz);
        for (std::size_t i = r0; i < r1; ++i) {
            std::size_t d = bstart[i - r0];
            for (std::size_t k = Brp[i]; k < Brp[i + 1]; ++k) {
                std::size_t j = Bci[k];
                if (j >= r0 && j < r1) { bind[d] = j - r0; bval[d] = Bdat[k]; ++d; }
            }
        }
        mat::compressed2D<Value> block(m, m, bnnz, bstart.data(), bind.data(), bval.data());

        result.block_numeric.push_back(
            sparse_lu_refactor(block, prev.block_numeric[blk]));
    }

    return result;
}

/// native_klu_refactor, then the check `opt` asks for: with opt.min_rgrowth
/// > 0, a result whose rgrowth() is below it, or NaN, throws klu_growth_error
/// instead of being returned (issue 946). `prev` is untouched either way, as in
/// the unchecked form.
///
///     try { fac = native_klu_refactor(A, fac, {.min_rgrowth = 1e-8}); }
///     catch (const klu_growth_error&) { fac = native_klu_factor(A); }
///
/// \throws klu_growth_error  if the growth check fails.
/// \throws as native_klu_refactor(A, prev) otherwise.
template <typename Value, typename Parameters>
    requires OrderedField<Value>
klu_numeric<Value> native_klu_refactor(
    const mat::compressed2D<Value, Parameters>& A,
    const klu_numeric<Value>& prev,
    const std::type_identity_t<klu_refactor_options<Value>>& opt)
{
    klu_numeric<Value> result = native_klu_refactor(A, prev);
    if (opt.min_rgrowth > Value{0}) {
        const Value g = result.rgrowth();
        if (!(g >= opt.min_rgrowth)) {
            // Scientific notation: std::to_string's %f printed 1e-8 as 0.000000.
            std::ostringstream os;
            os << std::scientific << std::setprecision(6)
               << "native_klu_refactor: reciprocal pivot growth " << static_cast<double>(g)
               << " is below min_rgrowth " << static_cast<double>(opt.min_rgrowth)
               << ": the kept pivots do not fit the new values; factor afresh";
            throw klu_growth_error(os.str(), static_cast<double>(g));
        }
    }
    return result;
}

/// One-shot native KLU solve: factor and solve A*x = b.
template <typename Value, typename Parameters, typename VecX, typename VecB>
    requires OrderedField<Value>
void native_klu_solve(
    const mat::compressed2D<Value, Parameters>& A,
    VecX& x, const VecB& b,
    Value threshold = Value{1})
{
    auto fac = native_klu_factor(A, threshold);
    fac.solve(x, b);
}

} // namespace mtl::sparse::factorization
