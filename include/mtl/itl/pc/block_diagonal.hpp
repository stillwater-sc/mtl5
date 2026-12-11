#pragma once
// MTL5 -- Block diagonal preconditioner
// Partitions matrix into diagonal blocks, computes LU of each, applies block solves.
#include <mtl/concepts/matrix.hpp>   // FieldMatrix (#505)
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <mtl/detail/exceptions.hpp>
#include <mtl/itl/detail/zero_diagonal.hpp>
#include <mtl/itl/detail/owned_csr.hpp>   // is_coordinate2D_v
#include <vector>
#include <mtl/mat/dense2D.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/math/identity.hpp>

namespace mtl::itl::pc {

/// Block diagonal preconditioner: extracts diagonal blocks and uses dense LU.
template <FieldMatrix Matrix>
class block_diagonal {
    using value_type = typename Matrix::value_type;
    using size_type  = typename Matrix::size_type;
public:
    block_diagonal(const Matrix& A, size_type block_size)
        : n_(A.num_rows()), bs_(block_size)
    {
        // In every build (issue 925): bs = 0 divided by zero below.
        detail::require_square(A, "block_diagonal");
        if (block_size == 0)
            ::mtl::detail::throw_or_abort(std::invalid_argument("block_diagonal: block_size must be at least 1"));
        // The number of blocks, the last one possibly smaller. Not
        // (n + bs - 1) / bs: for bs near SIZE_MAX that wraps to 0 blocks, and
        // solve() wrote nothing (#1108 review).
        nb_ = n_ / bs_ + (n_ % bs_ != 0 ? 1 : 0);
        extract_and_factor(A);
    }

    template <typename VecX, typename VecB>
    void solve(VecX& x, const VecB& b) const {
        // One pair of block vectors per call, not per block (issue 925); a
        // smaller last block takes vectors of its own size.
        const size_type full = std::min(bs_, n_);
        vec::dense_vector<value_type> bsub_full(full), xsub_full(full);
        for (size_type blk = 0; blk < nb_; ++blk) {
            size_type start = blk * bs_;
            size_type end   = std::min(start + bs_, n_);
            size_type bsize = end - start;

            vec::dense_vector<value_type> bsub_last, xsub_last;
            if (bsize != full) {
                bsub_last = vec::dense_vector<value_type>(bsize);
                xsub_last = vec::dense_vector<value_type>(bsize);
            }
            auto& bsub = (bsize == full) ? bsub_full : bsub_last;
            auto& xsub = (bsize == full) ? xsub_full : xsub_last;
            for (size_type i = 0; i < bsize; ++i)
                bsub(i) = b(start + i);

            // Solve using stored LU
            lu_solve(blocks_[blk], pivots_[blk], xsub, bsub);

            // Write back
            for (size_type i = 0; i < bsize; ++i)
                x(start + i) = xsub(i);
        }
    }

    /// Solve M^H x = b, block by block.
    ///
    /// This used to delegate to solve(), commented "approximate". It is not an
    /// approximation: a diagonal block of a non-symmetric A is itself
    /// non-symmetric, so the wrong operator was applied outright. bicg and qmr
    /// are the only callers and both failed to converge (#394).
    template <typename VecX, typename VecB>
    void adjoint_solve(VecX& x, const VecB& b) const {
        // M is block DIAGONAL, so M^H is block diagonal with each block
        // conjugate-transposed -- the blocks stay independent and no coupling
        // appears between them.
        const size_type full = std::min(bs_, n_);
        vec::dense_vector<value_type> bsub_full(full), xsub_full(full);
        for (size_type blk = 0; blk < nb_; ++blk) {
            size_type start = blk * bs_;
            size_type end   = std::min(start + bs_, n_);
            size_type bsize = end - start;

            vec::dense_vector<value_type> bsub_last, xsub_last;
            if (bsize != full) {
                bsub_last = vec::dense_vector<value_type>(bsize);
                xsub_last = vec::dense_vector<value_type>(bsize);
            }
            auto& bsub = (bsize == full) ? bsub_full : bsub_last;
            auto& xsub = (bsize == full) ? xsub_full : xsub_last;
            for (size_type i = 0; i < bsize; ++i)
                bsub(i) = b(start + i);

            lu_adjoint_solve(blocks_[blk], pivots_[blk], xsub, bsub);

            for (size_type i = 0; i < bsize; ++i)
                x(start + i) = xsub(i);
        }
    }

private:
    void extract_and_factor(const Matrix& A) {
        blocks_.resize(nb_);
        pivots_.resize(nb_);

        // Extract the diagonal blocks into dense matrices.
        for (size_type blk = 0; blk < nb_; ++blk) {
            const size_type start = blk * bs_;
            const size_type bsize = std::min(start + bs_, n_) - start;
            blocks_[blk] = mat::dense2D<value_type>(bsize, bsize);
            auto& B = blocks_[blk];
            if constexpr (detail::is_coordinate2D_v<Matrix>) {
                for (size_type i = 0; i < bsize; ++i)
                    for (size_type j = 0; j < bsize; ++j)
                        B(i, j) = math::zero<value_type>();
            } else {
                for (size_type i = 0; i < bsize; ++i)
                    for (size_type j = 0; j < bsize; ++j)
                        B(i, j) = A(start + i, start + j);
            }
        }
        if constexpr (detail::is_coordinate2D_v<Matrix>) {
            // One pass over the triplets: A(i, j) scans every entry, so the
            // blocks cost O(n bs nnz) (issue 1103). Duplicates are summed from
            // zero in their stored order, as A(i, j) sums them: the same bits.
            for (const auto& [r, c, v] : A.ref_entries()) {
                detail::require_entry_in_range(A, r, c, "block_diagonal");
                if (r / bs_ == c / bs_)
                    blocks_[r / bs_](r % bs_, c % bs_) += v;
            }
        }

        for (size_type blk = 0; blk < nb_; ++blk) {
            const size_type start = blk * bs_;
            const size_type end   = std::min(start + bs_, n_);
            auto& B = blocks_[blk];

            // Factor in place. A singular block has no inverse: lu_factor's
            // nonzero return was dropped, and solve() gave inf and NaN
            // silently, for [[1,1],[1,1]] with bs = 2 (issue 925).
            if (lu_factor(B, pivots_[blk]) != 0)
                ::mtl::detail::throw_or_abort(std::runtime_error(
                    "block_diagonal: diagonal block " + std::to_string(blk) + " (rows "
                    + std::to_string(start) + " to " + std::to_string(end - 1) + ") is singular"));
        }
    }

    size_type n_;
    size_type bs_;
    size_type nb_;
    std::vector<mat::dense2D<value_type>> blocks_;
    std::vector<std::vector<size_type>> pivots_;
};

} // namespace mtl::itl::pc
