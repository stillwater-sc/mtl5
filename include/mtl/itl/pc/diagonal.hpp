#pragma once
// MTL5 -- Diagonal (Jacobi) preconditioner: stores inv(diag(A))
#include <mtl/itl/detail/zero_diagonal.hpp>
#include <mtl/itl/detail/owned_csr.hpp>   // is_coordinate2D_v
#include <mtl/concepts/matrix.hpp>   // FieldMatrix (#505)
#include <cassert>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/operation/diagonal.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/functor/scalar/conj.hpp>
#include <mtl/math/identity.hpp>

namespace mtl::itl::pc {

/// Jacobi preconditioner -- stores the inverse diagonal of A.
/// solve(x, b): x(i) = inv_diag(i) * b(i)
template <FieldMatrix Matrix>
class diagonal {
    using value_type = typename Matrix::value_type;
    using size_type  = typename Matrix::size_type;

    vec::dense_vector<value_type> inv_diag_;

public:
    explicit diagonal(const Matrix& A) {
        // mtl::diagonal takes the leading min(rows, cols) entries, and solve()
        // checks the sizes with assert only (issue 1103).
        detail::require_square(A, "pc::diagonal");
        vec::dense_vector<value_type> d;
        if constexpr (detail::is_coordinate2D_v<Matrix>) {
            // One pass over the triplets. A(i, i) scans every entry, so the
            // diagonal cost O(n nnz) (issue 1103). Duplicates are summed from
            // zero in their stored order, as A(i, i) sums them: the same bits.
            d = vec::dense_vector<value_type>(A.num_rows(), math::zero<value_type>());
            for (const auto& [r, c, v] : A.ref_entries()) {
                detail::require_entry_in_range(A, r, c, "pc::diagonal");
                if (r == c) d(r) += v;
            }
        } else {
            d = mtl::diagonal(A);
        }
        inv_diag_ = vec::dense_vector<value_type>(d.size());
        for (size_type i = 0; i < d.size(); ++i) {
            if (d(i) == math::zero<value_type>()) detail::throw_zero_diagonal("pc::diagonal", i);
            inv_diag_(i) = value_type(1) / d(i);
        }
    }

    /// solve: x(i) = inv_diag(i) * b(i)
    template <typename VectorOut, typename VectorIn>
    void solve(VectorOut& x, const VectorIn& b) const {
        assert(x.size() == b.size());
        assert(x.size() == inv_diag_.size());
        for (typename VectorIn::size_type i = 0; i < b.size(); ++i)
            x(i) = inv_diag_(i) * b(i);
    }

    /// adjoint_solve: x(i) = conj(inv_diag(i)) * b(i)
    template <typename VectorOut, typename VectorIn>
    void adjoint_solve(VectorOut& x, const VectorIn& b) const {
        assert(x.size() == b.size());
        assert(x.size() == inv_diag_.size());
        for (typename VectorIn::size_type i = 0; i < b.size(); ++i)
            x(i) = functor::scalar::conj<value_type>::apply(inv_diag_(i)) * b(i);
    }
};

} // namespace mtl::itl::pc
