#pragma once
// MTL5 -- the host fallback shared by the accelerator factorizations (#1021, #1018)
//
// A device library reports that a factorization failed, but not always at
// which pivot, and a blocked device kernel leaves a different partial factor
// from the host's. So a backend factors from a device copy of A, tests the
// factor's diagonal as the host routine does, and on a failure has the host
// routine factor that copy instead: the return code and the contents of A are
// then exactly the host's.
#include <cstddef>
#include <type_traits>
#include <vector>

#include <mtl/memory/copy.hpp>

namespace mtl::interface::detail {

/// factor(src, diag, status) runs the device factorization of A (from src, a
/// device copy of A, or of A in place: A equals src when it starts), writes
/// the factor's n diagonal entries to diag and the library's status to status
/// (0 on success). When status is nonzero, or rejects(d) holds for a diagonal
/// entry d, host_factor(H) factors a host copy of src, which is written back
/// to A, and its code is returned; otherwise 0.
///
/// src is of type Saved, by default A's own type; a backend whose A may be
/// borrowed from a space that does not allocate names an owning type of the
/// same layout.
template <typename Saved = void, typename M, typename Factor, typename Reject, typename HostFactor>
int factor_or_fall_back(M& A, Factor&& factor, Reject&& rejects, HostFactor&& host_factor) {
    using value_type = typename M::value_type;
    using S          = std::conditional_t<std::is_void_v<Saved>, M, Saved>;
    const auto n = static_cast<std::size_t>(A.num_rows());
    S src(A.num_rows(), A.num_cols());
    ::mtl::copy(A, src);
    std::vector<value_type> diag(n);
    int status = 0;
    factor(src, diag.data(), status);
    bool ok = status == 0;
    for (std::size_t k = 0; ok && k < n; ++k)
        if (rejects(diag[k])) ok = false;
    if (ok) return 0;
    auto H = ::mtl::to_host(src);
    const int info = host_factor(H);
    ::mtl::copy(H, A);
    return info;
}

} // namespace mtl::interface::detail

namespace mtl::interface {

/// Which left singular vectors a device SVD computes (#1087): none, the thin
/// m x min(m, n) set, or the full m x m basis.
enum class svd_u { none, thin, full };

/// A device SVD's results on the host, column-major: s holds the min(m, n)
/// singular values in descending order, u is m x u_cols, v is n x v_cols.
template <typename T>
struct svd_parts {
    std::vector<T> s, u, v;
    std::size_t    u_cols = 0, v_cols = 0;
};

} // namespace mtl::interface
