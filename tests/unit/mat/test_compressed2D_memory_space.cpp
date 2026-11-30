// compressed2D in a memory space (#223, PR 2): the three CSR arrays allocate
// through the space the parameters name, host memory is std::vector and
// unchanged, and the sparse algorithms work on a matrix in another
// host-accessible space.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/space_allocator.hpp>
#include <mtl/interface/dispatch_traits.hpp>

using namespace mtl;

namespace {

/// Host memory, with every allocation and deallocation counted.
struct counting_space {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "counting";
    static inline std::size_t allocations = 0, deallocations = 0;

    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) {
        ++allocations;
        return memory_space::host::allocate<T>(n);
    }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept {
        if (p != nullptr) ++deallocations;
        memory_space::host::deallocate<T>(p, n);
    }
    static void reset() { allocations = deallocations = 0; }
};

using counting_params = mat::parameters<tag::row_major, detail::c_index, mat::non_fixed::dimensions,
                                        tag::on_heap, std::size_t, counting_space>;
using counting_csr = mat::compressed2D<double, counting_params>;

/// Counts live objects, so a construct over a live element, or a destroy that
/// is never matched, shows up as a wrong count.
struct tracked {
    static inline long live = 0;
    std::string payload;   // not trivially destructible
    tracked() { ++live; }
    tracked(std::string s) : payload(std::move(s)) { ++live; }
    tracked(const tracked& o) : payload(o.payload) { ++live; }
    tracked(tracked&& o) noexcept : payload(std::move(o.payload)) { ++live; }
    tracked& operator=(const tracked&) = default;
    tracked& operator=(tracked&&) noexcept = default;
    ~tracked() { --live; }
};

/// The 3x3 matrix [1 0 2; 0 3 0; 4 0 5], built through an inserter.
template <typename Matrix>
Matrix sample() {
    Matrix A(3, 3);
    {
        mat::inserter<Matrix> ins(A);
        ins[0][0] << 1.0; ins[0][2] << 2.0;
        ins[1][1] << 3.0;
        ins[2][0] << 4.0; ins[2][2] << 5.0;
    }
    return A;
}

} // namespace

TEST_CASE("compressed2D memory space: host is std::vector and the type is unchanged",
          "[mat][compressed2D][memory_space]") {
    using A = mat::compressed2D<double>;
    STATIC_REQUIRE(std::is_same_v<A::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(std::declval<A&>().ref_major())>,
                                  std::vector<std::size_t>>);
    STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(std::declval<A&>().ref_data())>,
                                  std::vector<double>>);
    STATIC_REQUIRE(std::is_same_v<detail::space_vector<float, memory_space::host>, std::vector<float>>);
    STATIC_REQUIRE(interface::host_resident_v<A>);
    STATIC_REQUIRE(interface::in_memory_space_v<A, memory_space::host>);
}

TEST_CASE("compressed2D memory space: a bundle without memory_space is host",
          "[mat][compressed2D][memory_space]") {
    struct legacy_params {
        using orientation = tag::row_major;
        using index_type  = detail::c_index;
        using dimensions  = mat::non_fixed::dimensions;
        using storage     = tag::on_heap;
        using size_type   = std::size_t;
    };
    using A = mat::compressed2D<double, legacy_params>;
    STATIC_REQUIRE(std::is_same_v<A::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(std::declval<A&>().ref_minor())>,
                                  std::vector<std::size_t>>);
    auto M = sample<A>();
    REQUIRE(M(2, 0) == 4.0);
}

TEST_CASE("compressed2D memory space: the arrays allocate through the space",
          "[mat][compressed2D][memory_space]") {
    STATIC_REQUIRE(std::is_same_v<counting_csr::memory_space, counting_space>);
    STATIC_REQUIRE(interface::in_memory_space_v<counting_csr, counting_space>);
    STATIC_REQUIRE(interface::host_resident_v<counting_csr>);

    counting_space::reset();
    {
        auto A = sample<counting_csr>();
        REQUIRE(counting_space::allocations >= 3);   // starts, indices, data at least
        REQUIRE(A.nnz() == 5);
        REQUIRE(A(0, 0) == 1.0);
        REQUIRE(A(0, 1) == 0.0);
        REQUIRE(A(2, 2) == 5.0);

        std::size_t starts[]  = {0, 2, 3, 5};
        std::size_t indices[] = {0, 2, 1, 0, 2};
        double      data[]    = {1.0, 2.0, 3.0, 4.0, 5.0};
        counting_csr B(3, 3, 5, starts, indices, data);
        REQUIRE(B(1, 1) == 3.0);

        counting_csr C = B;   // copy allocates in the same space
        C.make_empty();
        REQUIRE(C.nnz() == 0);
        C.change_dim(4, 4);
        REQUIRE(C.ref_major().size() == 5);
    }
    REQUIRE(counting_space::allocations > 0);
    REQUIRE(counting_space::allocations == counting_space::deallocations);
}

TEST_CASE("compressed2D memory space: sparse algorithms run in another host space",
          "[mat][compressed2D][memory_space]") {
    auto A = sample<counting_csr>();
    auto H = sample<mat::compressed2D<double>>();

    vec::dense_vector<double> x = {1.0, 2.0, 3.0};

    SECTION("products") {
        vec::dense_vector<double> y(3), yh(3);
        y  = A * x;
        yh = H * x;
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(y(i) == yh(i));
        vec::dense_vector<double> z(3), zh(3);
        z  = trans(A) * x;
        zh = trans(H) * x;
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(z(i) == zh(i));
    }

    SECTION("symmetric permutation") {
        std::vector<std::size_t> p = {2, 0, 1};
        auto B  = sparse::util::symmetric_permute(A, p);
        auto BH = sparse::util::symmetric_permute(H, p);
        STATIC_REQUIRE(std::is_same_v<decltype(B), counting_csr>);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) REQUIRE(B(i, j) == BH(i, j));
    }

    SECTION("sparse LU solve") {
        vec::dense_vector<double> b = H * x;
        vec::dense_vector<double> sol(3);
        sparse::factorization::sparse_lu_solve(A, sol, b);
        for (std::size_t i = 0; i < 3; ++i)
            REQUIRE_THAT(sol(i), Catch::Matchers::WithinAbs(x(i), 1e-12));
    }

    SECTION("conjugate gradient on an SPD matrix") {
        counting_csr S(3, 3);
        {
            mat::inserter<counting_csr> ins(S);
            ins[0][0] << 4.0; ins[0][1] << 1.0;
            ins[1][0] << 1.0; ins[1][1] << 3.0;
            ins[2][2] << 2.0;
        }
        vec::dense_vector<double> b(3), sol(3, 0.0);
        b = S * x;
        itl::pc::identity<counting_csr> P(S);
        itl::basic_iteration<double> iter(b, 50, 1e-12);
        itl::cg(S, sol, b, P, iter);
        for (std::size_t i = 0; i < 3; ++i)
            REQUIRE_THAT(sol(i), Catch::Matchers::WithinAbs(x(i), 1e-9));
    }
}

TEST_CASE("compressed2D memory space: space_allocator constructs into storage it did not allocate (CI on #1004)",
          "[mat][compressed2D][memory_space]") {
    // A container may construct through its allocator into storage of its
    // own: MSVC's vector::insert builds its temporary in raw union storage
    // that way. The first space_allocator assigned to the "already live"
    // element instead of constructing one, which corrupted the heap there.
    tracked::live = 0;
    using alloc_t  = detail::space_allocator<tracked, counting_space>;
    using traits_t = std::allocator_traits<alloc_t>;
    alloc_t a;
    alignas(tracked) unsigned char buf[sizeof(tracked)];
    auto* p = reinterpret_cast<tracked*>(buf);
    traits_t::construct(a, p, std::string(100, 'x'));
    REQUIRE(tracked::live == 1);
    REQUIRE(p->payload == std::string(100, 'x'));
    traits_t::destroy(a, p);
    REQUIRE(tracked::live == 0);
}

TEST_CASE("compressed2D memory space: space_allocator keeps object lifetimes balanced",
          "[mat][compressed2D][memory_space]") {
    // Every element the vector constructs it also destroys, across growth,
    // erase, insert, shrink and copy, and every block goes back to the space.
    tracked::live = 0;
    counting_space::reset();
    {
        detail::space_vector<tracked, counting_space> v;
        v.reserve(4);
        v.emplace_back(std::string(100, 'a'));   // longer than any SSO buffer
        v.push_back(tracked(std::string(100, 'b')));
        v.resize(6);                              // reallocates
        REQUIRE(v[0].payload == std::string(100, 'a'));
        REQUIRE(v[1].payload == std::string(100, 'b'));
        v.pop_back();
        v.erase(v.begin());
        REQUIRE(v[0].payload == std::string(100, 'b'));
        v.insert(v.begin(), tracked(std::string(100, 'c')));
        REQUIRE(v[0].payload == std::string(100, 'c'));
        v.shrink_to_fit();
        auto w = v;                               // copy into a fresh allocation
        REQUIRE(w[1].payload == std::string(100, 'b'));
        v.clear();
        REQUIRE(v.empty());
    }
    REQUIRE(tracked::live == 0);
    REQUIRE(counting_space::allocations == counting_space::deallocations);
}

TEST_CASE("compressed2D memory space: empty, 1x1 and rectangular shapes (local review)",
          "[mat][compressed2D][memory_space]") {
    counting_space::reset();
    {
        counting_csr E;                                  // 0x0
        REQUIRE(E.num_rows() == 0);
        REQUIRE(E.nnz() == 0);
        REQUIRE(E.ref_major().size() == 1);
        REQUIRE(E.ref_major()[0] == 0);
        REQUIRE(E.ref_minor().empty());

        counting_csr Z(0, 0);
        { mat::inserter<counting_csr> ins(Z); }
        REQUIRE(Z.ref_major().size() == 1);
        REQUIRE(Z.nnz() == 0);

        counting_csr O(1, 1);
        { mat::inserter<counting_csr> ins(O); ins[0][0] << 7.0; }
        REQUIRE(O.nnz() == 1);
        REQUIRE(O(0, 0) == 7.0);
        vec::dense_vector<double> one = {2.0}, yo(1);
        yo = O * one;
        REQUIRE(yo(0) == 14.0);

        // 2x3: [1 0 2; 0 3 0]
        counting_csr R(2, 3);
        {
            mat::inserter<counting_csr> ins(R);
            ins[0][0] << 1.0; ins[0][2] << 2.0; ins[1][1] << 3.0;
        }
        REQUIRE(R.ref_major().size() == 3);
        REQUIRE(R.ref_minor().size() == 3);
        REQUIRE(R.ref_data().size() == 3);
        vec::dense_vector<double> x = {1.0, 2.0, 3.0}, y(2);
        y = R * x;
        REQUIRE(y(0) == 7.0);
        REQUIRE(y(1) == 6.0);
        vec::dense_vector<double> w = {1.0, 1.0}, z(3);
        z = trans(R) * w;
        REQUIRE(z(0) == 1.0);
        REQUIRE(z(1) == 3.0);
        REQUIRE(z(2) == 2.0);
    }
    REQUIRE(counting_space::allocations > 0);
    REQUIRE(counting_space::allocations == counting_space::deallocations);
}
