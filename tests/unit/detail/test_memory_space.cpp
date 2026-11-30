// Memory spaces in the storage layer (#223): the default is host memory and
// changes nothing, an owning container allocates through its space, a space
// without host access forbids element access, and the dispatch traits key on
// where the data lives.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/interface/dispatch_traits.hpp>

using namespace mtl;

namespace {

/// Host memory, with every allocation and deallocation counted: shows that an
/// owning container allocates through its space and not around it.
struct counting_space {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "counting";
    static inline std::size_t allocations = 0, deallocations = 0, elements = 0;

    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) {
        ++allocations;
        elements += n;
        return memory_space::host::allocate<T>(n);
    }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept {
        ++deallocations;
        memory_space::host::deallocate<T>(p, n);
    }
    static void reset() { allocations = deallocations = elements = 0; }
};

/// A space with an allocator but no host access, as a device space will be
/// once #225 gives it one. Its storage is host memory here, which nothing
/// dereferences: the tests only ask what compiles.
struct allocating_device_space {
    static constexpr bool host_accessible   = false;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "allocating device (test)";
    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) { return memory_space::host::allocate<T>(n); }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept { memory_space::host::deallocate<T>(p, n); }
};

template <typename Space>
using vector_in = vec::dense_vector<double, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                            tag::on_heap, std::size_t, Space>>;
template <typename Space>
using matrix_in = mat::dense2D<double, mat::parameters<tag::row_major, detail::c_index,
                                                       mat::non_fixed::dimensions, tag::on_heap,
                                                       std::size_t, Space>>;

// Element access, asked of a type: a requires-expression must depend on a
// template parameter to report false instead of failing to compile.
template <typename T> concept has_subscript   = requires(T& x) { x[0]; };
template <typename T> concept has_call1       = requires(const T& x) { x(0); };
template <typename T> concept has_call2       = requires(T& x) { x(0, 0); };
template <typename T> concept has_begin       = requires(T& x) { x.begin(); };
template <typename T> concept has_const_end   = requires(const T& x) { x.end(); };
template <typename T> concept has_data        = requires(T& x) { x.data(); };
template <typename T> concept has_plus_eq     = requires(T& a, const T& b) { a += b; };
template <typename T> concept has_minus_eq    = requires(T& a, const T& b) { a -= b; };
template <typename T> concept has_times_eq    = requires(T& a) { a *= 2.0; };
template <typename T> concept has_divide_eq   = requires(T& a) { a /= 2.0; };

/// A parameter bundle written before #223: the five aliases and no
/// memory_space. It must keep working, as host memory.
struct legacy_matrix_params {
    using orientation     = tag::row_major;
    using index_type      = detail::c_index;
    using dimensions_type = mat::non_fixed::dimensions;
    using storage         = tag::on_heap;
    using size_type       = std::size_t;
    static constexpr bool is_fixed = false;
};
struct legacy_vector_params {
    using orientation     = tag::col_major;
    using dimensions_type = vec::non_fixed::dimension;
    using storage         = tag::on_heap;
    using size_type       = std::size_t;
    static constexpr bool is_fixed = false;
};

} // namespace

TEST_CASE("memory spaces: a parameter bundle without memory_space is host (local review)",
          "[detail][memory_space]") {
    using LM = mat::dense2D<double, legacy_matrix_params>;
    using LV = vec::dense_vector<double, legacy_vector_params>;
    STATIC_REQUIRE(std::is_same_v<LM::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<LV::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<interface::memory_space_t<LM>, memory_space::host>);
    LM A(2, 3);
    A(1, 2) = 4.0;
    CHECK(A(1, 2) == 4.0);
    LV v(3, 1.5);
    CHECK(v[2] == 1.5);
    STATIC_REQUIRE(interface::BlasDenseMatrix<LM>);
}

TEST_CASE("memory spaces: the concepts", "[detail][memory_space]") {
    STATIC_REQUIRE(MemorySpace<memory_space::host>);
    STATIC_REQUIRE(MemorySpace<memory_space::device>);
    STATIC_REQUIRE(MemorySpace<memory_space::unified>);
    STATIC_REQUIRE(MemorySpace<counting_space>);
    STATIC_REQUIRE_FALSE(MemorySpace<int>);
    STATIC_REQUIRE(AllocatingMemorySpace<memory_space::host>);
    STATIC_REQUIRE(AllocatingMemorySpace<counting_space, float>);
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<memory_space::device>);    // until #225
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<memory_space::unified>);   // until #225
    STATIC_REQUIRE(host_accessible_v<memory_space::host>);
    STATIC_REQUIRE(host_accessible_v<memory_space::unified>);
    STATIC_REQUIRE_FALSE(host_accessible_v<memory_space::device>);
    STATIC_REQUIRE_FALSE(host_accessible_v<int>);   // not a space: false, not a hard error
}

TEST_CASE("memory spaces: the default is host and the types are unchanged", "[detail][memory_space]") {
    // parameters<> spelled with five arguments is the same type as before #223.
    STATIC_REQUIRE(std::is_same_v<
        mat::parameters<>,
        mat::parameters<tag::row_major, detail::c_index, mat::non_fixed::dimensions, tag::on_heap, std::size_t>>);
    STATIC_REQUIRE(std::is_same_v<
        mat::parameters<>,
        mat::parameters<tag::row_major, detail::c_index, mat::non_fixed::dimensions, tag::on_heap,
                        std::size_t, memory_space::host>>);
    STATIC_REQUIRE(std::is_same_v<vec::parameters<>::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<mat::dense2D<double>::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<vec::dense_vector<float>::memory_space, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<
        mat::dense2D<double>::memory_type,
        detail::contiguous_memory_block<double, tag::on_heap, 0, memory_space::host>>);
    STATIC_REQUIRE(std::is_same_v<
        detail::contiguous_memory_block<double, tag::on_heap>,
        detail::contiguous_memory_block<double, tag::on_heap, 0, memory_space::host>>);
    // Host storage is still over-aligned for SIMD loads.
    vec::dense_vector<double> v(37);
    CHECK(reinterpret_cast<std::uintptr_t>(v.data()) % detail::block_alignment<double> == 0);
}

TEST_CASE("memory spaces: an owning container allocates through its space", "[detail][memory_space]") {
    counting_space::reset();
    {
        vector_in<counting_space> v(10);
        CHECK(counting_space::allocations == 1);
        CHECK(counting_space::elements == 10);
        for (std::size_t i = 0; i < v.size(); ++i) CHECK(v[i] == 0.0);   // value-initialized
        v[3] = 2.5;

        vector_in<counting_space> w(v);                // a copy allocates
        CHECK(counting_space::allocations == 2);
        CHECK(w[3] == 2.5);

        vector_in<counting_space> m(std::move(w));     // a move does not
        CHECK(counting_space::allocations == 2);
        CHECK(m[3] == 2.5);

        matrix_in<counting_space> A(3, 4);
        CHECK(counting_space::allocations == 3);
        CHECK(counting_space::elements == 10 + 10 + 12);
        A(2, 3) = 7.0;
        CHECK(A(2, 3) == 7.0);
        CHECK(reinterpret_cast<std::uintptr_t>(A.data()) % detail::block_alignment<double> == 0);

        // A view of the caller's memory does not allocate, and frees nothing.
        std::vector<double> buf(5, 1.0);
        vector_in<counting_space> view(buf.size(), buf.data());
        CHECK(counting_space::allocations == 3);
        CHECK(view[4] == 1.0);
    }
    CHECK(counting_space::deallocations == 3);    // v, m (w's storage), A
}

TEST_CASE("memory spaces: device storage is described, not touched", "[detail][memory_space]") {
    // A device buffer the caller owns: the host pointer stands in for one here,
    // which is safe because nothing dereferences it.
    std::vector<double> stand_in(8);
    using V = vector_in<memory_space::device>;
    using M = matrix_in<memory_space::device>;
    V v(stand_in.size(), stand_in.data());
    M A(2, 4, stand_in.data());
    CHECK(v.size() == 8);
    CHECK(v.data() == stand_in.data());
    CHECK(A.num_rows() == 2);
    CHECK(A.data() == stand_in.data());
    CHECK_FALSE(v.owns_memory());

    // Element access does not exist for it (see compile_fail/
    // device_element_access.cpp for the diagnostic).
    STATIC_REQUIRE_FALSE(has_subscript<V>);
    STATIC_REQUIRE_FALSE(has_call1<V>);
    STATIC_REQUIRE_FALSE(has_begin<V>);
    STATIC_REQUIRE_FALSE(has_call2<M>);
    STATIC_REQUIRE_FALSE(has_const_end<M>);
    STATIC_REQUIRE(has_data<V>);
    // The same checks pass for host storage, so they test the constraint.
    STATIC_REQUIRE(has_subscript<vec::dense_vector<double>>);
    STATIC_REQUIRE(has_call1<vec::dense_vector<double>>);
    STATIC_REQUIRE(has_begin<vec::dense_vector<double>>);
    STATIC_REQUIRE(has_call2<mat::dense2D<double>>);
    STATIC_REQUIRE(has_const_end<mat::dense2D<double>>);

    // Moving the handle moves the pointer, not the elements.
    V w(std::move(v));
    CHECK(w.data() == stand_in.data());

    // Move assignment compiles in a device space (local review of #223): an
    // owning-to-owning move only exchanges pointers. A move that would copy
    // elements there aborts instead (see death/ for the host cases' rules).
    V e1, e2;
    e1 = std::move(e2);
    CHECK(e1.size() == 0);
    // Two views of the same device buffer: the move copies nothing, so it
    // does not abort (local review of #1003).
    V same1(stand_in.size(), stand_in.data()), same2(stand_in.size(), stand_in.data());
    same1 = std::move(same2);
    CHECK(same1.data() == stand_in.data());
    // An empty view moved into an empty owning block copies nothing either,
    // and the target stays owning (review of #1003).
    V empty_owner;
    V empty_view(0, stand_in.data());
    empty_owner = std::move(empty_view);
    CHECK(empty_owner.size() == 0);
    CHECK(empty_owner.owns_memory());
    STATIC_REQUIRE(std::is_move_assignable_v<V>);

    // Unified memory is host-accessible: element access works.
    using U = vector_in<memory_space::unified>;
    std::vector<double> ubuf{1.0, 2.0, 3.0};
    U u(ubuf.size(), ubuf.data());
    CHECK(u[2] == 3.0);
}

TEST_CASE("memory spaces: the dispatch traits key on where the data lives", "[detail][memory_space]") {
    using interface::memory_space_t;
    using DV = vector_in<memory_space::device>;
    using DM = matrix_in<memory_space::device>;
    using UV = vector_in<memory_space::unified>;
    STATIC_REQUIRE(std::is_same_v<memory_space_t<vec::dense_vector<double>>, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<const mat::dense2D<float>&>, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<DV>, memory_space::device>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<UV>, memory_space::unified>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<int>, memory_space::host>);   // no memory_space: host
    STATIC_REQUIRE(interface::in_memory_space_v<DM, memory_space::device>);
    STATIC_REQUIRE(interface::host_resident_v<mat::dense2D<double>>);
    STATIC_REQUIRE_FALSE(interface::host_resident_v<DM>);

    // The host fast paths accept host and unified storage, not device storage.
    STATIC_REQUIRE(interface::BlasDenseVector<vec::dense_vector<double>>);
    STATIC_REQUIRE(interface::BlasDenseVector<UV>);
    STATIC_REQUIRE_FALSE(interface::BlasDenseVector<DV>);
    STATIC_REQUIRE_FALSE(interface::SimdDenseVector<DV>);
    STATIC_REQUIRE_FALSE(interface::ThreadableDenseVector<DV>);
    STATIC_REQUIRE(interface::BlasDenseMatrix<mat::dense2D<double>>);
    STATIC_REQUIRE_FALSE(interface::BlasDenseMatrix<DM>);
    STATIC_REQUIRE_FALSE(interface::SimdDenseMatrix<DM>);
    STATIC_REQUIRE_FALSE(interface::ContiguousMatrixData<DM>);
}

TEST_CASE("memory spaces: views keep the space of what they view", "[detail][memory_space]") {
    vector_in<counting_space> v(4);
    auto cv = vec::const_view(v);
    STATIC_REQUIRE(std::is_same_v<decltype(cv)::memory_space, counting_space>);
    matrix_in<counting_space> A(2, 2);
    auto cA = mat::const_view(A);
    STATIC_REQUIRE(std::is_same_v<decltype(cA)::memory_space, counting_space>);
    CHECK(cA(1, 1) == 0.0);
}

TEST_CASE("memory spaces: every element write needs host access (review of #1003)", "[detail][memory_space]") {
    // An allocating space without host access can own storage, but nothing
    // may write its elements from the host: not the filling constructors, not
    // expression assignment, not the compound operators.
    using DV = vector_in<allocating_device_space>;
    using DM = matrix_in<allocating_device_space>;
    using HV = vec::dense_vector<double>;
    using HM = mat::dense2D<double>;
    STATIC_REQUIRE(std::is_constructible_v<DV, std::size_t>);   // owning storage, no writes
    STATIC_REQUIRE_FALSE(std::is_constructible_v<DV, std::size_t, double>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<DV, std::initializer_list<double>>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<DV, const std::vector<double>&>);
    STATIC_REQUIRE(std::is_constructible_v<HV, std::size_t, double>);
    STATIC_REQUIRE(std::is_constructible_v<HV, std::initializer_list<double>>);
    STATIC_REQUIRE(std::is_constructible_v<HV, const std::vector<double>&>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<DM, std::initializer_list<std::initializer_list<double>>>);
    STATIC_REQUIRE(std::is_constructible_v<HM, std::initializer_list<std::initializer_list<double>>>);
    STATIC_REQUIRE_FALSE(has_plus_eq<DV>);
    STATIC_REQUIRE_FALSE(has_times_eq<DV>);
    STATIC_REQUIRE_FALSE(has_minus_eq<DM>);
    STATIC_REQUIRE_FALSE(has_divide_eq<DM>);
    STATIC_REQUIRE(has_plus_eq<HV>);
    STATIC_REQUIRE(has_times_eq<HV>);
    STATIC_REQUIRE(has_minus_eq<HM>);
    STATIC_REQUIRE(has_divide_eq<HM>);

    // An owning host matrix or vector from a device view would read the view's
    // elements on the host.
    std::vector<double> stand_in(6);
    matrix_in<memory_space::device> A(2, 3, stand_in.data());
    auto cA = mat::const_view(A);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HM, decltype(cA)>);
    vector_in<memory_space::device> v(6, stand_in.data());
    auto cv = vec::const_view(v);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HV, decltype(cv)>);
    HM H(2, 3);
    STATIC_REQUIRE(std::is_constructible_v<HM, decltype(mat::const_view(H))>);

    // SuiteSparse runs on the host.
    STATIC_REQUIRE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>, HV, HV>);
    STATIC_REQUIRE_FALSE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>,
                                                                   vector_in<memory_space::device>, HV>);
    STATIC_REQUIRE_FALSE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>, HV,
                                                                   vector_in<memory_space::device>>);
}

TEST_CASE("memory spaces: moves that copy nothing work without host access (review of #1003)",
          "[detail][memory_space]") {
    // An owning block with elements in a space without host access: moving an
    // empty view into it leaves an empty owner, as on the host, and moving a
    // view of its own buffer into it changes nothing. Neither copies elements,
    // so neither may abort.
    using DV = vector_in<allocating_device_space>;
    DV owner(3);
    DV empty_view;
    owner = std::move(empty_view);
    CHECK(owner.size() == 0);
    CHECK(owner.owns_memory());

    DV owner2(4);
    double* const p = owner2.data();
    DV self_view(4, p);
    owner2 = std::move(self_view);
    CHECK(owner2.data() == p);
    CHECK(owner2.size() == 4);
    CHECK(owner2.owns_memory());
}

TEST_CASE("memory spaces: unified views move-assign without an allocator (review of #1003)",
          "[detail][memory_space]") {
    // unified is host-accessible and has no allocator yet. Move assignment
    // between two views of the same size copies the elements in place, and
    // needs no allocation, so it compiles and runs.
    using U = vector_in<memory_space::unified>;
    std::vector<double> a_buf{1.0, 2.0, 3.0}, b_buf{4.0, 5.0, 6.0};
    U a(a_buf.size(), a_buf.data()), b(b_buf.size(), b_buf.data());
    a = std::move(b);
    CHECK(a.data() == a_buf.data());   // still a view of a_buf
    CHECK(a_buf == std::vector<double>{4.0, 5.0, 6.0});
    STATIC_REQUIRE(std::is_move_assignable_v<U>);
}

TEST_CASE("memory spaces: unified views copy-assign and reshape without an allocator (review of #1003)",
          "[detail][memory_space]") {
    // Copy assignment and change_dim allocate only to change the size; at the
    // same size they work in a space without an allocator, and another size
    // throws instead of failing to compile.
    using U  = vector_in<memory_space::unified>;
    using UM = matrix_in<memory_space::unified>;
    std::vector<double> a_buf{1.0, 2.0, 3.0}, b_buf{4.0, 5.0, 6.0};
    U a(a_buf.size(), a_buf.data());
    const U b(b_buf.size(), b_buf.data());
    a = b;
    CHECK(a.data() == a_buf.data());
    CHECK(a_buf == std::vector<double>{4.0, 5.0, 6.0});
    STATIC_REQUIRE(std::is_copy_assignable_v<U>);

    // A 2 x 3 view reshaped to 3 x 2 keeps its 6 elements and its buffer.
    std::vector<double> m_buf(6, 1.5);
    UM M(2, 3, m_buf.data());
    M.change_dim(3, 2);
    CHECK(M.num_rows() == 3);
    CHECK(M.data() == m_buf.data());
    CHECK(M(2, 1) == 1.5);

#if MTL5_HAS_EXCEPTIONS
    // An owning (empty) unified block cannot grow: there is no allocator.
    U owning;
    CHECK_THROWS_AS(owning = b, std::domain_error);
    UM owning_m;
    CHECK_THROWS_AS(owning_m.change_dim(2, 2), std::domain_error);
#endif
}
