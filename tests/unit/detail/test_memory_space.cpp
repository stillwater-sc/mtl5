// Memory spaces in the storage layer (#223): the default is host memory and
// changes nothing, an owning container allocates through its space, a space
// without host access forbids element access, and the dispatch traits key on
// where the data lives.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/interface/dispatch_traits.hpp>

#include "emulated_runtime.hpp"

using namespace mtl;

// Device and shared memory that their runtime does not allocate: they only
// describe memory the caller owns (#1017; before it, memory_space::device and
// memory_space::unified, which had no allocator).
using dev_space    = memory_space::device<mtl_test::describe_only>;
using shared_space = memory_space::shared<mtl_test::describe_only>;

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
/// can be once its runtime allocates (#1017). Its storage is host memory here, which nothing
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
    STATIC_REQUIRE(MemorySpace<dev_space>);
    STATIC_REQUIRE(MemorySpace<shared_space>);
    STATIC_REQUIRE(MemorySpace<counting_space>);
    STATIC_REQUIRE_FALSE(MemorySpace<int>);
    STATIC_REQUIRE(AllocatingMemorySpace<memory_space::host>);
    STATIC_REQUIRE(AllocatingMemorySpace<counting_space, float>);
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<dev_space>);      // its runtime allocates nothing
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<shared_space>);   // its runtime allocates nothing
    STATIC_REQUIRE(host_accessible_v<memory_space::host>);
    STATIC_REQUIRE(host_accessible_v<shared_space>);
    STATIC_REQUIRE_FALSE(host_accessible_v<dev_space>);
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
    using V = vector_in<dev_space>;
    using M = matrix_in<dev_space>;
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

    // Shared memory is host-accessible: element access works.
    using U = vector_in<shared_space>;
    std::vector<double> ubuf{1.0, 2.0, 3.0};
    U u(ubuf.size(), ubuf.data());
    CHECK(u[2] == 3.0);
}

TEST_CASE("memory spaces: the dispatch traits key on where the data lives", "[detail][memory_space]") {
    using interface::memory_space_t;
    using DV = vector_in<dev_space>;
    using DM = matrix_in<dev_space>;
    using UV = vector_in<shared_space>;
    STATIC_REQUIRE(std::is_same_v<memory_space_t<vec::dense_vector<double>>, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<const mat::dense2D<float>&>, memory_space::host>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<DV>, dev_space>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<UV>, shared_space>);
    STATIC_REQUIRE(std::is_same_v<memory_space_t<int>, memory_space::host>);   // no memory_space: host
    STATIC_REQUIRE(interface::in_memory_space_v<DM, dev_space>);
    STATIC_REQUIRE(interface::host_resident_v<mat::dense2D<double>>);
    STATIC_REQUIRE_FALSE(interface::host_resident_v<DM>);

    // The host fast paths accept host and shared storage, not device storage.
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
    matrix_in<dev_space> A(2, 3, stand_in.data());
    auto cA = mat::const_view(A);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HM, decltype(cA)>);
    vector_in<dev_space> v(6, stand_in.data());
    auto cv = vec::const_view(v);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HV, decltype(cv)>);
    HM H(2, 3);
    STATIC_REQUIRE(std::is_constructible_v<HM, decltype(mat::const_view(H))>);

    // SuiteSparse runs on the host.
    STATIC_REQUIRE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>, HV, HV>);
    STATIC_REQUIRE_FALSE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>,
                                                                   vector_in<dev_space>, HV>);
    STATIC_REQUIRE_FALSE(interface::suitesparse_solve_dispatches_v<mat::compressed2D<double>, HV,
                                                                   vector_in<dev_space>>);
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

TEST_CASE("memory spaces: shared views move-assign without an allocator (review of #1003)",
          "[detail][memory_space]") {
    // shared_space is host-accessible and has no allocator. Move assignment
    // between two views of the same size copies the elements in place, and
    // needs no allocation, so it compiles and runs.
    using U = vector_in<shared_space>;
    std::vector<double> a_buf{1.0, 2.0, 3.0}, b_buf{4.0, 5.0, 6.0};
    U a(a_buf.size(), a_buf.data()), b(b_buf.size(), b_buf.data());
    a = std::move(b);
    CHECK(a.data() == a_buf.data());   // still a view of a_buf
    CHECK(a_buf == std::vector<double>{4.0, 5.0, 6.0});
    STATIC_REQUIRE(std::is_move_assignable_v<U>);
}

TEST_CASE("memory spaces: shared views copy-assign and reshape without an allocator (review of #1003)",
          "[detail][memory_space]") {
    // Copy assignment and change_dim allocate only to change the size; at the
    // same size they work in a space without an allocator, and another size
    // throws instead of failing to compile.
    using U  = vector_in<shared_space>;
    using UM = matrix_in<shared_space>;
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
    // An owning (empty) shared block cannot grow: there is no allocator.
    U owning;
    CHECK_THROWS_AS(owning = b, std::domain_error);
    UM owning_m;
    CHECK_THROWS_AS(owning_m.change_dim(2, 2), std::domain_error);
#endif
}

// -- Issue 1012: construction and assignment across host-accessible spaces ----

namespace {
template <typename Space>
using f_matrix_in = mat::dense2D<double, mat::parameters<tag::col_major, detail::f_index,
                                                         mat::non_fixed::dimensions, tag::on_heap,
                                                         std::size_t, Space>>;
using row_vector = vec::dense_vector<double, vec::parameters<tag::row_major>>;
} // namespace

TEST_CASE("memory spaces: vectors copy across host-accessible spaces (issue 1012)",
          "[detail][memory_space][1012]") {
    using HV = vec::dense_vector<double>;
    using CV = vector_in<counting_space>;
    // An explicit copy in each direction, through each space's allocator.
    counting_space::reset();
    const HV h{1.0, 2.0, 3.0};
    CV c(h);
    CHECK(counting_space::allocations == 1);
    CHECK(c.size() == 3);
    CHECK(c[0] == 1.0);
    CHECK(c[2] == 3.0);
    c[1] = 20.0;
    HV back(c);
    CHECK(back[1] == 20.0);
    CHECK(h[1] == 2.0);                    // a copy, not a view

    // Assignment in each direction, resizing an owning target.
    CV c2;
    c2 = h;
    CHECK(c2.size() == 3);
    CHECK(c2[2] == 3.0);
    HV h2(5, 0.0);
    h2 = c;
    CHECK(h2.size() == 3);
    CHECK(h2[1] == 20.0);

    // Explicit, as the view copy (#855): no silent deep copy into a by-value
    // parameter of another space.
    STATIC_REQUIRE(std::is_constructible_v<CV, const HV&>);
    STATIC_REQUIRE_FALSE(std::is_convertible_v<const HV&, CV>);
    STATIC_REQUIRE(std::is_assignable_v<CV&, const HV&>);
    STATIC_REQUIRE(std::is_assignable_v<HV&, const CV&>);

    // A bundle written before #223 is host, so it pairs with any other host-accessible space.
    using LV = vec::dense_vector<double, legacy_vector_params>;
    LV l(3);
    l = c;
    CHECK(l[1] == 20.0);
    STATIC_REQUIRE(std::is_assignable_v<CV&, const LV&>);
}

TEST_CASE("memory spaces: y = A * x into a shared view (issue 1012)", "[detail][memory_space][1012]") {
    using U = vector_in<shared_space>;
    mat::dense2D<double> A = {{2.0, 0.0}, {0.0, 3.0}};
    std::vector<double> xbuf{1.0, 1.0}, ybuf(2, -1.0);
    U x(xbuf.size(), xbuf.data()), y(ybuf.size(), ybuf.data());
    y = A * x;                             // A * x is a host vector
    CHECK(y.data() == ybuf.data());        // the view writes through
    CHECK(ybuf == std::vector<double>{2.0, 3.0});

    // A view of another size is not re-pointed: it throws, as for an expression.
    vec::dense_vector<double> three{1.0, 2.0, 3.0};
#if MTL5_HAS_EXCEPTIONS
    CHECK_THROWS_AS(y = three, std::domain_error);
    // An owning shared vector cannot grow: shared_space has no allocator, so
    // it throws as same-type copy assignment does, and the converting
    // constructor, which must allocate, does not exist.
    U owning;
    CHECK_THROWS_AS(owning = three, std::domain_error);
#endif
    STATIC_REQUIRE_FALSE(std::is_constructible_v<U, const vec::dense_vector<double>&>);
    CHECK(ybuf == std::vector<double>{2.0, 3.0});

    // Two views of one buffer copy nothing.
    vec::dense_vector<double> host_view(ybuf.size(), ybuf.data());
    y = host_view;
    CHECK(ybuf == std::vector<double>{2.0, 3.0});
}

TEST_CASE("memory spaces: matrices copy across host-accessible spaces (issue 1012)",
          "[detail][memory_space][1012]") {
    using HM = mat::dense2D<double>;
    using CM = matrix_in<counting_space>;
    const HM H = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    counting_space::reset();
    CM C(H);
    CHECK(counting_space::allocations == 1);
    CHECK(C.num_rows() == 2);
    CHECK(C(1, 2) == 6.0);
    C(0, 1) = 20.0;
    HM back(C);
    CHECK(back(0, 1) == 20.0);
    CM C2;
    C2 = H;
    CHECK(C2(1, 0) == 4.0);
    STATIC_REQUIRE_FALSE(std::is_convertible_v<const HM&, CM>);

    // A shared view takes the source's shape and keeps its buffer.
    using UM = matrix_in<shared_space>;
    std::vector<double> buf(6, 0.0);
    UM U(3, 2, buf.data());
    U = H;
    CHECK(U.num_rows() == 2);
    CHECK(U.num_cols() == 3);
    CHECK(U.data() == buf.data());
    CHECK(buf == std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
#if MTL5_HAS_EXCEPTIONS
    const HM small = {{1.0, 2.0}, {3.0, 4.0}};
    CHECK_THROWS_AS(U = small, std::domain_error);
#endif

    // A 1-based, column-major pair: the storage is copied as it lies.
    f_matrix_in<memory_space::host> F(2, 2);
    F(1, 1) = 1.0; F(2, 1) = 2.0; F(1, 2) = 3.0; F(2, 2) = 4.0;
    f_matrix_in<counting_space> G(F);
    CHECK(G(2, 1) == 2.0);
    CHECK(G(1, 2) == 3.0);
    F(2, 2) = 0.0;
    F = G;
    CHECK(F(2, 2) == 4.0);
}

TEST_CASE("memory spaces: no copy across a change of shape or into a space without host access (issue 1012)",
          "[detail][memory_space][1012]") {
    using HV = vec::dense_vector<double>;
    using HM = mat::dense2D<double>;
    // A row vector is another shape, not another space.
    STATIC_REQUIRE_FALSE(std::is_assignable_v<HV&, const row_vector&>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HV, const row_vector&>);
    // Another orientation or index base is another layout.
    STATIC_REQUIRE_FALSE(std::is_assignable_v<matrix_in<counting_space>&, const f_matrix_in<memory_space::host>&>);
    // A space without host access, as source or target: that transfer is mtl::copy (#1017).
    using DV = vector_in<allocating_device_space>;
    using DM = matrix_in<allocating_device_space>;
    STATIC_REQUIRE_FALSE(std::is_assignable_v<HV&, const DV&>);
    STATIC_REQUIRE_FALSE(std::is_assignable_v<DV&, const HV&>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HV, const DV&>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<DV, const HV&>);
    STATIC_REQUIRE_FALSE(std::is_assignable_v<HM&, const DM&>);
    STATIC_REQUIRE_FALSE(std::is_assignable_v<DM&, const HM&>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<HM, const DM&>);
    STATIC_REQUIRE_FALSE(std::is_assignable_v<vector_in<dev_space>&, const HV&>);
}

namespace {
/// Host memory that overwrites what it frees, so a read of freed storage sees
/// -999 instead of the old values by luck (local review of #1012).
struct scribbling_space {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "scribbling";
    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) { return memory_space::host::allocate<T>(n); }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept {
        if constexpr (std::is_arithmetic_v<T>)
            for (std::size_t i = 0; i < n; ++i) p[i] = T(-999);
        memory_space::host::deallocate<T>(p, n);
    }
};
} // namespace

TEST_CASE("memory spaces: a source in another space that aliases the target (local review of #1012)",
          "[detail][memory_space][1012]") {
    // A host view of the first half of an owning vector in another space: the
    // resize frees the buffer the view reads, so the view is copied out first.
    using SV = vector_in<scribbling_space>;
    SV s(6);
    for (std::size_t i = 0; i < 6; ++i) s[i] = double(i + 1);
    const vec::dense_vector<double> half(3, s.data());
    s = half;
    REQUIRE(s.size() == 3);
    CHECK(s[0] == 1.0);
    CHECK(s[1] == 2.0);
    CHECK(s[2] == 3.0);

    using SM = matrix_in<scribbling_space>;
    SM S(2, 3);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c) S(r, c) = double(3 * r + c + 1);
    const mat::dense2D<double> row0(1, 3, S.data());
    S = row0;
    REQUIRE(S.num_rows() == 1);
    CHECK(S(0, 0) == 1.0);
    CHECK(S(0, 1) == 2.0);
    CHECK(S(0, 2) == 3.0);

    // The same buffer in another shape, same element count: the shape changes,
    // the elements do not.
    std::vector<double> buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    matrix_in<shared_space> U(2, 3, buf.data());
    const mat::dense2D<double> tall(3, 2, buf.data());
    U = tall;
    CHECK(U.num_rows() == 3);
    CHECK(U(2, 1) == 6.0);
    CHECK(buf == std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
}

TEST_CASE("memory spaces: partly overlapping views in two spaces (local review of #1012)",
          "[detail][memory_space][1012]") {
    using U = vector_in<shared_space>;
    // Target after source, and target before source: each as if copied
    // through a temporary.
    std::vector<double> a{1.0, 2.0, 3.0, 4.0};
    U ahead(3, a.data() + 1);
    ahead = vec::dense_vector<double>(3, a.data());
    CHECK(a == std::vector<double>{1.0, 1.0, 2.0, 3.0});

    std::vector<double> b{1.0, 2.0, 3.0, 4.0};
    U behind(3, b.data());
    behind = vec::dense_vector<double>(3, b.data() + 1);
    CHECK(b == std::vector<double>{2.0, 3.0, 4.0, 4.0});

    using UM = matrix_in<shared_space>;
    std::vector<double> m{1.0, 2.0, 3.0, 4.0};
    UM M(1, 3, m.data() + 1);
    M = mat::dense2D<double>(1, 3, m.data());
    CHECK(m == std::vector<double>{1.0, 1.0, 2.0, 3.0});
}

namespace {
/// Host memory whose next allocation can be made to throw std::bad_alloc.
struct failing_space {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "failing";
    static inline bool fail_next = false;
    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) {
        if (fail_next) { fail_next = false; throw std::bad_alloc{}; }
        return memory_space::host::allocate<T>(n);
    }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept { memory_space::host::deallocate<T>(p, n); }
};
} // namespace

#if MTL5_HAS_EXCEPTIONS
TEST_CASE("memory spaces: a failed resize keeps the old storage (review of #1014)",
          "[detail][memory_space][1012]") {
    // realloc freed the old storage before allocating the new one, so a
    // failed allocation left a vector of size 3 over no storage at all.
    vector_in<failing_space> v(3);
    v[0] = 1.0; v[1] = 2.0; v[2] = 3.0;
    const vec::dense_vector<double> five(5, 7.0);
    failing_space::fail_next = true;
    CHECK_THROWS_AS(v = five, std::bad_alloc);
    REQUIRE(v.data() != nullptr);
    REQUIRE(v.size() == 3);
    CHECK(v[2] == 3.0);

    matrix_in<failing_space> M(2, 2);
    M(1, 1) = 4.0;
    const mat::dense2D<double> big(3, 3);
    failing_space::fail_next = true;
    CHECK_THROWS_AS(M = big, std::bad_alloc);
    REQUIRE(M.data() != nullptr);
    REQUIRE(M.num_rows() == 2);
    CHECK(M(1, 1) == 4.0);
}
#endif

TEST_CASE("memory spaces: an owner copy-assigned a same-space view of itself at another size (issue 1105)",
          "[detail][memory_space]") {
    // The resize frees the old buffer, which the view reads: the old buffer
    // must live until the copy is done. scribbling_space overwrites freed
    // storage, so a read after the free sees -999; ASan reports it as well.
    using SV = vector_in<scribbling_space>;
    SV s(6);
    for (std::size_t i = 0; i < 6; ++i) s[i] = double(i + 1);
    const SV half(3, s.data());
    s = half;
    REQUIRE(s.size() == 3);
    CHECK(s[0] == 1.0);
    CHECK(s[1] == 2.0);
    CHECK(s[2] == 3.0);

    using SM = matrix_in<scribbling_space>;
    SM S(2, 3);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c) S(r, c) = double(3 * r + c + 1);
    const SM row0(1, 3, S.data());
    S = row0;
    REQUIRE(S.num_rows() == 1);
    CHECK(S(0, 0) == 1.0);
    CHECK(S(0, 1) == 2.0);
    CHECK(S(0, 2) == 3.0);

    // The host space, as the sweep found it.
    vec::dense_vector<double> v(10);
    for (std::size_t i = 0; i < 10; ++i) v[i] = double(i + 1);
    const vec::dense_vector<double> w(5, v.data());
    v = w;
    REQUIRE(v.size() == 5);
    CHECK(v[4] == 5.0);
}
