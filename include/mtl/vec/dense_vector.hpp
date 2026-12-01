#pragma once
// MTL5 -- Dense vector (replaces MTL4 dense_vector)
// Composition-based design with contiguous_memory_block, C++20 concepts
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/config.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/tag/storage.hpp>
#include <mtl/tag/sparsity.hpp>
#include <mtl/traits/category.hpp>
#include <mtl/traits/ashape.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/detail/contiguous_memory_block.hpp>
#include <mtl/detail/ewise.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/vec/dimension.hpp>
#include <mtl/vec/parameter.hpp>

namespace mtl::detail {

/// True when two vector parameter bundles agree in every axis but the memory
/// space (#1012): a dense_vector of one may be built from, and assigned, a
/// dense_vector of the other. A change of orientation, dimensions, storage or
/// size type is a change of shape or kind, not of where the elements live.
template <typename P1, typename P2>
inline constexpr bool vec_params_differ_only_in_space_v =
    std::is_same_v<typename P1::orientation, typename P2::orientation>
    && std::is_same_v<typename P1::dimensions_type, typename P2::dimensions_type>
    && std::is_same_v<typename P1::storage, typename P2::storage>
    && std::is_same_v<typename P1::size_type, typename P2::size_type>
    && !std::is_same_v<memory_space_of_t<P1>, memory_space_of_t<P2>>;

} // namespace mtl::detail

namespace mtl::vec {

/// Dense vector with configurable orientation, storage, and dimensions.
template <typename Value, typename Parameters = parameters<>>
class dense_vector {
public:
    // -- Parameter extraction --------------------------------------------
    using param_type   = Parameters;
    using orientation  = typename Parameters::orientation;
    using dim_type     = typename Parameters::dimensions_type;
    using size_type    = typename Parameters::size_type;

    // Derive static size: N for fixed, 0 for dynamic
    static constexpr std::size_t static_size = dim_type::value;
    using actual_storage = typename Parameters::storage;
    /// Where the elements live (#223). Element access needs host access.
    /// A parameter bundle without a memory_space (one written before #223) is host.
    using memory_space = ::mtl::detail::memory_space_of_t<Parameters>;
    static constexpr bool host_access = memory_space::host_accessible;
    using memory_type = detail::contiguous_memory_block<Value, actual_storage, static_size, memory_space>;

    /// A read-only view (tag::read_only storage) over a caller's `const Value*`:
    /// only const access, so writing through it does not compile. It is still a
    /// dense_vector<Value, Parameters>, so every operation that takes
    /// `const dense_vector<V, P>&` accepts it. Copying it gives another view of
    /// the same buffer; it cannot be assigned to or resized.
    static constexpr bool read_only = std::is_same_v<actual_storage, tag::read_only>;

    // -- Standard type aliases -------------------------------------------
    using value_type      = Value;
    using reference       = std::conditional_t<read_only, const Value&, Value&>;
    using const_reference = const Value&;
    using pointer         = std::conditional_t<read_only, const Value*, Value*>;
    using const_pointer   = const Value*;
    /// What data() returns: how the memory space names the storage (#1017).
    /// Value* and const Value* in every space whose handle is a pointer, host
    /// memory included; an object with an offset in a space whose storage is
    /// not addressed by a pointer, whose host address begin() gives where the
    /// space is host-accessible.
    using handle_type       = typename memory_type::handle_type;
    using const_handle_type = typename memory_type::const_handle_type;

    // -- Default constructor ---------------------------------------------
    dense_vector() : mem_{}, dim_{} {}

    // -- Size constructor (dynamic only) ---------------------------------
    explicit dense_vector(size_type n) requires (!read_only) : mem_(n), dim_{} {
        if constexpr (!dim_type::is_fixed) {
            dim_.set_size(n);
        } else {
            assert(n == static_size && "Size must match fixed dimension");
        }
    }

    // -- Size + fill value constructor -----------------------------------
    dense_vector(size_type n, const Value& val) requires (!read_only && host_access) : dense_vector(n) {
        std::fill_n(mem_.begin(), size(), val);
    }

    // -- External pointer constructor ------------------------------------
    // A template on the exact pointer type, so a literal 0 in
    // dense_vector(n, 0) is the fill value, not a null pointer (#829).
    // Assignment writes the caller's buffer and never re-points it; see
    // detail::contiguous_memory_block. In a space whose handle is not a
    // pointer (#1017), it takes that handle.
    template <typename Ptr>
        requires (!read_only && std::same_as<Ptr, handle_type>)
    dense_vector(size_type n, Ptr ptr) : mem_(ptr, n, false), dim_{} {
        if constexpr (!dim_type::is_fixed) {
            dim_.set_size(n);
        }
    }

    // -- Read-only view constructor --------------------------------------
    // Over a const buffer (or a mutable one, viewed read-only). The pointer is
    // stored without const only because the memory block is shared with the
    // mutable vectors; no member of a read-only vector writes through it.
    // In a space whose handle is not a pointer (#1017), it takes that handle.
    template <typename Ptr>
        requires (read_only && (std::same_as<Ptr, const Value*> || std::same_as<Ptr, Value*>
                                || std::same_as<Ptr, handle_type>))
    dense_vector(size_type n, Ptr ptr) : mem_(block_handle(ptr), n, true), dim_{} {
        if constexpr (!dim_type::is_fixed) {
            dim_.set_size(n);
        } else {
            assert(n == static_size && "Size must match fixed dimension");
        }
    }

    // -- Initializer list constructor ------------------------------------
    dense_vector(std::initializer_list<Value> il) requires (!read_only && host_access) : dense_vector(il.size()) {
        std::copy(il.begin(), il.end(), mem_.begin());
    }

    // -- Construct from std::vector --------------------------------------
    explicit dense_vector(const std::vector<Value>& v) requires (!read_only && host_access) : dense_vector(v.size()) {
        std::copy(v.begin(), v.end(), mem_.begin());
    }

    // -- Copy / Move -----------------------------------------------------
    dense_vector(const dense_vector&) requires (!read_only) = default;
    dense_vector& operator=(const dense_vector&) requires (!read_only) = default;
    ~dense_vector() = default;

    /// An owning (or external) vector from a read-only view: copies the
    /// elements, so the copy can be changed. Explicit (#855): implicit, it
    /// let a view passed to a by-value dense_vector parameter deep-copy
    /// without a word at the call site. Write dense_vector<double>(view).
    template <typename P2>
        requires (!read_only && host_access && !std::same_as<P2, Parameters>
                  && dense_vector<Value, P2>::read_only && dense_vector<Value, P2>::host_access)
    explicit dense_vector(const dense_vector<Value, P2>& view)
        : dense_vector(static_cast<size_type>(view.size())) {
        std::copy(view.begin(), view.end(), mem_.begin());
    }

    /// A copy of a vector in another memory space (#1012): the bundles agree
    /// in every axis but the space, and both spaces are host-accessible, so
    /// the copy is a host loop. This vector owns its copy, so its space must
    /// allocate. Explicit, as the view copy above (#855): a vector passed to a
    /// by-value parameter of another space does not deep-copy without a word
    /// at the call site.
    template <typename P2>
        requires (!read_only && host_access && AllocatingMemorySpace<memory_space, Value>
                  && dense_vector<Value, P2>::host_access
                  && detail::vec_params_differ_only_in_space_v<Parameters, P2>)
    explicit dense_vector(const dense_vector<Value, P2>& src)
        : dense_vector(static_cast<size_type>(src.size())) {
        std::copy(src.begin(), src.end(), mem_.begin());
    }

    /// Assignment from a vector in another host-accessible memory space
    /// (#1012), with the rules of expression assignment: a vector over an
    /// external buffer keeps it and receives the elements, and a source of
    /// another size throws. So y = A * x works for y in shared memory, where
    /// A * x is a host vector. Two views of one buffer copy nothing. A source
    /// that overlaps this vector's storage otherwise (a view of part of it, or
    /// of the buffer a resize would free) is copied out first.
    template <typename P2>
        requires (!read_only && host_access && dense_vector<Value, P2>::host_access
                  && detail::vec_params_differ_only_in_space_v<Parameters, P2>)
    dense_vector& operator=(const dense_vector<Value, P2>& src) {
        const auto n = static_cast<size_type>(src.size());
        if (!owns_memory() && n != size())
            ::mtl::detail::throw_or_abort(
                std::domain_error("dense_vector: cannot assign a vector of another size to an external-pointer vector"));
        if (n == size() && static_cast<const void*>(src.begin()) == static_cast<const void*>(begin()))
            return *this;
        if (detail::storage_overlaps(*this, src)) {
            const std::vector<Value> tmp(src.begin(), src.end());
            change_dim(n);
            std::copy(tmp.begin(), tmp.end(), begin());
            return *this;
        }
        change_dim(n);
        std::copy(src.begin(), src.end(), begin());
        return *this;
    }

    /// Copying a read-only view gives another view of the same buffer, not a
    /// copy of its elements: like the view itself, the copy is valid only while
    /// the caller's buffer is (#855). For an owning copy, construct a
    /// dense_vector<Value> from it.
    dense_vector(const dense_vector& other) requires read_only
        : mem_(block_handle(other.data()), other.size(), true), dim_(other.dim_) {}
    dense_vector& operator=(const dense_vector&) requires read_only = delete;

    dense_vector(dense_vector&& other) noexcept(std::is_nothrow_move_constructible_v<memory_type>)
        : mem_(std::move(other.mem_)), dim_(other.dim_)
    {
        if constexpr (!dim_type::is_fixed) other.dim_.set_size(0);
    }

    /// A vector over an external buffer of the same size keeps its buffer and
    /// receives the elements; the source keeps its size (#829). An owning
    /// vector stays owning: a source over an external buffer is copied, not
    /// taken over, and keeps its buffer (#856).
    dense_vector& operator=(dense_vector&&) requires read_only = delete;
    dense_vector& operator=(dense_vector&& other) noexcept requires (!read_only) {
        if (this != &other) {
            const bool in_place = mem_.assigns_in_place(other.mem_.size());
            mem_ = std::move(other.mem_);
            if (!in_place) {
                dim_ = other.dim_;
                if constexpr (!dim_type::is_fixed) other.dim_.set_size(other.mem_.size());
            }
        }
        return *this;
    }

    // -- Expression template construction / assignment -------------------
    template <typename Expr>
        requires (!read_only && host_access && Vector<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense_vector(const Expr& expr) : dense_vector(static_cast<size_type>(expr.size())) {
        // Element-wise sweep: each element is independent, so the contiguous
        // chunking is bit-identical to the serial loop (serial at
        // MTL5_NUM_THREADS=1). See mtl/detail/ewise.hpp.
        detail::parallel_ewise(size(), 1, [&](std::size_t i) {
            (*this)(i) = static_cast<Value>(expr(i));
        });
    }

    template <typename Expr>
        requires (!read_only && host_access && Vector<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense_vector& operator=(const Expr& expr) {
        // A vector over an external buffer is never re-pointed by assignment;
        // change_dim on it, an explicit resize, does detach it (#829).
        if (!owns_memory() && static_cast<size_type>(expr.size()) != size())
            ::mtl::detail::throw_or_abort(
                std::domain_error("dense_vector: cannot assign a vector of another size to an external-pointer vector"));
        change_dim(static_cast<size_type>(expr.size()));
        detail::parallel_ewise(size(), 1, [&](std::size_t i) {
            (*this)(i) = static_cast<Value>(expr(i));
        });
        return *this;
    }

    template <typename Expr>
        requires (!read_only && host_access && Vector<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense_vector& operator+=(const Expr& expr) {
        assert(size() == expr.size());
        detail::parallel_ewise(size(), 1, [&](std::size_t i) {
            (*this)(i) += static_cast<Value>(expr(i));
        });
        return *this;
    }

    template <typename Expr>
        requires (!read_only && host_access && Vector<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense_vector& operator-=(const Expr& expr) {
        assert(size() == expr.size());
        detail::parallel_ewise(size(), 1, [&](std::size_t i) {
            (*this)(i) -= static_cast<Value>(expr(i));
        });
        return *this;
    }

    // -- Element access --------------------------------------------------
    Value& operator()(size_type i) requires (!read_only && host_access) {
        if constexpr (bounds_checking) {
            if (i >= size()) ::mtl::detail::throw_or_abort(std::out_of_range("dense_vector: index out of range"));
        }
        return mem_[i];
    }

    const_reference operator()(size_type i) const requires host_access {
        if constexpr (bounds_checking) {
            if (i >= size()) ::mtl::detail::throw_or_abort(std::out_of_range("dense_vector: index out of range"));
        }
        return mem_[i];
    }

    Value& operator[](size_type i) requires (!read_only && host_access) { return operator()(i); }
    const_reference operator[](size_type i) const requires host_access { return operator()(i); }

    // -- Size / shape ----------------------------------------------------
    size_type size() const {
        if constexpr (dim_type::is_fixed) return static_size;
        else return dim_.size();
    }

    bool empty() const { return size() == 0; }

    /// Orientation-aware row/column dimensions
    size_type num_rows() const {
        if constexpr (std::is_same_v<orientation, tag::col_major>) return size();
        else return 1;
    }

    size_type num_cols() const {
        if constexpr (std::is_same_v<orientation, tag::col_major>) return 1;
        else return size();
    }

    /// Stride is always 1 for dense vectors
    static constexpr size_type stride() { return 1; }

    // -- Data access -----------------------------------------------------
    /// Whether this vector owns its elements: false for one made over an
    /// external pointer, whose elements belong to the caller.
    bool owns_memory() const noexcept {
        return mem_.category() == ::mtl::detail::memory_category::own;
    }

    handle_type       data()       requires (!read_only) { return mem_.data(); }
    const_handle_type data() const { return mem_.data(); }

    Value*        begin()       requires (!read_only && host_access) { return mem_.begin(); }
    const_pointer begin() const requires host_access { return mem_.begin(); }
    Value*        end()         requires (!read_only && host_access) { return mem_.end(); }
    const_pointer end()   const requires host_access { return mem_.end(); }

    // -- Dimension modification ------------------------------------------
    void change_dim(size_type n) requires (!read_only) {
        if constexpr (dim_type::is_fixed) {
            assert(n == static_size && "Cannot change fixed dimension");
        } else {
            if (n != size()) {
                mem_.realloc(n);
                dim_.set_size(n);
            }
        }
    }

    void checked_change_dim(size_type n) requires (!read_only) {
        if constexpr (dim_type::is_fixed) {
            if (n != static_size)
                ::mtl::detail::throw_or_abort(std::domain_error("dense_vector: cannot resize fixed-size vector"));
        } else {
            change_dim(n);
        }
    }

    // -- Compound assignment operators -----------------------------------
    dense_vector& operator+=(const dense_vector& other) requires (!read_only && host_access) {
        assert(size() == other.size());
        for (size_type i = 0; i < size(); ++i) mem_[i] += other.mem_[i];
        return *this;
    }

    dense_vector& operator-=(const dense_vector& other) requires (!read_only && host_access) {
        assert(size() == other.size());
        for (size_type i = 0; i < size(); ++i) mem_[i] -= other.mem_[i];
        return *this;
    }

    template <typename S> requires (!read_only && host_access && Scalar<S>)
    dense_vector& operator*=(const S& alpha) {
        for (size_type i = 0; i < size(); ++i) mem_[i] *= alpha;
        return *this;
    }

    template <typename S> requires (!read_only && host_access && Field<S>)
    dense_vector& operator/=(const S& alpha) {
        for (size_type i = 0; i < size(); ++i) mem_[i] /= alpha;
        return *this;
    }

    // -- Swap ------------------------------------------------------------
    void swap(dense_vector& other) noexcept requires (!read_only) {
        mem_.swap(other.mem_);
        if constexpr (!dim_type::is_fixed) {
            using std::swap;
            auto tmp = dim_.size();
            dim_.set_size(other.dim_.size());
            other.dim_.set_size(tmp);
        }
    }

    /// Found by ADL (`using std::swap; swap(v, w);`): exchanges the storage,
    /// so a vector over an external buffer and an owning one trade places.
    /// std::swap goes through the moves instead, and a move into an external
    /// vector of another size aborts (#856).
    friend void swap(dense_vector& a, dense_vector& b) noexcept requires (!read_only) { a.swap(b); }

private:
    memory_type mem_;

    /// The handle a read-only view's block stores: a pointer without const
    /// (no member of a read-only vector writes through it), any other handle
    /// as it is.
    template <typename H>
    static handle_type block_handle(H h) {
        if constexpr (std::is_same_v<H, Value*> || std::is_same_v<H, const Value*>) return const_cast<Value*>(h);
        else return h;   // any other handle, a pointer to an opaque token included
    }
    [[no_unique_address]] dim_type dim_;
};

// -- Read-only views --------------------------------------------------------

/// A read-only dense vector over memory the caller owns (tag::read_only):
/// const access only, no allocation, no copy of the elements.
template <typename Value, typename Orientation = tag::col_major>
using const_vector_view =
    dense_vector<Value, parameters<Orientation, non_fixed::dimension, tag::read_only>>;

/// A read-only view of the n elements at ptr. The buffer must outlive the view.
///   void rhs(double t, const double* y, double* dydt, std::size_t n) {
///       const auto Y = vec::const_view(n, y);          // no const_cast
///       vec::dense_vector<double> dY(n, dydt);         // writes dydt in place
///       dY = A * Y;
///   }
template <typename Value>
const_vector_view<Value> const_view(std::size_t n, const Value* ptr) {
    return const_vector_view<Value>(n, ptr);
}

/// A read-only view of v's elements, in v's orientation: hand a vector to
/// code that must not change it, without copying it. v must outlive the view.
template <typename Value, typename Parameters>
auto const_view(const dense_vector<Value, Parameters>& v) {
    using view_params = parameters<typename Parameters::orientation, non_fixed::dimension,
                                   tag::read_only, typename Parameters::size_type,
                                   ::mtl::detail::memory_space_of_t<Parameters>>;
    return dense_vector<Value, view_params>(
        static_cast<typename view_params::size_type>(v.size()), v.data());
}

/// A view of a temporary would dangle at the end of the full-expression.
template <typename Value, typename Parameters>
void const_view(const dense_vector<Value, Parameters>&&) = delete;

// -- Free functions in mtl::vec ------------------------------------------

template <typename Value, typename Parameters>
auto size(const dense_vector<Value, Parameters>& v) { return v.size(); }

template <typename Value, typename Parameters>
auto num_rows(const dense_vector<Value, Parameters>& v) { return v.num_rows(); }

template <typename Value, typename Parameters>
auto num_cols(const dense_vector<Value, Parameters>& v) { return v.num_cols(); }

template <typename Value, typename Parameters>
    requires (!dense_vector<Value, Parameters>::read_only)
void fill(dense_vector<Value, Parameters>& v, const std::type_identity_t<Value>& val) {
    std::fill(v.begin(), v.end(), val);
}

} // namespace mtl::vec

// -- Traits specializations ---------------------------------------------

namespace mtl::traits {

template <typename Value, typename Parameters>
struct category<vec::dense_vector<Value, Parameters>> {
    using type = tag::dense;
};

} // namespace mtl::traits

namespace mtl::ashape {

template <typename Value, typename Parameters>
struct ashape<vec::dense_vector<Value, Parameters>> {
    using type = std::conditional_t<
        std::is_same_v<typename Parameters::orientation, tag::col_major>,
        cvec<Value>,
        rvec<Value>
    >;
};

} // namespace mtl::ashape

// -- Convenience alias --------------------------------------------------
namespace mtl { using vec::dense_vector; }
