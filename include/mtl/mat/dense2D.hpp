#pragma once
// MTL5 -- Dense 2D matrix (replaces MTL4 dense2D)
// Composition-based design with contiguous_memory_block, C++20 concepts
#include <algorithm>
#include <cassert>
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
#include <mtl/concepts/matrix.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/traits/elem_work.hpp>
#include <mtl/detail/contiguous_memory_block.hpp>
#include <mtl/detail/ewise.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/mat/expr/expr_alias.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/mat/dimension.hpp>
#include <mtl/mat/parameter.hpp>

namespace mtl::detail {

/// True when two matrix parameter bundles agree in every axis but the memory
/// space (#1012): a dense2D of one may be built from, and assigned, a dense2D
/// of the other. A change of orientation, index base, dimensions, storage or
/// size type is a change of layout or kind, not of where the elements live.
template <typename P1, typename P2>
inline constexpr bool mat_params_differ_only_in_space_v =
    std::is_same_v<typename P1::orientation, typename P2::orientation>
    && std::is_same_v<typename P1::index_type, typename P2::index_type>
    && std::is_same_v<typename P1::dimensions_type, typename P2::dimensions_type>
    && std::is_same_v<typename P1::storage, typename P2::storage>
    && std::is_same_v<typename P1::size_type, typename P2::size_type>
    && !std::is_same_v<memory_space_of_t<P1>, memory_space_of_t<P2>>;

} // namespace mtl::detail

namespace mtl::mat {

/// Dense row/column-major matrix with configurable dimensions and storage.
template <typename Value, typename Parameters = parameters<>>
class dense2D {
public:
    // -- Parameter extraction --------------------------------------------
    using param_type   = Parameters;
    using orientation  = typename Parameters::orientation;
    using index_type   = typename Parameters::index_type;
    using dim_type     = typename Parameters::dimensions_type;
    using size_type    = typename Parameters::size_type;

    // Derive static size for memory block
    static constexpr bool is_fixed = dim_type::is_fixed;
    static constexpr std::size_t static_size = []() constexpr {
        if constexpr (is_fixed) return dim_type::rows * dim_type::cols;
        else return std::size_t{0};
    }();

    using actual_storage = typename Parameters::storage;
    /// Where the elements live (#223). Element access needs host access.
    /// A parameter bundle without a memory_space (one written before #223) is host.
    using memory_space = ::mtl::detail::memory_space_of_t<Parameters>;
    static constexpr bool host_access = memory_space::host_accessible;
    using memory_type = detail::contiguous_memory_block<Value, actual_storage, static_size, memory_space>;

    /// A read-only view (tag::read_only storage) over a caller's `const Value*`:
    /// only const access, so writing through it does not compile. It is still a
    /// dense2D<Value, Parameters>, so every operation that takes
    /// `const dense2D<V, P>&` accepts it. Copying it gives another view of the
    /// same buffer; it cannot be assigned to or resized.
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

    // -- Offset computation ----------------------------------------------
private:
    static constexpr size_type compute_offset(size_type r, size_type c, size_type ldim) {
        if constexpr (std::is_same_v<orientation, tag::row_major>)
            return r * ldim + c;
        else
            return c * ldim + r;
    }

    void set_ldim() {
        if constexpr (std::is_same_v<orientation, tag::row_major>)
            ldim_ = num_cols();
        else
            ldim_ = num_rows();
    }

public:
    // -- Default constructor ---------------------------------------------
    dense2D() : mem_{}, dims_{}, ldim_{0} {
        if constexpr (is_fixed) set_ldim();
    }

    // -- (rows, cols) constructor ----------------------------------------
    dense2D(size_type rows, size_type cols) requires (!read_only)
        : mem_(rows * cols), dims_{}, ldim_{0}
    {
        if constexpr (!is_fixed) {
            dims_.set_dimensions(rows, cols);
        } else {
            assert(rows == dim_type::rows && cols == dim_type::cols
                   && "Size must match fixed dimensions");
        }
        set_ldim();
    }

    // -- Dimension object constructor ------------------------------------
    explicit dense2D(const dim_type& d) requires (!is_fixed && !read_only)
        : mem_(d.num_rows() * d.num_cols()), dims_(d), ldim_{0}
    {
        set_ldim();
    }

    // -- External pointer constructor ------------------------------------
    // In a space whose handle is not a pointer (#1017), it takes that handle.
    dense2D(size_type rows, size_type cols, handle_type ptr) requires (!read_only)
        : mem_(ptr, rows * cols, false), dims_{}, ldim_{0}
    {
        if constexpr (!is_fixed) {
            dims_.set_dimensions(rows, cols);
        }
        set_ldim();
    }

    // -- Read-only view constructor --------------------------------------
    // Over a const buffer (or a mutable one, viewed read-only), rows x cols in
    // this orientation with no padding. The pointer is stored without const
    // only because the memory block is shared with the mutable matrices; no
    // member of a read-only matrix writes through it.
    dense2D(size_type rows, size_type cols, const Value* ptr) requires read_only
        : dense2D(rows, cols, const_cast<Value*>(ptr), read_only_view_tag{}) {}

    // In a space whose handle is not a pointer (#1017), it takes that handle.
    dense2D(size_type rows, size_type cols, handle_type h)
        requires (read_only && !std::is_same_v<handle_type, Value*>)
        : dense2D(rows, cols, h, read_only_view_tag{}) {}

private:
    struct read_only_view_tag {};
    dense2D(size_type rows, size_type cols, handle_type h, read_only_view_tag)
        : mem_(h, rows * cols, true), dims_{}, ldim_{0}
    {
        if constexpr (!is_fixed) {
            dims_.set_dimensions(rows, cols);
        } else {
            assert(rows == dim_type::rows && cols == dim_type::cols
                   && "Size must match fixed dimensions");
        }
        set_ldim();
    }

public:
    // -- Initializer list of initializer lists ---------------------------
    // Every row must have the first row's length (#824): a longer one wrote
    // past the buffer, a shorter one left zeros.
    dense2D(std::initializer_list<std::initializer_list<Value>> il) requires (!read_only && host_access)
        : dense2D(il.size(), il.size() > 0 ? il.begin()->size() : 0)
    {
        for (const auto& row : il) {
            if (row.size() != num_cols())
                ::mtl::detail::throw_or_abort(
                    std::invalid_argument("dense2D: initializer-list rows differ in length"));
        }
        size_type r = 0;
        for (const auto& row : il) {
            size_type c = 0;
            for (const auto& val : row) {
                mem_[compute_offset(r, c, ldim_)] = val;
                ++c;
            }
            ++r;
        }
    }

    // -- Copy / Move -----------------------------------------------------
    dense2D(const dense2D&) requires (!read_only) = default;
    dense2D& operator=(const dense2D&) requires (!read_only) = default;
    ~dense2D() = default;

    /// An owning matrix from a read-only view: copies the elements, so the
    /// copy can be changed. The view may differ in orientation and index base.
    /// Explicit (#855): implicit, it let a view passed to a by-value dense2D
    /// parameter deep-copy without a word at the call site. Write
    /// dense2D<double>(view).
    template <typename P2>
        requires (!read_only && host_access && !std::same_as<P2, Parameters>
                  && dense2D<Value, P2>::read_only && dense2D<Value, P2>::host_access)
    explicit dense2D(const dense2D<Value, P2>& view)
        : dense2D(static_cast<size_type>(view.num_rows()), static_cast<size_type>(view.num_cols()))
    {
        using view_orientation = typename P2::orientation;
        const Value* src = view.begin();
        const std::size_t ld = view.get_ldim();
        for (size_type r = 0; r < num_rows(); ++r)
            for (size_type c = 0; c < num_cols(); ++c) {
                const std::size_t off = std::is_same_v<view_orientation, tag::row_major>
                    ? std::size_t(r) * ld + std::size_t(c) : std::size_t(c) * ld + std::size_t(r);
                mem_[compute_offset(r, c, ldim_)] = src[off];
            }
    }

    /// A copy of a matrix in another memory space (#1012): the bundles agree
    /// in every axis but the space, so the layouts match, and both spaces are
    /// host-accessible, so the copy is a host loop. This matrix owns its copy,
    /// so its space must allocate. Explicit, as the view copy above (#855).
    template <typename P2>
        requires (!read_only && host_access && AllocatingMemorySpace<memory_space, Value>
                  && dense2D<Value, P2>::host_access
                  && detail::mat_params_differ_only_in_space_v<Parameters, P2>)
    explicit dense2D(const dense2D<Value, P2>& src)
        : dense2D(static_cast<size_type>(src.num_rows()), static_cast<size_type>(src.num_cols()))
    {
        copy_from_space(src);
    }

    /// Assignment from a matrix in another host-accessible memory space
    /// (#1012), with the rules of expression assignment: a matrix over an
    /// external buffer keeps it and receives the elements in the source's
    /// shape, and a source with another element count throws. Two views of
    /// one buffer in the same shape copy nothing. A source that overlaps this
    /// matrix's storage otherwise (part of it, the same buffer in another
    /// shape, or the buffer a resize would free) is copied out first.
    template <typename P2>
        requires (!read_only && host_access && dense2D<Value, P2>::host_access
                  && detail::mat_params_differ_only_in_space_v<Parameters, P2>)
    dense2D& operator=(const dense2D<Value, P2>& src) {
        const auto r = static_cast<size_type>(src.num_rows());
        const auto c = static_cast<size_type>(src.num_cols());
        if (!owns_memory() && r * c != size())
            ::mtl::detail::throw_or_abort(
                std::domain_error("dense2D: cannot assign a matrix of another size to an external-pointer matrix"));
        if (r == num_rows() && c == num_cols()
            && static_cast<const void*>(src.begin()) == static_cast<const void*>(begin()))
            return *this;
        if (detail::storage_overlaps(*this, src)) {
            const Value* first = src.begin();
            const std::vector<Value> tmp(first, first + std::size_t(r) * std::size_t(c));
            change_dim(r, c);
            std::copy(tmp.begin(), tmp.end(), mem_.begin());
            return *this;
        }
        change_dim(r, c);
        copy_from_space(src);
        return *this;
    }

    /// Copying a read-only view gives another view of the same buffer, not a
    /// copy of its elements: like the view itself, the copy is valid only while
    /// the caller's buffer is (#855). For an owning copy, construct a
    /// dense2D<Value> from it.
    dense2D(const dense2D& other) requires read_only
        : mem_(block_handle(other.data()), other.mem_.size(), true),
          dims_(other.dims_), ldim_(other.ldim_) {}
    dense2D& operator=(const dense2D&) requires read_only = delete;

    dense2D(dense2D&& other) noexcept(std::is_nothrow_move_constructible_v<memory_type>)
        : mem_(std::move(other.mem_)), dims_(other.dims_), ldim_(other.ldim_)
    {
        // A fixed-size source keeps its shape (and, on the heap, gets fresh
        // storage), so it keeps its leading dimension too.
        if constexpr (!is_fixed) {
            other.dims_.set_dimensions(0, 0);
            other.ldim_ = 0;
        }
    }

    /// A matrix over an external buffer with as many elements keeps its
    /// buffer and receives the elements, in the source's shape; the source
    /// keeps its own (#829). An owning matrix stays owning: a source over an
    /// external buffer is copied, not taken over (#856).
    dense2D& operator=(dense2D&&) requires read_only = delete;
    dense2D& operator=(dense2D&& other) noexcept requires (!read_only) {
        if (this != &other) {
            const bool in_place = mem_.assigns_in_place(other.mem_.size());
            mem_ = std::move(other.mem_);
            dims_ = other.dims_;
            ldim_ = other.ldim_;
            // An owning source's storage was taken, so it is empty now. A
            // non-owning one was copied (#856) and keeps its buffer and shape.
            if (!in_place && other.mem_.size() == 0) {
                if constexpr (!is_fixed) {
                    other.dims_.set_dimensions(0, 0);
                    other.ldim_ = 0;
                }
            }
        }
        return *this;
    }

    // -- Expression template construction / assignment -------------------
    // Each side is addressed from its own index base: the (r, c)-th element
    // counted from 0 is read from expr at (r + eb, c + eb), eb its operands'
    // base (detail::index_base_of), and written to this matrix at (r + tb,
    // c + tb), tb its own. So D = 2.0 * Z works with D one-based and Z
    // zero-based, and the other way round (issue 1142).
    template <typename Expr>
        requires (!read_only && host_access && Matrix<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense2D(const Expr& expr)
        : dense2D(static_cast<size_type>(expr.num_rows()),
                   static_cast<size_type>(expr.num_cols()))
    {
        // Element-wise sweep over the FLATTENED (r,c) space: each element is
        // independent, so the contiguous element chunking is bit-identical to the
        // serial nested loop, and a wide/short expression splits just like a tall
        // one (serial at MTL5_NUM_THREADS=1). See mtl/detail/ewise.hpp.
        constexpr size_type tb = index_type::base;
        constexpr auto eb = static_cast<size_type>(detail::index_base_of<Expr>());
        detail::parallel_ewise_2d(num_rows(), num_cols(), traits::elem_work_v(expr),
                                  [&](std::size_t r, std::size_t c) {
            (*this)(r + tb, c + tb) = static_cast<Value>(expr(r + eb, c + eb));
        });
    }

    template <typename Expr>
        requires (!read_only && host_access && Matrix<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense2D& operator=(const Expr& expr) {
        // A matrix over an external buffer is never re-pointed by assignment:
        // an expression with another element count throws. change_dim on it,
        // an explicit resize, does detach it (#829).
        if (!owns_memory()
            && static_cast<size_type>(expr.num_rows()) * static_cast<size_type>(expr.num_cols()) != size())
            ::mtl::detail::throw_or_abort(
                std::domain_error("dense2D: cannot assign a matrix of another size to an external-pointer matrix"));
        // An expression that reads this matrix other than at (r, c) -- through
        // trans(), another view or a lazy product -- is evaluated into a
        // temporary first (#824, mat/expr/expr_alias.hpp).
        if (reads_this_elsewhere(expr)) {
            const dense2D tmp(expr);
            change_dim(tmp.num_rows(), tmp.num_cols());
            assign_elements(tmp);
            return *this;
        }
        change_dim(static_cast<size_type>(expr.num_rows()),
                   static_cast<size_type>(expr.num_cols()));
        constexpr size_type tb = index_type::base;
        constexpr auto eb = static_cast<size_type>(detail::index_base_of<Expr>());
        detail::parallel_ewise_2d(num_rows(), num_cols(), traits::elem_work_v(expr),
                                  [&](std::size_t r, std::size_t c) {
            (*this)(r + tb, c + tb) = static_cast<Value>(expr(r + eb, c + eb));
        });
        return *this;
    }

    template <typename Expr>
        requires (!read_only && host_access && Matrix<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense2D& operator+=(const Expr& expr) {
        assert(num_rows() == expr.num_rows() && num_cols() == expr.num_cols());
        constexpr size_type tb = index_type::base;   // each side from its own base (issue 1142)
        constexpr auto eb = static_cast<size_type>(detail::index_base_of<Expr>());
        if (reads_this_elsewhere(expr)) {   // as in operator=(expr)
            const dense2D tmp(expr);
            detail::parallel_ewise_2d(num_rows(), num_cols(), 1,
                                      [&](std::size_t r, std::size_t c) {
                (*this)(r + tb, c + tb) += tmp(r + tb, c + tb);
            });
            return *this;
        }
        detail::parallel_ewise_2d(num_rows(), num_cols(), traits::elem_work_v(expr),
                                  [&](std::size_t r, std::size_t c) {
            (*this)(r + tb, c + tb) += static_cast<Value>(expr(r + eb, c + eb));
        });
        return *this;
    }

    template <typename Expr>
        requires (!read_only && host_access && Matrix<Expr> && traits::is_expression_v<Expr>
                  && std::convertible_to<typename Expr::value_type, Value>)
    dense2D& operator-=(const Expr& expr) {
        assert(num_rows() == expr.num_rows() && num_cols() == expr.num_cols());
        constexpr size_type tb = index_type::base;   // each side from its own base (issue 1142)
        constexpr auto eb = static_cast<size_type>(detail::index_base_of<Expr>());
        if (reads_this_elsewhere(expr)) {   // as in operator=(expr)
            const dense2D tmp(expr);
            detail::parallel_ewise_2d(num_rows(), num_cols(), 1,
                                      [&](std::size_t r, std::size_t c) {
                (*this)(r + tb, c + tb) -= tmp(r + tb, c + tb);
            });
            return *this;
        }
        detail::parallel_ewise_2d(num_rows(), num_cols(), traits::elem_work_v(expr),
                                  [&](std::size_t r, std::size_t c) {
            (*this)(r + tb, c + tb) -= static_cast<Value>(expr(r + eb, c + eb));
        });
        return *this;
    }

private:
    /// Whether expr reads this matrix anywhere but at the element it writes.
    template <typename Expr>
    bool reads_this_elsewhere(const Expr& expr) const {
        const auto* lo = reinterpret_cast<const unsigned char*>(mem_.begin());
        const detail::alias_target t{this, lo, lo + size() * sizeof(Value)};
        return detail::alias_reads_target_elsewhere(expr, t);
    }

    /// Copy the elements of src, a matrix of this shape and layout in another
    /// host-accessible space (#1012), in place. The bundles agree in
    /// orientation and index base and both leading dimensions are tight, so
    /// the storage is copied as it lies, whatever the index base.
    template <typename P2>
    void copy_from_space(const dense2D<Value, P2>& src) {
        const Value* first = src.begin();
        std::copy(first, first + size(), mem_.begin());
    }

    /// Copy src's elements into this matrix, of the same shape, in place:
    /// the storage is kept, so an external-pointer matrix keeps writing its
    /// caller's buffer.
    void assign_elements(const dense2D& src) {
        detail::parallel_ewise_2d(num_rows(), num_cols(), 1,
                                  [&](std::size_t r, std::size_t c) {
            constexpr size_type b = index_type::base;   // src has this type, so this base
            (*this)(r + b, c + b) = src(r + b, c + b);
        });
    }

public:
    // -- Element access --------------------------------------------------
    Value& operator()(size_type r, size_type c) requires (!read_only && host_access) {
        auto ri = index_type::to_internal(r);
        auto ci = index_type::to_internal(c);
        if constexpr (bounds_checking) {
            if (ri >= num_rows() || ci >= num_cols())
                ::mtl::detail::throw_or_abort(std::out_of_range("dense2D: index out of range"));
        }
        return mem_[compute_offset(ri, ci, ldim_)];
    }

    const_reference operator()(size_type r, size_type c) const requires host_access {
        auto ri = index_type::to_internal(r);
        auto ci = index_type::to_internal(c);
        if constexpr (bounds_checking) {
            if (ri >= num_rows() || ci >= num_cols())
                ::mtl::detail::throw_or_abort(std::out_of_range("dense2D: index out of range"));
        }
        return mem_[compute_offset(ri, ci, ldim_)];
    }

    // -- Size / shape ----------------------------------------------------
    size_type num_rows() const {
        if constexpr (is_fixed) return dim_type::rows;
        else return dims_.num_rows();
    }

    size_type num_cols() const {
        if constexpr (is_fixed) return dim_type::cols;
        else return dims_.num_cols();
    }

    size_type size() const { return num_rows() * num_cols(); }

    size_type get_ldim() const { return ldim_; }

    // -- Data access -----------------------------------------------------
    /// Whether this matrix owns its elements: false for one made over an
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
    void change_dim(size_type r, size_type c) requires (!read_only) {
        if constexpr (is_fixed) {
            assert(r == dim_type::rows && c == dim_type::cols
                   && "Cannot change fixed dimensions");
        } else {
            auto new_sz = r * c;
            if (new_sz != size()) {
                mem_.realloc(new_sz);
            }
            dims_.set_dimensions(r, c);
            set_ldim();
        }
    }

    void checked_change_dim(size_type r, size_type c) requires (!read_only) {
        if constexpr (is_fixed) {
            if (r != dim_type::rows || c != dim_type::cols)
                ::mtl::detail::throw_or_abort(std::domain_error("dense2D: cannot resize fixed-size matrix"));
        } else {
            change_dim(r, c);
        }
    }

    // -- Compound assignment operators -----------------------------------
    dense2D& operator+=(const dense2D& other) requires (!read_only && host_access) {
        assert(num_rows() == other.num_rows() && num_cols() == other.num_cols());
        for (size_type i = 0; i < size(); ++i) mem_[i] += other.mem_[i];
        return *this;
    }

    dense2D& operator-=(const dense2D& other) requires (!read_only && host_access) {
        assert(num_rows() == other.num_rows() && num_cols() == other.num_cols());
        for (size_type i = 0; i < size(); ++i) mem_[i] -= other.mem_[i];
        return *this;
    }

    template <typename S> requires (!read_only && host_access && Scalar<S>)
    dense2D& operator*=(const S& alpha) {
        for (size_type i = 0; i < size(); ++i) mem_[i] *= alpha;
        return *this;
    }

    template <typename S> requires (!read_only && host_access && Field<S>)
    dense2D& operator/=(const S& alpha) {
        for (size_type i = 0; i < size(); ++i) mem_[i] /= alpha;
        return *this;
    }

    // -- Swap ------------------------------------------------------------
    void swap(dense2D& other) noexcept requires (!read_only) {
        mem_.swap(other.mem_);
        if constexpr (!is_fixed) {
            auto tr = dims_.num_rows(), tc = dims_.num_cols();
            dims_.set_dimensions(other.dims_.num_rows(), other.dims_.num_cols());
            other.dims_.set_dimensions(tr, tc);
        }
        using std::swap;
        swap(ldim_, other.ldim_);
    }

    /// Found by ADL (`using std::swap; swap(a, b);`): exchanges the storage,
    /// so a matrix over an external buffer and an owning one trade places.
    /// std::swap goes through the moves instead, and a move into an external
    /// matrix of another size aborts (#856).
    friend void swap(dense2D& a, dense2D& b) noexcept requires (!read_only) { a.swap(b); }

private:
    memory_type mem_;

    /// The handle a read-only view's block stores: a pointer without const
    /// (no member of a read-only matrix writes through it), any other handle
    /// as it is.
    template <typename H>
    static handle_type block_handle(H h) {
        if constexpr (std::is_same_v<H, Value*> || std::is_same_v<H, const Value*>) return const_cast<Value*>(h);
        else return h;   // any other handle, a pointer to an opaque token included
    }
    [[no_unique_address]] dim_type dims_;
    size_type ldim_;
};

// -- Read-only views --------------------------------------------------------

/// A read-only dense matrix over memory the caller owns (tag::read_only):
/// const access only, no allocation, no copy of the elements. The buffer
/// holds rows x cols elements in Orientation order with no padding.
template <typename Value, typename Orientation = tag::row_major>
using const_matrix_view = dense2D<Value,
    parameters<Orientation, detail::c_index, non_fixed::dimensions, tag::read_only>>;

/// A read-only row-major view of the rows x cols elements at ptr. For a
/// column-major buffer, use const_matrix_view<Value, tag::col_major> directly.
/// The buffer must outlive the view.
template <typename Value>
const_matrix_view<Value> const_view(std::size_t rows, std::size_t cols, const Value* ptr) {
    return const_matrix_view<Value>(rows, cols, ptr);
}

/// A read-only view of A's elements, in A's orientation and index base: hand
/// a matrix to code that must not change it, without copying it. A must
/// outlive the view.
template <typename Value, typename Parameters>
auto const_view(const dense2D<Value, Parameters>& A) {
    using view_params = parameters<typename Parameters::orientation, typename Parameters::index_type,
                                   non_fixed::dimensions, tag::read_only, typename Parameters::size_type,
                                   ::mtl::detail::memory_space_of_t<Parameters>>;
    return dense2D<Value, view_params>(
        static_cast<typename view_params::size_type>(A.num_rows()),
        static_cast<typename view_params::size_type>(A.num_cols()), A.data());
}

/// A view of a temporary would dangle at the end of the full-expression.
template <typename Value, typename Parameters>
void const_view(const dense2D<Value, Parameters>&&) = delete;

// -- Free functions in mtl::mat ------------------------------------------

template <typename Value, typename Parameters>
auto num_rows(const dense2D<Value, Parameters>& m) { return m.num_rows(); }

template <typename Value, typename Parameters>
auto num_cols(const dense2D<Value, Parameters>& m) { return m.num_cols(); }

template <typename Value, typename Parameters>
auto size(const dense2D<Value, Parameters>& m) { return m.size(); }

} // namespace mtl::mat

// -- Traits specializations ---------------------------------------------

namespace mtl::traits {

template <typename Value, typename Parameters>
struct category<mat::dense2D<Value, Parameters>> {
    using type = tag::dense;
};

} // namespace mtl::traits

namespace mtl::ashape {

template <typename Value, typename Parameters>
struct ashape<::mtl::mat::dense2D<Value, Parameters>> {
    using type = mat<Value>;
};

} // namespace mtl::ashape

// -- Convenience alias --------------------------------------------------
namespace mtl { using mat::dense2D; }
