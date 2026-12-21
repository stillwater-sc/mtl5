#pragma once
// MTL5 -- block_matrix: block-quantized weights in a memory space (#1124).
//
// block_matrix_view (#629) reads encoded blocks where they already are, in a
// file or a memory map, on the host. A GPU product needs them in device
// memory, so block_matrix OWNS a copy of the encoded bytes in a memory space,
// in the same layout: row-major, each row cols / block_size consecutive
// blocks. The bytes are copied as they are, never decoded: the device kernels
// decode them inside the product, so the weights are never expanded in
// memory.
//
//   block_matrix<S, Space> W(view);   // the view's bytes, copied into Space
//   mult(W, x, y);                    // y = W x (operation/block_mult.hpp)
//
// In a host-accessible space, view() is a block_matrix_view over the copy,
// for element access and the host products.

#include <cstddef>
#include <span>
#include <utility>
#include <type_traits>

#include <mtl/concepts/block_scheme.hpp>
#include <mtl/mat/block_matrix_view.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/vec/parameter.hpp>

namespace mtl::mat {

/// The encoded bytes of a `rows x cols` matrix of scheme `S`, in `Space`.
/// Move-only where the space's containers are (device memory).
template <BlockScheme S, typename Space = memory_space::host>
class block_matrix {
public:
    using scheme_type  = S;
    using memory_space = Space;
    using value_type   = float;
    using size_type    = std::size_t;
    /// The bytes, as unsigned char: a dense_vector of them in Space.
    using bytes_type = vec::dense_vector<unsigned char,
                                         vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                         std::size_t, Space>>;

    static constexpr size_type block_size  = S::block_size;
    static constexpr size_type block_bytes = S::block_bytes;

    /// A copy of the view's bytes in Space. The view has checked the shape.
    explicit block_matrix(const block_matrix_view<S>& v)
        : rows_(v.num_rows()), cols_(v.num_cols()), bytes_(v.bytes().size()) {
        const std::span<const std::byte> b = v.bytes();
        if (b.empty()) return;
        vec::dense_vector<unsigned char> host(b.size());
        for (std::size_t i = 0; i < b.size(); ++i) host[i] = static_cast<unsigned char>(b[i]);
        ::mtl::copy(host, bytes_);
    }

    block_matrix(const block_matrix&) = default;
    block_matrix(block_matrix&&) = default;
    block_matrix& operator=(block_matrix&&) = default;
    /// Copies the bytes before the shape, so an assignment whose allocation
    /// throws leaves the target as it was.
    block_matrix& operator=(const block_matrix& other) {
        if (this != &other) {
            bytes_type bytes(other.bytes_);
            bytes_ = std::move(bytes);
            rows_  = other.rows_;
            cols_  = other.cols_;
        }
        return *this;
    }

    size_type num_rows() const noexcept { return rows_; }
    size_type num_cols() const noexcept { return cols_; }
    size_type size() const noexcept { return rows_ * cols_; }
    size_type blocks_per_row() const noexcept { return cols_ / block_size; }

    /// The encoded bytes, row after row.
    const bytes_type& bytes() const noexcept { return bytes_; }

    /// A view over the bytes, where the host can read them.
    block_matrix_view<S> view() const
        requires host_accessible_v<Space>
    {
        const auto* p = reinterpret_cast<const std::byte*>(bytes_.size() == 0 ? nullptr : &bytes_[0]);
        return block_matrix_view<S>(rows_, cols_, std::span<const std::byte>(p, bytes_.size()));
    }

private:
    size_type  rows_, cols_;
    bytes_type bytes_;
};

} // namespace mtl::mat
