#pragma once
// MTL5 -- Contiguous memory block (replaces MTL4 contiguous_memory_block)
// Unified stack/heap memory block using std::conditional_t and if constexpr
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <mtl/detail/aligned_allocator.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/tag/storage.hpp>

namespace mtl::detail {

/// Ownership mode for heap-allocated memory
enum class memory_category { own, external, view };

/// Contiguous memory block with compile-time stack/heap selection.
/// Stack path: StaticSize-element array with alignas.
/// Heap path:  new[]/delete[] with three ownership modes (own, external, view).
///
/// Assignment never re-points a non-owning (external or view) block (#829):
///   - from a block of the same size, the elements are copied (or moved) into
///     the caller's buffer, and the block stays non-owning;
///   - copy assignment from a block of another size throws std::domain_error;
///   - move assignment from a block of another size is noexcept, so it
///     aborts, in every build (#856; it was an assert, and under NDEBUG it
///     took over the source's storage).
/// An owning block stays owning: move assignment from a non-owning block
/// copies its elements instead of taking its pointer (#856).
/// realloc() to another size is an explicit resize, and it still detaches.
///
/// A fixed-size heap block (StaticSize > 0) always holds StaticSize elements:
/// the default constructor allocates them, and a moved-from block gets fresh
/// storage (move assignment swaps instead, so it does not allocate).
///
/// Space is the memory space the heap storage lives in (#223), by default
/// memory_space::host: over-aligned new and delete, as before. An owning block
/// allocates and frees through Space, so it needs an AllocatingMemorySpace; a
/// non-owning block (external or view) only records where the caller's memory
/// lives. Copying or moving elements, and element access, are host operations
/// and need a host-accessible space; they fail to compile otherwise. Stack
/// storage is host memory.
///
/// The heap storage is named by Space's handle (#1017): a Value* for every
/// space whose handle is a pointer, which keeps the layout and code of host
/// blocks unchanged, and an object with an offset for a space whose storage is
/// not addressed by a pointer (a Metal buffer, an OpenCL cl_mem). data()
/// returns the handle; element access goes through the space's host address
/// for it (detail::handle_traits).
template <typename Value, typename Storage, std::size_t StaticSize = 0,
          typename Space = memory_space::host>
class contiguous_memory_block {
    static_assert(MemorySpace<Space>, "contiguous_memory_block: Space must be a MemorySpace");
    static constexpr bool on_stack = std::is_same_v<Storage, tag::on_stack>;
    // Fully qualified: the class declares its own memory_space alias below, and a
    // name must not change meaning within a class ([basic.scope.class]).
    static_assert(!on_stack || std::is_same_v<Space, ::mtl::memory_space::host>,
                  "contiguous_memory_block: stack storage is host memory");
    static constexpr bool host_ok = Space::host_accessible;

    using traits = handle_traits<Space, Value>;
    using handle = typename traits::handle_type;
    using const_handle = typename traits::const_handle_type;

    // The allocator: a space without one cannot own storage.
    static handle space_allocate(std::size_t n) {
        static_assert(AllocatingMemorySpace<Space, Value>,
                      "contiguous_memory_block: an owning block needs a memory space with an "
                      "allocator; this one has none (a device memory kind allocates only where its "
                      "runtime provides that kind, #1017)");
        return Space::template allocate<Value>(n);
    }
    static void space_deallocate(handle p, std::size_t n) noexcept {
        if constexpr (AllocatingMemorySpace<Space, Value>) {
            // A space need not accept a null handle. An owning block holds one
            // exactly when it holds no elements, which is how a handle without
            // == is told apart.
            if constexpr (traits::is_pointer) {
                if (p != nullptr) Space::template deallocate<Value>(p, n);
            } else {
                if (n != 0) Space::template deallocate<Value>(p, n);
            }
        }
    }

    /// The host address of a handle's elements.
    static Value*       host_address(handle h)       requires host_ok { return traits::address(h); }
    // A separate overload only where const_handle differs from handle: for a
    // block of const Value both are const Value*.
    static const Value* host_address(const_handle h)
        requires (host_ok && traits::is_pointer && !std::is_same_v<handle, const_handle>) { return h; }

    // Stack storage: fixed-size array, over-aligned to the SIMD/cache-line
    // boundary so fixed-size operands also support aligned SIMD loads.
    struct stack_data {
        alignas(block_alignment<Value>) Value data_[StaticSize > 0 ? StaticSize : 1];
    };

    // Heap storage: pointer + size + ownership
    struct heap_data {
        handle          data_     = handle{};
        std::size_t     size_     = 0;
        memory_category category_ = memory_category::own;
    };

    std::conditional_t<on_stack, stack_data, heap_data> store_;

    // Heap helpers. Owned blocks are over-aligned (block_alignment<Value>, i.e.
    // >= 64B) so .data() is suitable for aligned SIMD loads/stores.
    void allocate(std::size_t n) {
        assert(!on_stack);
        if constexpr (!on_stack) {
            store_.data_ = n == 0 ? handle{} : space_allocate(n);   // value-initialized
            store_.size_ = n;
            store_.category_ = memory_category::own;
        }
    }

    /// Copy or move n elements from src to dst, which may overlap: two
    /// non-owning blocks can wrap overlapping parts of one buffer.
    static void transfer(handle src_h, std::size_t n, handle dst_h, bool move) {
        static_assert(host_ok, "contiguous_memory_block: copying elements is a host operation, and "
                               "this memory space is not host-accessible");
        if (n == 0) return;
        Value* src = host_address(src_h);
        Value* dst = host_address(dst_h);
        if (src == dst) return;
        if (std::less<const Value*>{}(dst, src)) {   // forward is safe
            if (move) std::move(src, src + n, dst);
            else      std::copy(src, src + n, dst);
        } else {                                     // backward is safe
            if (move) std::move_backward(src, src + n, dst + n);
            else      std::copy_backward(src, src + n, dst + n);
        }
    }

    /// transfer() for move assignment, which must compile in every space: an
    /// owning-to-owning move only exchanges pointers. Where a move would have
    /// to copy elements (into or out of a non-owning block) in a space the host
    /// cannot access, it aborts: move assignment is noexcept, and skipping the
    /// copy would leave the target with the wrong elements.
    static void move_elements(handle src, std::size_t n, handle dst, bool move) noexcept {
        if (n == 0 || traits::same(src, dst)) return;   // nothing to copy, in any space
        if constexpr (host_ok) {
            transfer(src, n, dst, move);
        } else {
            (void)src; (void)n; (void)dst; (void)move;
            contract_abort("contiguous_memory_block: move assignment would copy elements in a "
                           "memory space the host cannot access");
        }
    }

    void deallocate() {
        if constexpr (!on_stack) {
            if (store_.category_ == memory_category::own) {
                space_deallocate(store_.data_, store_.size_);
            }
            store_.data_ = handle{};
            store_.size_ = 0;
            store_.category_ = memory_category::own;
        }
    }

    /// Whether both blocks hold elements to copy between (heap only): neither
    /// is empty nor null.
    bool has_elements(const contiguous_memory_block& other) const noexcept {
        return store_.size_ != 0 && other.store_.size_ != 0
            && !traits::is_null(store_.data_) && !traits::is_null(other.store_.data_);
    }

public:
    using value_type   = Value;
    using size_type    = std::size_t;
    using memory_space = Space;
    /// How Space names the storage: Value* for host memory and for every space
    /// whose handle is a pointer (#1017).
    using handle_type       = handle;
    using const_handle_type = const_handle;

    static constexpr bool fixed_heap = !on_stack && StaticSize > 0;

    /// Whether assigning a block of other_size writes into this block's
    /// elements in place, rather than replacing its storage.
    bool assigns_in_place(std::size_t other_size) const noexcept {
        if constexpr (on_stack) return true;
        else return store_.category_ != memory_category::own && store_.size_ == other_size;
    }

    // -- Default constructor ----------------------------------------------
    contiguous_memory_block() {
        if constexpr (on_stack) {
            std::fill_n(store_.data_, StaticSize, Value{});
        } else if constexpr (fixed_heap) {
            allocate(StaticSize);
        }
        // dynamic heap: members zero-initialized via heap_data defaults
    }

    // -- Size constructor (heap only) ------------------------------------
    explicit contiguous_memory_block(std::size_t n) {
        if constexpr (on_stack) {
            assert(n == StaticSize && "Stack block size must match StaticSize");
            std::fill_n(store_.data_, StaticSize, Value{});
        } else {
            allocate(n);
        }
    }

    // -- External / view constructor (heap only) -------------------------
    contiguous_memory_block(handle ptr, std::size_t n, bool is_view) {
        static_assert(!on_stack, "External/view construction requires heap storage");
        if constexpr (!on_stack) {
            store_.data_ = ptr;
            store_.size_ = n;
            store_.category_ = is_view ? memory_category::view : memory_category::external;
        }
    }

    // -- Copy constructor ------------------------------------------------
    contiguous_memory_block(const contiguous_memory_block& other) {
        static_assert(host_ok, "contiguous_memory_block: copying elements is a host operation, and "
                               "this memory space is not host-accessible");
        if constexpr (on_stack) {
            std::copy_n(other.store_.data_, StaticSize, store_.data_);
        } else {
            allocate(other.store_.size_);
            if (store_.size_ != 0 && !traits::is_null(other.store_.data_)) {
                std::copy_n(host_address(other.store_.data_), store_.size_, host_address(store_.data_));
            }
        }
    }

    // -- Move constructor ------------------------------------------------
    // A fixed-size heap block gives the source fresh storage, which allocates.
    contiguous_memory_block(contiguous_memory_block&& other) noexcept(!fixed_heap) {
        if constexpr (on_stack) {
            std::copy_n(other.store_.data_, StaticSize, store_.data_);
        } else {
            // Allocate the source's replacement first: if it throws, nothing
            // has moved and nothing leaks.
            handle fresh{};
            if constexpr (fixed_heap) fresh = space_allocate(StaticSize);
            store_.data_     = other.store_.data_;
            store_.size_     = other.store_.size_;
            store_.category_ = other.store_.category_;
            other.store_.data_     = fresh;
            other.store_.size_     = fixed_heap ? StaticSize : 0;
            other.store_.category_ = memory_category::own;
        }
    }

    // -- Copy assignment -------------------------------------------------
    contiguous_memory_block& operator=(const contiguous_memory_block& other) {
        if (this == &other) return *this;
        if constexpr (on_stack) {
            std::copy_n(other.store_.data_, StaticSize, store_.data_);
        } else {
            if (store_.category_ != memory_category::own) {
                // Write through to the caller's buffer; never re-point it (#829).
                if (store_.size_ != other.store_.size_)
                    throw_or_abort(std::domain_error(
                        "contiguous_memory_block: cannot assign a block of another size to a non-owning block"));
            } else if (store_.size_ != other.store_.size_) {
                // Allocate first, so a failed allocation leaves *this unchanged.
                // Only a space with an allocator can resize (review of #1003):
                // the allocation is compiled only there, so same-size copy
                // assignment still works in a shared space whose runtime does not allocate.
                if constexpr (AllocatingMemorySpace<Space, Value>) {
                    // Copy into the new storage before the swap: other may view the
                    // old storage (v = w where w views v), which must live until the
                    // copy is done (issue 1105). A copy that throws leaves *this as it was.
                    contiguous_memory_block fresh(other.store_.size_);
                    if (fresh.has_elements(other))
                        transfer(other.store_.data_, fresh.store_.size_, fresh.store_.data_, /*move=*/false);
                    swap(fresh);
                    return *this;
                } else {
                    throw_or_abort(std::domain_error(
                        "contiguous_memory_block: cannot resize a block in a memory space without "
                        "an allocator"));
                }
            }
            if (has_elements(other)) {
                transfer(other.store_.data_, store_.size_, store_.data_, /*move=*/false);
            }
        }
        return *this;
    }

    // -- Move assignment -------------------------------------------------
    contiguous_memory_block& operator=(contiguous_memory_block&& other) noexcept {
        if (this == &other) return *this;
        if constexpr (on_stack) {
            std::copy_n(other.store_.data_, StaticSize, store_.data_);
        } else {
            if (store_.category_ != memory_category::own) {
                // Write through to the caller's buffer (#829). The source keeps
                // its storage and its (moved-from) elements. Another size cannot
                // be written through and this cannot throw, so it aborts, in
                // every build (#856): it was an assert, and under NDEBUG it
                // re-pointed the block at the source's storage.
                if (store_.size_ != other.store_.size_)
                    contract_abort("contiguous_memory_block: move-assigning a block of another "
                                   "size to a non-owning block");
                if (has_elements(other))
                    move_elements(other.store_.data_, store_.size_, store_.data_, /*move=*/true);
                return *this;
            }
            if (other.store_.category_ != memory_category::own) {
                // An owning block stays owning (#856): a non-owning source's
                // elements are copied, not its pointer taken, and the caller's
                // buffer is left as it was. Taking it made own = std::move(view)
                // a view. In a noexcept function, a failed allocation terminates.
                // That copy is a host operation; in a space the host cannot
                // access it aborts, and the branch is not compiled there.
                if constexpr (!host_ok) {
                    // Moves that copy nothing, handled as the host path ends up:
                    // an empty source leaves this an empty owner, and a view of
                    // this block's own buffer changes nothing.
                    if (other.store_.size_ == 0) {
                        deallocate();   // stays owning
                        return *this;
                    }
                    if (traits::same(other.store_.data_, store_.data_) && other.store_.size_ == store_.size_)
                        return *this;
                    contract_abort("contiguous_memory_block: move-assigning a non-owning block to an "
                                   "owning one copies elements, which needs host access");
                } else {
                    if (store_.size_ != other.store_.size_) {
                        // Another size needs fresh storage. A host-accessible space
                        // without an allocator (a kind its runtime does not allocate) cannot give it,
                        // so the allocation is compiled only where it can, and the
                        // rest of move assignment (same size, views) still compiles.
                        if constexpr (AllocatingMemorySpace<Space, Value>) {
                            contiguous_memory_block fresh(other.store_.size_);
                            swap(fresh);   // fresh now holds the old storage, which the
                                           // source may view: it lives until the copy is done
                            if (has_elements(other))
                                move_elements(other.store_.data_, store_.size_, store_.data_, /*move=*/false);
                            return *this;
                        } else {
                            contract_abort("contiguous_memory_block: move-assigning a block of another "
                                           "size to an owning block needs an allocator, and this "
                                           "memory space has none");
                        }
                    }
                    if (has_elements(other))
                        move_elements(other.store_.data_, store_.size_, store_.data_, /*move=*/false);
                    return *this;
                }
            }
            if constexpr (fixed_heap) {
                // Both hold StaticSize elements: swap, so neither is left empty.
                swap(other);
                return *this;
            }
            deallocate();
            store_.data_     = other.store_.data_;
            store_.size_     = other.store_.size_;
            store_.category_ = other.store_.category_;
            other.store_.data_     = handle{};
            other.store_.size_     = 0;
            other.store_.category_ = memory_category::own;
        }
        return *this;
    }

    // -- Destructor ------------------------------------------------------
    ~contiguous_memory_block() {
        if constexpr (!on_stack) {
            deallocate();
        }
    }

    // -- Access ----------------------------------------------------------

    /// The handle of the storage: a pointer in every space whose handle is one.
    handle_type       data()       { if constexpr (on_stack) return store_.data_; else return store_.data_; }
    const_handle_type data() const { if constexpr (on_stack) return store_.data_; else return store_.data_; }

    /// The host address of the elements, in a host-accessible space.
    /// An empty block's is nullptr: a handle that names no storage never
    /// reaches the space's address(), which need not accept one (review of
    /// issue 1017).
    Value*       host_data()       requires host_ok {
        if constexpr (!on_stack && !traits::is_pointer) { if (store_.size_ == 0) return nullptr; }
        return host_address(data());
    }
    const Value* host_data() const requires host_ok {
        if constexpr (!on_stack && !traits::is_pointer) { if (store_.size_ == 0) return nullptr; }
        return host_address(data());
    }

    Value&       operator[](std::size_t i)       requires host_ok { return host_data()[i]; }
    const Value& operator[](std::size_t i) const requires host_ok { return host_data()[i]; }

    std::size_t size() const {
        if constexpr (on_stack) return StaticSize;
        else return store_.size_;
    }

    bool empty() const { return size() == 0; }

    Value*       begin()       requires host_ok { return host_data(); }
    const Value* begin() const requires host_ok { return host_data(); }
    Value*       end()         requires host_ok { return host_data() + size(); }
    const Value* end()   const requires host_ok { return host_data() + size(); }

    // -- Ownership query (heap only) ------------------------------------
    memory_category category() const {
        if constexpr (on_stack) return memory_category::own;
        else return store_.category_;
    }

    // -- Reallocation (heap only) ---------------------------------------
    void realloc(std::size_t n) {
        if constexpr (on_stack) {
            assert(n == StaticSize && "Cannot realloc stack block to different size");
        } else {
            if (n == store_.size_) return;
            // A space without an allocator cannot resize; say so before
            // releasing anything (review of #1003).
            if constexpr (AllocatingMemorySpace<Space, Value>) {
                // Allocate first: if it throws, the block keeps its storage
                // and size, which the container's dimensions still describe
                // (review of #1014).
                handle fresh = n == 0 ? handle{} : space_allocate(n);
                deallocate();
                store_.data_     = fresh;
                store_.size_     = n;
                store_.category_ = memory_category::own;
            } else {
                throw_or_abort(std::domain_error(
                    "contiguous_memory_block: cannot resize a block in a memory space without "
                    "an allocator"));
            }
        }
    }

    // -- Swap -----------------------------------------------------------
    void swap(contiguous_memory_block& other) noexcept {
        if constexpr (on_stack) {
            for (std::size_t i = 0; i < StaticSize; ++i) {
                using std::swap;
                swap(store_.data_[i], other.store_.data_[i]);
            }
        } else {
            using std::swap;
            swap(store_.data_,     other.store_.data_);
            swap(store_.size_,     other.store_.size_);
            swap(store_.category_, other.store_.category_);
        }
    }
};

} // namespace mtl::detail
