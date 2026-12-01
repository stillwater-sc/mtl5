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

    // The allocator: a space without one cannot own storage.
    static Value* space_allocate(std::size_t n) {
        static_assert(AllocatingMemorySpace<Space, Value>,
                      "contiguous_memory_block: an owning block needs a memory space with an "
                      "allocator; this one has none (a device memory kind allocates only where its "
                      "runtime provides that kind, #1017)");
        return Space::template allocate<Value>(n);
    }
    static void space_deallocate(Value* p, std::size_t n) noexcept {
        if constexpr (AllocatingMemorySpace<Space, Value>) {
            if (p != nullptr) Space::template deallocate<Value>(p, n);   // a space need not accept nullptr
        }
    }

    // Stack storage: fixed-size array, over-aligned to the SIMD/cache-line
    // boundary so fixed-size operands also support aligned SIMD loads.
    struct stack_data {
        alignas(block_alignment<Value>) Value data_[StaticSize > 0 ? StaticSize : 1];
    };

    // Heap storage: pointer + size + ownership
    struct heap_data {
        Value*          data_     = nullptr;
        std::size_t     size_     = 0;
        memory_category category_ = memory_category::own;
    };

    std::conditional_t<on_stack, stack_data, heap_data> store_;

    // Heap helpers. Owned blocks are over-aligned (block_alignment<Value>, i.e.
    // >= 64B) so .data() is suitable for aligned SIMD loads/stores.
    void allocate(std::size_t n) {
        assert(!on_stack);
        if constexpr (!on_stack) {
            store_.data_ = n == 0 ? nullptr : space_allocate(n);   // value-initialized
            store_.size_ = n;
            store_.category_ = memory_category::own;
        }
    }

    /// Copy or move n elements from src to dst, which may overlap: two
    /// non-owning blocks can wrap overlapping parts of one buffer.
    static void transfer(Value* src, std::size_t n, Value* dst, bool move) {
        static_assert(host_ok, "contiguous_memory_block: copying elements is a host operation, and "
                               "this memory space is not host-accessible");
        if (src == dst || n == 0) return;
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
    static void move_elements(Value* src, std::size_t n, Value* dst, bool move) noexcept {
        if (src == dst || n == 0) return;   // nothing to copy, in any space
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
            store_.data_ = nullptr;
            store_.size_ = 0;
            store_.category_ = memory_category::own;
        }
    }

public:
    using value_type   = Value;
    using size_type    = std::size_t;
    using memory_space = Space;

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
    contiguous_memory_block(Value* ptr, std::size_t n, bool is_view) {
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
            if (other.store_.data_ && store_.data_) {
                std::copy_n(other.store_.data_, store_.size_, store_.data_);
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
            Value* fresh = nullptr;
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
                    contiguous_memory_block fresh(other.store_.size_);
                    swap(fresh);
                } else {
                    throw_or_abort(std::domain_error(
                        "contiguous_memory_block: cannot resize a block in a memory space without "
                        "an allocator"));
                }
            }
            if (other.store_.data_ && store_.data_) {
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
                if (other.store_.data_ && store_.data_)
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
                    if (other.store_.data_ == store_.data_ && other.store_.size_ == store_.size_)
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
                            if (other.store_.data_ && store_.data_)
                                move_elements(other.store_.data_, store_.size_, store_.data_, /*move=*/false);
                            return *this;
                        } else {
                            contract_abort("contiguous_memory_block: move-assigning a block of another "
                                           "size to an owning block needs an allocator, and this "
                                           "memory space has none");
                        }
                    }
                    if (other.store_.data_ && store_.data_)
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
            other.store_.data_     = nullptr;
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

    Value*       data()       { if constexpr (on_stack) return store_.data_; else return store_.data_; }
    const Value* data() const { if constexpr (on_stack) return store_.data_; else return store_.data_; }

    Value&       operator[](std::size_t i)       requires host_ok { return data()[i]; }
    const Value& operator[](std::size_t i) const requires host_ok { return data()[i]; }

    std::size_t size() const {
        if constexpr (on_stack) return StaticSize;
        else return store_.size_;
    }

    bool empty() const { return size() == 0; }

    Value*       begin()       requires host_ok { return data(); }
    const Value* begin() const requires host_ok { return data(); }
    Value*       end()         requires host_ok { return data() + size(); }
    const Value* end()   const requires host_ok { return data() + size(); }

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
                Value* fresh = n == 0 ? nullptr : space_allocate(n);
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
