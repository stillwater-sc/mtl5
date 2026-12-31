#pragma once
// MTL5 -- per-thread scratch for the blocked GEMM's packed panels (issue 1210).
//
// gemm_blocked used to allocate its packed-A and packed-B buffers on every
// call, as value-initialized vectors: the calling thread zeroed them before the
// threads started, about 3 MB at 1024 x 1024 on 8 threads. Packing writes every
// element the micro-kernel reads, padding included, so the zeros were never
// used, and a new process paid for fresh pages on its first calls. A thread
// that multiplies now keeps its buffers for the next call.
//
// The contract:
//   * A workspace belongs to one thread: gemm_workspace::local() is that
//     thread's. The blocked GEMM takes its slots from the CALLING thread's
//     workspace, before its parallel region, and hands the pointers to the
//     pool's workers; a worker never touches its own workspace for that call.
//   * A slot only grows. get() returns storage of at least the bytes asked for,
//     at the alignment asked for, and keeps what it already has when that is
//     enough. A slot that must grow keeps the larger of its old and the new
//     size, and the stronger of the two alignments. Growing allocates the new
//     block before freeing the old, so a failed allocation (std::bad_alloc)
//     leaves every slot as it was.
//   * get() starts the lifetimes of the n elements it returns, every call, so a
//     slot reused for another element type (double, then float) holds objects
//     of the type asked for. For these types that compiles to nothing.
//   * New storage is zeroed once, when it is allocated. Storage that is reused
//     holds whatever the previous call left there: callers must write every
//     element they read, as the GEMM's packers do.
//   * Only for built-in arithmetic types (gemm_workspace_type below), and the
//     GEMM uses it only when its A, B and C element types all are; it keeps
//     per-call vectors for the others.
//   * Not reentrant: one GEMM per thread at a time. That holds because, with
//     only built-in types, the GEMM runs no user code (an operator of a number
//     type, say) while it holds the slots, so nothing can start another GEMM
//     on the same thread before it is done.
//   * The memory stays until the thread exits, or until release().
//   * After a thread's workspace is destroyed (at thread exit; for the main
//     thread, before static objects are destroyed), local_if_alive() returns
//     nullptr, and a GEMM that still runs on that thread, from a static or
//     thread_local destructor, uses per-call vectors as it did before.
#include <cstddef>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#include <mtl/detail/exceptions.hpp>

namespace mtl::detail {

/// An element type the workspace holds: a built-in arithmetic type. It needs no
/// constructor or destructor, and its operators run no user code, which is what
/// keeps a GEMM from re-entering the workspace it holds (see the contract).
template <typename T>
inline constexpr bool gemm_workspace_type = std::is_arithmetic_v<T>;

class gemm_workspace {
public:
    gemm_workspace() = default;
    gemm_workspace(const gemm_workspace&) = delete;
    gemm_workspace& operator=(const gemm_workspace&) = delete;
    ~gemm_workspace() {
        release();
        if (dead_ != nullptr) *dead_ = true;
    }

    /// This thread's workspace, or nullptr once it has been destroyed. The flag
    /// is a trivially destructible thread_local, so it is still there to read
    /// when the workspace is not.
    static gemm_workspace* local_if_alive() noexcept {
        thread_local bool dead = false;
        if (dead) return nullptr;
        thread_local gemm_workspace ws(&dead);
        return &ws;
    }

    /// This thread's workspace. Not after it has been destroyed: see
    /// local_if_alive().
    static gemm_workspace& local() noexcept { return *local_if_alive(); }

    /// Slot `slot`'s storage for `n` elements of T, aligned to at least
    /// `align` bytes and to alignof(T). Grows the slot when it is too small or
    /// too weakly aligned; never shrinks it. n == 0 returns nullptr.
    template <typename T>
        requires gemm_workspace_type<T>
    T* get(std::size_t slot, std::size_t n, std::size_t align = 64) {
        if (n == 0) return nullptr;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw_bad_array_new_length();   // n * sizeof(T) would wrap
        if (align < alignof(T)) align = alignof(T);
        if (slots_.size() <= slot) slots_.resize(slot + 1);
        block& b = slots_[slot];
        const std::size_t bytes = n * sizeof(T);
        if (b.size < bytes || b.align < align) {
            const std::size_t size = bytes > b.size ? bytes : b.size;   // never shrink
            const std::size_t al = align > b.align ? align : b.align;   // nor weaken
            void* p = ::operator new(size, std::align_val_t(al));       // may throw: b unchanged
            std::memset(p, 0, size);
            free_block(b);
            b.p = p; b.size = size; b.align = al;
            ++allocations_;
        }
        // Start an array of n T in the storage, whatever type was there before,
        // so indexing the result is defined. The non-allocating array new adds
        // no overhead, and default-initializing an arithmetic type does nothing.
        return ::new (b.p) T[n];
    }

    /// Bytes this workspace holds, over all its slots.
    std::size_t bytes() const noexcept {
        std::size_t s = 0;
        for (const block& b : slots_) s += b.size;
        return s;
    }

    /// Slots that hold storage.
    std::size_t slots_in_use() const noexcept {
        std::size_t s = 0;
        for (const block& b : slots_) s += (b.p != nullptr) ? 1 : 0;
        return s;
    }

    /// Blocks get() has allocated since this workspace was made; release()
    /// does not reset it.
    std::size_t allocations() const noexcept { return allocations_; }

    /// Frees every slot. The next get() allocates again.
    void release() noexcept {
        for (block& b : slots_) free_block(b);
        slots_.clear();
    }

private:
    explicit gemm_workspace(bool* dead) noexcept : dead_(dead) {}

    struct block {
        void* p = nullptr;
        std::size_t size = 0;
        std::size_t align = 0;
    };
    static void free_block(block& b) noexcept {
        if (b.p != nullptr) ::operator delete(b.p, std::align_val_t(b.align));
        b = block{};
    }
    std::vector<block> slots_;
    std::size_t allocations_ = 0;
    bool* dead_ = nullptr;   // set when this thread's workspace is destroyed
};

} // namespace mtl::detail
