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
//     enough. Growing allocates the new block before freeing the old, so a
//     failed allocation (std::bad_alloc) leaves every slot as it was.
//   * New storage is zeroed once, when it is allocated. Storage that is reused
//     holds whatever the previous call left there: callers must write every
//     element they read, as the GEMM's packers do.
//   * Only for element types that need no construction or destruction
//     (gemm_workspace_type below); the GEMM keeps per-call vectors for others.
//   * Not reentrant: one GEMM per thread at a time. The GEMM calls no user code
//     while it holds the slots, because it uses them only for these types.
//   * The memory stays until the thread exits, or until release().
#include <cstddef>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#include <mtl/detail/exceptions.hpp>

namespace mtl::detail {

/// An element type the workspace can hold: storage from operator new needs no
/// constructor to hold one, and no destructor to free it.
template <typename T>
inline constexpr bool gemm_workspace_type =
    std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T>
    && std::is_trivially_copyable_v<T>;

class gemm_workspace {
public:
    gemm_workspace() = default;
    gemm_workspace(const gemm_workspace&) = delete;
    gemm_workspace& operator=(const gemm_workspace&) = delete;
    ~gemm_workspace() { release(); }

    /// This thread's workspace.
    static gemm_workspace& local() noexcept {
        thread_local gemm_workspace ws;
        return ws;
    }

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
            void* p = ::operator new(bytes, std::align_val_t(align));   // may throw: b unchanged
            std::memset(p, 0, bytes);
            free_block(b);
            b.p = p; b.size = bytes; b.align = align;
        }
        return static_cast<T*>(b.p);
    }

    /// Bytes this workspace holds, over all its slots.
    std::size_t bytes() const noexcept {
        std::size_t s = 0;
        for (const block& b : slots_) s += b.size;
        return s;
    }

    /// Frees every slot. The next get() allocates again.
    void release() noexcept {
        for (block& b : slots_) free_block(b);
        slots_.clear();
    }

private:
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
};

} // namespace mtl::detail
