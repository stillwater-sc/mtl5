// MTL5 -- the Vulkan runtime's compiled layer (#1022)
//
// MTL5 is header-only, but a Vulkan backend needs a device, a queue, compute
// pipelines and SPIR-V shaders, which belong in one translation unit. This file
// is built into the MTL5::vulkan library (-DMTL5_WITH_VULKAN=ON) and defines
// the C functions that include/mtl/interface/vulkan_runtime.hpp declares. The
// shaders (src/vulkan/*.comp) are compiled to SPIR-V by glslc when MTL5::vulkan
// is built, and embedded through the generated mtl5_vulkan_spirv.h.
//
// A buffer crosses the boundary as an opaque pointer to an allocation below: a
// VkBuffer, its VkDeviceMemory, and the host address of that memory when it is
// mapped. Shared memory is always mapped. Device memory is mapped too when the
// device's memory is host-visible and coherent (an integrated GPU's usually
// is), but only for this layer's copies: the host side of MTL5 never sees that
// address.
//
// Every function is synchronous: it submits its command buffer and waits for
// its fence, which is what copy and the operations promise in phase 1 of the
// design (docs/design/accelerator-backend-architecture.md). Inside, the
// factorizations record many dispatches into a few submissions (a recorder)
// and let the GPU run some while the host works, but they too return only
// when the GPU is done. One mutex
// serializes the queue, the command buffer and the descriptor pool, which
// Vulkan requires to be externally synchronized. Each function returns 0 on
// success and a nonzero code on failure; mtl5_vulkan_last_error() describes the
// last failure on the calling thread.
//
// Device selection: MTL5_VULKAN_DEVICE, when set, is the index of the physical
// device to use (in vkEnumeratePhysicalDevices order). Otherwise the first
// discrete GPU, else the first integrated GPU, else the first other GPU, else
// the first device of any type, which includes a CPU implementation such as
// Mesa's lavapipe.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mtl5_vulkan_spirv.h"

/// A matrix for mtl5_vulkan_sgemm_many (#1119), as the product uses it:
/// element (i, j) at the byte offset plus 4 * (i * rs + j * cs) in a buffer.
/// The same as in vulkan_runtime.hpp, which this file does not include.
struct mtl5_vulkan_block {
    const void* object;
    std::size_t offset, rs, cs;
};

namespace {

thread_local std::string last_error;
thread_local int         last_code = 0;

/// The codes the functions return (and mtl5_vulkan_last_error_code reports).
/// Only out_of_memory means the memory ran out; the C++ side maps it to
/// std::bad_alloc and every other code to std::runtime_error.
enum code : int {
    not_available   = 1,   // no context, or the backend was disabled
    out_of_memory   = 2,   // host or device memory, or the allocation count
    vulkan_error    = 3,   // a Vulkan call failed for another reason
    unsupported     = 6,   // a size or limit the backend cannot handle
};

/// Fault injection, for tests of the failure paths (mtl5_vulkan_inject_fault):
/// the next call at the armed site fails as described there, once; with
/// mtl5_vulkan_inject_fault_after, the call after `fault_skips` more.
enum fault : int {
    no_fault = 0, fault_allocate_memory = 1, fault_reset_fences = 2, fault_unbindable = 3, fault_batch_submit = 4,
    fault_device_lost = 5
};
std::atomic<int> armed_fault{no_fault};
std::atomic<int> fault_skips{0};
bool take_fault(fault f) {
    if (armed_fault.load() != f) return false;
    if (fault_skips.load() > 0) {
        fault_skips.fetch_sub(1);
        return false;
    }
    int expected = f;
    return armed_fault.compare_exchange_strong(expected, no_fault);
}

/// Whether device memory that is host-visible is mapped for this layer's
/// copies. mtl5_vulkan_set_device_mapping turns it off, so that tests on an
/// integrated GPU (or lavapipe), whose memory is all host-visible, also run
/// the staging and transfer-command paths a discrete GPU takes.
std::atomic<bool> map_device_memory{true};

/// The rows and columns of C that one workgroup of sgemm.comp or
/// sgemm_staged.comp computes.
constexpr std::size_t gemm_tile_rows = 64;
constexpr std::size_t gemm_tile_cols = 128;

/// The longest inner index that sgemv.comp's and sgemmfew.comp's TRANSPOSED
/// variants run (review of #1160). Each of their invocations sums half of
/// it for one row, so with few rows a long one runs as one long dispatch:
/// 2 rows and k = 2^20 took 191 ms on the Adreno 623, and 2^24, which fits
/// one binding, would pass the second after which its driver loses the
/// device (see dispatch_budget_flops). Past it, the default variants run,
/// whose 64 invocations share a row: 15 ms for that product.
constexpr std::size_t transposed_max_inner = std::size_t{1} << 19;

/// The floating-point operations one sgemm submission aims to carry, counted
/// over whole 64 x 128 tiles (see mtl5_vulkan_sgemm); a submission is never
/// smaller than one row of tiles and one step of k, which may exceed it. A
/// GPU driver resets a job that runs too long: the Adreno 623 under the msm
/// driver loses the device when one dispatch runs for about a second. A large
/// product is therefore split into blocks of rows, and a long inner index
/// into parts, each its own submission. 4 GFLOP is about 70 ms on that GPU
/// when the tiles fill it, and 0.15 to 0.25 s for a single tile.
/// mtl5_vulkan_set_dispatch_budget changes it, for tests.
std::atomic<double> dispatch_budget_flops{4.0e9};
/// The sgemm submissions completed so far, for tests of the row blocks, and
/// those of them that ran sgemm_staged.comp, for tests of the shader choice.
/// Inside a factorization they are dispatches, which its recorder batches.
std::atomic<std::size_t> sgemm_submissions{0};
std::atomic<std::size_t> sgemm_staged_submissions{0};
/// A product whose C is fewer 64 x 128 tiles than split_k_workgroups has its
/// inner index split into slices that run at the same time (#1222): sgemm.comp
/// built with SPLIT, then sgemm_sum.comp to add the slices. The slices make
/// tiles x slices about split_k_workgroups workgroups, each slice at least
/// split_k_min_steps steps of the inner index, so that it outweighs the sum.
/// On the Adreno 623, 128 x 1024 x 128 (two tiles) ran fastest in 2 slices:
/// 0.67 to 1.0 ms a call against 1.25 to 1.4 ms whole, with the fence poll
/// (fence_poll_us); 4, 8 and 16 slices were no faster. 0 turns the split off. mtl5_vulkan_set_split_k and
/// mtl5_vulkan_set_split_min_steps change them, for tests and measurements.
std::atomic<std::size_t> split_k_workgroups{4};
std::atomic<std::size_t> split_k_min_steps{64};
/// The products that ran split so far (#1222), for tests of the choice.
std::atomic<std::size_t> sgemm_split_runs{0};
/// The slices of the last product that ran split, for tests.
std::atomic<std::size_t> sgemm_split_last_slices{0};
/// How long a synchronous wait polls its fence before it blocks in
/// vkWaitForFences, in microseconds (#1222). On the Adreno 623 the blocking
/// wait returns about 0.8 ms after a short submission completes, longer than
/// a small product's GPU time, and the GPU stays at its lowest clock while the
/// host sleeps; polling returns within microseconds. The poll keeps one core
/// busy for up to this long per wait, then the wait blocks as before. 0 turns
/// it off. mtl5_vulkan_set_fence_poll changes it.
std::atomic<std::size_t> fence_poll_us{2000};
/// The sgemv submissions completed so far, a one-column (or one-row) gemm's
/// among them (#1139), for tests of the shader choice.
std::atomic<std::size_t> sgemv_submissions{0};
/// The sgemmfew.comp dispatches completed so far (#1160), one per group of
/// up to eight columns and block of rows (#1197), for tests of the shader
/// choice.
std::atomic<std::size_t> sgemmfew_submissions{0};
/// The dispatches of sgemv.comp's and sgemmfew.comp's TRANSPOSED variants
/// so far, for tests of the variant choice (review of #1160).
std::atomic<std::size_t> transposed_submissions{0};
/// The sblockgemv.comp dispatches so far, a one-column block gemm's among
/// them (#1162), for tests of the shader choice.
std::atomic<std::size_t> sblockgemv_submissions{0};
/// A row longer than row_block elements is cut into blocks of row_block,
/// each its own workgroup, in the row norms, the row softmax and the row
/// reductions (#1170; see srownorm_split.comp): one workgroup a row takes
/// about 30 ns an element on the Adreno 623, so a row of 2^25 nears the
/// second after which its driver loses the device. 64 * 1024, srownorm.comp's
/// block, so that shorter rows keep their one-workgroup shaders and their
/// results. mtl5_vulkan_set_row_block sets it, for tests.
std::atomic<std::size_t> row_block{64 * 1024};
/// The row operations that ran split so far (#1170), for tests of the choice.
std::atomic<std::size_t> row_split_runs{0};
/// The widest product (the fewer of its rows and columns) that
/// mtl5_vulkan_sgemm runs through sgemmfew.comp rather than the gemm shaders
/// (#1160): one dispatch of up to eight columns. On the Adreno 623 at 2048
/// it took 3.4-7.2 ms for 2 to 8 columns against the gemm's 14-15 (7.6 for a
/// few rows); at 12 to 16 columns the two were about even, and at 768 the
/// gemm won by rows. mtl5_vulkan_set_few_columns changes it, for tests and
/// measurements.
std::atomic<std::size_t> few_columns_bound{8};
/// The shortest inner index for which sgemmfew.comp's default variant, by
/// rows, runs a product (#1197); below it the gemm shaders run. A workgroup of
/// that variant computes 4 rows of C whatever k is, so with a short k its time
/// is the workgroup's own: about 1.45 us each on the Adreno 623 from k = 4 to
/// 64. The tall product of the #1104 test, 4,194,305 x 4 times 4 x 4, was one
/// dispatch of about 1.5 s, past the second after which the driver loses the
/// device, where the gemm took 2 submissions of 53 ms. With a 64 MiB A and 2
/// to 8 columns, sgemmfew took 97-101 ms at k = 64 against the gemm's 50, 50-53
/// at 128 against 49-52, and 28-33 at 256 against 50-54. From 128 on, the
/// longest dispatch one binding allows (an A of 128 MiB) took 107 ms. The
/// TRANSPOSED variant computes 64 rows a workgroup and is not limited: 14-31
/// ms at k = 4 to 1024 for that A, where the gemm took 55-115.
/// mtl5_vulkan_set_few_min_inner changes it, for tests and measurements.
std::atomic<std::size_t> few_min_inner{128};
/// Every submission to the queue so far, for tests of the factorizations'
/// batching.
std::atomic<std::size_t> queue_submissions{0};
// Submissions made outside any stream (#1136), for tests: each call's own,
// and those of a recorder that is not a stream's.
std::atomic<std::size_t> off_stream_submissions{0};

int fail(int code, const std::string& what) {
    last_error = what;
    last_code  = code;
    return code;
}

/// out_of_memory for Vulkan's two out-of-memory results, else vulkan_error.
int code_of(VkResult r) {
    return r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? out_of_memory : vulkan_error;
}

int fail_vk(VkResult r, const char* what) {
    return fail(code_of(r), std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
}

/// One allocation: what a buffer handle's object points to.
struct allocation {
    VkBuffer       buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void*          mapped = nullptr;   // host address of the memory, when mapped
    VkDeviceSize   size   = 0;         // bytes
    bool           shared = false;     // memory_space::shared: the host may address it
};

allocation* alloc_of(const void* b) { return static_cast<allocation*>(const_cast<void*>(b)); }

/// The push constants of sgemm.comp (and sgemm_staged.comp) and sgemv.comp,
/// in their declaration order.
struct gemm_shape {
    std::uint32_t m, n, k;
    std::uint32_t a_off, a_rs, a_cs;
    std::uint32_t b_off, b_rs, b_cs;
    std::uint32_t c_off, c_rs, c_cs;
};
/// The push constants of sgemm.comp built with SPLIT (#1222): a gemm_shape,
/// then the steps of the inner index a slice runs and the elements between
/// the slices' partial products.
struct gemm_split_shape {
    gemm_shape    g;
    std::uint32_t k_part, c_slice;
};
/// The push constants of sgemm_sum.comp (#1222).
struct gemm_sum_shape {
    std::uint32_t m, n, parts, slice;
    std::uint32_t s_off;
    std::uint32_t c_off, c_rs, c_cs;
};
struct gemv_shape {
    std::uint32_t m, n;
    std::uint32_t a_off, a_rs, a_cs;
    std::uint32_t x_off, y_off;
};
/// The push constants of sblockgemv.comp (#1124).
struct blockgemv_shape {
    std::uint32_t scheme;
    std::uint32_t rows, cols, row_bytes;
    std::uint32_t w_off, x_off, y_off;
};
/// The push constants of skvappend.comp (#1137).
struct kvappend_shape {
    std::uint32_t m, c;
    std::uint32_t k_off, k_rs, k_cs;
    std::uint32_t v_off, v_rs, v_cs;
    std::uint32_t kc_off, kc_odd, vc_off, vc_odd;
    std::uint32_t pos0;
};
/// The push constants of sattention.comp (#1137).
struct attention_shape {
    std::uint32_t m, n_heads, n_kv, hd, pos0;
    std::uint32_t q_off, q_rs, q_cs;
    std::uint32_t o_off, o_rs, o_cs;
    std::uint32_t kc_off, kc_odd, vc_off, vc_odd;
    std::uint32_t b0, b1;
    float         scale;
};
/// The push constants of sattention.comp built with SELF (#1148).
struct self_attention_shape {
    std::uint32_t m, n_heads, n_kv, hd, n;
    std::uint32_t q_off, q_rs, q_cs;
    std::uint32_t o_off, o_rs, o_cs;
    std::uint32_t k_off, k_rs, k_cs, v_off, v_rs, v_cs;
    std::uint32_t b0, b1;
    float         scale;
};
/// The push constants of spixelshuffle.comp (#1148).
struct pixelshuffle_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t grid_w, s, y_col_major;
};
/// The push constants of saddrows.comp (#1148).
struct addrows_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t t_off, t_rs, t_cs;
    std::uint32_t y_off, y_rs, y_cs, y_col_major;
};
/// The push constants of sblockgather.comp built with ADD_ROWS (#1148).
struct blockaddrows_shape {
    std::uint32_t scheme;
    std::uint32_t count, cols, row_bytes, w_off;
    std::uint32_t x_off;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t x_rs, x_cs;
};
/// The push constants of srope.comp (#1137).
struct rope_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t f_off, has_f;
    std::uint32_t head_dim, pos0, neox;
    float         theta_scale, freq_scale, ext_factor, attn_factor, corr_low, corr_high;
};
/// The push constants of sblockgather.comp (#1137).
struct blockgather_shape {
    std::uint32_t scheme;
    std::uint32_t count, cols, row_bytes, w_off;
    std::uint32_t t_off;
    std::uint32_t y_off, y_rs, y_cs;
};
/// The push constants of sblockgemm.comp (#1124).
struct blockgemm_shape {
    std::uint32_t scheme;
    std::uint32_t m, n, kp, row_bytes, w_off;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t row0, k0, accumulate;
};
/// The push constants of srowreduce.comp (#1123).
struct rowreduce_shape {
    std::uint32_t m, n;
    std::uint32_t a_off, a_rs, a_cs;
    std::uint32_t r_off;
    std::uint32_t op;
};
/// The push constants of srowsoftmax.comp (#1120).
struct rowsoftmax_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t masked, offset;
};
/// The push constants of sepilogue.comp (#1122).
struct epilogue_shape {
    std::uint32_t m, n;
    std::uint32_t c_off, c_rs, c_cs;
    std::uint32_t r_off, r_rs, r_cs;
    std::uint32_t b_off;
    std::uint32_t c_col_major, act, has_b, has_r;
    std::uint32_t has_t, t_pos0, t_len;   // the attention temperature (#1137)
    float         t_scale;
};
/// The push constants of srownorm.comp (#1121).
struct rownorm_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t g_off, b_off;
    std::uint32_t op;
    float         eps;
};
/// The push constants of srownorm_split.comp, srowsoftmax_split.comp and
/// srowreduce_split.comp (#1170): a row cut into `blocks` blocks of `block`
/// elements, and the pass to run.
struct rownorm_split_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t v_off;   // gamma, or beta in the last stage
    std::uint32_t op;
    float         eps;
    std::uint32_t s_off, block, blocks, stage, round;
};
struct rowsoftmax_split_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    std::uint32_t masked, offset;
    std::uint32_t s_off, block, blocks, stage;
};
struct rowreduce_split_shape {
    std::uint32_t m, n;
    std::uint32_t a_off, a_rs, a_cs;
    std::uint32_t r_off, op;
    std::uint32_t s_off, block, blocks, stage;
};
/// The push constants of saxpy2d.comp, srowperm.comp and strsm.comp, the
/// factorizations' helpers.
struct axpy_shape {
    std::uint32_t m, n;
    std::uint32_t x_off, x_rs, x_cs;
    std::uint32_t y_off, y_rs, y_cs;
    float         alpha, beta;
    std::uint32_t part;
};
struct rowperm_shape {
    std::uint32_t col_begin, col_end;
    std::uint32_t a_off, a_rs, a_cs;
    std::uint32_t rows_off, count;
    std::uint32_t skip_begin, skip_end;
};
struct trsm_shape {
    std::uint32_t kb, w;
    std::uint32_t l_off, l_rs, l_cs;
    std::uint32_t b_off, b_rs, b_cs;
    std::uint32_t unit;
};

/// The instance, the chosen device and its queue, and the compute pipelines,
/// created once. `error` is empty when all of it succeeded.
struct context {
    std::string                      error;
    VkInstance                       instance = VK_NULL_HANDLE;
    VkPhysicalDevice                 physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties       props{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDevice                         device = VK_NULL_HANDLE;
    std::uint32_t                    family = 0;
    VkQueue                          queue  = VK_NULL_HANDLE;
    VkCommandPool                    pool   = VK_NULL_HANDLE;
    VkCommandBuffer                  cmd    = VK_NULL_HANDLE;
    VkFence                          fence  = VK_NULL_HANDLE;
    VkDescriptorSetLayout            set_layout = VK_NULL_HANDLE;
    VkDescriptorPool                 descriptors = VK_NULL_HANDLE;
    // The sgemm shaders, indexed [staged][build]: sgemm.comp and
    // sgemm_staged.comp, each built as is, with ACCUMULATE and with UPDATE
    // (see gemm_build).
    VkPipelineLayout                 gemm_layout[2][3] = {};
    VkPipeline                       gemm_pipeline[2][3] = {};
    // sgemm.comp built with SPLIT, and sgemm_sum.comp, which sums its slices
    // (#1222).
    VkPipelineLayout                 gemm_split_layout = VK_NULL_HANDLE;
    VkPipeline                       gemm_split_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 gemm_sum_layout = VK_NULL_HANDLE;
    VkPipeline                       gemm_sum_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 gemv_layout = VK_NULL_HANDLE;
    VkPipeline                       gemv_pipeline = VK_NULL_HANDLE;
    // sgemv.comp with TRANSPOSED (#1159): a gemv of an A read by columns.
    VkPipelineLayout                 gemvt_layout = VK_NULL_HANDLE;
    VkPipeline                       gemvt_pipeline = VK_NULL_HANDLE;
    // sgemmfew.comp, as is and with TRANSPOSED (#1160): a product with a few
    // columns, by A's rows or by its columns.
    VkPipelineLayout                 few_layout[2] = {};
    VkPipeline                       few_pipeline[2] = {};
    // The factorizations' helpers: saxpy2d.comp, srowperm.comp and strsm.comp.
    VkPipelineLayout                 axpy_layout = VK_NULL_HANDLE;
    VkPipeline                       axpy_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowperm_layout = VK_NULL_HANDLE;
    VkPipeline                       rowperm_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowreduce_layout = VK_NULL_HANDLE;
    VkPipeline                       rowreduce_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowsoftmax_layout = VK_NULL_HANDLE;
    VkPipeline                       rowsoftmax_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowsoftmax_inplace_layout = VK_NULL_HANDLE;
    VkPipeline                       rowsoftmax_inplace_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rownorm_layout = VK_NULL_HANDLE;
    VkPipeline                       rownorm_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rownorm_inplace_layout = VK_NULL_HANDLE;
    VkPipeline                       rownorm_inplace_pipeline = VK_NULL_HANDLE;
    // A long row shared by many workgroups (#1170).
    VkPipelineLayout                 rownorm_split_layout = VK_NULL_HANDLE;
    VkPipeline                       rownorm_split_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowsoftmax_split_layout = VK_NULL_HANDLE;
    VkPipeline                       rowsoftmax_split_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rowreduce_split_layout = VK_NULL_HANDLE;
    VkPipeline                       rowreduce_split_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 epilogue_layout = VK_NULL_HANDLE;
    VkPipelineLayout                 blockgemv_layout = VK_NULL_HANDLE;
    VkPipeline                       blockgemv_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 blockgemm_layout = VK_NULL_HANDLE;
    VkPipeline                       blockgemm_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 blockgather_layout = VK_NULL_HANDLE;
    VkPipeline                       blockgather_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 rope_layout = VK_NULL_HANDLE;
    VkPipeline                       rope_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 kvappend_layout = VK_NULL_HANDLE;
    VkPipeline                       kvappend_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 attention_layout = VK_NULL_HANDLE;
    VkPipeline                       attention_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 pixelshuffle_layout = VK_NULL_HANDLE;
    VkPipeline                       pixelshuffle_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 addrows_layout = VK_NULL_HANDLE;
    VkPipeline                       addrows_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 blockaddrows_layout = VK_NULL_HANDLE;
    VkPipeline                       blockaddrows_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 addrows_inplace_layout = VK_NULL_HANDLE;
    VkPipeline                       addrows_inplace_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 blockaddrows_inplace_layout = VK_NULL_HANDLE;
    VkPipeline                       blockaddrows_inplace_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 selfattention_layout = VK_NULL_HANDLE;
    VkPipeline                       selfattention_pipeline = VK_NULL_HANDLE;
    VkPipeline                       epilogue_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout                 trsm_layout = VK_NULL_HANDLE;
    VkPipeline                       trsm_pipeline = VK_NULL_HANDLE;
    std::mutex                       mutex;   // the queue, cmd, fence and descriptor pool
    // Set when the device is lost (VK_ERROR_DEVICE_LOST from a submission or
    // a wait). Nothing is submitted from then on; buffers may still be freed,
    // since a lost device's resources are no longer in use.
    std::atomic<bool>                lost{false};
    char                             lost_reason[256] = {};   // written once, under the mutex, before lost is set
    std::uint32_t                    live_allocations = 0;   // under the mutex; <= maxMemoryAllocationCount
    // The scratch of the split products (#1222), under the mutex: kept from
    // one product to the next and grown when one needs more. A new buffer
    // each time cost the Adreno 623 more than the split saved: 0.5 to 1.4 ms
    // to allocate, 0.1 to 0.2 ms to free, and a first use 1.5 to 3 ms slower.
    allocation*                      gemm_scratch = nullptr;
    // The queue family's timestampValidBits: 0 when its queues cannot write
    // timestamps, and mtl5_vulkan_profile cannot be turned on.
    std::uint32_t                    timestamp_bits = 0;
    // VK_KHR_timeline_semaphore, enabled where the device offers it: the test
    // gate of mtl5_vulkan_stream_hold, whose wait is submitted before the
    // host signals it. A host-set event may not be (VUID-vkSetEvent-event-09543).
    bool                             timeline = false;
#if defined(VK_KHR_timeline_semaphore)
    PFN_vkSignalSemaphoreKHR         signal_semaphore = nullptr;
#endif
    // Two timestamps for a dispatch submitted on its own, made when profiling
    // is first turned on (under the mutex).
    VkQueryPool                      call_queries = VK_NULL_HANDLE;

    context() {
        // init() allocates (strings, the shader words), so it can throw; a
        // throw is an initialization failure like any other. The guard
        // destroys what was created on every path but success, including a
        // throw from the handler's own message.
        struct guard {
            context* c;
            bool     keep = false;
            ~guard() { if (!keep) c->teardown(); }
        } g{this};
        try {
            error = init();
        } catch (const std::exception& e) {
            error = std::string("Vulkan initialization failed: ") + e.what();
        } catch (...) {
            error = "Vulkan initialization failed";
        }
        g.keep = error.empty();
    }

private:
    void teardown();
    std::string init();
    std::string choose_device();
    std::string make_pipeline(const unsigned char* spv, std::size_t bytes, std::uint32_t push_bytes,
                              VkPipelineLayout& layout, VkPipeline& pipeline, bool c_aliased = false);
};

bool has_instance_extension(const char* name) {
    std::uint32_t n = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkExtensionProperties> ext(n);
    if (vkEnumerateInstanceExtensionProperties(nullptr, &n, ext.data()) != VK_SUCCESS) return false;
    for (std::uint32_t i = 0; i < n; ++i)
        if (std::strcmp(ext[i].extensionName, name) == 0) return true;
    return false;
}

bool has_device_extension(VkPhysicalDevice d, const char* name) {
    std::uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkExtensionProperties> ext(n);
    if (vkEnumerateDeviceExtensionProperties(d, nullptr, &n, ext.data()) != VK_SUCCESS) return false;
    for (std::uint32_t i = 0; i < n; ++i)
        if (std::strcmp(ext[i].extensionName, name) == 0) return true;
    return false;
}

std::string context::choose_device() {
    std::uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0)
        return "no Vulkan physical device";
    std::vector<VkPhysicalDevice> devices(count);
    // VK_INCOMPLETE still fills `count` valid handles (a device can vanish
    // between the two calls); anything else fills none.
    const VkResult listed = vkEnumeratePhysicalDevices(instance, &count, devices.data());
    if (listed != VK_SUCCESS && listed != VK_INCOMPLETE)
        return "vkEnumeratePhysicalDevices failed (VkResult " + std::to_string(static_cast<int>(listed)) + ")";
    devices.resize(count);
    if (count == 0) return "no Vulkan physical device";

    auto has_compute_queue = [](VkPhysicalDevice d, std::uint32_t& family) {
        std::uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &n, nullptr);
        std::vector<VkQueueFamilyProperties> q(n);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &n, q.data());
        for (std::uint32_t i = 0; i < n; ++i)
            if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; return true; }
        return false;
    };

    if (const char* env = std::getenv("MTL5_VULKAN_DEVICE"); env != nullptr && *env != '\0') {
        // Decimal digits only: strtoul would accept a sign and wrap a
        // negative value around to a valid index.
        std::size_t i = 0;
        bool valid = true;
        for (const char* p = env; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9' || i > (std::numeric_limits<std::size_t>::max() - 9) / 10) { valid = false; break; }
            i = i * 10 + static_cast<std::size_t>(*p - '0');
        }
        if (!valid || i >= devices.size())
            return "MTL5_VULKAN_DEVICE=" + std::string(env) + " names no device (there are " +
                   std::to_string(devices.size()) + ")";
        if (!has_compute_queue(devices[i], family)) return "MTL5_VULKAN_DEVICE names a device without a compute queue";
        physical = devices[i];
        return {};
    }
    const VkPhysicalDeviceType order[] = {VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                          VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, VK_PHYSICAL_DEVICE_TYPE_OTHER,
                                          VK_PHYSICAL_DEVICE_TYPE_CPU};
    for (VkPhysicalDeviceType type : order)
        for (VkPhysicalDevice d : devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == type && has_compute_queue(d, family)) { physical = d; return {}; }
        }
    return "no Vulkan device with a compute queue";
}

/// The SPIR-V words of an sgemm build that adds to C, with the variables
/// bound at 2 (C, written) and 3 (C, read) decorated Aliased. The host binds
/// one buffer to both (see the descriptor set layout in init), and SPIR-V
/// lets a compiler assume that variables without Aliased do not overlap.
/// GLSL cannot say Aliased, so it is added here: after each OpDecorate
/// <id> Binding 2 or 3 of descriptor set 0, an OpDecorate <id> Aliased. The
/// decorations sit together before the types, where one more is valid.
std::vector<std::uint32_t> with_c_aliased(std::vector<std::uint32_t> words) {
    constexpr std::uint32_t op_decorate = 71, binding = 33, aliased = 20;
    std::vector<std::uint32_t> out;
    out.reserve(words.size() + 6);
    out.insert(out.end(), words.begin(), words.begin() + std::min<std::size_t>(5, words.size()));   // header
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t count = words[i] >> 16, op = words[i] & 0xffffu;
        if (count == 0 || i + count > words.size()) return words;   // malformed: leave it to the driver
        out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(i),
                   words.begin() + static_cast<std::ptrdiff_t>(i + count));
        if (op == op_decorate && count == 4 && words[i + 2] == binding && (words[i + 3] == 2 || words[i + 3] == 3)) {
            out.push_back((3u << 16) | op_decorate);
            out.push_back(words[i + 1]);
            out.push_back(aliased);
        }
        i += count;
    }
    return out;
}

std::string context::make_pipeline(const unsigned char* spv, std::size_t bytes, std::uint32_t push_bytes,
                                   VkPipelineLayout& layout, VkPipeline& pipeline, bool c_aliased) {
    // pCode must be 4-byte aligned: copy the embedded bytes into words.
    std::vector<std::uint32_t> words((bytes + 3) / 4);
    std::memcpy(words.data(), spv, bytes);
    if (c_aliased) words = with_c_aliased(std::move(words));
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = words.size() * sizeof(std::uint32_t);
    smi.pCode    = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smi, nullptr, &module) != VK_SUCCESS) return "vkCreateShaderModule failed";

    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount         = 1;
    pli.pSetLayouts            = &set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges    = &range;
    // Each handle is created in a local and stored only on success: a failed
    // create leaves its output undefined, and teardown() destroys what is stored.
    VkPipelineLayout new_layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(device, &pli, nullptr, &new_layout) != VK_SUCCESS) {
        vkDestroyShaderModule(device, module, nullptr);
        return "vkCreatePipelineLayout failed";
    }
    layout = new_layout;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage        = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName  = "main";
    cpi.layout       = layout;
    VkPipeline new_pipeline = VK_NULL_HANDLE;
    const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &new_pipeline);
    vkDestroyShaderModule(device, module, nullptr);
    if (r != VK_SUCCESS) return "vkCreateComputePipelines failed";
    pipeline = new_pipeline;
    return {};
}

std::string context::init() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "MTL5";
    app.pEngineName      = "MTL5";
    app.apiVersion       = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    // A portability implementation (MoltenVK on macOS) is listed only when
    // the instance asks for it, where the loader offers the extension. At
    // Vulkan 1.0 a device's VK_KHR_portability_subset also needs
    // VK_KHR_get_physical_device_properties2 on the instance. Headers older
    // than 1.3.216 do not know portability enumeration; they build the native
    // path only.
    const char* instance_extensions[2];
    std::uint32_t instance_extension_count = 0;
    // VK_KHR_timeline_semaphore needs VK_KHR_get_physical_device_properties2
    // at Vulkan 1.0.
    const bool properties2 = has_instance_extension(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
#if defined(VK_KHR_portability_enumeration)
    if (has_instance_extension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        instance_extensions[instance_extension_count++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif
    if (properties2) instance_extensions[instance_extension_count++] = VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
    ici.enabledExtensionCount   = instance_extension_count;
    ici.ppEnabledExtensionNames = instance_extension_count != 0 ? instance_extensions : nullptr;
    // Each handle below is created in a local and stored only on success: a
    // failed create leaves its output undefined, and teardown() destroys what
    // is stored.
    VkInstance new_instance = VK_NULL_HANDLE;
    if (VkResult r = vkCreateInstance(&ici, nullptr, &new_instance); r != VK_SUCCESS)
        return "vkCreateInstance failed (VkResult " + std::to_string(static_cast<int>(r)) + ")";
    instance = new_instance;
    if (std::string e = choose_device(); !e.empty()) return e;
    vkGetPhysicalDeviceProperties(physical, &props);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    {
        std::uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> q(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, q.data());
        if (family < n && props.limits.timestampPeriod > 0.0f) timestamp_bits = q[family].timestampValidBits;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;
    // A device that implements only a subset of Vulkan must be created with
    // VK_KHR_portability_subset enabled.
    const char*   device_extensions[2];
    std::uint32_t device_extension_count = 0;
    if (has_device_extension(physical, "VK_KHR_portability_subset"))
        device_extensions[device_extension_count++] = "VK_KHR_portability_subset";
    dci.enabledExtensionCount   = device_extension_count;
    dci.ppEnabledExtensionNames = device_extension_count != 0 ? device_extensions : nullptr;
    VkDevice new_device = VK_NULL_HANDLE;
#if defined(VK_KHR_timeline_semaphore)
    // Its feature is required where the extension is offered; a device that
    // refuses it anyway is created without it, and the gate is unsupported.
    if (properties2 && has_device_extension(physical, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME)) {
        VkPhysicalDeviceTimelineSemaphoreFeaturesKHR tf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR};
        tf.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo with = dci;
        with.pNext              = &tf;
        device_extensions[device_extension_count] = VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME;
        with.enabledExtensionCount   = device_extension_count + 1;
        with.ppEnabledExtensionNames = device_extensions;
        if (vkCreateDevice(physical, &with, nullptr, &new_device) == VK_SUCCESS) {
            signal_semaphore = reinterpret_cast<PFN_vkSignalSemaphoreKHR>(
                vkGetDeviceProcAddr(new_device, "vkSignalSemaphoreKHR"));
            timeline = signal_semaphore != nullptr;
        } else {
            new_device = VK_NULL_HANDLE;
        }
    }
#endif
    if (new_device == VK_NULL_HANDLE && vkCreateDevice(physical, &dci, nullptr, &new_device) != VK_SUCCESS)
        return "vkCreateDevice failed";
    device = new_device;
    vkGetDeviceQueue(device, family, 0, &queue);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    VkCommandPool new_pool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(device, &cpi, nullptr, &new_pool) != VK_SUCCESS) return "vkCreateCommandPool failed";
    pool = new_pool;
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool        = pool;
    cba.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VkCommandBuffer new_cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &cba, &new_cmd) != VK_SUCCESS) return "vkAllocateCommandBuffers failed";
    cmd = new_cmd;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence new_fence = VK_NULL_HANDLE;
    if (vkCreateFence(device, &fci, nullptr, &new_fence) != VK_SUCCESS) return "vkCreateFence failed";
    fence = new_fence;

    // Four storage buffers, bound by every operation: the two operands, the
    // result, and the result again as binding 3, through which the sgemm
    // builds that add to C read it. Read and written through one read-write
    // binding, C cost the Adreno 623 more than half the speed of sgemm (26
    // GFLOP/s against 57): its binding 2 stays writeonly.
    VkDescriptorSetLayoutBinding bindings[4];
    for (std::uint32_t i = 0; i < 4; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 4;
    dli.pBindings    = bindings;
    VkDescriptorSetLayout new_set_layout = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(device, &dli, nullptr, &new_set_layout) != VK_SUCCESS)
        return "vkCreateDescriptorSetLayout failed";
    set_layout = new_set_layout;
    // Operations hold the mutex from allocating a set to freeing it, so one set at a time.
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets       = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes    = &size;
    VkDescriptorPool new_descriptors = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &dpi, nullptr, &new_descriptors) != VK_SUCCESS)
        return "vkCreateDescriptorPool failed";
    descriptors = new_descriptors;

    // The sgemm shaders use 16 x 8 and sgemv 64 invocations per workgroup,
    // within the 128 that Vulkan guarantees (maxComputeWorkGroupInvocations).
    const struct {
        const unsigned char* spv;
        std::size_t          bytes;
    } gemm_spv[2][3] = {{{mtl5_vulkan_sgemm_spv, sizeof(mtl5_vulkan_sgemm_spv)},
                         {mtl5_vulkan_sgemm_acc_spv, sizeof(mtl5_vulkan_sgemm_acc_spv)},
                         {mtl5_vulkan_sgemm_upd_spv, sizeof(mtl5_vulkan_sgemm_upd_spv)}},
                        {{mtl5_vulkan_sgemm_staged_spv, sizeof(mtl5_vulkan_sgemm_staged_spv)},
                         {mtl5_vulkan_sgemm_staged_acc_spv, sizeof(mtl5_vulkan_sgemm_staged_acc_spv)},
                         {mtl5_vulkan_sgemm_staged_upd_spv, sizeof(mtl5_vulkan_sgemm_staged_upd_spv)}}};
    for (int staged = 0; staged < 2; ++staged)
        for (int acc = 0; acc < 3; ++acc)
            if (std::string e = make_pipeline(gemm_spv[staged][acc].spv, gemm_spv[staged][acc].bytes, sizeof(gemm_shape),
                                              gemm_layout[staged][acc], gemm_pipeline[staged][acc], acc != 0);
                !e.empty())
                return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemm_split_spv, sizeof(mtl5_vulkan_sgemm_split_spv),
                                      sizeof(gemm_split_shape), gemm_split_layout, gemm_split_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemm_sum_spv, sizeof(mtl5_vulkan_sgemm_sum_spv),
                                      sizeof(gemm_sum_shape), gemm_sum_layout, gemm_sum_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemv_spv, sizeof(mtl5_vulkan_sgemv_spv), sizeof(gemv_shape),
                                      gemv_layout, gemv_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemvt_spv, sizeof(mtl5_vulkan_sgemvt_spv), sizeof(gemv_shape),
                                      gemvt_layout, gemvt_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemmfew_spv, sizeof(mtl5_vulkan_sgemmfew_spv), sizeof(gemm_shape),
                                      few_layout[0], few_pipeline[0]); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sgemmfewt_spv, sizeof(mtl5_vulkan_sgemmfewt_spv), sizeof(gemm_shape),
                                      few_layout[1], few_pipeline[1]); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_saxpy2d_spv, sizeof(mtl5_vulkan_saxpy2d_spv), sizeof(axpy_shape),
                                      axpy_layout, axpy_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowperm_spv, sizeof(mtl5_vulkan_srowperm_spv), sizeof(rowperm_shape),
                                      rowperm_layout, rowperm_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_strsm_spv, sizeof(mtl5_vulkan_strsm_spv), sizeof(trsm_shape),
                                      trsm_layout, trsm_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowreduce_spv, sizeof(mtl5_vulkan_srowreduce_spv),
                                      sizeof(rowreduce_shape), rowreduce_layout, rowreduce_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowsoftmax_spv, sizeof(mtl5_vulkan_srowsoftmax_spv),
                                      sizeof(rowsoftmax_shape), rowsoftmax_layout, rowsoftmax_pipeline); !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowsoftmax_inplace_spv, sizeof(mtl5_vulkan_srowsoftmax_inplace_spv),
                                      sizeof(rowsoftmax_shape), rowsoftmax_inplace_layout, rowsoftmax_inplace_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srownorm_spv, sizeof(mtl5_vulkan_srownorm_spv), sizeof(rownorm_shape),
                                      rownorm_layout, rownorm_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srownorm_inplace_spv, sizeof(mtl5_vulkan_srownorm_inplace_spv),
                                      sizeof(rownorm_shape), rownorm_inplace_layout, rownorm_inplace_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srownorm_split_spv, sizeof(mtl5_vulkan_srownorm_split_spv),
                                      sizeof(rownorm_split_shape), rownorm_split_layout, rownorm_split_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowsoftmax_split_spv, sizeof(mtl5_vulkan_srowsoftmax_split_spv),
                                      sizeof(rowsoftmax_split_shape), rowsoftmax_split_layout,
                                      rowsoftmax_split_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srowreduce_split_spv, sizeof(mtl5_vulkan_srowreduce_split_spv),
                                      sizeof(rowreduce_split_shape), rowreduce_split_layout, rowreduce_split_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sepilogue_spv, sizeof(mtl5_vulkan_sepilogue_spv),
                                      sizeof(epilogue_shape), epilogue_layout, epilogue_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sblockgemv_spv, sizeof(mtl5_vulkan_sblockgemv_spv),
                                      sizeof(blockgemv_shape), blockgemv_layout, blockgemv_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sblockgemm_spv, sizeof(mtl5_vulkan_sblockgemm_spv),
                                      sizeof(blockgemm_shape), blockgemm_layout, blockgemm_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sblockgather_spv, sizeof(mtl5_vulkan_sblockgather_spv),
                                      sizeof(blockgather_shape), blockgather_layout, blockgather_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_srope_spv, sizeof(mtl5_vulkan_srope_spv), sizeof(rope_shape),
                                      rope_layout, rope_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_skvappend_spv, sizeof(mtl5_vulkan_skvappend_spv),
                                      sizeof(kvappend_shape), kvappend_layout, kvappend_pipeline,
                                      /*c_aliased=*/true);   // caches back to back share a word
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sattention_spv, sizeof(mtl5_vulkan_sattention_spv),
                                      sizeof(attention_shape), attention_layout, attention_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_spixelshuffle_spv, sizeof(mtl5_vulkan_spixelshuffle_spv),
                                      sizeof(pixelshuffle_shape), pixelshuffle_layout, pixelshuffle_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_saddrows_spv, sizeof(mtl5_vulkan_saddrows_spv),
                                      sizeof(addrows_shape), addrows_layout, addrows_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sblockaddrows_spv, sizeof(mtl5_vulkan_sblockaddrows_spv),
                                      sizeof(blockaddrows_shape), blockaddrows_layout, blockaddrows_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_saddrows_inplace_spv, sizeof(mtl5_vulkan_saddrows_inplace_spv),
                                      sizeof(addrows_shape), addrows_inplace_layout, addrows_inplace_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sblockaddrows_inplace_spv,
                                      sizeof(mtl5_vulkan_sblockaddrows_inplace_spv), sizeof(blockaddrows_shape),
                                      blockaddrows_inplace_layout, blockaddrows_inplace_pipeline);
        !e.empty())
        return e;
    if (std::string e = make_pipeline(mtl5_vulkan_sself_attention_spv, sizeof(mtl5_vulkan_sself_attention_spv),
                                      sizeof(self_attention_shape), selfattention_layout, selfattention_pipeline);
        !e.empty())
        return e;
    return {};
}

/// Destroys what a failed init() created, in reverse order, so a context that
/// cannot be used holds no device, pipelines or instance. Handles that were
/// never created are null, and Vulkan's destroy functions accept null.
void context::teardown() {
    if (device != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gemv_pipeline, nullptr);
        vkDestroyPipeline(device, gemvt_pipeline, nullptr);
        for (VkPipeline p : few_pipeline) vkDestroyPipeline(device, p, nullptr);
        vkDestroyPipeline(device, axpy_pipeline, nullptr);
        vkDestroyPipeline(device, rowperm_pipeline, nullptr);
        vkDestroyPipeline(device, trsm_pipeline, nullptr);
        vkDestroyPipeline(device, rowreduce_pipeline, nullptr);
        vkDestroyPipeline(device, rowsoftmax_pipeline, nullptr);
        vkDestroyPipeline(device, rowsoftmax_inplace_pipeline, nullptr);
        vkDestroyPipeline(device, rownorm_pipeline, nullptr);
        vkDestroyPipeline(device, rownorm_inplace_pipeline, nullptr);
        vkDestroyPipeline(device, rownorm_split_pipeline, nullptr);
        vkDestroyPipeline(device, rowsoftmax_split_pipeline, nullptr);
        vkDestroyPipeline(device, rowreduce_split_pipeline, nullptr);
        vkDestroyPipeline(device, epilogue_pipeline, nullptr);
        vkDestroyPipeline(device, blockgemv_pipeline, nullptr);
        vkDestroyPipeline(device, blockgemm_pipeline, nullptr);
        vkDestroyPipeline(device, blockgather_pipeline, nullptr);
        vkDestroyPipeline(device, rope_pipeline, nullptr);
        vkDestroyPipeline(device, kvappend_pipeline, nullptr);
        vkDestroyPipeline(device, attention_pipeline, nullptr);
        vkDestroyPipeline(device, pixelshuffle_pipeline, nullptr);
        vkDestroyPipeline(device, addrows_pipeline, nullptr);
        vkDestroyPipeline(device, blockaddrows_pipeline, nullptr);
        vkDestroyPipeline(device, addrows_inplace_pipeline, nullptr);
        vkDestroyPipeline(device, blockaddrows_inplace_pipeline, nullptr);
        vkDestroyPipeline(device, selfattention_pipeline, nullptr);
        for (auto& row : gemm_pipeline)
            for (VkPipeline p : row) vkDestroyPipeline(device, p, nullptr);
        vkDestroyPipeline(device, gemm_split_pipeline, nullptr);
        vkDestroyPipeline(device, gemm_sum_pipeline, nullptr);
        vkDestroyPipelineLayout(device, gemv_layout, nullptr);
        vkDestroyPipelineLayout(device, gemvt_layout, nullptr);
        for (VkPipelineLayout l : few_layout) vkDestroyPipelineLayout(device, l, nullptr);
        vkDestroyPipelineLayout(device, axpy_layout, nullptr);
        vkDestroyPipelineLayout(device, rowperm_layout, nullptr);
        vkDestroyPipelineLayout(device, trsm_layout, nullptr);
        vkDestroyPipelineLayout(device, rowreduce_layout, nullptr);
        vkDestroyPipelineLayout(device, rowsoftmax_layout, nullptr);
        vkDestroyPipelineLayout(device, rowsoftmax_inplace_layout, nullptr);
        vkDestroyPipelineLayout(device, rownorm_layout, nullptr);
        vkDestroyPipelineLayout(device, rownorm_inplace_layout, nullptr);
        vkDestroyPipelineLayout(device, rownorm_split_layout, nullptr);
        vkDestroyPipelineLayout(device, rowsoftmax_split_layout, nullptr);
        vkDestroyPipelineLayout(device, rowreduce_split_layout, nullptr);
        vkDestroyPipelineLayout(device, epilogue_layout, nullptr);
        vkDestroyPipelineLayout(device, blockgemv_layout, nullptr);
        vkDestroyPipelineLayout(device, blockgemm_layout, nullptr);
        vkDestroyPipelineLayout(device, blockgather_layout, nullptr);
        vkDestroyPipelineLayout(device, rope_layout, nullptr);
        vkDestroyPipelineLayout(device, kvappend_layout, nullptr);
        vkDestroyPipelineLayout(device, attention_layout, nullptr);
        vkDestroyPipelineLayout(device, pixelshuffle_layout, nullptr);
        vkDestroyPipelineLayout(device, addrows_layout, nullptr);
        vkDestroyPipelineLayout(device, blockaddrows_layout, nullptr);
        vkDestroyPipelineLayout(device, addrows_inplace_layout, nullptr);
        vkDestroyPipelineLayout(device, blockaddrows_inplace_layout, nullptr);
        vkDestroyPipelineLayout(device, selfattention_layout, nullptr);
        for (auto& row : gemm_layout)
            for (VkPipelineLayout l : row) vkDestroyPipelineLayout(device, l, nullptr);
        vkDestroyPipelineLayout(device, gemm_split_layout, nullptr);
        vkDestroyPipelineLayout(device, gemm_sum_layout, nullptr);
        vkDestroyQueryPool(device, call_queries, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);   // frees cmd too
        vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    gemv_pipeline  = VK_NULL_HANDLE;
    gemv_layout    = VK_NULL_HANDLE;
    gemvt_pipeline = VK_NULL_HANDLE;
    gemvt_layout   = VK_NULL_HANDLE;
    for (int t = 0; t < 2; ++t) {
        few_pipeline[t] = VK_NULL_HANDLE;
        few_layout[t]   = VK_NULL_HANDLE;
    }
    axpy_pipeline  = VK_NULL_HANDLE;
    axpy_layout    = VK_NULL_HANDLE;
    gemm_split_pipeline = VK_NULL_HANDLE;
    gemm_split_layout   = VK_NULL_HANDLE;
    gemm_sum_pipeline   = VK_NULL_HANDLE;
    gemm_sum_layout     = VK_NULL_HANDLE;
    rowperm_pipeline = VK_NULL_HANDLE;
    rowperm_layout   = VK_NULL_HANDLE;
    rowreduce_pipeline = VK_NULL_HANDLE;
    rowreduce_layout   = VK_NULL_HANDLE;
    rowsoftmax_pipeline = VK_NULL_HANDLE;
    rowsoftmax_layout   = VK_NULL_HANDLE;
    rowsoftmax_inplace_pipeline = VK_NULL_HANDLE;
    rowsoftmax_inplace_layout   = VK_NULL_HANDLE;
    rownorm_pipeline         = VK_NULL_HANDLE;
    rownorm_layout           = VK_NULL_HANDLE;
    rownorm_inplace_pipeline = VK_NULL_HANDLE;
    rownorm_inplace_layout   = VK_NULL_HANDLE;
    rownorm_split_pipeline    = VK_NULL_HANDLE;
    rownorm_split_layout      = VK_NULL_HANDLE;
    rowsoftmax_split_pipeline = VK_NULL_HANDLE;
    rowsoftmax_split_layout   = VK_NULL_HANDLE;
    rowreduce_split_pipeline  = VK_NULL_HANDLE;
    rowreduce_split_layout    = VK_NULL_HANDLE;
    epilogue_pipeline        = VK_NULL_HANDLE;
    epilogue_layout          = VK_NULL_HANDLE;
    blockgemv_pipeline       = VK_NULL_HANDLE;
    blockgemv_layout         = VK_NULL_HANDLE;
    blockgemm_pipeline       = VK_NULL_HANDLE;
    blockgemm_layout         = VK_NULL_HANDLE;
    blockgather_pipeline     = VK_NULL_HANDLE;
    blockgather_layout       = VK_NULL_HANDLE;
    rope_pipeline            = VK_NULL_HANDLE;
    rope_layout              = VK_NULL_HANDLE;
    kvappend_pipeline        = VK_NULL_HANDLE;
    kvappend_layout          = VK_NULL_HANDLE;
    attention_pipeline       = VK_NULL_HANDLE;
    attention_layout         = VK_NULL_HANDLE;
    pixelshuffle_pipeline    = VK_NULL_HANDLE;
    pixelshuffle_layout      = VK_NULL_HANDLE;
    addrows_pipeline         = VK_NULL_HANDLE;
    addrows_layout           = VK_NULL_HANDLE;
    blockaddrows_pipeline    = VK_NULL_HANDLE;
    blockaddrows_layout      = VK_NULL_HANDLE;
    addrows_inplace_pipeline      = VK_NULL_HANDLE;
    addrows_inplace_layout        = VK_NULL_HANDLE;
    blockaddrows_inplace_pipeline = VK_NULL_HANDLE;
    blockaddrows_inplace_layout   = VK_NULL_HANDLE;
    selfattention_pipeline        = VK_NULL_HANDLE;
    selfattention_layout          = VK_NULL_HANDLE;
    trsm_pipeline  = VK_NULL_HANDLE;
    trsm_layout    = VK_NULL_HANDLE;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) {
            gemm_pipeline[i][j] = VK_NULL_HANDLE;
            gemm_layout[i][j]   = VK_NULL_HANDLE;
        }
    descriptors = VK_NULL_HANDLE;
    set_layout  = VK_NULL_HANDLE;
    fence       = VK_NULL_HANDLE;
    pool        = VK_NULL_HANDLE;
    cmd         = VK_NULL_HANDLE;
    queue       = VK_NULL_HANDLE;
    device      = VK_NULL_HANDLE;
    physical    = VK_NULL_HANDLE;
    instance    = VK_NULL_HANDLE;
}

/// Created on first use and never destroyed: buffers may be released by static
/// destructors after a context destructor would have run, and the driver
/// reclaims everything at process exit.
context& ctx() {
    static context* c = new context;   // thread-safe initialization
    return *c;
}

bool ready() { return ctx().error.empty() && !ctx().lost.load(); }

/// Disables the backend after VK_ERROR_DEVICE_LOST, recording why. The caller
/// holds the mutex. Nothing here allocates, so it cannot throw: the reason is
/// formatted into a fixed buffer before the flag is set.
void mark_lost(const char* what, VkResult r) noexcept {
    auto& c = ctx();
    if (c.lost.load()) return;
    std::snprintf(c.lost_reason, sizeof c.lost_reason,
                  "the device was lost (%s, VkResult %d), so the Vulkan backend is disabled", what,
                  static_cast<int>(r));
    c.lost.store(true);
}

/// Why the backend cannot run: the initialization error, or the recorded
/// device loss. Empty while it can.
const char* unavailable_reason() {
    auto& c = ctx();
    if (!c.error.empty()) return c.error.c_str();
    return c.lost.load() ? c.lost_reason : "";
}

int not_ready(const char* what) { return fail(not_available, std::string(what) + ": " + unavailable_reason()); }

/// The memory types allowed by `bits`, in a heap of at least `size` bytes,
/// with all of `required`, best first: those that also have the first of
/// `preferred` (and none of `avoid`), then the second, and so on; then the
/// same without regard to `avoid`; then the rest. Empty when none has `required`.
std::vector<std::uint32_t> memory_types(std::uint32_t bits, VkDeviceSize size, VkMemoryPropertyFlags required,
                                        std::initializer_list<VkMemoryPropertyFlags> preferred,
                                        VkMemoryPropertyFlags avoid = 0) {
    const auto& mp = ctx().memory;
    // A type qualifies only if its heap can hold `size` bytes: Vulkan requires
    // an allocation no larger than its heap.
    // Device-coherent memory (VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD,
    // 0x40, spelled as its value for older headers) may be allocated only with
    // the deviceCoherentMemory feature, which the device does not enable.
    constexpr VkMemoryPropertyFlags device_coherent_amd = 0x00000040;
    auto fits = [&](std::uint32_t t, VkMemoryPropertyFlags want, VkMemoryPropertyFlags no) {
        const auto f = mp.memoryTypes[t].propertyFlags;
        return (bits >> t & 1u) && (f & want) == want && (f & no) == 0 && (f & device_coherent_amd) == 0
            && mp.memoryHeaps[mp.memoryTypes[t].heapIndex].size >= size;
    };
    std::vector<std::uint32_t> order;
    auto add = [&](std::uint32_t t) {
        if (std::find(order.begin(), order.end(), t) == order.end()) order.push_back(t);
    };
    for (VkMemoryPropertyFlags extra : preferred)
        for (std::uint32_t t = 0; t < mp.memoryTypeCount; ++t)
            if (fits(t, required | extra, avoid)) add(t);
    // Then the preferred properties without the avoided ones (device-local
    // memory the host can also map, before plain system memory), then the rest.
    for (VkMemoryPropertyFlags extra : preferred)
        for (std::uint32_t t = 0; t < mp.memoryTypeCount; ++t)
            if (fits(t, required | extra, 0)) add(t);
    for (std::uint32_t t = 0; t < mp.memoryTypeCount; ++t)
        if (fits(t, required, 0)) add(t);
    return order;
}

constexpr VkMemoryPropertyFlags host_mappable = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

/// What an allocation is for: a container's device or shared memory, or one
/// of this layer's staging buffers (host-mapped, like shared memory).
enum class role { device, shared, staging };

/// A buffer of at least `bytes` bytes (rounded up to four, the granularity of
/// vkCmdFillBuffer), not yet zero-filled. nullptr on failure.
allocation* new_allocation(std::size_t bytes, role kind, const char* what) {
    const bool shared = kind != role::device;
    auto& c = ctx();
    if (bytes > std::numeric_limits<std::size_t>::max() - 4) { fail(out_of_memory, std::string(what) + ": size overflows"); return nullptr; }
    const VkDeviceSize length = (std::max<std::size_t>(bytes, 1) + 3) & ~VkDeviceSize(3);
    auto* a = new allocation;
    a->size   = length;
    a->shared = shared;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size        = length;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult cr = vkCreateBuffer(c.device, &bci, nullptr, &a->buffer); cr != VK_SUCCESS) {
        delete a;
        fail_vk(cr, (std::string(what) + ": vkCreateBuffer").c_str());
        return nullptr;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c.device, a->buffer, &req);
    // Shared memory must be host-visible and coherent; prefer memory that is
    // also device-local (an integrated GPU's) and cached. Device memory
    // prefers device-local memory the host cannot map, which is the fastest
    // on a discrete GPU, and takes what there is on an integrated one.
    std::vector<std::uint32_t> types;
    try {   // the list allocates; on a throw the buffer must not leak
        types = shared
            ? memory_types(req.memoryTypeBits, req.size, host_mappable,
                           {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT})
            : memory_types(req.memoryTypeBits, req.size, 0, {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT},
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    } catch (const std::bad_alloc&) {
        vkDestroyBuffer(c.device, a->buffer, nullptr);
        delete a;
        fail(out_of_memory, std::string(what) + ": out of host memory");
        return nullptr;
    }
    if (types.empty()) {
        vkDestroyBuffer(c.device, a->buffer, nullptr);
        delete a;
        fail(out_of_memory, std::string(what) + ": no memory type with a heap large enough");
        return nullptr;
    }
    // Each buffer is one VkDeviceMemory allocation, and the device caps how
    // many may be live at once. The last slot is kept for a staging buffer,
    // so a transfer to or from an existing buffer still works when containers
    // hold all the others (one staging buffer is live at a time: the mutex).
    const std::uint32_t cap = c.props.limits.maxMemoryAllocationCount;
    const std::uint32_t limit = kind == role::staging ? cap : cap - 1;
    if (c.live_allocations >= limit) {
        vkDestroyBuffer(c.device, a->buffer, nullptr);
        delete a;
        fail(out_of_memory, std::string(what) + ": the device allows only " + std::to_string(cap) +
                    " live allocations, one of them kept for transfers");
        return nullptr;
    }
    // A heap can be full while another compatible one has room, so on
    // running out the next memory type is tried, best first.
    VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    std::uint32_t type = types.front();
    const bool injected_oom = take_fault(fault_allocate_memory);   // every type runs out
    for (std::uint32_t t : types) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = t;
        r = injected_oom ? VK_ERROR_OUT_OF_DEVICE_MEMORY : vkAllocateMemory(c.device, &mai, nullptr, &a->memory);
        if (r == VK_SUCCESS) { type = t; break; }
        if (r != VK_ERROR_OUT_OF_DEVICE_MEMORY && r != VK_ERROR_OUT_OF_HOST_MEMORY) break;
    }
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(c.device, a->buffer, nullptr);
        delete a;
        fail_vk(r, (std::string(what) + ": vkAllocateMemory").c_str());
        return nullptr;
    }
    ++c.live_allocations;
    if (const VkResult br = vkBindBufferMemory(c.device, a->buffer, a->memory, 0); br != VK_SUCCESS) {
        vkDestroyBuffer(c.device, a->buffer, nullptr);
        vkFreeMemory(c.device, a->memory, nullptr);
        --c.live_allocations;
        delete a;
        fail_vk(br, (std::string(what) + ": vkBindBufferMemory").c_str());
        return nullptr;
    }
    const auto flags = c.memory.memoryTypes[type].propertyFlags;
    const bool map = shared || map_device_memory.load(std::memory_order_relaxed);
    VkResult map_result = VK_SUCCESS;
    if (map && (flags & host_mappable) == host_mappable &&
        (map_result = vkMapMemory(c.device, a->memory, 0, VK_WHOLE_SIZE, 0, &a->mapped)) != VK_SUCCESS) {
        a->mapped = nullptr;
        if (shared) {
            vkDestroyBuffer(c.device, a->buffer, nullptr);
            vkFreeMemory(c.device, a->memory, nullptr);
            --c.live_allocations;
            delete a;
            fail_vk(map_result, (std::string(what) + ": vkMapMemory").c_str());
            return nullptr;
        }
    }
    return a;
}

/// Frees a buffer and its memory. The backend is disabled only by
/// VK_ERROR_DEVICE_LOST (a wait that cannot establish completion aborts, see
/// wait_fence_locked), and Vulkan treats a lost device's resources as no longer in
/// use, so freeing is safe then too.
// Streams (#1136): while a stream's call runs, its frees wait for the
// stream's wait(), since its recorded work may still use the buffer.
thread_local std::vector<allocation*>* deferred_frees = nullptr;
int current_stream_wait() noexcept;   // < 0: completion not established; submits the current stream's work and waits for it

void release(allocation* a) {
    if (a == nullptr) return;
    auto& c = ctx();
    if (deferred_frees != nullptr) {
        try {
            deferred_frees->push_back(a);
            return;
        } catch (...) {   // no room to defer it: wait for the stream's work, which may use it
            // A wait that threw has not established that the GPU is done
            // with the buffer: leak it rather than free memory in use.
            if (current_stream_wait() < 0) return;
        }
    }
    if (a->mapped != nullptr) vkUnmapMemory(c.device, a->memory);
    vkDestroyBuffer(c.device, a->buffer, nullptr);
    vkFreeMemory(c.device, a->memory, nullptr);
    --c.live_allocations;
    delete a;
}

/// Orders every earlier transfer and shader write before every later transfer,
/// shader access and host read.
void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                       VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

/// Profiling (mtl5_vulkan_profile): the GPU's time in each dispatch, from
/// timestamps written before and after it, and the host's time in the
/// factorizations' panels and waits. All of it is under the mutex. Off, no
/// timestamp is written and no clock read.
///
/// Both timestamps are written at the bottom of the pipe: the first when the
/// commands before the dispatch are done, which a full barrier makes the
/// moment it can start, and the second when it is done. A dispatch that
/// starts a submission starts when that submission does, so the time the GPU
/// waits for the host is in no dispatch.
bool profiling = false;
/// The part of a factorization being recorded (enum phase below), for the
/// dispatches' totals: phase_call outside one.
int current_phase = 0;
// profile_kernels is vulkan_profile::kernels (vulkan_runtime.hpp), kept equal by hand.
constexpr int profile_kernels = 21, profile_phases = 5, profile_host_timers = 5;
double      gpu_ms[profile_phases][profile_kernels]     = {};
std::size_t dispatch_count[profile_phases][profile_kernels] = {};
double      host_ms[profile_host_timers]                 = {};

/// The phases (the first index of gpu_ms): see mtl5_vulkan_profile.
enum phase : int { phase_call = 0, phase_lead = 1, phase_first = 2, phase_second = 3, phase_tail = 4 };
/// The host's timers (host_ms): see mtl5_vulkan_profile.
enum host_timer : int { host_panel = 0, host_wait_first = 1, host_wait_second = 2, host_wait_other = 3,
                        host_factorization = 4 };

/// Makes `p` the phase for its scope.
struct phase_scope {
    int previous;
    explicit phase_scope(int p) : previous(current_phase) { current_phase = p; }
    ~phase_scope() { current_phase = previous; }
    phase_scope(const phase_scope&) = delete;
    phase_scope& operator=(const phase_scope&) = delete;
};

/// Adds the time of its scope to host_ms[which], when profiling.
struct host_scope {
    int which;
    bool on = profiling;
    std::chrono::steady_clock::time_point start = on ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
    explicit host_scope(int w) : which(w) {}
    ~host_scope() {
        if (on)
            host_ms[which] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    host_scope(const host_scope&) = delete;
    host_scope& operator=(const host_scope&) = delete;
};

/// The kernel a pipeline runs, the second index of gpu_ms: 0 sgemm.comp
/// (its split build and sgemm_sum.comp among them, #1222),
/// 1 sgemm_staged.comp, 2 sgemv.comp (either variant), 3 saxpy2d.comp, 4 srowperm.comp,
/// 5 strsm.comp, 6 srowreduce.comp, 7 srowsoftmax.comp, 8 srownorm.comp,
/// 9 sepilogue.comp, 10 sblockgemv.comp, 11 sblockgemm.comp, 12 sblockgather.comp,
/// 13 srope.comp, 14 skvappend.comp, 15 sattention.comp, 16 sgemmfew.comp,
/// 17 spixelshuffle.comp, 18 saddrows.comp (either variant), 19 sblockgather.comp
/// with ADD_ROWS (either variant), 20 sattention.comp with SELF.
int kernel_of(VkPipeline pipeline);

/// Adds the time between two timestamps to the totals of `kernel` in `ph`.
void add_dispatch_time(int ph, int kernel, std::uint64_t t0, std::uint64_t t1);

/// Makes the commands after it wait until a timestamp written before it has
/// been written: a timestamp at the bottom of the pipe does not hold back a
/// dispatch that follows it, which could then start before its time does.
void after_timestamp(VkCommandBuffer cb) {
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 0, nullptr);
}

/// Wait for the submitted work. The calls are synchronous: when one returns,
/// the GPU no longer touches its buffers, and the host may use shared memory
/// again. A wait that fails for lack of memory has not established that, so
/// it is retried, then the whole device is waited for. A lost device runs
/// nothing more (its work is complete or abandoned), so that is an ordinary
/// error, after which the backend is disabled. If neither wait establishes
/// completion, returning would hand the caller shared memory the GPU may
/// still write: that is reported and the process aborted.
int wait_fence_locked(VkFence fence, const char* what) {
    auto& c = ctx();
    // First poll the fence for up to fence_poll_us (see there). Anything but
    // done or not yet done leaves the outcome to the blocking wait below.
    if (const std::size_t poll = fence_poll_us.load(); poll != 0) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(poll);
        for (;;) {
            const VkResult st = vkGetFenceStatus(c.device, fence);
            if (st == VK_SUCCESS) return 0;
            if (st != VK_NOT_READY || std::chrono::steady_clock::now() >= until) break;
            std::this_thread::yield();
        }
    }
    VkResult w = VK_SUCCESS;
    for (int attempt = 0; attempt < 3; ++attempt) {
        w = vkWaitForFences(c.device, 1, &fence, VK_TRUE, std::numeric_limits<std::uint64_t>::max());
        if (w == VK_SUCCESS) return 0;
        if (w == VK_ERROR_DEVICE_LOST) {
            mark_lost(what, w);
            return fail_vk(w, what);
        }
    }
    const VkResult idle = vkDeviceWaitIdle(c.device);
    if (idle == VK_SUCCESS) return 0;
    if (idle == VK_ERROR_DEVICE_LOST) {
        mark_lost(what, idle);
        return fail_vk(idle, what);
    }
    std::fprintf(stderr,
                 "MTL5 Vulkan backend: %s: cannot establish that the GPU finished (vkWaitForFences %d, "
                 "vkDeviceWaitIdle %d); aborting rather than return memory it may still write\n",
                 what, static_cast<int>(w), static_cast<int>(idle));
    std::abort();
}

/// Submit the recorded command buffer `cb`, to signal `fence`. The caller
/// holds the mutex. The submission is made unless fault site 4 is armed and
/// `fence` is not the context's (a recorder's submission), for tests.
int queue_submit_locked(VkCommandBuffer cb, VkFence fence, const char* what, VkSemaphore wait = VK_NULL_HANDLE) {
    auto& c = ctx();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cb;
#if defined(VK_KHR_timeline_semaphore)
    // A timeline wait (the test gate): for value 1, at the stages the
    // command buffer's first barrier waits in.
    const std::uint64_t                  wait_value = 1;
    const VkPipelineStageFlags           wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkTimelineSemaphoreSubmitInfoKHR     tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    if (wait != VK_NULL_HANDLE) {
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues    = &wait_value;
        si.pNext                    = &tsi;
        si.waitSemaphoreCount       = 1;
        si.pWaitSemaphores          = &wait;
        si.pWaitDstStageMask        = &wait_stage;
    }
#else
    (void)wait;
#endif
    // VK_ERROR_UNKNOWN (-13), as for fault site 2; site 5 reports a lost
    // device instead of submitting.
    const VkResult r = fence != c.fence && take_fault(fault_batch_submit) ? static_cast<VkResult>(-13)
                     : take_fault(fault_device_lost)                      ? VK_ERROR_DEVICE_LOST
                                                                          : vkQueueSubmit(c.queue, 1, &si, fence);
    if (r == VK_SUCCESS) {
        queue_submissions.fetch_add(1);
        return 0;
    }
    if (r == VK_ERROR_DEVICE_LOST) {
        // Vulkan treats this result like success for whether the work is
        // pending: wait until the device is idle (or lost) before anything
        // it may use is freed or handed back, as wait_fence_locked does. The
        // wait comes first, and nothing before it can throw.
        const VkResult idle = vkDeviceWaitIdle(c.device);
        mark_lost(what, r);
        if (idle != VK_SUCCESS && idle != VK_ERROR_DEVICE_LOST) {
            std::fprintf(stderr,
                         "MTL5 Vulkan backend: %s: the device was lost at submission and cannot be "
                         "waited for (vkDeviceWaitIdle %d); aborting\n",
                         what, static_cast<int>(idle));
            std::abort();
        }
    }
    return fail_vk(r, what);
}

/// Record the commands `record` encodes, submit them and wait. The caller
/// holds the context's mutex. Host writes before the submission are visible
/// to the device (vkQueueSubmit makes them so); the closing barrier makes the
/// device's writes visible to the host after the fence.
// The calling thread's current stream (#1136), and the command buffer a
// stream records its next command into (defined with the streams below).
struct stream_impl;
thread_local stream_impl* current_stream = nullptr;
int stream_command(VkCommandBuffer& cb, const char* what);

template <typename Record>
int submit(const char* what, Record&& record) {
    auto& c = ctx();
    if (c.lost.load()) return not_ready(what);
    if (current_stream != nullptr) {   // on a stream: recorded, submitted at the call's end, waited for by wait()
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (int rc = stream_command(cb, what); rc != 0) return rc;
        record(cb);
        full_barrier(cb);
        return 0;
    }
    ++off_stream_submissions;
    // The fence is reset before each submission, and the submission is not
    // made if the reset fails: vkQueueSubmit needs an unsignaled fence.
    // VK_ERROR_UNKNOWN is -13; spelled as its value, since headers before
    // 1.2.131 do not name it.
    const VkResult reset = take_fault(fault_reset_fences) ? static_cast<VkResult>(-13)
                                                          : vkResetFences(c.device, 1, &c.fence);
    if (reset != VK_SUCCESS) return fail_vk(reset, what);
    if (VkResult r = vkResetCommandBuffer(c.cmd, 0); r != VK_SUCCESS) return fail_vk(r, what);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (VkResult r = vkBeginCommandBuffer(c.cmd, &begin); r != VK_SUCCESS) return fail_vk(r, what);
    record(c.cmd);
    full_barrier(c.cmd);
    if (VkResult r = vkEndCommandBuffer(c.cmd); r != VK_SUCCESS) return fail_vk(r, what);
    if (int rc = queue_submit_locked(c.cmd, c.fence, what); rc != 0) return rc;
    return wait_fence_locked(c.fence, what);
}

/// Owns an allocation and releases it on every path: a staging buffer for one
/// transfer, or a new buffer until it is handed to the caller (set a to
/// nullptr to hand it over).
struct allocation_owner {
    allocation* a;
    ~allocation_owner() { release(a); }
};

/// Records dispatches into command buffers and submits them in a few
/// submissions, for the factorizations, which would otherwise make one
/// submission (and wait for it) per dispatch: about 0.35 ms each on the
/// Adreno 623, and dozens of them per panel. While a recorder is `recording`,
/// dispatch_locked records into it instead of submitting, and follows each
/// dispatch with a full barrier, so every command sees the results of those
/// before it. The barriers also order the submissions after one another,
/// since a barrier's scopes span all commands in submission order.
///
/// A submission ends when the next dispatch would take its work past the
/// dispatch budget (dispatch_budget_flops: the time a driver allows one job),
/// or at submit(). Submitted work runs while the host goes on; wait() waits for
/// all of it. The destructor waits for whatever was submitted before it
/// frees the command buffers, fences and descriptor pools, on every path, so
/// the buffers the work uses may be freed after it. The caller holds the mutex
/// for the recorder's whole life.
struct recorder {
    /// Room for one more handle before a Vulkan object is created, so the
    /// push_back after it cannot throw and leak the object; geometrically.
    template <typename T>
    static void room_for_one(std::vector<T>& v) {
        if (v.size() == v.capacity()) v.reserve(2 * v.size() + 8);
    }

    const char*                   what;
    std::vector<VkCommandBuffer>  cbs;      // cbs[i] signals fences[i]
    std::vector<VkFence>          fences;
    std::vector<VkDescriptorPool> pools;
    std::uint32_t                 pool_used = 0;   // sets taken from pools.back()
    std::size_t                   submitted = 0;   // cbs[0, submitted) were submitted
    std::size_t                   waited    = 0;   // and [0, waited) have completed
    bool                          open      = false;   // cbs.back() is recording
    bool                          broken    = false;   // a submission failed: nothing more is recorded
    VkSemaphore                   wait_semaphore = VK_NULL_HANDLE;   // the next submission waits for it (value 1)
    bool                          on_stream = false;   // a stream's, which off_stream_submissions leaves out
    double                        flops     = 0;       // in the open command buffer
    // Profiling: pools of query_slots timestamps, two per dispatch, and the
    // dispatches they time, read when wait() has waited for all of them.
    static constexpr std::uint32_t query_slots = 128;
    struct timed { std::uint32_t pool, slot; int phase, kernel; };
    std::vector<VkQueryPool>      queries;
    std::vector<timed>            dispatches;   // pending
    std::size_t                   next_query = 0;   // the next free pair, over all pools
    std::size_t                   timed_before_open = 0;   // dispatches timed before the open command buffer

    explicit recorder(const char* w) : what(w) {}
    recorder(const recorder&) = delete;
    recorder& operator=(const recorder&) = delete;

    ~recorder() {
        auto& c = ctx();
        if (open) vkEndCommandBuffer(cbs.back());   // never submitted; may be freed recording or ended
        // Nothing submitted may still run when its buffers are freed:
        // wait_fence_locked returns only once the work is complete, the
        // device lost, or else aborts.
        // A device lost meanwhile is recorded before the message is built,
        // which may fail to allocate: the remaining waits still run.
        for (; waited < submitted; ++waited) {
            try {
                wait_fence_locked(fences[waited], what);
            } catch (...) {
            }
        }
        if (!cbs.empty()) vkFreeCommandBuffers(c.device, c.pool, static_cast<std::uint32_t>(cbs.size()), cbs.data());
        for (VkFence f : fences) vkDestroyFence(c.device, f, nullptr);
        for (VkDescriptorPool p : pools) vkDestroyDescriptorPool(c.device, p, nullptr);
        for (VkQueryPool q : queries) vkDestroyQueryPool(c.device, q, nullptr);
    }

    /// When profiling: the timestamps around a dispatch of `pipeline`, recorded
    /// into the open command buffer by begin_timing before it and end_timing
    /// after. A pool is reset in the command buffer that first takes a pair
    /// from it, after wait() has read what it held.
    int begin_timing(VkPipeline pipeline) {
        if (!profiling) return 0;
        auto& c = ctx();
        const std::uint32_t pairs = query_slots / 2;
        const std::size_t   p = next_query / pairs;
        const std::uint32_t slot = static_cast<std::uint32_t>(next_query % pairs) * 2;
        if (p == queries.size()) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qpi.queryCount = query_slots;
            room_for_one(queries);
            VkQueryPool q = VK_NULL_HANDLE;
            if (VkResult r = vkCreateQueryPool(c.device, &qpi, nullptr, &q); r != VK_SUCCESS) return fail_vk(r, what);
            queries.push_back(q);   // room made: cannot throw
        }
        room_for_one(dispatches);
        if (slot == 0) vkCmdResetQueryPool(cb(), queries[p], 0, query_slots);
        dispatches.push_back({static_cast<std::uint32_t>(p), slot, current_phase, kernel_of(pipeline)});
        ++next_query;
        vkCmdWriteTimestamp(cb(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries[p], slot);
        after_timestamp(cb());
        return 0;
    }
    void end_timing() {
        if (!profiling) return;
        const timed& d = dispatches.back();
        vkCmdWriteTimestamp(cb(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries[d.pool], d.slot + 1);
    }

    /// Adds the timed dispatches to the totals, once all are complete.
    int read_timings() {
        auto& c = ctx();
        for (const timed& d : dispatches) {
            std::uint64_t t[2] = {};
            if (VkResult r = vkGetQueryPoolResults(c.device, queries[d.pool], d.slot, 2, sizeof t, t, sizeof t[0],
                                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                r != VK_SUCCESS) {
                if (r == VK_ERROR_DEVICE_LOST) mark_lost(what, r);
                return fail_vk(r, what);
            }
            add_dispatch_time(d.phase, d.kernel, t[0], t[1]);
        }
        dispatches.clear();
        next_query = 0;   // the pools are reset as they are taken again
        return 0;
    }

    /// Make room for a dispatch of `work` FLOPs (0 for one whose time does
    /// not matter): submit the open command buffer if the dispatch would take
    /// it past the budget, and open one if none is.
    int reserve(double work) {
        if (broken) return fail(vulkan_error, std::string(what) + ": an earlier submission failed");
        if (ctx().lost.load()) return not_ready(what);
        if (open && flops > 0 && !(flops + work <= dispatch_budget_flops.load()))
            if (int rc = submit(); rc != 0) return rc;
        if (!open) {
            auto& c = ctx();
            room_for_one(cbs);
            room_for_one(fences);
            VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cba.commandPool        = c.pool;
            cba.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cba.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            if (VkResult r = vkAllocateCommandBuffers(c.device, &cba, &cb); r != VK_SUCCESS) return fail_vk(r, what);
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence f = VK_NULL_HANDLE;
            if (VkResult r = vkCreateFence(c.device, &fci, nullptr, &f); r != VK_SUCCESS) {
                vkFreeCommandBuffers(c.device, c.pool, 1, &cb);
                return fail_vk(r, what);
            }
            cbs.push_back(cb);       // reserved: cannot throw
            fences.push_back(f);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (VkResult r = vkBeginCommandBuffer(cb, &begin); r != VK_SUCCESS) {
                // Not kept: a later submission would count its fence, which
                // nothing signals, among those its waits wait for.
                cbs.pop_back();
                fences.pop_back();
                vkDestroyFence(c.device, f, nullptr);
                vkFreeCommandBuffers(c.device, c.pool, 1, &cb);
                return fail_vk(r, what);
            }
            open              = true;
            flops             = 0;
            timed_before_open = dispatches.size();
        }
        flops += work;
        return 0;
    }

    VkCommandBuffer cb() const { return cbs.back(); }

    /// A descriptor set for one dispatch, from pools of 64 sets, freed with
    /// the recorder: a set may not change while a submission uses it. A pool
    /// is asked only for the sets it still has: Vulkan 1.0 without
    /// VK_KHR_maintenance1 does not allow asking a full one.
    int descriptor_set(VkDescriptorSet& set) {
        auto& c = ctx();
        constexpr std::uint32_t sets = 64;
        if (pools.empty() || pool_used == sets) {
            VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * sets};
            VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpi.maxSets       = sets;
            dpi.poolSizeCount = 1;
            dpi.pPoolSizes    = &size;
            room_for_one(pools);
            VkDescriptorPool pool = VK_NULL_HANDLE;
            if (VkResult r = vkCreateDescriptorPool(c.device, &dpi, nullptr, &pool); r != VK_SUCCESS)
                return fail_vk(r, what);
            pools.push_back(pool);   // room made: cannot throw
            pool_used = 0;
        }
        VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsa.descriptorPool     = pools.back();
        dsa.descriptorSetCount = 1;
        dsa.pSetLayouts        = &c.set_layout;
        if (VkResult r = vkAllocateDescriptorSets(c.device, &dsa, &set); r != VK_SUCCESS) return fail_vk(r, what);
        ++pool_used;
        return 0;
    }

    /// Submit the open command buffer, if any, without waiting for it.
    int submit() {
        if (!open) return 0;
        const VkSemaphore wait = std::exchange(wait_semaphore, VK_NULL_HANDLE);
        if (ctx().lost.load()) return not_ready(what);
        open = false;
        broken = true;   // until the submission is made
        // Should it fail, the command buffer's timestamps are never written,
        // and wait() must not read them: Vulkan forbids reading a query that
        // was not written, and VK_QUERY_RESULT_WAIT_BIT could wait forever.
        // Dropped on every path but success, a throw while a message is
        // built included; shrinking allocates nothing.
        struct unsubmitted {
            recorder& r;
            bool      armed = true;
            ~unsubmitted() {
                if (armed) r.dispatches.resize(r.timed_before_open);
            }
        } undo{*this};
        if (VkResult r = vkEndCommandBuffer(cbs.back()); r != VK_SUCCESS) return fail_vk(r, what);
        if (int rc = queue_submit_locked(cbs.back(), fences.back(), what, wait); rc != 0) return rc;
        undo.armed = false;
        if (!on_stream) ++off_stream_submissions;
        broken = false;
        submitted = cbs.size();
        return 0;
    }

    /// Submit the open command buffer and wait for everything submitted,
    /// also when that submission fails: the earlier submissions may still
    /// use buffers the caller frees once this returns.
    int wait() {
        // A submission whose message could not be built has still failed,
        // and the earlier submissions must still be waited for.
        int submit_rc = 0;
        try {
            submit_rc = submit();
        } catch (...) {
            submit_rc = vulkan_error;
            last_error.clear();   // not an earlier call's message
        }
        // The submission's own diagnostics, which a failed wait below would
        // replace: moved out (no allocation) and back for the code returned.
        std::string submit_error = submit_rc != 0 ? std::move(last_error) : std::string();
        const auto  submit_failed = [&] {
            last_error = std::move(submit_error);
            last_code  = submit_rc;
            return submit_rc;
        };
        for (; waited < submitted; ++waited)
            if (int rc = wait_fence_locked(fences[waited], what); rc != 0) {
                ++waited;   // complete or lost: not waited for again
                return submit_rc != 0 ? submit_failed() : rc;
            }
        if (submit_rc != 0) return submit_failed();
        return dispatches.empty() ? 0 : read_timings();
    }
};

/// The recorder that dispatch_locked records into, if any (under the mutex).
recorder* recording = nullptr;

/// Makes `r` the recorder for its scope.
struct recording_scope {
    explicit recording_scope(recorder& r) { recording = &r; }
    ~recording_scope() { recording = nullptr; }
    recording_scope(const recording_scope&) = delete;
    recording_scope& operator=(const recording_scope&) = delete;
};

// ---- Streams (#1136) ---------------------------------------------------
//
// A stream is a recorder of its own that outlives the calls made on it.
// While a stream is the calling thread's current one (enter/leave), its
// calls record their dispatches and copies into it, as the factorizations
// record into theirs; leave() submits what a call recorded, and wait() waits
// for all of it. The backend has one queue, so the streams' submissions run
// in submission order on it, after one another: a stream's work may wait
// for another's. Frees wait for wait(): a recorded command may still use the
// buffer. A call that reads or writes memory from the host first waits for
// the stream (host_section).

/// A gate of mtl5_vulkan_stream_hold: its timeline semaphore, and whether
/// mtl5_vulkan_stream_release has finished signaling it. The stream's wait()
/// destroys the semaphore only once the releasing thread is done with it.
struct stream_gate {
    VkSemaphore       semaphore = VK_NULL_HANDLE;
    std::atomic<bool> set{false};
};

struct stream_impl {
    std::unique_ptr<recorder> rec;
    std::vector<allocation*>  pending;   // freed by wait()
    // The gates, destroyed by wait(); each at a stable address,
    // which mtl5_vulkan_stream_hold hands out.
    std::vector<std::unique_ptr<stream_gate>> gates;
    std::size_t               commands = 0;   // recorded, for tests
    int                       error    = 0;   // a failed submission at leave(), reported by wait()
    std::string               error_message;
};

/// The recorder dispatch_locked records into: a factorization's, else the
/// current stream's, else none (it submits and waits).
recorder* active_recorder() {
    if (recording != nullptr) return recording;
    return current_stream != nullptr ? current_stream->rec.get() : nullptr;
}

int stream_command(VkCommandBuffer& cb, const char*) {
    if (int rc = current_stream->rec->reserve(0); rc != 0) return rc;   // its message says why
    ++current_stream->commands;
    cb = current_stream->rec->cb();
    return 0;
}

/// Waits for everything recorded on s, then frees what waited for it and,
/// unless the stream is being destroyed, starts a new recorder. The caller
/// holds the mutex.
int drain_locked(stream_impl& s, bool destroying = false) {
    // The next recorder first: should it not be made, the stream is as it
    // was, for a later wait. Destruction makes none, so it always frees.
    std::unique_ptr<recorder> fresh;
    if (!destroying) {
        try {
            fresh = std::make_unique<recorder>("stream::wait");
        } catch (const std::bad_alloc&) {
            // No recorder to take the old one's place: it stays, with the
            // frees and gates, for a later wait. Its work is waited for now
            // all the same, since the caller may free the operands once this
            // returns.
            try {
                (void)s.rec->wait();
            } catch (...) {   // a message that could not be built
            }
            return fail(vulkan_error, "stream::wait: out of host memory");
        }
        fresh->on_stream = true;
    }
    // The frees below are this wait's own, even inside the stream's scope.
    struct no_deferral {
        std::vector<allocation*>* saved = deferred_frees;
        no_deferral() { deferred_frees = nullptr; }
        ~no_deferral() { deferred_frees = saved; }
    } const suspended;
    // On every path, a throw while a message is built included: the old
    // recorder waits for its work and goes, then the buffers and events
    // that waited for it are freed, and the new recorder takes its place.
    // None of this allocates or throws.
    struct cleanup {
        stream_impl&               s;
        std::unique_ptr<recorder>& fresh;
        ~cleanup() {
            s.error = 0;
            s.rec.reset();   // its destructor waits for anything still submitted
            for (allocation* a : s.pending) release(a);
            s.pending.clear();
            for (auto& g : s.gates) {
                // Its work is complete, so the semaphore is signaled, though
                // the releasing thread may still be inside vkSignalSemaphore.
                while (!g->set.load(std::memory_order_acquire) && !ctx().lost.load()) std::this_thread::yield();
                if (g->set.load(std::memory_order_acquire))
                    vkDestroySemaphore(ctx().device, g->semaphore, nullptr);
                else
                    (void)g.release();   // lost, and not yet released: the thread may still use it
            }
            s.gates.clear();
            s.rec = std::move(fresh);
        }
    } const done{s, fresh};
    int rc = s.rec->wait();
    if (rc == 0 && s.error != 0) {
        rc         = s.error;
        last_code  = rc;
        last_error = s.error_message.empty() ? std::string("stream::wait: a free inside the stream could not wait for its work")
                                             : s.error_message;
    }
    return rc;
}

/// For a free that could not be deferred: waits for the current stream's
/// work. A failure is kept for the stream's wait() to report, without
/// throwing, since release runs from destructors.
int current_stream_wait() noexcept {
    stream_impl& s  = *current_stream;
    int          rc = 0;
    try {
        rc = s.rec->wait();
    } catch (...) {   // a message that could not be built, perhaps before a wait
        // Completion is unknown, and a failed submission may be behind the
        // throw: the stream's wait() reports it. Clearing allocates nothing.
        if (s.error == 0) {
            s.error = vulkan_error;
            s.error_message.clear();
        }
        return -1;
    }
    if (rc != 0 && s.error == 0) {
        s.error = rc;
        try {
            s.error_message = last_error;
        } catch (...) {   // the code alone, then
            s.error_message.clear();
        }
    }
    return rc;
}

/// Inside a stream's call: waits for the stream, then runs the rest of the
/// call as without one. The caller holds the mutex.
struct host_section {
    stream_impl*               saved;
    std::vector<allocation*>*  saved_frees;
    int                        rc = 0;
    host_section() : saved(current_stream), saved_frees(deferred_frees) {
        if (saved != nullptr) {
            deferred_frees = nullptr;
            try {
                rc = drain_locked(*saved);
            } catch (...) {   // the destructor will not run: the stream keeps deferring
                deferred_frees = saved_frees;
                throw;
            }
            current_stream = nullptr;
        }
    }
    ~host_section() {
        current_stream = saved;
        deferred_frees = saved_frees;
    }
    host_section(const host_section&)            = delete;
    host_section& operator=(const host_section&) = delete;
};

/// The recorder of a call that records several dispatches and waits once
/// (the long-row operations, sgemm_many): a local one, waited for by wait(),
/// or on a stream the stream's, which wait() leaves to the stream's wait.
struct batch {
    std::unique_ptr<recorder> local;
    recorder*                 rec;
    explicit batch(const char* what) {
        if (current_stream != nullptr) {
            rec = current_stream->rec.get();
        } else {
            local = std::make_unique<recorder>(what);
            rec   = local.get();
        }
        recording = rec;
    }
    ~batch() { recording = nullptr; }
    int wait() { return local != nullptr ? local->wait() : 0; }
    batch(const batch&)            = delete;
    batch& operator=(const batch&) = delete;
};

/// Copy `bytes` bytes between host memory and a buffer, through a mapped
/// address when there is one, else through a host-visible staging buffer.
/// The caller holds the mutex.
int write_locked(allocation* dst, std::size_t off, const void* src, std::size_t bytes, const char* what) {
    if (bytes == 0) return 0;
    // On a stream the bytes are staged now and copied in order, even into
    // mapped memory, which earlier work on the stream may still use.
    if (dst->mapped != nullptr && current_stream == nullptr) {
        std::memcpy(static_cast<unsigned char*>(dst->mapped) + off, src, bytes);
        return 0;
    }
    allocation* staging = new_allocation(bytes, role::staging, what);
    if (staging == nullptr) return last_code;
    const allocation_owner owner{staging};
    std::memcpy(staging->mapped, src, bytes);
    return submit(what, [&](VkCommandBuffer cb) {
        VkBufferCopy region{0, off, bytes};
        vkCmdCopyBuffer(cb, staging->buffer, dst->buffer, 1, &region);
    });
}

int read_locked(const allocation* src, std::size_t off, void* dst, std::size_t bytes, const char* what) {
    if (bytes == 0) return 0;
    if (src->mapped != nullptr) {
        std::memcpy(dst, static_cast<const unsigned char*>(src->mapped) + off, bytes);
        return 0;
    }
    allocation* staging = new_allocation(bytes, role::staging, what);
    if (staging == nullptr) return last_code;
    const allocation_owner owner{staging};
    const int rc = submit(what, [&](VkCommandBuffer cb) {
        VkBufferCopy region{off, 0, bytes};
        vkCmdCopyBuffer(cb, src->buffer, staging->buffer, 1, &region);
    });
    if (rc == 0) std::memcpy(dst, staging->mapped, bytes);
    return rc;
}

/// Zero `bytes` bytes at `off`. vkCmdFillBuffer needs four-byte offsets and
/// sizes; vkCmdCopyBuffer does not, so an unaligned range is written from a
/// staging buffer of zeros and the bytes around it are left alone.
int zero_locked(allocation* a, std::size_t off, std::size_t bytes, const char* what) {
    if (bytes == 0) return 0;
    if (a->mapped != nullptr && current_stream == nullptr) {   // on a stream: filled in order
        std::memset(static_cast<unsigned char*>(a->mapped) + off, 0, bytes);
        return 0;
    }
    if (off % 4 == 0 && bytes % 4 == 0)
        return submit(what, [&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, a->buffer, off, bytes, 0); });
    const std::string zeros(bytes, '\0');
    return write_locked(a, off, zeros.data(), bytes, what);
}

/// Whether every value fits the shaders' 32-bit push constants.
bool fits_u32(std::initializer_list<std::size_t> values) {
    for (std::size_t v : values)
        if (v > std::numeric_limits<std::uint32_t>::max()) return false;
    return true;
}

/// A matrix operand as the shaders address it: element (i, j) is element
/// off + i * rs + j * cs of the allocation's buffer, counted in floats.
struct strided {
    const allocation* a;
    std::size_t       off, rs, cs;
};

/// Where a binding of the elements from `lo` on starts, in bytes: lo rounded
/// down to the device's minStorageBufferOffsetAlignment.
std::size_t binding_base(std::size_t lo) {
    const std::size_t align =
        std::max<std::size_t>(static_cast<std::size_t>(ctx().props.limits.minStorageBufferOffsetAlignment), 4);
    return lo * sizeof(float) / align * align;
}

/// The bytes a binding of the elements [lo, hi) of a buffer covers.
std::size_t bound_bytes(std::size_t lo, std::size_t hi) { return hi * sizeof(float) - binding_base(lo); }

/// One operand of a dispatch: its buffer, the elements [lo, hi) the shader
/// may touch, and the push-constant word that holds its element offset
/// (nullptr for a binding that repeats another's, or none).
struct operand {
    const allocation* a;
    std::size_t       lo, hi;
    std::uint32_t*    off;
};

/// The operand of the rows x cols block of s, whose element offset is the
/// push-constant word *off.
operand operand_of(const strided& s, std::size_t rows, std::size_t cols, std::uint32_t* off) {
    return {s.a, s.off, s.off + (rows - 1) * s.rs + (cols - 1) * s.cs + 1, off};
}

/// Bind three operands and dispatch groups_x x groups_y x groups_z workgroups. Each
/// binding covers the operand's range, from binding_base(lo), not its whole
/// buffer, and the operand's offset word in `push` is made relative to it
/// (#1104): a small block at an offset in a buffer larger than
/// maxStorageBufferRange (128 MiB on the Adreno 623) was refused. The caller
/// holds the mutex.
int dispatch_locked(VkPipeline pipeline, VkPipelineLayout layout, const operand (&ops)[3],
                    const void* push, std::uint32_t push_bytes, std::uint32_t groups_x, std::uint32_t groups_y,
                    const char* what, double flops = 0, const operand* binding3 = nullptr,
                    std::uint32_t groups_z = 1) {
    auto& c = ctx();
    // Binding 3 is the result again (see the descriptor set layout in init),
    // or a fourth operand, binding3, for a shader that reads one more input
    // (the row norms' beta, #1121).
    operand all[4] = {ops[0], ops[1], ops[2], ops[2]};
    all[3].off = nullptr;   // the result's offset word is rebased once, for binding 2
    if (binding3 != nullptr) all[3] = *binding3;
    VkDeviceSize base[4], range[4];
    for (std::size_t i = 0; i < 4; ++i) {
        const operand& o = all[i];
        if (o.a == nullptr) return fail(unsupported, std::string(what) + ": an operand names no buffer");
        if (o.hi <= o.lo || o.hi > o.a->size / sizeof(float))
            return fail(unsupported, std::string(what) + ": an operand's elements lie outside its buffer");
        base[i]  = binding_base(o.lo);
        range[i] = bound_bytes(o.lo, o.hi);
        if (range[i] > c.props.limits.maxStorageBufferRange)
            return fail(unsupported, std::string(what) + ": an operand's range (" + std::to_string(range[i]) +
                               " bytes) exceeds the device's maxStorageBufferRange (" +
                               std::to_string(c.props.limits.maxStorageBufferRange) + ")");
    }
    for (std::size_t i = 0; i < 4; ++i)
        if (all[i].off != nullptr) *all[i].off -= static_cast<std::uint32_t>(base[i] / sizeof(float));
    auto bind = [&](VkDescriptorSet set) {
        VkDescriptorBufferInfo info[4];
        VkWriteDescriptorSet writes[4];
        for (std::uint32_t i = 0; i < 4; ++i) {
            info[i]   = {all[i].a->buffer, base[i], range[i]};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet          = set;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &info[i];
        }
        vkUpdateDescriptorSets(c.device, 4, writes, 0, nullptr);
    };
    auto record = [&](VkCommandBuffer cb, VkDescriptorSet set) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        vkCmdDispatch(cb, groups_x, groups_y, groups_z);
    };
    if (recorder* into = active_recorder(); into != nullptr) {
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (int rc = into->reserve(flops); rc != 0) return rc;
        if (int rc = into->descriptor_set(set); rc != 0) return rc;
        bind(set);
        if (int rc = into->begin_timing(pipeline); rc != 0) return rc;
        record(into->cb(), set);
        into->end_timing();
        full_barrier(into->cb());
        if (current_stream != nullptr && into == current_stream->rec.get()) ++current_stream->commands;
        return 0;
    }
    VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsa.descriptorPool     = c.descriptors;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts        = &c.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (VkResult r = vkAllocateDescriptorSets(c.device, &dsa, &set); r != VK_SUCCESS) return fail_vk(r, what);
    // The pool holds one set: return it on every path, a throw included.
    struct set_owner {
        context& c;
        VkDescriptorSet s;
        ~set_owner() { vkFreeDescriptorSets(c.device, c.descriptors, 1, &s); }
    } owner{c, set};
    bind(set);
    if (!profiling) return submit(what, [&](VkCommandBuffer cb) { record(cb, set); });
    // call_queries exists: mtl5_vulkan_profile makes it before turning profiling on.
    const int rc = submit(what, [&](VkCommandBuffer cb) {
        vkCmdResetQueryPool(cb, c.call_queries, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.call_queries, 0);
        after_timestamp(cb);
        record(cb, set);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.call_queries, 1);
    });
    if (rc != 0) return rc;
    std::uint64_t t[2] = {};
    if (VkResult r = vkGetQueryPoolResults(c.device, c.call_queries, 0, 2, sizeof t, t, sizeof t[0],
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) mark_lost(what, r);
        return fail_vk(r, what);
    }
    add_dispatch_time(current_phase, kernel_of(pipeline), t[0], t[1]);
    return 0;
}

int kernel_of(VkPipeline pipeline) {
    const auto& c = ctx();
    for (int acc = 0; acc < 3; ++acc) {
        if (pipeline == c.gemm_pipeline[0][acc]) return 0;
        if (pipeline == c.gemm_pipeline[1][acc]) return 1;
    }
    if (pipeline == c.gemm_split_pipeline || pipeline == c.gemm_sum_pipeline) return 0;
    if (pipeline == c.gemv_pipeline || pipeline == c.gemvt_pipeline) return 2;
    if (pipeline == c.axpy_pipeline) return 3;
    if (pipeline == c.rowperm_pipeline) return 4;
    if (pipeline == c.rowreduce_pipeline || pipeline == c.rowreduce_split_pipeline) return 6;
    if (pipeline == c.rowsoftmax_pipeline || pipeline == c.rowsoftmax_inplace_pipeline ||
        pipeline == c.rowsoftmax_split_pipeline)
        return 7;
    if (pipeline == c.rownorm_pipeline || pipeline == c.rownorm_inplace_pipeline ||
        pipeline == c.rownorm_split_pipeline)
        return 8;
    if (pipeline == c.epilogue_pipeline) return 9;
    if (pipeline == c.blockgemv_pipeline) return 10;
    if (pipeline == c.blockgemm_pipeline) return 11;
    if (pipeline == c.blockgather_pipeline) return 12;
    if (pipeline == c.rope_pipeline) return 13;
    if (pipeline == c.kvappend_pipeline) return 14;
    if (pipeline == c.attention_pipeline) return 15;
    if (pipeline == c.few_pipeline[0] || pipeline == c.few_pipeline[1]) return 16;
    if (pipeline == c.pixelshuffle_pipeline) return 17;
    if (pipeline == c.addrows_pipeline || pipeline == c.addrows_inplace_pipeline) return 18;
    if (pipeline == c.blockaddrows_pipeline || pipeline == c.blockaddrows_inplace_pipeline) return 19;
    if (pipeline == c.selfattention_pipeline) return 20;
    return 5;   // strsm.comp, the only other
}

void add_dispatch_time(int ph, int kernel, std::uint64_t t0, std::uint64_t t1) {
    const auto& c = ctx();
    // Timestamps wrap at timestamp_bits; the difference is taken modulo that.
    const std::uint64_t mask = c.timestamp_bits >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << c.timestamp_bits) - 1;
    const double ticks = static_cast<double>((t1 - t0) & mask);
    gpu_ms[ph][kernel] += ticks * static_cast<double>(c.props.limits.timestampPeriod) * 1e-6;
    ++dispatch_count[ph][kernel];
}

/// Element strides of a matrix stored row-major as rows x cols, used as op(M):
/// transposed when `trans`.
void strides(bool trans, std::size_t cols, std::size_t& rs, std::size_t& cs) {
    rs = trans ? 1 : cols;
    cs = trans ? cols : 1;
}


/// The builds of each sgemm shader, the second index of gemm_pipeline:
///   - store: C = A * B, with C writeonly;
///   - accumulate (ACCUMULATE): each sum starts from the value in C, so a
///     product split along k into parts adds its products in the order of
///     the inner index, with the same bits as one submission;
///   - update (UPDATE): C += A * B, the sums of products formed from 0 and
///     added to C at the end. The factorizations' trailing updates use it:
///     on the Adreno 623 it ran at 59 GFLOP/s where ACCUMULATE, which reads
///     C before the inner loop, ran at 24.
enum gemm_build : int { store = 0, accumulate = 1, update = 2 };

/// The parts sgemm_locked splits the inner index of a product into, for a
/// product of `cols` columns of X (see sgemm_locked) and inner index k > 0.
std::size_t gemm_k_parts(std::size_t cols, std::size_t k) {
    const std::size_t gx = (cols + gemm_tile_cols - 1) / gemm_tile_cols;
    const double budget    = dispatch_budget_flops.load();
    const double step_cost = 2.0 * static_cast<double>(gemm_tile_rows) * static_cast<double>(gx * gemm_tile_cols);
    const double steps_fit = budget / step_cost;   // steps of k that one row of tiles may take
    return steps_fit >= static_cast<double>(k) ? std::size_t{1}
         : !(steps_fit >= 1.0)                 ? k
                                               : (k - 1) / static_cast<std::size_t>(steps_fit) + 1;
}

/// The slices sgemm_locked splits the inner index k of a product of `tiles`
/// 64 x 128 tiles into (#1222): 1 when it is not split. See
/// split_k_workgroups.
std::size_t gemm_k_slices(std::size_t tiles, std::size_t k) {
    const std::size_t target = split_k_workgroups.load(), min_steps = std::max<std::size_t>(split_k_min_steps.load(), 1);
    if (target == 0 || tiles >= target) return 1;
    const std::size_t want = (target + tiles - 1) / tiles;
    const std::size_t most = std::min<std::size_t>(k / min_steps, ctx().props.limits.maxComputeWorkGroupCount[2]);
    // Each slice takes part = ceil(k / slices) steps, the last one what is
    // left, so fewer slices are tried until the last also has min_steps
    // (review of #1222): k = 257 in 4 would leave the last 62 of 64.
    for (std::size_t slices = std::min(want, most); slices > 1; --slices) {
        const std::size_t part = (k - 1) / slices + 1;
        const std::size_t used = (k - 1) / part + 1;   // every slice nonempty
        if (k - (used - 1) * part >= min_steps) return used;
    }
    return 1;
}

/// X (rows x cols) = Y * Z over `slices` slices of the inner index k (#1222):
/// sgemm.comp built with SPLIT writes each slice's partial product to a
/// scratch block, gx x gy x slices workgroups in one dispatch, and
/// sgemm_sum.comp adds the slices into X in the order of the inner index.
/// Both are recorded together and waited for once. The scratch is the
/// context's (gemm_scratch), so the split runs only where nothing else can
/// be using it when this returns: outside a stream, whose work runs later,
/// and outside any operation that is recording (a batch of products, or a
/// factorization). Returns -1 when it cannot run this way, and the caller
/// runs the product whole. The caller holds the mutex.
int sgemm_split_locked(std::size_t rows, std::size_t cols, std::size_t k, std::size_t slices, std::size_t gx,
                       std::size_t gy, const strided& y, const strided& z, const strided& x, const char* what,
                       double flops) {
    if (recording != nullptr || current_stream != nullptr) return -1;
    const std::size_t slice = rows * cols;
    if (!fits_u32({slice, slice * slices}) || bound_bytes(0, slice * slices) > ctx().props.limits.maxStorageBufferRange)
        return -1;
    // The sum's grid, a workgroup per 16 x 8 of X, can exceed the device's
    // workgroup counts where the gemm's 64 x 128 tiles do not (review of #1222).
    const auto& most = ctx().props.limits.maxComputeWorkGroupCount;
    if ((cols + 15) / 16 > most[0] || (rows + 7) / 8 > most[1]) return -1;
    const std::size_t part = (k - 1) / slices + 1;
    auto& c = ctx();
    const std::size_t bytes = slice * slices * sizeof(float);
    if (c.gemm_scratch == nullptr || c.gemm_scratch->size < bytes) {
        // Every earlier split has been waited for, so nothing uses the old one.
        allocation* grown = new_allocation(bytes, role::device, what);
        if (grown == nullptr) return last_code;
        release(c.gemm_scratch);
        c.gemm_scratch = grown;
    }
    allocation* scratch = c.gemm_scratch;
    batch rec(what);
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    gemm_split_shape shape{{u32(rows), u32(cols), u32(k), u32(y.off), u32(y.rs), u32(y.cs), u32(z.off), u32(z.rs),
                            u32(z.cs), 0, u32(cols), 1},
                           u32(part), u32(slice)};
    const operand ops[3] = {operand_of(y, rows, k, &shape.g.a_off), operand_of(z, k, cols, &shape.g.b_off),
                            operand_of({scratch, 0, 0, 1}, 1, slice * slices, &shape.g.c_off)};
    if (int rc = dispatch_locked(ctx().gemm_split_pipeline, ctx().gemm_split_layout, ops, &shape, sizeof shape,
                                 u32(gx), u32(gy), what, flops, nullptr, u32(slices));
        rc != 0)
        return rc;
    gemm_sum_shape sum{u32(rows), u32(cols), u32(slices), u32(slice), 0, u32(x.off), u32(x.rs), u32(x.cs)};
    const operand sum_ops[3] = {operand_of({scratch, 0, 0, 1}, 1, slice * slices, &sum.s_off),
                                operand_of({scratch, 0, 0, 1}, 1, slice * slices, nullptr),
                                operand_of(x, rows, cols, &sum.c_off)};
    if (int rc = dispatch_locked(ctx().gemm_sum_pipeline, ctx().gemm_sum_layout, sum_ops, &sum, sizeof sum,
                                 u32((cols + 15) / 16), u32((rows + 7) / 8), what);
        rc != 0)
        return rc;
    if (int rc = rec.wait(); rc != 0) return rc;
    sgemm_submissions.fetch_add(1);
    sgemm_split_runs.fetch_add(1);
    sgemm_split_last_slices.store(slices);
    return 0;
}

/// The columns of X that sgemm_locked computes for C (m x n) = A * B: n, or m
/// when it computes C^T = B^T * A^T.
std::size_t gemm_x_cols(std::size_t m, std::size_t n, const strided& a, const strided& b) {
    return b.cs != 1 && a.rs == 1 ? m : n;
}

/// C (m x n) = A (m x k) * B (k x n), or C += A * B when `add`, on strided
/// operands. k is not 0. The caller holds the mutex and has checked that
/// every offset and stride fits 32 bits.
int sgemm_locked(std::size_t m, std::size_t n, std::size_t k, strided a, strided b, strided c, bool add,
                 const char* what) {
    // The product the shader computes: X (rows x cols) = Y * Z, each operand
    // an element offset and a row and a column stride. sgemm.comp reads B
    // directly and is the fast one when B's columns are adjacent (b_cs == 1).
    // When they are not but A's rows are, C^T = B^T * A^T has that form, and
    // the shader writes C through its transposed strides. Otherwise
    // sgemm_staged.comp stages B through shared memory.
    const bool swap   = b.cs != 1 && a.rs == 1;
    const bool staged = b.cs != 1 && !swap;
    const std::size_t rows = swap ? n : m, cols = swap ? m : n;
    const strided y = swap ? strided{b.a, b.off, b.cs, b.rs} : a;
    const strided z = swap ? strided{a.a, a.off, a.cs, a.rs} : b;
    const strided x = swap ? strided{c.a, c.off, c.cs, c.rs} : c;
    const std::size_t gx = (cols + gemm_tile_cols - 1) / gemm_tile_cols;
    const std::size_t gy = (rows + gemm_tile_rows - 1) / gemm_tile_rows;
    // Each submission dispatches gx workgroups across and at most most_tiles
    // down (below), so only gx is bound by the whole product. gy was checked
    // too, and a tall product (5,000,000 x 4 times 4 x 4: gy = 78125) was
    // refused though each block of rows fits (#1104).
    const auto& limits = ctx().props.limits;
    if (gx > limits.maxComputeWorkGroupCount[0])
        return fail(unsupported, std::string(what) + ": the product needs more workgroups than the device allows");
    // The work of a submission is counted as the shader does it: every
    // invocation of a 64 x 128 tile runs the whole inner loop, even past the
    // edges of X, so a row of tiles costs 2 * 64 * (cols rounded up to 128)
    // FLOPs per step of the inner index. That, not the product's own FLOPs,
    // is what a driver's time limit sees: a 1 x k times k x 1 product is one
    // workgroup that runs all k steps (about 0.6 us each on the Adreno 623).
    //
    // Each submission stays within the dispatch budget (see
    // dispatch_budget_flops), in two ways:
    // - Parts of the inner index. When one row of tiles over all of k
    //   exceeds the budget, k is split into the fewest equal parts that fit,
    //   at least one step each. Each part after the first runs the shader
    //   built with ACCUMULATE, which continues the sums the earlier parts
    //   left in X, so the products are still added in the order of the inner
    //   index.
    // - Blocks of rows of X, in whole tiles, as many tiles as fit the budget
    //   for one part, at least one. The rows are shared out evenly over the
    //   blocks, so the last is not a sliver that leaves most of the GPU idle.
    // A budget that is not positive (or NaN) gives the smallest submissions:
    // one row of tiles and one step of k. Each quotient is bounded before it
    // is converted, since a huge budget would not fit std::size_t.
    const double budget    = dispatch_budget_flops.load();
    const double step_cost = 2.0 * static_cast<double>(gemm_tile_rows) * static_cast<double>(gx * gemm_tile_cols);
    const std::size_t parts = gemm_k_parts(cols, k);
    const std::size_t part      = (k - 1) / parts + 1;   // steps of k per submission
    const double      tiles_fit = budget / (step_cost * static_cast<double>(part));
    const std::size_t most_tiles = std::min<std::size_t>(
        tiles_fit >= static_cast<double>(gy) ? gy
        : !(tiles_fit >= 1.0)                ? std::size_t{1}
                                             : static_cast<std::size_t>(tiles_fit),
        limits.maxComputeWorkGroupCount[1]);   // a block's workgroups down
    const std::size_t blocks = (gy - 1) / most_tiles + 1;
    const std::size_t block  = ((gy - 1) / blocks + 1) * gemm_tile_rows;   // rows of X per submission
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    // A product that is one submission, with few tiles, splits its inner
    // index into slices instead (#1222).
    if (!add && !staged && parts == 1 && blocks == 1)
        if (const std::size_t slices = gemm_k_slices(gx * gy, k); slices > 1) {
            const int rc = sgemm_split_locked(rows, cols, k, slices, gx, gy, y, z, x, what,
                                              step_cost * static_cast<double>(k) * static_cast<double>(gy));
            if (rc != -1) return rc;   // -1: the scratch would not fit; run it whole
        }
    for (std::size_t r0 = 0; r0 < rows; r0 += block) {
        const std::size_t mb = std::min(block, rows - r0);
        for (std::size_t k0 = 0; k0 < k; k0 += part) {
            const std::size_t kb = std::min(part, k - k0);
            const strided yb{y.a, y.off + r0 * y.rs + k0 * y.cs, y.rs, y.cs};
            const strided zb{z.a, z.off + k0 * z.rs, z.rs, z.cs};
            const strided xb{x.a, x.off + r0 * x.rs, x.rs, x.cs};
            gemm_shape shape{u32(mb), u32(cols), u32(kb),
                             u32(yb.off), u32(y.rs), u32(y.cs),
                             u32(zb.off), u32(z.rs), u32(z.cs),
                             u32(xb.off), u32(x.rs), u32(x.cs)};
            const operand ops[3] = {operand_of(yb, mb, kb, &shape.a_off), operand_of(zb, kb, cols, &shape.b_off),
                                    operand_of(xb, mb, cols, &shape.c_off)};
            // A later part of a product continues the sums in X; every part
            // of an update adds to X.
            const int acc = add ? update : k0 != 0 ? accumulate : store;
            const std::size_t tiles = (mb - 1) / gemm_tile_rows + 1;
            const int rc = dispatch_locked(ctx().gemm_pipeline[staged][acc], ctx().gemm_layout[staged][acc], ops,
                                           &shape, sizeof shape, u32(gx), u32(tiles), what,
                                           step_cost * static_cast<double>(kb) * static_cast<double>(tiles));
            if (rc != 0) return rc;
            sgemm_submissions.fetch_add(1);
            if (staged) sgemm_staged_submissions.fetch_add(1);
        }
    }
    return 0;
}

/// Which elements of a block saxpy2d.comp writes.
enum part : std::uint32_t { whole = 0, on_and_below = 1, above = 2 };

/// Y (m x n) = beta * Y + alpha * X through saxpy2d.comp, on `which` part of
/// the block. The caller holds the mutex.
int axpy_locked(std::size_t m, std::size_t n, strided x, strided y, float alpha, float beta, part which,
                const char* what) {
    if (m == 0 || n == 0) return 0;
    const auto& limits = ctx().props.limits;
    // A tall or wide block goes in blocks, as many rows and columns as one
    // dispatch's workgroups can cover (8 rows and 16 columns each), as
    // sgemm_locked does (#1104): a batched gemm's products may be as tall or
    // as wide as a single one (#1119). `which` compares an element's row with
    // its column, which a block counts from its own corner, so the diagonal
    // parts are only taken whole.
    const bool split = which == whole;
    const std::size_t most_rows = split ? std::size_t{8} * limits.maxComputeWorkGroupCount[1] : m;
    const std::size_t most_cols = split ? std::size_t{16} * limits.maxComputeWorkGroupCount[0] : n;
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    for (std::size_t r0 = 0; r0 < m; r0 += most_rows) {
        for (std::size_t c0 = 0; c0 < n; c0 += most_cols) {
            const std::size_t mb = std::min(most_rows, m - r0), nb = std::min(most_cols, n - c0);
            const std::size_t gx = (nb + 15) / 16, gy = (mb + 7) / 8;
            if (gx > limits.maxComputeWorkGroupCount[0] || gy > limits.maxComputeWorkGroupCount[1])
                return fail(unsupported,
                            std::string(what) + ": the block needs more workgroups than the device allows");
            const strided xb{x.a, x.off + r0 * x.rs + c0 * x.cs, x.rs, x.cs};
            const strided yb{y.a, y.off + r0 * y.rs + c0 * y.cs, y.rs, y.cs};
            axpy_shape shape{u32(mb),     u32(nb),   u32(xb.off), u32(x.rs), u32(x.cs),
                             u32(yb.off), u32(y.rs), u32(y.cs),   alpha,     beta, which};
            const operand xo = operand_of(xb, mb, nb, &shape.x_off);
            const operand ops[3] = {xo, {xo.a, xo.lo, xo.hi, nullptr}, operand_of(yb, mb, nb, &shape.y_off)};
            // Its work, for the dispatch budget, as sgemm_locked counts it:
            // every invocation of each 16 x 8 workgroup, 2 FLOPs (a
            // multiply-add) each, so that a batch of scalings alone is split
            // into submissions too.
            const double flops = 2.0 * static_cast<double>(gx * 16) * static_cast<double>(gy * 8);
            if (int rc = dispatch_locked(ctx().axpy_pipeline, ctx().axpy_layout, ops, &shape, sizeof shape, u32(gx),
                                         u32(gy), what, flops);
                rc != 0)
                return rc;
        }
    }
    return 0;
}

/// A grid of `groups` workgroups in two dimensions, numbered x + y * groups_x
/// as the row shaders number them; false if the device allows fewer.
bool row_grid(std::size_t groups, std::uint32_t& gx, std::uint32_t& gy) {
    const auto&       limits = ctx().props.limits;
    const std::size_t x = std::min<std::size_t>(groups, limits.maxComputeWorkGroupCount[0]);
    const std::size_t y = (groups + x - 1) / x;
    if (y > limits.maxComputeWorkGroupCount[1]) return false;
    gx = static_cast<std::uint32_t>(x);
    gy = static_cast<std::uint32_t>(y);
    return true;
}

/// The grids of a split row operation (#1170): `blocks` blocks a row, one
/// workgroup each, and one workgroup a row. Fails, as the one-workgroup
/// shaders do, when the device has too few workgroups, and when a block index
/// or the scratch's size exceeds the shaders' 32 bits.
struct split_grids {
    std::uint32_t bx = 0, by = 0, rx = 0, ry = 0;
};
int split_grids_of(std::size_t m, std::size_t blocks, std::size_t scratch_floats, split_grids& g, const char* what) {
    if (!fits_u32({m * blocks, scratch_floats}) || !row_grid(m * blocks, g.bx, g.by) || !row_grid(m, g.rx, g.ry))
        return fail(unsupported, std::string(what) + ": the matrix has more rows than the device has workgroups");
    return 0;
}

/// The row norms of a row longer than `block` (#1170), through
/// srownorm_split.comp: stages 0 to 3 in two rounds, then stage 4, and
/// stage 5 for the layer norm, recorded together, with scratch for each row's
/// statistics and each block's sums. X is read through a read-only binding
/// (Y's elements in place) and Y written through another. The caller holds
/// the mutex.
int srow_norm_split_locked(bool layer, std::size_t m, std::size_t n, float eps, const strided& x, const strided& y,
                           const strided& g, const strided& b, std::size_t block, const char* what) {
    constexpr std::size_t stats = 8, per_block = 3;   // srownorm_split.comp's STATS and K
    const std::size_t     blocks = (n + block - 1) / block;
    const std::size_t     floats = m * stats + m * blocks * per_block;
    split_grids           grid;
    if (int rc = split_grids_of(m, blocks, floats, grid, what); rc != 0) return rc;
    allocation* scratch = new_allocation(floats * sizeof(float), role::device, what);
    if (scratch == nullptr) return last_code;
    const allocation_owner scratch_owner{scratch};
    // After the scratch, so that it waits for the GPU before the scratch is freed.
    batch rec(what);   // on a stream: the stream's recorder
    const auto   u32  = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    const double work = 4.0 * static_cast<double>(m) * static_cast<double>(n);   // a pass, for the dispatch budget
    // Stage 5 adds beta to stage 4's Y, which it reads as its X.
    const auto run = [&](std::uint32_t stage, std::uint32_t round) {
        const strided& in = stage == 5u ? y : x;
        const strided& v  = stage == 5u ? b : g;
        rownorm_split_shape shape{u32(m),     u32(n),      u32(in.off), u32(in.rs),      u32(in.cs), u32(y.off),
                                  u32(y.rs),  u32(y.cs),   u32(v.off),  layer ? 0u : 1u, eps,        0u,
                                  u32(block), u32(blocks), stage,       round};
        const operand v_op   = operand_of(v, 1, n, &shape.v_off);
        const operand ops[3] = {operand_of({scratch, 0, 0, 1}, 1, floats, &shape.s_off),
                                operand_of(in, m, n, &shape.x_off), operand_of(y, m, n, &shape.y_off)};
        const bool    per_row = stage == 1u || stage == 3u;
        return dispatch_locked(ctx().rownorm_split_pipeline, ctx().rownorm_split_layout, ops, &shape, sizeof shape,
                               per_row ? grid.rx : grid.bx, per_row ? grid.ry : grid.by, what, per_row ? 0.0 : work,
                               &v_op);
    };
    for (std::uint32_t round = 0; round < 2; ++round)
        for (std::uint32_t stage = 0; stage < 4; ++stage)
            if (int rc = run(stage, round); rc != 0) return rc;
    if (int rc = run(4, 0); rc != 0) return rc;
    if (layer)
        if (int rc = run(5, 0); rc != 0) return rc;
    if (int rc = rec.wait(); rc != 0) return rc;
    row_split_runs.fetch_add(1);
    return 0;
}

/// The row softmax of a row longer than `block` (#1170), through
/// srowsoftmax_split.comp: its five stages, X read through a read-only
/// binding (Y's elements in place). The caller holds the mutex.
int srow_softmax_split_locked(std::size_t m, std::size_t n, bool masked, std::size_t offset, const strided& x,
                              const strided& y, std::size_t block, const char* what) {
    constexpr std::size_t stats = 2;   // srowsoftmax_split.comp's STATS
    const std::size_t     blocks = (n + block - 1) / block;
    const std::size_t     floats = m * stats + m * blocks;
    split_grids           grid;
    if (int rc = split_grids_of(m, blocks, floats, grid, what); rc != 0) return rc;
    allocation* scratch = new_allocation(floats * sizeof(float), role::device, what);
    if (scratch == nullptr) return last_code;
    const allocation_owner scratch_owner{scratch};
    batch rec(what);   // on a stream: the stream's recorder
    const auto   u32  = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    const double work = 4.0 * static_cast<double>(m) * static_cast<double>(n);
    for (std::uint32_t stage = 0; stage < 5; ++stage) {
        rowsoftmax_split_shape shape{u32(m),          u32(n),   u32(x.off), u32(x.rs), u32(x.cs),
                                     u32(y.off),      u32(y.rs), u32(y.cs), masked ? 1u : 0u,
                                     masked ? u32(offset) : 0u, 0u,         u32(block), u32(blocks), stage};
        const operand ops[3] = {operand_of({scratch, 0, 0, 1}, 1, floats, &shape.s_off),
                                operand_of(x, m, n, &shape.x_off), operand_of(y, m, n, &shape.y_off)};
        const bool    per_row = stage == 1u || stage == 3u;
        if (int rc = dispatch_locked(ctx().rowsoftmax_split_pipeline, ctx().rowsoftmax_split_layout, ops, &shape,
                                     sizeof shape, per_row ? grid.rx : grid.bx, per_row ? grid.ry : grid.by, what,
                                     per_row ? 0.0 : work);
            rc != 0)
            return rc;
    }
    if (int rc = rec.wait(); rc != 0) return rc;
    row_split_runs.fetch_add(1);
    return 0;
}

/// The row reductions of a row longer than `block` (#1170), through
/// srowreduce_split.comp: each block's, then each row's. The caller holds
/// the mutex.
int srow_reduce_split_locked(int op, std::size_t m, std::size_t n, const strided& a, allocation* r, std::size_t r_off,
                             std::size_t block, const char* what) {
    const std::size_t blocks = (n + block - 1) / block;
    const std::size_t floats = m * blocks;
    split_grids       grid;
    if (int rc = split_grids_of(m, blocks, floats, grid, what); rc != 0) return rc;
    allocation* scratch = new_allocation(floats * sizeof(float), role::device, what);
    if (scratch == nullptr) return last_code;
    const allocation_owner scratch_owner{scratch};
    batch rec(what);   // on a stream: the stream's recorder
    const auto   u32  = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    const double work = 2.0 * static_cast<double>(m) * static_cast<double>(n);
    for (std::uint32_t stage = 0; stage < 2; ++stage) {
        rowreduce_split_shape shape{u32(m),     u32(n),          u32(a.off), u32(a.rs), u32(a.cs), u32(r_off),
                                    u32(op),    0u,              u32(block), u32(blocks), stage};
        const operand ops[3] = {operand_of(a, m, n, &shape.a_off),
                                operand_of({scratch, 0, 0, 1}, 1, floats, &shape.s_off),
                                {r, r_off, r_off + m, &shape.r_off}};
        if (int rc = dispatch_locked(ctx().rowreduce_split_pipeline, ctx().rowreduce_split_layout, ops, &shape,
                                     sizeof shape, stage == 0u ? grid.bx : grid.rx, stage == 0u ? grid.by : grid.ry,
                                     what, stage == 0u ? work : 0.0);
            rc != 0)
            return rc;
    }
    if (int rc = rec.wait(); rc != 0) return rc;
    row_split_runs.fetch_add(1);
    return 0;
}

/// The rows srowperm.comp moves at most: two panels of the widest allowed.
constexpr std::size_t most_moved_rows = 256;
/// The widest panel a factorization takes (see mtl5_vulkan_set_factor_block):
/// an LU panel's interchanges move at most twice its width of rows.
constexpr std::size_t widest_panel = most_moved_rows / 2;

/// Row dst[t] of A receives what row src[t] held, t < count, in the columns
/// [col_begin, col_end) of A but [skip_begin, skip_end), through
/// srowperm.comp. The rows are uint32 in `rows` from element rows_off:
/// src[count], then dst[count]; A has a_rows rows. The caller holds the mutex.
int rowperm_locked(strided a, std::size_t a_rows, std::size_t col_begin, std::size_t col_end, const allocation* rows,
                   std::size_t rows_off, std::size_t count, std::size_t skip_begin, std::size_t skip_end,
                   const char* what) {
    if (count == 0 || col_end <= col_begin) return 0;
    const std::size_t gx = (col_end - col_begin + 7) / 8;
    if (gx > ctx().props.limits.maxComputeWorkGroupCount[0])
        return fail(unsupported, std::string(what) + ": the matrix needs more workgroups than the device allows");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    rowperm_shape shape{u32(col_begin), u32(col_end), u32(a.off), u32(a.rs), u32(a.cs), u32(rows_off), u32(count),
                        u32(skip_begin), u32(skip_end)};
    // Any row of A may move, in the columns before col_end.
    const operand ro{rows, rows_off, rows_off + 2 * count, &shape.rows_off};
    const operand ops[3] = {ro, {ro.a, ro.lo, ro.hi, nullptr}, operand_of(a, a_rows, col_end, &shape.a_off)};
    return dispatch_locked(ctx().rowperm_pipeline, ctx().rowperm_layout, ops, &shape, sizeof shape, u32(gx), 1,
                           what);
}

/// L X = B in place by forward substitution, through strsm.comp: L kb x kb
/// lower triangular (unit diagonal when `unit`), B kb x w, kb at most
/// widest_panel. The caller holds the mutex.
int trsm_locked(std::size_t kb, std::size_t w, strided l, bool unit, strided b, const char* what) {
    if (kb == 0 || w == 0) return 0;
    const std::size_t gx = (w + 15) / 16;
    if (gx > ctx().props.limits.maxComputeWorkGroupCount[0])
        return fail(unsupported, std::string(what) + ": the block needs more workgroups than the device allows");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    trsm_shape shape{u32(kb), u32(w), u32(l.off), u32(l.rs), u32(l.cs), u32(b.off), u32(b.rs), u32(b.cs),
                     unit ? 1u : 0u};
    const operand lo = operand_of(l, kb, kb, &shape.l_off);
    const operand ops[3] = {lo, {lo.a, lo.lo, lo.hi, nullptr}, operand_of(b, kb, w, &shape.b_off)};
    return dispatch_locked(ctx().trsm_pipeline, ctx().trsm_layout, ops, &shape, sizeof shape, u32(gx), 1, what);
}

/// The width of the panels of the blocked factorizations; see
/// mtl5_vulkan_set_factor_block.
constexpr std::size_t default_panel = 128;
std::atomic<std::size_t> factor_block{default_panel};

/// The panels a factorization takes: nb wide, at least 1.
std::size_t panel_width(std::size_t n) {
    return std::max<std::size_t>(1, std::min(factor_block.load(), n));
}

/// A's strides: element (i, j) of an n x n matrix at element offset off, in
/// row-major or column-major order.
strided square(const void* a, std::size_t off, std::size_t n, bool col_major) {
    return col_major ? strided{alloc_of(a), off, 1, n} : strided{alloc_of(a), off, n, 1};
}

/// The element of `m` at (i, j), as an offset: the operand that starts there.
strided at(strided m, std::size_t i, std::size_t j) { return {m.a, m.off + i * m.rs + j * m.cs, m.rs, m.cs}; }

/// m's transpose.
strided transposed(strided m) { return {m.a, m.off, m.cs, m.rs}; }

/// A panel on the host: rows x w, row-major with row stride w.
struct panel {
    float*      p;
    std::size_t rows, w;
    float& operator()(std::size_t i, std::size_t j) const { return p[i * w + j]; }
};

/// LU with partial pivoting of columns [c0, c0 + nc) of a host panel, rows
/// c0 .. rows - 1, recursively (Toledo): factor the left half, apply it to
/// the right half (a triangular solve and an update), factor the right half.
/// Whole rows of the panel are interchanged, so the left columns already
/// factored follow too. Each half is narrower, so its work stays in cache,
/// where a column-at-a-time factorization of a tall panel sweeps all of it
/// once per column. piv[c] receives the panel row interchanged with row c and
/// diag[c] the pivot. Returns 0, or the 1-based column of the first pivot that
/// is zero or NaN, where it stops.
std::size_t panel_lu(panel P, std::size_t c0, std::size_t nc, std::uint32_t* piv, float* diag) {
    if (nc <= 8) {
        for (std::size_t c = c0; c < c0 + nc; ++c) {
            std::size_t p = c;
            float best = std::abs(P(c, c));
            for (std::size_t i = c + 1; i < P.rows; ++i)
                if (const float v = std::abs(P(i, c)); v > best) { best = v; p = i; }
            if (!(best > 0.0f)) return c + 1;   // zero or NaN
            piv[c] = static_cast<std::uint32_t>(p);
            if (p != c)
                for (std::size_t j = 0; j < P.w; ++j) std::swap(P(c, j), P(p, j));
            const float d = P(c, c);
            diag[c] = d;
            for (std::size_t i = c + 1; i < P.rows; ++i) {
                const float l = P(i, c) /= d;
                for (std::size_t j = c + 1; j < c0 + nc; ++j) P(i, j) -= l * P(c, j);
            }
        }
        return 0;
    }
    const std::size_t n1 = nc / 2, n2 = nc - n1, c1 = c0 + n1;
    if (std::size_t bad = panel_lu(P, c0, n1, piv, diag); bad != 0) return bad;
    // U12 = L11^-1 A12, in place: rows c0 .. c1 of columns c1 .. c1 + n2.
    for (std::size_t i = c0 + 1; i < c1; ++i)
        for (std::size_t p = c0; p < i; ++p) {
            const float l = P(i, p);
            for (std::size_t j = c1; j < c1 + n2; ++j) P(i, j) -= l * P(p, j);
        }
    // A22 -= L21 U12, row by row, so each row's update reads U12 from cache.
    for (std::size_t i = c1; i < P.rows; ++i)
        for (std::size_t p = c0; p < c1; ++p) {
            const float l = P(i, p);
            for (std::size_t j = c1; j < c1 + n2; ++j) P(i, j) -= l * P(p, j);
        }
    return panel_lu(P, c1, n2, piv, diag);
}

/// Whether the shaders can bind ranges of these sizes, in bytes (see
/// bound_bytes): the device caps a binding (maxStorageBufferRange, 128 MiB on
/// the Adreno 623). A binding covers its operand's range, not its whole
/// buffer (#1104), so a matrix at an offset in a larger buffer qualifies. A factorization checks before it changes A,
/// so a matrix the shaders cannot bind goes to the host routine untouched.
/// Fault site 3 makes the next check fail, for tests.
bool bindable(std::initializer_list<std::size_t> bytes) {
    if (take_fault(fault_unbindable)) return false;
    for (std::size_t b : bytes)
        if (b > ctx().props.limits.maxStorageBufferRange) return false;
    return true;
}

/// The rows x cols block of `m` at (r0, c0) to `y`, or from it, as an exact
/// copy (saxpy2d.comp with alpha 1, beta 0). The factorizations exchange
/// panels with the host through `y`, scratch memory both can address: a
/// mapped buffer with the memory a staging buffer takes, cached on the
/// Adreno 623, where the CPU reads A's device memory (uncached there) at about
/// 230 MB/s. The GPU's copy works for either
/// order of A, and for device memory the host cannot map at all.
int copy_block_locked(strided m, std::size_t r0, std::size_t c0, std::size_t rows, std::size_t cols, strided y,
                      bool to_m, const char* what) {
    const strided b = at(m, r0, c0);
    return to_m ? axpy_locked(rows, cols, y, b, 1.0f, 0.0f, whole, what)
                : axpy_locked(rows, cols, b, y, 1.0f, 0.0f, whole, what);
}

/// LU with partial pivoting, P * A = L * U, blocked and right-looking, with a
/// look-ahead of one panel. The host factors each panel of nb columns (rows
/// k .. n) in `host`, interchanging its rows (panel_lu). Then, for panel k:
///   1. one submission, which the host waits for:
///      - the panel goes back into A;
///      - srowperm.comp makes its interchanges in the next panel's columns,
///        as one permutation of the rows they touch;
///      - -L21 goes to scratch, where its rows are adjacent (from A, whose
///        rows are n apart, the update ran slower);
///      - in the next panel's columns only: U12 = L11^-1 A12 by forward
///        substitution (strsm.comp), in place, and A22 += (-L21) U12 by
///        sgemm's UPDATE build; then that panel goes to `host`;
///   2. the interchanges in the columns left of panel k and right of the
///      next panel, and the substitution and update in the latter, are
///      submitted, and while the GPU runs them, the host factors the next
///      panel; then it waits.
/// The interchanges were half of the first phase's GPU time when they covered
/// all n columns (the profile, 2026-12-06).
/// The host's panel took about as long as the GPU's update on the Adreno 623,
/// and the substitution a third of that: with both off the critical path, LU
/// ran twice as fast at n = 2048.
/// Stops at the first pivot that is zero or NaN, with *status its 1-based
/// index; the caller then has the host factor the input. The caller holds the
/// mutex.
int sgetrf_locked(strided A, std::size_t n, std::uint32_t* piv, float* diag, int* status, const char* what) {
    const host_scope whole_time(host_factorization);   // first, so it outlives the buffers and the recorder
    const std::size_t nb = panel_width(n);
    // host: the panel (n x nb, row-major), then the rows a panel's
    // interchanges move (2 * most_moved_rows uint32). scratch: -L21 (n x nb).
    const std::size_t r_off = n * nb;
    const std::size_t host_bytes = (r_off + 2 * most_moved_rows) * sizeof(float), l_bytes = n * nb * sizeof(float);
    if (!bindable({bound_bytes(A.off, A.off + (n - 1) * (A.rs + A.cs) + 1), host_bytes, l_bytes})) {
        *status = -1;
        return 0;
    }
    // The host's buffer is mapped memory, as a staging buffer is, and takes
    // the allocation slot kept for one (see new_allocation), as the panel
    // transfers did before it.
    allocation* scratch = new_allocation(l_bytes, role::device, what);
    if (scratch == nullptr) return last_code;
    const allocation_owner scratch_owner{scratch};
    allocation* host = new_allocation(host_bytes, role::staging, what);
    if (host == nullptr) return last_code;
    const allocation_owner host_owner{host};
    // After the buffers, so that it waits for the GPU before they are freed.
    recorder              rec(what);   // its own: it reads the panels on the host
    const recording_scope scope(rec);
    const phase_scope phase_time(phase_lead);
    // Profiling: rec.wait() and the host's panels, each timed as `which`.
    const auto wait_as = [&](int which) {
        const host_scope t(which);
        return rec.wait();
    };
    float* P = static_cast<float*>(host->mapped);   // a staging buffer is always mapped
    auto* moved = reinterpret_cast<std::uint32_t*>(P + r_off);
    std::vector<std::uint32_t> local(nb), where;
    const auto panel = [&](std::size_t rows, std::size_t cols, float* d) {
        const host_scope t(host_panel);
        return panel_lu({P, rows, cols}, 0, cols, local.data(), d);
    };

    std::size_t kb = std::min(nb, n);
    if (int rc = copy_block_locked(A, 0, 0, n, kb, {host, 0, kb, 1}, false, what); rc != 0) return rc;
    if (int rc = wait_as(host_wait_other); rc != 0) return rc;
    std::size_t bad = panel(n, kb, diag);
    for (std::size_t k = 0;;) {
        current_phase = phase_first;
        if (bad != 0) {
            *status = static_cast<int>(k + bad);
            return 0;
        }
        const std::size_t rows = n - k, w = rows - kb;
        for (std::size_t c = 0; c < kb; ++c) piv[k + c] = static_cast<std::uint32_t>(k + local[c]);
        // The interchanges as one permutation: where[i] is the panel row
        // whose contents row i holds once they are done. Only the rows that
        // moved (at most 2 * kb) are listed: src, then dst. The GPU no longer
        // reads `host` (the last wait).
        where.resize(rows);
        for (std::size_t i = 0; i < rows; ++i) where[i] = static_cast<std::uint32_t>(i);
        for (std::size_t c = 0; c < kb; ++c) std::swap(where[c], where[local[c]]);
        std::size_t count = 0;
        for (std::size_t i = 0; i < rows; ++i)
            if (where[i] != i) moved[count++] = static_cast<std::uint32_t>(k + where[i]);
        for (std::size_t i = 0, t = 0; i < rows; ++i)
            if (where[i] != i) moved[count + t++] = static_cast<std::uint32_t>(k + i);
        if (int rc = copy_block_locked(A, k, k, rows, kb, {host, 0, kb, 1}, true, what); rc != 0) return rc;
        if (w == 0) {   // the last panel: its interchanges in the columns to its left
            if (int rc = rowperm_locked(A, n, 0, k, host, r_off, count, 0, 0, what); rc != 0) return rc;
            break;
        }
        const std::size_t next = k + kb, kb2 = std::min(nb, w);
        // The interchanges in the next panel's columns now, the others in the
        // second phase: the host waits only for these.
        if (int rc = rowperm_locked(A, n, next, next + kb2, host, r_off, count, 0, 0, what); rc != 0) return rc;
        if (int rc = trsm_locked(kb, kb2, at(A, k, k), true, at(A, k, next), what); rc != 0) return rc;
        const strided negl{scratch, 0, kb, 1};
        if (int rc = axpy_locked(w, kb, {host, kb * kb, kb, 1}, negl, -1.0f, 0.0f, whole, what); rc != 0) return rc;
        if (int rc = sgemm_locked(w, kb2, kb, negl, at(A, k, next), at(A, next, next), true, what); rc != 0)
            return rc;
        if (int rc = copy_block_locked(A, next, next, w, kb2, {host, 0, kb2, 1}, false, what); rc != 0) return rc;
        if (int rc = wait_as(host_wait_first); rc != 0) return rc;
        current_phase = phase_second;
        // The interchanges in the columns to the left of this panel and
        // right of the next one. `moved` stays as it is until the next wait.
        if (int rc = rowperm_locked(A, n, 0, n, host, r_off, count, k, next + kb2, what); rc != 0) return rc;
        if (w > kb2) {
            if (int rc = trsm_locked(kb, w - kb2, at(A, k, k), true, at(A, k, next + kb2), what); rc != 0) return rc;
            if (int rc = sgemm_locked(w, w - kb2, kb, negl, at(A, k, next + kb2), at(A, next, next + kb2), true,
                                      what);
                rc != 0)
                return rc;
        }
        if (int rc = rec.submit(); rc != 0) return rc;
        bad = panel(w, kb2, diag + next);   // while the GPU updates
        if (int rc = wait_as(host_wait_second); rc != 0) return rc;
        k  = next;
        kb = kb2;
    }
    if (int rc = wait_as(host_wait_other); rc != 0) return rc;
    *status = 0;
    return 0;
}

/// Cholesky of the kb x kb diagonal block H (row-major) on the host, in place,
/// in the order of the host's cholesky_factor (tag::subtract_sum): each sum of
/// products is formed, then subtracted. Subtracting term by term can round a
/// diagonal entry that should fail to a positive one. diag receives L's
/// diagonal. Returns 0, or the 1-based index of the first diagonal entry that
/// is not positive (NaN included), where it stops.
std::size_t cholesky_block(float* H, std::size_t kb, float* diag) {
    for (std::size_t j = 0; j < kb; ++j) {
        float sq = 0.0f;
        for (std::size_t p = 0; p < j; ++p) sq += H[j * kb + p] * H[j * kb + p];
        const float d = H[j * kb + j] - sq;
        if (!(d > 0.0f)) return j + 1;   // not positive, or NaN
        const float l = std::sqrt(d);
        H[j * kb + j] = l;
        diag[j] = l;
        for (std::size_t i = j + 1; i < kb; ++i) {
            float t = 0.0f;
            for (std::size_t p = 0; p < j; ++p) t += H[i * kb + p] * H[j * kb + p];
            H[i * kb + j] = (H[i * kb + j] - t) / l;
        }
    }
    return 0;
}

/// The rows of each block of a Cholesky trailing update of order w: up to 4
/// blocks, fewer for a small update (one per 512 rows), each a whole number
/// of sgemm tiles (64 rows). The first block covers the next panel's
/// diagonal block: it has all w rows, or at least 512 (w / blocks), and a
/// panel is at most widest_panel (128) wide.
std::size_t cholesky_update_rows(std::size_t w) {
    const std::size_t blocks = std::min<std::size_t>(4, std::max<std::size_t>(1, w / 512));
    const std::size_t rows = (w + blocks - 1) / blocks;
    return (rows + 63) / 64 * 64;
}

/// Cholesky, A = L * L^T with L in the lower triangle of A, blocked and
/// right-looking, with a look-ahead of one panel. The host factors each
/// diagonal block, L11, in `host` (cholesky_block). Then, for panel k:
///   1. one submission, which the host waits for:
///      - L11 goes back into A;
///      - L21 = A21 L11^-T by forward substitution (strsm.comp), in place, as
///        L11 L21^T = A21^T; saxpy2d.comp then writes W = -L21 and L21^T to
///        scratch, where their elements are adjacent;
///      - A22 += W L21^T, which is A22 - L21 L21^T, by sgemm with UPDATE, in
///        up to 4 blocks of rows (cholesky_update_rows), each from the first
///        column of A22 through its own diagonal block: the first block here,
///        and the next diagonal block goes to `host`;
///   2. the other blocks are submitted, and while the GPU runs them, the host
///      factors the next diagonal block; then it waits.
/// Only the lower triangle is needed: the blocks do 1 + 1/blocks times its
/// work, where the whole square would do twice. With L21^T's columns
/// adjacent, the update runs sgemm.comp, not the staged shader. The updates
/// write above the diagonal too, so at the end the upper triangle is copied
/// back from `upper`, which holds the input's (saxpy2d.comp, above the
/// diagonal).
/// Stops at the first diagonal entry that is not positive (NaN included),
/// with *status its 1-based index. The caller holds the mutex.
int spotrf_locked(strided A, strided upper, std::size_t n, float* diag, int* status, const char* what) {
    const host_scope whole_time(host_factorization);   // first, so it outlives the buffers and the recorder
    const std::size_t nb = panel_width(n);
    // host: the diagonal block (nb x nb). scratch, in floats: W = -L21
    // (n x nb), L21^T (nb x n).
    const std::size_t w_off = 0, t_off = n * nb;
    const std::size_t host_bytes = nb * nb * sizeof(float), scratch_bytes = (t_off + nb * n) * sizeof(float);
    if (!bindable({bound_bytes(A.off, A.off + (n - 1) * (A.rs + A.cs) + 1),
                   bound_bytes(upper.off, upper.off + (n - 1) * (upper.rs + upper.cs) + 1), host_bytes,
                   scratch_bytes})) {
        *status = -1;
        return 0;
    }
    allocation* scratch = new_allocation(scratch_bytes, role::device, what);
    if (scratch == nullptr) return last_code;
    const allocation_owner scratch_owner{scratch};
    allocation* host = new_allocation(host_bytes, role::staging, what);   // see sgetrf_locked
    if (host == nullptr) return last_code;
    const allocation_owner host_owner{host};
    // After the buffers, so that it waits for the GPU before they are freed.
    recorder              rec(what);   // its own: it reads the panels on the host
    const recording_scope scope(rec);
    const phase_scope phase_time(phase_lead);
    float* H = static_cast<float*>(host->mapped);   // a staging buffer is always mapped
    // Profiling: rec.wait() and the host's diagonal blocks, each timed.
    const auto wait_as = [&](int which) {
        const host_scope t(which);
        return rec.wait();
    };
    const auto block_lu = [&](std::size_t b, float* d) {
        const host_scope t(host_panel);
        return cholesky_block(H, b, d);
    };

    std::size_t kb = std::min(nb, n);
    if (int rc = copy_block_locked(A, 0, 0, kb, kb, {host, 0, kb, 1}, false, what); rc != 0) return rc;
    if (int rc = wait_as(host_wait_other); rc != 0) return rc;
    std::size_t bad = block_lu(kb, diag);
    for (std::size_t k = 0;;) {
        current_phase = phase_first;
        if (bad != 0) {
            *status = static_cast<int>(k + bad);
            return 0;
        }
        if (int rc = copy_block_locked(A, k, k, kb, kb, {host, 0, kb, 1}, true, what); rc != 0) return rc;
        const std::size_t w = n - k - kb;
        if (w == 0) break;
        const strided a21 = at(A, k + kb, k), wv{scratch, w_off, kb, 1}, lt{scratch, t_off, w, 1};
        if (int rc = trsm_locked(kb, w, at(A, k, k), false, transposed(a21), what); rc != 0) return rc;
        if (int rc = axpy_locked(w, kb, a21, wv, -1.0f, 0.0f, whole, what); rc != 0) return rc;
        if (int rc = axpy_locked(kb, w, transposed(a21), lt, 1.0f, 0.0f, whole, what); rc != 0) return rc;
        const std::size_t next = k + kb, kb2 = std::min(nb, w);
        const std::size_t block = cholesky_update_rows(w);
        for (std::size_t r = 0; r < w; r += block) {
            const std::size_t rr = std::min(block, w - r);
            if (int rc = sgemm_locked(rr, r + rr, kb, at(wv, r, 0), lt, at(A, next + r, next), true, what); rc != 0)
                return rc;
            if (r == 0) {   // the next diagonal block is updated
                if (int rc = copy_block_locked(A, next, next, kb2, kb2, {host, 0, kb2, 1}, false, what); rc != 0)
                    return rc;
                if (int rc = wait_as(host_wait_first); rc != 0) return rc;
                current_phase = phase_second;
            }
        }
        if (int rc = rec.submit(); rc != 0) return rc;
        bad = block_lu(kb2, diag + next);   // while the GPU updates
        if (int rc = wait_as(host_wait_second); rc != 0) return rc;
        k  = next;
        kb = kb2;
    }
    current_phase = phase_tail;
    if (int rc = axpy_locked(n, n, upper, A, 1.0f, 0.0f, above, what); rc != 0) return rc;
    if (int rc = wait_as(host_wait_other); rc != 0) return rc;
    *status = 0;
    return 0;
}

/// C = A B through sgemmfew.comp (#1160), for a B of n <= few_columns_bound
/// columns: A rows x k, B k x n and C rows x n, as strided views. The columns
/// go in groups of eight, and by A's rows, the rows in blocks within the
/// dispatch budget (#1197), one dispatch each. Returns -1, having run nothing,
/// when an operand's binding would exceed maxStorageBufferRange or a size or
/// offset 32 bits, or when the default variant would run with an inner index
/// shorter than few_min_inner and `gemm_can_run` (the gemm's workgroups across
/// fit the device): the caller then runs the gemm shaders, which bind a block
/// of rows and a part of the inner index.
int few_columns(std::size_t rows, std::size_t n, std::size_t k, const strided& a, const strided& b, const strided& c,
                bool gemm_can_run) {
    constexpr std::size_t nc = 8;   // NC in sgemmfew.comp
    auto&             cx     = ctx();
    const std::size_t limit  = cx.props.limits.maxStorageBufferRange;
    // Every element offset, stride and size the push constants carry, and
    // the last group of 64 rows of the TRANSPOSED variant.
    const std::size_t c_end = c.off + (rows - 1) * c.rs + (n - 1) * c.cs + 1;
    if (!fits_u32({rows, n, k, a.off, a.rs, a.cs, b.off + (k - 1) * b.rs + (n - 1) * b.cs, b.rs, b.cs, c_end, c.rs, c.cs}) ||
        rows > std::numeric_limits<std::uint32_t>::max() - 64)
        return -1;
    const operand op_a = operand_of(a, rows, k, nullptr);
    if (bound_bytes(op_a.lo, op_a.hi) > limit) return -1;
    for (std::size_t c0 = 0; c0 < n; c0 += nc) {
        const std::size_t w   = std::min(nc, n - c0);
        const operand     o_b = operand_of({b.a, b.off + c0 * b.cs, b.rs, b.cs}, k, w, nullptr);
        const operand     o_c = operand_of({c.a, c.off + c0 * c.cs, c.rs, c.cs}, rows, w, nullptr);
        if (bound_bytes(o_b.lo, o_b.hi) > limit || bound_bytes(o_c.lo, o_c.hi) > limit) return -1;
    }
    // By A's rows when they are contiguous, else by its stored rows, unless
    // the inner index is too long for that (transposed_max_inner).
    const int         t      = a.cs == 1 || k > transposed_max_inner ? 0 : 1;
    // By rows with a short k, the gemm is faster (#1197).
    if (t == 0 && k < few_min_inner.load() && gemm_can_run) return -1;
    const std::size_t per_group = t == 1 ? 64 : 4;   // rows of C a workgroup computes
    const std::size_t groups    = (rows + per_group - 1) / per_group;
    // The default variant's rows go in blocks, each its own submission within
    // the dispatch budget (#1197). A workgroup of 4 rows took about 1.45 us +
    // 1.9 ns k on the Adreno 623. Counted as 2 * 64 * (k + 650) FLOPs, as if
    // each of its 64 invocations made a multiply-add per step of k and 650
    // steps' worth of its own work, a block takes about the time the budget
    // allows the gemm there (4 GFLOP, 70 ms): 69 ms at k = 4, 61 at 4096. The
    // blocks are even, as the gemm's are. TRANSPOSED computes 64 rows a
    // workgroup and runs in one: the longest dispatch one binding allows took
    // 70 ms there.
    std::size_t block_groups = groups;
    if (t == 0) {
        const double fit = dispatch_budget_flops.load() / (2.0 * 64.0 * (static_cast<double>(k) + 650.0));
        const std::size_t most = fit >= static_cast<double>(groups) ? groups
                               : !(fit >= 1.0)                      ? std::size_t{1}
                                                                    : static_cast<std::size_t>(fit);
        const std::size_t blocks = (groups - 1) / most + 1;
        block_groups = (groups - 1) / blocks + 1;
    }
    const double      block_work = t == 0 ? 2.0 * 64.0 * (static_cast<double>(k) + 650.0) * block_groups : 0.0;
    const std::size_t block_rows = block_groups * per_group;
    const std::size_t max_x      = cx.props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(block_groups, max_x), gy = (block_groups + gx - 1) / gx;
    if (gy > cx.props.limits.maxComputeWorkGroupCount[1]) return -1;
    std::lock_guard<std::mutex> lock(cx.mutex);
    if (cx.lost.load()) return not_ready("mtl5_vulkan_sgemm");   // lost while waiting for the lock
    const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    for (std::size_t c0 = 0; c0 < n; c0 += nc) {
        const std::size_t w = std::min(nc, n - c0);
        for (std::size_t r0 = 0; r0 < rows; r0 += block_rows) {
            const std::size_t mb = std::min(block_rows, rows - r0), bg = (mb + per_group - 1) / per_group;
            const std::size_t bx = std::min(bg, max_x), by = (bg + bx - 1) / bx;
            const strided as{a.a, a.off + r0 * a.rs, a.rs, a.cs};
            const strided bs{b.a, b.off + c0 * b.cs, b.rs, b.cs};
            const strided cs{c.a, c.off + r0 * c.rs + c0 * c.cs, c.rs, c.cs};
            gemm_shape shape{u(mb),     u(w),     u(k),     u(as.off), u(as.rs), u(as.cs), u(bs.off), u(bs.rs),
                             u(bs.cs), u(cs.off), u(cs.rs), u(cs.cs)};
            const operand ops[3] = {operand_of(as, mb, k, &shape.a_off), operand_of(bs, k, w, &shape.b_off),
                                    operand_of(cs, mb, w, &shape.c_off)};
            if (const int rc = dispatch_locked(cx.few_pipeline[t], cx.few_layout[t], ops, &shape, sizeof shape,
                                               u(bx), u(by), "mtl5_vulkan_sgemm", block_work);
                rc != 0)
                return rc;
            sgemmfew_submissions.fetch_add(1);
            if (t == 1) transposed_submissions.fetch_add(1);
        }
    }
    return 0;
}

} // namespace

extern "C" {

const char* mtl5_vulkan_last_error() { return last_error.c_str(); }

/// The code of the last failure on the calling thread: 2 when memory ran out
/// (host or device memory, or the device's allocation count), which the C++
/// side reports as std::bad_alloc; another nonzero code for any other failure.
int mtl5_vulkan_last_error_code() { return last_code; }

/// For tests of the failure paths: the next call at `site` fails, once.
/// 1: the next memory allocation runs out of device memory on every memory
/// type it tries. 2: the next fence reset returns VK_ERROR_UNKNOWN.
/// 3: the next factorization finds A's buffer too large for the shaders to
/// bind. 4: the next submission a factorization's recorder makes returns
/// VK_ERROR_UNKNOWN. 5: the next submission reports VK_ERROR_DEVICE_LOST,
/// without submitting, which disables the backend for the rest of the process
/// (test_vulkan_device_lost.cpp runs it in a process of its own). 0 disarms.
/// Returns the site armed before.
int mtl5_vulkan_inject_fault(int site) {
    fault_skips.store(0);
    return armed_fault.exchange(site);
}

/// For tests: as mtl5_vulkan_inject_fault, but the call at `site` that fails
/// is the one after `skips` more (which succeed). Returns the site armed
/// before.
int mtl5_vulkan_inject_fault_after(int site, int skips) {
    fault_skips.store(skips);
    return armed_fault.exchange(site);
}

/// For tests: the submissions to the queue since the process started.
std::size_t mtl5_vulkan_submissions() { return queue_submissions.load(); }

/// Turns profiling on (1) or off (0), and returns 0, or nonzero with
/// mtl5_vulkan_last_error set. Turning it on clears the totals. While it is
/// on, every dispatch is timed on the GPU by timestamps, and the
/// factorizations time the host's panels and waits; mtl5_vulkan_profile_read
/// reads the totals. Off, which is the default, nothing is timed. A device
/// whose compute queue writes no timestamps cannot turn it on (unsupported).
int mtl5_vulkan_profile(int on) {
    if (!ready()) return not_ready("mtl5_vulkan_profile");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_profile");   // lost while waiting for the lock
    if (on == 0) {
        profiling = false;
        return 0;
    }
    auto& c = ctx();
    if (c.timestamp_bits == 0)
        return fail(unsupported, "mtl5_vulkan_profile: the device's compute queue does not write timestamps");
    if (c.call_queries == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        if (VkResult r = vkCreateQueryPool(c.device, &qpi, nullptr, &c.call_queries); r != VK_SUCCESS) {
            c.call_queries = VK_NULL_HANDLE;
            return fail_vk(r, "mtl5_vulkan_profile");
        }
    }
    for (auto& row : gpu_ms)
        for (double& t : row) t = 0;
    for (auto& row : dispatch_count)
        for (std::size_t& d : row) d = 0;
    for (double& t : host_ms) t = 0;
    profiling = true;
    return 0;
}

/// Whether mtl5_vulkan_profile can turn profiling on: 1 when the device's
/// compute queue writes timestamps, else 0 (and 0 without a device).
int mtl5_vulkan_profile_supported() { return ready() && ctx().timestamp_bits != 0 ? 1 : 0; }

/// The totals since profiling was last turned on, in milliseconds:
/// gpu_ms[phase * 21 + kernel] and dispatches[phase * 21 + kernel], 105
/// each (5 phases of 21 kernels), and host_ms[timer], 5. Any pointer may be null. See vulkan_runtime.hpp
/// for the phases, kernels and timers.
void mtl5_vulkan_profile_read(double* gpu, std::size_t* dispatches, double* host) {
    std::lock_guard<std::mutex> lock(ctx().mutex);
    for (int p = 0; p < profile_phases; ++p)
        for (int k = 0; k < profile_kernels; ++k) {
            if (gpu != nullptr) gpu[p * profile_kernels + k] = gpu_ms[p][k];
            if (dispatches != nullptr) dispatches[p * profile_kernels + k] = dispatch_count[p][k];
        }
    if (host != nullptr)
        for (int t = 0; t < profile_host_timers; ++t) host[t] = host_ms[t];
}

/// For tests: the floating-point operations one sgemm submission aims to
/// carry (see dispatch_budget_flops); returns the previous budget. A small
/// budget splits even a small product into many row blocks.
double mtl5_vulkan_set_dispatch_budget(double flops) { return dispatch_budget_flops.exchange(flops); }

/// For tests: the sgemm submissions completed since the process started,
/// one per row block.
std::size_t mtl5_vulkan_sgemm_submissions() { return sgemm_submissions.load(); }

/// For tests: the products since the process started whose inner index ran
/// split into slices (#1222).
std::size_t mtl5_vulkan_sgemm_split_runs() { return sgemm_split_runs.load(); }

/// The slices of the inner index the last split product ran in (#1222), for
/// tests; 0 before any.
std::size_t mtl5_vulkan_sgemm_split_last_slices() { return sgemm_split_last_slices.load(); }

/// For tests and measurements: the workgroups a split product aims at (see
/// split_k_workgroups); 0 turns the split off. Returns the previous value.
std::size_t mtl5_vulkan_set_split_k(std::size_t workgroups) { return split_k_workgroups.exchange(workgroups); }

/// For tests and measurements: the fewest steps of the inner index a slice
/// of a split product runs (see split_k_min_steps). Returns the previous value.
std::size_t mtl5_vulkan_set_split_min_steps(std::size_t steps) { return split_k_min_steps.exchange(steps); }

/// Sets how long a synchronous wait polls its fence before it blocks, in
/// microseconds (see fence_poll_us); 0 turns the poll off. Returns the
/// previous value.
std::size_t mtl5_vulkan_set_fence_poll(std::size_t microseconds) { return fence_poll_us.exchange(microseconds); }

/// For tests: the sgemm submissions since the process started that ran
/// sgemm_staged.comp, the shader for a B whose columns are not adjacent.
std::size_t mtl5_vulkan_sgemm_staged_submissions() { return sgemm_staged_submissions.load(); }

/// For tests: the submissions since the process started that ran sgemv.comp,
/// a one-column (or one-row) gemm's included (#1139).
std::size_t mtl5_vulkan_sgemv_submissions() { return sgemv_submissions.load(); }

/// For tests: the sgemmfew.comp dispatches since the process started, one
/// per group of up to eight columns of a product with a few columns (#1160)
/// and block of its rows (#1197).
std::size_t mtl5_vulkan_sgemmfew_submissions() { return sgemmfew_submissions.load(); }

/// For tests: the dispatches since the process started that ran the
/// TRANSPOSED variant of sgemv.comp or sgemmfew.comp.
std::size_t mtl5_vulkan_transposed_submissions() { return transposed_submissions.load(); }

/// For tests: the sblockgemv.comp dispatches since the process started, a
/// one-column block gemm's included (#1162).
std::size_t mtl5_vulkan_sblockgemv_submissions() { return sblockgemv_submissions.load(); }

/// For tests: the row norms, row softmaxes and row reductions since the
/// process started that cut their rows into blocks (#1170).
std::size_t mtl5_vulkan_row_split_runs() { return row_split_runs.load(); }

/// For tests: rows longer than `block` elements are cut into blocks of
/// `block`, each its own workgroup (#1170); returns the previous value. A
/// block that is not a multiple of 64 from 64 to 64 * 1024 changes nothing
/// and returns 0.
std::size_t mtl5_vulkan_set_row_block(std::size_t block) {
    if (block < 64 || block > 64 * 1024 || block % 64 != 0) return 0;
    return row_block.exchange(block);
}

/// For tests and measurements: the widest product that runs sgemmfew.comp
/// (see few_columns_bound); 0 or 1 turns it off. Returns the previous bound.
std::size_t mtl5_vulkan_set_few_columns(std::size_t bound) { return few_columns_bound.exchange(bound); }

/// For tests and measurements: the shortest inner index for which
/// sgemmfew.comp's default variant, by rows, runs a product (see
/// few_min_inner); 0 lets it run any. Returns the previous value.
std::size_t mtl5_vulkan_set_few_min_inner(std::size_t k) { return few_min_inner.exchange(k); }

int mtl5_vulkan_available() { return ready() ? 1 : 0; }

const char* mtl5_vulkan_device_name() { return ready() ? ctx().props.deviceName : ""; }

/// The largest range, in bytes, a shader can bind (maxStorageBufferRange,
/// 128 MiB on the Adreno 623): an operand larger than this cannot run on the
/// GPU. A binding covers the operand's range, not its whole buffer (#1104),
/// so a buffer may be larger. 0 when the backend cannot run.
std::size_t mtl5_vulkan_max_buffer_bytes() { return ready() ? ctx().props.limits.maxStorageBufferRange : 0; }

/// The most workgroups a dispatch may have along dimension `dim` (0, 1 or 2;
/// maxComputeWorkGroupCount, 65535 on the Adreno 623), for tests. 0 when the
/// backend cannot run or `dim` is out of range.
std::size_t mtl5_vulkan_max_workgroup_count(int dim) {
    return ready() && dim >= 0 && dim < 3 ? ctx().props.limits.maxComputeWorkGroupCount[dim] : 0;
}

/// The reason the context could not be created; empty when it was.
/// Why the backend cannot run: the initialization error, or the device loss
/// that disabled it. Empty while it can.
const char* mtl5_vulkan_init_error() { return unavailable_reason(); }

/// A zero-filled buffer of at least `bytes` bytes: device memory when shared
/// is 0, shared (host-mapped) memory when it is 1. nullptr on failure.
void* mtl5_vulkan_alloc(std::size_t bytes, int shared) {
    if (!ready()) { not_ready("mtl5_vulkan_alloc"); return nullptr; }
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) { not_ready("mtl5_vulkan_alloc"); return nullptr; }   // lost while waiting for the lock
    allocation* a = new_allocation(bytes, shared != 0 ? role::shared : role::device, "mtl5_vulkan_alloc");
    if (a == nullptr) return nullptr;
    allocation_owner owner{a};   // released if the zero fill fails or throws
    // New memory, which no work uses yet: mapped, it is zeroed here even on a
    // stream, so the host may read or write it at once.
    if (a->mapped != nullptr) {
        std::memset(a->mapped, 0, a->size);
    } else if (zero_locked(a, 0, a->size, "mtl5_vulkan_alloc: zero fill") != 0) {
        return nullptr;
    }
    owner.a = nullptr;           // handed to the caller
    return a;
}

/// Whether device buffers allocated from now on are mapped for copies (on
/// by default, where the memory is host-visible); returns the previous
/// setting. For tests: off, every copy to or from device memory goes through
/// a staging buffer and transfer commands, as on a discrete GPU.
int mtl5_vulkan_set_device_mapping(int on) {
    return map_device_memory.exchange(on != 0) ? 1 : 0;
}

// ---- Streams (#1136) -----------------------------------------------------

void* mtl5_vulkan_stream_create() {
    if (!ready()) { not_ready("mtl5_vulkan_stream_create"); return nullptr; }
    try {
        auto s           = std::make_unique<stream_impl>();
        s->rec           = std::make_unique<recorder>("stream::wait");
        s->rec->on_stream = true;
        return s.release();
    } catch (const std::bad_alloc&) {
        fail(vulkan_error, "mtl5_vulkan_stream_create: out of host memory");
        return nullptr;
    }
}

int mtl5_vulkan_stream_wait(void* stream) {
    auto& s = *static_cast<stream_impl*>(stream);
    std::lock_guard<std::mutex> lock(ctx().mutex);
    return drain_locked(s);
}

void mtl5_vulkan_stream_destroy(void* stream) {
    if (stream == nullptr) return;
    auto* s = static_cast<stream_impl*>(stream);
    {
        std::lock_guard<std::mutex> lock(ctx().mutex);
        try {
            (void)drain_locked(*s, true);   // waits, frees, and leaves no recorder
        } catch (...) {   // a message that could not be built: the work is waited for
        }
    }
    delete s;
}

/// Whether wait() would return at once: everything submitted is complete,
/// or the device lost.
int mtl5_vulkan_stream_ready(const void* stream) {
    const auto& s = *static_cast<const stream_impl*>(stream);
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return 1;   // an open command buffer is never submitted then
    const recorder& r = *s.rec;
    if (r.open) return 0;
    // Done only when each fence is signaled, or the device lost; a failed
    // query establishes nothing, and wait() reports what it finds.
    for (std::size_t i = r.waited; i < r.submitted; ++i) {
        const VkResult st = vkGetFenceStatus(ctx().device, r.fences[i]);
        if (st != VK_SUCCESS && st != VK_ERROR_DEVICE_LOST) return 0;
    }
    return 1;
}

/// Makes stream the calling thread's current one; returns the previous one,
/// for mtl5_vulkan_stream_leave.
void* mtl5_vulkan_stream_enter(void* stream) {
    stream_impl* previous = current_stream;
    current_stream        = static_cast<stream_impl*>(stream);
    deferred_frees        = &current_stream->pending;
    return previous;
}

/// Submits what the calling thread recorded on its current stream, without
/// waiting, and makes previous the current stream again. A failed submission
/// is reported by the stream's next wait.
void mtl5_vulkan_stream_leave(void* previous) {
    stream_impl* s = current_stream;
    if (s != nullptr) {
        // Called from stream::scope's destructor: nothing may escape. A
        // failure, a throw included, is kept for the stream's wait().
        std::lock_guard<std::mutex> lock(ctx().mutex);
        int rc = 0;
        try {
            rc = s->rec->submit();
        } catch (...) {
            rc = vulkan_error;
        }
        if (rc != 0 && s->error == 0) {
            s->error = rc;
            try {
                s->error_message = last_error;
            } catch (...) {   // the code alone, then
                s->error_message.clear();
            }
        }
    }
    current_stream = static_cast<stream_impl*>(previous);
    deferred_frees = current_stream != nullptr ? &current_stream->pending : nullptr;
}

/// The queue all streams submit to; MTL5 submits to it under its own lock.
void* mtl5_vulkan_stream_queue(const void*) { return ctx().queue; }

/// The commands a stream has recorded: dispatches and copies, for tests.
std::size_t mtl5_vulkan_stream_commands(const void* stream) {
    return static_cast<const stream_impl*>(stream)->commands;
}

/// The live Vulkan memory allocations, for tests.
std::size_t mtl5_vulkan_live_allocations() {
    std::lock_guard<std::mutex> lock(ctx().mutex);
    return ctx().live_allocations;
}

/// Submissions made outside any stream, for tests.
std::size_t mtl5_vulkan_off_stream_submissions() { return off_stream_submissions.load(); }

/// Buffers freed on a stream since its last wait, which waits for them.
std::size_t mtl5_vulkan_stream_pending_frees(const void* stream) {
    return static_cast<const stream_impl*>(stream)->pending.size();
}

/// Submits to stream a command buffer whose batch waits on a timeline
/// semaphore, which mtl5_vulkan_stream_release signals: the stream's later
/// work waits for it. A timeline semaphore may be waited on before the host
/// signals it; a host-set event may not (VUID-vkSetEvent-event-09543). For
/// tests. Returns the gate, or nullptr: with code unsupported where the
/// device lacks VK_KHR_timeline_semaphore.
void* mtl5_vulkan_stream_hold(void* stream) {
    auto& s = *static_cast<stream_impl*>(stream);
    auto& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (c.lost.load()) { not_ready("mtl5_vulkan_stream_hold"); return nullptr; }
    if (!c.timeline) {
        fail(unsupported, "mtl5_vulkan_stream_hold: the device lacks VK_KHR_timeline_semaphore");
        return nullptr;
    }
#if defined(VK_KHR_timeline_semaphore)
    stream_gate* g = nullptr;
    try {
        s.gates.reserve(s.gates.size() + 1);
        s.gates.push_back(std::make_unique<stream_gate>());   // destroyed by the stream's wait
        g = s.gates.back().get();
    } catch (const std::bad_alloc&) {
        fail(vulkan_error, "mtl5_vulkan_stream_hold: out of host memory");
        return nullptr;
    }
    VkSemaphoreTypeCreateInfoKHR sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR};
    sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
    sti.initialValue  = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &sti;
    if (VkResult r = vkCreateSemaphore(c.device, &sci, nullptr, &g->semaphore); r != VK_SUCCESS) {
        s.gates.pop_back();
        fail_vk(r, "mtl5_vulkan_stream_hold");
        return nullptr;
    }
    // A gate that is not handed out, on any path a throw included, is
    // released by nobody: the stream's wait() then destroys it at once.
    struct handoff {
        stream_gate* g;
        bool         armed = true;
        ~handoff() {
            if (armed) g->set.store(true, std::memory_order_release);
        }
    } guard{g};
    // What the stream recorded before the gate does not wait for it.
    if (s.rec->open && s.rec->submit() != 0) return nullptr;
    if (s.rec->reserve(0) != 0) return nullptr;
    // The barrier's first scope takes in the semaphore wait's stages, so the
    // later work, in this submission and after it, waits for the signal.
    full_barrier(s.rec->cb());
    s.rec->wait_semaphore = g->semaphore;
    if (s.rec->submit() != 0) return nullptr;
    guard.armed = false;
    return g;
#else
    (void)s;
    return nullptr;
#endif
}

void mtl5_vulkan_stream_release(void* gate) {
#if defined(VK_KHR_timeline_semaphore)
    auto&                    g = *static_cast<stream_gate*>(gate);
    VkSemaphoreSignalInfoKHR ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO_KHR};
    ssi.semaphore = g.semaphore;
    ssi.value     = 1;
    // Unsignaled, the submission that waits for it never completes, and the
    // stream's wait would hang: as for a GPU wait that cannot be established
    // (wait_fence_locked), abort with the reason. Only tests make gates.
    if (const VkResult r = ctx().signal_semaphore(ctx().device, &ssi); r != VK_SUCCESS) {
        std::fprintf(stderr, "MTL5 Vulkan backend: mtl5_vulkan_stream_release: vkSignalSemaphoreKHR failed (VkResult %d); "
                             "aborting rather than leave the stream's work waiting forever\n",
                     static_cast<int>(r));
        std::abort();
    }
    g.set.store(true, std::memory_order_release);
#else
    (void)gate;
#endif
}

void mtl5_vulkan_free(void* buf) {
    if (buf == nullptr) return;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    release(alloc_of(buf));
}

/// The host address of a shared buffer; nullptr for device memory, which the
/// host side of MTL5 does not address.
/// After a device loss, nullptr for shared memory too: Vulkan no longer
/// guarantees the mapped contents (runtime::vulkan::address then throws).
void* mtl5_vulkan_contents(const void* buf) {
    const allocation* a = alloc_of(buf);
    if (a == nullptr || !a->shared || ctx().lost.load()) return nullptr;
    return a->mapped;
}

int mtl5_vulkan_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes) {
    if (!ready()) return not_ready("mtl5_vulkan_copy_to_buffer");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_copy_to_buffer");   // lost while waiting for the lock
    return write_locked(alloc_of(dst), dst_off, src, bytes, "mtl5_vulkan_copy_to_buffer");
}

int mtl5_vulkan_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes) {
    if (!ready()) return not_ready("mtl5_vulkan_copy_from_buffer");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_copy_from_buffer");   // lost while waiting for the lock
    const host_section h;   // read on the host: after the stream's work
    if (h.rc != 0) return h.rc;
    return read_locked(alloc_of(src), src_off, dst, bytes, "mtl5_vulkan_copy_from_buffer");
}

/// Buffer to buffer; the ranges do not overlap (mtl::copy checks).
int mtl5_vulkan_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off, std::size_t bytes) {
    if (!ready()) return not_ready("mtl5_vulkan_copy_buffer");
    if (bytes == 0) return 0;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_copy_buffer");   // lost while waiting for the lock
    allocation* d = alloc_of(dst);
    const allocation* s = alloc_of(src);
    if (d->mapped != nullptr && s->mapped != nullptr && current_stream == nullptr) {   // on a stream: in order
        std::memcpy(static_cast<unsigned char*>(d->mapped) + dst_off,
                    static_cast<const unsigned char*>(s->mapped) + src_off, bytes);
        return 0;
    }
    return submit("mtl5_vulkan_copy_buffer", [&](VkCommandBuffer cb) {
        VkBufferCopy region{src_off, dst_off, bytes};
        vkCmdCopyBuffer(cb, s->buffer, d->buffer, 1, &region);
    });
}

int mtl5_vulkan_fill_zero(void* buf, std::size_t off, std::size_t bytes) {
    if (!ready()) return not_ready("mtl5_vulkan_fill_zero");
    if (bytes == 0) return 0;
    if (buf == nullptr) return fail(unsupported, "mtl5_vulkan_fill_zero: a null buffer");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_fill_zero");   // lost while waiting for the lock
    return zero_locked(alloc_of(buf), off, bytes, "mtl5_vulkan_fill_zero");
}

int mtl5_vulkan_sgemv(int trans_a, std::size_t m, std::size_t n, const void* a, std::size_t a_off, std::size_t a_rows,
                      std::size_t a_cols, const void* x, std::size_t x_off, void* y, std::size_t y_off);

/// C (m x n, row-major) = op(A) * op(B), with op(A) m x k and op(B) k x n.
/// A is stored row-major as a_rows x a_cols (k x m when trans_a, else m x k),
/// and likewise B: the same contract as mtl5_metal_sgemm. Offsets are in bytes,
/// multiples of four.
///
/// A product with one column or one row runs sgemv.comp, not the gemm
/// shaders (#1139): the gemm's 64 x 128 tiles would each compute a whole tile
/// to keep one column of it, 0.2-0.5 GFLOP/s for one token's products on the
/// Adreno 623. With n = 1, B's column and C are contiguous in either
/// orientation, so C = op(A) b. With m = 1, C^T = op(B)^T a, A's one row
/// contiguous; op(B)^T is B as stored when B is transposed. A transposed
/// matrix runs sgemv.comp's TRANSPOSED variant, which reads it by stored
/// rows (#1159). A product with a few columns, up to few_columns_bound, runs
/// sgemmfew.comp, which reads A once for all of them (#1160); a few rows run
/// as C^T = op(B)^T op(A)^T. Either stays on the gemm when a matrix or vector
/// exceeds one binding (maxStorageBufferRange, 128 MiB on the Adreno): sgemv
/// and sgemmfew bind each whole, the gemm only a block of rows and a part of
/// the inner index.
int mtl5_vulkan_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                      const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                      const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                      void* c, std::size_t c_off) {
    if (!ready()) return not_ready("mtl5_vulkan_sgemm");
    if (m == 0 || n == 0) return 0;   // nothing to write
    // An empty inner dimension: C = 0, without reading A or B, whose handles
    // may name no storage.
    if (k == 0) return mtl5_vulkan_fill_zero(c, c_off, m * n * sizeof(float));
    // Whether sgemv can bind its operands, as dispatch_locked will check: the
    // rows x k matrix op(M) of a matrix M stored row-major with row length
    // `cols` at element `at` (k x rows when trans), the k elements of x at
    // x_at and the rows of y at y_at.
    const auto fits = [](bool trans, std::size_t at, std::size_t rows, std::size_t cols, std::size_t x_at,
                         std::size_t y_at, std::size_t kk) {
        const std::size_t limit  = ctx().props.limits.maxStorageBufferRange;
        const std::size_t stored = trans ? (kk - 1) * cols + rows : (rows - 1) * cols + kk;
        return bound_bytes(at, at + stored) <= limit && bound_bytes(x_at, x_at + kk) <= limit &&
               bound_bytes(y_at, y_at + rows) <= limit;
    };
    if (n == 1 && fits(trans_a != 0, a_off / 4, m, a_cols, b_off / 4, c_off / 4, k))
        return mtl5_vulkan_sgemv(trans_a, m, k, a, a_off, a_rows, a_cols, b, b_off, c, c_off);
    if (m == 1 && fits(trans_b == 0, b_off / 4, n, b_cols, a_off / 4, c_off / 4, k))
        return mtl5_vulkan_sgemv(trans_b == 0 ? 1 : 0, n, k, b, b_off, b_rows, b_cols, a, a_off, c, c_off);
    static_cast<void>(a_rows);
    static_cast<void>(b_rows);
    std::size_t a_rs, a_cs, b_rs, b_cs;
    strides(trans_a != 0, a_cols, a_rs, a_cs);
    strides(trans_b != 0, b_cols, b_rs, b_cs);
    // A few columns, or a few rows as C^T = op(B)^T op(A)^T (#1160).
    if (const std::size_t few = few_columns_bound.load(); std::min(m, n) <= few) {
        const strided sa{alloc_of(a), a_off / 4, a_rs, a_cs}, sb{alloc_of(b), b_off / 4, b_rs, b_cs};
        // Whether sgemm_locked could run the product: its workgroups across
        // must fit the device. Where they do not, a short inner index stays
        // on sgemmfew, whose two-dimensional grid takes any number of rows.
        const std::size_t gemm_gx = (gemm_x_cols(m, n, sa, sb) + gemm_tile_cols - 1) / gemm_tile_cols;
        const bool gemm_can_run = gemm_gx <= ctx().props.limits.maxComputeWorkGroupCount[0];
        const int rc = n <= m ? few_columns(m, n, k, sa, sb, {alloc_of(c), c_off / 4, n, 1}, gemm_can_run)
                              : few_columns(n, m, k, {sb.a, sb.off, sb.cs, sb.rs}, {sa.a, sa.off, sa.cs, sa.rs},
                                            {alloc_of(c), c_off / 4, 1, n}, gemm_can_run);
        if (rc != -1) return rc;
    }
    if (!fits_u32({m, n, k, a_off / 4, a_cols, b_off / 4, b_cols, c_off / 4}))
        return fail(unsupported, "mtl5_vulkan_sgemm: a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_sgemm");   // lost while waiting for the lock
    return sgemm_locked(m, n, k, {alloc_of(a), a_off / 4, a_rs, a_cs}, {alloc_of(b), b_off / 4, b_rs, b_cs},
                        {alloc_of(c), c_off / 4, n, 1}, false, "mtl5_vulkan_sgemm");
}

/// y (m) = op(A) * x (n), with op(A) m x n. A is stored row-major as
/// a_rows x a_cols (n x m when trans_a, else m x n). Offsets are in bytes.
int mtl5_vulkan_sgemv(int trans_a, std::size_t m, std::size_t n,
                      const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                      const void* x, std::size_t x_off, void* y, std::size_t y_off) {
    if (!ready()) return not_ready("mtl5_vulkan_sgemv");
    if (m == 0) return 0;   // nothing to write (and no grid to divide by)
    // An empty inner dimension: y = 0, without reading A or x.
    if (n == 0) return mtl5_vulkan_fill_zero(y, y_off, m * sizeof(float));
    static_cast<void>(a_rows);
    std::size_t a_rs, a_cs;
    strides(trans_a != 0, a_cols, a_rs, a_cs);
    // m + 64: the transposed variant's row index runs to the end of the last
    // group of 64. It is compared as m against the limit less 64, so that no
    // sum can wrap, even with a 32-bit size_t.
    if (!fits_u32({m, n, a_off / 4, a_cols, x_off / 4, y_off / 4}) || m > std::numeric_limits<std::uint32_t>::max() - 64)
        return fail(unsupported, "mtl5_vulkan_sgemv: a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_sgemv");   // lost while waiting for the lock
    // One workgroup per row, or per 64 rows of a transposed A (#1159), on a
    // two-dimensional grid.
    const bool        trans  = trans_a != 0 && n <= transposed_max_inner;
    const std::size_t groups = trans ? (m + 63) / 64 : m;
    const std::size_t max_x  = ctx().props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(groups, max_x), gy = (groups + gx - 1) / gx;
    if (gy > ctx().props.limits.maxComputeWorkGroupCount[1])
        return fail(unsupported, "mtl5_vulkan_sgemv: the product needs more workgroups than the device allows");
    gemv_shape shape{static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                     static_cast<std::uint32_t>(a_off / 4), static_cast<std::uint32_t>(a_rs), static_cast<std::uint32_t>(a_cs),
                     static_cast<std::uint32_t>(x_off / 4), static_cast<std::uint32_t>(y_off / 4)};
    const operand ops[3] = {operand_of({alloc_of(a), a_off / 4, a_rs, a_cs}, m, n, &shape.a_off),
                            {alloc_of(x), x_off / 4, x_off / 4 + n, &shape.x_off},
                            {alloc_of(y), y_off / 4, y_off / 4 + m, &shape.y_off}};
    const int rc = dispatch_locked(trans ? ctx().gemvt_pipeline : ctx().gemv_pipeline,
                                   trans ? ctx().gemvt_layout : ctx().gemv_layout, ops, &shape, sizeof shape,
                                   static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), "mtl5_vulkan_sgemv");
    if (rc == 0) sgemv_submissions.fetch_add(1);
    if (rc == 0 && trans) transposed_submissions.fetch_add(1);
    return rc;
}

/// r (m) = the reduction of each row of the m x n matrix A (#1123): op 0 the
/// maximum, 1 the sum, 2 the sum of squares. A is stored row-major as
/// a_rows x a_cols (n x m when col_major, else m x n). Offsets are in bytes.
/// The maximum of a row with no columns is the caller's to refuse: here n = 0
/// gives r = 0 for every op.
int mtl5_vulkan_srow_reduce(int op, std::size_t m, std::size_t n, int col_major,
                            const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                            void* r, std::size_t r_off) {
    if (!ready()) return not_ready("mtl5_vulkan_srow_reduce");
    if (op < 0 || op > 2) return fail(unsupported, "mtl5_vulkan_srow_reduce: op is not 0, 1 or 2");
    if (m == 0) return 0;   // nothing to write (and no grid to divide by)
    if (n == 0) return mtl5_vulkan_fill_zero(r, r_off, m * sizeof(float));
    static_cast<void>(a_rows);
    std::size_t a_rs, a_cs;
    strides(col_major != 0, a_cols, a_rs, a_cs);
    // n + 64: a lane's column index, stepping by the workgroup's 64, must not
    // wrap in the shader's 32 bits.
    if (!fits_u32({m, n + 64, a_off / 4, a_cols, r_off / 4}))
        return fail(unsupported, "mtl5_vulkan_srow_reduce: a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_srow_reduce");   // lost while waiting for the lock
    // A long row: many workgroups (#1170).
    if (const std::size_t block = row_block.load(); n > block)
        return srow_reduce_split_locked(op, m, n, {alloc_of(a), a_off / 4, a_rs, a_cs}, alloc_of(r), r_off / 4, block,
                                        "mtl5_vulkan_srow_reduce");
    // One workgroup per row, on a two-dimensional grid, as in sgemv.
    const std::size_t max_x = ctx().props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(m, max_x), gy = (m + gx - 1) / gx;
    if (gy > ctx().props.limits.maxComputeWorkGroupCount[1])
        return fail(unsupported, "mtl5_vulkan_srow_reduce: the matrix has more rows than the device has workgroups");
    rowreduce_shape shape{static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                          static_cast<std::uint32_t>(a_off / 4), static_cast<std::uint32_t>(a_rs),
                          static_cast<std::uint32_t>(a_cs), static_cast<std::uint32_t>(r_off / 4),
                          static_cast<std::uint32_t>(op)};
    // Binding 1 is not read by the shader: A is bound there too, with no
    // offset to rebase (shape.a_off is rebased once, for binding 0).
    const operand a_op = operand_of({alloc_of(a), a_off / 4, a_rs, a_cs}, m, n, &shape.a_off);
    operand unused = a_op;
    unused.off = nullptr;
    const operand ops[3] = {a_op, unused, {alloc_of(r), r_off / 4, r_off / 4 + m, &shape.r_off}};
    return dispatch_locked(ctx().rowreduce_pipeline, ctx().rowreduce_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), "mtl5_vulkan_srow_reduce");
}

/// y = the softmax of each row of the m x n matrix x (#1120); under a causal
/// mask (masked != 0), over row i's columns j <= i + offset, with the rest
/// of the row 0. x is stored row-major as x_rows x x_cols (n x m when
/// x_col_major, else m x n), and y likewise. Offsets are in bytes. y may be
/// x, the same elements in the same layout, for the softmax in place, which
/// runs srowsoftmax_inplace on the one buffer; any other overlap is the
/// caller's to avoid.
int mtl5_vulkan_srow_softmax(std::size_t m, std::size_t n, int masked, std::size_t offset,
                             int x_col_major, const void* x, std::size_t x_off, std::size_t x_rows, std::size_t x_cols,
                             int y_col_major, void* y, std::size_t y_off, std::size_t y_rows, std::size_t y_cols) {
    if (!ready()) return not_ready("mtl5_vulkan_srow_softmax");
    if (m == 0 || n == 0) return 0;
    static_cast<void>(x_rows);
    static_cast<void>(y_rows);
    // An offset that keeps every column is no mask, and the shader's offset
    // then fits in 32 bits.
    if (offset >= n) masked = 0;
    std::size_t x_rs, x_cs, y_rs, y_cs;
    strides(x_col_major != 0, x_cols, x_rs, x_cs);
    strides(y_col_major != 0, y_cols, y_rs, y_cs);
    // n + 64: an invocation's column index, stepping by the workgroup's 64,
    // must not wrap in the shader's 32 bits.
    if (!fits_u32({m, n + 64, x_off / 4, x_cols, y_off / 4, y_cols}))
        return fail(unsupported, "mtl5_vulkan_srow_softmax: a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_srow_softmax");   // lost while waiting for the lock
    // A long row: many workgroups (#1170).
    if (const std::size_t block = row_block.load(); n > block)
        return srow_softmax_split_locked(m, n, masked != 0, offset, {alloc_of(x), x_off / 4, x_rs, x_cs},
                                         {alloc_of(y), y_off / 4, y_rs, y_cs}, block, "mtl5_vulkan_srow_softmax");
    // One workgroup per row, on a two-dimensional grid, as in srow_reduce.
    const std::size_t max_x = ctx().props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(m, max_x), gy = (m + gx - 1) / gx;
    if (gy > ctx().props.limits.maxComputeWorkGroupCount[1])
        return fail(unsupported, "mtl5_vulkan_srow_softmax: the matrix has more rows than the device has workgroups");
    rowsoftmax_shape shape{static_cast<std::uint32_t>(m),      static_cast<std::uint32_t>(n),
                           static_cast<std::uint32_t>(x_off / 4), static_cast<std::uint32_t>(x_rs),
                           static_cast<std::uint32_t>(x_cs),   static_cast<std::uint32_t>(y_off / 4),
                           static_cast<std::uint32_t>(y_rs),   static_cast<std::uint32_t>(y_cs),
                           static_cast<std::uint32_t>(masked != 0 ? 1 : 0), static_cast<std::uint32_t>(masked != 0 ? offset : 0)};
    const operand y_op = operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, m, n, &shape.y_off);
    const bool    in_place = x == y && x_off == y_off && x_col_major == y_col_major && x_cols == y_cols;
    if (in_place) {
        // The shader reads x through binding 2 at y's offset. Bindings 0 and
        // 1 are not read: y is bound there too, with no offset to rebase.
        operand unused = y_op;
        unused.off = nullptr;
        const operand ops[3] = {unused, unused, y_op};
        return dispatch_locked(ctx().rowsoftmax_inplace_pipeline, ctx().rowsoftmax_inplace_layout, ops, &shape,
                               sizeof shape, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy),
                               "mtl5_vulkan_srow_softmax");
    }
    // Binding 1 is not read by the shader: X is bound there too, with no
    // offset to rebase (shape.x_off is rebased once, for binding 0).
    const operand x_op = operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, n, &shape.x_off);
    operand unused = x_op;
    unused.off = nullptr;
    const operand ops[3] = {x_op, unused, y_op};
    return dispatch_locked(ctx().rowsoftmax_pipeline, ctx().rowsoftmax_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), "mtl5_vulkan_srow_softmax");
}

/// y = the layer norm (layer != 0: (x - mean) / sqrt(var + eps) * g + b) or
/// the RMS norm (x / sqrt(mean(x^2) + eps) * g; b is not read) of each row of
/// the m x n matrix x (#1121). x and y are stored as in
/// mtl5_vulkan_srow_softmax; g and b have n elements. Offsets are in bytes.
/// y may be x, the same elements in the same layout, which runs
/// srownorm_inplace; any other overlap is the caller's to avoid.
int mtl5_vulkan_srow_norm(int layer, std::size_t m, std::size_t n, float eps,
                          int x_col_major, const void* x, std::size_t x_off, std::size_t x_rows, std::size_t x_cols,
                          const void* g, std::size_t g_off, const void* b, std::size_t b_off,
                          int y_col_major, void* y, std::size_t y_off, std::size_t y_rows, std::size_t y_cols) {
    if (!ready()) return not_ready("mtl5_vulkan_srow_norm");
    if (m == 0 || n == 0) return 0;
    static_cast<void>(x_rows);
    static_cast<void>(y_rows);
    if (layer == 0) {   // RMS norm: b is not read; bind g in its place
        b     = g;
        b_off = g_off;
    }
    std::size_t x_rs, x_cs, y_rs, y_cs;
    strides(x_col_major != 0, x_cols, x_rs, x_cs);
    strides(y_col_major != 0, y_cols, y_rs, y_cs);
    // n + 64: an invocation's column index, stepping by the workgroup's 64,
    // must not wrap in the shader's 32 bits (its blocks stop before they
    // step past the row).
    if (!fits_u32({m, n + 64, x_off / 4, x_cols, y_off / 4, y_cols, g_off / 4, b_off / 4}))
        return fail(unsupported, "mtl5_vulkan_srow_norm: a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_srow_norm");   // lost while waiting for the lock
    // A long row: many workgroups (#1170).
    if (const std::size_t block = row_block.load(); n > block)
        return srow_norm_split_locked(layer != 0, m, n, eps, {alloc_of(x), x_off / 4, x_rs, x_cs},
                                      {alloc_of(y), y_off / 4, y_rs, y_cs}, {alloc_of(g), g_off / 4, 0, 1},
                                      {alloc_of(b), b_off / 4, 0, 1}, block, "mtl5_vulkan_srow_norm");
    const std::size_t max_x = ctx().props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(m, max_x), gy = (m + gx - 1) / gx;
    if (gy > ctx().props.limits.maxComputeWorkGroupCount[1])
        return fail(unsupported, "mtl5_vulkan_srow_norm: the matrix has more rows than the device has workgroups");
    rownorm_shape shape{static_cast<std::uint32_t>(m),       static_cast<std::uint32_t>(n),
                        static_cast<std::uint32_t>(x_off / 4), static_cast<std::uint32_t>(x_rs),
                        static_cast<std::uint32_t>(x_cs),    static_cast<std::uint32_t>(y_off / 4),
                        static_cast<std::uint32_t>(y_rs),    static_cast<std::uint32_t>(y_cs),
                        static_cast<std::uint32_t>(g_off / 4), static_cast<std::uint32_t>(b_off / 4),
                        static_cast<std::uint32_t>(layer != 0 ? 0 : 1), eps};
    const operand g_op = operand_of({alloc_of(g), g_off / 4, 0, 1}, 1, n, &shape.g_off);
    const operand b_op = operand_of({alloc_of(b), b_off / 4, 0, 1}, 1, n, &shape.b_off);
    const operand y_op = operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, m, n, &shape.y_off);
    const bool    in_place = x == y && x_off == y_off && x_col_major == y_col_major && x_cols == y_cols;
    if (in_place) {
        // The shader reads x through binding 2 at y's offset; binding 0 is not
        // read: y is bound there too, with no offset to rebase.
        operand unused = y_op;
        unused.off = nullptr;
        const operand ops[3] = {unused, g_op, y_op};
        return dispatch_locked(ctx().rownorm_inplace_pipeline, ctx().rownorm_inplace_layout, ops, &shape, sizeof shape,
                               static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), "mtl5_vulkan_srow_norm",
                               0, &b_op);
    }
    const operand x_op = operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, n, &shape.x_off);
    const operand ops[3] = {x_op, g_op, y_op};
    return dispatch_locked(ctx().rownorm_pipeline, ctx().rownorm_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), "mtl5_vulkan_srow_norm", 0,
                           &b_op);
}

/// c = act(c + b) + r, or with r_mul act(c + b) * r, element by element
/// (#1122, #1137), then with has_t each row i scaled by its attention
/// temperature, 1 + t_scale ln(floor((t_pos0 + i) / t_len) + 1): c and r are m x n and
/// stored as in mtl5_vulkan_srow_softmax, b has n elements; act is
/// mtl::activation's code. b and r may be null (not read). Offsets are in
/// bytes. b or r over c's storage is the caller's to avoid.
int mtl5_vulkan_sepilogue(std::size_t m, std::size_t n, int act, int c_col_major, void* c, std::size_t c_off,
                          std::size_t c_rows, std::size_t c_cols, const void* b, std::size_t b_off, int r_col_major,
                          const void* r, std::size_t r_off, std::size_t r_rows, std::size_t r_cols, int r_mul,
                          int has_t, std::size_t t_pos0, std::size_t t_len, float t_scale) {
    if (!ready()) return not_ready("mtl5_vulkan_sepilogue");
    if (m == 0 || n == 0) return 0;
    static_cast<void>(c_rows);
    static_cast<void>(r_rows);
    std::size_t c_rs, c_cs, r_rs = 0, r_cs = 0;
    strides(c_col_major != 0, c_cols, c_rs, c_cs);
    if (r != nullptr) strides(r_col_major != 0, r_cols, r_rs, r_cs);
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_sepilogue");   // lost while waiting for the lock
    const std::size_t total = m * n;
    const std::size_t groups =
        std::min<std::size_t>((total + 127) / 128, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // The shader's element index steps by groups * 128 (its workgroup) and
    // must not wrap in 32 bits.
    if (total / n != m || !fits_u32({m, n, total + groups * 128, c_off / 4, c_cols, r_off / 4, r_cols, b_off / 4}) ||
        (has_t != 0 && (t_len == 0 || !fits_u32({t_len, t_pos0, t_pos0 + m}))))
        return fail(unsupported, "mtl5_vulkan_sepilogue: a size or offset exceeds 32 bits");
    epilogue_shape shape{static_cast<std::uint32_t>(m),        static_cast<std::uint32_t>(n),
                         static_cast<std::uint32_t>(c_off / 4), static_cast<std::uint32_t>(c_rs),
                         static_cast<std::uint32_t>(c_cs),     static_cast<std::uint32_t>(r_off / 4),
                         static_cast<std::uint32_t>(r_rs),     static_cast<std::uint32_t>(r_cs),
                         static_cast<std::uint32_t>(b_off / 4), static_cast<std::uint32_t>(c_col_major != 0),
                         static_cast<std::uint32_t>(act),      static_cast<std::uint32_t>(b != nullptr),
                         static_cast<std::uint32_t>(r == nullptr ? 0 : r_mul != 0 ? 2 : 1),
                         static_cast<std::uint32_t>(has_t != 0), static_cast<std::uint32_t>(has_t != 0 ? t_pos0 : 0),
                         static_cast<std::uint32_t>(has_t != 0 ? t_len : 1), t_scale};
    const operand c_op = operand_of({alloc_of(c), c_off / 4, c_rs, c_cs}, m, n, &shape.c_off);
    // An absent b or r: c is bound in its place, not read, with no offset to
    // rebase.
    operand unused = c_op;
    unused.off = nullptr;
    const operand r_op = r != nullptr ? operand_of({alloc_of(r), r_off / 4, r_rs, r_cs}, m, n, &shape.r_off) : unused;
    const operand b_op = b != nullptr ? operand_of({alloc_of(b), b_off / 4, 0, 1}, 1, n, &shape.b_off) : unused;
    const operand ops[3] = {r_op, b_op, c_op};
    return dispatch_locked(ctx().epilogue_pipeline, ctx().epilogue_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(groups), 1, "mtl5_vulkan_sepilogue");
}

/// Rotary position embedding over the rows of x, inside srope.comp (#1137):
/// x is m x n, stored as in mtl5_vulkan_srow_softmax; row r is at position
/// pos0 + r; f has head_dim / 2 factors, or is null (every factor 1). Offsets
/// are in bytes. f over x's storage is the caller's to avoid.
int mtl5_vulkan_srope(std::size_t m, std::size_t n, int x_col_major, void* x, std::size_t x_off, std::size_t x_cols,
                      const void* f, std::size_t f_off, std::size_t head_dim, std::size_t pos0, float theta_scale,
                      int neox, float freq_scale, float ext_factor, float attn_factor, float corr_low,
                      float corr_high) {
    const char* what = "mtl5_vulkan_srope";
    if (!ready()) return not_ready(what);
    if (m == 0 || n == 0) return 0;
    if (head_dim == 0 || head_dim % 2 != 0 || n % head_dim != 0)
        return fail(unsupported, std::string(what) + ": head_dim must be even, not 0, and divide n");
    std::size_t x_rs, x_cs;
    strides(x_col_major != 0, x_cols, x_rs, x_cs);
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t pairs = m * (n / 2);
    const std::size_t groups =
        std::min<std::size_t>((pairs + 127) / 128, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // The shader's pair index steps by groups * 128 and must not wrap in 32
    // bits; positions, element indices and offsets are 32-bit too.
    if (pairs / (n / 2) != m || !fits_u32({m, n, pairs + groups * 128, x_off / 4, x_cols, f_off / 4, head_dim}) ||
        !fits_u32({pos0, pos0 + (m - 1)}) || pos0 + (m - 1) < pos0)
        return fail(unsupported, std::string(what) + ": a size, offset or position exceeds 32 bits");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    rope_shape shape{u32(m),        u32(n),        u32(x_off / 4), u32(x_rs),     u32(x_cs),
                     u32(f_off / 4), u32(f != nullptr), u32(head_dim), u32(pos0), u32(neox != 0),
                     theta_scale,   freq_scale,    ext_factor,     attn_factor,   corr_low,
                     corr_high};
    const operand x_op = operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, n, &shape.x_off);
    // Absent factors: x is bound in their place, not read, with no offset to
    // rebase.
    operand unused = x_op;
    unused.off     = nullptr;
    const operand f_op = f != nullptr ? operand_of({alloc_of(f), f_off / 4, 0, 1}, 1, head_dim / 2, &shape.f_off) : unused;
    const operand ops[3] = {f_op, unused, x_op};   // binding 1 is not read
    return dispatch_locked(ctx().rope_pipeline, ctx().rope_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(groups), 1, what);
}

/// y = the s x s patch merge of the grid of patch rows x, inside
/// spixelshuffle.comp (#1148): x is m x n with m = grid_w grid_h, y m / s^2 x
/// s^2 n. Offsets are in bytes; y over x's storage is the caller's to avoid.
int mtl5_vulkan_spixel_shuffle(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                               int y_col_major, void* y, std::size_t y_off, std::size_t grid_w, std::size_t s) {
    const char* what = "mtl5_vulkan_spixel_shuffle";
    if (!ready()) return not_ready(what);
    if (m == 0 || n == 0) return 0;
    if (s == 0 || grid_w == 0 || m % grid_w != 0 || grid_w % s != 0 || (m / grid_w) % s != 0)
        return fail(unsupported, std::string(what) + ": the grid is not made of s x s blocks");
    const std::size_t total = m * n;
    if (total / n != m || s > 0xffffu || n > 0xffffffffu / (s * s))
        return fail(unsupported, std::string(what) + ": a size exceeds 32 bits");
    const std::size_t ym = m / (s * s), yn = n * s * s;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t groups =
        std::min<std::size_t>((total + 127) / 128, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // 32-bit indices: the element count plus a grid's step, and the offsets.
    if (!fits_u32({m, n, total + groups * 128, x_off / 4, y_off / 4}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    std::size_t x_rs, x_cs, y_rs, y_cs;
    strides(x_col_major != 0, x_col_major != 0 ? m : n, x_rs, x_cs);
    strides(y_col_major != 0, y_col_major != 0 ? ym : yn, y_rs, y_cs);
    pixelshuffle_shape shape{u32(m),    u32(n),    u32(x_off / 4), u32(x_rs), u32(x_cs), u32(y_off / 4),
                             u32(y_rs), u32(y_cs), u32(grid_w),    u32(s),    u32(y_col_major != 0)};
    const operand x_op = operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, n, &shape.x_off);
    operand unused = x_op;   // binding 1 is not read
    unused.off     = nullptr;
    const operand ops[3] = {x_op, unused, operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, ym, yn, &shape.y_off)};
    return dispatch_locked(ctx().pixelshuffle_pipeline, ctx().pixelshuffle_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(groups), 1, what);
}

/// y(i, j) = x(i, j) + t(i, j) for the m x n x and y, inside saddrows.comp
/// (#1148): t has t_rows >= m rows. Offsets are in bytes; y may be x or t,
/// but not both, and runs saddrows_inplace then; it must not overlap them
/// otherwise.
int mtl5_vulkan_sadd_rows(std::size_t m, std::size_t n, int x_col_major, const void* x, std::size_t x_off,
                          std::size_t t_rows, int t_col_major, const void* t, std::size_t t_off, int y_col_major,
                          void* y, std::size_t y_off) {
    const char* what = "mtl5_vulkan_sadd_rows";
    if (!ready()) return not_ready(what);
    if (m == 0 || n == 0) return 0;
    if (t_rows < m) return fail(unsupported, std::string(what) + ": the table has fewer rows than X");
    const std::size_t total = m * n;
    if (total / n != m || t_rows > 0xffffffffu / n)
        return fail(unsupported, std::string(what) + ": a size exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t groups =
        std::min<std::size_t>((total + 127) / 128, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // 32-bit indices: the element count plus a grid's step, and the offsets.
    if (!fits_u32({m, n, total + groups * 128, x_off / 4, t_off / 4, y_off / 4}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    std::size_t x_rs, x_cs, t_rs, t_cs, y_rs, y_cs;
    strides(x_col_major != 0, x_col_major != 0 ? m : n, x_rs, x_cs);
    strides(t_col_major != 0, t_col_major != 0 ? t_rows : n, t_rs, t_cs);
    strides(y_col_major != 0, y_col_major != 0 ? m : n, y_rs, y_cs);
    // y the same elements as x, or as t: saddrows_inplace, which reads y
    // through binding 2 and the other operand through binding 1, at t's
    // offset and strides. Binding 0 is not read then.
    const bool y_is_x = x == y && x_off == y_off && x_col_major == y_col_major;
    const bool y_is_t = t == y && t_off == y_off && t_col_major == y_col_major && (t_col_major == 0 || t_rows == m);
    if (y_is_x && y_is_t) return fail(unsupported, std::string(what) + ": y is both x and t");
    const void*       o     = y_is_t ? x : t;
    const std::size_t o_off = y_is_t ? x_off : t_off, o_rs = y_is_t ? x_rs : t_rs, o_cs = y_is_t ? x_cs : t_cs;
    addrows_shape shape{u32(m),         u32(n),    u32(x_off / 4), u32(x_rs), u32(x_cs), u32(o_off / 4),
                        u32(o_rs),      u32(o_cs), u32(y_off / 4), u32(y_rs), u32(y_cs), u32(y_col_major != 0)};
    const operand y_op = operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, m, n, &shape.y_off);
    const operand o_op = operand_of({alloc_of(o), o_off / 4, o_rs, o_cs}, m, n, &shape.t_off);
    if (y_is_x || y_is_t) {
        operand unused = o_op;   // binding 0 is not read: the other operand again, no offset to rebase
        unused.off     = nullptr;
        const operand ops[3] = {unused, o_op, y_op};
        return dispatch_locked(ctx().addrows_inplace_pipeline, ctx().addrows_inplace_layout, ops, &shape, sizeof shape,
                               static_cast<std::uint32_t>(groups), 1, what);
    }
    const operand ops[3] = {operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, n, &shape.x_off), o_op, y_op};
    return dispatch_locked(ctx().addrows_pipeline, ctx().addrows_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(groups), 1, what);
}

/// y(i, :) = x(i, :) + row i of block-quantized w, decoded inside
/// sblockgather.comp built with ADD_ROWS (#1148): w has rows of row_bytes
/// bytes of encoded blocks of `scheme`, x and y are m x cols. Offsets are in
/// bytes; W's is a multiple of 4. y may be x, and must not overlap it
/// otherwise.
int mtl5_vulkan_sblock_add_rows(int scheme, std::size_t m, std::size_t cols, std::size_t row_bytes, const void* w,
                                std::size_t w_off, int x_col_major, const void* x, std::size_t x_off,
                                int y_col_major, void* y, std::size_t y_off) {
    const char* what = "mtl5_vulkan_sblock_add_rows";
    if (!ready()) return not_ready(what);
    if (scheme < 0 || scheme > 8) return fail(unsupported, std::string(what) + ": no kernel decodes the scheme");
    if (m == 0 || cols == 0) return 0;   // nothing to write
    if (w_off % 4 != 0) return fail(unsupported, std::string(what) + ": W's offset is not a multiple of 4");
    const std::size_t bytes = m * row_bytes, elems = m * cols;
    // The shader's byte index into the m rows of W it reads, and its element
    // indices into X and Y, in 32 bits.
    if (bytes / m != row_bytes || elems / m != cols ||
        !fits_u32({m, cols + 128, row_bytes, w_off + bytes, x_off / 4 + elems, y_off / 4 + elems}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t gx = std::min<std::size_t>(m, ctx().props.limits.maxComputeWorkGroupCount[0]);
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    std::size_t x_rs, x_cs, y_rs, y_cs;
    strides(x_col_major != 0, x_col_major != 0 ? m : cols, x_rs, x_cs);
    strides(y_col_major != 0, y_col_major != 0 ? m : cols, y_rs, y_cs);
    blockaddrows_shape shape{u32(scheme),    u32(m),    u32(cols),         u32(row_bytes), u32(w_off / 4), u32(x_off / 4),
                             u32(y_off / 4), u32(y_rs), u32(y_cs),         u32(x_rs),      u32(x_cs)};
    const operand w_op = operand_of({alloc_of(w), w_off / 4, 0, 1}, 1, (bytes + 3) / 4, &shape.w_off);
    const operand y_op = operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, m, cols, &shape.y_off);
    if (x == y && x_off == y_off && x_col_major == y_col_major) {
        // Y the same elements as X: the INPLACE build reads X through binding
        // 2, and binding 1 is not read: W again, no offset to rebase.
        operand unused = w_op;
        unused.off     = nullptr;
        const operand ops[3] = {w_op, unused, y_op};
        return dispatch_locked(ctx().blockaddrows_inplace_pipeline, ctx().blockaddrows_inplace_layout, ops, &shape,
                               sizeof shape, u32(gx), 1, what);
    }
    const operand ops[3] = {w_op, operand_of({alloc_of(x), x_off / 4, x_rs, x_cs}, m, cols, &shape.x_off), y_op};
    return dispatch_locked(ctx().blockaddrows_pipeline, ctx().blockaddrows_layout, ops, &shape, sizeof shape, u32(gx),
                           1, what);
}

/// Rows pos0 .. pos0 + m - 1 of the binary16 caches kc and vc (row-major,
/// rows of c halves) = k and v (m x c), rounded, inside skvappend.comp
/// (#1137). Offsets are in bytes; the caches' are even.
int mtl5_vulkan_skv_append(std::size_t m, std::size_t c, int k_col_major, const void* k, std::size_t k_off,
                           int v_col_major, const void* v, std::size_t v_off, void* kc, std::size_t kc_off,
                           void* vc, std::size_t vc_off, std::size_t pos0) {
    const char* what = "mtl5_vulkan_skv_append";
    if (!ready()) return not_ready(what);
    if (m == 0 || c == 0) return 0;
    if (kc_off % 2 != 0 || vc_off % 2 != 0) return fail(unsupported, std::string(what) + ": a cache's offset is odd");
    const std::size_t total = m * c;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t groups =
        std::min<std::size_t>((total + 127) / 128, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // 32-bit indices: the element count plus a grid's step, the caches' half
    // index of the last row written, the operands' offsets.
    const std::size_t end = pos0 + m;   // rows written: pos0 .. end - 1
    if (total / c != m || end < pos0 || end > 0xffffffffu / c ||
        !fits_u32({total + groups * 128, k_off / 4, v_off / 4, kc_off / 2 + end * c, vc_off / 2 + end * c}))
        return fail(unsupported, std::string(what) + ": a size, offset or position exceeds 32 bits");
    const auto u32 = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
    std::size_t k_rs, k_cs, v_rs, v_cs;
    strides(k_col_major != 0, k_col_major != 0 ? m : c, k_rs, k_cs);
    strides(v_col_major != 0, v_col_major != 0 ? m : c, v_rs, v_cs);
    kvappend_shape shape{u32(m), u32(c), u32(k_off / 4), u32(k_rs), u32(k_cs), u32(v_off / 4), u32(v_rs), u32(v_cs),
                         u32(kc_off / 4), u32(kc_off / 2 % 2), u32(vc_off / 4), u32(vc_off / 2 % 2), u32(pos0)};
    // A cache's operand: the words over rows pos0 .. end - 1, its offset word
    // the one its row 0 starts in (the shader adds the half's parity).
    const auto cache_op = [&](void* a, std::size_t off, std::uint32_t* word) {
        const std::size_t h0 = off / 2 + pos0 * c, h1 = off / 2 + end * c;
        return operand{alloc_of(a), h0 / 2, (h1 + 1) / 2, word};
    };
    const operand kc_op = cache_op(kc, kc_off, &shape.kc_off), vc_op = cache_op(vc, vc_off, &shape.vc_off);
    const operand ops[3] = {operand_of({alloc_of(k), k_off / 4, k_rs, k_cs}, m, c, &shape.k_off),
                            operand_of({alloc_of(v), v_off / 4, v_rs, v_cs}, m, c, &shape.v_off), kc_op};
    return dispatch_locked(ctx().kvappend_pipeline, ctx().kvappend_layout, ops, &shape, sizeof shape,
                           static_cast<std::uint32_t>(groups), 1, what, 0, &vc_op);
}

/// Causal grouped-query attention of q's m rows over the binary16 caches
/// (row-major, rows of n_kv * hd halves), inside sattention.comp (#1137):
/// query head h on KV head h / (n_heads / n_kv), row i over cache rows 0 ..
/// pos0 + i. Offsets are in bytes; the caches' are even.
int mtl5_vulkan_sattention(std::size_t m, std::size_t n_heads, std::size_t n_kv, std::size_t hd, std::size_t pos0,
                           std::size_t max_ctx, int q_col_major, const void* q, std::size_t q_off, const void* kc,
                           std::size_t kc_off, const void* vc, std::size_t vc_off, int o_col_major, void* o,
                           std::size_t o_off, float scale) {
    const char* what = "mtl5_vulkan_sattention";
    if (!ready()) return not_ready(what);
    if (m == 0 || n_heads == 0) return 0;
    if (hd == 0 || hd > 256 || n_kv == 0 || n_heads % n_kv != 0)
        return fail(unsupported, std::string(what) + ": head_dim must be 1 .. 256, and n_kv divide n_heads");
    if (kc_off % 2 != 0 || vc_off % 2 != 0) return fail(unsupported, std::string(what) + ": a cache's offset is odd");
    const std::size_t qc = n_heads * hd, row = n_kv * hd, work = m * n_heads, end = pos0 + m;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t groups = std::min<std::size_t>(work, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // 32-bit indices: Q's and O's elements, the caches' half index of the
    // last row read, the (row, head) count plus a grid's step, and the
    // positions plus the shader's step of 128, so no loop over them wraps.
    if (qc / hd != n_heads || row / hd != n_kv || work / m != n_heads || end < pos0 || end > max_ctx ||
        qc > 0xffffffffu / m || end > 0xffffffffu / row || end > 0xffffffffu - 128u ||
        !fits_u32({work + groups, q_off / 4, o_off / 4, kc_off / 2 + end * row, vc_off / 2 + end * row}))
        return fail(unsupported, std::string(what) + ": a size, offset or position exceeds 32 bits");
    const auto u32 = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
    std::size_t q_rs, q_cs, o_rs, o_cs;
    strides(q_col_major != 0, q_col_major != 0 ? m : qc, q_rs, q_cs);
    strides(o_col_major != 0, o_col_major != 0 ? m : qc, o_rs, o_cs);
    attention_shape shape{u32(m),         u32(n_heads),     u32(n_kv),           u32(hd),
                          u32(pos0),      u32(q_off / 4),   u32(q_rs),           u32(q_cs),
                          u32(o_off / 4), u32(o_rs),        u32(o_cs),           u32(kc_off / 4),
                          u32(kc_off / 2 % 2), u32(vc_off / 4), u32(vc_off / 2 % 2), 0u,
                          0u,             scale};
    // A cache's operand: the words over rows 0 .. end - 1.
    const auto cache_op = [&](const void* a, std::size_t off, std::uint32_t* word) {
        return operand{alloc_of(a), off / 4, (off / 2 + end * row + 1) / 2, word};
    };
    // A driver resets a job that runs too long (see dispatch_budget_flops):
    // the (row, head) pairs are split into submissions of at most the
    // budget, each pair counted as the shader computes it, three passes of
    // scores and one of the weighted sum over its positions; a submission is
    // never less than one pair. dispatch_locked rebases the offsets, so each
    // submission's shape starts from the same words.
    const double budget = dispatch_budget_flops.load();
    const attention_shape base = shape;
    for (std::size_t b0 = 0; b0 < work;) {
        std::size_t b1   = b0;
        double      cost = 0;
        while (b1 < work) {
            const double pair = double(pos0 + b1 / n_heads + 1) * (8.0 * double(hd) + 5.0);
            if (b1 > b0 && !(cost + pair <= budget)) break;
            cost += pair;
            ++b1;
        }
        shape    = base;
        shape.b0 = u32(b0);
        shape.b1 = u32(b1);
        const operand vc_op = cache_op(vc, vc_off, &shape.vc_off);
        const operand ops[3] = {operand_of({alloc_of(q), q_off / 4, q_rs, q_cs}, m, qc, &shape.q_off),
                                cache_op(kc, kc_off, &shape.kc_off),
                                operand_of({alloc_of(o), o_off / 4, o_rs, o_cs}, m, qc, &shape.o_off)};
        if (int rc = dispatch_locked(ctx().attention_pipeline, ctx().attention_layout, ops, &shape, sizeof shape,
                                     static_cast<std::uint32_t>(std::min(groups, b1 - b0)), 1, what, cost, &vc_op);
            rc != 0)
            return rc;
        b0 = b1;
    }
    return 0;
}

/// Bidirectional attention of q's m rows over every row of k and v (n rows
/// of n_kv * hd floats), inside sattention.comp built with SELF (#1148):
/// query head h on KV head h / (n_heads / n_kv). Offsets are in bytes; o
/// overlaps no operand.
int mtl5_vulkan_sself_attention(std::size_t m, std::size_t n, std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                int q_col_major, const void* q, std::size_t q_off, int k_col_major, const void* k,
                                std::size_t k_off, int v_col_major, const void* v, std::size_t v_off,
                                int o_col_major, void* o, std::size_t o_off, float scale) {
    const char* what = "mtl5_vulkan_sself_attention";
    if (!ready()) return not_ready(what);
    if (m == 0 || n_heads == 0) return 0;
    if (hd == 0 || hd > 256 || n_kv == 0 || n_heads % n_kv != 0 || n == 0)
        return fail(unsupported, std::string(what) + ": head_dim must be 1 .. 256, n_kv divide n_heads, and n be at least 1");
    const std::size_t qc = n_heads * hd, kc = n_kv * hd, work = m * n_heads;
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const std::size_t groups = std::min<std::size_t>(work, ctx().props.limits.maxComputeWorkGroupCount[0]);
    // 32-bit indices: each operand's elements, the (row, head) count plus a
    // grid's step, and the positions plus the shader's step of 128, so no
    // loop over them wraps.
    if (qc / hd != n_heads || kc / hd != n_kv || work / m != n_heads || qc > 0xffffffffu / m ||
        kc > 0xffffffffu / n || n > 0xffffffffu - 128u ||
        !fits_u32({work + groups, q_off / 4 + m * qc, o_off / 4 + m * qc, k_off / 4 + n * kc, v_off / 4 + n * kc}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    const auto u32 = [](std::size_t x) { return static_cast<std::uint32_t>(x); };
    std::size_t q_rs, q_cs, k_rs, k_cs, v_rs, v_cs, o_rs, o_cs;
    strides(q_col_major != 0, q_col_major != 0 ? m : qc, q_rs, q_cs);
    strides(k_col_major != 0, k_col_major != 0 ? n : kc, k_rs, k_cs);
    strides(v_col_major != 0, v_col_major != 0 ? n : kc, v_rs, v_cs);
    strides(o_col_major != 0, o_col_major != 0 ? m : qc, o_rs, o_cs);
    const self_attention_shape base{u32(m),         u32(n_heads),   u32(n_kv),      u32(hd),   u32(n),
                                    u32(q_off / 4), u32(q_rs),      u32(q_cs),      u32(o_off / 4),
                                    u32(o_rs),      u32(o_cs),      u32(k_off / 4), u32(k_rs), u32(k_cs),
                                    u32(v_off / 4), u32(v_rs),      u32(v_cs),      0u,        0u,
                                    scale};
    // A driver resets a job that runs too long (see dispatch_budget_flops):
    // the (row, head) pairs are split into submissions of at most the budget,
    // each pair counted as the shader computes it, three passes of scores and
    // one of the weighted sum over its n positions; a submission is never
    // less than one pair. dispatch_locked rebases the offsets, so each
    // submission's shape starts from the same elements.
    const double budget = dispatch_budget_flops.load();
    const double pair   = double(n) * (8.0 * double(hd) + 5.0);
    for (std::size_t b0 = 0; b0 < work;) {
        std::size_t b1   = b0;
        double      cost = 0;
        while (b1 < work) {
            if (b1 > b0 && !(cost + pair <= budget)) break;
            cost += pair;
            ++b1;
        }
        self_attention_shape shape = base;
        shape.b0                   = u32(b0);
        shape.b1                   = u32(b1);
        const operand v_op = operand_of({alloc_of(v), v_off / 4, v_rs, v_cs}, n, kc, &shape.v_off);
        const operand ops[3] = {operand_of({alloc_of(q), q_off / 4, q_rs, q_cs}, m, qc, &shape.q_off),
                                operand_of({alloc_of(k), k_off / 4, k_rs, k_cs}, n, kc, &shape.k_off),
                                operand_of({alloc_of(o), o_off / 4, o_rs, o_cs}, m, qc, &shape.o_off)};
        if (int rc = dispatch_locked(ctx().selfattention_pipeline, ctx().selfattention_layout, ops, &shape,
                                     sizeof shape, static_cast<std::uint32_t>(std::min(groups, b1 - b0)), 1, what,
                                     cost, &v_op);
            rc != 0)
            return rc;
        b0 = b1;
    }
    return 0;
}

/// C_i (m x n) = alpha * A_i (m x k) * B_i (k x n) + beta * C_i for i < count
/// (#1119), each operand a block as the product uses it. All the products are
/// recorded into as few submissions as the dispatch budget allows, and waited
/// for once. Each runs through sgemm_locked, so a long inner index is split
/// as for one product:
///   - alpha == 1, beta == 0: into C_i;
///   - alpha == 1, beta == 1: added to C_i (the UPDATE build);
///   - otherwise into one scratch block, reused for every product, and then
///     C_i = beta * C_i + alpha * P through saxpy2d.comp.
/// With alpha == 0 or k == 0 neither A nor B is read (their blocks may name
/// no storage): C_i = beta * C_i. beta == 0 does not read C. The caller has
/// checked that no two C_i overlap, and that no C_i overlaps an A_j or B_j.
int mtl5_vulkan_sgemm_many(std::size_t count, std::size_t m, std::size_t n, std::size_t k, float alpha, float beta,
                           const mtl5_vulkan_block* a, const mtl5_vulkan_block* b, const mtl5_vulkan_block* c) {
    const char* what = "mtl5_vulkan_sgemm_many";
    if (!ready()) return not_ready(what);
    if (count == 0 || m == 0 || n == 0) return 0;   // nothing to write
    const bool reads = k != 0 && alpha != 0.0f;
    if (!reads && beta == 1.0f) return 0;         // C_i = C_i
    // Every offset, stride and last element the shaders address fits 32 bits.
    const auto fits = [&](const mtl5_vulkan_block& x, std::size_t rows, std::size_t cols) {
        return x.offset % sizeof(float) == 0 && fits_u32({x.offset / 4, x.rs, x.cs}) &&
               fits_u32({x.offset / 4 + (rows - 1) * x.rs + (cols - 1) * x.cs});
    };
    for (std::size_t i = 0; i < count; ++i)
        if (!fits(c[i], m, n) || (reads && (!fits(a[i], m, k) || !fits(b[i], k, n))))
            return fail(unsupported, std::string(what) + ": a size, stride or offset exceeds 32 bits");
    if (!fits_u32({m, n, k}))
        return fail(unsupported, std::string(what) + ": a size exceeds 32 bits");
    const auto block = [](const mtl5_vulkan_block& x) { return strided{alloc_of(x.object), x.offset / 4, x.rs, x.cs}; };
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    // Into C_i directly with alpha == 1 and beta == 0; with beta == 1 too, as
    // an update, unless the inner index is split: the update adds each part
    // to C_i, as (C + P1) + P2, where the product's own parts sum first, as
    // C + (P1 + P2), which an unsplit update and the host give. Otherwise
    // through the scratch block P (m x n, row-major), where the parts sum.
    const auto direct_for = [&](std::size_t i) {
        if (alpha != 1.0f) return false;
        if (beta == 0.0f) return true;
        return beta == 1.0f && gemm_k_parts(gemm_x_cols(m, n, block(a[i]), block(b[i])), k) == 1;
    };
    bool direct = true;   // every product: no scratch block is needed
    for (std::size_t i = 0; reads && i < count && direct; ++i) direct = direct_for(i);
    allocation* scratch = nullptr;
    if (reads && !direct) {
        scratch = new_allocation(m * n * sizeof(float), role::device, what);
        if (scratch == nullptr) return last_code;
    }
    const allocation_owner scratch_owner{scratch};
    // After the scratch block, so that it waits for the GPU before the block
    // is freed.
    batch rec(what);   // on a stream: the stream's recorder
    for (std::size_t i = 0; i < count; ++i) {
        const strided ci = block(c[i]);
        int rc = 0;
        if (!reads) {
            // alpha * P is 0 without reading P (saxpy2d.comp), so C_i is bound
            // in its place.
            rc = axpy_locked(m, n, ci, ci, 0.0f, beta, whole, what);
        } else if (direct_for(i)) {
            rc = sgemm_locked(m, n, k, block(a[i]), block(b[i]), ci, beta == 1.0f, what);
        } else {
            const strided p{scratch, 0, n, 1};
            rc = sgemm_locked(m, n, k, block(a[i]), block(b[i]), p, false, what);
            if (rc == 0) rc = axpy_locked(m, n, p, ci, alpha, beta, whole, what);
        }
        if (rc != 0) return rc;
    }
    return rec.wait();
}

/// y (rows) = W x (cols) for block-quantized W (#1124): `rows` rows of
/// `row_bytes` bytes of encoded blocks of `scheme` (device_block_scheme_v),
/// decoded inside sblockgemv.comp. Offsets are in bytes; W's is a multiple of
/// 4, since the shader reads it as words. cols is a multiple of 32, but for a
/// one-element scheme.
int mtl5_vulkan_sblock_gemv(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes, const void* w,
                            std::size_t w_off, const void* x, std::size_t x_off, void* y, std::size_t y_off) {
    const char* what = "mtl5_vulkan_sblock_gemv";
    if (!ready()) return not_ready(what);
    if (scheme < 0 || scheme > 8) return fail(unsupported, std::string(what) + ": no kernel decodes the scheme");
    if (rows == 0) return 0;   // nothing to write
    if (cols == 0) return mtl5_vulkan_fill_zero(y, y_off, rows * sizeof(float));
    // One-element schemes (7 f16, 8 bf16) take any cols; the others come in units of 32.
    if ((scheme < 7 && cols % 32 != 0) || w_off % 4 != 0)
        return fail(unsupported, std::string(what) + ": cols is not a multiple of 32, or W's offset of 4");
    const std::size_t bytes = rows * row_bytes;
    // The shader's byte index into W, and an invocation's unit index, in 32 bits.
    if (bytes / rows != row_bytes || !fits_u32({rows, cols + 64 * 32, row_bytes, w_off + bytes, x_off / 4, y_off / 4}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    // One workgroup per row, on a two-dimensional grid, as in srowreduce.
    const std::size_t max_x = ctx().props.limits.maxComputeWorkGroupCount[0];
    const std::size_t gx = std::min(rows, max_x), gy = (rows + gx - 1) / gx;
    if (gy > ctx().props.limits.maxComputeWorkGroupCount[1])
        return fail(unsupported, std::string(what) + ": W has more rows than the device has workgroups");
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    blockgemv_shape shape{u32(scheme), u32(rows), u32(cols), u32(row_bytes), u32(w_off / 4), u32(x_off / 4),
                          u32(y_off / 4)};
    // W as words: the ones its bytes touch.
    const operand ops[3] = {operand_of({alloc_of(w), w_off / 4, 0, 1}, 1, (bytes + 3) / 4, &shape.w_off),
                            operand_of({alloc_of(x), x_off / 4, 0, 1}, 1, cols, &shape.x_off),
                            operand_of({alloc_of(y), y_off / 4, 0, 1}, 1, rows, &shape.y_off)};
    const int rc = dispatch_locked(ctx().blockgemv_pipeline, ctx().blockgemv_layout, ops, &shape, sizeof shape,
                                   u32(gx), u32(gy), what, 2.0 * static_cast<double>(rows) * static_cast<double>(cols));
    if (rc == 0) sblockgemv_submissions.fetch_add(1);
    return rc;
}

/// Y(i, :) = row tokens[i] of W, decoded inside sblockgather.comp (#1137): W
/// has `rows` rows of `row_bytes` bytes of encoded blocks of `scheme`, and
/// `cols` columns; Y is count x cols (cols x count when y_col_major). The
/// tokens are host memory, copied into a staging buffer; each is below rows.
/// Offsets are in bytes; W's is a multiple of 4.
int mtl5_vulkan_sblock_gather(int scheme, std::size_t rows, std::size_t cols, std::size_t row_bytes, const void* w,
                              std::size_t w_off, const std::uint32_t* tokens, std::size_t count, int y_col_major,
                              void* y, std::size_t y_off) {
    const char* what = "mtl5_vulkan_sblock_gather";
    if (!ready()) return not_ready(what);
    if (scheme < 0 || scheme > 8) return fail(unsupported, std::string(what) + ": no kernel decodes the scheme");
    if (count == 0 || cols == 0) return 0;   // nothing to write
    if (w_off % 4 != 0) return fail(unsupported, std::string(what) + ": W's offset is not a multiple of 4");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] >= rows) return fail(unsupported, std::string(what) + ": a token is not a row of W");
    const std::size_t bytes = rows * row_bytes, elems = count * cols;
    // The shader's byte index into W, and its element index into Y, in 32 bits.
    if (bytes / rows != row_bytes || elems / count != cols ||
        !fits_u32({rows, cols + 128, count, row_bytes, w_off + bytes, y_off / 4 + elems}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    allocation* host = new_allocation(count * sizeof(std::uint32_t), role::staging, what);
    if (host == nullptr) return last_code;
    const allocation_owner host_owner{host};
    std::memcpy(host->mapped, tokens, count * sizeof(std::uint32_t));
    const std::size_t gx = std::min<std::size_t>(count, ctx().props.limits.maxComputeWorkGroupCount[0]);
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    std::size_t y_rs, y_cs;
    strides(y_col_major != 0, y_col_major != 0 ? count : cols, y_rs, y_cs);
    blockgather_shape shape{u32(scheme), u32(count), u32(cols), u32(row_bytes), u32(w_off / 4), 0,
                            u32(y_off / 4), u32(y_rs), u32(y_cs)};
    const operand ops[3] = {operand_of({alloc_of(w), w_off / 4, 0, 1}, 1, (bytes + 3) / 4, &shape.w_off),
                            operand{host, 0, count, &shape.t_off},
                            operand_of({alloc_of(y), y_off / 4, y_rs, y_cs}, count, cols, &shape.y_off)};
    return dispatch_locked(ctx().blockgather_pipeline, ctx().blockgather_layout, ops, &shape, sizeof shape, u32(gx),
                           1, what);
}

/// Y (m x n) = W (m x k) X (k x n) for block-quantized W (#1124): `m` rows of
/// `row_bytes` bytes of encoded blocks of `scheme` (device_block_scheme_v),
/// decoded inside sblockgemm.comp. X is stored k x n (n x k when
/// x_col_major) and Y m x n (n x m when y_col_major). Offsets are in bytes;
/// W's is a multiple of 4. k is a multiple of 32, but for a one-element scheme.
///
/// Each submission stays within the dispatch budget, as sgemm_locked's do:
/// a row of 32 x 32 tiles costs 2 * 32 * (n rounded up to 32) FLOPs per step
/// of k, the inner index is split into the fewest parts of whole 32-steps
/// that fit (each later part continues the sums in Y), and the rows into
/// blocks of whole tiles, as many as fit one part. A product with one column
/// runs sblockgemv.comp instead (#1162), when W, x and y each fit one binding
/// (sblockgemv binds each whole): 2.0 to 3.4 times faster at 2048 on the
/// Adreno 623 (Q4_K: 6.5 ms against 13.3; Q8_0: 3.3 against 11.1).
int mtl5_vulkan_sblock_gemm(int scheme, std::size_t m, std::size_t n, std::size_t k, std::size_t row_bytes,
                            const void* w, std::size_t w_off, int x_col_major, const void* x, std::size_t x_off,
                            int y_col_major, void* y, std::size_t y_off) {
    const char* what = "mtl5_vulkan_sblock_gemm";
    if (!ready()) return not_ready(what);
    if (scheme < 0 || scheme > 8) return fail(unsupported, std::string(what) + ": no kernel decodes the scheme");
    if (m == 0 || n == 0) return 0;   // nothing to write
    if (k == 0) return mtl5_vulkan_fill_zero(y, y_off, m * n * sizeof(float));
    // One-element schemes (7 f16, 8 bf16) take any k; the others come in units of 32.
    if ((scheme < 7 && k % 32 != 0) || w_off % 4 != 0)
        return fail(unsupported, std::string(what) + ": k is not a multiple of 32, or W's offset of 4");
    // One column: X's column and Y are contiguous in either orientation.
    // Not past an inner index of 2^21 (review of #1162): one workgroup sums
    // a row in one dispatch, 60 ms for a Q4_K row of 2^21 on the Adreno 623,
    // so 2^25, which fits one binding, would near the second after which its
    // driver loses the device. The gemm splits a long inner index into parts.
    if (n == 1 && k <= (std::size_t{1} << 21) && m * row_bytes / m == row_bytes) {
        const std::size_t limit = ctx().props.limits.maxStorageBufferRange;
        if (bound_bytes(w_off / 4, w_off / 4 + (m * row_bytes + 3) / 4) <= limit &&
            bound_bytes(x_off / 4, x_off / 4 + k) <= limit && bound_bytes(y_off / 4, y_off / 4 + m) <= limit)
            return mtl5_vulkan_sblock_gemv(scheme, m, k, row_bytes, w, w_off, x, x_off, y, y_off);
    }
    std::size_t x_rs, x_cs, y_rs, y_cs;
    strides(x_col_major != 0, n, x_rs, x_cs);   // X: k x n, or n x k stored
    if (x_col_major != 0) x_cs = k;
    strides(y_col_major != 0, n, y_rs, y_cs);
    if (y_col_major != 0) y_cs = m;
    const std::size_t bytes = m * row_bytes;
    // The shader's indices are 32-bit: W's bytes, X's and Y's elements, and
    // the edges of the last tiles.
    if (bytes / m != row_bytes || k > std::numeric_limits<std::size_t>::max() / n ||
        m > std::numeric_limits<std::size_t>::max() / n ||
        !fits_u32({m + 32, n + 32, k + 32, row_bytes, w_off + bytes, x_off / 4 + k * n, y_off / 4 + m * n}))
        return fail(unsupported, std::string(what) + ": a size or offset exceeds 32 bits");
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready(what);   // lost while waiting for the lock
    const auto& limits = ctx().props.limits;
    const std::size_t gx = (n + 31) / 32, gy = (m + 31) / 32, steps = (k + 31) / 32;   // the last may be short
    if (gx > limits.maxComputeWorkGroupCount[0])
        return fail(unsupported, std::string(what) + ": the product needs more workgroups than the device allows");
    // The budget, as in sgemm_locked: a step of 32 of k for a row of tiles,
    // parts of whole steps, then blocks of rows in whole tiles.
    const double budget    = dispatch_budget_flops.load();
    const double step_cost = 2.0 * 32.0 * static_cast<double>(gx * 32) * 32.0;
    const double steps_fit = budget / step_cost;
    const std::size_t parts = steps_fit >= static_cast<double>(steps) ? std::size_t{1}
                            : !(steps_fit >= 1.0)                    ? steps
                                                                     : (steps - 1) / static_cast<std::size_t>(steps_fit) + 1;
    const std::size_t part      = (steps - 1) / parts + 1;   // steps of 32 per submission
    const double      tiles_fit = budget / (step_cost * static_cast<double>(part));
    const std::size_t most_tiles = std::min<std::size_t>(
        tiles_fit >= static_cast<double>(gy) ? gy
        : !(tiles_fit >= 1.0)                ? std::size_t{1}
                                             : static_cast<std::size_t>(tiles_fit),
        limits.maxComputeWorkGroupCount[1]);
    // A row-major Y's block is bound from its first row, so its rows must
    // also fit one binding (maxStorageBufferRange, 128 MiB on the Adreno
    // 623), less the padding binding_base puts before an unaligned start:
    // at least one tile.
    const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(limits.minStorageBufferOffsetAlignment), 4);
    const std::size_t range = limits.maxStorageBufferRange > align ? limits.maxStorageBufferRange - align : 0;
    const std::size_t range_tiles =
        y_col_major != 0 ? gy : std::max<std::size_t>(1, range / (sizeof(float) * n * 32));
    const std::size_t blocks = (gy - 1) / std::min(most_tiles, range_tiles) + 1;
    const std::size_t block  = ((gy - 1) / blocks + 1) * 32;   // rows per submission
    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    for (std::size_t r0 = 0; r0 < m; r0 += block) {
        const std::size_t mb = std::min(block, m - r0);
        for (std::size_t s0 = 0; s0 < steps; s0 += part) {
            const std::size_t k0 = s0 * 32, kb = std::min(part * 32, k - k0);
            blockgemm_shape shape{u32(scheme), u32(m), u32(n), u32(kb), u32(row_bytes), u32(w_off / 4),
                                  u32(x_off / 4 + k0 * x_rs), u32(x_rs), u32(x_cs),
                                  u32(y_off / 4 + r0 * y_rs), u32(y_rs), u32(y_cs),
                                  u32(r0), u32(k0), u32(k0 != 0 ? 1 : 0)};
            // W as words: the ones its bytes touch; X's part of the inner
            // index; Y's rows of this block, from its first row, as the
            // shader addresses Y (by the row less row0).
            const operand ops[3] = {
                operand_of({alloc_of(w), w_off / 4, 0, 1}, 1, (w_off % 4 + bytes + 3) / 4, &shape.w_off),
                operand_of({alloc_of(x), x_off / 4 + k0 * x_rs, x_rs, x_cs}, kb, n, &shape.x_off),
                operand_of({alloc_of(y), y_off / 4 + r0 * y_rs, y_rs, y_cs}, mb, n, &shape.y_off)};
            const std::size_t tiles = (mb - 1) / 32 + 1;
            const int rc = dispatch_locked(ctx().blockgemm_pipeline, ctx().blockgemm_layout, ops, &shape,
                                           sizeof shape, u32(gx), u32(tiles), what,
                                           step_cost * static_cast<double>((kb + 31) / 32) * static_cast<double>(tiles));
            if (rc != 0) return rc;
        }
    }
    return 0;
}

/// For tests: the width of the panels of the blocked factorizations
/// (mtl5_vulkan_sgetrf, mtl5_vulkan_spotrf); returns the previous width. 0
/// restores the default, 128, which is also the widest allowed: a wider one
/// is taken as 128. A narrow panel takes a small matrix through many panels.
std::size_t mtl5_vulkan_set_factor_block(std::size_t nb) {
    return factor_block.exchange(nb == 0 ? default_panel : std::min(nb, widest_panel));
}

/// LU with partial pivoting of the n x n matrix A, in place: L (unit lower)
/// below the diagonal, U on and above it, row-major unless col_major. Offsets
/// are in bytes. piv[i] (0-based) is the row interchanged with row i, and
/// diag receives U's diagonal. *status is 0 on success, the 1-based index
/// of the first pivot that is zero or NaN, where the factorization stopped
/// and A is partly factored, or -1 when the shaders cannot bind A's range
/// (maxStorageBufferRange) or address it with 32-bit indices, and A is
/// unchanged. See sgetrf_locked.
int mtl5_vulkan_sgetrf(int col_major, std::size_t n, void* a, std::size_t a_off, std::uint32_t* piv, float* diag,
                       int* status) {
    if (!ready()) return not_ready("mtl5_vulkan_sgetrf");
    *status = 0;
    if (n == 0) return 0;
    // The shaders index in 32 bits, so they cannot address such a matrix, and
    // the device could not bind its buffer either: as for an unbindable one,
    // A is left unchanged for the host routine.
    if (n > std::numeric_limits<std::uint32_t>::max() / n || !fits_u32({a_off / 4 + n * n}) ||
        n >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        *status = -1;
        return 0;
    }
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_sgetrf");   // lost while waiting for the lock
    // Its pivots, diagonal and status are read on the host: on a stream,
    // wait for the stream and run as without one.
    const host_section h;
    if (h.rc != 0) return h.rc;
    return sgetrf_locked(square(a, a_off / 4, n, col_major != 0), n, piv, diag, status, "mtl5_vulkan_sgetrf");
}

/// Cholesky of the symmetric positive definite n x n matrix A, in place:
/// A = L * L^T with L in the lower triangle, row-major unless col_major.
/// Offsets are in bytes. The trailing updates overwrite A's upper triangle,
/// so on success it is copied from the matrix `upper` names, n x n in the
/// same order: a copy of the input, so the upper triangle is as it was. diag
/// receives L's diagonal. *status is 0 on success, the 1-based index of
/// the first diagonal entry that is not positive (or NaN), where the
/// factorization stopped, with the upper triangle not yet restored, or -1
/// when the shaders cannot bind A's buffer or address it with 32-bit
/// indices, and A is unchanged. See
/// spotrf_locked.
int mtl5_vulkan_spotrf(int col_major, std::size_t n, void* a, std::size_t a_off, const void* upper,
                       std::size_t upper_off, float* diag, int* status) {
    if (!ready()) return not_ready("mtl5_vulkan_spotrf");
    *status = 0;
    if (n == 0) return 0;
    // The shaders index in 32 bits, so they cannot address such a matrix, and
    // the device could not bind its buffer either: as for an unbindable one,
    // A is left unchanged for the host routine.
    if (n > std::numeric_limits<std::uint32_t>::max() / n || !fits_u32({a_off / 4 + n * n, upper_off / 4 + n * n}) ||
        n >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        *status = -1;
        return 0;
    }
    std::lock_guard<std::mutex> lock(ctx().mutex);
    if (ctx().lost.load()) return not_ready("mtl5_vulkan_spotrf");   // lost while waiting for the lock
    const host_section h;   // as for mtl5_vulkan_sgetrf
    if (h.rc != 0) return h.rc;
    return spotrf_locked(square(a, a_off / 4, n, col_major != 0), square(upper, upper_off / 4, n, col_major != 0), n,
                         diag, status, "mtl5_vulkan_spotrf");
}

} // extern "C"
