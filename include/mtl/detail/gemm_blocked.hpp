#pragma once
// MTL5 -- blocked GEMM macro-kernel: the GotoBLAS/BLIS 5-loop cache-blocking
// nest around the register micro-kernel (#88) and the packing step (#89).
// (#90, epic #82, Phase 2.)
//
// gemm_blocked computes  C := beta*C + alpha * A * B  with C row-major. A and B
// are given by a base pointer plus (row stride, col stride), so every operand
// orientation -- row-major, col-major, transposed view -- packs with NO special
// casing: A(i,p) == A[i*a_rs + p*a_cs], B(p,j) == B[p*b_rs + j*b_cs]. The packing
// normalizes layout; the micro-kernel always sees its canonical packed panels.
//
// The five loops (outer..inner), per Goto/BLIS:
//   jc (step nc)  -- partition C/B columns                       -> L3 (B panel)
//     pc (step kc)  -- partition the k dimension; pack B(pc,jc)   -> L1 (B micro-panel)
//       ic (step mc)  -- partition C/A rows; pack A(ic,pc)        -> L2 (A block)
//         jr (step nr) -- macro-kernel over packed panels
//           ir (step mr) -> MICRO-KERNEL: mr x nr C tile in registers, kc deep
//
// The mr x nr register tile comes from simd::default_blocking<T> (compile time --
// it is a micro-kernel template argument); kc/mc/nc come from
// simd::runtime_blocking<T>(), derived against the DETECTED cache hierarchy so
// the cache blocks follow the machine rather than the Haswell-class defaults
// (#222). On a machine whose caches match those defaults, or one where detection
// is unavailable, the two agree and nothing changes.
// Edge tiles (trailing rows < mr or cols < nr) are accumulated through a zeroed
// mr x nr temporary so the micro-kernel only ever writes full tiles.
//
// Multithreading (#92 + #297 batch 9, no OpenMP -- the C++ standard concurrency
// runtime): BLIS "multi-loop" 2D parallelism over a jc_nt x ic_nt thread grid.
// The n-dimension jc-blocks are partitioned across jc_nt teams; within each team
// the m-dimension ic-blocks are partitioned across ic_nt threads. A team's
// designated leader (ic_id == 0) packs the shared B panel B(pc,jc) once; the team
// members synchronize on a per-team barrier, then each packs its own A block and
// writes its DISJOINT C rows -- no race on C, one packed-B per team instead of
// per ic-block. The grid degenerates to the pure ic-parallel case (jc_nt == 1)
// for tall/square problems and to pure jc-parallel (ic_nt == 1) for wide/short
// ones, whichever the shape can fill. Because every C macro-block receives the
// same FMAs in the same order regardless of which (jc_id, ic_id) thread runs it,
// and the pc loop stays sequential per block, the threaded result is
// BIT-IDENTICAL to the single-thread result for ANY grid shape. Thread count
// comes from gemm_default_threads() (env MTL5_NUM_THREADS; default 1 = serial).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

#include <mtl/concepts/scalar.hpp>
#include <mtl/detail/aligned_allocator.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/gemm_microkernel.hpp>
#include <mtl/detail/gemm_pack.hpp>
#include <mtl/detail/gemm_quad_microkernel.hpp>
#include <mtl/detail/gemm_quad_pack.hpp>
#include <mtl/detail/gemm_workspace.hpp>
#include <mtl/detail/nc_model.hpp>
#include <mtl/detail/thread_pool.hpp>
#include <mtl/simd/blocking.hpp>
#include <mtl/simd/scalable.hpp>
#include <mtl/util/cache_info.hpp>

namespace mtl::detail {

/// SIMD-aligned scratch buffer for packed panels (reused across the nest).
template <typename T>
using packed_buffer = std::vector<T, aligned_allocator<T>>;

/// Default GEMM thread count: the persistent pool's size (env MTL5_NUM_THREADS,
/// clamped to hardware concurrency; 1 when unset/invalid). Using the pool as the
/// single source of truth guarantees the GEMM's team never exceeds the pool.
/// Micro-panels on the busiest thread of a round-robin ic partition: blocks of
/// `mc` rows handed to `ic_nt` threads in turn, each block costing
/// `ceil(rows / mr)` panels because the micro-kernel computes whole `mr`-row
/// tiles. This, not the block count, is the threaded nest's critical path (#458).
///
/// Closed form, so the planner allocates nothing: thread 0 always holds the most
/// blocks, `ceil(nib / ic_nt)` of them, and the only block shorter than `mc` is
/// the last, which lands on a thread holding that many. The busiest thread is
/// shortened by it only when it is the ONLY thread holding that many.
constexpr std::size_t critical_panels(std::size_t m, std::size_t mc, unsigned ic_nt,
                                      std::size_t mr) noexcept {
    if (m == 0 || mc == 0 || ic_nt == 0) return 0;
    if (mr == 0) mr = 1;
    const std::size_t nib  = (m + mc - 1) / mc;
    const std::size_t per  = (nib + ic_nt - 1) / ic_nt;          // blocks on thread 0
    const std::size_t full = (mc + mr - 1) / mr;                 // panels per full block
    const std::size_t rem  = m % mc;                             // rows in a short last block
    const std::size_t at_max = (nib % ic_nt == 0) ? ic_nt : nib % ic_nt;
    if (rem == 0 || at_max > 1) return per * full;
    return (per - 1) * full + (rem + mr - 1) / mr;
}

/// Choose the ic-block size for the threaded m-partition (#408, #458).
///
/// `mc_max` is an UPPER bound set by the L2 budget -- any smaller value is still
/// cache-legal -- so we are free to trade a little block size for a shorter
/// critical path. The threaded nest hands ic-blocks to the `ic_nt` members
/// round-robin, so the most-loaded thread gets `ceil(nib / ic_nt)` blocks.
///
/// THE CRITICAL PATH IS COUNTED IN MICRO-PANELS, NOT BLOCKS (#458). This used to
/// round `nib` up to a multiple of `ic_nt` and stop there, which is right about
/// the block count and blind to what a block costs: `ceil(mc / mr)` panels,
/// whole or not. At the shipped threaded mc = 32 with mr = 6, every block is
/// 5.33 panels and runs as 6, a ragged panel in EVERY block -- something the
/// serial path, which rounds mc to whole panels, never does. That is the
/// T=1-vs-T=6 divergence #458 measured: the two thread counts were not running
/// the same blocks. Against the Xeon E5-2420 v2 curve that issue reported
/// (2048^3, T=6), the busiest thread's panel count correlates with throughput at
/// r = +0.83 (kc = 512) and +0.74 (kc = 256); the block-count balance this
/// function used to optimise correlates at +0.23 and 0.00. (It did not reliably
/// reach that balance either: `ceil(m / ceil(m / nib))` is not `nib`.)
///
/// So the even partition below is now the INCUMBENT, and a block size in
/// `[ceil(mc_max / 2), mc_max]` replaces it only when it gives the busiest
/// thread strictly fewer panels. Ties keep the incumbent, so a plan that was
/// already panel-optimal -- #408's mc = 64 at m = 1024 on 8 threads, and the
/// i7-12700K's shipped plans at T = 8 -- does not move.
///
/// THE WINDOW IS THE GUARD AGAINST SMALL BLOCKS. Counted in panels alone, a
/// single-panel block is always optimal, and it is not: every ic block costs a
/// pass over the shared packed B panel. On an i7-12700K at kc = 1024, mc = 6
/// ran at x0.61-0.87 of mc = 16 on eight threads. Searching no lower than half
/// the cache bound limits that to at most twice the blocks.
///
/// Why this is needed at all: `mc` used to be rounded down to a multiple of `mr`
/// in derive_blocking, which coupled the L2 block size to the register tile. The
/// #382 tile change (mr 4 -> 6) therefore moved mc 64 -> 60, turning nib = 16 at
/// m = 1024 (exactly 2.00 blocks per thread on 8 threads) into nib = 18 (2.25,
/// a 1.41x critical path). That converted a +21.5% single-thread win into a
/// -7.4% eight-thread REGRESSION. The rounding is gone and the balance is chosen
/// here, where `m` and the thread count are actually known.
///
/// IT NEVER RETURNS A BLOCK SHORTER THAN ONE REGISTER TILE (#488). Balancing
/// works by RAISING the block count, which lowers `mc`, and pushed far enough
/// that lands below `mr` -- at which point every ic block is a ragged tile and
/// takes the micro-kernel's edge path, through a zeroed `mr x nr` temporary with
/// a copy in and a copy out. Not just the trailing block, which is the case the
/// edge path was written for: EVERY block.
///
/// `plan_gemm_grid` already floors `mc` at `mr` for exactly this reason ("a block
/// shorter than mr would waste the micro-kernel") and this function used to undo
/// that floor a moment later: `balanced_mc(m=18, mc_max=6, ic_nt=2, mr=6)`
/// returned 5, because `nib = ceil(18/6) = 3` rounds up to 4 and `ceil(18/4) = 5`.
/// Measured on the #479 timing runs, where a re-plan moved `ic_nt` 3 -> 2 and
/// `mc` 6 -> 5, throughput fell to x0.818-0.950 against a 4.3-5.5% noise floor.
/// That is #408's own repair damaging the thing #408 protects.
///
/// WHEN THE EVEN PARTITION IS SUB-TILE, THERE IS NO OTHER EVEN ONE. The balanced
/// candidates are the multiples of `ic_nt` at or above `nib_min`, and `mc`
/// DECREASES as that count grows -- so if the smallest such multiple is already
/// sub-tile, every larger one is too. Balance cannot be traded here, only
/// abandoned; the fallback takes the least-imbalanced block that is still a whole
/// tile, preferring the larger block on a tie.
///
/// Returns `mc_max` unchanged for the serial case, where there is nothing to
/// balance and the largest cache-legal block is best.
inline std::size_t balanced_mc(std::size_t m, std::size_t mc_max, unsigned ic_nt,
                               std::size_t mr = 1) {
    // Serial: nothing to balance, so take the largest cache-legal block -- and
    // round it to a whole number of mr-row panels, which is worth ~3% here
    // because it removes the ragged panel from every A block rather than only
    // the last one. That rounding is only harmful when it perturbs the THREADED
    // partition, which is the case below.
    if (ic_nt <= 1 || m == 0 || mc_max == 0) {
        if (mr > 1 && mc_max >= mr) return (mc_max / mr) * mr;
        return mc_max;
    }
    const std::size_t nib_min = (m + mc_max - 1) / mc_max;   // fewest blocks the bound allows
    std::size_t nib = ((nib_min + ic_nt - 1) / ic_nt) * ic_nt;   // round up to a multiple of ic_nt
    if (nib == 0) return mc_max;
    const std::size_t mc = (m + nib - 1) / nib;         // rows per block; <= mc_max
    if (mc == 0) return mc_max;

    if (mr <= 1 || mc_max < mr) return mc;

    // The even partition is tile-legal: it is the incumbent, and a block size in
    // the window replaces it only on strictly fewer critical panels (#458).
    //
    // MTL5_GEMM_LEGACY_BALANCED_MC restores the pre-#458 rule -- the incumbent,
    // unsearched -- for the `legacymc` benchmark arm, so a machine can A/B the
    // two in one session from one tree. A diagnostic, like the C-strip cap's
    // macro: nothing ships with it defined.
#if defined(MTL5_GEMM_LEGACY_BALANCED_MC)
    if (mc >= mr) return mc;
#endif
    if (mc >= mr) {
        std::size_t best_mc = mc;
        std::size_t best_p  = critical_panels(m, mc, ic_nt, mr);
        const std::size_t lo = std::max(mr, (mc_max + 1) / 2);
        for (std::size_t cand = mc_max; cand >= lo; --cand) {   // larger first: strict < keeps it on ties
            const std::size_t p = critical_panels(m, cand, ic_nt, mr);
            if (p < best_p) { best_mc = cand; best_p = p; }
        }
        return best_mc;
    }

    // Sub-tile, so no even partition is tile-legal. Choose among the WHOLE-TILE
    // block sizes instead: `mr, 2*mr, ... ` up to the cache bound.
    //
    // CANDIDATES ARE BLOCK SIZES, NOT BLOCK COUNTS. `mc` is a loop STEP -- the
    // nest takes `min(mc, m - ic)` -- so a step of `mc_max` gives full blocks
    // plus one remainder, which is not the same as the even split
    // `ceil(m / nib)`. Generating counts and inverting them missed that: at
    // m = 5, mc_max = 4, mr = 4 it produced 3 (two ragged blocks) where a step of
    // 4 gives [4, 1] -- one whole tile and a remainder.
    //
    // THE OBJECTIVE IS CRITICAL ROWS, NOT BLOCK COUNT. Minimising blocks on the
    // busiest thread lets the partition collapse: at m = 16, ic_nt = 16, mr = 2
    // every candidate up to 16 puts one block on one thread, so "fewest blocks,
    // largest block" chose a single 16-row block and idled 15 threads -- 16x
    // worse than the sub-tile answer it was replacing. Rows on the busiest
    // thread is the quantity that matters, estimated as
    // `ceil(nib / ic_nt) * mc`; it is exact for uniform blocks and an upper
    // bound otherwise, which is the safe direction.
    //
    // Ties go to the larger block (fewer, longer panels), so the comparison is
    // strict and a later equal candidate does not displace an earlier one.
    std::size_t best_mc = 0, best_rows = 0;
    for (std::size_t cand = mr; cand <= mc_max; cand += mr) {
        const std::size_t nib  = (m + cand - 1) / cand;
        if (nib == 0) continue;
        const std::size_t rows = ((nib + ic_nt - 1) / ic_nt) * cand;  // busiest thread
        if (best_mc == 0 || rows < best_rows) { best_mc = cand; best_rows = rows; }
        if (cand >= m) break;                     // larger blocks cannot help once one covers m
    }
    // `mr <= mc_max` was established above, so the loop always records a
    // candidate; the fallback is for a degenerate call rather than a real path.
    return best_mc == 0 ? mc : best_mc;
}

// `balanced_nc` now lives in nc_model.hpp, beside the models that are its only
// callers -- and so that this header can include that one for `nc_for_model`
// without a cycle. See the note there.

/// How much of a round-robin partition's capacity the most-loaded worker wastes:
/// `ceil(blocks / workers) * workers / blocks`, which is 1.0 exactly when the
/// blocks divide evenly and grows as the remainder does.
///
/// This is the MEDIATOR #479 turns on. Recording throughput alone can say a
/// model was faster; recording this alongside it is what says the model was
/// faster BECAUSE it balanced the partition. Without it the experiment picks a
/// winner it cannot explain, and the next hardware change starts from zero.
constexpr double grid_imbalance(std::size_t blocks, unsigned workers) noexcept {
    if (blocks == 0 || workers == 0) return 1.0;
    const std::size_t per = (blocks + workers - 1) / workers;   // ceil
    return static_cast<double>(per * workers) / static_cast<double>(blocks);
}

/// Bytes of packed B held simultaneously: one panel per jc-team, **as the packer
/// actually lays it out**.
///
/// Tests the capacity story that models M3 and M4 rest on -- that `nc` should be
/// divided by the team count or the sharer count -- directly, against the L3 the
/// machine actually reports, rather than by inference from a throughput change.
/// It is also the left-hand side of M6's guard, so it has to be true rather than
/// approximately true.
///
/// THREE THINGS THIS USED TO GET WRONG, all of them making it report a panel the
/// nest does not build (#486):
///
///   `elem_bytes` IS THE OPERAND TYPE, NOT THE ACCUMULATOR. The panel is a
///   `packed_buffer<TB>`; blocking is chosen for `TC` because the C microtile
///   maps to `TC` registers, and callers inherited `sizeof(TC)` from that. For a
///   mixed pair the two differ: 2x for float operands into an fp64 accumulator
///   (#176), 4x for i8 into i32 (#451).
///
///   `n` IS PADDED TO A WHOLE `nr` PANEL. `packed_B_size` reserves
///   `ceil(n/NR)*NR*k`, and `balanced_nc` deliberately does NOT round `nc` to a
///   multiple of `nr` on the threaded path -- rounding after balancing would
///   undo the balance -- so a ragged `nc` is the normal case, not an edge one.
///
///   `k` IS PADDED TO A WHOLE QUAD GROUP when the quad kernel runs, because
///   `packed_B_quad_size` reserves `quad_depth(k)`. Pass `k_group = 4` there.
///
/// WHY THIS DOES NOT CHANGE `nc` ITSELF, which is the question #486 really
/// raises. Correcting the same `sizeof` inside `nc_from_budget` would ENLARGE
/// `nc` by 2-4x for the mixed pairs -- and #479 measured that direction and
/// falsified it: M2 enlarged `nc` about 1.9x by applying the detected L3 and
/// lost up to 45% (x0.548, 37 regressions), with `balanced_nc` already included
/// so balancing did not rescue it. A bigger panel is not a faster one. So the
/// ACCOUNTING is corrected here, and the BUDGET POLICY stays where the
/// measurement left it. See nc_from_budget in nc_model.hpp.
constexpr std::size_t packed_b_bytes(unsigned jc_nt, std::size_t kc, std::size_t nc,
                                     std::size_t nr, std::size_t elem_bytes,
                                     std::size_t k_group = 1) noexcept {
    if (nr == 0) nr = 1;
    if (k_group == 0) k_group = 1;
    const std::size_t kp = ((kc + k_group - 1) / k_group) * k_group;   // quad pads k
    const std::size_t np = ((nc + nr - 1) / nr) * nr;                  // cols pad to NR
    return static_cast<std::size_t>(jc_nt == 0 ? 1u : jc_nt) * kp * np * elem_bytes;
}

/// The largest mc for which the packed A block AND the strip of C it accumulates
/// both fit in L2. Returns 0 for "no bound" on degenerate input.
///
/// WHY THIS IS A RUNTIME BOUND AND NOT PART OF THE MODEL (#453). derive_blocking
/// sizes mc so the A block `mc x kc` fills about half of L2 and counts nothing
/// else, while the same cache simultaneously holds the C strip the ic block is
/// accumulating into. The obvious repair -- add the C term to the compile-time
/// model -- is FALSIFIED by its own calibration point: the strip there has to be
/// `mc x nc`, since n is unknown, and reproducing the shipped mc = 64 then needs
///
///     mc * (kc + nc) * sizeof <= 8.5 * L2
///
/// which is not a residency statement at all, and a different family of hardware
/// needs 2.5 rather than 8.5. The model cannot be fixed with a constant.
///
/// The reason is that the strip is `mc x min(n, nc)`, not `mc x nc` -- and n is
/// known exactly HERE, at the call, which is already where mc is capped for the
/// thread budget. On an i7 (L2 = 1.25 MB, kc = 256) this yields 128 at n = 1024,
/// where the shipped mc = 64 is untouched, and 37 at n = 4096, where the
/// measurements preferred a smaller mc than the model chose (#430: the 4096^2
/// single-thread point was the one place a smaller-mc arm WON, at 1.029).
/// `charge_a` decides whether the packed A block is charged against the same
/// budget. MEASURED, not assumed (Xeon E5-2420, 6 cores, 6 rounds):
///
///     shape      T   default mc   A+C      C alone   fits L2?   ccap ratio
///     2048^2     6      32        640K      512K       NO         1.151
///     4096^2     6      32        640K      512K       NO         1.158
///     1024^2     6      29        348K      232K       yes        0.854
///     96x4096    6      16        320K      256K       yes        0.832
///
/// Charging A+C fires whenever the pair exceeds L2 -- but every WIN is a shape
/// where C ALONE exceeds it, and every LOSS is a shape where C already fitted
/// and the bound only shrank mc for nothing. So A does not belong in the budget:
/// it is streamed into the packed buffer and consumed once per jc block, while C
/// is read-modify-written across the whole kc loop and is the operand that has
/// to stay resident.
constexpr std::size_t c_strip_mc_cap(std::size_t l2_bytes, std::size_t kc,
                                     std::size_t n, std::size_t nc,
                                     std::size_t sdata, bool charge_a = true) {
    if (l2_bytes == 0 || sdata == 0) return 0;          // nothing known -> no bound
    const std::size_t strip = (nc != 0 && nc < n) ? nc : n;   // min(n, nc)
    const std::size_t per_row = (charge_a ? kc + strip : strip) * sdata;
    if (per_row == 0) return 0;
    const std::size_t cap = l2_bytes / per_row;
    return cap == 0 ? 1 : cap;      // never 0: mc is a loop step
}

/// The threaded nest's shape decision: the ic block size and the ic x jc thread
/// grid. Pure, so it can be unit-tested and enumerated offline (#430) instead of
/// being inferred from a throughput change.
struct gemm_grid {
    std::size_t mc;      ///< ic block size actually used (<= the cache bound)
    std::size_t nib;     ///< ic blocks that mc produces
    std::size_t njb;     ///< jc blocks
    unsigned    ic_nt;   ///< threads across ic
    unsigned    jc_nt;   ///< teams across jc
};

/// Choose mc and the grid for an m x n problem on `budget` threads.
///
/// Two defects this fixes, both found by measuring three machines (#430) and both
/// costing whole cores rather than percentages:
///
/// 1. mc WAS THE CACHE BOUND ONLY, so `nib = ceil(m/mc)` could be smaller than
///    the budget and cap ic_nt permanently -- with njb == 1 (square problems,
///    where n <= nc) there is no jc parallelism to make up the difference and the
///    machine simply idles. Measured: an i7-12700K at 1024^3 ran 5 of 8 threads
///    (ratio 0.551 against the smaller-mc arm) and a Zen 4 ran 4 of 8 (0.590).
///    mc is therefore also bounded by ceil(m/budget) -- enough blocks to hand
///    every thread one -- floored at a single register tile. This only ever
///    LOWERS mc, so the L2 bound is still respected, and it binds ONLY when the
///    partition would otherwise starve: at the shipped mc = 64 with m = 1024 and
///    8 threads the cap is 128 and nothing changes.
///
/// 2. THE FACTORIZATION WAS GREEDY: fill ic first, then give jc the integer
///    quotient. That throws the remainder away -- at budget 6 with nib = 4 it
///    picked 4 x 1 = 4 and left two cores idle, while 3 x 2 and 2 x 3 were both
///    legal. Measured on a Jetson Orin Nano: 0.760 where the grid was the only
///    difference. The search below is exhaustive over ic (a handful of values)
///    and maximises ic_nt * jc_nt, preferring the larger ic_nt on ties because a
///    wider ic team keeps the shared packed-B panel resident.
///
/// `mc_extra_cap` is an additional upper bound on mc (0 = none), used for the
/// C-strip bound above. It is applied BEFORE the budget cap, so both can bind
/// and the smaller wins; like the budget cap it only ever LOWERS mc.
constexpr gemm_grid plan_gemm_grid(std::size_t m, std::size_t n,
                                   std::size_t mc_cache, std::size_t nc,
                                   std::size_t mr, unsigned budget,
                                   std::size_t mc_extra_cap = 0) {
    if (budget < 1) budget = 1;
    if (mc_extra_cap != 0 && mc_extra_cap < mc_cache) mc_cache = mc_extra_cap;
    // mc is a divisor and a loop step, so it must never leave here as 0 even on
    // a degenerate call -- a 0 step would not terminate. Everything else about a
    // degenerate call is "nothing to do": no blocks, a 1x1 grid.
    gemm_grid g{mc_cache < 1 ? 1 : mc_cache, 0, 0, 1, 1};
    if (m == 0 || n == 0 || mc_cache == 0 || nc == 0) return g;

    // (1) Enough ic blocks to fill the budget, if m allows. Never below one
    // register tile -- a block shorter than mr would waste the micro-kernel.
    const std::size_t want = (m + budget - 1) / budget;
    if (want < g.mc) g.mc = (want < mr) ? (mr < mc_cache ? mr : mc_cache) : want;

    g.nib = (m + g.mc - 1) / g.mc;
    g.njb = (n + nc - 1) / nc;

    // (2) Exhaustive search for the largest usable grid.
    unsigned best_ic = 1, best_jc = 1, best_grid = 1;
    const unsigned ic_max = static_cast<unsigned>(g.nib < budget ? g.nib : budget);
    for (unsigned ic = 1; ic <= ic_max; ++ic) {
        unsigned jc = budget / ic;
        if (jc > g.njb) jc = static_cast<unsigned>(g.njb);
        if (jc < 1) continue;
        const unsigned cand = ic * jc;
        if (cand > best_grid || (cand == best_grid && ic > best_ic)) {
            best_grid = cand; best_ic = ic; best_jc = jc;
        }
    }
    g.ic_nt = best_ic;
    g.jc_nt = best_jc;
    return g;
}

inline unsigned gemm_default_threads() {
    return ::mtl::parallel::pool().size();
}

/// The jc block size this nest will step by, under `model` (#479's harness arm).
///
/// M0 SHORT-CIRCUITS TO THE SHIPPED CONSTANT rather than recomputing itself.
/// `nc_from_budget(l3_default, kc, sdata, nr)` and `derive_blocking`'s
/// `round_down(l3/(kc*sdata), nr)` are the same formula, so the two agree today
/// -- test_nc_models asserts exactly that, and it is the assertion that would
/// fire if either drifted. But "they agree because I checked the algebra" is not
/// the property the M0 arm needs. It needs to be the code that ships, so that a
/// six-arm comparison has a control which cannot have moved. The equality is
/// therefore a TEST, not a load-bearing assumption of the default path.
///
/// TWO PASSES, because a model needs `jc_nt` to balance against and `jc_nt`
/// depends on `nc`, which is what the model computes. Plan once at the baseline
/// `nc` to learn the grid, ask the model, and let the caller re-plan. This is
/// the same shape the nest already uses for `mc` -- `plan_gemm_grid` then
/// `balanced_mc` -- and it is deliberately IDENTICAL to `evaluate()` in
/// benchmarks/sweep_nc_models.cpp, so the shapes that sweep nominates are the
/// shapes this arm actually runs.
///
/// It feeds the model `bp.kc` (compile-time) for the same reason: that is what
/// the sweep fed it, and a harness that quietly substituted `rbp.kc` would
/// answer a different question than the one the committed sweeps asked. Where
/// the two differ -- a machine whose detected L1 moves `kc`, see the pin at
/// blocking.hpp:351 -- the nest builds a `rbp.kc x nc` panel while the models
/// reasoned about `bp.kc x nc`. That is a real caveat on such a machine, so the
/// harness REPORTS the divergence rather than papering over it here.
/// The register tile and cache blocks a GEMM runs with (#427).
///
/// `batch_tile<TC>` is batch<TC>'s: simd::default_blocking for mr x nr (a
/// micro-kernel template argument), simd::runtime_blocking for the detected
/// cache blocks. Everything but a scalable target uses it.
///
/// `vla_tile<TC, W>` is the tile for W lanes on a SCALABLE target, where
/// batch<TC> has one lane but the hardware has W: the same derivation
/// (derive_blocking against target_hw_traits) at nvec = W, so a 128-bit SVE
/// copy has NEON's tile. gemm_blocked instantiates one per vector length that
/// ships (128, 256 and 512 bits) and runs the one whose W equals Lanes(d) on
/// the machine, so a copy never runs at a length it does not assume.
template <typename TC>
struct batch_tile {
    static constexpr std::size_t vla_lanes = 0;
    static constexpr simd::blocking_params bp = simd::default_blocking<TC>;
    static const simd::blocking_params& rbp() { return simd::runtime_blocking<TC>(); }
};

template <typename TC, std::size_t W>
struct vla_tile {
    static constexpr std::size_t vla_lanes = W;
    static constexpr simd::blocking_params bp = [] {
        simd::blocking_params b = simd::derive_blocking<TC>(W, simd::target_hw_traits);
#if defined(MTL5_GEMM_MR_OVERRIDE)
        b.mr = static_cast<std::size_t>(MTL5_GEMM_MR_OVERRIDE);
#endif
        return b;
    }();
    /// As simd::runtime_blocking: kc and mc from the detected caches; mr, nr and
    /// nc pinned to the compile-time tile (see there for why).
    static const simd::blocking_params& rbp() {
        static const simd::blocking_params p = [] {
            simd::blocking_params r = simd::derive_blocking<TC>(W, simd::detected_hw_traits());
            r.mr = bp.mr; r.nr = bp.nr; r.nc = bp.nc;
#if defined(MTL5_ENABLE_BLOCKING_OVERRIDE)
            std::size_t v = 0;
            if (simd::detail::env_block_size("MTL5_BLOCKING_KC", v)) r.kc = v;
            if (simd::detail::env_block_size("MTL5_BLOCKING_MC", v)) r.mc = v;
            if (simd::detail::env_block_size("MTL5_BLOCKING_NC", v)) r.nc = v;
#endif
            return r;
        }();
        return p;
    }
};

/// Run `f(tile)` with the tile the GEMM uses for (TC, TA, TB, Kern) on this
/// machine: on a scalable target, for a same-type float or double GEMM, the
/// vla_tile whose lane count the hardware has; otherwise batch_tile.
template <typename TC, typename TA, typename TB, bool Quad, typename F>
decltype(auto) with_gemm_tile(F&& f) {
#if MTL5_SIMD_SCALABLE
    if constexpr (!Quad && std::is_same_v<TC, TA> && std::is_same_v<TA, TB> &&
                  (std::is_same_v<TC, float> || std::is_same_v<TC, double>)) {
        constexpr std::size_t L128 = 16 / sizeof(TC);
        // A copy whose tile the scalable micro-kernel cannot name (a larger
        // MTL5_GEMM_MR_OVERRIDE) is never instantiated: batch's tile runs instead.
        auto pick = [&](auto tile) -> decltype(auto) {
            using Tl = decltype(tile);
            if constexpr (Tl::bp.mr <= simd::scalable::max_tile_rows &&
                          Tl::bp.nr / Tl::vla_lanes <= simd::scalable::max_tile_vectors)
                return f(tile);
            else
                return f(batch_tile<TC>{});
        };
        switch (simd::scalable::lanes<TC>()) {
            case L128:     return pick(vla_tile<TC, L128>{});
            case 2 * L128: return pick(vla_tile<TC, 2 * L128>{});
            case 4 * L128: return pick(vla_tile<TC, 4 * L128>{});
            default:       return f(batch_tile<TC>{});   // a length none ship: scalar
        }
    } else {
        return f(batch_tile<TC>{});
    }
#else
    return f(batch_tile<TC>{});
#endif
}

/// The register tile and compile-time blocks a same-type `TC` GEMM runs with on
/// this machine: `simd::default_blocking<TC>`, except on a scalable target,
/// where it is the vla_tile's (#427). What `gemm_plan_for` is consistent with.
template <typename TC>
inline simd::blocking_params gemm_blocking() {
    return with_gemm_tile<TC, TC, TC, false>([](auto tile) { return decltype(tile)::bp; });
}

/// The detected-cache blocks of that tile: `simd::runtime_blocking<TC>()`
/// except on a scalable target (#427).
template <typename TC>
inline const simd::blocking_params& gemm_runtime_blocking() {
    return with_gemm_tile<TC, TC, TC, false>(
        [](auto tile) -> const simd::blocking_params& { return decltype(tile)::rbp(); });
}

template <typename TC, typename TB = TC, std::size_t KGroup = 1, typename Tile = batch_tile<TC>>
inline std::size_t nc_for_plan(std::size_t m, std::size_t n, unsigned budget,
                               nc_model model) {
    constexpr simd::blocking_params bp = Tile::bp;
    if (model == nc_model::m0_default) return bp.nc;     // the pre-#429 path, untouched

    const simd::blocking_params& rbp = Tile::rbp();
    // Pass 1: the grid the baseline nc produces, to learn jc_nt.
    const gemm_grid g0 = plan_gemm_grid(m, n, rbp.mc, bp.nc, bp.mr, budget);

    const auto& ci = util::cached_cache_info();
    const nc_model_inputs in{n, bp.kc, bp.nr, sizeof(TC),
                             simd::default_hw_traits.l3_bytes,
                             ci.l3_bytes, ci.l3_sharing_cores, g0.jc_nt};
    const std::size_t nc = nc_for_model(model, in);
    if (nc == 0) return bp.nc;      // nc is a loop step and a divisor; never 0

    // ---- M6's guard (#429) -------------------------------------------------
    //
    // M1 is right on 42 of 44 measured arms and loses ~18% on the other two.
    // Both losses are the same event: a smaller `nc` raises `njb`, which lets
    // `plan_gemm_grid` re-factor the grid and take `jc_nt` 2 -> 4. Each team
    // holds its own `kc x nc` packed-B panel, so four teams instead of two moves
    // the resident set 16 MB -> 24 MB. On an i7-12700K (25 MB L3) that still
    // fits and the arm GAINS x1.02; on a Ryzen 9 8945HS (16 MB) it does not, and
    // the arm loses to x0.82. Measured across three independent sessions there:
    // 0.8181 / 0.8181 / 0.8203.
    //
    // So the guard is BOTH terms. "Grew" alone fires on 4 arms and would decline
    // two real gains; "exceeds L3" alone fires on 35. Together they fire on
    // exactly the 2 regressing arms across four microarchitectures and two
    // dtypes, with no false positives -- and unlike the grid-change predicate
    // that was tried first, this one is the mechanism stated directly rather
    // than a correlate fitted to the losses.
    //
    // IT NEEDS THE RE-PLANNED jc_nt, which is why it cannot live in
    // `nc_for_model`: that function sees only pass 1's grid, and `jc_nt` is
    // exactly what the candidate `nc` changes.
    //
    // `sizeof(TC)` overstates the panel for a mixed-precision GEMM, where B is
    // packed in the narrower operand type -- #486. That makes the guard
    // CONSERVATIVE there (it sees a larger set than is really resident, so it
    // declines slightly too eagerly), never permissive. It also matches what the
    // #479 measurements used, so the guard tests the quantity that was measured.
    if (model == nc_model::m6_guarded) {
        if (nc == bp.nc) return nc;             // nothing changed, nothing to guard
        const std::size_t l3 = ci.l3_bytes ? ci.l3_bytes : simd::default_hw_traits.l3_bytes;
        const gemm_grid g1 = plan_gemm_grid(m, n, rbp.mc, nc, bp.mr, budget);
        // sizeof(TB) and the layout's padding, not sizeof(TC) -- see
        // packed_b_bytes. For a homogeneous pair these are the same call.
        const std::size_t pb_new =
            packed_b_bytes(g1.jc_nt, rbp.kc, nc,     bp.nr, sizeof(TB), KGroup);
        const std::size_t pb_old =
            packed_b_bytes(g0.jc_nt, rbp.kc, bp.nc,  bp.nr, sizeof(TB), KGroup);
        if (nc_guard_declines(pb_new, pb_old, l3)) return bp.nc;   // fall back to M0
    }
    return nc;
}

/// Everything the threaded nest decides for one call: the ic step it will
/// actually use, the block counts that follow, and the thread grid.
///
/// This exists so the decision has ONE implementation and can be RECORDED.
/// Three stages separate the configured mc from the one the loops step by --
/// the L2 bound in blocking_params, the budget cap in plan_gemm_grid, and the
/// round-off in balanced_mc -- and a benchmark that writes the first of them
/// writes a number no loop ever saw. The committed A/B data (#430) records
/// mc=213 for i7 runs whose nest stepped 210 single-threaded and 128 on eight
/// threads, which left the parameter under test unrecoverable from the record.
struct gemm_plan {
    std::size_t mc;      ///< ic step actually used (post-cap, post-balance)
    std::size_t nc;      ///< jc step actually used (the selected model's, #479)
    std::size_t nib;     ///< ic blocks that mc produces
    std::size_t njb;     ///< jc blocks
    unsigned    ic_nt;   ///< ic threads (1 when the nest runs serially)
    unsigned    jc_nt;   ///< jc teams  (1 when the nest runs serially)
    unsigned    budget;  ///< threads the pool actually allowed
    nc_model    model;   ///< which nc model produced `nc`
};

/// The plan `gemm_blocked<TC>` will follow for an m x n problem on `nthreads`.
/// Reads its parameters from exactly the places the nest reads them, so a caller
/// that records this records what ran.
///
/// `model` defaults to the process selection rather than to M0 so that a caller
/// which records the plan records the plan that will RUN. Defaulting to M0 here
/// would give a benchmark harness a recording function that silently disagreed
/// with the nest the moment `MTL5_NC_MODEL` was set -- which is the whole point
/// of the variable -- and the CSV would carry the baseline's blocking against
/// the model's timings.
template <typename TC, typename TB, std::size_t KGroup, typename Tile>
inline gemm_plan gemm_plan_for_tiled(std::size_t m, std::size_t n, unsigned nthreads,
                                     nc_model model) {
    constexpr simd::blocking_params bp = Tile::bp;
    const simd::blocking_params& rbp = Tile::rbp();
    const std::size_t MC = rbp.mc, MR = bp.mr;

    const unsigned budget = (nthreads <= 1)
        ? 1u : std::min(nthreads, ::mtl::parallel::pool().size());
    const std::size_t NC = nc_for_plan<TC, TB, KGroup, Tile>(m, n, budget, model);

    auto finish = [&](std::size_t mc, unsigned ic_nt, unsigned jc_nt) {
        gemm_plan p{mc, NC, 0, 0, ic_nt, jc_nt, budget, model};
        p.nib = mc ? (m + mc - 1) / mc : 0;
        p.njb = NC ? (n + NC - 1) / NC : 0;
        return p;
    };
    // The C-strip bound (#453), off unless this translation unit asked for it.
    // It needs the machine's real L2, so it is only meaningful together with L2
    // detection -- the `ccap` benchmark arm compiles both.
#if defined(MTL5_GEMM_C_STRIP_CAP)
    // MTL5_GEMM_C_STRIP_CAP_C_ONLY drops A from the budget -- the `ccap2` arm.
  #if defined(MTL5_GEMM_C_STRIP_CAP_C_ONLY)
    constexpr bool charge_a = false;
  #else
    constexpr bool charge_a = true;
  #endif
    const std::size_t c_cap = c_strip_mc_cap(simd::detected_hw_traits().l2_bytes,
                                             rbp.kc, n, NC, sizeof(TC), charge_a);
#else
    const std::size_t c_cap = 0;
#endif
    const std::size_t serial_mc = (c_cap != 0 && c_cap < MC) ? c_cap : MC;

    // Serial: balanced_mc with ic_nt = 1 rounds the bound down to whole mr
    // panels, which is what serial_nest steps by. The C-strip bound applies here
    // too -- it is about cache residency, not about threads, and the measured
    // losses it targets are visible at one thread (#430).
    if (budget <= 1) return finish(balanced_mc(m, serial_mc, 1, MR), 1, 1);

    const gemm_grid g = plan_gemm_grid(m, n, MC, NC, MR, budget, c_cap);
    if (g.ic_nt * g.jc_nt <= 1) return finish(balanced_mc(m, serial_mc, 1, MR), 1, 1);
    return finish(balanced_mc(m, g.mc, g.ic_nt, MR), g.ic_nt, g.jc_nt);
}

/// The plan gemm_blocked runs for a same-type GEMM (`TC`, operand type `TB`) on
/// this machine: on a scalable target, the vla_tile the hardware's lane count
/// selects (#427), so what is reported is what the nest steps.
template <typename TC, typename TB = TC, std::size_t KGroup = 1>
inline gemm_plan gemm_plan_for(std::size_t m, std::size_t n, unsigned nthreads,
                               nc_model model = nc_model_selection()) {
    return with_gemm_tile<TC, TB, TB, (KGroup > 1)>([&](auto tile) {
        return gemm_plan_for_tiled<TC, TB, KGroup, decltype(tile)>(m, n, nthreads, model);
    });
}

/// Reusable sense-reversing barrier for a fixed party count. Used to synchronize
/// the ic-threads of one jc-team around their shared packed-B panel: the leader
/// packs B, all wait (publish), the team computes, all wait again (so the leader
/// does not overwrite B for the next pc while members still read it). The
/// release/acquire on `sense_` establishes happens-before from the leader's pack
/// to the members' reads (and from members' reads back to the leader's repack).
/// parties <= 1 makes wait() a no-op (single-member team). The pool never nests,
/// so this is the only synchronization inside a GEMM parallel region.
class gemm_barrier {
public:
    explicit gemm_barrier(unsigned parties) noexcept : parties_(parties) {}
    void wait() noexcept {
        if (parties_ <= 1) return;
        const unsigned s = sense_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == parties_) {
            arrived_.store(0, std::memory_order_relaxed);   // reset BEFORE the flip
            sense_.store(s + 1, std::memory_order_release); // publish + release spinners
        } else {
            while (sense_.load(std::memory_order_acquire) == s)
                std::this_thread::yield();
        }
    }
private:
    const unsigned parties_;
    std::atomic<unsigned> arrived_{0};
    std::atomic<unsigned> sense_{0};
};

/// C[m x n] (row-major, leading dim ldc) := beta*C + alpha * A[m x k] * B[k x n].
/// A,B addressed by generic strides (see file header). ldc must be >= n.
// TC = accumulator / C element type; TA and TB = the A and B operand element
// types. With the defaults TA == TB == TC this is the original same-type blocked
// GEMM. When the operands are narrower (e.g. float operands, TC=double) they are
// packed narrow and the micro-kernel widens them into TC accumulators -- the
// mixed-precision fast path (#176). Blocking is chosen for TC so the C microtile
// maps to TC registers.
//
// THREE KERNELS, ONE NEST. `TA` and `TB` are separate parameters because the
// quad kernel needs them to differ: `(u8,i8)` -- unsigned activations against
// signed weights -- is VNNI's native shape (#451 phase 5). Everything around the
// micro-kernel -- the five loops, the cache blocks, the thread grid, the
// cooperative B pack, the exception handling across the barrier -- is shared,
// because none of it depends on which one runs.
//
// `Kern` SELECTS, AND IT IS NOT INFERRED FROM THE TYPES. An (i8, i8) pair is
// valid input to BOTH kernels, so inferring would silently reroute the existing
// widen-on-load path the moment the quad kernel appeared -- which is precisely
// what happened when this parameter did not exist: `gemm_i8_i32` and
// `gemm_i8_i32_quad` benchmarked identically because they had become the same
// kernel, and the arm that was supposed to be the control had stopped being one.
// The default is therefore `widening`, every existing caller keeps the code it
// had, and asking for the quad kernel is something a call site does out loud.
template <typename TC, typename TA, typename TB, gemm_kernel Kern, typename Tile>
    requires (mtl::Scalar<TC> && mtl::Scalar<TA> && mtl::Scalar<TB>)
void gemm_blocked_tiled(std::size_t m, std::size_t n, std::size_t k,
                        TC alpha,
                        const TA* A, std::ptrdiff_t a_rs, std::ptrdiff_t a_cs,
                        const TB* B, std::ptrdiff_t b_rs, std::ptrdiff_t b_cs,
                        TC beta,
                        TC* C, std::size_t ldc,
                        unsigned nthreads,
                        nc_model model) {
    constexpr simd::blocking_params bp = Tile::bp;
    constexpr std::size_t MR = bp.mr;   // register tile: must match the compiled
    constexpr std::size_t NR = bp.nr;   // micro-kernel, so compile-time only
    constexpr bool QUAD = (Kern == gemm_kernel::quad);
    static_assert(!QUAD || is_quad_gemm<TC, TA, TB>(),
                  "the quad kernel takes an 8-bit operand pair the hardware op "
                  "accepts -- (i8,i8), (u8,i8) or (u8,u8) -- accumulated in its "
                  "matching 32-bit type");
    // L1/L2-sized blocks from the detected hierarchy (#222). rbp.mr/rbp.nr equal
    // MR/NR by construction -- detection overrides only cache fields, never the
    // register-file or FMA terms the tile is derived from.
    const simd::blocking_params& rbp = Tile::rbp();
    const std::size_t KC = rbp.kc, MC = rbp.mc;
    // NC defaults to the compile-time constant: it sets the jc BLOCK COUNT, and
    // this nest hands jc blocks to teams round-robin, so changing it perturbs the
    // thread partition (measured regression; see with_detected_caches). Detection
    // of L3 is deliberately not applied until the jc loop has a balanced_nc.
    //
    // `nc_model_selection()` is M0 unless a benchmark asked otherwise, and
    // `nc_for_plan` short-circuits M0 to `bp.nc`, so the shipped path is the line
    // it replaced. The budget is computed with the SAME expression
    // `gemm_plan_for` uses, because both must reach the same NC: this function
    // builds `jc_starts` from it while the plan reports `njb` from it, and a
    // disagreement would mean the nest stepped a partition the plan did not
    // describe -- the #430 defect (recording a configured mc the loops never
    // stepped) reappearing on the jc axis.
    // `model` is a PARAMETER, defaulted to the process selection, rather than
    // read from the environment here. Six arms have to be timed back-to-back in
    // one process to share a thermal state and one warmed pool; six processes
    // would put the arms on six different machine states and make the comparison
    // the thing under test. It is also what lets a single test assert that all
    // six agree bit-for-bit, which is the property that says the wiring is right.
    //
    // ONE plan, computed here and reused by the threaded path below, so NC has a
    // single source. An earlier draft recomputed the budget and the model's NC
    // with a copy of `gemm_plan_for`'s expression; the two agreed, but only by
    // inspection, and a nest that stepped a partition its own plan did not
    // describe is #430's defect (a recorded mc no loop ever stepped) reappearing
    // on the jc axis. Cheap to hoist: for nthreads <= 1 `gemm_plan_for` does not
    // touch the pool, and for m/n/k == 0 it degenerates without dividing.
    const gemm_plan plan =
        gemm_plan_for_tiled<TC, TB, QUAD ? 4u : 1u, Tile>(m, n, nthreads, model);
    const std::size_t NC = plan.nc;
    // The ic-block size actually used. Equal to the cache bound MC everywhere
    // except the threaded nest, which lowers it to balance the m-partition once
    // ic_nt is known (#408). Captured by reference below and finalized before
    // any call, so the serial paths see MC unchanged.
    std::size_t MC_eff = balanced_mc(m, MC, 1, MR);

    // beta: C <- beta*C on the rows [r0, r0+rows) and columns [c0, c0+cols)
    // (zeroing it when beta == 0, so a NaN in C does not survive); the nest then
    // purely accumulates. Each ic-block scales its own C macro-block at the first
    // pc step, just before its first micro-kernel call (#412). It used to be one
    // pass over all of C up front, on the calling thread alone: at 2048^2 doubles
    // that is 1.45 ms of serial time on an i7-12700K, 0.6% of a one-thread call
    // and ~4% of the eight-thread speedup. Every C element belongs to exactly one
    // (ic, jc) block, so each is still scaled once with the same operation, and
    // the result is unchanged and the same for any thread grid.
    auto scale_C = [&](std::size_t r0, std::size_t rows, std::size_t c0, std::size_t cols) {
        if (beta == TC(1)) return;
        for (std::size_t i = r0; i < r0 + rows; ++i) {
            TC* Crow = C + i * ldc + c0;
            if (beta == TC(0))
                for (std::size_t j = 0; j < cols; ++j) Crow[j] = TC(0);
            else
                for (std::size_t j = 0; j < cols; ++j) Crow[j] = beta * Crow[j];
        }
    };

    if (m == 0 || n == 0) return;
    if (k == 0) { scale_C(0, m, 0, n); return; }   // no block runs: scale here

    const std::size_t kc_max = std::min(KC, k);
    const std::size_t mc_max = std::min(MC, m);
    const std::size_t nc_max = std::min(NC, n);

    // One ic-block: pack A(ic,pc) into `Acbuf`, then run the jr/ir macro over the
    // shared packed-B panel `Bpack` into this block's (disjoint) C rows. `Acbuf`
    // and `Bpack` are caller-owned so each thread/team passes its own buffers.
    auto do_ic_block = [&](std::size_t ic, std::size_t jc, std::size_t nci,
                           std::size_t npanels, std::size_t kci, std::size_t pc,
                           const TB* Bpack, TA* Acbuf) {
        const std::size_t mci = std::min(MC_eff, m - ic);
        if (pc == 0) scale_C(ic, mci, jc, nci);           // this block's beta, once
        const TA* Ablock = A + static_cast<std::ptrdiff_t>(ic) * a_rs
                             + static_cast<std::ptrdiff_t>(pc) * a_cs;
        if constexpr (QUAD) {
            pack_A_quad<TA, MR>(Ablock, a_rs, a_cs, mci, kci, Acbuf);
            // alpha is NOT folded into the panel here -- it would be truncated
            // back into a byte. gemm_quad_microkernel applies it to the int32
            // tile on the way out instead; see there.
        } else {
            pack_A<TA, MR>(Ablock, a_rs, a_cs, mci, kci, Acbuf);
            if (!(alpha == TC(1))) {                      // fold alpha into A panel (operand precision)
                const std::size_t na = packed_A_size(mci, kci, MR);
                for (std::size_t t = 0; t < na; ++t)
                    Acbuf[t] = static_cast<TA>(alpha * static_cast<TC>(Acbuf[t]));
            }
        }

        // Panel depth: the quad layout stores k rounded up to a whole number of
        // 4-value groups, so it is also the panel STRIDE.
        const std::size_t kp = QUAD ? quad_depth(kci) : kci;
        auto run_kernel = [&](const TA* Apanel, const TB* Bpanel, TC* Cd, std::size_t ld) {
            if constexpr (QUAD) {
                gemm_quad_microkernel<TC, TA, TB, MR, NR>(kp, Apanel, Bpanel, Cd, ld, alpha);
            } else if constexpr (Tile::vla_lanes > 0) {
#if MTL5_SIMD_SCALABLE
                // Linux sets the SVE vector length PER THREAD (prctl
                // PR_SVE_SET_VL), so a pool worker need not have the width the
                // caller picked the tile for. The packed panels are NR wide
                // whatever runs them; batch's micro-kernel takes NR at compile
                // time and reads them correctly at any width, so a worker of
                // another width runs that one. Lanes() is one instruction.
                static_assert(NR % Tile::vla_lanes == 0);
                if (simd::scalable::lanes<TC>() == Tile::vla_lanes)
                    simd::scalable::gemm_microkernel<TC, MR, NR / Tile::vla_lanes>(kci, Apanel, Bpanel, Cd, ld);
                else
                    gemm_microkernel<TC, TA, MR, NR>(kci, Apanel, Bpanel, Cd, ld);
#endif
            } else {
                gemm_microkernel<TC, TA, MR, NR>(kci, Apanel, Bpanel, Cd, ld);
            }
        };

        const std::size_t mpanels = (mci + MR - 1) / MR;
        TC* Cmacro = C + static_cast<std::ptrdiff_t>(ic) * static_cast<std::ptrdiff_t>(ldc)
                       + static_cast<std::ptrdiff_t>(jc);
        for (std::size_t jr = 0; jr < npanels; ++jr) {
            const std::size_t nr_eff = std::min(NR, nci - jr * NR);
            const TB* Bpanel = Bpack + jr * (NR * kp);
            for (std::size_t ir = 0; ir < mpanels; ++ir) {
                const std::size_t mr_eff = std::min(MR, mci - ir * MR);
                const TA* Apanel = Acbuf + ir * (MR * kp);
                TC* Cblock = Cmacro + (ir * MR) * ldc + jr * NR;
                if (mr_eff == MR && nr_eff == NR) {
                    run_kernel(Apanel, Bpanel, Cblock, ldc);
                } else {
                    // Edge: accumulate through a zeroed full mr x nr tile so the
                    // micro-kernel's full-tile load/store stays in bounds.
                    TC tile[MR * NR];
                    for (std::size_t t = 0; t < MR * NR; ++t) tile[t] = TC(0);
                    for (std::size_t i = 0; i < mr_eff; ++i)
                        for (std::size_t j = 0; j < nr_eff; ++j)
                            tile[i * NR + j] = Cblock[i * ldc + j];
                    run_kernel(Apanel, Bpanel, tile, NR);
                    for (std::size_t i = 0; i < mr_eff; ++i)
                        for (std::size_t j = 0; j < nr_eff; ++j)
                            Cblock[i * ldc + j] = tile[i * NR + j];
                }
            }
        }
    };

    // The packed panels come from the calling thread's gemm_workspace, kept
    // from one call to the next (issue 1210): no allocation, and no zeroing,
    // once a thread has multiplied at this size. Every packer writes every
    // element the micro-kernel reads, padding included, so what an earlier call
    // left in a reused slot is never read. Unless A, B and C are all built-in
    // arithmetic types, the nest keeps a vector per call: a number type's
    // operators run while the slots are held (beta, alpha), and one that ran a
    // GEMM on this thread would be handed the same slots. So does a GEMM that
    // runs after this thread's workspace is destroyed (a static destructor).
    // Slots: the serial nest uses 0 (A) and 1 (B); the threaded nest uses
    // 0 .. grid-1 (one A per thread), then one B per jc-team.
    const std::size_t A_elems = packed_A_size_for<QUAD>(mc_max, kc_max, MR);
    const std::size_t B_elems = packed_B_size_for<QUAD>(kc_max, nc_max, NR);

    // Serial nest (also the fallback when the grid degenerates to one worker):
    // shared Ac/Bc buffers, jc -> pc -> ic exactly as the classic 5-loop order.
    auto serial_nest = [&]() {
        packed_buffer<TA> Ac_own;
        packed_buffer<TB> Bc_own;
        TA* Ac = nullptr;
        TB* Bc = nullptr;
        bool from_workspace = false;
        if constexpr (gemm_workspace_type<TA> && gemm_workspace_type<TB> && gemm_workspace_type<TC>) {
            if (gemm_workspace* ws = gemm_workspace::local_if_alive()) {
                Ac = ws->get<TA>(0, A_elems, block_alignment<TA>);
                Bc = ws->get<TB>(1, B_elems, block_alignment<TB>);
                from_workspace = true;
            }
        }
        if (!from_workspace) {
            Ac_own.resize(A_elems);
            Bc_own.resize(B_elems);
            Ac = Ac_own.data();
            Bc = Bc_own.data();
        }
        for (std::size_t jc = 0; jc < n; jc += NC) {
            const std::size_t nci = std::min(NC, n - jc);
            const std::size_t npanels = (nci + NR - 1) / NR;
            for (std::size_t pc = 0; pc < k; pc += KC) {
                const std::size_t kci = std::min(KC, k - pc);
                const TB* Bblock = B + static_cast<std::ptrdiff_t>(pc) * b_rs
                                     + static_cast<std::ptrdiff_t>(jc) * b_cs;
                if constexpr (QUAD)
                    pack_B_quad<TB, NR>(Bblock, b_rs, b_cs, kci, nci, Bc);
                else
                    pack_B<TB, NR>(Bblock, b_rs, b_cs, kci, nci, Bc);
                // MUST step by MC_eff, not MC: do_ic_block sizes its block as
                // min(MC_eff, m - ic), so stepping by the larger cache bound
                // would skip (MC - MC_eff) rows per block and silently drop
                // them from C.
                for (std::size_t ic = 0; ic < m; ic += MC_eff)
                    do_ic_block(ic, jc, nci, npanels, kci, pc, Bc, Ac);
            }
        }
    };

    if (nthreads <= 1) { serial_nest(); return; }

    // The thread budget is needed BEFORE the block lists, because it now bounds
    // the ic block size -- see plan_gemm_grid. Never exceed the pool: pool.run()
    // clamps its worker count to the pool size, so a grid sized past the pool
    // would leave team members that never run, and their barrier would wait
    // forever (deadlock).
    auto& pool = ::mtl::parallel::pool();

    // `plan` was computed once at the top -- it decides everything: the budget
    // (never past the pool -- pool.run() clamps its worker count, so a grid sized
    // past it would leave team members that never run and a barrier that waits
    // forever), the ic step, the jc step, and the grid. gemm_plan_for is the
    // single implementation, so what a benchmark records is what this nest runs.
    const unsigned ic_nt = plan.ic_nt;
    const unsigned jc_nt = plan.jc_nt;
    const unsigned grid  = ic_nt * jc_nt;
    if (grid <= 1) { serial_nest(); return; }

    // plan.mc is already re-blocked so the round-robin partition divides evenly
    // (#408); balanced_mc only ever LOWERS the bound, so the block count is
    // >= ic_nt and the grid stays valid, and the packed-A buffers sized from
    // mc_max = min(MC, m) stay large enough for the same reason.
    //
    // This changes neither the result nor its bit-identity to the serial nest:
    // the FMA order for a given C element is fixed by the pc (k) loop, which is
    // untouched, and ic blocking only decides which rows are grouped together.
    MC_eff = plan.mc;
    std::vector<std::size_t> ic_starts, jc_starts;
    for (std::size_t ic = 0; ic < m; ic += MC_eff) ic_starts.push_back(ic);
    for (std::size_t jc = 0; jc < n; jc += NC) jc_starts.push_back(jc);
    const std::size_t nib_eff = ic_starts.size();
    const std::size_t njb = jc_starts.size();

    // Pre-allocate ALL scratch outside the parallel region: one packed-B per
    // jc-team (shared within the team), one packed-A per grid thread, and one
    // barrier per team. Doing every allocation here means the region itself
    // never allocates -- so for the float/double fast path it cannot throw, and
    // a thread can never miss a barrier (which would deadlock the team).
    //
    // The buffers are the CALLING thread's workspace slots: the workers get the
    // pointers, never their own workspaces, so a worker's later GEMM of its own
    // cannot collide with this one.
    std::vector<TB*> team_B(jc_nt);
    std::vector<TA*> thr_A(grid);
    std::vector<packed_buffer<TB>> team_B_own;
    std::vector<packed_buffer<TA>> thr_A_own;
    bool from_workspace = false;
    if constexpr (gemm_workspace_type<TA> && gemm_workspace_type<TB> && gemm_workspace_type<TC>) {
        if (gemm_workspace* ws = gemm_workspace::local_if_alive()) {
            for (unsigned t = 0; t < grid; ++t)
                thr_A[t] = ws->get<TA>(t, A_elems, block_alignment<TA>);
            for (unsigned j = 0; j < jc_nt; ++j)
                team_B[j] = ws->get<TB>(std::size_t{grid} + j, B_elems, block_alignment<TB>);
            from_workspace = true;
        }
    }
    if (!from_workspace) {
        team_B_own.reserve(jc_nt);
        for (unsigned j = 0; j < jc_nt; ++j) {
            team_B_own.emplace_back(B_elems);
            team_B[j] = team_B_own.back().data();
        }
        thr_A_own.reserve(grid);
        for (unsigned t = 0; t < grid; ++t) {
            thr_A_own.emplace_back(A_elems);
            thr_A[t] = thr_A_own.back().data();
        }
    }
    std::vector<std::unique_ptr<gemm_barrier>> team_bar(jc_nt);
    for (unsigned j = 0; j < jc_nt; ++j) team_bar[j] = std::make_unique<gemm_barrier>(ic_nt);

    // Exception safety across the barrier: a Scalar element type may throw in
    // pack_B / do_ic_block (float/double cannot, and no allocation happens in the
    // region, but the template is Scalar-general -- posit/LNS etc.). A worker that
    // unwound out of the region would skip its remaining bar.wait() calls and its
    // teammates would spin forever. So we CATCH inside the region, record the
    // first failure atomically, skip only the *compute* on failure, and keep
    // every bar.wait() UNCONDITIONAL so barrier participation never desyncs. The
    // first exception is rethrown after the region joins. `first_exc` has a single
    // writer (the CAS winner) and is published to the caller by the pool's join.
    // Built without exceptions (MTL5_HAS_EXCEPTIONS 0, issue 1114) nothing can
    // throw, so there is no try/catch and `failed` stays false.
    std::atomic<bool> failed{false};
#if MTL5_HAS_EXCEPTIONS
    std::exception_ptr first_exc;
    auto record_failure = [&](std::exception_ptr e) noexcept {
        bool expected = false;
        if (failed.compare_exchange_strong(expected, true, std::memory_order_relaxed))
            first_exc = e;   // single-writer; visible to the caller after run() joins
    };
#endif

    // tid -> (jc_id, ic_id): threads sharing jc_id form one jc-team of ic_nt
    // members. Teams take jc-blocks round-robin by jc_id; members take ic-blocks
    // round-robin by ic_id. Every (ic-block, jc-block) C macro-block is owned by
    // exactly one thread -> disjoint writes, bit-identical to serial.
    pool.run(grid, [&](unsigned tid) {
        const unsigned jc_id = tid / ic_nt;
        const unsigned ic_id = tid % ic_nt;
        TA* Aloc = thr_A[tid];
        TB* Bteam = team_B[jc_id];
        gemm_barrier& bar = *team_bar[jc_id];
        for (std::size_t jb = jc_id; jb < njb; jb += jc_nt) {
            const std::size_t jc = jc_starts[jb];
            const std::size_t nci = std::min(NC, n - jc);
            const std::size_t npanels = (nci + NR - 1) / NR;
            for (std::size_t pc = 0; pc < k; pc += KC) {
                const std::size_t kci = std::min(KC, k - pc);
                // The whole team packs the shared B block cooperatively, each
                // member taking a disjoint range of NR-column panels. Packing
                // used to be done by the leader alone while every other member
                // sat on the barrier -- a serial region proportional to
                // kc*nc per pc step, which is what capped parallel efficiency
                // (#110): at N=2048 with one team of 8, thread 0 packed ~67 MB
                // while 7 cores idled.
                //
                // Panels are independent and land at computable disjoint
                // offsets, and packing is pure data movement, so the packed
                // bytes -- and therefore the GEMM result -- are identical to
                // the serial pack for any split.
                if (!failed.load(std::memory_order_relaxed)) {
#if MTL5_HAS_EXCEPTIONS
                    try {
#endif
                        const std::size_t per = (npanels + ic_nt - 1) / ic_nt;
                        const std::size_t q0  = std::min<std::size_t>(npanels, ic_id * per);
                        const std::size_t q1  = std::min<std::size_t>(npanels, q0 + per);
                        const TB* Bblock = B + static_cast<std::ptrdiff_t>(pc) * b_rs
                                             + static_cast<std::ptrdiff_t>(jc) * b_cs;
                        if (q0 < q1) {
                            if constexpr (QUAD)
                                pack_B_quad_panels<TB, NR>(Bblock, b_rs, b_cs, kci, nci,
                                                           Bteam, q0, q1);
                            else
                                pack_B_panels<TB, NR>(Bblock, b_rs, b_cs, kci, nci,
                                                      Bteam, q0, q1);
                        }
#if MTL5_HAS_EXCEPTIONS
                    } catch (...) { record_failure(std::current_exception()); }
#endif
                }
                bar.wait();                                       // publish B to the team
                if (!failed.load(std::memory_order_relaxed)) {
#if MTL5_HAS_EXCEPTIONS
                    try {
#endif
                        for (std::size_t ib = ic_id; ib < nib_eff; ib += ic_nt)
                            do_ic_block(ic_starts[ib], jc, nci, npanels, kci, pc, Bteam, Aloc);
#if MTL5_HAS_EXCEPTIONS
                    } catch (...) { record_failure(std::current_exception()); }
#endif
                }
                bar.wait();                                       // all done reading B before repack
            }
        }
    });
#if MTL5_HAS_EXCEPTIONS
    if (first_exc) std::rethrow_exception(first_exc);
#endif
}

/// The blocked GEMM, on the tile this machine runs (see gemm_blocked_tiled for
/// the contract). On a scalable SIMD target a same-type float or double GEMM
/// takes the vla_tile matching the hardware's lane count and the scalable
/// micro-kernel (#427); everything else, batch's tile and micro-kernel.
template <typename TC, typename TA = TC, typename TB = TA,
          gemm_kernel Kern = gemm_kernel::widening>
    requires (mtl::Scalar<TC> && mtl::Scalar<TA> && mtl::Scalar<TB>)
void gemm_blocked(std::size_t m, std::size_t n, std::size_t k,
                  TC alpha,
                  const TA* A, std::ptrdiff_t a_rs, std::ptrdiff_t a_cs,
                  const TB* B, std::ptrdiff_t b_rs, std::ptrdiff_t b_cs,
                  TC beta,
                  TC* C, std::size_t ldc,
                  unsigned nthreads = 1,
                  nc_model model = nc_model_selection()) {
    with_gemm_tile<TC, TA, TB, Kern == gemm_kernel::quad>([&](auto tile) {
        gemm_blocked_tiled<TC, TA, TB, Kern, decltype(tile)>(
            m, n, k, alpha, A, a_rs, a_cs, B, b_rs, b_cs, beta, C, ldc, nthreads, model);
    });
}

} // namespace mtl::detail
