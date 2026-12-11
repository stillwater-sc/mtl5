# Session: the Adreno sessions, the backends page's wording, and where mission benchmarks go (issue 1088)

**Date:** 2026-12-10

## Objective

The evk-iq8275 was reachable again. The goals were to verify #1097's buffer-limit skip on Qualcomm's Vulkan driver, rerun the large benchmark there, and publish both Adreno boards' sessions. Later in the day: make the device backends page's notes readable, and decide where the end-user mission benchmarks belong.

## What was done

| PR | Merged | What |
|---|---|---|
| #1095 | 2026-12-09 23:51 UTC | `docs/benchmarks/adreno-vulkan-drivers.md`: the Adreno 623 on Mesa's Turnip (arduino-ventuno) and on Qualcomm's driver (evk-iq8275), same `mtl5_bench` binary at `ec3258e` |
| #1097 | 05:10 UTC | `mtl5_bench` skips device entries whose operand is larger than the Vulkan device's `maxStorageBufferRange` (new `runtime::vulkan::max_buffer_bytes()`) |
| #1098 | 12:54 UTC | the driver page: `gemv.n8192` is now skipped on both drivers, not failed |
| #1099 | 16:06 UTC | the two evk-iq8275 sessions in `benchmarks/data` (`20261209T221824Z` at `ec3258e`, `20261210T125208Z` at `ae3d677`) |
| #1100 | 19:20 UTC | the two arduino-ventuno-q large sessions (`20261209T221808Z` at `ec3258e`, `20261210T161240Z` at `ae3d677`) |
| #1101 | 22:43 UTC | the backends page's GPU-vs-CPU notes say "faster from n = N up", "faster only at", "slower at every size compared (n = …)" |

- **#1097 on Qualcomm's driver.** The Vulkan tests passed on the evk with the #1097 build. The large benchmark lists `gemv.n8192@{device,shared,copy}` as skipped, with the reason, on both drivers. The Ventuno was rerun with the same build so that its published session has no `FAIL` cells.
- **The backends page with the new sessions.** The Ventuno's GPU gemm is now 62–72 GFLOP/s (about 17 in the earlier medium session). Its f64 host rows are gone, since the large runs were f32 only.
- **The evk's display.** The board gave no video output. Weston 15's first atomic commit at boot fails (`Invalid argument`) on DP-1, which goes through a Lontium LT8713SX bridge. `systemctl restart weston` fixes it. A drop-in with `ExecStartPre=/bin/sleep 5` (`/etc/systemd/system/weston.service.d/wait-for-display.conf`) was suggested to make it persistent; it needs root on the board.
- **The notes on the backends page (#1101).** "The GPU beats the host in device memory at no size measured" meant the GPU lost at every size, but it read as if nothing had been measured. The notes now name the comparison, the outcome and the sizes compared. A size counts only when both sides ran it and passed their checks, and a tie reads "not faster". CodeRabbit's local review found the tie case; its GitHub review found that the intro overstated "from n up". Both were fixed with tests.
- **Where mission capability benchmarks belong.** An assessment, written as a Claude Doc, recommends building them in `branes-ai/mission-capability`. The mission repos supply scenarios and scorers, anatomy runs the closed loop with measured latencies injected, cortex, synapse and reflex keep their component benchmarks, and MTL5 covers the kernels on each backend.
- **The rename to mission-capability.** The repository was renamed from `drone-capability` on GitHub. `branes-ai/mission-capability` PR #13 finished it in the repo's own files. Its docs site had been requesting its CSS and pages under the old base path, which returned 404. New bench results carry `mission-capability/bench-result/1`, and the readers also accept the old ID, so the 39 committed results load unchanged.

## Decisions

- **Publish both Adreno sessions per board.** The `ec3258e` session is the one the driver page's numbers come from. The `ae3d677` session is the #1097 build, which the backends page shows as each board's latest.
- **The format ID of mission-capability results:** a new ID for new results, with both accepted on reading. The committed results stay exactly as measured. (The user's choice.)
- **"Not faster" for a tie, "slower" only when every compared size is a strict loss.**

## Still open

- **The finding about mission capability benchmarks:** no platform repo (cortex, synapse, reflex) passes MTL5's `MTL5_WITH_CUDA`/`METAL`/`HIP`/`VULKAN` options through yet, so nothing above MTL5 runs off the CPU.
- **Issue 1088:** faster GPU-side factorizations at n = 4096 need a faster `sgemm` second phase. On both Adreno drivers the GPU still loses to 4 CPU cores in every operation measured.
- **The evk's Weston drop-in** is suggested, not installed.
