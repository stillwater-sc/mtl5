# Session: the Vulkan backend on Qualcomm's own driver (issue 1088)

**Date**: 2026-12-09 (continues `2026-12-09-cuda-eigen-svd.md`)
**Duration**: One docs PR for the evk-iq8275 part of issue 1088.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

Issue 1088's second acceptance item asks for the Vulkan tests on another Adreno platform. A Qualcomm IQ-8275 evaluation kit (`evk-iq8275`) became available. It has the same Adreno 623 as the Arduino Ventuno Q, but it runs Qualcomm's own stack: the `kgsl` kernel driver and Qualcomm's proprietary Vulkan driver. The Ventuno runs Mesa's Turnip on the upstream `msm` driver.

## What was done

- **Built on the Ventuno, run on the IQ-8275.** The IQ-8275's Yocto image has no compiler. `vulkan_test_vulkan` and `example_vulkan_profile` were built on the Ventuno (gcc 13.3 and clang 18, with `-static-libstdc++ -static-libgcc`; the binaries need glibc 2.38, and the image has 2.43) and copied over.
- **The first run failed** in all 32 test cases: `vkCreateInstance` returned `VK_ERROR_INCOMPATIBLE_DRIVER`. The loader's debug output showed two things:
  - **A warning, which turned out to be harmless.** The loader (1.4.341) says the driver supports Vulkan 1.2 but only loader interface 4. It still loads the driver for an application that asks for Vulkan 1.0, as MTL5 does.
  - **The cause:** the driver's own `vkCreateInstance` returned `VK_ERROR_INITIALIZATION_FAILED`, because `/dev/kgsl-3d0` is open only to the `render` group. The maintainer added the user to `render`.
- **Then all 32 test cases passed** (1431 assertions), with gcc and with clang.
- **What the driver reports,** from a small probe: subgroup size 64 (Turnip: 128), at most 1024 invocations per workgroup, no int64 in shaders, and a device-local memory type the host cannot map. So device memory there takes the staging-buffer path, which elsewhere only the tests force.
- **The speed:** the same profiler binary, pinned to the four faster cores, on both boards. Qualcomm's driver is up to 14% slower. `strsm.comp` takes about 1.5 times as long, and `sgemm.comp` 5 to 9% longer.
- **Unpinned,** the image's scheduler put the host's panels on the Cortex-A55 cores: LU's panels took 169 ms at n = 2048, against 67 pinned.

Recorded in `docs/architecture/vulkan-backend.md`, "On Qualcomm's own driver".

## Decisions

- **No code change.** The backend ran unchanged on the second driver. The loader warning and the driver's own messages on stderr are the image's, not MTL5's.
- **The acceptance item stays for the maintainer to judge.** It names Snapdragon X or Android. The IQ-8275 is a second driver on the same GPU, not a second GPU.

## Still open in issue 1088

- Faster GPU-side factorizations, the first acceptance item. The profile gives `strsm.comp` more weight now, since it is the kernel Qualcomm's driver runs slowest.
- Windows on Snapdragon X, Android, and MoltenVK.

## Later the same day: a faster `strsm.comp` (PR #1093)

The first item of issue 1088's GPU-side work, chosen because Qualcomm's driver ran `strsm.comp` about 1.5 times slower than Turnip.

- **A standalone harness** timed one panel's solve (kb = 128, w = 2048) with GPU timestamps, for B laid out as for LU and as for Cholesky, and checked it against a CPU substitution. Turnip's compiler statistics (`MESA_SHADER_CACHE_DISABLE=true IR3_SHADER_DEBUG=disasm`) gave each variant's register count and wave size.
- **What it showed:**
  - Loading and storing B is about half of a solve, at 2 to 4 GB/s.
  - Under Turnip the old shader fit in 8 registers and ran each workgroup as one wave of 128, so its barriers cost almost nothing.
  - Under Qualcomm's driver a workgroup is two waves of 64, and barriers did cost.
- **The variant kept:**
  - L read eight elements of a row at a time, ahead of the steps that use them;
  - the shared row alternating between two buffers, one barrier per step;
  - the 16 columns as four `vec4`s.

  Each sum keeps the order of i. One panel took 25% and 12% less time under Turnip (LU's layout, Cholesky's) and 34% and 29% less under Qualcomm's driver.
- **Variants that did not help:** blocked solves of 16 rows, register blocking over rows, 8 or 32 columns per workgroup, staging B through shared memory, and 16 elements of L at a time, which took 16 registers.
- **In the factorizations at n = 4096,** `strsm.comp` fell from 68 to 53 ms of LU's second phases and from 85 to 76 ms of Cholesky's first phases under Turnip, and from 82 to 66 and 129 to 98 under Qualcomm's driver. The calls gained 0 to 4%.
- **A new test section** factors with panels 5 and 13 wide, which end inside the shader's blocks of 8. A single-buffer mutant failed 37 assertions.

Tested on the Adreno 623 under Turnip and under Qualcomm's driver (gcc and clang) and on lavapipe; CI's lavapipe lane and CodeRabbit passed. Merged as `d1251b5`.

**Still open in issue 1088:** most of the factorizations' GPU time is `sgemm`, so the first acceptance item (measurably faster LU and Cholesky at n = 4096) needs the faster second phase: `sgemm` with shared-memory tiles or subgroup operations, and the coalesced interchanges.
