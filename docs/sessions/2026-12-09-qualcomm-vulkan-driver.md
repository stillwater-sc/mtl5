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
