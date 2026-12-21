#pragma once
// MTL5 -- MTL5's own CUDA kernels, compiled at run time by NVRTC (#1123)
//
// The CUDA backend is header-only: its kernels are the text in
// device_kernel_source.hpp, compiled by NVRTC to PTX at first use, once per
// process and GPU architecture, and loaded with the CUDA runtime's
// context-independent loading (cudaLibraryLoadData, CUDA 12.0), so no
// program links the driver library itself. The PTX is for the device's own
// compute capability, or for the newest one this NVRTC knows when the device
// is newer: the driver compiles PTX forward.
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <mtl/interface/cuda_runtime.hpp>
#include <mtl/interface/device_kernel_source.hpp>

#if !defined(CUDART_VERSION) || CUDART_VERSION < 12000
#error "MTL5's own CUDA kernels need CUDA 12.0 or later (cudaLibraryLoadData)"
#endif

namespace mtl::interface::cuda::detail {

inline void check_nvrtc(nvrtcResult r, const char* what) {
    if (r != NVRTC_SUCCESS)
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": " + nvrtcGetErrorString(r));
}

/// The newest virtual architecture NVRTC compiles for that is not newer than
/// arch (as 10 * major + minor); arch itself when NVRTC knows it.
inline int nvrtc_arch(int arch) {
    int n = 0;
    check_nvrtc(nvrtcGetNumSupportedArchs(&n), "nvrtcGetNumSupportedArchs");
    std::vector<int> archs(static_cast<std::size_t>(n));
    if (n > 0) check_nvrtc(nvrtcGetSupportedArchs(archs.data()), "nvrtcGetSupportedArchs");
    int best = 0;
    for (const int a : archs)
        if (a <= arch && a > best) best = a;
    if (best == 0)
        throw std::runtime_error("runtime::cuda: NVRTC compiles for no architecture as old as compute capability " +
                                 std::to_string(arch / 10) + "." + std::to_string(arch % 10));
    return best;
}

/// MTL5's kernels as PTX for compute_<arch>; throws with NVRTC's log if they
/// do not compile. Needs no GPU: the CUDA CI lane compiles them this way.
inline std::string compile_ptx(int arch) {
    nvrtcProgram prog = nullptr;
    check_nvrtc(nvrtcCreateProgram(&prog, device_kernel_source, "mtl5_kernels.cu", 0, nullptr, nullptr),
                "nvrtcCreateProgram");
    const std::string target = "--gpu-architecture=compute_" + std::to_string(arch);
    const char* options[] = {target.c_str(), "--std=c++17"};
    const nvrtcResult rc = nvrtcCompileProgram(prog, 2, options);
    if (rc != NVRTC_SUCCESS) {
        std::size_t size = 0;
        std::string log;
        if (nvrtcGetProgramLogSize(prog, &size) == NVRTC_SUCCESS && size > 1) {
            log.resize(size);
            if (nvrtcGetProgramLog(prog, log.data()) != NVRTC_SUCCESS) log.clear();
        }
        (void)nvrtcDestroyProgram(&prog);
        throw std::runtime_error(std::string("runtime::cuda: MTL5's kernels do not compile for ") + target + ": " +
                                 nvrtcGetErrorString(rc) + (log.empty() ? "" : "\n" + log));
    }
    std::size_t size = 0;
    std::string ptx;
    nvrtcResult got = nvrtcGetPTXSize(prog, &size);
    if (got == NVRTC_SUCCESS) {
        ptx.resize(size);
        got = nvrtcGetPTX(prog, ptx.data());
    }
    (void)nvrtcDestroyProgram(&prog);
    check_nvrtc(got, "nvrtcGetPTX");
    return ptx;
}

/// The kernel `name` for the current device, from MTL5's kernels compiled for
/// its architecture at first use. A failed compilation is tried again at the
/// next call. Libraries stay loaded for the life of the process.
inline cudaKernel_t kernel(const char* name) {
    int device = 0, major = 0, minor = 0;
    runtime::cuda::check(cudaGetDevice(&device), "cudaGetDevice");
    runtime::cuda::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                         "cudaDeviceGetAttribute");
    runtime::cuda::check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                         "cudaDeviceGetAttribute");
    struct library {
        cudaLibrary_t                       handle = nullptr;
        std::map<std::string, cudaKernel_t> kernels;
    };
    static std::mutex               lock;
    static std::map<int, library>   libraries;   // by compute capability
    std::lock_guard<std::mutex> guard(lock);
    library& lib = libraries[10 * major + minor];
    if (lib.handle == nullptr) {
        const std::string ptx = compile_ptx(nvrtc_arch(10 * major + minor));
        runtime::cuda::check(cudaLibraryLoadData(&lib.handle, ptx.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0),
                             "cudaLibraryLoadData");
    }
    if (const auto it = lib.kernels.find(name); it != lib.kernels.end()) return it->second;
    cudaKernel_t k = nullptr;
    runtime::cuda::check(cudaLibraryGetKernel(&k, lib.handle, name), "cudaLibraryGetKernel");
    lib.kernels.emplace(name, k);
    return k;
}

} // namespace mtl::interface::cuda::detail
