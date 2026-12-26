#pragma once
// MTL5 -- MTL5's own CUDA kernels, compiled at run time by NVRTC (#1123)
//
// The CUDA backend is header-only: its kernels are the text in
// device_kernel_source.hpp, compiled by NVRTC to PTX at first use, once per
// process and GPU architecture, and loaded as a module into each device's
// primary context, the one the runtime uses. The module functions are the
// driver's (cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel), reached
// through cudaGetDriverEntryPoint, so no program links the driver library
// itself: a test binary still loads on a machine without a CUDA driver, as
// on the CI lane. cuda.h is included for its types only. The PTX is for the
// device's own compute capability, or for the newest one this NVRTC knows
// when the device is newer: the driver compiles PTX forward.
#include <cuda.h>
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
#error "MTL5's own CUDA kernels need CUDA 12.0 or later (cudaGetDriverEntryPoint with its query result)"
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

/// Owns a program handle and destroys it on scope exit, however the scope
/// is left.
struct program_owner {
    nvrtcProgram prog = nullptr;
    program_owner() = default;
    program_owner(const program_owner&) = delete;
    program_owner& operator=(const program_owner&) = delete;
    ~program_owner() {
        if (prog != nullptr) (void)nvrtcDestroyProgram(&prog);
    }
};

/// MTL5's kernels as PTX for compute_<arch>; throws with NVRTC's log if they
/// do not compile. Needs no GPU: the CUDA CI lane compiles them this way.
inline std::string compile_ptx(int arch) {
    program_owner owner;
    nvrtcProgram& prog = owner.prog;
    check_nvrtc(nvrtcCreateProgram(&prog, ::mtl::interface::detail::device_kernel_source, "mtl5_kernels.cu", 0, nullptr, nullptr),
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
    check_nvrtc(got, "nvrtcGetPTX");
    return ptx;
}

/// The driver function `symbol`, without linking the driver library.
template <typename F>
F driver_function(const char* symbol) {
    void*                           p = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    runtime::cuda::check(cudaGetDriverEntryPointByVersion(symbol, &p, 12000, cudaEnableDefault, &q),
                         "cudaGetDriverEntryPointByVersion");
#else
    runtime::cuda::check(cudaGetDriverEntryPoint(symbol, &p, cudaEnableDefault, &q), "cudaGetDriverEntryPoint");
#endif
    if (q != cudaDriverEntryPointSuccess || p == nullptr)
        throw std::runtime_error(std::string("runtime::cuda: the CUDA driver has no ") + symbol);
    return reinterpret_cast<F>(p);
}

/// The driver's module functions, looked up once.
struct driver_api {
    CUresult (*module_load_data)(CUmodule*, const void*) = nullptr;
    CUresult (*module_get_function)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*launch_kernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                              CUstream, void**, void**) = nullptr;
    CUresult (*get_error_string)(CUresult, const char**) = nullptr;
    driver_api() {
        module_load_data    = driver_function<decltype(module_load_data)>("cuModuleLoadData");
        module_get_function = driver_function<decltype(module_get_function)>("cuModuleGetFunction");
        launch_kernel       = driver_function<decltype(launch_kernel)>("cuLaunchKernel");
        get_error_string    = driver_function<decltype(get_error_string)>("cuGetErrorString");
    }
    void check(CUresult r, const char* what) const {
        if (r == CUDA_SUCCESS) return;
        const char* text = nullptr;
        if (get_error_string(r, &text) != CUDA_SUCCESS || text == nullptr) text = "unknown error";
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": " + text);
    }
};
inline const driver_api& driver() {
    static const driver_api d;   // thread-safe initialization
    return d;
}

/// The kernel `name` for the current device, from MTL5's kernels compiled for
/// its architecture at first use. A module belongs to one device's context,
/// so each device has its own, while devices of one architecture share the
/// PTX. A failed compilation is tried again at the next call. Modules stay
/// loaded for the life of the process.
inline CUfunction kernel(const char* name) {
    int device = 0, major = 0, minor = 0;
    runtime::cuda::check(cudaGetDevice(&device), "cudaGetDevice");
    runtime::cuda::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                         "cudaDeviceGetAttribute");
    runtime::cuda::check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                         "cudaDeviceGetAttribute");
    // Makes the device's primary context current, where the module loads.
    runtime::cuda::check(cudaFree(nullptr), "cudaFree");
    struct module {
        CUmodule                          handle = nullptr;
        std::map<std::string, CUfunction> functions;
    };
    static std::mutex                 lock;
    static std::map<int, std::string> ptx;       // by compute capability
    static std::map<int, module>      modules;   // by device
    std::lock_guard<std::mutex> guard(lock);
    const driver_api& d = driver();
    module& mod = modules[device];
    if (mod.handle == nullptr) {
        std::string& p = ptx[10 * major + minor];
        if (p.empty()) p = compile_ptx(nvrtc_arch(10 * major + minor));
        d.check(d.module_load_data(&mod.handle, p.c_str()), "cuModuleLoadData");
    }
    if (const auto it = mod.functions.find(name); it != mod.functions.end()) return it->second;
    CUfunction f = nullptr;
    d.check(d.module_get_function(&f, mod.handle, name), "cuModuleGetFunction");
    mod.functions.emplace(name, f);
    return f;
}

/// Runs kernel `name` on a one-dimensional grid of `blocks` blocks of
/// `threads` threads, on the calling thread's current stream (#1136).
inline void launch(const char* name, unsigned blocks, unsigned threads, void** args) {
    const CUfunction f = kernel(name);
    driver().check(
        driver().launch_kernel(f, blocks, 1, 1, threads, 1, 1, 0, runtime::cuda::current_stream(), args, nullptr),
        name);
}

/// Runs kernel `name` on a gx x gy grid of blocks of `threads` threads, on
/// the calling thread's current stream (#1136).
inline void launch(const char* name, unsigned gx, unsigned gy, unsigned threads, void** args) {
    const CUfunction f = kernel(name);
    driver().check(
        driver().launch_kernel(f, gx, gy, 1, threads, 1, 1, 0, runtime::cuda::current_stream(), args, nullptr),
        name);
}

} // namespace mtl::interface::cuda::detail
