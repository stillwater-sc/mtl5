#pragma once
// MTL5 -- MTL5's own HIP kernels, compiled at run time by hipRTC (#1123)
//
// The HIP backend is header-only, as the CUDA one is (cuda_rtc.hpp): its
// kernels are the text in device_kernel_source.hpp, compiled by hipRTC at
// first use, once per process and GPU architecture (the device's
// gcnArchName, with its target features), and loaded as a module.
#include <mtl/interface/hip_runtime.hpp>   // defines the HIP platform before the HIP headers

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <mtl/interface/device_kernel_source.hpp>

namespace mtl::interface::hip::detail {

inline void check_hiprtc(hiprtcResult r, const char* what) {
    if (r != HIPRTC_SUCCESS)
        throw std::runtime_error(std::string("runtime::hip: ") + what + ": " + hiprtcGetErrorString(r));
}

/// Owns a program handle and destroys it on scope exit, however the scope
/// is left.
struct program_owner {
    hiprtcProgram prog = nullptr;
    program_owner() = default;
    program_owner(const program_owner&) = delete;
    program_owner& operator=(const program_owner&) = delete;
    ~program_owner() {
        if (prog != nullptr) (void)hiprtcDestroyProgram(&prog);
    }
};

/// MTL5's kernels as a code object for arch, such as gfx90a or
/// gfx90a:sramecc+:xnack-; throws with hipRTC's log if they do not compile.
/// Needs no GPU: the HIP CI lane compiles them this way.
inline std::vector<char> compile_code(const std::string& arch) {
    program_owner owner;
    hiprtcProgram& prog = owner.prog;
    check_hiprtc(hiprtcCreateProgram(&prog, ::mtl::interface::detail::device_kernel_source, "mtl5_kernels.hip", 0, nullptr, nullptr),
                 "hiprtcCreateProgram");
    const std::string target = "--offload-arch=" + arch;
    const char* options[] = {target.c_str(), "-std=c++17"};
    const hiprtcResult rc = hiprtcCompileProgram(prog, 2, options);
    if (rc != HIPRTC_SUCCESS) {
        std::size_t size = 0;
        std::string log;
        if (hiprtcGetProgramLogSize(prog, &size) == HIPRTC_SUCCESS && size > 1) {
            log.resize(size);
            if (hiprtcGetProgramLog(prog, log.data()) != HIPRTC_SUCCESS) log.clear();
        }
        throw std::runtime_error(std::string("runtime::hip: MTL5's kernels do not compile for ") + arch + ": " +
                                 hiprtcGetErrorString(rc) + (log.empty() ? "" : "\n" + log));
    }
    std::size_t size = 0;
    std::vector<char> code;
    hiprtcResult got = hiprtcGetCodeSize(prog, &size);
    if (got == HIPRTC_SUCCESS) {
        code.resize(size);
        got = hiprtcGetCode(prog, code.data());
    }
    check_hiprtc(got, "hiprtcGetCode");
    return code;
}

/// The kernel `name` for the current device, from MTL5's kernels compiled for
/// its architecture at first use. A module is loaded for one device, so each
/// device has its own, while devices of one architecture share the compiled
/// code. A failed compilation is tried again at the next call. Modules stay
/// loaded for the life of the process.
inline hipFunction_t kernel(const char* name) {
    int device = 0;
    runtime::hip::check(hipGetDevice(&device), "hipGetDevice");
    hipDeviceProp_t props{};
    runtime::hip::check(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
    struct module {
        hipModule_t                          handle = nullptr;
        std::map<std::string, hipFunction_t> functions;
    };
    static std::mutex                               lock;
    static std::map<std::string, std::vector<char>> code;      // by architecture
    static std::map<int, module>                    modules;   // by device
    std::lock_guard<std::mutex> guard(lock);
    module& mod = modules[device];
    if (mod.handle == nullptr) {
        std::vector<char>& c = code[props.gcnArchName];
        if (c.empty()) c = compile_code(props.gcnArchName);
        runtime::hip::check(hipModuleLoadData(&mod.handle, c.data()), "hipModuleLoadData");
    }
    if (const auto it = mod.functions.find(name); it != mod.functions.end()) return it->second;
    hipFunction_t f = nullptr;
    runtime::hip::check(hipModuleGetFunction(&f, mod.handle, name), "hipModuleGetFunction");
    mod.functions.emplace(name, f);
    return f;
}

} // namespace mtl::interface::hip::detail
