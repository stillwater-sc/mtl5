# Accelerator backends: memory, transfers, execution and dispatch

**Status: proposed.** This is the design note that #1017 asks for before any accelerator backend's code lands. It is the shared core of the backends tracked in #225: CUDA (#1018), AMD (#1019), Intel (#1020), Apple (#1021), Qualcomm (#1022) and the KPU (#251). The names in it are proposals; [Open questions](#open-questions) lists the ones still to settle.

MTL5 already knows *where* a container's elements live. [Memory spaces](../architecture/memory-spaces.md) (#223) made the space a template argument of every dense container and of `compressed2D`. They are the storage layer. Every accelerator backend needs four more things on top of it, and if each backend invents its own, they will not agree:

1. **Which device API owns an allocation.** A CUDA pointer is not a HIP, SYCL, Metal, OpenCL or KPU buffer. A single `memory_space::device` would let dispatch hand one API's memory to another API's library.
2. **A handle that is not always a pointer.** Metal, OpenCL and Vulkan buffers are objects with an offset, not addresses.
3. **Moving data between spaces.** Explicit, because an implicit copy across PCIe inside an expression is a performance trap.
4. **Choosing where an operation runs,** and refusing at compile time an operation whose operands cannot meet anywhere.

This page decides each of them, names the pieces, and compares the result with the two designs MTL5 should track: Kokkos and C++26 `std::linalg`.

---

## Naming principles

The names matter because they end up in every user's type aliases. Four rules shaped them:

1. **No vendor name in the vocabulary.** A memory space describes *how memory behaves*: who can touch it and how it is allocated. Memory kinds, concepts, transfer functions, queues and dispatch predicates carry no company or product name.
2. **The API name appears exactly once, where it is unavoidable: the runtime tag.** A backend links a specific API (CUDA, HIP, SYCL, Metal, OpenCL, Vulkan, the KPU runtime), just as `MTL5_WITH_BLAS` links a specific library. That tag is the one place the API is named, it is a type argument rather than part of a space's name, and application code need not spell it at all (see [`runtime::preferred`](#application-code-names-no-api)).
3. **Name the property, not the product.** "Device memory the host cannot touch" is the same idea on every GPU, so it is one name, `device`, parameterized by the runtime that allocated it.
4. **Prefer a name the C++ standard or an established library already uses** for the same idea, and say where MTL5's meaning differs.

## The vocabulary

| Name | What it is | Replaces or extends |
|---|---|---|
| `memory_space::host` | Pageable host memory, MTL5's default | unchanged |
| `memory_space::device<R>` | Memory only runtime `R`'s devices can touch | today's `memory_space::device` |
| `memory_space::unified<R>` | Memory the host and `R`'s devices both touch, kept coherent by `R` (managed, shared or integrated memory) | today's `memory_space::unified` |
| `memory_space::pinned<R>` | Host memory page-locked by `R`, so transfers can be DMA'd and overlapped | new |
| `DeviceRuntime` | Concept: a runtime tag `R` (allocation, transfer, queues, capabilities) | new |
| `runtime::cuda`, `hip`, `sycl`, `metal`, `opencl`, `vulkan`, `kpu` | The runtime tags, one per device API, each defined by its backend header | new |
| `runtime::preferred` | The build's chosen runtime: an alias for one of the tags | new |
| `runtime::emulated` | A host-backed test runtime whose memory the host may not touch | new (tests) |
| `queue<R>` | An ordered stream of work on one device of runtime `R` | new |
| `copy(src, dst)` / `copy(q, src, dst)` | Element-exact transfer between any two spaces, blocking or ordered on a queue | new |
| `copy_to<Space>(x)`, `to_host(x)` | A new owning container holding `x`'s elements in `Space` (or host memory) | new |
| `host_view(x)` | A host-addressable view of `x`; compiles only for a host-accessible space | new |
| `handle_type<T>` | What a space stores to name its storage: `T*` by default | new |
| `runtime_of_t<M>`, `same_runtime_v<Ms...>`, `runtime_supports_v<R, T>` | Dispatch predicates | extends `memory_space_t`, `in_memory_space_v` |

## Memory spaces: kind and runtime are separate axes

A memory space answers two independent questions, and the design keeps them apart:

- **The kind:** can the host touch it, can a device touch it, is it page-locked. This decides what *code* may do with the memory, and MTL5 already checks it at compile time: element access, iterators and filling constructors require `host_access` (#223).
- **The runtime:** which device API allocated it, and therefore which libraries and kernels may receive it. This decides *dispatch*.

So a space is a kind applied to a runtime:

```cpp
namespace mtl::memory_space {

struct host;                                       // as today: host_accessible, allocates

template <DeviceRuntime R = runtime::preferred> struct device;   // device only
template <DeviceRuntime R = runtime::preferred> struct unified;  // host and device, coherent
template <DeviceRuntime R = runtime::preferred> struct pinned;   // host, page-locked by R

}
```

| Kind | `host_accessible` | `device_accessible` | Allocated by | Examples |
|---|---|---|---|---|
| `host` | yes | no | `new` (over-aligned) | today's default |
| `pinned<R>` | yes | DMA only | `R` | `cudaMallocHost`, `hipHostMalloc` |
| `device<R>` | **no** | yes | `R` | `cudaMalloc`, `hipMalloc`, `sycl::malloc_device`, private Metal or OpenCL buffers, KPU memory |
| `unified<R>` | yes | yes | `R` | `cudaMallocManaged` (Jetson), `hipMallocManaged` (APUs), `sycl::malloc_shared`, `MTLStorageModeShared` (Apple) |

Each space keeps the members #223 defined (`host_accessible`, `device_accessible`, `name`, and for an allocating space `allocate<T>` and `deallocate<T>`), and adds `using runtime = R;`. `host` has no device runtime. The existing compile-time checks therefore keep working unchanged: `device<R>` fails `host_access` exactly as `device` does today.

**Why a template rather than one space per API.** The alternative, `cuda_device`, `hip_device`, `sycl_device` and so on, as #1017 first sketched, puts a vendor name into every space and multiplies the kinds by the runtimes. With a template, adding a runtime adds one tag, and every kind, concept, rule and test applies to it at once.

**Integrated GPUs need no special case.** On the Jetson, an AMD APU or an Apple M-series chip, `unified<R>` is the natural space: the host and the device share physical memory, and the same rules apply as for managed memory on a discrete card. Only performance differs.

**One device per runtime, for now.** A space names a runtime, not a particular device of it. Phase 1 uses the runtime's current device, and a handle may later carry a device index. A system with two GPUs of one runtime is out of scope until a backend needs it.

### Application code names no API

`runtime::preferred` is an alias for the runtime the build selected (`MTL5_ACCELERATOR=cuda`, `hip`, …, or the only one enabled). It is also the default argument of every kind. So application code written against the kinds compiles unchanged on any backend:

```cpp
using gpu_matrix = mat::dense2D<float, mat::parameters<tag::row_major, index::c_index,
                       non_fixed::dimensions, tag::on_heap, std::size_t,
                       memory_space::device<>>>;      // whichever runtime the build chose
```

Code that targets one runtime on purpose, such as a test of the CUDA backend, writes `memory_space::device<runtime::cuda>`. In a build that enables no accelerator, `runtime::preferred` is `runtime::none`, which does not satisfy `DeviceRuntime`. So naming `device<>` there is a compile error, not host memory relabelled, while code that never names it compiles as before.

## Runtimes

A runtime tag is an empty type, defined by its backend's header in `include/mtl/interface/` and guarded by that backend's `MTL5_WITH_*`. The `DeviceRuntime` concept collects what the core needs from it:

| Member | Purpose |
|---|---|
| `name` | Diagnostics and benchmark provenance |
| `allocate<Kind, T>(n)`, `deallocate<Kind, T>(h, n)` | Allocation for each kind the runtime supports; a kind it lacks is a compile error |
| `handle_type<Kind, T>`, `offset(h, i)` | How the runtime names storage (next section) |
| `copy_bytes(q, src, dst, bytes)` | The transfer primitive `copy` is built on |
| `queue_type`, `default_queue()`, `wait(q)` | Ordering and completion |
| `supports<T>` | Whether the runtime's devices can compute in `T` (see [Precision](#precision-and-the-host-fallback)) |

| Runtime tag | API | Libraries a backend calls | Kinds | Issue |
|---|---|---|---|---|
| `runtime::cuda` | CUDA | cuBLAS, cuSOLVER, cuSPARSE | all four | #1018 |
| `runtime::hip` | HIP | rocBLAS, hipSOLVER/rocSOLVER | all four | #1019 |
| `runtime::sycl` | SYCL (Level Zero) | oneMKL SYCL interface | `device`, `unified`, `pinned` (USM) | #1020 |
| `runtime::metal` | Metal | Metal Performance Shaders | `device` (private), `unified` (shared) | #1021 |
| `runtime::opencl` | OpenCL | CLBlast; MTL5's own kernels | `device`, `unified` (SVM, where present) | #1022 |
| `runtime::vulkan` | Vulkan compute | MTL5's own kernels | `device`, `unified` | #1022 (if chosen) |
| `runtime::kpu` | KPU runtime | the KPU fabric (four-precision API) | `device` at least | #251 |

HIP can also target NVIDIA hardware. Whether the CUDA backend is written through HIP is #1019's decision. It does not change these names: memory allocated through HIP is `runtime::hip` memory whatever the hardware underneath.

## Handles that are not pointers

`contiguous_memory_block` stores a `Value*`. That is right for host, CUDA, HIP, SYCL USM and Apple shared memory. It is wrong for a private Metal buffer, an OpenCL `cl_mem` or a Vulkan `VkBuffer`, which are objects addressed by an offset.

**The design follows `std::mdspan`.** An mdspan accessor policy defines a `data_handle_type`, which the standard requires only to be copyable, nothrow movable and nothrow swappable; it need not be a pointer or dereferenceable. An `offset(p, i)` produces the handle for element `i`. MTL5 adopts the same contract:

- **A space defines `handle_type<T>`,** defaulting to `T*`. The block stores a `handle_type<T>` instead of a `Value*`.
- **The space defines `offset(h, i)`,** which views and sub-matrices use instead of pointer arithmetic. For a pointer it is `h + i`; for a Metal buffer it is `{buffer, byte_offset + i * sizeof(T)}`.
- **`data()` returns the handle.** For every space whose handle is `T*` that is the pointer `data()` returns today, so host code is unchanged.
- **Element access still requires `host_access`.** A unified Metal buffer is host-accessible through its `contents` pointer, so its handle carries both.

Following mdspan's contract rather than inventing one means a container's handle can become the data handle of an `std::mdspan` directly (see [Interoperability](#interoperability-mdspan-and-stdlinalg)).

## Moving data

**Every transfer is explicit.** Containers convert implicitly only between host-accessible spaces (#1012). Everything else goes through one of three functions:

```cpp
copy(src, dst);          // blocking: when it returns, dst holds src's elements
copy(q, src, dst);       // ordered on queue q; complete after q's next wait()
auto d = copy_to<memory_space::device<>>(h);   // a new owning container in the device space
auto h2 = to_host(d);                          // copy_to<memory_space::host>(d)
```

- **`copy(src, dst)`, source first.** It matches `std::linalg::copy(x, y)`, which copies `x` into `y`, and the order MTL5 users already read in `std::copy`. Kokkos's `deep_copy(dst, src)` puts the destination first; MTL5 follows the standard rather than Kokkos.
- **Shapes and value types must match,** as for `std::linalg::copy`: same value type, same dimensions, same orientation and index base. A transfer is not a conversion. Changing layout or element type is a separate step on one side or the other.
- **A transfer is element-exact.** It moves bytes, so `T` must be trivially copyable. That is what lets the KPU carry posits, LNS or fixed-point values: `copy` never interprets them. Quantization, the KPU's input and output types in #251, is an operation, not a transfer.
- **A non-owning target is written through,** and a size mismatch throws, as in #1012's assignment and the zero-copy overlay policy (#829).

**No silent alias.** Kokkos's `create_mirror_view` returns a new host allocation, *or the original view* when the host can already reach the data. Code that needs an independent copy then mutates the original on unified memory. MTL5 splits that into two names:

- **`to_host(x)`** always copies.
- **`host_view(x)`** never copies, and does not compile when `x`'s space is not host-accessible.

The caller states which one they mean, and the type system enforces the second.

## Execution

### Placement: where an operation runs

MTL5 has no separate execution-space parameter. **The operands' spaces decide where an operation runs**, by one rule applied at compile time:

1. **On the device,** when every operand is device-accessible to one runtime `R` (in `device<R>` or `unified<R>`), and `R`'s backend implements the operation for the value type.
2. **On the host,** when every operand is host-accessible (`host`, `pinned<R>`, `unified<R>`). This is today's behaviour, and the generic kernels are its floor.
3. **Otherwise, a compile error** that names the spaces: a `device<R>` operand with a host one, or operands on two runtimes. No transfer is inserted.

Rule 1 is tried before rule 2. So `unified<R>` operands go to `R`'s library when it has the routine, and to the host kernels when it does not, which gives integrated GPUs every operation from day one.

**Why no execution space.** Kokkos separates memory spaces from execution spaces and asks `SpaceAccessibility<Exec, Mem>` whether they can meet, because its users write kernels and choose where each runs. MTL5's users call operations, and the library chooses. The operands already say where the data is, and a second parameter would only add combinations to reject. A user who wants the host to run an operation on unified data can pass `host_view`s.

### Ordering and synchronization

**Phase 1 is synchronous.** Every device operation and every `copy` without a queue returns only when its work is complete. That keeps two rules simple: unified memory is safe for the host to read after any MTL5 call, and exceptions are thrown where the error happened.

**Queues come next.** `queue<R>` wraps the API's ordering object (a CUDA or HIP stream, a SYCL queue, a Metal or OpenCL command queue, a Vulkan queue, a KPU work queue). Operations and copies that take a queue as their first argument are ordered on it and return immediately, as with an execution policy in the standard algorithms. `wait(q)` completes them. Until a wait, the host must not touch unified memory those operations write; this is the same contract as Kokkos's asynchronous `deep_copy`, which is ordered only with respect to its execution-space instance. The name `queue` is the one SYCL, OpenCL, Metal and Vulkan use; CUDA and HIP call it a stream.

## Dispatch

The dispatch ladders of the [operation dispatch layer](operation-dispatch-architecture.md) keep their structure: a compile-time `if constexpr` ladder, with an ordered preference and a generic floor. Device backends add rungs above the host ones, keyed on new predicates in `dispatch_traits.hpp`:

```cpp
template <class M> using runtime_of_t = typename memory_space_t<M>::runtime;   // none for host
template <class... Ms> inline constexpr bool same_runtime_v = /* all operands on one runtime */;
template <class R, class T> inline constexpr bool runtime_supports_v = R::template supports<T>;

// in mult(A, B, C):
#ifdef MTL5_HAS_CUDA
if constexpr (CudaDenseMatrices<A, B, C>) { interface::cublas::gemm(A, B, C); return; }
#endif
// ... other runtimes ...
// host rungs, unchanged: BLAS, SIMD, threaded, generic
```

The device concepts (`CudaDenseMatrices` and its siblings) live in each backend's header, as `BlasDenseMatrix` does for BLAS. Each requires `same_runtime_v`, device accessibility, a value type the library takes (float, double, their complex forms), and `runtime_supports_v`. **No operand of one runtime can satisfy another runtime's concept**, which is #225's rule that a mismatched space fails to compile.

### Precision and the host fallback

Many devices have no FP64: Apple GPUs, most Adreno parts, Intel Arc A-series. The rule depends on the memory kind:

- **`unified<R>`:** a `double` operation falls through to the host rungs. The data is host-accessible, so this is correct, and only slower.
- **`device<R>`:** there is no host path, since the host cannot read the data. It is a **compile error** when `R::supports<double>` is known false at compile time (Metal). Where support varies by device (Intel Xe), `supports` answers at run time and the operation throws.

### Custom number types

**Vendor libraries take float and double only.** A posit, LNS or other custom type never satisfies a vendor library's concept, so it takes the host generic path on host-accessible data. On `device<R>` data that is a compile error, not a hidden transfer.

**MTL5's own device kernels** (needed for OpenCL or Vulkan on Adreno, #1022) are the one place custom types could run on a GPU. Whether they should, and how that overlaps with the KPU, is #1022's question.

**The KPU is the backend built for them.** Its dispatch gate is not "a BLAS scalar"; it is "the operands are `runtime::kpu` memory and the precision tuple (input, arithmetic, accumulation, output) is realizable on the fabric" (#251). Two requirements on this core follow from that:
- **Nothing in the core assumes an IEEE value type.** Spaces, handles, `copy` and queues are all value-type agnostic.
- **The four-precision policy belongs to the operation,** not to the memory space or the transfer, so the same `device<runtime::kpu>` buffer can serve calls with different arithmetic and accumulation types.

## Interoperability: mdspan and std::linalg

`std::mdspan` (C++23) is the standard's view of a multidimensional array, and `std::linalg` (C++26) is its BLAS. MTL5 targets C++20, so neither can be a dependency. MTL5 can still make its containers usable with them where the standard library provides them:

- **`as_mdspan(A)`** returns an `std::mdspan` over a `dense2D` or `dense_vector`, with `layout_right` or `layout_left` from the orientation and the default accessor. It exists when `__cpp_lib_mdspan` is defined and the space is host-accessible.
- **A device space's mdspan** would use an accessor whose `data_handle_type` is the space's handle. With handles following mdspan's contract, that accessor is small. Whether to provide it waits for a standard library or toolchain that dispatches `std::linalg` on device data.
- **NVIDIA's HPC SDK already runs `std::linalg` on GPUs.** Release 26.3 took `<mdspan>` and `<linalg>` out of experimental, and with `-stdpar` they run on cuBLAS (GPU) or OpenBLAS/NVPL (multicore CPU). For `unified<runtime::cuda>` data, `as_mdspan` plus `std::linalg` with an execution policy is a second route to the GPU that MTL5 can benchmark against its own CUDA backend.

## Testing without GPUs

GitHub's hosted runners have no GPUs (the macOS ARM64 runners might expose Metal; #1021 will find out). So the core is tested on the host:

- **`runtime::emulated`,** in the tests, allocates host memory but declares `device<emulated>` not host-accessible. Its `copy_bytes` is `memcpy`, and its queue records the order of submitted work. Every rule on this page — placement, the compile errors for mixed runtimes and for host access, `copy`'s shape checks, `host_view`'s constraint, handles with offsets — runs against it on every CI lane.
- **Compile-fail tests,** as in `tests/unit/compile_fail/`, pin each rejected combination.
- **A second emulated runtime** with a non-pointer handle exercises the handle path before Metal or OpenCL exist.
- **Each backend issue** owns its self-hosted runner, or a documented manual run, plus a compile-only lane in hosted CI.

## Comparison

| | Kokkos | `std::linalg` / `std::mdspan` | MTL5 (this design) |
|---|---|---|---|
| Where data lives | `View<T, Layout, MemorySpace>`; one space per vendor kind (`CudaSpace`, `CudaUVMSpace`, `HIPSpace`, `HIPManagedSpace`, `SYCLDeviceUSMSpace`, `SYCLSharedUSMSpace`, …) | Not modelled. An mdspan's accessor decides how a handle is dereferenced | Container parameter: a kind applied to a runtime, `device<R>`, `unified<R>`, `pinned<R>`, `host` |
| Vendor-neutral "shared memory" | `Kokkos::SharedSpace`, an alias to the backend's shared space | — | `unified<>` with `runtime::preferred` |
| Where code runs | Execution spaces, separate from memory spaces; `SpaceAccessibility<Exec, Mem>` | An execution policy argument | Derived from the operands' spaces; no separate parameter |
| Non-pointer handles | Views hold pointers | `data_handle_type`, need not be a pointer | `handle_type<T>`, mdspan's contract |
| Transfers | `deep_copy(dst, src)`, optionally on an execution-space instance | `copy(x, y)` copies `x` into `y`; no notion of spaces | `copy(src, dst)`, optionally on a `queue<R>`; shapes must match |
| Host mirror | `create_mirror_view` (aliases when host-accessible), `create_mirror` (always copies) | — | `host_view` (never copies; compile error if impossible), `to_host` (always copies) |
| Asynchrony | Execution-space instances; ordered per instance | Execution policies | Synchronous in phase 1; then `queue<R>` overloads, ordered per queue |
| Vendor libraries | Kokkos Kernels: native kernels, or cuBLAS/rocBLAS/oneMKL TPLs per routine | Implementation's choice (NVIDIA: cuBLAS) | `interface/` backends per runtime, in the compile-time ladder |
| Custom number types | Templates over `T`; no special support | Templates over the element type; no special support | Generic host path; the KPU backend for device execution (#251) |
| Mismatched operands | Run-time error, or a compile error for an inaccessible execution space | Undefined behaviour | Compile error |

### Where MTL5 follows them

- **Memory spaces as a type parameter** of the container, with per-API managed or shared variants: Kokkos's design, already adopted in #223.
- **A portable name for shared memory:** Kokkos's `SharedSpace` idea, as `unified<>`.
- **Explicit transfers, ordered per queue:** Kokkos's `deep_copy` semantics.
- **Handles:** mdspan's `data_handle_type` contract.
- **Argument order and shape rules of `copy`:** `std::linalg::copy`.
- **Per-routine coverage tables for each backend:** Kokkos Kernels documents which vendor library implements which routine, and MTL5's backend docs should do the same.

### Where MTL5 departs, and why

- **No vendor names in spaces.** Kokkos names each space after its backend (`CudaSpace`). MTL5 names the kind and passes the runtime as an argument, so the kinds and rules are written once.
- **No execution spaces.** Kokkos users write kernels; MTL5 users call operations. The operands' spaces carry enough information to place them.
- **No aliasing mirror.** `create_mirror_view`'s alias-or-copy is replaced by two functions with one behaviour each.
- **Mismatches fail at compile time.** MTL5's dispatch is compile-time throughout (see the [dispatch layer](operation-dispatch-architecture.md)), so a CUDA operand reaching rocBLAS is a type error, not a run-time check.
- **Custom number types are a design goal,** which neither reference has. That is why the core is value-type agnostic and the four-precision policy lives on the operation.

## Migration from today

- **`memory_space::device` and `memory_space::unified` become templates.** Today they are plain structs without allocators, used only to describe memory and in tests (`tests/unit/detail/test_memory_space.cpp` and four compile-fail tests). They become `device<R>` and `unified<R>`. Code that names them changes to `device<>` or `device<runtime::emulated>`. Since nothing could allocate in them, no stored data is affected. It is a breaking change, so it ships in a MINOR release.
- **`contiguous_memory_block` stores a `handle_type`.** For every space whose handle is `T*`, which is every space today, the layout and code are the same.
- **`interface::in_memory_space_v` and `host_resident_v` are unchanged.** The new predicates sit beside them.

## Phasing

1. **The core (#1017):** the kinds as templates, `DeviceRuntime`, `runtime::emulated`, `handle_type` in the block, `copy`, `copy_to`, `to_host`, `host_view`, the placement rule and its compile errors, synchronous only. All tested on the host.
2. **The first backend:** CUDA on the Jetson (#1018), which exercises `unified<R>` first, or Metal (#1021) if hosted macOS runners can test it. Either one validates the core against a real API before the others start.
3. **Queues:** `queue<R>` and the queued overloads, once one backend shows where asynchrony pays.
4. **The remaining backends** (#1019, #1020, #1022) and the KPU (#251), independently.
5. **mdspan interoperability,** host-accessible first.

## Open questions

These are the names and choices to settle before #1017's code starts:

| Question | Proposal | Alternatives |
|---|---|---|
| The runtime axis's name | `runtime` (`runtime::cuda`, `DeviceRuntime`) | `platform` (OpenCL's and SYCL's word for a vendor's implementation), `device_api`, `backend` (already used for BLAS/LAPACK in MTL5's docs) |
| Shared host–device memory | `unified` (today's name, CUDA's "unified memory") | `shared` (SYCL USM, Kokkos `SharedSpace`, Metal), `managed` (CUDA and HIP's API names) |
| Page-locked host memory | `pinned` | `host_pinned` (Kokkos `CudaHostPinnedSpace`), `staging` |
| The build's chosen runtime | `runtime::preferred` | `runtime::default_device`, `runtime::accelerator` |
| Ordering object | `queue<R>` | `stream<R>` (CUDA, HIP), `executor<R>` |
| Where the runtime tags live | `mtl::runtime`, each defined by its backend header | `mtl::interface::<api>::runtime`, keeping every API name inside `interface/` |
| A non-owning view of a host-accessible container | `host_view(x)` | `as_host(x)`, `host_access(x)` |

## References

- [Memory spaces](../architecture/memory-spaces.md): the storage layer this builds on (#223, #1012)
- [The operation dispatch layer](operation-dispatch-architecture.md): the ladders device backends extend
- Kokkos: [memory spaces](https://kokkos.org/kokkos-core-wiki/API/core/memory_spaces.html), [SpaceAccessibility](https://kokkos.org/kokkos-core-wiki/API/core/SpaceAccessibility.html), [deep_copy](https://kokkos.org/kokkos-core-wiki/API/core/view/deep_copy.html), [create_mirror](https://kokkos.org/kokkos-core-wiki/API/core/view/create_mirror.html), [Kokkos Kernels BLAS support table](https://kokkos.org/kokkos-kernels/docs/API/blas-index.html)
- `std::mdspan`: [accessor policy requirements](https://timsong-cpp.github.io/cppwp/mdspan.accessor.reqmts)
- `std::linalg`: [P1673](https://open-std.org/JTC1/SC22/WG21/docs/papers/2023/p1673r12.html), [BLAS 3 in the draft](https://timsong-cpp.github.io/cppwp/linalg.algs.blas3), [`copy`](https://cpprefjp.github.io/reference/linalg/copy.html); the reference implementations [kokkos/mdspan](https://github.com/kokkos/mdspan) and [kokkos/stdBLAS](https://github.com/kokkos/stdBLAS)
- NVIDIA HPC SDK: [26.3 release notes](https://docs.nvidia.com/hpc-sdk/archive/26.3/release-notes/index.html) (`<mdspan>` and `<linalg>` out of experimental, cuBLAS back end)
