# The Metal backend: Apple GPUs

MTL5 runs dense `float` products on Apple GPUs through Metal and Metal Performance Shaders (MPS). It is the first backend built on the accelerator core, and the design it follows is in [the accelerator backend architecture](../design/accelerator-backend-architecture.md); this page covers what the Metal backend provides and how to use it. Tracked in issue 1021, under the umbrella #225.

## Enabling it

```bash
cmake -B build -DMTL5_WITH_METAL=ON      # Apple platforms only
```

Metal and MPS are Objective-C APIs, and MTL5 is header-only C++. The option builds one Objective-C++ file, `src/mtl5_metal.mm`, into the `MTL5::metal` library. A target that links `MTL5::metal` gets `MTL5_HAS_METAL`, and with it `runtime::metal` and the MPS dispatch in `include/mtl/interface/metal.hpp`. Everything else is unchanged, including code built without the option.

```cmake
target_link_libraries(my_app PRIVATE MTL5::metal)
```

## Memory

`runtime::metal` names its memory by a buffer and a byte offset, not a pointer: the non-pointer handles of the core (see [memory spaces](memory-spaces.md)).

| Space | Metal storage | Host access |
|---|---|---|
| `memory_space::device<runtime::metal>` | `MTLStorageModePrivate` | none: only the GPU touches it |
| `memory_space::shared<runtime::metal>` | `MTLStorageModeShared` | yes, through the buffer's contents pointer |

Apple silicon has one physical memory, so shared storage is ordinary memory that both the CPU and the GPU address. Private storage is still device-only to the program: the host has no address for it, and element access does not compile. There is no `pinned<runtime::metal>`, since shared storage already lets the GPU read host memory in place. Both kinds allocate zero-filled buffers.

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

using dev = mtl::memory_space::device<mtl::runtime::metal>;
mtl::mat::dense2D<float> A = ..., B = ...;
auto dA = mtl::copy_to<dev>(A);          // to the GPU
auto dB = mtl::copy_to<dev>(B);
auto dC = mtl::copy_to<dev>(mtl::mat::dense2D<float>(A.num_rows(), B.num_cols()));
mtl::mult(dA, dB, dC);                   // MPSMatrixMultiplication
auto C = mtl::to_host(dC);               // back
```

`copy`, `copy_to` and `to_host` move data through blits; a copy to or from shared storage is a `memcpy`.

## Operations

| Call | Operands | Runs as |
|---|---|---|
| `mult(A, B, C)` | `dense2D<float>`, all in Metal memory, any mix of orientations | `MPSMatrixMultiplication` |
| `mult(A, x, y)` | `dense2D<float>` and `dense_vector<float>`, all in Metal memory | `MPSMatrixVectorMultiplication` |

- **Placement follows the operands.** Every operand in Metal memory (device or shared, mixed) runs on the GPU. The dispatch trace counts these as `gemm_metal` and `gemv_metal`.
- **Orientation is free.** MPS reads row-major matrices; a column-major operand is its stored transpose, and the backend passes MPS the transpose flags that give the right product.
- **Aliasing.** A result that shares a buffer with an operand is computed through a temporary, as the host kernels do.
- **Synchronous.** Each call waits for its command buffer, as phase 1 of the design promises. Streams come later.

## Precision: no FP64

Apple GPUs have no double precision, so `runtime::metal::supports<double>` is false and double operands never reach MPS.

- **In shared memory,** a `double` container is host-accessible, and operations take MTL5's host kernels.
- **In device memory,** the host cannot touch it, so an operation on it does not compile. Copy it to the host (`to_host`), or convert it to `float`.

## Testing

`tests/unit/metal/` checks the buffers, the copies, and every orientation of `mult` against MTL5's host kernels. A test skips itself on a machine without a Metal device, and fails instead when `MTL5_REQUIRE_METAL` is set.

GitHub's hosted macOS runners expose a paravirtual Metal device that MPS supports, so CI's `macOS ARM64 Metal` lane runs these tests on `macos-15` and `macos-26`. That device reports neither the Apple7 nor the Metal3 GPU family, so features gated on those families cannot be tested there.

## Not done yet

- **LU and Cholesky** through `MPSMatrixDecompositionLU` and `MPSMatrixDecompositionCholesky`, and triangular solves: the next part of issue 1021.
- **Streams** (`stream<runtime::metal>`), and operations other than the products.
