# Third-party notices

MTL5 is under the license in `LICENSE`. Parts of it are ported from other
projects, under the licenses below.

## ggml

`include/mtl/mat/ggml_schemes.hpp` ports ggml's block formats `block_q8_0`,
`block_q4_K` and `block_q6_K`: their byte layouts and their dequantization
(`dequantize_row_q8_0`, `dequantize_row_q4_K`, `dequantize_row_q6_K`, and
`get_scale_min_k4`). The GPU kernels that decode these formats
(`src/vulkan/sblockgemv.comp`, the `sblockgemv` kernel in `src/mtl5_metal.mm`,
and `mtl5_block_gemv` in `include/mtl/interface/device_kernel_source.hpp`)
follow the same dequantization. Source: https://github.com/ggml-org/ggml

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
