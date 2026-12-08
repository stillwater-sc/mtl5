#!/usr/bin/env python3
"""One-op MatMul models, C = A B with A and B n x n float32, as ONNX files.

They are the workload of the Qualcomm reference runs (see README.md): the same
product our Vulkan sgemm computes, run through Qualcomm's own software. Needs
the `onnx` package; run it on any machine and copy the files to the board.

    python3 make_matmul_models.py [--out DIR] [--weight-b] [n ...]     # default 1024 2048 4096

With --weight-b, B is a weight held in the model (matmul_weight_<n>.onnx),
standard normal from seed 1 so a run can rebuild it, and A is the only input:
the shape of a neural network's layer, which Qualcomm's GPU kernels target.
"""
import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper


def weight_b(n: int):
    """The weight of matmul_weight_<n>.onnx."""
    import numpy as np
    return np.random.default_rng(1).standard_normal((n, n), dtype=np.float32)


def matmul_model(n: int, weight: bool = False) -> onnx.ModelProto:
    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [n, n])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [n, n])
    c = helper.make_tensor_value_info("C", TensorProto.FLOAT, [n, n])
    node = helper.make_node("MatMul", ["A", "B"], ["C"])
    if weight:
        graph = helper.make_graph([node], f"matmul_weight_{n}", [a], [c],
                                  initializer=[numpy_helper.from_array(weight_b(n), "B")])
    else:
        graph = helper.make_graph([node], f"matmul_{n}", [a, b], [c])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9   # what onnxruntime 1.2x and Qualcomm AI Hub accept
    onnx.checker.check_model(model)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", nargs="*", type=int, default=[1024, 2048, 4096])
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--weight-b", action="store_true", help="B a weight in the model, A the only input")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.sizes:
        path = args.out / (f"matmul_weight_{n}.onnx" if args.weight_b else f"matmul_{n}.onnx")
        onnx.save(matmul_model(n, args.weight_b), path)
        print(path)


if __name__ == "__main__":
    main()
