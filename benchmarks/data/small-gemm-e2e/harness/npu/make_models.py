import sys, onnx
from onnx import helper, TensorProto
M, K, N = 128, 1024, 128
def model(n, path):
    ins, outs, nodes = [], [], []
    for i in range(n):
        ins += [helper.make_tensor_value_info(f"A{i}", TensorProto.FLOAT, [M, K]),
                helper.make_tensor_value_info(f"B{i}", TensorProto.FLOAT, [K, N])]
        outs.append(helper.make_tensor_value_info(f"C{i}", TensorProto.FLOAT, [M, N]))
        nodes.append(helper.make_node("MatMul", [f"A{i}", f"B{i}"], [f"C{i}"]))
    g = helper.make_graph(nodes, f"mm{n}", ins, outs)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, path)
model(1, sys.argv[1] + "/mm1.onnx")
model(3, sys.argv[1] + "/mm3.onnx")
