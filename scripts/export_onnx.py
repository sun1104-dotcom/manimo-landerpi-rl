"""Export the actor of an rsl_rl checkpoint (35 -> 64 -> 64 -> 6, ELU) to ONNX without PyTorch.

Usage:  python3 export_onnx.py model_final.pt NAME      -> NAME_actor.npz, NAME_policy.onnx
Reads the actor weights straight from the checkpoint zip (tensors data/1..6 = W0, b0, W1, b1, W2, b2),
builds a 3-layer Gemm/Elu graph (input "obs" [1,35], output "act" [1,6]) and checks ONNX against a numpy forward pass.
Generalised from the export script used for the models in models/ (only the output name differs).
Needs: numpy, onnx, onnxruntime.
"""
import sys
import zipfile

import numpy as np

src, name = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
root = z.namelist()[0].split("/")[0]
st = lambda i: np.frombuffer(z.read(f"{root}/data/{i}"), dtype=np.float32)
W0 = st(1).reshape(64, 35); b0 = st(2); W1 = st(3).reshape(64, 64); b1 = st(4); W2 = st(5).reshape(6, 64); b2 = st(6)
np.savez(f"{name}_actor.npz", W0=W0, b0=b0, W1=W1, b1=b1, W2=W2, b2=b2)
elu = lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
f = lambda o: W2 @ elu(W1 @ elu(W0 @ o + b0) + b1) + b2

import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

init = [nh.from_array(a, n) for n, a in [("W0", W0), ("b0", b0), ("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]]
nodes = [h.make_node("Gemm", ["obs", "W0", "b0"], ["z0"], transB=1), h.make_node("Elu", ["z0"], ["h0"], alpha=1.0),
         h.make_node("Gemm", ["h0", "W1", "b1"], ["z1"], transB=1), h.make_node("Elu", ["z1"], ["h1"], alpha=1.0),
         h.make_node("Gemm", ["h1", "W2", "b2"], ["act"], transB=1)]
g = h.make_graph(nodes, f"{name}_actor", [h.make_tensor_value_info("obs", T.FLOAT, [1, 35])],
                 [h.make_tensor_value_info("act", T.FLOAT, [1, 6])], init)
m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, f"{name}_policy.onnx")

import onnxruntime as ort

s = ort.InferenceSession(f"{name}_policy.onnx", providers=["CPUExecutionProvider"])
o = np.random.randn(20, 35).astype(np.float32) * 0.5
err = max(np.abs(s.run(None, {"obs": x[None]})[0][0] - f(x)).max() for x in o)
print("max |onnx-numpy| =", err)
