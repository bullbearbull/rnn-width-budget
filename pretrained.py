"""pip install numpy onnx onnxruntime safetensors threadpoolctl"""

import csv
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits

from prepare import fetch


def smooth(w, f):
    # Area downsampling followed by bilinear upsampling with pixel centers aligned.
    def axis(n):
        m = round(n * f)
        edges = np.linspace(0, n, m + 1)
        a = np.arange(n)
        down = (
            np.maximum(
                0, np.minimum(edges[1:, None], a + 1) - np.maximum(edges[:-1, None], a)
            )
            * m
            / n
        )
        up = np.maximum(
            0, 1 - abs(((a + 0.5) * m / n - 0.5).clip(0, m - 1)[:, None] - np.arange(m))
        )
        return (up @ down).astype("f")

    return axis(w.shape[-2]) @ w @ axis(w.shape[-1]).T


data = np.load(fetch("mnist.npz"))
x = data["x_test"].astype("f") / 255
y = data["y_test"]
params = load_file(fetch("mlp.safetensors"))


def mlp(mode, f):
    a = (x.reshape(len(x), 784) - 0.1307) / 0.3081
    for layer in ["input", "mid", "output"]:
        w = params[layer + "_layer.weight"]
        if mode == layer:
            w = smooth(w, f)
        elif mode == "shuffled" and layer == "input":
            p = np.random.default_rng(42).permutation(784)
            w = smooth(w[:, p].reshape(-1, 28, 28), f).reshape(w.shape)[
                :, np.argsort(p)
            ]
        elif mode == "pixels" and layer == "input":
            w = smooth(w.reshape(-1, 28, 28), f).reshape(w.shape)
        a = a @ w.T + params[layer + "_layer.bias"]
        if layer != "output":
            a = np.maximum(a, 0)
    return a.argmax(1)


model = fetch("mnist.onnx")


def cnn(mode, f):
    m = onnx.load(model)
    for t in m.graph.initializer:
        w = onnx.numpy_helper.to_array(t)
        if t.name == "Parameter193" and mode == "pixels":
            w = smooth(w.transpose(0, 3, 1, 2), f).transpose(0, 2, 3, 1)
        elif t.name == "Parameter193" and mode == "channels":
            w = smooth(w.transpose(1, 2, 0, 3), f).transpose(2, 0, 1, 3)
        elif t.name in ("Parameter5", "Parameter87") and mode == "kernels":
            w = smooth(w, f)
        else:
            continue
        t.CopyFrom(onnx.numpy_helper.from_array(w, t.name))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.log_severity_level = 3
    session = ort.InferenceSession(
        m.SerializeToString(), opt, providers=["CPUExecutionProvider"]
    )
    return np.array(
        [session.run(None, {"Input3": im[None, None]})[0].argmax() for im in x]
    )


Path("runs").mkdir(exist_ok=True)
with threadpool_limits(1), open("runs/pretrained.csv", "x", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(
        ["model", "axes", "scale", "accuracy_pct", "original_agreement_pct"]
    )
    for fun, modes in [
        (mlp, ["input", "pixels", "shuffled", "mid"]),
        (cnn, ["pixels", "channels", "kernels"]),
    ]:
        ref = fun("original", 1)
        for mode, f in [("original", 1)] + [
            (axis_name, f)
            for axis_name in modes
            for f in ([0.8, 0.6] if axis_name == "kernels" else [0.75, 0.5])
        ]:
            pred = ref if f == 1 else fun(mode, f)
            row = [
                fun.__name__,
                mode,
                f,
                round(100 * np.mean(pred == y), 2),
                round(100 * np.mean(pred == ref), 2),
            ]
            writer.writerow(row)
            print(*row, flush=True)
