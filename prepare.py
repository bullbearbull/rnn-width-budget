"""Recreate the 128-character archive and verify upstream inputs by SHA-256."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

FILES = {
    "input.txt": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    ),
    "mnist.npz": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    ),
    "mlp.safetensors": (
        "https://huggingface.co/dacorvo/mnist-mlp/resolve/main/model.safetensors",
        "59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec",
    ),
    "mnist.onnx": (
        "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mnist/model/mnist-8.onnx",
        "2f06e72de813a8635c9bc0397ac447a601bdbfa7df4bebc278723b958831c9bf",
    ),
}


def fetch(name):
    url, expected = FILES[name]
    p = Path("datasets") / name
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        content = p.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Unexpected source content for {name}")
    if not p.exists():
        p.write_bytes(content)
    return p


def prepare():
    text = fetch("input.txt").read_text(encoding="utf8")
    vocab = sorted(set(text))
    ids = {ch: i for i, ch in enumerate(vocab)}
    n = len(text)
    tokens = np.fromiter(map(ids.__getitem__, text), dtype=np.int64)
    result = {"vocab": np.array(vocab)}
    for name, chunk in zip(
        ("train", "val", "test"), np.split(tokens, [int(0.8 * n), int(0.9 * n)])
    ):
        size = ((len(chunk) - 1) // 128) * 128
        for offset, key in enumerate(("x", "y")):
            result[f"{key}_{name}"] = chunk[offset : offset + size].reshape(-1, 128)
        print(name, size)
    np.savez_compressed("datasets/characters.npz", **result)


if __name__ == "__main__":
    prepare()
