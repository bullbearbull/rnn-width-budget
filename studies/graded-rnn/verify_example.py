"""Check saved weights against test scores and the step-by-step predictor."""

import argparse
from pathlib import Path

import numpy as np
import predict
import study
from summarize import read

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("folder", nargs="?", type=Path, default=Path("budget"))
    args = ap.parse_args()
    with np.load(args.data) as z:
        assert "".join(z["vocab"]) == predict.VOCAB
    _, _, test = study.load(args.data)
    shared = not (args.folder / "independent.npz").exists()
    weights, shared = predict.load(
        args.folder / ("example.npz" if shared else "independent.npz")
    )
    x, y = (a[:1] for a in test)
    context = "".join(predict.VOCAB[j] for j in x[0])
    scores = read(
        args.folder / ("zero-0.exits" if shared else "zero_independent-0.exits")
    )
    prob = np.array(
        [
            list(predict.predict(weights, context[:j], shared))
            for j in range(1, len(context) + 1)
        ]
    )
    for depth, row in enumerate(scores, 1):
        mean_loss = -np.log2(prob[np.arange(len(context)), depth - 1, y[0]]).mean()
        np.testing.assert_allclose(
            study.score(weights, (x, y), shared, depth), mean_loss, atol=1e-5
        )
        bpc = study.score(weights, test, shared, depth)
        np.testing.assert_allclose(bpc, float(row["test_bpc"]), atol=1e-5)
        print(f"Exit {depth} OK, test BPC {bpc:.6f}")
