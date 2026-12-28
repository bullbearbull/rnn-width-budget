# Moving a 10% training window through a growing feature stack

**English** · [한국어](README.ko.md)

We trained a ten-block character RNN to predict four positions ahead on Tiny Shakespeare. **Updating one block at a time reduced peak memory, but the model lost predictive accuracy.** With almost the same training time, a variant that predicted at the current block regained much of the lost accuracy. It read four times as many characters. All three seeds still favored joint training on test BPC.

| Method | Updates | Characters | Training time | Peak RSS | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| Joint | 200 | 102,400 | 10.35 s | 37.86 MiB | 4.6023 |
| Window | 200 | 102,400 | 5.12 s | 32.80 MiB | 4.8401 |
| Local | 200 | 102,400 | 2.39 s | 30.45 MiB | 4.8442 |
| Window, longer | 400 | 204,800 | 9.45 s | 32.89 MiB | 4.8077 |
| Local, longer | 800 | 409,600 | 9.29 s | 30.55 MiB | 4.6597 |

These are three-seed means. A simple character-frequency predictor trained on the same first 102,400 targets scored 4.8309 BPC, better than either short window run. The longer local variant saved 19.3% of peak RSS relative to joint training, with a 0.0574 BPC penalty. This pilot tests one forward sweep from random initialization. It does not isolate the effect of local losses from additional training in the longer runs, or test a pretrained model, overlapping windows or repeated sweeps.

## What the 10% window means

We interpret resolution as the number of features available at a character position. Each recurrent block appends a new set of tanh features to the existing representation. It can read the raw character and all earlier features. Starting with 65 one-hot inputs, the representation grows through 200, 299, 380, 450, 512, 569, 621, 670, 716 and 760 channels. The number of **new** features per block decreases as the input grows, keeping each block near one tenth of the parameter budget. This architecture differs from the earlier single-layer width-512 model.

Each block contains its own input and recurrent matrices, hidden bias and contribution to the 65 output logits. We sum these contributions before the softmax. The complete model has 361,076 parameters. One block has 35,789 to 36,409 parameters (9.91–10.08%). All weights remain in RAM. The optimizer keeps its two FP32 moment arrays only for the active parameters.

- **Joint** trains all ten blocks together on the final prediction.
- **Window** moves from block 1 to 10 once. Only the current block is updated. The prefix is frozen. The frozen suffix still runs, and we propagate input gradients through it to the current block.
- **Local** uses the same moving window but makes predictions from the sum of logits through the current block. It skips the untrained suffix for that update. The next block learns to adjust the existing prediction. All validation and test scores use the entire model.

With 200 updates, each window gets only 20 updates. The longer runs increase the total updates to 400 or 800 and read two or four times as many characters. We picked these runs after seeing the first seed. They are exploratory and do not exactly match time or compute.

## How we measured

We reused the original Tiny Shakespeare split. Predictions at position t target t + 4, with no access to the three intervening characters. We dropped incomplete 32-character blocks separately within each split. Seeds 0–2 set the initial weights and sample order. Each batch contains 16 sequences of length 32. We used FP32 and Adam at 0.002. All modes share the same initialization and input order for a given seed. The longer runs extend the same prefix without replacement. No checkpoints were selected on the test set.

Times sum training only and include optimizer construction. Peak RSS is the Linux high-water mark at training boundaries. It includes startup, the loaded data and earlier validation checks. The last validation and test are excluded. Each run uses a separate process and one OpenBLAS thread on a shared CPU. Results from this environment are not GPU memory estimates. Clock times vary. Each run scores 111,456 held-out characters at the end. Stage validation uses just 2,048 targets. The CSV column `features` gives the feature width at the corresponding block index, including for joint training where all ten blocks run on every update.

## Reproduce on Linux

With Python 3.12, run the following from the extracted folder. Only NumPy 2.3.5 is required for training. The summary of saved logs uses only the standard library. The included preparation script comes from [rnn-width-budget](https://github.com/bullbearbull/rnn-width-budget) and verifies the Tiny Shakespeare source before generating the data. An existing `characters.npz` can also be supplied via `--data`.

```sh
python summarize.py
python -m pip install numpy==2.3.5
python prepare.py
python study.py --check
python study.py --data datasets/characters.npz --out repeat
python study.py --data datasets/characters.npz --out repeat-long --longer
python frequency.py
```

The gradient checks cover local and full losses and verify that exactly one block changes in each window update. `runs/` contains the equal-step logs and `longer/` the extended logs. Choose new output directories for repeats. Source code is available under the [MIT license](LICENSE).
