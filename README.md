# When should a character RNN grow?

<p align="center">
  <b>English</b> · <a href="README.ko.md">한국어</a><br>
  <a href="https://bullbearbull.github.io/en/posts/rnn-width-budget/">Interactive article</a> · <a href="#check-the-numbers-in-one-command">Check the numbers</a> · <a href="#reproduce-the-experiment">Reproduce it</a> · <a href="BENCHMARK.md">Memory and timing</a> · <a href="SCALE.md">512-unit experiment</a> · <a href="studies/README.md">Five follow-up studies</a> · <a href="review/findings.md">Independent review</a>
</p>

A recurrent neural network (RNN) predicts the next character in a play by keeping a running summary of what it has read. The number of values in that summary is its hidden width. Should we train with 128 values from the start, or begin with 32 and double the width twice?

**It depends on what you hold constant.** After two passes through [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), the full-width model predicted the next character more accurately. With the same budget for matrix multiplications, the smaller model could read 43.75% more text. Both ways of growing the model then beat the full-width baseline on all six seeds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ranking-dark.svg">
  <img alt="With equal characters, fixed width has the lowest test BPC at 2.9798. Under an equal compute cap the order flips: adaptive 2.9455, scheduled 2.9565, fixed width 2.9798." src="figures/ranking.svg" width="100%">
</picture>

## Predicting four characters ahead

We tried training 10% of the model at a time and gradually untying groups of 256 recurrent weights. Computing each group once cut matrix work by 65.7%. Peak memory climbed back up when we untied every weight. Of the three policies tested at 1,440 updates, keeping width 32 was fastest and gave the lowest test error.

[Results and reproduction instructions for all five studies](studies/) · [Follow-up article](https://bullbearbull.github.io/en/posts/rnn-resolution-trials/)

## Why the ranking changed

- **BPC** means bits per character. If the model gives the correct character a probability of 1/2, that prediction costs 1 bit. A probability of 1/8 costs 3 bits. We average that cost over the text. Lower is better.
- **GFLOP** counts billions of floating-point operations. Here we count matrix multiplications in training, validation and checks around each expansion. The total leaves out other work, so it cannot tell you how many seconds a run took.

The original experiment used seeds 0–2. Compare the first two rows to see what happens with the same amount of text. Compare the first and last rows to see what happens with the same compute cap.

| Training run | Characters read | GFLOP | Seconds | Test BPC ↓ |
|---|---:|---:|---:|---:|
| Fixed width, two passes | 1,784,576 | 352.65 | 10.06 | 2.9798 |
| Adaptive, two passes | 1,784,576 | 193.02 | 7.23 | 3.0651 |
| Adaptive, extended | 2,565,344 | 347.31 | 11.71 | **2.9455** |

At two passes, adaptive widening saved 45.27% of the matrix work but scored 0.08523 BPC worse. The savings paid for seven more training intervals, or 780,768 more characters from the same plays. That brought the score 0.03435 BPC below the baseline. It also took about 1.66 seconds longer.

### How much did the widening rule matter?

Each pass has eight validation checks. A seed determines the initialization and the order of training examples. For a given seed, all three models read the examples in the same order.

| Mode | Hidden width | When the model grows |
|---|---|---|
| `full` | 128 | Never |
| `scheduled` | 32 → 64 → 128 | After checks 5 and 10 |
| `adaptive` | 32 → 64 → 128 | When validation BPC improves by at most 5% over two intervals or gets worse |

We extended the scheduled runs and added seeds 3–5 to all three modes. Each model stopped before the next complete interval would exceed **352,651,378,688 FLOP**, the cost of two full-width passes. That allowed 16 intervals at full width and 23 for either widening rule. Unused budget explains the different totals.

| Mean test BPC ↓ | Seeds 0–2 | Seeds 3–5 | All six |
|---|---:|---:|---:|
| Fixed width | 2.9798 | 2.9692 | 2.9745 |
| Scheduled | 2.9565 | 2.9469 | 2.9517 |
| Adaptive | 2.9455 | 2.9439 | **2.9447** |

Adaptive widening edged out the schedule on five of six seeds, by 0.0070 BPC on average, using 10.08 more GFLOP. It chose checks 6 and 9 every time. A schedule fixed at those checks would have followed the same path. One data split cannot settle whether tracking progress helps on other texts. Extra training and the Adam resets may also contribute.

## Why less arithmetic can take longer

We used validation BPC to decide when to grow and to measure time to a target. We reserved test BPC for the end of each run. The chart shows the original fixed-width and extended adaptive runs, averaged over seeds 0–2.

![Adaptive widening used fewer matrix operations at all six targets. Elapsed time fell only at 3.40 BPC.](figures/targets.svg)

At **3.40 BPC**, adaptive widening cut matrix work from 66.13 to 21.53 GFLOP. Time fell only 15.1%. At **3.20 BPC**, it needed 68.2% as much matrix work as the fixed-width model but processed only 61.5% as many operations per second. Dividing those ratios gives 1.11 times the elapsed time.

Here throughput is counted matrix work divided by total elapsed time. We did not isolate the costs of small matrices, Python loops or memory access. In a rerun on a shared CPU, the adaptive model reached 3.20 BPC 7.3% faster. Treat the timing in this repository as a record of specific runs.

## Can two models train side by side with less memory?

**Starting small saved memory early in training.** We ran the same six seeds again on a CPU, one model at a time. For each stopping point, we averaged the highest amount of RAM each process had used up to that point (peak RSS).

| Stopping point | Fixed width | Adaptive | Memory saved |
|---|---:|---:|---:|
| Same 669,248 characters | 69.56 MiB | 56.56 MiB | 18.7% |
| Validation BPC of 3.40 | 69.54 MiB | 60.60 MiB | 12.9% |
| Compute cap | 69.56 MiB | 68.88 MiB | 1.0% |

If both models train to completion, allow room for both at width 128. Running two adaptive models together raised the observed peak from 64.34 to 121.33 MiB compared with running them one at a time. This comparison uses proportional set size (PSS), which divides shared memory among the processes using it.

The payoff was **getting both results 10.09 seconds sooner on average**. Each model took longer to train (35.68 seconds, up from 22.80), but the runs overlapped. The wait for both fell from 47.10 to 37.01 seconds, a 21.4% saving. Two fixed-width jobs finished together in 36.85 seconds. Both approaches supported concurrent training on this machine.

See the [measurement guide and results for each seed pair](BENCHMARK.md) or run `python summarize_benchmark.py` to check the numbers from the saved logs.

## What changes at 512 units and a longer prediction horizon?

In `hello`, the model sees `h` and has to predict `o` before seeing `ell`. We raised the final parameter count from 33,217 to 329,281 and retrained all controls with the new settings. After 245,760 characters, a fixed-width model with 512 units scored 3.4758 test BPC for the next character and 4.6233 for the fourth character ahead.

Here are the three-seed means for the harder task under a common compute cap.

| Measurement | Fixed 512 | 128 → 256 → 512 |
|---|---:|---:|
| Peak RSS through 61,440 characters | 68.90 MiB | **49.87 MiB** |
| Peak RSS through final validation | **68.90 MiB** | 72.13 MiB |
| Training and validation time | 17.67 s | 16.48 s |
| Test BPC | 4.6233 | 4.6158 |

**Starting small saved 27.6% of peak memory early on, but raised the peak by 4.7% over the full run.** All three seeds showed that reversal. The growing model won on test BPC on two of three seeds. See [per-seed results and methods](SCALE.md) or check the logs offline with `python summarize_scale.py`.

## Check the numbers in one command

Open a terminal in the repository root and run the command below with Python 3.12. The logs are included, so you can check the results offline without installing packages or training a model.

```sh
python analyze.py
```

Near the end of the output, look for these six-seed averages.

```text
full       352.65 GFLOP   2.9745 test BPC
scheduled  337.23 GFLOP   2.9517 test BPC
adaptive   347.31 GFLOP   2.9447 test BPC
```

## Reproduce the experiment

### 1. Check the saved logs and draw the charts

```sh
python -m unittest -v
python chart.py
```

The tests compare the original and replayed records, check the extra seeds and verify both figures. The chart command writes `runs/targets.svg` and `runs/targets.ko.svg`. Leave Python assertions enabled when running any checks.

### 2. Train from scratch

The commands below use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python lm_check.py
python run.py
python run.py --extra
python analyze.py runs
```

| Step | What to expect |
|---|---|
| `prepare.py` | Downloads the text, checks its SHA-256 digest and writes `datasets/characters.npz`. To reuse a local copy, put it at `datasets/input.txt`. |
| `lm_check.py` | Checks gradients by finite differences and verifies that widening preserves predictions. |
| `run.py` | Trains seeds 0–2 and writes `lm.csv`, `budget.csv` and `scheduled.csv` under `runs/`. |
| `run.py --extra` | Trains all three modes under the cap for seeds 3–5 and writes `runs/extra.csv`. |
| `analyze.py runs` | Checks the new logs against the original experiment and prints the comparisons. |

Training stops if an output CSV already exists. To keep the previous logs and start a new run, add `--out runs2` to both training commands and finish with `python analyze.py runs2`. NumPy or BLAS differences can change the trajectory enough to fail a strict comparison. To benchmark time, repeat the runs on an otherwise idle machine and rotate the order.

<details>
<summary>How to read the logs</summary>

Each CSV row covers one validation check. Group rows by `mode` and `seed`, then sort by `check`. Add `train_GFLOP` and `eval_GFLOP` **on the same row**. Both columns are cumulative. For each target we take the first row with `val_BPC` at or below the target for each seed, average costs across seeds, then compute savings. A blank `test_BPC` means the run was still in progress.

- [Original logs](results/original/) contain 144 two-pass records, 69 extended adaptive records and 16 MNIST conditions.
- [Replay logs](results/replay/) add the scheduled extension and three new seeds. All 213 original RNN records matched except for elapsed time. The short and extended runs share their initial trajectory and count as one seed.
- [Review notes](review/findings.md) explain the original three-seed comparison. The [audit output](review/audit.txt) predates the extra runs.

</details>

<details>
<summary>Model, data split and FLOP accounting</summary>

The corpus contains 65 distinct characters. We split it in order, 80/10/10, and pair each input with the next character. We keep complete blocks of 128 positions in each split. This gives 892,288 training positions and 111,488 each for validation and testing. Training uses sequences of length 32 with a fresh zero hidden state.

The single-layer NumPy tanh RNN uses FP32, batches of 64, Adam at 0.003, elementwise gradient clipping at ±1 and one BLAS thread. The adaptive rule waits for at least three checks at the same width. It doubles the width when the latest validation BPC is at least 95% of its value two checks earlier.

Following the idea behind [Net2Net](https://arxiv.org/abs/1511.05641), each expansion duplicates incoming connections and splits outgoing weights so the two contributions add up to the original. The model checks that probabilities change by less than 0.00001 on a 256-character probe, then resets Adam and the validation history.

For hidden width H, we estimate `6H(H + 65)` matrix FLOPs per training character and `2H(H + 65)` per validation character. The count includes the probes. Timing also includes input lookups, activations, softmax and optimizer updates. The final test counts only toward the time for both jobs to finish in the [concurrency benchmark](BENCHMARK.md).

We ran the replication on Linux x86-64 with an Intel Xeon Platinum 8573C, Python 3.12.14, NumPy 2.3.5 and OpenBLAS 0.3.30.

</details>

## What's in the repository

| Path | Contents |
|---|---|
| [`lm.py`](lm.py) | Character RNN training and widening |
| [`run.py`](run.py) · [`prepare.py`](prepare.py) | Full training runs, data preparation |
| [`analyze.py`](analyze.py) · [`chart.py`](chart.py) | Log checks and comparisons, chart drawing |
| [`lm_check.py`](lm_check.py) · [`test_records.py`](test_records.py) | Gradient and widening checks, saved-record tests |
| [`benchmark.py`](benchmark.py) · [`summarize_benchmark.py`](summarize_benchmark.py) | Measure memory and timing for paired runs and verify the logs |
| [`scale.py`](scale.py) · [`summarize_scale.py`](summarize_scale.py) | Run and verify the four-step prediction experiment |
| [`pretrained.py`](pretrained.py) | MNIST weight-reduction experiment |
| [`results/`](results) · [`figures/`](figures) · [`review/`](review) | Original and replay logs, figures, independent review |

## Optional experiment with MNIST

What happens if we shrink a trained weight matrix and then restore its shape? Preserving the pixel grid of each input neuron gave 96.13% accuracy. Shuffling the pixels first gave 77.53%. This measures classification accuracy after reconstruction and makes no claim about training speed.

```sh
python -m pip install -r requirements-mnist.txt
python pretrained.py
```

This downloads [MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz), an [MLP](https://huggingface.co/dacorvo/mnist-mlp) and an [ONNX CNN](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist). For each of 16 conditions, `runs/pretrained.csv` reports accuracy on 10,000 test images and agreement with the unmodified model. The replay matched all 16 rows at the recorded precision.

## License

The experiment code is available under the [MIT License](LICENSE). Datasets and pretrained models are downloaded separately and remain subject to their providers’ terms.
