# Training a 512-unit RNN by untying groups of weights

**English** · [한국어](README.ko.md) · [Interactive results](results.html) · [Runs](runs/) · [Controls](controls/) · [Final stage](final-stage/)

**Computing one representative per group cut matrix work by 65.7% at 200 updates.** Updating all 512 units in the last quarter brought peak memory back to baseline. In the longer runs, keeping groups of four recurrent weights tied at the end gave the lowest average test error in this pilot.

## Same 102,400 targets

The task is to predict the character four positions ahead. For example, given the h in hello, predict o without seeing ell. Tables report three-seed means. Lower bits per character (BPC) is better.

| Run | Updates | GFLOP | Train (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| `wide` | 200 | 176.48 | 7.51 | 36.42 | 4.6231 |
| `dense_ties` | 200 | 176.48 | 7.29 | 36.43 | 4.6376 |
| `packed` | 200 | 60.61 | 2.95 | 36.45 | 4.6376 |
| `last10` | 200 | 47.38 | 2.56 | 30.63 | 4.6576 |
| `half10` | 200 | 45.33 | 2.13 | 30.69 | 4.6924 |

The largest paired gap between dense_ties and packed was 0.00000030 test BPC. Computing representatives directly reduced training time by 59.6%. Peak RSS for packed rose from 30.00 MiB after 50 updates to 36.45 MiB at the end. Using ten windows in the last quarter kept it at 30.63 MiB, with a loss in prediction quality at equal data.

## Similar matrix budgets

The last10_long run saw 3.6 times as many targets as wide. Peak RSS dropped 15.8%, and test BPC improved on all three seeds. Training took 13.4% longer. Matrix counts alone cannot capture the cost of more optimizer steps and many small operations.

| Run | Updates | GFLOP | Train (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| `wide` | 200 | 176.48 | 7.51 | 36.42 | 4.6231 |
| `packed_long` | 580 | 175.78 | 9.12 | 36.38 | 4.6171 |
| `last10_long` | 720 | 170.56 | 8.52 | 30.67 | 4.5858 |
| `half10_long` | 760 | 172.24 | 8.48 | 30.68 | 4.5994 |
| `fixed256` | 720 | 177.23 | 9.03 | 30.04 | 4.6034 |

## Four models trained on the same 368,640 targets

| Run | Updates | GFLOP | Train (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| `fixed256` | 720 | 177.23 | 9.03 | 30.04 | 4.6034 |
| `hold256` | 720 | 103.69 | 6.14 | 30.22 | 4.5736 |
| `last10_long` | 720 | 170.56 | 8.52 | 30.67 | 4.5858 |
| `full720` | 720 | 218.21 | 10.59 | 36.44 | 4.6028 |

**Three schedules shared their first 540 updates.** For the last 180, full720 untied every weight and updated all channels. The last10_long run untied every weight and updated one window at a time. The hold256 run kept four weights per block and updated all representatives. It had the lowest test BPC on all three seeds. Relative to full720 it used 52.5% fewer training matrix operations, 42.1% less training time and 17.1% less peak RSS. When full resolution was required, last10_long used 15.8% less peak RSS than full720.

Compared with training fixed256 throughout, hold256 improved mean BPC by 0.0298 and used 32.0% less training time. Peak RSS was 0.18 MiB higher. One task and three seeds cannot establish the best width in general. Keeping the Adam history in hold256 could also matter. We added full720 as a follow-up control to compare the final stage directly.

## One network, four resolutions

Imagine 512 hidden units in a single recurrent layer. At first, groups of 16 units behave identically. A 16 × 16 block of recurrent connections therefore has one independent coefficient. Each split increases the number of independent units. All four stages receive a quarter of the updates.

| Weights per block | Block shape | Independent units | Independent recurrent coefficients | All independent parameters |
|---:|---:|---:|---:|---:|
| 256 | 16 × 16 | 32 | 1,024 | 5,281 |
| 16 | 4 × 4 | 128 | 16,384 | 33,217 |
| 4 | 2 × 2 | 256 | 65,536 | 99,137 |
| 1 | 1 × 1 | 512 | 262,144 | 329,281 |

The full weight buffers are allocated and touched before training. The compact path reads a leading submatrix of representatives, saves one hidden state per group and applies Adam only to active values. A split initializes child entries in the same buffers, so the addresses and maximum shapes stay fixed. The values do change at each split. This implements the same computation as a narrower RNN under the tying constraints.

With k copies of a hidden unit, each copy shares its input weights and bias. Each outgoing recurrent and classifier weight is divided by k so the copies sum to the original contribution. **dense_ties** reconstructs this full network on each training step and sums the gradient contributions with the corresponding scaling. **packed** computes directly with the representatives. Arbitrarily tying 256 unrelated scalar weights would not give this equivalence.

Each binary split duplicates incoming columns and replaces an outgoing row with two half-rows plus opposite perturbations. Their sum is unchanged at the transition, and their gradients can then diverge. The 32 → 128 transition uses two splits with no training at 64. Adam restarts when the width changes or a new window opens. It continues across unchanged full-width stages.

## What changes in the last quarter?

- **wide** updates all 512 units throughout. **packed** updates all independent parameters at each resolution.
- **last10** trains like packed through width 256. At 512 it visits ten disjoint channel windows once, in order. Each covers 51 or 52 channels, or 32,793–33,436 parameters including the appropriate readout rows. The output bias is in the first window. At 200 steps each window gets five updates. At 720 steps each gets 18.
- **half10** also divides the width-256 phase into two windows. The suffix **_long** indicates extra updates under a similar training matrix budget. Total updates were chosen to keep windows equal in duration within each phase.
- **fixed256** trains a standalone 256-unit model. **hold256** matches the first 540 updates of last10_long, then stays at 256 with Adam continuing. These two controls were added after viewing seed 0. Comparing hold256 with last10_long tests the whole final-stage decision, including the optimizer reset and window policy.

In the final phase, every unit still contributes to every prediction. Backpropagation through time still uses all 512 channels. Only the selected parameter gradients and Adam states shrink. The two FP32 Adam arrays fall from 2.51 MiB to about 0.25 MiB. The weight buffers alone still use 1.26 MiB. Hidden states, their gradients, temporary arrays, Python and the data also contribute to process memory.

## Measurements

Tiny Shakespeare uses the [original experiment’s](https://github.com/bullbearbull/rnn-width-budget) contiguous 80/10/10 split and trimming. We read 32 characters at a time, reset state at each sequence and predict the character four positions ahead without seeing the intervening three. Validation uses the first 4,096 targets at each quarter. The test uses 111,456 targets at the end. BPC is the mean negative base-2 logarithm of the true character probability.

Each step reads 16 sequences, or 512 targets. Each seed (0, 1, 2) defines one permutation without replacement. Longer runs continue along that permutation. Models starting at different widths use different initial weights. Training uses FP32, Adam at 0.002 and elementwise gradient clipping to [−1, 1]. We fixed the stage lengths in advance and never stopped on test scores. This exploratory pilot reuses a previously examined test split.

Training seconds include splits, backpropagation and optimizer work. They exclude process startup, initial allocation and scoring. GFLOP counts training matrix products at 2mkn per (m × k)(k × n) multiply. It excludes embedding lookups, expansion, gradient reduction, nonlinearities, Adam and memory traffic. Validation uses compact weights even for dense_ties. Each Linux worker runs separately on one BLAS thread. Peak RSS is the process high-water mark at the end of training, including startup and earlier validation. The stage values are cumulative. The separate current RSS reading comes from /proc and can differ slightly owing to sampling and accounting. Timing varies on shared CPUs. GPU memory, parallel throughput and time to a common quality target were not measured.

## Reproduce on Linux

Open [results.html](results.html) locally to switch between budgets, seeds and stages. Python 3.12 can summarize the saved CSVs without third-party dependencies. The preparation script downloads Tiny Shakespeare and checks its hash. Use fresh output directories for reruns.

```sh
python summarize.py
python -m pip install -r requirements.txt
python checks.py
python prepare.py
python study.py --out repeat
python study.py --modes fixed256 hold256 --out repeat-controls
python study.py --modes full720 --out repeat-final
python summarize.py repeat repeat-controls repeat-final
python dashboard.py
```

`dashboard.py` rebuilds the explorer from the bundled records. `checks.py` checks buffer identity, prediction continuity at splits, dense vs compact gradients and Adam updates, and frozen windows. [MIT license for the code](LICENSE).
