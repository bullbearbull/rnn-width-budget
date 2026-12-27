# Predicting four characters ahead with a wider RNN

**English** · [한국어](SCALE.ko.md)　|　[Main experiment](README.md) · [Interactive article](https://bullbearbull.github.io/en/posts/rnn-width-budget/) · [Logs](results/scale/)

In `hello`, a model that has just read `h` would normally predict `e`. Here it has to predict `o` before seeing `ell`. We also increased the final width from 128 to 512, taking the parameter count from 33,217 to 329,281.

**Starting at width 128 saved 27.6% of peak memory early on. By the end, the growing model's peak was 4.7% higher on average.** All three seeds showed that reversal.

## Did the larger model help?

We trained three fixed-width controls from scratch on 245,760 characters each. Test BPC measures how many bits it took to predict a character. Lower is better. Each column labeled with a seed is one run.

| Target | Width | Seed 0 | Seed 1 | Seed 2 | Mean test BPC |
|---|---:|---:|---:|---:|---:|
| Next character | 512 | 3.4565 | 3.4750 | 3.4959 | **3.4758** |
| Fourth character ahead | 128 | 4.7856 | 4.8013 | 4.7982 | 4.7950 |
| Fourth character ahead | 512 | 4.6283 | 4.6242 | 4.6173 | **4.6233** |

At width 512, moving the target three places farther away cost 1.1474 extra bits per prediction. On that harder task, increasing width from 128 to 512 saved 0.1718 bits on average. A predictor relying on character frequencies alone scored 4.8301. The remaining comparisons all use the four-step task.

## When did starting small pay off?

The adaptive runs grew after checks 4 and 7 on all three seeds. The first three rows below compare training on the same text. The last shows what happened when the growing model spent more of the compute allowance. Times and scores are means over seeds 0–2.

| Model | Characters | GFLOP | Seconds | Validation BPC | Test BPC |
|---|---:|---:|---:|---:|---:|
| Fixed 128 | 245,760 | 46.14 | 2.54 | 4.7194 | 4.7950 |
| Fixed 512 | 245,760 | 551.79 | 17.67 | 4.5757 | 4.6233 |
| 128 → 256 → 512 | 245,760 | 283.91 | 9.44 | 4.6576 | — |
| 128 → 256 → 512 | 348,160 | 513.82 | 16.48 | 4.5751 | 4.6158 |

With the same input count, adaptive widening saved 48.5% of matrix work but made worse predictions. Under the common cap it read 41.7% more text and beat fixed 512 by 0.0075 test BPC on average. Its three test scores were 4.6308, 4.6076 and 4.6089. It lost on seed 0. Three seeds and this small gap give little evidence of a reliable quality advantage.

| First validation score at or below | Fixed 128 | Fixed 512 | Adaptive |
|---|---:|---:|---:|
| 4.80 BPC | 1.09 s | 4.07 s | 1.52 s |
| 4.70 BPC | Never in 12 checks | 8.39 s | 8.55 s |

The quickest way to reach 4.80 was to stay small. At 4.70, the two models that reached width 512 had similar times. The faster method varied by seed.

## Did widening reduce the memory needed to finish?

| Measurement | Fixed 512 | Adaptive | Change |
|---|---:|---:|---:|
| Peak RSS through 61,440 characters | 68.90 MiB | 49.87 MiB | −27.6% |
| Peak RSS through final validation | 68.90 MiB | 72.13 MiB | +4.7% |
| Time-averaged PSS through final validation | 58.60 MiB | 60.08 MiB | +2.5% |
| Cumulative PSS through 245,760 characters | 1,035.5 MiB·s | 547.3 MiB·s | −47.1% |
| Cumulative PSS through final validation | 1,035.5 MiB·s | 990.2 MiB·s | −4.4% |

The growing model spent most of its training time at width 512. Parameters and Adam buffers alone reached 3.77 MiB in both models. The logs show when peak memory rose, but cannot separate the effects of array allocation, temporary buffers and allocator reuse.

| Adaptive minus fixed 512 at the cap | Peak RSS (MiB) | Time (s) | Cumulative PSS (MiB·s) |
|---|---:|---:|---:|
| Seed 0 | +3.33 | −3.12 | −158.8 |
| Seed 1 | +3.20 | −0.28 | +9.6 |
| Seed 2 | +3.15 | −0.16 | +13.3 |

The entire average saving in MiB·s came from seed 0. On the other two seeds the time savings were too small to offset higher average memory use. The peak matters when deciding whether a job will fit.

## Two independent jobs

We repeated seeds 0 and 1 together once per method. Every validation score and final test score matched the corresponding single run.

| Method | Sequential | Concurrent | Sampled peak PSS, one at a time | Sampled peak PSS, together |
|---|---:|---:|---:|---:|
| Fixed 512 | 41.54 s | 31.36 s | 64.25 MiB | 124.48 MiB |
| Adaptive | 37.57 s | 27.75 s | 67.63 MiB | 127.12 MiB |

Both pairs finished sooner when run together. The adaptive pair still needed slightly more memory. One pair per method cannot establish a general speedup or an increase in the number of models that fit at once.

## What changed in this experiment?

- **Target.** At position *t*, predict the character at *t + 4* using only characters through *t*. The model never sees the three intervening characters before that prediction. It makes one direct prediction, with no feedback from generated characters. The control predicts *t + 1* from the same input. Both heads have 65 outputs. The hidden state resets every 32 characters.
- **Data.** We reused the [Tiny Shakespeare splits](prepare.py) and kept every target in its own split. The training pool contains 27,520 blocks of 32 characters. Each seed shuffles these blocks once without replacement, with identical order across methods. Every check scores the same 512 validation blocks (16,384 targets, chosen with seed 2026). The final test covers 111,456 targets. A reference predictor uses training character frequencies with one extra count per character and ignores context.
- **Optimization.** We used FP32, a tanh RNN and Adam with a learning rate of 0.001. Both training and evaluation batches contain 64 sequences. We used seed 99 for exploratory runs at 0.003 and 0.001, then set the rate and the two validation targets before measuring seeds 0–2. The pilot used a different sample and is excluded. The earlier width-128 benchmark used different settings, so all comparisons here use fresh controls.
- **Widening.** Start at 128. After at least three checks at the current width, double it if validation BPC has fallen by at most 5% over the last two intervals or has risen. Each expansion preserves predictions on a probe within 0.00001, then clears Adam's running estimates and the validation history. The maximum width is 512.
- **Budget.** Each interval trains on 20,480 characters and ends with validation. Fixed width stops after 12 intervals. We record the adaptive model at that same point and allow it to continue while the next complete interval fits within the 512-wide baseline's 551.79 GFLOP. The count includes matrix multiplication for training, validation and expansion probes. Each model sees the test split only at its own endpoint. At equal character counts, compare validation scores.
- **Scope.** This is a short run over part of one corpus. Predicting a more distant character tests a different conditional distribution. It does not establish longer memory, convergence, or a result for larger architectures. Seed variation here comes from initialization and training order on a single split.

## How to read the measurements

The [raw files](results/scale/) use `next` for width 512 at horizon 1. At horizon 4, `small` means fixed 128, `wide` means fixed 512 and `grow` means adaptive. For example, [grow-0-0.csv](results/scale/grow-0-0.csv) records a single training run. [grow-01-0.csv](results/scale/grow-01-0.csv) records seed 0 when seeds 0 and 1 ran together.

- **Peak RSS** is the Linux process high-water mark from startup through a given validation check. It includes Python, arrays and shared pages.
- **Average PSS** apportions shared pages to their users. The parent sampled each worker about every 40 ms. We integrate over training and validation, giving each sample the time up to the midpoint between adjacent samples and extending the outermost readings to the window edges. Dividing MiB·s by elapsed seconds gives the time average. For example, 60 MiB held for 10 seconds costs 600 MiB·s. The estimate can miss brief spikes.
- **Timing** in each worker starts after initialization and ends at validation, excluding the final test. [Job times](results/scale/times.csv) include launch, test and exit. We compare the sum of the two single-job times with one concurrent pair. We sum PSS only while both are training, then take the observed peak. These are independent jobs on a shared CPU with one BLAS thread each. We did not enforce a tight RAM limit or measure GPU memory.

## Reproduce

With Python 3.12 in the repository root, run `python summarize_scale.py` for an offline check using the standard library. The script recomputes matrix counts, checks width transitions, checks the score trajectories of the concurrent repeats against the single runs, and integrates the sampled memory traces. For a new Linux run, follow the [training setup](README.md) through `python lm_check.py`, then run the following commands with access to `/proc/<pid>/smaps_rollup` and cgroup v2.

```sh
python scale.py
python summarize_scale.py runs/scale
```

Choose a new output directory with `--out runs/repeat-scale` for each repeat. Different BLAS implementations and CPU loads can affect scores and timing. See the [recorded environment](results/scale/environment.json).
