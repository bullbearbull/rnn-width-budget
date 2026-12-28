# Which weight groups should we untie first?

**English** · [한국어](README.ko.md) · [Explore scores and selected pairs](results.html) · [Raw data](runs/)

**Selecting pairs by gradient disagreement showed no clear benefit in this experiment.** The largest-gap policy beat random selection on test BPC for three of eight seeds. Keeping width 256 and continuing with the existing Adam state gave the lowest mean test error on this task.

## Eight paired comparisons

Given the `h` in `hello`, predict `o` without seeing `ell`. Bits per character (BPC) measures the average cost of predicting the correct character. Lower is better. Means include the shared 540 updates and each policy’s last 180. Selection time is included in training time.

| Policy | GFLOP | Training (s) | Selection and split (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| Keep 256 (`hold`) | 103.69 | 6.121 | 0.000 | 30.48 | 4.58397 |
| Keep 256, reset Adam (`reset`) | 103.69 | 6.298 | 0.000 | 30.48 | 4.58596 |
| Random (`random`) | 119.95 | 7.104 | 0.038 | 33.76 | 4.58635 |
| Largest gaps (`high`) | 122.58 | 7.094 | 0.159 | 34.57 | 4.59023 |
| Smallest gaps (`low`) | 122.58 | 7.125 | 0.172 | 34.60 | 4.59072 |

The paired test BPC difference (high minus random) had mean +0.00388, median +0.00323 and range −0.00446 to +0.01187. High beat low in six of eight runs, yet lost by 0.02971 BPC on seed 6. The resulting mean gap was only −0.00049. These small differences provide little evidence of a reliable advantage.

High used 18.2% more matrix work, 15.9% more training time and 13.4% more peak RSS than hold. High and random had the same widths. High spent an extra 2.63 GFLOP on scoring and averaged 0.159 seconds for selection and splitting together. Their overall training times were similar. Reset alone raised mean BPC by 0.00199 relative to hold. The effect of resetting Adam could change when combined with a split.

## How stable are the top 32?

The [sensitivity audit](runs/stability.csv) replayed training through update 540, verified the original first selection, then changed one input at a time. This was a separate diagnostic.

| Change | Mean overlap | Mean Spearman correlation over all candidates |
|---|---:|---:|
| Change only the random split perturbations | 4.75 / 32 | 0.279 |
| Replace the latest four batches with the four before them | 14.38 / 32 | 0.533 |

Two independent uniform selections of 32 out of 256 pairs would share four on average. The observed overlap after changing perturbations was close to that expectation. The score from a single perturbation direction did not identify a stable set of pairs. This finding applies to this selection rule. Other adaptive splitting criteria remain untested.

## What gets untied?

Start with storage for 512 hidden units. Units that move together use one representative in the forward and backward passes. The first three stages each last 180 updates at effective widths 32, 128 and 256. At update 540 there are 256 tied pairs. Four recurrent weights connecting one pair to another share a representative.

We split **pairs of hidden units**. Releasing a pair also releases its incoming columns and outgoing rows. Recurrent connections share a value across four entries if both ends remain tied, across two if only one end remains tied, and are independent if both ends have split. This design does not address arbitrary individual matrix entries.

- **hold** continues at width 256 with the saved Adam moments.
- **reset** stays at 256 and resets Adam after updates 540 and 630. It controls for restarting the optimizer when a split occurs.
- **random, high and low** split 32 pairs after each of those updates and reset Adam. They select pairs uniformly without replacement, by largest score or by smallest score. A released pair leaves the candidate pool. The final 180 updates use width 288 for 90 updates and 320 for 90. The end state has 192 tied pairs and 128 independent units.

Timing and split counts are fixed. The policy chooses which pairs to release. Every independent parameter is trainable throughout each stage. We left out the earlier 10% update window to isolate selection.

## How the score works

Two exact copies with identical inputs and outputs receive identical gradients. For each candidate, imagine copying the incoming column and bias, halving the outgoing recurrent and readout rows, then adding a small perturbation to one copy and subtracting it from the other. The two contributions still sum to the same prediction immediately after the split. Perturbations have standard deviation 0.03 divided by the square root of the current width. Within a seed and round, all three policies use the same vectors for the same candidate ID.

On the last four training batches we compute the difference between the siblings’ gradients for their input embeddings, incoming recurrent connections and hidden biases. We average the signed differences over the batches and take the Euclidean norm. The direction of the hypothetical perturbation and the sampled text both influence the score. Selection uses only training data.

We can compute the score for a hypothetical simultaneous release of all remaining pairs while staying compact. The two sibling adjoints sum to the original one. Their difference depends on the opposite perturbations to their outgoing rows. See [policy.py](policy.py) for the calculation. [checks.py](checks.py) compares scores and rankings with a fully expanded 512-unit implementation at both decision points. It also checks prediction continuity, fixed buffer addresses and the next Adam update after checkpoint restoration.

## Measurement

We used the [parent experiment’s](https://github.com/bullbearbull/rnn-width-budget) contiguous 80/10/10 Tiny Shakespeare split. Each 32-character sequence starts with zero state. The task is to predict the character four positions ahead without seeing the three intervening characters. All policies take 720 updates of 16 sequences, with 368,640 training targets. High and low revisit 4,096 of these targets across the two probes. The final test has 111,456 targets.

Seeds 0–7 control the initialization, order of examples and split perturbations. Each seed has one 540-update checkpoint shared by all five continuations. Training uses FP32, Adam at 0.002 and elementwise clipping to [−1, 1]. We compare paired differences within seeds. This is a small exploratory benchmark on a reused test split, with one random partition per seed.

Time and matrix counts include the common 540 updates, each policy’s last 180 updates, scoring candidates and splitting. GFLOP counts only matrix products at 2mkn. Timings exclude startup, initial allocation, checkpoint I/O, validation, testing and the separate sensitivity audit. Linux workers run sequentially with one BLAS thread. Peak RSS is the larger of the cumulative high-water marks recorded after training stages in the common and continuation processes. Those marks can include earlier validation and checkpoint loading. CPU timings vary. GPU memory and parallel throughput were not measured.

## Reproduction

Open [the explorer](results.html) locally to inspect the selected pairs for each seed. The first command summarizes the bundled runs with the standard library. The remaining commands assume Linux with Python 3.12. Preparation downloads the source text and verifies its hash. Choose a fresh output path when repeating the experiment.

```sh
python summarize.py
python -m pip install -r requirements.txt
python checks.py
python prepare.py
python study.py --out repeat
python stability.py --runs repeat
python summarize.py repeat
python dashboard.py
```

`dashboard.py` rebuilds the explorer using the bundled runs folder. [MIT license for the code](LICENSE).
