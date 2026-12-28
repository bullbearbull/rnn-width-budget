# Should we try both widths before growing a recurrent network?

**English** · [한국어](README.ko.md) · [Explore decisions and candidate scores](results.html)

**On this task, training longer at width 32 paid off.** Paired trials improved on scheduled growth at 720 updates, but the advantage over staying at 32 averaged just 0.00069 BPC. At 1,440 updates the fixed 32-unit model beat paired trials on seven of eight seeds and tied on the eighth.

## 720 updates · 368,640 targets

Tables show means over seeds 0–7. Bits per character (BPC) is the mean negative base-2 logarithm of the true character’s probability. Lower is better. Both time and matrix work include validation and discarded candidates.

| Policy | GFLOP | Total (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|
| Paired trials | 19.97 | 1.84 | 30.11 | 4.57864 |
| Grow on plateau | 25.04 | 1.74 | 30.23 | 4.58810 |
| Schedule | 108.30 | 4.56 | 30.45 | 4.58397 |
| Fixed 32 | 7.10 | 1.02 | 30.17 | 4.57933 |
| Fixed 128 | 55.89 | 2.88 | 30.10 | 4.57222 |

Three of 16 trials accepted growth. Five seeds finished at 32 and three at 128. Paired trials used 81.6% less matrix work and 59.6% less time than the schedule. Compared with immediate growth on a plateau they improved mean test BPC by 0.00947 while taking 5.7% longer. Fixed 128 had the lowest mean test BPC.

## 1,440 updates · 737,280 targets

| Policy | GFLOP | Total (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|
| Paired trials | 166.88 | 8.14 | 31.71 | 4.56473 |
| Fixed 32 | 14.19 | 2.31 | 30.14 | 4.54637 |
| Fixed 128 | 111.77 | 5.69 | 30.15 | 4.57600 |

Eight of 81 trials accepted growth. One seed finished at 32, six at 128 and one at 256. Discarded training and validation, copies and decision handling averaged 4.24 seconds per run, or 52.0% of the time summed over all eight seeds. Discarded matrix work averaged 107.01 GFLOP. Seed 5 rejected width 512, but merely trying it raised peak RSS from 30.98 MiB to 37.73 MiB.

Paired trials took 3.52 times as long as fixed 32 and had 0.01836 higher test BPC. They beat fixed 128 on six of eight seeds. Training fixed 32 longer reduced mean test BPC from 4.57933 to 4.54637. For this dataset and training setup, letting a small model train longer was a strong baseline.

## Did the same decisions hold on different text?

We replayed the 16 short-run comparisons using independent model copies and applied the same rule to the remaining 107,360 validation targets, which never influenced decisions. Two of the three accepted expansions retained a gain of at least 0.005 BPC. The third lost 0.00151 BPC. One of 13 rejected expansions cleared the threshold in this audit. In total, 14 decisions agreed. This measures the candidates directly after each trial. It cannot predict how their relative performance will evolve later.

This exploratory result covers one task, short runs and eight seeds. Earlier experiments used the same test split. The extended runs repeat the first 720 updates, so the two horizons are not independent replications.

## When to grow

1. The weight bank has room for 512 units. Initially a 16 × 16 block of recurrent weights shares a representative, giving effective width 32. The next possible widths are 128, 256 and 512. Every independent parameter at the active width is trainable.
2. Score the same 4,096 validation targets every 60 updates. After at least two checks at the current width, improvement below 0.01 BPC since the previous check, including deterioration, triggers a trial on the next interval. Start a new history after changing width.
3. From the same starting weights, train both candidates on the same next 60 minibatches. The incumbent keeps its Adam moments. The wider model splits weights with opposite perturbations to preserve predictions at the transition and starts fresh Adam moments. Accept growth if its validation BPC is at least 0.005 below the incumbent’s.
4. Keep the winning 60 updates. On rejection, restore the trained incumbent’s active weights, optimizer and random generator state. Both candidates use the same fixed-capacity arrays. Future splits overwrite inactive slots.

The thresholds, interval length and Adam reset at expansion are design choices for this pilot. The comparison includes both the width change and the optimizer restart. Successive rejections can lead to trials in consecutive intervals.

## Comparisons and accounting

- **Paired trials** use the rule above. **Grow on plateau** uses the same trigger and goes straight to the next width, skipping the incumbent candidate.
- **Schedule** reproduces the previous run with 180 updates at width 32, 180 at 128 and the remaining 360 at 256. Validation never changes its timing.
- **Fixed 32 and 128** allocate only their respective widths. We added fixed 32 and a 1,440-update follow-up after seeing early runs stay at 32. The follow-up repeats the first 720 updates and continues along the same permutation.

We used the [parent experiment’s](https://github.com/bullbearbull/rnn-width-budget) contiguous 80/10/10 Tiny Shakespeare split. Each 32-character sequence begins with zero state. The target is four positions ahead, without revealing the intervening characters. One update covers 16 sequences or 512 targets. Policies use the same shuffled examples without replacement per seed. The trial policy reuses the same interval for both candidates. Training uses FP32, Adam at 0.002 and componentwise clipping to [−1, 1]. Each run evaluates 111,456 test targets once at the end.

Total time includes training, validation, discarded candidates, splitting, copying, rollback and decisions. It excludes process startup, initial allocation, final testing and the separate audit. GFLOP counts training and validation matrix products at 2mkn per (m × k)(k × n) multiplication. Memory traffic, elementwise operations and Adam are excluded from these counts. Peak RSS is the cumulative process high-water mark recorded after each decision. Linux workers run sequentially with one BLAS thread. Timing varies on shared CPUs. The experiment does not measure GPU memory or parallel throughput.

## Reproduce on Linux

The first command uses only the standard library. The rest assume Python 3.12. Preparation downloads the text and verifies its hash. Use new output paths for reruns. Regenerating the explorer updates results.html.

```sh
python summarize.py
python -m pip install -r requirements.txt
python checks.py
python prepare.py
python study.py --out repeat
python study.py --suite small --out repeat-small
python study.py --suite long --out repeat-long
python summarize.py repeat repeat-small repeat-long
python audit.py --runs repeat --out repeat-audit.csv
python explorer.py repeat repeat-small repeat-long
```

[MIT license](LICENSE) · [Main runs](runs/) · [Fixed 32](small/) · [Longer runs](long/) · [Audit](audit.csv)
