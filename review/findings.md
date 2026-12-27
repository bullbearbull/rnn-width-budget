# Independent review of the original three runs per method

**English** · [한국어](findings.ko.md) · [Six-seed results](../README.md)

The original calculations hold up. The evidence supports a narrow conclusion about a small character RNN. The choice of validation target and the training budget both affect which model looks most efficient. These runs do not establish a general speedup or an advantage specific to adaptive widening.

This review covers seeds 0–2. The later replication, longer scheduled runs and three additional seeds are documented in the [README](../README.md).

## Cost at the first successful validation check

Each cell gives matrix work in GFLOP followed by elapsed seconds. The adaptive column uses the extended runs. The table includes targets reached by all three scheduled runs within 16 checks.

| Target BPC | Fixed width | Adaptive | Scheduled |
|---|---:|---:|---:|
| 3.40 | 66.13 / 1.846 | 21.53 / 1.567 | 21.22 / 1.348 |
| 3.20 | 132.25 / 3.685 | 90.17 / 4.084 | 80.09 / 3.457 |
| 3.10 | 176.33 / 4.951 | 148.94 / 5.786 | 131.52 / 4.927 |

At 3.40 BPC the adaptive model saved 67.44% of matrix work and 15.08% of elapsed time. Scheduled widening saved 67.91% and 26.96%. At 3.20, the adaptive model took 10.82% longer than fixed width, while scheduled widening finished 6.21% sooner.

The short and extended adaptive runs had identical validation BPC and arithmetic through check 16. Using the short runs changes the time saving at 3.40 to 10.89%. Even within the extended runs it ranged from 0.38% to 28.38% across seeds. We only observe crossings at validation checks. The last checks within 10 seconds averaged 2.890 validation BPC for fixed width and 2.929 for adaptive widening. One fixed-width run took more than 10 seconds to finish. No test scores were collected at matched times.

## Two ways to compare test performance

**Equal character counts.** Adaptive widening saved 45.27% of the arithmetic and 28.10% of the time relative to fixed width. Test BPC increased by 0.08523. Against scheduled widening, adaptive widening lowered test BPC by 0.00355 at a cost of 5.51% more arithmetic and 12.80% more time.

**Equal spending limit.** Fixed width used 352.651 GFLOP and adaptive widening used 347.306 GFLOP. The adaptive model saw 43.75% more characters and took 1.657 seconds longer. Test BPC fell by 0.04289, 0.04148 and 0.01869 across the three seeds. The mean decrease was 0.03435 with a sample standard deviation of 0.01358.

If each independent pair is equally likely to favor either model, three differences in the same direction give a two-sided sign-test p-value of 2/8 = 0.25. Three pairs from one split provide limited evidence. The extended runs reuse the original seeds.

## Checks and limitations

The independent [audit script](audit.py) recomputed character counts, interval sizes, growth decisions, training and evaluation FLOPs, and first-hit costs for 144 short-run rows and 69 extended-run rows. It verified the one-character shift on 892,288 training positions and 111,488 positions in each held-out split. The gradient and prediction-preservation tests passed. The original review checked MNIST against its CSV and left source-text matching, retraining and fresh MNIST inference to the replication. See the [audit output](audit.txt).

The adaptive runs all grew after checks 6 and 9. A fixed rule with those checks would have produced the same paths. A useful follow-up would compare that schedule on new data and separate the effects of extra training and Adam resets. Validation consumed about 25% of fixed-width matrix work, so changing the validation frequency could change the comparison. The MNIST pixel experiment used one MLP and one shuffle.

The original materials omitted the preprocessing script and referred to an unrelated dataset. The review also flagged assumptions about CSV order and seed count. The current repository includes [data preparation](../prepare.py), input digests, [analysis by mode and seed](../analyze.py) and separate output directories.

## Repeat the audit

After following the [setup instructions](../README.md) through `python prepare.py`, run these commands from the repository root in a POSIX shell. They assemble the original folder structure in a temporary directory.

```sh
kit=$(mktemp -d)
mkdir "$kit/datasets"
cp results/original/*.csv "$kit/"
cp datasets/characters.npz "$kit/datasets/"
python review/audit.py "$kit"
```
