# How much memory and time does widening save?

**English** · [한국어](BENCHMARK.ko.md)　|　[Main experiment](README.md) · [Raw measurements](results/benchmark/)

We reused the six seeds from the original comparison to ask two questions. Does starting small reduce peak memory? How long do we wait for two results if we train the models together? Each job trained its own character RNN from scratch. The models never exchanged gradients.

## When does the smaller model use less memory?

The answer depends on when you stop. We measured peak resident memory (RSS) in MiB for each training process running alone, then averaged over the six seeds. For a BPC target we read the high-water mark at the first validation check that met the target. We let the jobs continue so we could also measure the peak after the model reached full width.

| Peak RSS through | Fixed width | Adaptive | Change |
|---|---:|---:|---:|
| Sixth check | 69.56 | 56.56 | -18.7% |
| Validation BPC ≤ 3.40 | 69.54 | 60.60 | -12.9% |
| Validation BPC ≤ 3.20 | 69.56 | 68.85 | -1.0% |
| Last check | 69.56 | 68.88 | -1.0% |

The first six intervals covered the same 669,248 characters. Adaptive widening used 18.7% less peak memory over that stretch. At 3.40 BPC one adaptive run was still at width 32 and five had reached 64. All six had reached 128 by 3.20 BPC, when the memory gap narrowed to about 1%.

The weights and Adam's two running estimates are easy to count. With 65 characters and hidden width H, the input and output matrices have 65H entries each. The recurrent matrix has H², and the two biases add H + 65. Each entry takes four bytes in each of three FP32 arrays.

```text
bytes = 12 × (H² + 131H + 65)
```

Going from 128 units to 32 takes this part of the model from 389.26 to 61.89 KiB, a reduction of 84.1%. The training process also holds gradients, intermediate activations, temporary arrays, data and the Python runtime. Some of these costs vary with width, while others stay roughly constant.

## How long does one job take?

These times are in seconds for one job running alone, averaged across the same six seeds. Each row uses a different stopping rule.

| Stop after | Fixed width | Adaptive | Change in time |
|---|---:|---:|---:|
| Validation BPC ≤ 3.40 | 3.94 | 3.35 | -15.0% |
| Validation BPC ≤ 3.20 | 7.55 | 8.02 | +6.2% |
| Two passes | 19.82 | 13.62 | -31.3% |
| Compute cap | 19.82 | 22.80 | +15.0% |

Adaptive widening reached 3.40 BPC sooner. At 3.20 the order reversed. Even the same two training runs can give different answers depending on when you stop the clock. At two passes the adaptive model had spent 31.3% less time, but it went on to read 43.75% more characters under the cap. By then it had taken 15.0% longer and earned a better mean test score (2.9447 vs. 2.9745 BPC).

## What happens when two jobs run at once?

We gave each job the full compute allowance. Timing one model tells us how long a single run takes. Timing the pair tells us how long we wait for both results. For memory, we measured proportional set size (PSS) so that two processes sharing a page each get charged their share.

| Setup | Training per model (s) | Both jobs done (s) | Early peak PSS (MiB) | Peak PSS (MiB) |
|---|---:|---:|---:|---:|
| Fixed, sequential | 19.82 | 41.30 | 65.05 | 65.05 |
| Fixed, concurrent | 33.28 | 36.85 | 124.24 | 124.24 |
| Adaptive, sequential | 22.80 | 47.10 | 52.04 | 64.34 |
| Adaptive, concurrent | 35.68 | 37.01 | 99.56 | 121.33 |

Elapsed seconds until both jobs finished, by seed pair.

| Seeds | Fixed, sequential | Fixed, concurrent | Adaptive, sequential | Adaptive, concurrent |
|---|---:|---:|---:|---:|
| 0, 1 | 41.08 | 33.30 | 46.36 | 36.99 |
| 2, 3 | 44.15 | 38.14 | 51.59 | 40.83 |
| 4, 5 | 38.67 | 39.12 | 43.36 | 33.20 |

**Running the adaptive jobs together saved 10.09 seconds per pair on average.** Each job took 56.5% longer, but their training overlapped. The wait for both results fell by 21.4% across the three pairs, with savings from 20.2% to 23.4%. Every seed produced identical validation and test scores under the two execution policies.

Concurrency also worked for fixed width. The average wait fell by 10.8%, though the last pair took 1.2% longer. Comparing concurrent runs directly gives nearly the same finish time for the two methods (36.85 vs. 37.01 seconds).

The two adaptive workers used 19.9% less memory together than the two fixed-width workers early on. That gap shrank to 2.3% at the sampled peak. Compared with running the adaptive jobs one at a time, running both together raised peak PSS by 88.6%. If you plan to run both to completion, budget for both models at full width. This test gives no evidence that widening was necessary for concurrency.

## How to reproduce the measurements

Read the saved logs with Python 3.12 from the repository root. The first command needs only the standard library. It checks each validation trajectory against the earlier [replay](results/replay/), verifies that the paired jobs overlapped only in concurrent runs and prints the group means and time savings for each pair.

```sh
python summarize_benchmark.py
python -m unittest -v
```

For new measurements, follow the [training setup](README.md) through `python lm_check.py`. Use Linux with a readable `/proc/<pid>/smaps_rollup` and cgroup v2 CPU quota file. Run on an otherwise idle machine.

```sh
python benchmark.py
python summarize_benchmark.py runs/benchmark
```

The driver launches 24 training processes in 12 batches. Each batch finishes before the next starts. For a repeat, choose a fresh directory with `python benchmark.py --out runs/repeat` and pass that path to the summary command. The driver refuses to overwrite a directory.

### What the records mean

Each seed pair, (0, 1), (2, 3) and (4, 5), ran under all four conditions. We varied the order between pairs. Every worker used one BLAS thread, its own copy of the data and the same matrix budget of 352.65 GFLOP. Fixed width finished 16 intervals, adaptive widening 23. The first six intervals covered 669,248 training characters in both cases.

| Record | How to read it |
|---|---|
| [Environment](results/benchmark/environment.json) | CPU, quota, NumPy, BLAS and sampling interval. The quota allows two CPUs’ worth of work. It does not reserve two physical cores. |
| [Pairs](results/benchmark/pairs.csv) | One row per pair and condition. Pair 0 uses seeds 0 and 1. `elapsed_s` runs from launching the first worker until both exit, including startup, final testing, output and polling. |
| [Example worker](results/benchmark/adaptive-parallel-0.csv) | One row per validation check. `seconds` measures training and validation through that check, including growth. It excludes process startup and the final test. `stamp` is the time since the first launch in the pair. |
| `peak_rss_kib` | Linux high-water mark for one process through each check, including startup. We average the peaks at check 6, the first check meeting each target and the last check. RSS counts every resident page mapped into the process, including shared pages. |
| `early_pss_kib`, `peak_pss_kib` | Largest sampled sum of worker PSS through check 6 and through the last check. PSS divides shared pages among processes that map them. The monitor reads about every 50 ms and excludes itself. It can miss short spikes. |

For sequential batches, the PSS peak is the higher reading across the two non-overlapping runs. For concurrent batches, we sum the two readings at each sample while both workers are training, then take the maximum. For these jobs, we stop sampling at the first worker’s sixth check for the early peak and at the first worker’s last check for the overall peak. We divide KiB by 1,024 to obtain MiB. The tables give means of six process measurements or three pair measurements. Percentage changes use ratios of means.

The timings reflect one run per condition and seed on a shared CPU host. These six seeds use a single data split. The experiment did not enforce a smaller memory limit, determine the maximum safe number of workers, split a single model across devices, or measure GPU memory.
