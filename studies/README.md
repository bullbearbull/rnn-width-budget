# Does the RNN need to grow?

**English** · [한국어](README.ko.md) · [Interactive article](https://bullbearbull.github.io/en/posts/rnn-resolution-trials/) · [Original next-character experiment](../README.md)

Read the `h` in `hello` and predict `o` before seeing `ell`. These five studies ask how much memory and time a character RNN needs for that four-position prediction. Width is the number of values it carries from one character to the next. BPC is the average number of bits it costs to predict a character. Lower is better.

**The cheapest model to train longer was also the most accurate of the three we tested at 1,440 updates.** A 32-unit RNN took 2.311 seconds and scored 4.54637 test BPC. Trying a wider model whenever progress stalled took 8.144 seconds and scored 4.56473. The trial policy spent 52.0% of its time on discarded candidates and decision overhead. At 720 updates, fixed width 128 had the lowest mean BPC. Training duration changed the ranking.

## Five questions in order

| Study | What changed | What we learned |
|---|---|---|
| [1. Moving window](window-pilot/) | Train one of ten blocks at a time and freeze the others. | At 200 updates peak process memory fell from 37.86 to 32.80 MiB. Test BPC rose from 4.6023 to 4.8401. |
| [2. Increasing layer widths](graded-rnn/) | Build 128, 256 and 512 units into successive layers. | A window with separate recurrent weights used 10.2% less peak memory than a single wide layer at similar matrix cost. It read 2.4 times as much text. |
| [3. Weight sharing](tied-rnn/) | Give 256, then 16, then 4, then 1 recurrent weights a common value. | Computing each group once saved 65.7% of matrix work compared with evaluating all copies. Peak memory climbed back to 36.45 MiB when all weights became independent. |
| [4. Selective splitting](adaptive-rnn/) | Use differences in gradients to choose pairs to split. | The largest differences beat random selection on three of eight seeds. Simply keeping width 256 and its Adam history had the lowest mean BPC. |
| [5. Paired trials](width-trial/) | Train both widths on the same next 60 batches and keep one. | At 1,440 updates, fixed width 32 beat the trial policy on seven seeds and tied on one. Even a rejected candidate could raise peak memory. |

Each directory contains code, recorded runs and instructions. Download a `results.html` file from studies 3–5 and open it locally to explore the runs offline. Study 2 also includes three example checkpoints.

## Check the results

From the repository root on Linux with Python 3.12, the first command needs only the standard library. It summarizes saved logs, compares eight runs across studies, checks 16 decisions against a separate validation slice and rebuilds the three HTML files in temporary folders.

```sh
python studies/verify.py
```

For numerical checks, prepare the original text once. These tests cover gradients, prediction continuity at splits, frozen weights, rollback of optimizer and random state, and the saved checkpoints. Use the individual study instructions for full retraining.

```sh
python -m pip install -r requirements.txt
python prepare.py
python studies/verify.py --numerical
```

## Reading the comparisons

All studies use the same contiguous 80/10/10 Tiny Shakespeare split. We reused the test split as the work evolved. Studies 1–3 use three seeds and studies 4–5 use eight. The longer trial repeats the first 720 updates. We added fixed width 32 after seeing how often the policy stayed small. Treat the results as exploratory.

Compare methods **within each study**. The first four report training time. Study 5 counts validation, discarded training and decision overhead too. GFLOP counts matrix operations. Peak RSS measures the whole Linux process, including Python, data and temporary arrays. A smaller trainable fraction can reduce gradients and optimizer state while leaving inputs, frozen weights and some activations in memory.

A future test would vary attention and feed-forward widths separately in a 10–50 million parameter Transformer on a larger corpus. It would compare GPU peak memory, time to the same validation score and throughput for concurrent jobs against small fixed models. These CPU runs leave those questions open.
