# Can a fixed RNN learn from coarse to fine?

**English** · [한국어](README.ko.md)

We built three recurrent layers of increasing width, kept every tensor in place and trained roughly 10% of the parameters at a time. **The best 200-step window kept the layers connected but gave each its own recurrent weights.** It used 58.6% fewer matrix operations and 10.1% less peak process memory than a single 512-unit RNN. Predictions were worse by 0.0932 bits per character.

## Predicting a character four positions ahead

After reading the `h` in `hello`, the model has to predict `o` without seeing `ell`. These are means over three seeds. The first nine rows use the same 102,400 training targets. The last two spend nearly the same matrix multiplication budget as the first row. [Main comparisons](runs/) · [Initialization controls](extra/) · [Shared follow-up](budget/) · [Independent follow-up](independent/)

| Model | Updates | GFLOP | Train (s) | Peak RSS (MiB) | Test BPC ↓ |
|---|---:|---:|---:|---:|---:|
| Fixed 512 (`wide`) | 200 | 176.48 | 7.58 | 36.73 | 4.6231 |
| Dynamic growth (`grow`) | 200 | 89.82 | 4.19 | 36.94 | 4.6702 |
| Dense stack (`dense`) | 200 | 240.57 | 11.16 | 41.39 | 4.6440 |
| Independent factors (`factor`) | 200 | 199.12 | 9.22 | 38.23 | 4.6217 |
| Shared weights (`shared`) | 200 | 269.82 | 12.65 | 38.20 | 4.6397 |
| 10% · final loss (`window`) | 200 | 142.03 | 6.66 | 33.36 | 4.8276 |
| 10% · active level (`prefix`) | 200 | 96.15 | 4.51 | 32.91 | 4.8590 |
| 10% · zero heads (`zero`) | 200 | 96.15 | 4.70 | 32.89 | 4.7934 |
| 10% · zero heads, independent (`zero_independent`) | 200 | 72.99 | 3.23 | 33.01 | 4.7163 |
| 10% · zero heads (`zero`) | 360 | 173.08 | 8.09 | 32.97 | 4.6923 |
| 10% · zero heads, independent (`zero_independent`) | 480 | 175.18 | 7.28 | 32.97 | 4.6153 |

**Spending the saved operations on more updates changed the result.** At 480 updates the independent model saw 245,760 targets. Peak RSS was 10.2% lower than wide. Test BPC improved by 0.0024, 0.0198 and 0.0013 across seeds. Mean training time fell from 7.58 to 7.28 seconds. This run used 2.4× the training data, and seed 1 accounted for most of the gain. Three short runs give limited evidence for a speed or quality advantage. The 360-update shared model finished at 4.6923 BPC on a similar matrix budget.

With parameter count held constant, reusing the coarse recurrent weights increased training from 199.12 to 269.82 GFLOP. Each finer layer must apply the smaller operator again to its own state. Mean test BPC also rose from 4.6217 to 4.6397. The independent factor model finished just 0.0014 BPC ahead of the single-layer baseline on average, and the baseline won on two of three seeds.

At 200 updates, prefix training scored 4.8590 BPC, worse than the 4.8309 from smoothed character counts alone. Initializing the upper classifiers to zero brought this down to 4.7934. Removing recurrent weight sharing reduced it further to 4.7163. Both changes helped on all three seeds.

### Three costs for the same trained model

We ran the independent 480-update model on the same test set, stopping after one, two or three levels. The last column counts forward matrix operations over that entire set. The caller chooses where to stop.

| Last level used | Test BPC ↓ | Test set forward GFLOP |
|---|---:|---:|
| 128 | 4.8813 | 5.39 |
| 256 | 4.6926 | 23.03 |
| 512 | 4.6153 | 58.31 |

## What is fixed?

Here, resolution means hidden width. The model reads the same text at every level. A 128-unit RNN passes its state to a 256-unit RNN, which passes its state to a 512-unit RNN. Each also reads the current character. The widths, tensors and connections exist before training. Only the single-layer growth control replaces parameters.

The wider levels reuse a smaller **recurrent operator**, then learn a correction. For a row vector, split the channels in half, average corresponding entries, apply the smaller operator and duplicate its output.

```text
W₁ = R₁₂₈
W₂ = U(W₁) + A₂ B₂
W₃ = U(W₂) + A₃ B₃

x U(W) = duplicate(average_halves(x) W)
hᵢ(t)  = tanh(embeddingᵢ[token] + biasᵢ + hᵢ(t−1) Wᵢ
              + 0.5 duplicate(hᵢ₋₁(t)))       # omit last term for level 1
```

Each correction has rank at most 126. The implementation evaluates `(x A) B` directly. It never constructs a dense 512 × 512 recurrent matrix for the shared model. Each level adds its own scores for 65 characters, and a single softmax turns their sum into probabilities. The three exits use the first one, two or three sets of scores.

The rank was chosen to distribute 327,491 trainable values across ten windows. One window covers the entire first level. Three split the second, and six split the third. Within a level we partition embedding columns, hidden biases and classifier rows by channel, and split the correction into groups of matching columns of A and rows of B. Each output bias belongs to its level’s first window. Windows contain 32,639–33,217 values (9.97–10.14% rounded). All weights stay in memory. Adam keeps two FP32 values per active parameter, about 0.25 MiB per window versus 2.50 MiB for the full stack. The process also needs memory for activations, data, libraries and temporary arrays.

Each window gets 20 updates in a 200-step run. Windows never overlap or repeat. Freezing keeps stored parameters unchanged. Updating a shared coarse matrix still changes the effective transformation at finer levels. Once training moves on, later levels cannot change the earlier exits.

## How to compare the runs

- **wide / grow** use a single dense recurrent layer. The first stays at 512. The second begins at 128 and doubles when the latest validation BPC is at least 95% of the value two checks earlier. Growth duplicates units, perturbs outgoing weights in opposite directions and resets Adam and the validation history. The schedule follows the [original experiment](https://github.com/bullbearbull/rnn-width-budget) with this pilot’s batch size, learning rate and checks.
- **dense / factor / shared** jointly train three increasing widths. Dense uses independent unrestricted matrices. Factor uses only A B above level one. Shared adds U(W) to the same initialized factors, with no extra parameters. This pair isolates the cost of reuse under these initializations. It also changes the scale of the initial operator.
- **window / prefix** start from the same weights as shared. Window always predicts at full depth and backpropagates through the frozen suffix. Prefix stops at the active level and uses only scores available there. It still evaluates the entire active layer, including any frozen channels.
- **zero / zero_independent** repeat prefix training with both upper classifiers initialized to zero. This lets the next level start with the earlier prediction. The second variant removes U(W) but keeps the interlayer connections. We added these runs after inspecting the first seed. To approach the wide model’s matrix multiplication budget, we ran zero for 360 updates and zero_independent for 480. These runs see 1.8× and 2.4× as many targets as wide.

## Measurement and reproduction

Tiny Shakespeare is split in order 80/10/10, trimmed to the parent dataset’s 128-character blocks, then regrouped into sequences of 32. The target for position t is t + 4 within the same split. The RNN cannot look at the three intervening characters. Each sequence starts at zero. For seeds 0, 1 and 2 the same shuffled blocks are used without replacement across methods. Runs use FP32, batches of 16, Adam at 0.002 and componentwise gradient clipping to [−1, 1]. Validation uses the first 4,096 targets at full available depth every tenth of a run. Final test scores cover 111,456 targets. BPC is mean negative log₂ probability of the true character. Lower is better.

Each run uses a separate Linux process with one BLAS thread. Time covers training including optimizer setup and any growth, excluding initialization and scoring. GFLOP counts matrix products only, using 2mkn for (m × k)(k × n). Pooling, lookups, nonlinearities, memory traffic and Adam are excluded. Peak RSS is the cumulative process high-water mark taken after the last training step, including startup and earlier validation. CPU times vary on a shared host. No GPU or parallel throughput was measured. These short runs reuse a familiar test split and are exploratory.

From the extracted directory, inspect all recorded runs with `python summarize.py` using only the standard library. The commands below use Python 3.12 on Linux. Prediction needs NumPy and the bundled seed-0 checkpoint. The data preparation script downloads the source text. It checks the source hash before creating the archive.

```sh
python -m pip install -r requirements.txt
python checks.py
python predict.py "To be, or not to be"
python predict.py --weights independent/independent.npz "To be, or not to be"
python prepare.py
python frequency.py
python verify_example.py budget
python verify_example.py independent
python study.py --out repeat
python study.py --out repeat-extra --modes zero zero_independent
python study.py --out repeat-budget --steps 360 --modes zero
python study.py --out repeat-independent --steps 480 --modes zero_independent
python summarize.py repeat repeat-extra repeat-budget repeat-independent
```

Use new output folders for reruns. `checks.py` tests the explicit matrix reference, derivatives, frozen values and Adam allocation. `verify_example.py` reloads a checkpoint and checks all three test scores. [MIT license for the code](LICENSE).
