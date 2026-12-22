# Logits, Softmax & SHAP in Logit Space - A Plain-Language Learning Guide

**With real numbers from this project's deployed ECG model** 
Companion material to `docs\DEEP_LEARNING_SOLUTION.md` and the deployed Streamlit app in `deploy\`.

---

## 0. The one-sentence answer

A **logit** is the model's raw score for a class before probabilities are calculated; **softmax** turns those raw scores into percentages. 
A **SHAP value in logit space** tells you how many of those raw-score points one input feature (here, one ECG time sample) added to or subtracted from a class's score.

---

## 1. Start with the real example

Take **sample row 5** from the bundled demo file (`deploy\sample_beats.csv`). Its true class is **Fusion (class 3)**.

When the first model (`full_os10`) sees this 187-sample ECG beat, it outputs **four raw scores - one per class**:

| Class | Raw score (logit) |
|---|---:|
| 0 Normal | **-2.834** |
| 1 SVEB | **-5.467** |
| 2 VEB | **+0.790** |
| 3 Fusion | **+3.704** |

Notice:
- They are **not percentages** - they can be negative, larger than 1, anything.
- The biggest number is Fusion (`+3.704`), so that is the class the model currently favours.
- A negative logit just means "this class is losing against the others right now".

> **Analogy:** imagine four candidates in an election, but instead of votes they have "scores". Fusion has 3.70 points, VEB has 0.79, Normal has -2.83, SVEB has -5.47. You need a rule to convert scores into vote shares. That rule is softmax.

---

## 2. Softmax: turning raw scores into percentages

The formula for class `c` is:

```text
p_c = exp(z_c) / sum_(k=0..3) exp(z_k)
```

**Every symbol explained:**

| Symbol | How to read it | Meaning | In row 5 (Fusion) |
|---|---|---|---|
| `p_c` | "p sub c" | Final probability of class `c`, between 0 and 1 | `p_3 = 0.9471` (94.71%) |
| `z_c` | "z sub c" | Raw logit (score) of class `c`, any real number | `z_3 = +3.704` |
| `e` | Euler's number | `~ 2.71828`; `e^z` turns any real score into a positive number | `e^(3.704) = 40.6094` |
| `k` | dummy index | Counts through all classes: `k = 0, 1, 2, 3` | - |
| `z_k` | "z sub k" | Logit of the k-th class while building the denominator | 4 terms: `e^(-2.834)+e^(-5.467)+e^(0.790)+e^(3.704)` |
| `sum_(k=0..3) e^(z_k)` | "sum over k" | Total of all exponentials; normalizes the shares into percentages that sum to 1 | Total = 42.876 |

**Plain-language translation:** "For the class I care about, take its raw score `z_c`, exponentiate it, and divide by the sum of exponentiated scores of all four classes." Because we divide by the total, all four probabilities add to 100%.

**Step by step for our row 5:**

| Class | Logit `z` | `e^z` | Divide by total 42.876 | Probability |
|---|---:|---:|---:|---:|
| 0 Normal | -2.834 | 0.0588 | 0.0588 / 42.876 | **0.14%** |
| 1 SVEB | -5.467 | 0.0042 | 0.0042 / 42.876 | **0.01%** |
| 2 VEB | +0.790 | 2.2034 | 2.2034 / 42.876 | **5.14%** |
| 3 Fusion | +3.704 | 40.6094 | 40.6094 / 42.876 | **94.71%** |

So the raw score `+3.704` became a final probability of **94.71%** for Fusion. The second model (`full_os15`) gave nearly the same scores (`-1.69, -8.33, +0.86, +3.73`); the deployed ensemble averages the two models' probabilities and predicts **94.47% Fusion**.

![Logits -> softmax -> SHAP example](figures/logits_shap_lesson.png)

---

## 2b. Does the logit "start from zero"? Watching one beat through training

Not exactly zero - at **epoch 0 (before any training)** the network weights are random, so the four logits come out as small random numbers close to zero, and softmax gives roughly **25% per class**. Then each epoch updates the weights, the logits separate, and the probabilities change shape.

To show this with real numbers, the exact `full_os15` recipe was retrained from scratch (seed 42, fourth-root class weights, oversampling 0.15, max 25 epochs, early stopping) while recording the logits/probabilities of the bundled demo beats at epoch 0 and after every epoch. The retrain reproduced the original validation result exactly: **best epoch 17, val macro-F1 0.9153, val accuracy 98.73%**, early-stopped after epoch 24.

![Logits and probabilities of one ECG beat evolving over training epochs](figures/sample_logit_evolution.png)

**Demo beat row 5 (true class = Fusion), actual recorded snapshots:**

| Epoch | Logits C0 / C1 / C2 / C3 | Probabilities C0 / C1 / C2 / C3 | Predicted |
|---:|---|---|---|
| **0** (random init, no training) | -0.008 / -0.056 / -0.154 / **+0.094** | 25.48% / 24.29% / 22.02% / **28.21%** | Fusion (by chance, near-uniform) |
| **1** (one pass over training data) | -0.892 / -2.690 / -0.341 / **+3.104** | 1.75% / 0.29% / 3.03% / **94.93%** | Fusion |
| 2 | -1.821 / -3.738 / +0.475 / +3.650 | 0.40% / 0.06% / 3.99% / 95.55% | Fusion |
| 5 | -1.632 / -4.239 / -0.058 / +3.507 | 0.57% / 0.04% / 2.74% / 96.65% | Fusion |
| 10 | -1.401 / -6.618 / +0.659 / +3.962 | 0.45% / 0.00% / 3.53% / 96.02% | Fusion |
| 15 | -1.717 / -7.405 / +0.778 / +3.795 | 0.38% / 0.00% / 4.65% / 94.97% | Fusion |
| 20 | -2.091 / -6.360 / +1.292 / +2.474 | 0.79% / 0.01% / 23.27% / 75.92% | Fusion |
| 24 (final) | -1.648 / -7.642 / +0.687 / +3.140 | 0.76% / 0.00% / 7.86% / 91.38% | Fusion |

How to read this:
1. **Epoch 0 is not "all zeros"** - it is random initialization. The logits are near zero (`-0.154` to `+0.094`) and the probabilities are almost uniform (`~22-28%`). Because one random logit happened to be slightly larger, the untrained network even "predicts" Fusion by chance - but that carries no information.
2. **After just one epoch** the logits jump to `+3.10` for Fusion and `-2.69` for SVEB; softmax turns that into 94.9% Fusion. On this benchmark, many beats are easy enough that the model learns a lot on the first pass through the data.
3. **Later epochs mostly refine the margins.** The prediction stays Fusion, but the gap between Fusion and the runner-up changes (e.g., at epoch 20 fusion drops to 75.9% while VEB rises to 23.3%, before recovering). The fluctuations are why early stopping selects the best-validation epoch (epoch 17) rather than blindly the last epoch.
4. The numbers above are for **one beat**. The whole-model validation macro-F1 climbs from ~0.83 after epoch 1 to ~0.91 later, as shown in panel (d) of the figure.

Raw data from this run:
- `solution_outputs\sample_evolution\row5_evolution.csv` - every epoch: logits/probs for all 4 classes for row 5
- `solution_outputs\sample_evolution\row5_snapshots.csv` - the table above
- `solution_outputs\sample_evolution\sample_evolution_all_rows.csv` - all 34 bundled demo beats x every epoch
- `solution_outputs\sample_evolution\training_history.csv` - train loss, val loss, val acc, val macro-F1, LR per epoch

---

## 2c. Is the logit change dictated by the learning rate?

**Only indirectly.** The learning rate sets the **step size for parameter (= weight) updates** (a multiplier), not a fixed amount by which logits move.

### Step 1 - the simplest version: gradient descent

Before looking at AdamW, start with plain gradient descent:

```text
theta_(t+1) = theta_t - eta * grad_theta L(theta_t)
```

| Symbol | How to say it | Meaning | In this project |
|---|---|---|---|
| `theta_t` | "theta sub t" | The whole vector of **learnable parameters** (weights + biases + BatchNorm scales/shifts) at optimizer step `t` | **42,388 numbers** for one `SmallCNN` |
| `t` | "step t" | Counts **optimizer updates** (mini-batches), **not** epochs | ~ 285 updates per epoch (73k samples / batch 256) |
| `theta_(t+1)` | "theta sub t plus one" | Parameters after this update | - |
| `L(theta_t)` | "loss L at theta-t" | One number measuring how wrong the model is on the current mini-batch; the training loss is **weighted cross-entropy** | lower is better |
| `grad_theta L` | "grad of L with respect to theta" | A vector with same shape as `theta` (42,388 numbers). The `i`-th entry `dL/dtheta_i` says: if I nudge parameter `theta_i` up slightly, how does `L` change? | computed by backpropagation |
| `eta` | "eta" (learning rate) | Positive scalar (e.g., 0.001) controlling how far we step along the gradient | `1e-3` (then halved on plateau) |
| minus sign (`-`) | - | We move **opposite** the gradient direction, because the gradient points uphill (toward higher loss); we want lower loss | - |

**Tiny numeric example (one parameter):**
old weight `w = 0.500`, gradient `dL/dw = +0.200`, learning rate `eta = 0.010`:
`w_(new) = 0.500 - (0.010 x 0.200) = 0.500 - 0.002 = 0.498`.
That happens simultaneously to all 42,388 parameters once per batch.

### Step 2 - the optimizer actually used here: AdamW

This project uses **AdamW** with weight decay, so one optimizer step is approximately:

```text
theta_(t+1) = theta_t(1 - eta*lambda) - eta * m_hat_t / (sqrt(v_hat_t) + epsilon)
```

| Symbol | How to say it | Meaning |
|---|---|---|
| `theta_t, eta, t` | as above | parameters, learning rate, optimizer step |
| `lambda` | "lambda" | **weight decay** coefficient (here `1e-4`): a small pull of every weight toward zero |
| `m_t` | "m sub t" | Exponentially smoothed average of recent gradients for each parameter (like momentum: remembers the usual direction) |
| `m_hat_t` | "m-hat sub t" | Bias-corrected version of `m_t` (corrected for the fact that early averages start near zero) |
| `v_t` | "v sub t" | Exponentially smoothed average of recent **squared** gradients for each parameter (measures how noisy/large the gradient has been) |
| `v_hat_t` | "v-hat sub t" | Bias-corrected version of `v_t` |
| `sqrt(v_hat_t)` | "square root of v-hat" | Divides the gradient update per parameter: parameters with large/volatile gradients get a smaller effective step |
| `epsilon` | "epsilon" | Tiny constant (typically `10^(-8)`) to avoid dividing by zero |
| `m_hat_t / (sqrt(v_hat_t) + epsilon)` | - | Adam's **normalized** gradient direction: roughly a number around -1..+1 per parameter, independent of gradient scale |
| `1-eta*lambda` | - | Weight-decay shrinkage applied once per step |

**Plain-language translation of the AdamW formula:** "First shrink every weight slightly by the weight-decay term (scaled by learning rate); then move every weight in the momentum direction, scaled so that noisy/large-gradient parameters don't explode, and multiply that move by the learning rate."

**Key point for logits:** `theta` changes; the logits are **not** updated by this formula. They are recomputed afterward by a forward pass:
```text
z(x; theta) = ftheta(x)
```
So a weight change causes a logit change through the entire network. The logit change also depends on:
- how large/consistent the **gradient** is for the current batch,
- **AdamW's normalization** (it rescales updates per parameter, so halving `eta` does not necessarily halve the output change),
- which shuffled **batches** were seen that epoch,
- **dropout / BatchNorm** and nonlinear interactions across all layers,
- how sensitive the logits are to those particular weights.

### Measured in our actual retraining run

The LR schedule was: `1e-3` (epochs 1-6) -> `5e-4` (7-14) -> `2.5e-4` (15-19) -> `1.25e-4` (20-22) -> `6.25e-5` (23-24), triggered when validation macro-F1 plateaued.

Average change in the four logits of demo beat row 5 per epoch, grouped by LR:

| LR used that epoch | Epochs | Mean absolute logit change per epoch |
|---:|---:|---:|
| 1e-3 | 1-6 | 0.872 |
| 5e-4 | 7-14 | 0.703 |
| 2.5e-4 | 15-19 | 0.714 |
| 1.25e-4 | 20-22 | 0.456 |
| 6.25e-5 | 23-24 | 0.727 (only 2 epochs; noisy) |

The epoch-to-epoch correlation between LR and mean |logit change| was only **0.29** (weak). Examples:
- Epoch 0->1 (LR `1e-3`): Fusion logit went `+0.094 -> +3.104` (a **+3.01** jump, huge because the network is learning fast from near-zero).
- Epoch 19->20 (LR `2.5e-4 -> 1.25e-4`): Fusion logit `+2.449 -> +2.474` (only **+0.025**).
- Epoch 22->23 (LR `1.25e-4 -> 6.25e-5`): Fusion logit `+3.413 -> +2.146` (**-1.27**) - it moved a lot even though LR was halved, because the shuffle/gradients differed and AdamW rescales updates.

So:
- **LR influences** how fast weights can change and how noisy training is; if LR is too high the model can diverge/oscillate, if too low learning is slow.
- **LR does not directly dictate** a specific logit change for one sample; the data gradient, AdamW normalization, batch order and nonlinear propagation do.
- The LR schedule (ReduceLROnPlateau) helped stabilize validation performance and fine-tune at smaller steps - but individual sample logits can still fluctuate at small LR (as seen in the table above).
- **SHAP values are computed after training** from the learned weights; they describe the current model's reasoning. The learning rate indirectly shaped those weights but is not an input to SHAP.

---

## 3. Why does the logit gap matter more than the raw number?

Softmax only cares about **differences** between logits. Add +10 to every logit and the probabilities do not change at all.

For our example, the gap between the winning class (Fusion, `+3.704`) and the runner-up (VEB, `+0.790`) is:

```text
3.704 - 0.790 = 2.914
```

The ratio of their probabilities is:

```text
p_Fusion / p_VEB = e^2.914 = 18.43
```

Indeed: `94.71 / 5.14 = 18.43`. 
**Plain language: being 2.914 logit points ahead means being 18.4x more likely than the next class.** That is why logits are also called *log-odds*: a difference of logits is the log of the odds ratio.

---

## 4. Why are logits useful, and why is SHAP reported in logits?

Softmax is curved (nonlinear). A "+1 logit" change does **not** mean a fixed "+X% probability". It depends on where you start:

| Starting probability of the class | After adding **+1 logit** (keeping other classes fixed) | What happened |
|---:|---:|---|
| 10.0% | 23.2% | odds x2.718 |
| 50.0% | 73.1% | odds x2.718 |
| 90.0% | 96.1% | odds x2.718 |
| 94.51% | 97.91% | odds x2.718 |

Every +1 logit multiplies the **odds** by `e ~ 2.718`, but the probability jump looks different depending on the starting point.

Logits are easier to explain because they are **additive**:
- A feature's SHAP value is a number of logit points.
- Contributions add up cleanly to the class's raw score (relative to a baseline).
- In contrast, percentages do not simply add: +10% and +10% could already exceed 100%, and the same point change has different meanings at different confidence levels.
- The original XGBoost project's SHAP values were also in logit/margin space, so this is standard practice for classifiers.

---

## 5. What SHAP adds: splitting credit among the 187 ECG samples

The CNN sees 187 time samples. Each sample (the value at time index `t0, t1, ..., t186`) contributes something to each class's raw score. SHAP is a fair-credit method: it assigns to every time index a **signed number of logit points** for every class.

We use `shap.GradientExplainer` on the **logits** (not on softmax probabilities), with:
- **80 background training beats** (class-balanced) that define the "average / neutral" baseline;
- `nsamples=25` (Monte-Carlo estimate of expected gradients);
- average of the SHAP maps from the two ensemble member CNNs.

### Actual SHAP numbers for row 5, Fusion class (top 5 time indices)

| ECG sample index | SHAP value (logit points) | Plain meaning |
|---|---:|---|
| **t66** | **+4.087** | This time point pushes the Fusion logit **up by 4.09** |
| **t67** | **-3.713** | This time point pushes the Fusion logit **down by 3.71** |
| **t18** | **-2.887** | Pushes Fusion **down by 2.89** |
| **t1** | **+2.256** | Pushes Fusion **up by 2.26** |
| **t16** | **-2.217** | Pushes Fusion **down by 2.22** |

How to read the signs:
- **Positive SHAP** = this sample supports the class (raises its logit -> eventually raises its probability).
- **Negative SHAP** = this sample argues against the class (lowers its logit).

### The base value (where the sum starts)

The SHAP values add from a baseline score (the model's average output over the 80 background beats) to the actual score:

```text
base logit + sum_(i=0..186) SHAP_i = actual logit
```

| Symbol | Meaning |
|---|---|
| **base logit** | Average model logit for that class over the 80 background training beats (the neutral starting point) |
| `i` | ECG sample index, from 0 to 186 (187 samples per beat) |
| `sum_(i=0..186)` | Sum over all 187 sample contributions |
| `SHAP_i` | Signed SHAP value of sample index `i` for that class (in logit points) |
| **actual logit** | The model's logit for this specific beat and class |

For our example Fusion class:
- Sum of all 187 SHAP values for Fusion ~ **+15.54**
- Actual average logit for Fusion ~ **+3.72**
- Therefore base value ~ `3.72 - 15.54 = -11.82`

So the model started at about `-11.82` for Fusion for an "average" background beat, and this particular beat's 187 time samples contributed +15.54 logit points in total, reaching `+3.72` and making Fusion the top class. A single point like t66 added +4.09 of that push.

*(Values are estimates from expected gradients, so rounding and approximation apply; the sum/base numbers are approximate.)*

---

## 6. Converting a SHAP effect into probability - concrete example

Suppose for our row 5 the average logits are approximately:

`Normal = -2.26, SVEB = -6.90, VEB = +0.83, Fusion = +3.72` -> Fusion probability ~ **94.5%**.

Now suppose the single top contributor `t66` changed from normal to its actual value, giving Fusion **+4.09 logit points**. Keeping the other classes fixed:

`Fusion logit: 3.72 + 4.09 ~ 7.81` -> softmax probabilities become approximately:

| Class | Before | After t66's +4.09 |
|---|---:|---:|
| Normal | 0.24% | ~0.00% |
| SVEB | 0.00% | ~0.00% |
| VEB | 5.25% | ~0.09% |
| Fusion | 94.51% | **~99.90%** |

So **+4.09 logit points** moved Fusion from ~94.5% to ~99.9% in this example. The same +4.09 would do something different if the class were losing (e.g., at 10% probability), which is exactly why we explain logits first and translate to probabilities carefully.

---

## 7. What about "the ensemble predicts by averaging probabilities" - is that a contradiction?

Slight nuance worth knowing:
1. **Final classification** in the deployed app uses the **average of the two models' softmax probabilities**:
   ```text
p_ensemble,c = 1/2 * (p_full_os10,c + p_full_os15,c)
y_hat = argmax_(c in {0,1,2,3}) p_ensemble,c
```
  - `p_(full_os10,c)`: probability output for class `c` by model `full_os10`;
  - `p_(full_os15,c)`: probability output for class `c` by model `full_os15`;
  - `1/2`: equal-weight average of the two models;
  - `argmax_c`: pick the class `c` whose ensemble probability is largest; that is the predicted class `y_hat`.

2. **SHAP values** are computed on each model's **logits** and then averaged across the two models:
   ```text
SHAP_app_ensemble(i, c) ~ 1/2 * (SHAP_full_os10(i, c) + SHAP_full_os15(i, c))
```
  - `SHAP(i,c)`: attribution of ECG sample index `i` to output class `c`, in logit points;
  - each model's SHAP values come from `GradientExplainer` on its logits; the two are averaged with equal weights `1/2`.

So SHAP answers: **"how does each ECG time point affect the raw class scores of the CNNs?"** 
It is not an exact additive decomposition of the final probability-averaged number. Think of it as a faithful explanation of the underlying models' evidence, not a percentage-point accounting of the final probability.

---

## 8. How to read the SHAP outputs in the Streamlit app

In the app's **SHAP explanation (per beat)** section:

- **Per-beat summary table** (for files <=100 beats):
 - `top_shap_index` - time sample with the largest absolute SHAP value for the predicted class (e.g., `t66`).
 - `top_shap_value` - signed value (`+4.087` pushes predicted class up; `-3.7` pushes it down).
 - `top_shap_direction` - "toward predicted" or "against predicted".
 - `early_0_45_share`, `middle_46_120_share`, `late_121_186_share` - how much of the absolute attribution came from the early / middle / late part of the 187-sample window.
- **Download `.npz`** - `shap_values[n, 187, 4]`: for every beat `n`, every time index, every class's logit-space SHAP value.
- **Selected beat barchart** - SHAP value for the predicted class across all 187 samples; bars above 0 support the predicted class, below 0 oppose it.
- **Top-10 table and all-class table** - the same beat's values for all four classes, with CSV download.

Typical patterns observed in the full SHAP analysis (`docs\DEEP_LEARNING_SOLUTION.md` section 8 and `docs\INTERPRETABILITY.md`):
- All classes strongly use early samples **t0-t20** (the R-peak / QRS region).
- **Fusion** additionally has a mid-beat attribution cluster around **t86-t90**, matching its blended morphology.
- The late zero-padded tail contributes little.

---

## 9. Mini glossary

| Term | Plain meaning |
|---|---|
| **Logit** | Raw score for one class before softmax; any real number; differences are log-odds |
| **Softmax** | Function that turns a vector of logits into probabilities summing to 1 |
| **Odds** | p / (1 - p); +1 logit multiplies odds by ~2.718 |
| **SHAP value** | Fair-credit attribution: how much one input feature (here, one ECG time sample) pushed a class's score up/down, measured in logit points |
| **Base value** | The model's average score over background beats (the starting point of the SHAP sum) |
| **Background** | Set of reference beats (here 80 training beats) used to estimate the baseline expected model output |
| **GradientExplainer** | A SHAP algorithm for differentiable models (like CNNs) using expected gradients; approximate but fast |
| **Logit space** | Attributions expressed in raw-score units rather than probability percentage points |
| **Positive / Negative SHAP** | Supports / opposes the class output |

---

## 10. Quick check (quiz)

1. A model outputs logits `Normal = 0, SVEB = 0, VEB = 0, Fusion = 0`. What are the four probabilities?
2. Logits for two classes are `+2.0` and `+1.0` (others very negative). About how many times more likely is the first class?
3. A beat has a SHAP value of **-1.5** at index `t90` for the predicted class. What does that mean in plain language?
4. Why is a "+1 logit" change not a fixed "+X% probability" change?
5. In our row 5 example, the Fusion SHAP values sum to about `+15.54` and the actual Fusion logit is `+3.72`. What is the approximate base value?

<details>
<summary><b>Answers</b></summary>

1. All equal -> each probability = **25%**.
2. Gap = 1 logit -> odds ratio `e^1 ~ 2.718` -> the first class is about **2.7x** more likely than the second.
3. At ECG time index 90, this sample lowered the predicted class's raw logit by **1.5 logit points** (it argued against the prediction).
4. Because softmax is nonlinear: +1 logit multiplies **odds** by 2.718, which corresponds to different absolute probability changes at different starting points (e.g., 50%->73.1% but 90%->96.1%).
5. Base ~ `3.72 - 15.54 = -11.82`.

</details>

---

## 11. Key takeaways

1. **Logits are raw scores**; softmax turns them into probabilities. Negative logits are normal.
2. **Gaps between logits = log-odds ratios**; the winning logit does not need to be "big" in absolute terms.
3. **SHAP values here are in logit points**: + pushes a class up, - pushes it down; they add from a background base value to the model's output.
4. To translate to probability, apply softmax; remember the effect size is nonlinear (odds multiply by `e^(Delta)`).
5. In this project, SHAP highlighted early QRS-region samples (t0-t20) across classes and a Fusion-specific mid-beat cluster (~t86-t90), consistent with ECG morphology and with the causal occlusion / Grad-CAM checks in `docs\INTERPRETABILITY.md`.
