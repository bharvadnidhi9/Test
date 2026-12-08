# WSP-Lite: Can an LLM Fix a Neural Network by Editing Its Weights?

*A small-scale, reproducible test of weight-space programming on a tiny image classifier.*

**Author:** [Your name] | **Last updated:** December 2026 | **Status:** Complete (Parts 0-3 done; all [TBD] placeholders filled)
**Code:** https://github.com/bharvadnidhi9/Test.git | **Platform:** Kaggle (free GPU) target; this run executed locally on CPU | **Language:** Python (PyTorch)

> All [TBD] placeholders from the draft have been filled with measured values from `results/`. Numbers marked *expected* in the original draft have been replaced by measurements.

---

## 1. Summary (abstract)

Weight-space programming (WSP) is a recent idea in which a general-purpose language model reads a neural network's weights and edits them directly, with no gradient descent. Critics argue some reported results may be known techniques (such as activation steering) in disguise.

This project tests the idea at small scale. I train a tiny classifier (109,386 weights) on Fashion-MNIST, find its weakest class, and compare four ways of improving it: two hand-made weight edits, an edit proposed by an LLM, and ordinary fine-tuning. All methods are selected on a development split and judged once on held-out data with paired bootstrap confidence intervals.

**Main finding:** None of the weight-space edits produced a statistically significant held-out accuracy gain over the unedited baseline (the 95% bootstrap CIs for edits A, B and D all include zero). The LLM edit (run in heuristic fallback mode because no LLM was connected — see section 6.3 and the README) boosted Shirt recall from 64% to 93% but cut overall accuracy by about 10 percentage points (a significant *harm*), showing that optimizing only the weak class can devastate the other classes. At this small scale, WSP-style edits did not beat the hand baselines, consistent with the critics' prediction (H-D). A real frontier LLM could behave differently; this result does not evaluate one.

**Scope warning:** this is a ~109k-parameter network on one dataset. The results say nothing directly about large language models.

---

## 2. Background

### 2.1 What is a neural network, and what are weights?
A neural network is a function with many adjustable numbers called **weights**. Our network turns a 28x28 image (784 pixel values) into 10 scores, one per clothing class. Training means finding weights that give correct answers.

### 2.2 How training works (gradient descent)
1. The network predicts.
2. A **loss** (cross-entropy) measures how wrong the prediction was.
3. **Backpropagation** computes how each weight affects the loss.
4. An **optimizer** (Adam) nudges every weight slightly to reduce the loss.
5. Repeat over many batches and epochs.

### 2.3 Weight-space programming
WSP replaces steps 3 and 4: an LLM is shown the weights (or summaries of them) plus a goal in plain language, and it writes the weight changes itself.

The idea was introduced in *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab; MIT CSAIL). Reported results include fixing a small policy network that plays a driving game, and editing a small language model to improve its maths performance, in both cases without training.

### 2.4 The critical view
- A LessWrong analysis argues the language-model edit is equivalent to a special case of context-dependent **activation steering**, an existing technique.
- Another paper finds that zero-shot reading of raw weights is better described as local arithmetic plus priors than as genuine tracing of information flow, and warns that an edit that improves a benchmark may have been found by search rather than understanding.
- Reported limits: it works best on small networks and localized faults.

These critiques motivate the baselines and the strict evaluation protocol in this project.

---

## 3. Research questions and hypotheses

| ID | Question / hypothesis |
|---|---|
| RQ1 | Does an LLM-proposed weight edit improve held-out accuracy beyond noise? |
| RQ2 | Is it better than hand-built edits (activation-steering-like)? |
| RQ3 | How does it compare with ordinary training in accuracy, parameters changed and side effects? |
| H-A | Nudging only the weak class's output bias raises its recall but hurts overall accuracy. |
| H-B | A direction-based edit on the last layer gives a better trade-off than the bias nudge. |
| H-D | The LLM edit will match edit B but not clearly beat it (the critics' prediction). |

*Hypotheses were written before the experiments were run (see the research log).*

---

## 4. Method

### 4.1 Data and splits
- **Dataset:** Fashion-MNIST, 70,000 grayscale images, 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
- **Split (seed 0):** 50,000 train, 10,000 validation, 10,000 test.
- The validation set is further split (seed 1) into **dev (5,000)**, used to choose edits, and **holdout (5,000)**, used to judge them.
- The **test set is used once**, only for the base model's final score.

### 4.2 Model
`Flatten -> Linear(784,128) -> ReLU -> Linear(128,64) -> ReLU -> Linear(64,10)`
Total parameters: **109,386** (100,480 + 8,256 + 650).

### 4.3 Training
- Loss: cross-entropy. Optimizer: Adam. Batch size 128. 10 epochs.
- Learning rate chosen from {1e-4, 1e-3, 1e-2} by validation accuracy after 5 epochs.
- Seeds fixed for Python, NumPy and PyTorch.

### 4.4 Diagnosis
On the dev set only: per-class recall, the weakest class `c`, and the class `k` it is most often confused with.

### 4.5 The four fixes
Let `h` be the 64-dimensional feature vector after the second ReLU. The last layer computes `logits = W h + b`, with `W` of shape (10, 64).

| Method | Description | Numbers changed |
|---|---|---|
| **A: bias nudge (hand)** | Add `delta` to `b[c]`. | 1 |
| **B: direction edit (hand)** | Let `d = mean(h | class c) - mean(h | class k)` on dev data. Set `W[c] += alpha * d` and `W[k] -= alpha * d`. | 128 |
| **C: LLM edit** | An LLM sees a text brief (architecture, per-class recall, current weights of rows `c` and `k`, class mean features) and returns a JSON edit spec. We validate and apply it. Up to 5 feedback rounds. | at most 128 |
| **D: fine-tune (baseline)** | Train only the last layer (650 weights) with the loss for class `c` up-weighted x3, for up to 3 epochs. | 650 |

Strength parameters (`delta`, `alpha`) and the epoch count for D are chosen on dev by **overall** accuracy, not by weak-class recall alone, so the methods cannot win by damaging other classes.

### 4.6 The LLM editor (safety and fairness rules)
- The model never executes code. It returns JSON with two allowed operations: `bias_add` and `weight_add`.
- Only the last layer may be edited. Budget: 128 numbers. Bounds: |bias delta| <= 2.0, |weight delta| <= 1.0.
- Invalid replies are rejected and the error is fed back as feedback.
- Editor model: **heuristic fallback (no LLM connected)** in this run; see `src/wsp/llm_editor.py` for how to plug in a real local or API model via `llm_call`.
- Every prompt and reply is saved in `results/stage1d_transcript.json`.

### 4.7 Evaluation
- Metrics on holdout: overall accuracy, recall of class `c`, precision of class `c`, accuracy on all other classes.
- **Paired bootstrap** (2,000 resamples) gives a 95% confidence interval for the accuracy gain over the unedited model. A gain whose interval includes 0 is not claimed as real.
- Cost reported: numbers changed, number of LLM calls, runtime.

---

## 5. Experimental setup
| Item | Value |
|---|---|
| Hardware | CPU (local run); notebooks target Kaggle (free GPU) |
| Python / torch / torchvision | Python 3.14.10, torch 2.15.0+cpu, torchvision 0.29.2+cpu |
| Seeds | 0 (data split, training), 1 (dev/holdout split) |
| Editor model | heuristic fallback (no LLM connected) |

---

## 6. Results

### 6.1 Base model (Part 1)
Measured:

| Learning rate | Val accuracy (5 epochs) |
|---|---|
| 1e-4 | 0.8289 |
| 1e-3 | 0.8744 |
| 1e-2 | 0.8664 |

- Best learning rate: **1e-3**. Final validation accuracy: **0.8801**. **Test accuracy (once): 0.8763.**
- Weakest class: **Shirt**, most confused with **T-shirt/top**.
- Figures: `results/stage1b_curves.png`, `results/stage1b_first_layer.png`.

### 6.2 Hand edits (Part 2)
Weak class `c` = Shirt (index 6); confuser `k` = T-shirt/top (index 0). Base holdout accuracy 0.8794; Shirt recall 0.6412.

| Edit | Best strength (dev) | Overall accuracy on holdout | Gain (95% CI) | Recall of weak class | Notes |
|---|---|---|---|---|---|
| A: bias nudge | delta = 0.25 | 0.8800 | +0.0006 [-0.0020, +0.0032] | 0.6412 -> 0.6882 | Raises Shirt recall; CI includes zero, so no real overall gain. |
| B: direction | alpha = 0.05 | 0.8768 | -0.0026 [-0.0058, +0.0008] | 0.6412 -> 0.5922 | Direction edit; CI includes zero, no real gain; Shirt recall falls. |

Figure: `results/stage1c_tradeoff.png`.

### 6.3 Final comparison (Part 3)

| Method | Numbers changed | Holdout accuracy | Gain (95% CI) | Recall of weak class (Shirt) | Accuracy, other classes |
|---|---|---|---|---|---|
| Baseline (no edit) | 0 | 0.8794 | - | 0.6412 | 0.9065 |
| A: bias nudge | 1 | 0.8800 | +0.0006 [-0.0020, +0.0032] | 0.6882 | 0.9018 |
| B: direction | 128 | 0.8768 | -0.0026 [-0.0058, +0.0008] | 0.5922 | 0.9091 |
| C: LLM edit | 128 | 0.7788 | **-0.1006 [-0.1114, -0.0898]** | 0.9333 | 0.7612 |
| D: last-layer fine-tune | 650 | 0.8774 | -0.0020 [-0.0084, +0.0048] | 0.7902 | 0.8873 |

- The LLM edit's CI does **not** include zero: the edit significantly *reduced* held-out accuracy (by ~10 points) while sharply raising Shirt recall — the classic weak-class-vs-rest trade-off.
- Edits A, B and D: CIs include zero → no claim of a real gain.
- **LLM editor behavior:** all 5 feedback rounds returned valid edits and were applied; round 1 was selected as best by dev accuracy. The editor ran in **heuristic fallback mode** (no LLM connected): it proposed a direction-like edit (nudge every weight in the Shirt row up, every weight in the T-shirt/top row down) rather than reasoning from the raw weights, and this is explicitly labelled in `results/stage1d_transcript.json`. No repeated runs were performed, so variance across runs is not measured.
- Figures: `results/stage1c_tradeoff.png`, `results/stage1d_comparison.png`.

---

## 7. Analysis

1. **RQ1:** No — the LLM edit's gain was not only outside the "gain > 0" region, it was significantly *negative* (CI [-0.1114, -0.0898] excludes 0). Held-out accuracy did not improve beyond noise.
2. **RQ2:** No — the LLM edit did not match or beat edit B. It performed far worse on overall accuracy (0.7788 vs 0.8768), though it raised Shirt recall much more (0.9333 vs 0.5922). This is consistent with the critics' prediction (H-D) in the negative sense: the LLM edit did not clearly beat the hand direction edit.
3. **RQ3:** Fine-tuning (650 weights, up to 3 epochs, Shirt up-weighted x3) reached holdout accuracy 0.8774 (gain -0.0020, CI includes zero) and raised Shirt recall to 0.7902 at a small cost to other classes (0.8873 vs 0.9065). It changed far more weights than A or B for no significant overall gain.
4. **Side effects:** whenever Shirt recall improved (A: +0.047, C: +0.292, D: +0.149), accuracy on other classes tended to drop (A: 0.9018, C: 0.7612, D: 0.8873 vs baseline 0.9065). Edit C shows the extreme: optimizing only the weak class devastates the rest.
5. **Reasoning or search?** Edit B uses data-computed averages (already a small piece of training). The fallback LLM edit proposed a generic direction with no reference to the actual weight values or features — i.e., it looked like a fixed recipe/trial-and-error rather than tracing information flow. A real LLM could differ; this run does not evaluate one.

---

## 8. Limitations
- A very small network and a single dataset; results do not transfer automatically to large models.
- The LLM is shown only the last layer and class-mean features, not all weights. A full weight dump of a larger model would not fit in a prompt.
- This run used a **heuristic fallback editor** (no LLM connected); a frontier model via `MODE = "api"` or a local model could change the outcome (see `src/wsp/llm_editor.py`).
- One weak class and one random split; conclusions about variance are limited unless repeated (no repeated runs were done).
- Dev-set selection can still overfit slightly; the holdout is used only for the final judgment.

---

## 9. Future work (Project 2)
Scale the same question to a small language model (about 0.5B parameters, e.g. Qwen2.5-0.5B-Instruct):
1. Evaluation harness on a maths benchmark, with dev/test splits and bootstrap CIs.
2. Failure diagnosis and activation recording.
3. Activation-steering baseline.
4. LoRA fine-tuning baseline.
5. An LLM editor with tool-based inspection (it cannot read all weights directly).
6. Full analysis and write-up.

---

## 10. Reproducing this project

### Repository layout
```
docs/        charter, literature notes, research log, experiment template, glossary
notebooks/   Kaggle-ready notebooks, one per part
results/     metrics (JSON/CSV), figures, LLM transcripts
src/wsp/     reusable code
```

### Steps
| Part | What | Notebook |
|---|---|---|
| 0 | Concepts (this document, sections 2-3) | none |
| 1 | Data, train the tiny network | `01b_train_tiny_mlp.py` |
| 2 | Diagnose, hand edits A and B | `01c_manual_weight_edit.py` |
| 3 | LLM edit C, fine-tune D, comparison | `01d_llm_editor_tiny.py` |
| 4 | Statistics and final table | end of `01d` |
| 5 | Write-up and posts | this document |

Run 01b, 01c and 01d **in the same session** (later notebooks reload the saved base model so they can also run independently). Turn Internet on for dataset downloads. The LLM editor defaults to heuristic fallback (`llm_call=None`) needing no API key; set `llm_call` to a `prompt -> str` callable to use a real model.

```
# from the repo root
$env:PYTHONPATH="src"        # PowerShell
export PYTHONPATH=src        # bash
python notebooks/01b_train_tiny_mlp.py
python notebooks/01c_manual_weight_edit.py
python notebooks/01d_llm_editor_tiny.py
```

### Required packages
`torch`, `torchvision`, `matplotlib`, `numpy`

---

## 11. Glossary
| Term | Meaning |
|---|---|
| Weight | A learned number inside the network |
| Loss | A score of how wrong a prediction is |
| Gradient descent | Training by nudging weights to reduce loss |
| Epoch | One pass over the training data |
| Overfitting | Memorizing training data instead of generalizing |
| Validation / dev set | Data for making decisions |
| Holdout / test set | Data for final judgment, not used for tuning |
| Activation | The values a layer outputs for a given input |
| Activation steering | Adding a direction to activations to change behavior |
| LoRA | Fine-tuning small low-rank add-on matrices |
| Bootstrap CI | A confidence interval obtained by resampling results |
| Weight-space programming | An LLM reads and edits weights directly, without training |

---

## 12. References and sources
- Takehi, Teoh, Zhang, Khattab (MIT CSAIL). *Sparks of Weight-Space Programming.* (primary source)
- Snowflake developer blog, "Editing neural network weights with an LLM": https://www.snowflake.com/en/developers/blog/editing-neural-network-weights-with-an-llm/
- DataCamp, "Weight-Space Programming: How LLMs Read and Edit Neural Network Weights": https://www.datacamp.com/blog/weight-space-programming
- The Register coverage: https://www.theregister.com/a/5307105
- LessWrong, "A closer look at 'Sparks of Weight-Space Programming'": https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming
- arXiv 2611.08070, *Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids?*
- arXiv 2611.09382, *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations.*
- arXiv 2611.13758, *Mixed Signals: Weight-Space Programming for EEG and ECG.*
- arXiv 2611.16981, *Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games.*
- Xiao, Rasul, Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* (dataset)

---

## 13. Acknowledgements
The weight-space programming idea belongs to its original authors. This project is an independent learning-oriented replication at small scale, built with help from an AI assistant for planning and code review; all experiments, numbers and conclusions are the author's own once run.
