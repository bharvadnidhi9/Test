# WSP-Lite: Can an LLM Fix a Neural Network by Editing Its Weights?

*A small-scale, reproducible test of weight-space programming on a tiny image classifier.*

**Status:** Complete — Parts 0–3 done; all results measured.  
**Platform:** Kaggle target (free GPU); this run executed locally on CPU.  
**Language:** Python (PyTorch)

---

## What this is

Weight-space programming (WSP) is the idea that a language model can read a neural network's weights and edit them directly, with no gradient descent. Critics argue reported results may be existing techniques (e.g. activation steering) in disguise.

This project tests WSP at small scale: a ~109k-parameter MLP on Fashion-MNIST. It compares four ways of improving the network's weakest class:

| Method | What it does | Numbers changed |
|---|---|---|
| **A: bias nudge** (hand) | Add `delta` to the weak class's output bias | 1 |
| **B: direction edit** (hand) | `W[c] += alpha*d`, `W[k] -= alpha*d` where `d` is the dev-set difference of class-mean features | 128 |
| **C: LLM edit** | An LLM returns a JSON edit spec (bias_add / weight_add on the last layer only, bounded); validated and applied over up to 5 feedback rounds | ≤128 |
| **D: fine-tune** (baseline) | Train only the last layer, weak class up-weighted x3, up to 3 epochs | 650 |

All edits are **chosen on a development split** and **judged once on held-out data** with paired-bootstrap 95% confidence intervals.

## Main result

None of the weight-space edits produced a statistically significant held-out accuracy gain over the unedited baseline:

| Method | Holdout accuracy | Gain (95% CI) | Real gain? |
|---|---|---|---|
| Baseline (no edit) | 0.8794 | — | — |
| A: bias nudge | 0.8800 | +0.0006 [-0.0020, +0.0032] | No |
| B: direction | 0.8768 | -0.0026 [-0.0058, +0.0008] | No |
| C: LLM edit | 0.7788 | **-0.1006 [-0.1114, -0.0898]** | No (significant harm) |
| D: last-layer fine-tune | 0.8774 | -0.0020 [-0.0084, +0.0048] | No |

The LLM edit raised Shirt recall from 64% to 93% but cut overall accuracy by ~10 points — optimizing only the weak class devastates the rest. Consistent with the critics' prediction, the LLM edit did **not** clearly beat the hand direction edit.

> **Important caveat:** In this run the LLM editor operated in **heuristic fallback mode** (no LLM was connected — no API key / local model available). It produced a deterministic, direction-like edit rather than reasoning from raw weights. `results/stage1d_transcript.json` records every prompt/reply and is labelled accordingly. A real frontier LLM via `MODE = "api"` or a local model could behave differently; this repository does not evaluate one.

**Scope warning:** ~109k parameters, one dataset, one split. Results say nothing directly about large language models.

---

## Repository layout

```
docs/          charter.md          — full write-up (all [TBD] placeholders filled)
notebooks/     01b_train_tiny_mlp.py
               01c_manual_weight_edit.py
               01d_llm_editor_tiny.py
results/       stage1b_results.json, stage1b_curves.png, stage1b_first_layer.png
               stage1c_results.json, stage1c_tradeoff.png
               stage1d_comparison.csv, stage1d_comparison.png, stage1d_transcript.json
               base_model.pt
src/wsp/       model.py, data.py, train.py, diagnose.py, edits.py,
               llm_editor.py, finetune.py, evaluate.py, __init__.py
README.md
```

## Reproducing

```bash
# from the repo root
export PYTHONPATH=src        # (PowerShell: $env:PYTHONPATH="src")
python notebooks/01b_train_tiny_mlp.py   # Part 1: data + train base model
python notebooks/01c_manual_weight_edit.py   # Part 2: diagnose + hand edits A & B
python notebooks/01d_llm_editor_tiny.py      # Part 3: LLM edit C, fine-tune D, comparison
```

- Notebooks reload `results/base_model.pt` so they can run independently, but running 01b → 01c → 01d in order reproduces the full pipeline.
- The dataset (Fashion-MNIST) downloads automatically (internet required).
- The LLM editor defaults to heuristic fallback (`llm_call=None`) — no API key needed. To use a real model, pass a `llm_call(prompt) -> str` callable to `LLMEditor` in `01d_llm_editor_tiny.py`.

### Required packages
```
torch torchvision matplotlib numpy
```

## Files of interest

- `docs/charter.md` — complete write-up: method, results (with all numbers filled in), analysis, limitations, future work, references.
- `results/stage1d_comparison.csv` — final comparison table.
- `results/stage1d_transcript.json` — every LLM-editor prompt and reply (5 rounds, all valid).
- `src/wsp/llm_editor.py` — the LLM editor with the safety/fairness rules (last-layer only, |bias delta| ≤ 2.0, |weight delta| ≤ 1.0, ≤128 numbers, invalid replies rejected with feedback).

## References

- Takehi, Teoh, Zhang, Khattab (MIT CSAIL). *Sparks of Weight-Space Programming.*
- LessWrong, "A closer look at 'Sparks of Weight-Space Programming'"
- arXiv 2611.08070; 2611.09382; 2611.13758; 2611.16981 (WSP critiques and follow-ups)
- Xiao, Rasul, Vollgraf. *Fashion-MNIST.*

---

*Independent, learning-oriented replication. Built with AI assistance for planning and code review; all experiments, numbers and conclusions are measured by running the code above.*
