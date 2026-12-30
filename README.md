# Does Visual Chain-of-Thought & Self-Correction Help Small VLMs?

### An Empirical Study of Reasoning, Latency Overhead, and Failure Modes on ChartQA

[![Model](https://img.shields.io/badge/Model-Qwen2.5--VL--3B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![Dataset](<https://img.shields.io/badge/Dataset-ChartQA--Human%20(n%3D250)-green>)](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
[![Hardware](<https://img.shields.io/badge/GPU-Single%20NVIDIA%20T4%20(FP16)-orange>)]()

## Overview

While inference-time reasoning strategies such as **Chain-of-Thought (CoT)** and **Intrinsic Self-Correction** improve large proprietary models, their reliability on **compact Vision-Language Models (Small VLMs)** remains under-examined.

This repository presents a controlled, paired empirical evaluation of three inference-time strategies using **`Qwen2.5-VL-3B-Instruct`** on a fixed **250-sample human-authored subset of ChartQA**:

1. **Exp 1 — Direct Prompting (Baseline):** Concise answer generation without intermediate steps.
2. **Exp 2 — Visual Chain-of-Thought (Visual CoT v2):** Structured visual extraction followed by step-by-step reasoning.
3. **Exp 3 — Intrinsic Visual Self-Correction (Critique & Refine v2):** Re-examining the chart and Exp 2's reasoning trace via a structured 4-part verification template (`Visual Check`, `Logic & Math Check`, `Verdict`, `Final Answer`).

---

## Key Findings (TL;DR)

- **Zero Net Accuracy Gain at 18.1× Inference Cost:** Visual CoT yields only **+0.40%** net accuracy over Direct Prompting (63.60% vs. 63.20%) at **9.4× latency**, while Intrinsic Self-Correction regresses back to **63.20% (+0.00% net)** at **18.1× latency** (13.71s vs. 0.76s per sample).
- **Hidden Bidirectional Churn (25.2% of Dataset):** Aggregate accuracy masks massive answer instability. Moving from Direct to Visual CoT flipped **63 out of 250 samples**—gaining **+32** correct answers while breaking **-31** previously correct ones.
- **Three Distinct Failure Regimes (Error Taxonomy, n=30):**
  - **Visual Perception & Counting (40.0%)** is the primary bottleneck in persistent failures (7/13 cases)—reasoning prompts cannot fix misread axes or bar counts.
  - **Target-Type Mismatch (20.0%)** drives Visual CoT regressions (4/10 cases)—the model solves the chart correctly but outputs a label instead of a value/color/Yes-No.
  - **Self-Contradiction / Unfaithful Final Answer (16.7%)** drives Self-Correction regressions (3/7 cases)—the model verifies the math correctly in its critique trace, then flips the final answer to the opposite choice.

---

## Experimental Setup

- **Model:** `Qwen/Qwen2.5-VL-3B-Instruct` loaded in `float16` (~6.5 GB VRAM) on a single NVIDIA T4 GPU.
- **Visual Resolution:** Bounded dynamic resolution (`256`–`1024` visual tokens, `28×28` patches) to preserve chart text legibility while preventing OOM errors.
- **Dataset:** Fixed 250-sample subset of **ChartQA `test` (human-authored only, `human_or_machine == 0`, `seed=42`)** for strictly paired evaluation.
- **Decoding:** Deterministic greedy decoding (`do_sample=False`) across all experiments (`max_new_tokens=64` for Exp 1; `384` for Exp 2 & Exp 3).
- **Metric:** Official ChartQA **Relaxed Accuracy** (5% relative tolerance for numeric targets after symbol cleanup; case-insensitive exact match for non-numeric targets), verified with unit tests.

---

## 1. Quantitative Results: Accuracy vs. Inference Cost

| Method                          | Correct (/250) | Relaxed Accuracy (%) | Avg Total Latency (s) | Relative Cost | Format Compliance (%) |
| :------------------------------ | :------------: | :------------------: | :-------------------: | :-----------: | :-------------------: |
| **Exp 1: Direct Prompting**     |      158       |        63.20%        |         0.76s         |     1.0×      |           —           |
| **Exp 2: Visual CoT (v2)**      |      159       |      **63.60%**      |         7.13s         |     9.4×      |        97.60%         |
| **Exp 3: Self-Correction (v2)** |      158       |        63.20%        |        13.71s         |     18.1×     |        99.60%         |

![Accuracy vs. Latency](figures/accuracy_vs_latency.png)

> **Prompt Engineering Note:** Initial 5-sample sanity checks revealed two concrete small-VLM failure behaviors that were resolved before full 250-sample runs (documented in Notebooks 03 and 04): (1) ambiguous wording (`final value`) biased Visual CoT v1 toward printing numbers for non-numeric queries, and (2) unconstrained critique prompts caused **lazy copying** in Self-Correction v1 (skipping verification entirely at 1.58s/sample), which was fixed using an explicit 4-section verification template (v2).

---

## 2. Paired Answer Flip Analysis

| Transition                                       | Wrong → Right (Gained) | Right → Wrong (Lost) | Right → Right (Kept) | Wrong → Wrong (Unfixed) | Net Change  |
| :----------------------------------------------- | :--------------------: | :------------------: | :------------------: | :---------------------: | :---------: |
| **Exp 1 (Direct) → Exp 2 (Visual CoT)**          |        **+32**         |       **-31**        |         127          |           60            | +1 (+0.40%) |
| **Exp 2 (Visual CoT) → Exp 3 (Self-Correction)** |         **+6**         |        **-7**        |         152          |           85            | -1 (-0.40%) |
| **Exp 1 (Direct) → Exp 3 (Self-Correction)**     |        **+31**         |       **-31**        |         127          |           61            | 0 (+0.00%)  |

![Paired Answer Flips](figures/paired_flip_analysis.png)

---

## 3. Systematic Error Taxonomy (n = 30 Stratified Samples)

To diagnose _why_ reasoning and self-correction fail without cherry-picking, we manually inspected **30 stratified failure traces** (`seed=42`): all **7** Self-Correction regressions (`Exp 2 → Exp 3 R→W`), **10** Visual CoT regressions (`Exp 1 → Exp 2 R→W`), and **13** persistent failures (`All Wrong`).

![Error Taxonomy](figures/error_taxonomy.png)

### Representative Qualitative Examples

- **Self-Contradiction (`sample_id=63`, SC Regression):** In Exp 3, the model correctly extracts Costa Rica (173), Colombia (175), and Slovenia (262), correctly computes `173 + 175 = 348`, explicitly writes `262 is less than 348`, and then flips the correct Exp 2 answer (`No`) to `Final Answer: Yes`.
- **Target-Type Mismatch (`sample_id=182`, CoT Regression):** Query asks _"Which is the second largest bar value in the graph?"_ (`GT: 5.32`). Direct Prompting answers `5.32` correctly, whereas Visual CoT correctly identifies `5.32%` for Libya in Step 3 but outputs `Final Answer: Libya`.
- **Over-Complicated Arithmetic (`sample_id=0`, CoT Regression):** Query asks for the average offline sales share (`GT: 91.1`). Direct Prompting answers `91` (correct within 5%), whereas Visual CoT averages all four bars (both offline and online) to get `50%`, and Self-Correction suffers from **anchoring bias**, rationalizing the flawed `50%` formula instead of fixing it.

---

## Repository Structure

```text
├── notebooks/
│   ├── 01_chartqa_subset_and_sanity_check.ipynb   # Fixed 250-sample subset & GPU sanity check
│   ├── 02_exp1_direct_baseline.ipynb              # Exp 1: Direct Prompting + Relaxed Accuracy unit tests
│   ├── 03_exp2_visual_cot.ipynb                   # Exp 2: Visual CoT (v1 -> v2 prompt refinement)
│   ├── 04_exp3_self_correction.ipynb              # Exp 3: Intrinsic Self-Correction (v1 -> v2)
│   └── 05_analysis_and_error_taxonomy.ipynb       # Paired flip analysis, 300 DPI figures & error taxonomy
├── results/
│   ├── exp1_direct.jsonl                          # Raw predictions & latencies (n=250)
│   ├── exp2_visual_cot.jsonl                      # Raw CoT traces & predictions (n=250)
│   ├── exp3_self_correction.jsonl                 # Raw critique traces & flip buckets (n=250)
│   ├── error_analysis_30_samples.json             # 30 stratified failure traces
│   └── error_taxonomy_annotated_30.csv            # Manually annotated error taxonomy
├── figures/
│   ├── accuracy_vs_latency.png
│   ├── paired_flip_analysis.png
│   └── error_taxonomy.png
├── requirements.txt
└── README.md
```

## Reproducibility

1. **Inference (Notebooks 01–04):** Designed to run end-to-end on a single free Google Colab T4 GPU (`torch>=2.1.0`, `transformers>=4.49.0`, `datasets>=2.18.0`, `accelerate>=0.27.0`, `qwen-vl-utils`). All runs use line-by-line JSONL checkpointing.
2. **Analysis & Figures (Notebook 05):** Runs locally on CPU in seconds using `pandas`, `matplotlib`, and `numpy` directly on the saved `results/*.jsonl` files.

---

## Acknowledgments

AI coding and writing assistance (Google Gemini) was used during this project for drafting experiment scripts, generating visualization code, and structuring documentation. All experimental runs, prompt iterations, result verification, and final repository reviews were conducted and validated by the author.
