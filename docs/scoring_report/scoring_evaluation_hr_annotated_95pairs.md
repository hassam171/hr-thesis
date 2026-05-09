# Scoring Evaluation Report (HR-Annotated)
**Thesis:** Multi-Agent HR Recruitment System  
**Author:** Hassam Kafeel — Bahria University  
**Date:** 2026-04-22

---

## 1. Overview

This report summarizes scoring evaluation on **HR-annotated resume-JD pairs** using a unified
presentation style.

- Legacy set: **55 pairs** (kept as old benchmark)
- New GT2 set: **40 pairs** (30 matched seniority + 10 cross seniority)
- Combined reference coverage: **95 pairs**

All analysis in this report is framed as **HR-annotated data**.

---

## 2. Dataset Scope

### 2.1 Domain groups (top-level only)

Use only:
- **IT**
- **HR**
- **Finance**

No sub-domain breakdown is presented in final thesis text.

### 2.2 Seniority structure

- Matched seniority
- Cross seniority

GT2 explicitly includes both groups.

---

## 3. Evaluation Modes

- Few-shot (with retrieved scoring examples)
- Zero-shot (no retrieved scoring examples)
- Consistency check (repeat scoring on fixed subset)

---

## 4. Inputs and Ground Truth

- Model inputs (`input*.jsonl`) contain JD text, resume text, and weights.
- Ground-truth labels (`test*.jsonl`) contain section scores, overall score, and fit level.

Reference map: `data/ground_truth/scoring/DATASET_MAP.md`

---

## 5. Results Summary (Fill after runs)

### 5.1 Few-shot
- File:
- MAE:
- RMSE:
- Pearson r:
- Exact fit:

### 5.2 Zero-shot
- File:
- MAE:
- RMSE:
- Pearson r:
- Exact fit:

### 5.3 Consistency (N=8, runs=3)
- File:
- Average std:
- Max std:
- Range summary:

---

## 6. Domain Summary (IT / HR / Finance)

### 6.1 Few-shot
- IT:
- HR:
- Finance:

### 6.2 Zero-shot
- IT:
- HR:
- Finance:

---

## 7. Seniority Summary

### 7.1 Matched seniority
- Count:
- MAE:
- Pearson r:

### 7.2 Cross seniority
- Count:
- MAE:
- Pearson r:

---

## 8. Notes on Fairness Report

Fairness report for scoring remains unchanged and is reported separately.

---

## 9. Artifact Paths

- Old 55-pair results: `evaluations/scoring/results/old_55/`
- Current 40-pair runs: `evaluations/scoring/results/current_40/`
- Sanity and small checks: `evaluations/scoring/results/sanity/`

