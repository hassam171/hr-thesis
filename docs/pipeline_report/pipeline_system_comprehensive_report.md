# System Evaluation Report (72 Pairs)

## Why this evaluation
Standalone agent scores are necessary but not sufficient for thesis claims. The production system executes multiple agents in sequence under authentication and intent gating, so this report evaluates end-to-end behavior and compares each stage against standalone references.

## What was evaluated
- Dataset: 72 linked JD+PDF pairs.
- Inputs to pipeline: JD text + resume PDF.
- Compared dimensions:
  - Scoring quality against GT and standalone baseline on the same 72 pairs.
  - Extraction quality against GT and standalone extraction reference.
  - Weight assignment error against weight GT and standalone reference.
  - Explanation quality (append/non-empty) against standalone explanation reference.
  - Governance checks: authentication/intent behavior from sanity suite.

## Key findings
- Scoring (pipeline): MAE = **1.2647**.
- Scoring (standalone on same 72): MAE = **0.7021**.
- Fit-level accuracy (pipeline): **50.00%**.
- Extraction overall average (pipeline): **0.8787**.
- Explanation append rate (pipeline): **98.61%**.
- Retrieval robustness: scoring retrieved examples = **2.958**, weight few-shots used = **2.972**.

## Agent-wise comparison
### 1) Scoring agent
Pipeline scoring is directly compared with standalone scoring outputs over the same 72 pairs. The gap indicates orchestration effects (upstream extraction/weight variation, tool retries, and occasional fallback paths).

### 2) Resume extraction agent
Pipeline extraction quality remains measurable and stable (overall average above 0.8), but is lower than expected standalone behavior in harder resumes with sparse or noisy sections.

### 3) Weight assignment agent
Section-wise weight error remains concentrated in experience/skills-heavy roles. This error propagates to scoring sensitivity.

### 4) Explanation agent
Pipeline explanation append behavior is strong overall, with isolated misses where formatting/appending logic diverges from standalone behavior.

## Authentication and intent controls
Sanity-run governance checks were used to validate wrong-user/wrong-intent blocking behavior before full runs.
- Negative checks passed: **2/2**.
- Full-run records remained authorized/intended in normal evaluation traffic.

## Practical interpretation
- The end-to-end system is functional and reproducible on 72 pairs.
- Largest quality loss is not from one metric alone, but from accumulated upstream deviations (weight + extraction) that shift downstream scoring.
- Prioritize hardening resume-to-scoring handoff and explanation append edge cases before final thesis freeze.

## Artifacts
- Merged evaluation JSON: evaluations/system/results/system_eval_72pairs_merged.json
- Section MAE analysis JSON: evaluations/system/results/system_eval_72pairs_merged_with_section_mae.json
- Repro summary JSON: evaluations/system/results/system_eval_72pairs_repro_summary.json
- Figures: docs/pipeline_report/figures/
  - ig_system_scoring_pipeline_vs_standalone.png
  - ig_system_weight_section_errors.png
  - ig_system_extraction_pipeline_vs_standalone.png
  - ig_system_explain_pipeline_vs_standalone.png
  - ig_system_scoring_error_distribution.png
  - ig_system_retrieval_signals.png
