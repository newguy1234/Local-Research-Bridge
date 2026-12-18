---
name: leakage-audit
description: Audit an ML pipeline for data leakage and benchmark gaming: splits, preprocessing, selection, tuning on test.
---

1. Find where splits are made, where preprocessing/normalisation/feature selection is fitted, and where models and thresholds are selected.
2. Flag: anything fitted on data including held-out/test; duplicates or near-duplicates across splits; selection or early stopping on test; thresholds tuned on the reported set; the same ids in train and eval.
3. For each finding: file:line, what leaks into what, how big the effect could be, the fix.
4. Say plainly if nothing was found and what you could not check.
