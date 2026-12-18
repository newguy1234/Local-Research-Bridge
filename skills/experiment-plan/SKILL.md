---
name: experiment-plan
description: Plan an ML experiment with fixed decision rules: hypothesis, data splits, baselines, metric, the bar set before results, and the runs needed.
---

1. State the hypothesis and the single number that decides it.
2. Splits: selection only on held-out training data; the test set is untouched; say how leakage is prevented (preprocessing on training data only).
3. Baselines and controls: the current best, a trivial baseline, and an ablation that isolates the change. Same seeds and settings across arms.
4. Decision rule fixed in advance: e.g. adopt only if held-out improves by more than its noise over N seeds/halves.
5. List the runs, their cost, and what result would make you stop early. Flag any assumption change for the user to approve.
