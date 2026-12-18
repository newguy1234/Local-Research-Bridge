---
name: debug-experiment
description: Diagnose a failed or suspicious ML run (collapse, NaN, OOM, too-good scores) from logs and code.
---

1. Read the log tail and the config. State the symptom precisely (when, which metric, what value).
2. Check in order: data (labels, class balance, leakage, empty inputs); learning rate and warmup; precision (fp16 overflow, bf16 support); batch and gradient accumulation; checkpoint/resume mismatch; evaluation code (wrong split, wrong metric).
3. Propose the smallest test that separates the causes, and run nothing that changes the experiment's controls without saying so.
4. Output: likely cause, evidence, the test, the fix.
