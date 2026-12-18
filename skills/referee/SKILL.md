---
name: referee
description: Review a draft like a careful referee: claims vs evidence, missing baselines and controls, statistics, threats to validity, ranked by severity with a fix each.
---

1. Read the whole draft (read_file for a path). List the paper's claims in one line each.
2. For each claim check: is there evidence in the draft? right comparison? enough runs/seeds, confidence intervals or significance? any leakage between train/dev/test? any tuning on the test set?
3. Look for missing baselines, ablations, error analysis, and whether limitations are stated.
4. Output a table ranked by severity (major / minor / nit): issue | where | why it matters | concrete fix.
5. End with the 3 changes that would most raise acceptance odds. Be specific; no generic praise.
