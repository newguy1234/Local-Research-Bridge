---
name: code-review
description: Review code for correctness bugs first, then clarity; concrete failure scenarios and fixes.
---

1. read_file the files (search_files to find them). Understand inputs and outputs before judging.
2. Look for: wrong logic, off-by-one, unhandled errors swallowed silently, data leakage between splits, mutable defaults, race conditions, resource leaks, wrong units, silent dtype/shape changes.
3. For each finding: file:line, what breaks (a concrete input), severity, the fix.
4. Then at most 5 simplifications. Do not suggest style churn.
