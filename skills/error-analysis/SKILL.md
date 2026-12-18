---
name: error-analysis
description: Analyse a model's errors: categories, rates by slice, examples, and what to try next.
---

1. read_file the predictions/eval output. 2. Slice by class, language, length, source; give error rates per slice with counts. 3. Sample 10-20 errors; propose categories; count them. 4. What each category suggests (data, model, label noise). 5. Mark label errors you suspect without changing labels.
