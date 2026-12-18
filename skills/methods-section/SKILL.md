---
name: methods-section
description: Write a reproducible methods section from the user's code and notes: data, splits, model, training, evaluation, compute.
---

1. search_files / read_file the training and evaluation scripts and configs. Extract the actual values (learning rate, epochs, batch size, seeds, max length, model ids, split sizes, metric code).
2. Write in this order: data (source, size, languages/classes, preprocessing); splits and how selection was done (held-out vs test); model and adapters; training settings; evaluation metric (exact definition) and scorer; compute (GPU, time).
3. Every value must come from a file; cite the file path in a comment list after the text. Unknown values: [?].
4. Do not describe settings the code does not use.
