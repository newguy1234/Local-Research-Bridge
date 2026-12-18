---
name: bibtex-clean
description: Clean a BibTeX file: consistent keys, required fields, duplicates, venue names, capitalisation protection.
---

1. Parse the entries. 2. Flag duplicates (same DOI/arXiv/title). 3. Check required fields per type; fill from the library (search_papers / read_paper) only when the record matches. 4. Protect capitals in titles with braces ({BERT}). 5. Output the cleaned .bib and a change log. Never invent missing fields.
