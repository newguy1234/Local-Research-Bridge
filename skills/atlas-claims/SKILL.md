---
name: atlas-claims
description: Paper Atlas: download open PDFs for chosen papers and extract methods and claims with quotes checked against the PDF text.
---

1. atlas_download_pdfs for the papers (only provider-listed open PDFs are fetched; say which could not be).
2. atlas_extract on them (slow: tell the user). Quotes not found in the PDF are rejected by Paper Atlas; report how many survived.
3. Present per paper: methods, claims, each with its quote and page. Mark anything extracted from the abstract only.
