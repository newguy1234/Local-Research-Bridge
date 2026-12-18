---
name: atlas-literature-search
description: Paper Atlas: find current papers online (OpenAlex, arXiv, Semantic Scholar) on a topic, save them as a collection, and report the strongest ones.
---

1. Turn the request into 2-4 search queries (different wordings, method names, task names).
2. For each, call atlas_search (scope cs_methods for CS methods; cs_applied for CS methods used in other fields; set from_year when recency matters).
3. Merge: list the 8-15 most relevant papers with year, venue, citations and whether an open PDF exists; give the collection ids.
4. Check which are already in the user's library (search_papers on the title) and say so.
5. Offer next steps: atlas_download_pdfs for the open ones, atlas_expand on the best seed paper.
