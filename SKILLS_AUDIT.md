# Skills audit (December 2026)

How each skill earns its place in a local research assistant. "Usage" in the Skills tab now counts real loads, so
revisit this with data after a few weeks.

| Verdict | Skills | Why |
|---|---|---|
| **Core**: research quality depends on them | deep-research, lit-note, paper-compare, related-work, citation-check, referee, survey-outline, atlas-literature-search, atlas-claims, atlas-collection-review | Reading, comparing and citing papers is the app's job; each enforces sourcing rules a small model skips on its own. |
| **Core**: experiments | experiment-plan, leakage-audit, stats-check, reproduce-paper, debug-experiment, error-analysis, ablation-design | Fixed decision rules and leakage checks are what keep goal runs honest. |
| **Useful**: writing | methods-section, rebuttal, abstract, proposal, figure-caption, slides-outline | Narrow but real tasks for a researcher. |
| **Useful**: code | code-review, write-tests | Used by the coder and improve-app harnesses. |
| **Overlapping**: candidates to merge | plain-edit + proofread + cut-to-length + de-ai; bibtex-clean + citation-check; model-card | Four editing passes do similar work; one "edit" skill with modes would be cheaper to choose between. |
| **Kept on purpose** | introspection-180 | Long and generic as a chat skill, but goal runs' introspection step is modelled on it; kept so that link holds. |
| **Retired** | explain-concept, email-draft | See `skills/_retired/README.md`. |

## Changes made with this audit
1. The system prompt now lists each skill's one-line description, not only its name, so the model can tell when
   a skill fits (before, it saw 34 bare names).
2. Every `use_skill` load is counted in `data/skill_stats.json` and shown in the Skills tab (uses, last used), so
   useless skills show up as zero-use over time.
3. The two retired skills above are no longer loaded.
