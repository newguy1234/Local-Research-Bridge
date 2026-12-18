# Control actions

Use `{"action":"…","data":{…}}`. A host owns the session, turn and tool call identifiers, event order and permissions. Never give the model access to host event injection. The Python API accepts `runtime.control(session_id, action, **data)`. The original French field identifiers remain valid across languages.

| Action | Data and effect |
| --- | --- |
| `status` | Inspect state, goal, failure references, cycle number, avoided signatures, last outcome, reversal summary, saved fields, evidence and lessons. |
| `contract` | Read checks, missing evidence, targets, sources and revision. `manquants` lists outstanding checks. |
| `focus` | Set `goal`, `constraints` and `criterion` before intervening. Cannot erase open failures. |
| `plan` | Record `strategy`, `hypothesis`, `expected` and `test` before a proposed intervention. |
| `failure` | Report a semantic failure with `ref` from `last.ref` and `gap`. Without a tool use `strategy`, `actual` and `gap`. Never count the same outcome twice. |
| `history` | Read eight events at a time. Start at `offset: 0`, then use the returned `next` until null. |
| `draft` | Send a nonempty `fields` object after two failures. A repeated field replaces its old value, including entire arrays. Review `draft_fields`. |
| `reverse` | Validate the draft, record S7 to S9, suspend old signatures, preserve the goal and enter S10. |
| `reassess` | After reversal provide `ref` for a fresh observation, the avoided `signature` and an explicit `change` explaining the new conditions. |
| `study` | Compare two observed scientific papers as described below. |
| `validate` | Provide only `expected` for the initial rational arithmetic expression, or only `ref` for the latest eligible verbose pytest result. Provisional until the host ends the turn. |
| `invalidate` | Supply the owner's lesson `id` and a specific `reason`. Retain history and stop future recall. |

## Draft format

Send `initial`, `recurrence`, `constraints` and `criterion`. For each of exactly two `attempts` supply `observation`, `hypothesis`, `basis`, `action`, `expected`, `actual`, `gap`, `impact` and `feedback`.

Document 2 to 32 `problems` covering both attempts. Each requires `attempt` (1 or 2), `category`, `problem`, `cause`, `effect`, `evidence` and `root_link`. The seven category values are `perception`, `interpretation`, `logique`, `communication`, `strategie`, `execution` and `validation`. The `confrontation` field compares all problems to the facts, records counterexamples and identifies unaffected dimensions.

Each optional `links` item has one-based problem indices `from` and `to`, `sign` (1 or -1) and `evidence`. The runtime derives the signed matrix. A zero is an unspecified edge.

Supply distinct single words for `root` and `opposite`, followed by `opposition`. The seven keys of `axioms` are `perception`, `hypothese`, `recherche`, `communication`, `decision`, `execution` and `validation`. Finish with `strategy`, `plan` (at least two ordered strings), `stop`, `test` and `preserve`. See the [working example](example.md).

## Conditional checks

For scientific work, review authorized local notes. If online research is permitted, use the host to fetch two relevant primary papers with distinct identifiers and text. Look for errata, failures, limitations or replication results using `web_search`. Inspect sources yourself. The runtime observes structured `web_extract` results from recognized hosts. For technical references use a versioned official page or a repository pinned to a commit. No network requests are made by this library.

In `study` provide two objects in `papers`. Each contains the `id` from `contract.articles` plus distinct verbatim excerpts `condition` and `result`, each 18 to 240 characters. Include `equation` when requested. Add `comparison` (40 to 900 characters referring to differences in both papers) and `decision` (`compatible`, `incompatible` or `uncertain`). A mismatch pauses implementation. Reconsider the evidence before revising the comparison. Scientific implementations also need a reproduction or reference test. Text matching cannot establish scientific validity.

For code changes, inspect the target before editing. Read complete test files before running `python -m pytest -v --color=no` when authorized. Use two distinct named tests per target. The Python assertion check understands direct imports, simple assignments and assertions. For example, `test_price.py` should exercise the imported `price` module. Parametrizations of one function count once. Complex fixtures or wrappers may require separate review.

Complete observations can support exact rational arithmetic, small determinants, keyed CSV comparisons, named column expressions, notebook coverage and benchmark checks. Use explicit column and key names in the request, e.g. `Compare a.csv and b.csv by key id`. A performance table named `benchmark.csv` requires `case,before_ms,after_ms,before_value,after_value` with at least three rows per case. The optional sample forecast schema uses `date`, `origin_date`, `current_h0` and `forecast_h1` through `forecast_h5`. These checks have limited input formats. Report unsupported cases honestly. The built-in durable lesson path accepts only exact arithmetic and recognized pytest evidence.
