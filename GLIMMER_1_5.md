# Muse Glimmer 1.5 in Local Research Bridge

Set up 2026-12-20. Hardware this was sized for: **RTX 5090 Mobile, 24 GB VRAM (Blackwell)**.
Note the Mobile part: power/thermal limits cap sustained tokens/s below desktop 5090 figures,
and long goal runs will heat-soak — judge speed on a warm, sustained run, not the first minute.

## Default model

- `muse-glimmer-1.5` is the default everywhere (app, UI, tasks, benchmark; `BRIDGE_MODEL` still overrides).
  Pin the full `-1.5` name: bare `muse-glimmer` is the older 1.0 model.
- Needs **Ollama 0.40.25 or newer** (0.40.24 does not support it). Check `ollama --version`.
- Until it is installed the app falls back to an installed model and says so, so nothing breaks mid-download.
- Fallback/switch order now starts `muse-glimmer-1.5, qwen3.8:27b, qwen3-coder:30b, ...`
  (strong models first, no silent drop to an 8B).

### Which tag on a 5090 Mobile?

Ollama lists `muse-glimmer-1.5:latest` / `:30b` / `:30b-q4_K` / `:30b-nvfp4` at 19 GB each.
Meta's own docs put NVFP4 serving in vLLM/SGLang (with engine patches) and the GGUF INT4 build
in llama.cpp/Ollama, so the default tag is the safe route and **no tag switch was made**.
`:30b-nvfp4` exists for RTX 50-series cards and is worth one benchmark arm (below) — adopt it
only if it loads 100% on GPU and beats the default tag on the 13-task benchmark; it is another
19 GB download. Do not re-quantise Meta's 4-bit weights yourself (reported ~3% perplexity cost).

## Reasoning effort (the big speed lever)

Glimmer always reasons and defaults to **xhigh**; the app now sends an effort string per level
instead of boolean think, which previously meant xhigh on every step:

| Level | Effort | Auto context |
|---|---|---|
| fast / lean | low | 16K |
| standard | medium | 32K |
| deep | high | 64K |
| exhaustive | xhigh | 128K |

Routine tool-choosing steps run one notch below the level (planning and finishing steps keep
full effort). Override per chat with option `effort`. Other models keep boolean think unchanged.
If an old Ollama rejects effort strings, the app retries with boolean think, then without.
Sampling for Glimmer is explicit (Meta's: temperature 1.0, top_p 0.95, top_k 64); the JSON
judges (monitor, critic, digests) still run cold at low effort. Models stay loaded 2h by
default (`BRIDGE_KEEP_ALIVE` overrides) to avoid reload + reprefill between questions.

## Context and VRAM (24 GB)

Context is fixed per chat (changing it reloads the model). Bigger is not free: prefill time and
retrieval accuracy both suffer, so 1M is a ceiling, not a default. The KV estimate is now
architecture-aware: only 13 of Glimmer's 52 layers grow KV with context, so the 19 GB pull
budgets roughly 20.3 GB at 32K, 20.7 GB at 64K and 21.7 GB at 128K — all inside 24 GB with
headroom for vision/drafter/runtime buffers (unit-tested in `tests/test_glimmer.py`).
If `ollama ps` does not show 100% GPU, something else is holding VRAM — partial CPU offload of
a dense 30B is the classic silent slowdown.

## Ollama server settings (manual, once)

The bridge does not start Ollama, so it cannot set these for you. After the model install
finishes, set them as **user** environment variables, then quit and restart Ollama from the tray:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
```

- Flash attention: exact attention, and the prerequisite for KV-cache quantisation.
- `q8_0` KV cache: about half the f16 cache memory, usually no noticeable quality change.
  It is global to the Ollama server (every model), so benchmark before keeping it; `q4_0`
  is riskier and not recommended without local evidence. Note the app reads
  `OLLAMA_KV_CACHE_TYPE` from its own environment for its VRAM estimate — set it for the
  bridge too (same user variable does that) or the estimate and reality will differ.
- `NUM_PARALLEL=1`: one user, one agent. Parallel slots multiply KV memory and only help
  throughput across users; here they mainly let background checks contend with the agent.

No extra libraries were needed for the Ollama route. DFlash-2 speculative decoding is Meta's
big decode lever; the Ollama tag bundles a drafter, but whether Ollama actually runs it is
undocumented — verify from decode tok/s in the stats line (and Ollama's logs) after install.
llama.cpp with the GGUF + drafter (`--spec-type draft-dflash2 --spec-draft-n-max 15`) is the
documented DFlash-2 path if Ollama does not activate it; that is a bigger change, benchmark first.

## Other speed changes

- Identical read-only tool calls within one run return the cached result (errors never cached).
- The same-model monitor no longer runs by default at fast/lean/standard (it competed for the
  one Ollama slot and could evict the prefix cache); it stays on for deep/exhaustive and goal
  runs, or set option `monitor: true`.
- Tool results are budgeted by level (4K/6K/8K chars) instead of a flat 8K.
- Wave 2 (below) then did the prefix-stability and history-compaction work, behind opt-outs,
  with unit tests; the benchmark below is still how their benefit gets proven live.

## Smoke test after install + bridge restart

1. `ollama --version` (≥0.40.25), `ollama list` shows `muse-glimmer-1.5` (19 GB).
2. Restart the bridge; ask one lean, one standard and one deep question. The info line should
   name `muse-glimmer-1.5`, GPU, and context 16384/32768/65536; no fallback message.
3. `ollama ps` while it answers: 100% GPU. Note the stats line (read tokens/s, wrote tokens/s,
   load s) for each level, cold and warm.
4. Run the tests: `python tests/test_glimmer.py`, `python tests/test_speed_queue.py`,
   `python tests/test_bridge_fixes.py`.
5. Benchmark arms before adopting more: Glimmer medium vs high, 32K vs 64K, KV f16 vs q8_0,
   default tag vs `:30b-nvfp4`, temperature 1.0 vs 0 (DFlash acceptance), vs `qwen3.8:27b` /
   `qwen3-coder:30b` on the 13-task benchmark. Adopt a change only if median wall time improves
   without task success dropping.

## Wave 2 (2026-12-20, before Glimmer arrived)

Applied and unit-tested with a fake Ollama (`tests/test_wave2.py`); nothing here needs the live
model, and each quality-affecting change has an opt-out. Backups: `*.bak-20261220-glimmer2`.

- **Prefix stability.** The system prompt now starts with a byte-identical static prefix
  (instructions, sorted skills menu/active skills, guardrails, level rules); per-question
  material (role, workbench brief, memory for this question, pinned notes, extra instructions,
  web/language rules) goes after a `[Per-question context...]` marker. The tool set is decided
  once per turn, de-duplicated, and identical at every step. Opt out: `BRIDGE_PREFIX_STABLE=0`.
- **Lean preload.** Retrieve-once preload now defaults on only for lean/fast; standard and
  deeper levels search with tools anyway, so preloading duplicated work. `preload: true/false`
  per chat or `BRIDGE_PRELOAD=always|never` overrides. Retrieved text is appended to the user
  turn instead of inserted as a mid-history system message (citations unchanged).
- **Checkpoint compaction.** At ~70% of context, old tool results are compacted once into a
  single `[context checkpoint v1]` summary (last 4 results stay whole, the current question is
  never dropped, re-running is a no-op) instead of progressively mutating history each step.
  Opt out: `BRIDGE_COMPACT=0`; threshold: `BRIDGE_COMPACT_FRAC` (0.5-0.95).
- **Observability.** The stats line/event now also carries model name, TTFT, thinking tokens
  (reported or estimated), prompt tokens/s, a prefix-cache proxy (prompt tokens Ollama had to
  evaluate vs estimated prompt size), and step/tool wall time. The old text format is kept.
- **Warm-up.** Warming loads at the level's auto context (the UI now sends its level), so chat
  does not reload to grow it; already-loaded-at-size is a no-op. Optional prefix prefill is
  behind `BRIDGE_WARM_PREFILL=1` (default off: it spends GPU time and could contend with other
  work such as the model install).
- **Switching.** Fast/lean never switch model by default, standard once, deep/exhaustive twice
  (`max_switches` overrides). Near the end of the time budget the current model finishes
  instead of paying unload+load+reprefill (`BRIDGE_SWITCH_MIN_REMAINING_MIN`, default 2);
  silence still switches. Routine triggers never hand Glimmer's task to a much weaker model
  (`allow_weak_switch: true` overrides).
- **Backlog/reliability.** Per-tool call caps within one answer (search 16, read 24, other 32;
  deep/exhaustive higher; `tool_cap: 0` disables), tool arguments validated against their
  schema before running, opt-in claim labelling (`claim_labels: true`, no extra model pass),
  and benchmark hints in the model picker (qualitative hints, not local scores).
  Deferred with reasons: library-summary faithfulness scoring (needs the live model + a
  labelled set), claim labelling as a default (needs benchmark evidence it helps), the 8-bit
  KV-cache setting (manual Ollama env above; server-global, benchmark first).

### Benchmark readiness

`bench_agent.py` now takes the arms directly and records TTFT, tool-call sequence, per-step
stats, median seconds and the 60 s target per task:

```powershell
.venv\Scripts\python bench_agent.py glimmer-medium --level standard
.venv\Scripts\python bench_agent.py glimmer-high --level deep --effort high
.venv\Scripts\python bench_agent.py glimmer-ctx64 --ctx 65536
.venv\Scripts\python bench_agent.py glimmer-temp0 --temperature 0
.venv\Scripts\python bench_agent.py glimmer-cold --cold
.venv\Scripts\python bench_agent.py glimmer-preload --preload
.venv\Scripts\python bench_agent.py qwen27 --model qwen3.8:27b
```

Temperature override is also available per chat (`temperature` option) or `BRIDGE_TEMPERATURE`;
defaults are unchanged. Do not run these against the model while it is still installing.

### Updated smoke test

As above, plus: run `python tests/test_wave2.py`; ask the same standard question twice and
check the stats line's `cache~` proxy and prompt rate improve on the warm repeat; ask a long
deep question and confirm no context shrink/reload in the info line. Benchmark arms as listed
in the commands above (one change at a time; adopt only if median wall time improves without
task success dropping).

## Wave 3 (2026-12-21, after Glimmer installed)

The Improve list (`data/improvements.json`) statuses were corrected to match waves 1-2, and the
top remaining items were added. Backups: `*.bak-20261221-wave3`. Tests: `tests/test_wave3.py`
(5 tests) plus the wave-1/2 suites.

- **i001 claim labels by default at deep/exhaustive.** Final answers label factual claims
  `[proven]` / `[weak]` / `[unsupported]` with inline citations; unsupported claims are fixed or
  cut first. Lean/fast/standard stay opt-in (`claim_labels: true`). Opt out per chat with
  `claim_labels: false`, or set `BRIDGE_CLAIM_LABELS=0` (an explicit per-chat choice still wins).
  Instruction only, no extra model pass.
- **i006 summary check.** In Library, **Check summary** extracts percentages, decimals,
  large/comma numbers and quoted phrases from a paper's summary+findings and checks each against
  the PDF's extracted text (`GET /api/paper_check?id=...`), showing found/checked counts and the
  not-found items next to the summary. Counts only, deliberately not a faithfulness score: a
  number can be present yet misused, and absent through rounding or extraction loss.
- **i007 baseline compare.** `bench_agent.py --save-baseline PATH` records each task's tool-call
  sequence; `--baseline PATH` flags `CHANGED` tasks whose sequence differs after an app edit
  (also `baseline_changed` in the bench JSON). Existing arm flags and `run(label, port, opts)`
  are unchanged.
- **i008 KV-cache support (activation still manual).** Settings now shows the recommended Ollama
  env above with copyable PowerShell and what this app's own environment sees (not proof about
  the Ollama server; `GET /api/ollama_env`, `verified_active: false`). Record benchmark arms with
  `bench_agent.py --kv f16` / `--kv q8_0`. i008 stays "in progress" until the env is set, Ollama
  restarted, and f16 vs q8_0 benchmarked. No env vars were set and Ollama was not restarted.
- **`/restart` slash command** in Chat: restarts the app so edited code loads, deferring until
  running chats finish (the existing `/api/restart` behaviour), then reloads the page.

### Ask Glimmer for improvements (in-app prompt)

Run inside the bridge (deep level, code/tools on so it can read its own app folder):

> You live inside this app, Local Research Bridge. Read IMPROVEMENT_PLAN.md,
> data/improvements.json and GLIMMER_1_5.md in the app folder, and the relevant parts of app.py
> (reasoning effort, context sizing, prefix stability, checkpoint compaction, tool caps/cache,
> stats). Identify improvements to this app, prioritised, focused on speed, accuracy and
> reliability on an RTX 5090 Mobile with 24 GB VRAM. For each: what to change, where, expected
> benefit, risk, and how to test/benchmark it. Do not repeat what is already done: Glimmer as
> default with Qwen fallbacks, effort mapping with routine steps a notch lower, architecture-aware
> KV estimate, level context 16K/32K/64K/128K fixed per chat, prefix stability, checkpoint
> compaction, tool caps/validation/cache, stats with TTFT/cache proxy, claim labels at
> deep/exhaustive, summary number/quote checking, bench baseline compare and --kv labelling,
> benchmark hints in the picker. Do not propose tag switches or Ollama env changes as if already
> verified; those are benchmark arms only.

### Glimmer jobs run in-app (2026-12-21)

Glimmer was installed (manifest 00:11) and already loaded on GPU (10 models, 4.3 GB free).
The bridge was restarted onto wave 1-3 code by Glimmer itself via its `restart_app` tool
(9 s, 67 tokens, 91 tok/s, 2 steps). Jobs, all `muse-glimmer-1.5:latest` on GPU:

- Lean, one-sentence speculative decoding: correct, cited; 7 s, 181 tokens at 57 tok/s,
  TTFT 2.9 s, 1 step — but context 8192, not the 16K lean target.
- Standard, Table 2 EnDe T5-small temperature 0: **3.4x**, cited [arxiv:2211.17192];
  40 s, 721 tokens at 87 tok/s, 5 steps (search_papers, paper_reader) — context still 8192.
- Deep, "identify improvements to the app you live in": read the plan/tracker/notes, then
  stalled — reads truncated at 8192, min-reads enforcement looped, repeated "model only
  thought", and a `parse Glimmer call to read_file: missing ATEM function_calls wrapper`
  error (19 s + 47 s, no list). Logged as i017.
- Standard, tools off, same question from what it had read: top 6 delivered in 30 s
  (1,329 tokens, 54 tok/s, TTFT 4.7 s). Its #1 was the 8192 gap; #2 (dedup/compact tool
  returns) and most of #6 (volatile data out of the prefix) were already done in waves 1-2;
  #3 step-down on failure, #4 verify numbers in final answers, #5 VRAM admission and the
  prefix-hash remainder of #6 were added to the Improve list as i013-i016.
- i012 fix (`ctx_grow_room`): after restart, standard grew 8192 -> **32768** (one 20.7 s
  reload, TTFT 29.5 s that once); warm repeat of the same question: **2 s, 85 tokens at
  88 tok/s, prompt read 9,417 tokens in 0.4 s, TTFT 0.6 s** — prefix cache working.

## Wave 4 (2026-12-21, Glimmer's i013-i017)

Backups: `*.bak-20261221-wave4`. Tests: `tests/test_wave4.py` (8 tests) plus wave-1/2/3 suites;
`tests/test_glimmer.py` now expects `resolve_model("muse-glimmer-1.5") == "muse-glimmer-1.5:latest"`
(the installed name, so GPU placement finds the loaded copy).

- **i013 effort step-down.** After 2 repeated failures (tool errors, malformed calls,
  timeouts/silence, thinking-only steps) reasoning effort drops one notch, once, before
  switch-when-stuck hands over. Floor low; opt out `effort_step_down: false` /
  `BRIDGE_EFFORT_STEP_DOWN=0`.
- **i014 answer verification.** Final answers are checked against sources read that run
  (tool results + retrieved context + question) with the i006 checker: counts in the info
  line, `[UNVERIFIED: n of m ...]` footer for not-found numbers/quotes. No extra model pass;
  opt out `verify_answer: false` / `BRIDGE_VERIFY_ANSWER=0`. Arithmetic/rounding can flag.
- **i015 VRAM admission.** `vram_admission` before warm/switch/chat placement: load, unload
  our models, wait, or refuse with a plain GB message (reuses `need_mb`/KV estimate).
  `start_job` unloads the chat model when free VRAM is below its floor (`min_gpu_mb` arg or
  `BRIDGE_GPU_JOB_MIN_MB`, default 4 GB) so the job gets the GPU instead of OOM-ing beside it.
- **i016 prefix hash.** Stats event/text carry `prefix_hash` (12-char SHA of the static system
  prefix + tool schemas; per-question tail excluded) plus structured context/eval/decode/load
  fields; bench rows record them, so cache regressions show as hash changes.
- **i017 deep-stall fixes.** Truncated tool results carry paging hints (`read_file`
  start/lines/outline, `read_paper` page_start); min-reads nudges cap at 2 with an attempt
  cap and a caveat footer instead of looping; thinking-only steps cap out (step-down,
  finishing, caveat); malformed tool-call stream errors — including Glimmer's missing ATEM
  `function_calls` wrapper — get repair retries like broken JSON instead of ending the chat.

### Wave-4 live results (2026-12-21)

- **Default-tag benchmark (current KV mode):** `bench_agent.py wave4-default-currentkv`,
  4 tasks (specdec_table, specdec_cnndm, litm_closedbook, magic_spider) x2, standard,
  ctx 32768: **8/8 correct, 81.5 s total, median 9.7 s, 17 tool calls, 0 stuck**; baseline
  saved to `data/bench/wave4-baseline.json`. Prefix hash `fbd906f24c58` identical on every
  step; decode mostly 72-105 tok/s; warm TTFT ~1.5 s. No `OLLAMA_*` env vars were present
  (checked in-app), so the current KV mode is presumed f16, not verified; `ollama ps`:
  `muse-glimmer-1.5:latest`, 100% GPU, context 32768, runner llamacpp, Ollama 0.40.25.
- **q8_0 arm: blocked, not run.** It needs the three env vars set plus an Ollama restart;
  the tray/app restart was not available to the agent (computer-control approval for opening
  the Ollama app was not answered), and processes were not killed to force it. Env was left
  unset, so nothing changes on the next Ollama restart. To finish i008: set
  `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1` (User),
  restart Ollama from the tray, then rerun the same bench with `--kv q8_0` and
  `--baseline data\bench\wave4-baseline.json`.
- **NVFP4 arm: not available on this PC.** Pulling `muse-glimmer-1.5:30b-nvfp4` via the
  Models tab failed immediately: "this model requires MLX support, but the MLX runtime is
  not available" (Ollama 0.40.25, Windows). It is an Apple-silicon/MLX tag, not a Blackwell
  CUDA tag here; disk was not the limit (239.7 GiB free). Default stays
  `muse-glimmer-1.5:latest`.
- **Deep re-run (i017 validation):** the wave-3-style deep review completed in 2m21s,
  15 steps, 4,642 tokens at 63 tok/s, no min-reads loop; answer check 17/23. Glimmer judged
  i013/i014/i015/i017 matching (i013 partial: no early Qwen fallback — since fixed, 3rd
  failing call after step-down now tries the fallback), i016 essentially right. Three small
  fixes from its review were applied: `prefix_hash` splits on the `PREFIX_TAIL` constant,
  thinking-only step-down triggers on the second such step not the first, and the i014
  corpus is a rolling window keeping newest evidence.
- **Standard research question (i014):** Table 2 EnDe 3.4x / CNN/DM 3.1x with quoted
  "without changing the distribution"; answer check 6/7 (the arXiv id itself flagged —
  logged as i022). Context had grown to 65536 in that long chat, so prompt read was slow
  (31,199 tokens in 24.7 s); fresh chats at standard stay at 32768.
- **Manual-mode approval visibility:** run_command jobs in manual mode appeared to hang for
  minutes with no approval card visible; the same command in auto mode finished in 15 s.
  Logged as i021. Footer mode was set to auto for the benchmark jobs and restored to manual afterwards.
- New ideas from Glimmer's review: i018 (verify DFlash-2), i019 (i014 false-positive rate),
  i020 (per-step prefix hash), plus i021/i022 above. i008 remains in progress; i013-i017 done.
