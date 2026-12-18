# Local Research Bridge: errors found and improvement plan (2026-12-18)

## Errors found

| # | Error | Cause | Status |
|---|---|---|---|
| 1 | `TypeError: Failed to fetch` in the chat | The app was restarted (by the supervisor) while a chat was streaming | Fixed: a restart now waits until running chats finish, and a lost connection puts your message back in the input box |
| 2 | `invalid arguments in call to tool "kg_add" … repair failed to produce valid JSON arguments` | The model wrote broken JSON for a tool call. Ollama reported it as an error, and the app ended the chat | Fixed: the model is told and calls again (twice); after that it answers without tools. Test: `tests/test_bridge_fixes.py` |
| 3 | Dozens of `ConnectionAbortedError` tracebacks in `bridge.log` | Closing or reloading the window mid-answer left the server writing to a dead socket | Fixed: the chat stops quietly when the window goes away |
| 4 | `paper_reader` → `KeyError: 'path'` | Called with a paper id instead of a PDF path | Fixed: it accepts a library id, arXiv id or DOI, and a missing argument gets a plain explanation |
| 5 | Steps reported 22–45 s when Ollama measured 6–8 s of work | Another program on this PC sent `qwen:7b-q4_K_M` requests every 2–5 s (13:37–13:39), and the agent's steps queued behind them | Not from this app or its timers; caller not identified. It stopped on its own |
| 6 | A project called "This" in the project list | Probably an accidental add from the old project form | Left as is: remove it in Settings if unwanted |
| 7 | Qwen's earlier `/api/status` process list | Its filter probably always returns an empty list | Not fixed yet |
| 8 | Qwen left an untracked `_tmp_routes.py` | | Left in place |

## Done today

- **Stop buttons:**
  - a ■ Stop button in the input box while the agent works (same as Esc);
  - ■ Stop on a running background task, recorded as "stopped".
- **Transcript in the style of Claude's app:**
  - thinking and tool steps grouped in one card that collapses when the answer starts;
  - each step shows ✓/✗, line count and time, and expands to show its arguments and result;
  - answers rendered as markdown (tables, code with Copy);
  - a live timer while working, and a footer with time, tokens, tok/s and steps.
- **Model switch when stuck:** another installed model with different weights takes over the same conversation, with a note not to repeat what was tried.
  - It triggers when any of these happens:
    - the monitors say the agent is circling;
    - the same call is made 4 times;
    - 4 tool results in a row add nothing new;
    - 5 calls fail in a row;
    - the model goes silent;
    - the agent spends a long stretch on one model while its steps look repetitive.
  - It switches at most twice.
  - The order of models comes from `BRIDGE_ALT_MODELS`: Qwen3-Coder 30B first once it is installed.
- **Paper library location** is a setting (Settings → Paper library). It is always readable and writable, whatever the project.
- **Projects:** "+ add folder…" in the footer's project menu.
- **MCP server** for any client: `mcp_server.py`, the same 14 research tools and guard, over stdio or HTTP. Setup is in `MCP.md`.

## Plan

**1. Answers within one minute.**
- **Measured:** a three-step question took 1m 12s, of which writing was about 10 s. The rest was reading the growing prompt at each step, plus the queueing in error 5.
- **Qwen3-Coder 30B-A3B:** a mixture-of-experts model with about 3B active parameters.
  - llm-speed reports 304.9 tok/s on a desktop RTX 5090 against 69.8 for a dense 32B; that is their figure, not measured here.
  - Run it on the 13-task agent benchmark.
  - If it stays at 12–13/13, make it the default for coding and lean questions, and keep Qwen3.8 27B for deep reading.
- **Thinking:** use "low" (or off) for tool-choosing steps, and full thinking only for the final answer.
- **One loaded model, fixed context.** A model swap costs 10–20 s; today a question loaded `qwen3.8:27b` in place of the MTP copy of the same weights.
- **Fixed prefix:** keep the system prompt and tool list identical from step to step, so Ollama reuses the cached prefix. Shorten old tool results sooner.
- **Benchmark speed:** add a 60-second target per task to the benchmark, so the overnight loop is judged on speed as well as accuracy.

**2. Reliability.**
- Check tool arguments against the tool's schema before running, and return the exact problem to the model.
- Show which model wrote each step after a switch.

**3. The little coder (Qwen reads, then codes itself).**
- Reading list (`data/reading_list.md`): LLaMA, FlashAttention, LLM.int8(), DeepSeek-Coder, GPT-2. Already in the library: Attention Is All You Need, QLoRA, Qwen2.5-Coder.
- Each round:
  1. Qwen discovers, fetches, reads and records one paper.
  2. Qwen proposes one change, with a test.
  3. The supervisor keeps the change only if all tests pass and the benchmark is no worse.

**4. MCP.**
- Register the server in Claude Code: one command in `MCP.md`, needs your OK.
- Optionally register it in LM Studio or Open WebUI.
