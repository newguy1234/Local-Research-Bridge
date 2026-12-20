# Local Research Bridge

A local research and coding assistant for Ollama models, with your paper library, Paper Atlas, folders, skills, harnesses, a knowledge graph, timers, a local browser and memory.

- **Start:** double-click `Local Research Bridge.vbs` (or the desktop shortcut). The first start runs `setup.cmd`, which builds `.venv`.
- **Stop:** close the window; the server keeps running in the background for timers. To stop it, run `.venv\Scripts\python.exe -c "import urllib.request;urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8790/api/shutdown',b'{}'))"` or end `pythonw.exe` in Task Manager.
- **It edits itself:** switch `code` on in the footer and run the `improve-app` harness (or ask it to change something about itself). Edits need your approval in manual mode, are backed up in `data/backups`, and committed to this folder's own git history, so `git log` / `git checkout -- .` undo them.
- **Data:** `data/` (knowledge graph, memory, timers and results, browser profile, Paper Atlas DB). The paper library stays on OneDrive (`ClaudePaperLibrary`); only its PDFs are readable.
- **Requires:** Ollama running locally; Microsoft Edge for the window and the local browser.

## macOS and Linux

- **Start:** run `./start-mac.command` (double-click it in Finder on a Mac). The first run builds `.venv`; it also starts
  Ollama if it is installed but not running, then opens the app (native window if pywebview can start, else your browser).
- **Differences from Windows:** commands run in bash instead of PowerShell; environments use `.venv/bin/python`; the local
  browser uses Chrome or Edge if installed, else Playwright's Chromium (`.venv/bin/python -m playwright install chromium`);
  the folder picker is the macOS dialog; goal runs keep the Mac awake with `caffeinate`. Timers only fire while the server
  is running (there is no Task Scheduler wake-up).
- **Model:** on a 16 GB Mac use an ~8B model such as `qwen3:8b`. If the selected model is not installed, the app now
  falls back to an installed one and says so.

## Public release notes

- **Your data stays local:** `data/` (chats, memory, knowledge graph, goals, settings) is git-ignored.
- **Private work:** list folder names, library project names and tags the agent must never open in
  `data/private_filters.json`, for example `{"block_words": ["my_thesis_repo"], "private_projects": ["my-thesis"], "private_tags": ["my-topic"]}`.
- **Paper library:** the app reads a library folder holding `papers.jsonl` and `pdfs/` (Settings → Paper library).
  `library/papers_public.jsonl` is a sample: 1,578 records (title, authors, year, venue, arXiv/DOI, links, tags, and
  summaries and findings written while reading). It contains no PDFs, because those belong to their publishers.
- **Goal runs (Goals tab):** one fixed goal, checks you approve and lock, rounds of worker → app-run checks → critic,
  and a small CPU model watching long jobs. Results that are faked (mock outputs, leakage, weakened tests) do not count.
