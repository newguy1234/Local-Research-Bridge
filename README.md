# Local Research Bridge

A local research and coding assistant for Ollama models, with your paper library, Paper Atlas, folders, skills, harnesses, a knowledge graph, timers, a local browser and memory.

- **Start:** double-click `Local Research Bridge.vbs` (or the desktop shortcut). The first start runs `setup.cmd`, which builds `.venv`.
- **Stop:** close the window; the server keeps running in the background for timers. To stop it, run `.venv\Scripts\python.exe -c "import urllib.request;urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8790/api/shutdown',b'{}'))"` or end `pythonw.exe` in Task Manager.
- **It edits itself:** switch `code` on in the footer and run the `improve-app` harness (or ask it to change something about itself). Edits need your approval in manual mode, are backed up in `data/backups`, and committed to this folder's own git history, so `git log` / `git checkout -- .` undo them.
- **Data:** `data/` (knowledge graph, memory, timers and results, browser profile, Paper Atlas DB). The paper library stays on OneDrive (`ClaudePaperLibrary`); only its PDFs are readable.
- **Requires:** Ollama running locally; Microsoft Edge for the window and the local browser.

## Public release notes

- **Your data stays local:** `data/` (chats, memory, knowledge graph, goals, settings) is git-ignored.
- **Private work:** list folder names, library project names and tags the agent must never open in
  `data/private_filters.json`, for example `{"block_words": ["my_thesis_repo"], "private_projects": ["my-thesis"], "private_tags": ["my-topic"]}`.
- **Paper library:** the app reads a library folder holding `papers.jsonl` and `pdfs/` (Settings → Paper library).
  `library/papers_public.jsonl` is a sample: 1,578 records (title, authors, year, venue, arXiv/DOI, links, tags, and
  summaries and findings written while reading). It contains no PDFs, because those belong to their publishers.
- **Goal runs (Goals tab):** one fixed goal, checks you approve and lock, rounds of worker → app-run checks → critic,
  and a small CPU model watching long jobs. Results that are faked (mock outputs, leakage, weakened tests) do not count.
