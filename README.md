# Local Research Bridge

A local research and coding assistant for Ollama models, with your paper library, Paper Atlas, folders, skills, harnesses, a knowledge graph, timers, a local browser and memory.

It runs on **Windows and macOS** (and Linux) from the same code; CI tests every push on all three.

## Install and start

| | Windows | macOS |
|---|---|---|
| Needs | [Ollama](https://ollama.com), Python 3.11+, Edge (built in) | [Ollama](https://ollama.com), Python 3.11+ |
| First start | double-click `Local Research Bridge.vbs` (runs `setup.cmd`, builds `.venv`) | `./start-mac.command` (double-click in Finder; builds `.venv`) |
| Desktop app | the `.vbs` file or a shortcut to it | `./make-mac-app.sh` → **Local Research Bridge** in `~/Applications` (Dock/Spotlight) |
| Shell for commands | PowerShell | bash |
| Python in envs | `.venv\Scripts\python.exe` | `.venv/bin/python` |
| Goal notifications | tray balloon | Notification Center |
| Keep awake during goals | yes | `caffeinate` |
| Timers wake the PC | Task Scheduler | only while the app runs |

Then pull a model in the **Models** tab (on 16 GB, `qwen3:8b`; `hermes3:8b` is the alternative). If the chosen model is
missing the app falls back to an installed one and says so.

- **Update:** Settings → Updates → *Check* / *Update and restart* (fast-forward from GitHub, reinstalls packages if needed). No manual `git pull`.
- **Stop:** close the window; the server keeps running for timers and goals. Quit it from Settings, or end `pythonw.exe` (Windows) / `python app.py` (macOS).
- **It edits itself:** switch `code` on in the footer and run the `improve-app` harness. Edits need your approval in manual mode, are backed up in `data/backups`, and committed to this folder's git history.
- **Data:** everything stays in `data/` and `index/` on your computer.
- **Languages:** English, Mandarin (Simplified/Traditional) and Cantonese: picked automatically or set in the footer.
- **Tests:** `python tests/test_platform.py` and the other files listed in `.github/workflows/tests.yml`.

## Public release notes

- **Your data stays local:** `data/` (chats, memory, knowledge graph, goals, settings) is git-ignored.
- **Private work:** list folder names, library project names and tags the agent must never open in
  `data/private_filters.json`, for example `{"block_words": ["my_thesis_repo"], "private_projects": ["my-thesis"], "private_tags": ["my-topic"]}`.
- **Paper library:** the app reads a library folder holding `papers.jsonl` and `pdfs/` (Settings → Paper library).
  `library/papers_public.jsonl` is a sample: 1,578 records (title, authors, year, venue, arXiv/DOI, links, tags, and
  summaries and findings written while reading). It contains no PDFs, because those belong to their publishers.
- **Goal runs (Goals tab):** one fixed goal, checks you approve and lock, rounds of worker → app-run checks → critic,
  and a small CPU model watching long jobs. Results that are faked (mock outputs, leakage, weakened tests) do not count.
