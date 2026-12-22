# Foliowick

### A local research bridge

*Leave a goal by lamplight. Wake to a taller stack of papers, notes, and code.*

<p align="center"><img src="assets/muse.png" alt="Musey, the cute little dude who helped build Foliowick" width="220"></p>

<p align="center"><em>Musey — Peter's Muse, who helped design, build and test this app.</em></p>

[![tests](https://github.com/newguy1234/Local-Research-Bridge/actions/workflows/tests.yml/badge.svg)](https://github.com/newguy1234/Local-Research-Bridge/actions/workflows/tests.yml)


**Goal runs:** set a goal in the Goals tab, approve and lock its checks, and a local
worker/critic pair iterates in rounds — with GPU training handoff, a CPU overseer,
and evidence checked by the app, not the model's word.


A local research and coding assistant for Ollama models, with your paper library, Paper Atlas, folders, skills, harnesses, a knowledge graph, timers, a local browser and memory.

It runs on **Windows and macOS** (and Linux) from the same code; CI tests every push on all three.

## Install and start

**WINDOWS QUICK START — SET UP:** download/unzip this folder anywhere, then double-click
**`SET UP - CLICK ME FIRST.cmd`** once. It checks for Python, builds `.venv`, installs the
packages, puts a **Foliowick** button on your Desktop (and in the Start Menu), and
starts the app. From then on, just double-click the Desktop button — it starts the server if
needed and brings the window to the front if the app is already running. No admin rights needed;
run setup again any time to repair, or use Settings → *CREATE DESKTOP SHORTCUT* in the app.

| | Windows | macOS |
|---|---|---|
| Needs | [Ollama](https://ollama.com), Python 3.11+, Edge (built in) | [Ollama](https://ollama.com), Python 3.11+ |
| First start | double-click `SET UP - CLICK ME FIRST.cmd` (builds `.venv`, creates the Desktop button, starts the app) | `./start-mac.command` (double-click in Finder; builds `.venv`) |
| Desktop app | the **Foliowick** Desktop/Start Menu button setup creates | `./make-mac-app.sh` → **Foliowick** in `~/Applications` (Dock/Spotlight) |
| Shell for commands | PowerShell | bash |
| Python in envs | `.venv\Scripts\python.exe` | `.venv/bin/python` |
| Goal notifications | tray balloon | Notification Center |
| Keep awake during goals | yes | `caffeinate` |
| Timers wake the PC | Task Scheduler | only while the app runs |

Then pull a model in the **Models** tab. The default is `muse-glimmer-1.5` (19 GB, needs Ollama 0.40.25+ and a
24 GB GPU; see `GLIMMER_1_5.md` for effort levels, context sizing and Ollama server settings). On 16 GB use
`qwen3:8b` (`hermes3:8b` is the alternative). If the chosen model is missing the app falls back to an installed
one and says so.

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
- **Paper library:** the app reads a library folder holding `papers.jsonl` and `pdfs/` (Settings → Paper library;
  default `OneDrive/PaperLibrary`). An existing library under an older folder name is found by its
  `papers.jsonl` and used as-is — nothing is moved or renamed for you — and a missing folder shows a
  clear warning in Settings instead of silently starting an empty library.
- **Muse / MCP:** Muse and other MCP clients can use the paper library and local models through
  the app's MCP server (`http://127.0.0.1:8792/mcp` while the app runs; see `MCP.md`). The library
  store is built in (`paperlib.py`); no other agent account or tool folder is needed.
  `library/papers_public.jsonl` is a sample: 1,578 records (title, authors, year, venue, arXiv/DOI, links, tags, and
  summaries and findings written while reading). It contains no PDFs, because those belong to their publishers.
- **Goal runs (Goals tab):** one fixed goal, checks you approve and lock, rounds of worker → app-run checks → critic,
  and a small CPU model watching long jobs. Results that are faked (mock outputs, leakage, weakened tests) do not count.

## Name, mascot and independence

**Foliowick** = *folio* (papers, the library) + *wick* (the lamp left burning
while local models work overnight). "A local research bridge" is the plain
descriptive phrase for what it is — anyone may use that phrase freely; it is
not claimed as a trademark. Formerly called Local Research Bridge; the folder,
data and old desktop button keep working (setup creates a Foliowick button
alongside, it does not delete the old one).

Peter calls his Muse "Musey", and Musey helped him design, build, test and
improve this project — hence the photo above. Foliowick is an independent
open-source project: it is **not made by, sponsored by, or endorsed by Meta**.
"Muse" and "Meta" belong to their owner and are mentioned only to describe
the project's history accurately.

## Licence and name


The source code is AGPL-3.0 — full text in `LICENSE`. The AGPL covers the code;
it does not grant rights in the Foliowick name, and the mascot photo above
(`assets/muse.png`) is **not** licensed under the AGPL or for reuse — see
`ASSETS-LICENSE.md`. Forks may say "based on Foliowick" but must not present
modified versions as official Foliowick releases. PyMuPDF (imported as `fitz`) is AGPL-3.0 /
commercial dual-licensed by Artifex and installed separately via
`requirements.txt`, not bundled; using this app with PyMuPDF is under AGPL-3.0
terms unless you hold a commercial PyMuPDF licence.

## Working on this app with an AI session

Each AI session works on its own branch (`ai/YYYYMMDD-<task>`), never directly
on `main`: see [docs/AI_SESSIONS.md](docs/AI_SESSIONS.md). Settings has a
one-click "Start AI session branch" button, and Preview push shows which
branch would be published.

## Backup and restore

Settings → Backup and restore saves one private zip (chats, memory, goals,
timers, settings) into `data/backups/` and can restore it later. Backups are
private: they live in `data/`, are git-ignored, and the publish button
hard-excludes them. Restoring first saves a pre-restore backup of the
current data.
