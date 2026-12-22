# AI sessions: one branch each (i057)

Several AI sessions (and the app's own improve loop) edit this folder. If they
all commit to `main`, waves collide and a half-finished change can be pushed
with a finished one. So:

1. **Start on your own branch.** Settings → "Start AI session branch", or
   `git checkout -b ai/YYYYMMDD-<task>` (e.g. `ai/20261222-tests-git`).
   The button refuses while tracked files have uncommitted changes, so a
   session never inherits another session's half-done work.
2. **Work and commit on that branch only.** Back up files before editing
   (`<file>.bak-YYYYMMDD-<wave>`; backups are git-ignored and never pushed).
3. **Run the tests** (`python tests/test_*.py`, each file) before publishing.
   Tests must use temp folders and `BRIDGE_NO_WAKE=1` — never the real
   timers file or the real Windows wake task.
4. **Preview push** (Settings) shows the exact allowlist for *this* branch:
   app code only. `data/`, `index/`, chats, papers, memory, goals, backups,
   logs and secrets are hard-excluded and never staged.
5. **Publish pushes your session branch**, never force. Peter reviews and
   merges to `main`; delete the session branch after merging.
6. **Never restart the app mid goal-round or while training is running.**
   Code changes go live at the next restart between rounds; say so in the
   report instead of restarting to prove it.

Private data rule, no exceptions: conversations, papers, memory and goal text
stay in `data/` on this computer and are never committed or pushed.
