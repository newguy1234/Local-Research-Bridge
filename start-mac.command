#!/bin/bash
# macOS/Linux start: builds .venv on first run, starts Ollama if it is installed but not running, then the app.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt || { echo "Setup failed"; exit 1; }
fi
if ! curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null; then
  OLLAMA_BIN="$(command -v ollama || echo "$HOME/.local/ollama/ollama")"
  [ -x "$OLLAMA_BIN" ] && nohup "$OLLAMA_BIN" serve >/dev/null 2>&1 &
fi
exec .venv/bin/python launcher.py
