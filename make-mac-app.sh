#!/bin/bash
# Build "Local Research Bridge.app" in ~/Applications: its own git checkout of this repo inside the bundle (so the
# in-app updater works), a launcher that builds .venv on first start, and the app icon. Run again to rebuild.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
APP="${1:-$HOME/Applications/Local Research Bridge.app}"
CODE="$APP/Contents/Resources/app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
if [ -d "$CODE/.git" ]; then
  git -C "$CODE" fetch -q "$SRC" "$(git -C "$SRC" rev-parse --abbrev-ref HEAD)" && git -C "$CODE" merge -q --ff-only FETCH_HEAD
else
  git clone -q "$SRC" "$CODE"
  URL="$(git -C "$SRC" remote get-url origin 2>/dev/null || true)"
  [ -n "$URL" ] && git -C "$CODE" remote set-url origin "$URL" && git -C "$CODE" fetch -q origin || true
fi
[ -d "$SRC/data" ] && [ ! -d "$CODE/data" ] && cp -R "$SRC/data" "$CODE/data"   # keep chats, memory and settings
if [ -f "$SRC/icon.png" ] && command -v iconutil >/dev/null; then
  SET="$(mktemp -d)/icon.iconset"; mkdir -p "$SET"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$SRC/icon.png" --out "$SET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$SRC/icon.png" --out "$SET/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$SET" -o "$APP/Contents/Resources/icon.icns"
fi
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Local Research Bridge</string>
  <key>CFBundleDisplayName</key><string>Local Research Bridge</string>
  <key>CFBundleIdentifier</key><string>local.research.bridge</string>
  <key>CFBundleExecutable</key><string>run</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
cat > "$APP/Contents/MacOS/run" <<'RUN'
#!/bin/bash
# Finder starts apps with a bare PATH: add the usual places for python3, git and ollama.
export PATH="$HOME/.local/ollama:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/opt/anaconda3/bin:$PATH"
CODE="$(cd "$(dirname "$0")/../Resources/app" && pwd)"
cd "$CODE"
LOG="$CODE/bridge.log"
if [ ! -x .venv/bin/python ]; then
  osascript -e 'display notification "First start: installing packages (a few minutes)…" with title "Local Research Bridge"' || true
  { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } >>"$LOG" 2>&1 \
    || { osascript -e 'display alert "Local Research Bridge" message "Setup failed: see bridge.log inside the app."'; exit 1; }
fi
if ! curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null; then
  OLLAMA_BIN="$(command -v ollama || true)"
  [ -n "$OLLAMA_BIN" ] && nohup "$OLLAMA_BIN" serve >>"$CODE/ollama.log" 2>&1 &
fi
exec .venv/bin/python launcher.py >>"$LOG" 2>&1
RUN
chmod +x "$APP/Contents/MacOS/run"
touch "$APP"
echo "Built: $APP"
