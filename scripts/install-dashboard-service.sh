#!/bin/bash
# Install Income Hub dashboard as a macOS LaunchAgent (starts on login, restarts on crash)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.connorteskey.income-hub"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"
RUN_SCRIPT="$ROOT/dashboard/run-daemon.sh"

chmod +x "$RUN_SCRIPT"
mkdir -p "$ROOT/logs" "$HOME/Library/LaunchAgents"

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${RUN_SCRIPT}</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${ROOT}</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${ROOT}/logs/income-hub.out.log</string>
  <key>StandardErrorPath</key>
  <string>${ROOT}/logs/income-hub.err.log</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HUB_PORT</key>
    <string>8791</string>
  </dict>
</dict>
</plist>
EOF

# Stop manual/duplicate instances on our port
if lsof -ti :8791 >/dev/null 2>&1; then
  lsof -ti :8791 | xargs kill 2>/dev/null || true
  sleep 1
fi

launchctl bootout "gui/$(id -u)/${LABEL}" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl enable "gui/$(id -u)/${LABEL}"
launchctl kickstart -k "gui/$(id -u)/${LABEL}"

sleep 1
if curl -sf "http://127.0.0.1:8791/api/status" >/dev/null; then
  echo "Income hub running → http://127.0.0.1:8791"
  echo "LaunchAgent: ${PLIST}"
  echo "Logs: ${ROOT}/logs/income-hub.{out,err}.log"
else
  echo "Service installed but health check failed — see ${ROOT}/logs/income-hub.err.log"
  exit 1
fi