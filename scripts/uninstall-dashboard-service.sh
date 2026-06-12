#!/bin/bash
set -euo pipefail
LABEL="com.connorteskey.income-hub"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"
launchctl bootout "gui/$(id -u)/${LABEL}" 2>/dev/null || true
rm -f "$PLIST"
echo "Income hub LaunchAgent removed."