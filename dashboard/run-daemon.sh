#!/bin/bash
# Income hub dashboard — used by macOS LaunchAgent (auto-start + keep-alive)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p "$ROOT/logs"
export HUB_PORT="${HUB_PORT:-8791}"
exec python3 "$ROOT/dashboard/server.py"