#!/bin/zsh
set -euo pipefail
ROOT="${0:A:h}/.."
cd "$ROOT"
if [[ ! -x .venv312/bin/python ]]; then
  echo "Missing .venv312. Use the configured Python 3.12 environment." >&2
  exit 1
fi
if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port 8000 is already in use; stop the existing API before starting." >&2
  exit 1
fi
echo "Starting Lazarus-Lite API with .venv312 on http://127.0.0.1:8000"
.venv312/bin/python scripts/local_api.py &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT INT TERM
echo "Starting Next.js frontend on http://localhost:3000"
cd frontend
npm run dev
