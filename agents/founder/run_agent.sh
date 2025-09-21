#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REQ="$SCRIPT_DIR/requirements.txt"
if [ ! -f "$REQ" ]; then
  cat > "$REQ" <<'EOF'
requests
langchain-openai
langgraph
langchain-mcp-adapters
EOF
fi

VENV="$SCRIPT_DIR/.venv"
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"

if command -v uv >/dev/null 2>&1; then
  echo "[founder] Using uv"
  uv venv "$VENV" >/dev/null 2>&1 || true
  source "$VENV/bin/activate"
  uv pip install -r "$REQ"
else
  echo "[founder] Using python venv"
  python3 -m venv "$VENV"
  source "$VENV/bin/activate"
  python -m pip install --upgrade pip
  pip install -r "$REQ"
fi

exec python -u founder_main.py
