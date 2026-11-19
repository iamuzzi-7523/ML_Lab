#!/usr/bin/env bash
# ============================================================================
# MLLab - Quick Start Launcher for Linux & macOS
# ============================================================================

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/venv"
BACKEND_DIR="$REPO_DIR/backend"
FRONTEND_DIR="$REPO_DIR/frontend"
BACKEND_PORT=8000
FRONTEND_PORT=3000

echo "=========================================="
echo "  MLLab : Interactive ML Playground"
echo "=========================================="
echo ""

# 1. Setup Python virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "[*] Creating Python virtual environment in $VENV_DIR..."
    python3 -m venv "$VENV_DIR" || python -m venv "$VENV_DIR"
    echo "[*] Installing backend dependencies..."
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install -r "$BACKEND_DIR/requirements.txt"
    echo "[OK] Backend dependencies installed."
else
    echo "[OK] Python venv found."
fi

# 2. Setup Frontend dependencies
if [ ! -d "$FRONTEND_DIR/node_modules" ]; then
    echo "[*] Installing frontend dependencies via npm..."
    (cd "$FRONTEND_DIR" && npm install)
    echo "[OK] Frontend dependencies installed."
else
    echo "[OK] Frontend dependencies found."
fi

# 3. Start Backend
echo "[*] Starting FastAPI backend on http://127.0.0.1:$BACKEND_PORT..."
(cd "$BACKEND_DIR" && "$VENV_DIR/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port $BACKEND_PORT) &
BACKEND_PID=$!

# 4. Start Frontend
echo "[*] Starting Next.js frontend on http://localhost:$FRONTEND_PORT..."
(cd "$FRONTEND_DIR" && npm run dev) &
FRONTEND_PID=$!

# Cleanup on exit
trap "echo ''; echo '[*] Stopping services...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" SIGINT SIGTERM EXIT

echo ""
echo "=========================================="
echo "  MLLab is running!"
echo "  Backend:  http://127.0.0.1:$BACKEND_PORT"
echo "  Frontend: http://localhost:$FRONTEND_PORT"
echo "  Press Ctrl+C to stop both servers."
echo "=========================================="
echo ""

wait
