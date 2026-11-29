#!/usr/bin/env bash
# Start Jupyter Notebook inside tmux so browser/SSH disconnects do not stop kernels.
#
# Usage:
#   ./scripts/start_jupyter_tmux.sh
#   PORT=8889 ./scripts/start_jupyter_tmux.sh
#
# Then open the printed URL (or SSH tunnel):
#   ssh -L 8888:127.0.0.1:8888 -o ServerAliveInterval=30 -o ServerAliveCountMax=120 ubuntu@YOUR_HOST

set -euo pipefail
SESSION="${SESSION:-jupyter_rag}"
PORT="${PORT:-8888}"
ROOT="${ROOT:-/home/ubuntu/LLM2}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/jupyter_${PORT}.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already running"
  echo "attach: tmux attach -t $SESSION"
  echo "url/token: grep -a http $LOG | tail -5"
  exit 0
fi

cd "$ROOT"
# Bind to localhost only; access via SSH tunnel. Token is printed in the log.
CMD="jupyter notebook --no-browser --ip=127.0.0.1 --port=$PORT 2>&1 | tee -a '$LOG'"

tmux new-session -d -s "$SESSION" bash -lc "$CMD"
sleep 2
echo "Jupyter started in tmux session: $SESSION"
echo "log: $LOG"
echo "attach: tmux attach -t $SESSION"
echo "tunnel from your laptop:"
echo "  ssh -L ${PORT}:127.0.0.1:${PORT} -o ServerAliveInterval=30 -o ServerAliveCountMax=120 USER@HOST"
echo "then open http://127.0.0.1:${PORT}"
