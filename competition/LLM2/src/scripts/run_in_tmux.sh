#!/usr/bin/env bash
# Run a long command inside tmux so SSH/Cursor disconnect does NOT kill it.
#
# Usage:
#   ./scripts/run_in_tmux.sh ragjob 'python scripts/run_rag_stages.py --help'
#   ./scripts/run_in_tmux.sh ragjob 'jupyter nbconvert --to notebook --execute rag_baseline.ipynb ...'
#
# Attach later:
#   tmux attach -t ragjob
# Detach without stopping: Ctrl-b then d

set -euo pipefail
SESSION="${1:?session name required}"
shift
CMD="${*:?command required}"

LOG_DIR="${LOG_DIR:-$HOME/LLM2/logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/${SESSION}_${STAMP}.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists."
  echo "  attach: tmux attach -t $SESSION"
  echo "  kill:   tmux kill-session -t $SESSION"
  exit 1
fi

# Keep bash alive after command ends so you can read the output; change to
# exit-on-finish by setting TMUX_EXIT=1
INNER="set -o pipefail; echo '[start]' \$(date); $CMD 2>&1 | tee -a '$LOG'; ec=\$?; echo '[end]' \$(date) exit=\$ec; "
if [[ "${TMUX_EXIT:-0}" != "1" ]]; then
  INNER+="echo 'Press enter to close'; read _"
fi

tmux new-session -d -s "$SESSION" bash -lc "$INNER"
echo "started tmux session: $SESSION"
echo "log file: $LOG"
echo "attach: tmux attach -t $SESSION"
echo "detach: Ctrl-b then d"
