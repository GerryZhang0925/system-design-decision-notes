#!/usr/bin/env bash
# Configure SSH keepalives so idle tunnels are less likely to drop.
# Run on the AWS instance (server side) AND put matching options on your laptop.

set -euo pipefail

echo "== Server-side (~/.ssh suggestion for outgoing, and sshd if you have sudo) =="

mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
CFG="$HOME/.ssh/config"
if ! grep -q 'ServerAliveInterval' "$CFG" 2>/dev/null; then
  cat >> "$CFG" <<'EOF'

# Added by LLM2 setup_ssh_keepalive.sh
Host *
  ServerAliveInterval 30
  ServerAliveCountMax 120
  TCPKeepAlive yes
EOF
  chmod 600 "$CFG"
  echo "wrote $CFG"
else
  echo "$CFG already has ServerAliveInterval"
fi

if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
  SSHD="/etc/ssh/sshd_config.d/99-keepalive.conf"
  echo "ClientAliveInterval 30" | sudo tee "$SSHD" >/dev/null
  echo "ClientAliveCountMax 120" | sudo tee -a "$SSHD" >/dev/null
  echo "TCPKeepAlive yes" | sudo tee -a "$SSHD" >/dev/null
  if command -v systemctl >/dev/null; then
    sudo systemctl reload sshd 2>/dev/null || sudo systemctl reload ssh 2>/dev/null || true
  fi
  echo "updated $SSHD and reloaded sshd"
else
  echo "No passwordless sudo; skip sshd change."
  echo "If you have sudo, create /etc/ssh/sshd_config.d/99-keepalive.conf with:"
  echo "  ClientAliveInterval 30"
  echo "  ClientAliveCountMax 120"
  echo "  TCPKeepAlive yes"
  echo "then: sudo systemctl reload ssh"
fi

echo
echo "== On your laptop, connect with: =="
echo '  ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=120 -L 8888:127.0.0.1:8888 USER@HOST'
echo
echo "== Always run long jobs in tmux (disconnect-safe) =="
echo "  ./scripts/start_jupyter_tmux.sh"
echo "  ./scripts/run_in_tmux.sh denserun 'python ...'"
