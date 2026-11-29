"""Colab/Jupyter helpers — stream subprocess output into the notebook cell."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Mapping, Sequence


def run_logged(
    cmd: Sequence[str],
    *,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> int:
    """Run a command and stream combined stdout/stderr line-by-line into the kernel.

    Why not subprocess.call / check_call?
    Colab/ipykernel wraps sys.stdout as a custom OutStream. Child processes that
    inherit the underlying FD often print nowhere visible until (or even after)
    exit. Piping and reprinting via print(..., flush=True) is reliable.
    """
    cmd = list(cmd)
    if cmd and cmd[0] == sys.executable and (len(cmd) < 2 or cmd[1] != "-u"):
        cmd = [sys.executable, "-u", *cmd[1:]]

    e = os.environ.copy()
    e["PYTHONUNBUFFERED"] = "1"
    e.setdefault("PYTHONIOENCODING", "utf-8")
    # HF Trainer / tqdm: prefer plain lines over \r redraws that notebooks drop
    e.setdefault("TQDM_DISABLE", "0")
    e.setdefault("TERM", "dumb")
    if env:
        e.update(env)

    print("[run_logged]", " ".join(cmd), flush=True)
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=e,
        cwd=cwd,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"[run_logged] exit={rc}", flush=True)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc
