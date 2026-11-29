"""Append-only experiment log for LLM講座2 final RAG competition."""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

DEFAULT_FIELDS = [
    "timestamp",
    "phase",
    "run_id",
    "retrievers",
    "reranker",
    "model",
    "lb_score",
    "proxy_gold_in_ctx",
    "notes",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def run_log_path(work_dir: str) -> str:
    return os.path.join(work_dir, "run_log.csv")


def append_run_log(
    work_dir: str,
    *,
    phase: str,
    run_id: str,
    retrievers: Any = "",
    reranker: str = "",
    model: str = "",
    lb_score: Optional[float] = None,
    proxy_gold_in_ctx: Optional[float] = None,
    notes: str = "",
) -> str:
    ensure_dir(work_dir)
    path = run_log_path(work_dir)
    row: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase": phase,
        "run_id": run_id,
        "retrievers": retrievers if isinstance(retrievers, str) else ",".join(map(str, retrievers)),
        "reranker": reranker,
        "model": model,
        "lb_score": "" if lb_score is None else lb_score,
        "proxy_gold_in_ctx": "" if proxy_gold_in_ctx is None else proxy_gold_in_ctx,
        "notes": notes,
    }
    new_file = not os.path.isfile(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DEFAULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print("[run_log] appended →", path, row)
    return path


def seed_baseline_rows(work_dir: str) -> str:
    """Write known LB baselines once (idempotent by notes tag)."""
    path = run_log_path(work_dir)
    existing = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            existing = f.read()
    if "BASELINE_E4_0.289" not in existing:
        append_run_log(
            work_dir,
            phase="baseline",
            run_id="e4_multiquery_heuristic",
            retrievers="bm25,ruri,bge,qwen",
            reranker="ruri",
            model="Qwen/Qwen3.5-0.8B",
            lb_score=0.28904,
            notes="BASELINE_E4_0.289 reference; keep as best pre-SFT",
        )
    if "FAILED_SFT_0.259" not in existing:
        append_run_log(
            work_dir,
            phase="baseline",
            run_id="sft_v1_failed",
            retrievers="(same as submit)",
            reranker="ruri",
            model="sft/qwen35_merged",
            lb_score=0.25913621262458475,
            notes="FAILED_SFT_0.259 misaligned/weak LoRA; do not reuse",
        )
    return path
