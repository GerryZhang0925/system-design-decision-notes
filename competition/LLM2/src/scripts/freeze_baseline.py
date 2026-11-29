"""
Phase 0 — snapshot the known-good ~0.30 submission as a rollback file.

Does NOT submit to the LB. Safe to re-run (refuses to overwrite unless --force).

Example (Colab):
  python freeze_baseline.py \\
    --run_dir /content/drive/MyDrive/LLM講座最終コンペ_work/e7_twohop_sft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_baseline_submission(
    run_dir: str,
    *,
    src_name: str = "submission.json",
    dest_name: str = "submission_base030.json",
    force: bool = False,
) -> str:
    run_dir = os.path.abspath(run_dir)
    src = os.path.join(run_dir, src_name)
    dest = os.path.join(run_dir, dest_name)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"missing submission: {src}")

    rows = json.load(open(src, encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) < 1:
        raise ValueError(f"submission must be a non-empty list: {src}")

    if os.path.isfile(dest) and not force:
        same = _sha256(src) == _sha256(dest)
        print(f"[freeze] dest exists: {dest} same_as_src={same} (pass --force to overwrite)")
        return dest

    shutil.copy2(src, dest)
    meta = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "src": src,
        "dest": dest,
        "n": len(rows),
        "sha256_src": _sha256(src),
        "note": "Rollback for Score Climb; do not resubmit identical base regen to LB.",
    }
    meta_path = os.path.join(run_dir, dest_name.replace(".json", "_meta.json"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[freeze] wrote {dest} n={len(rows)} meta={meta_path}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--src_name", default="submission.json")
    ap.add_argument("--dest_name", default="submission_base030.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    freeze_baseline_submission(
        args.run_dir,
        src_name=args.src_name,
        dest_name=args.dest_name,
        force=args.force,
    )


if __name__ == "__main__":
    main()
