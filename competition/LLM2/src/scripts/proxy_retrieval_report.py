"""
Stratified retrieval proxy (gold-in-contexts / R@k).

Slack (0.54): retrieval proxy correlates with LB; answer-model EM often does not.
Report JEMHop vs JSQuAD separately — never promote on a single merged EM.

Example:
  # after retrieve() is defined in the notebook:
  from proxy_retrieval_report import stratified_retrieval_report
  stratified_retrieval_report(retrieve, work_dir=WORK_DIR, tag="e8")
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Dict, List, Optional, Sequence

from proxy_eval import (
    build_proxy_set,
    ensure_dir,
    evaluate_retrieval,
    load_jsonl,
    write_json,
)

RetrieveFn = Callable[[str], List[dict]]


def _by_source(rows: Sequence[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for r in rows:
        src = str(r.get("source") or "unknown")
        out.setdefault(src, []).append(r)
    return out


def stratified_retrieval_report(
    retrieve_fn: RetrieveFn,
    *,
    work_dir: str,
    tag: str = "run",
    jemhop_max_keep: int = 120,
    jsquad_max_keep: int = 200,
    jsquad_max_scan: int = 800,
    top_k_check: int = 50,
    ks: Sequence[int] = (5, 8, 10, 50),
    rebuild_proxy: bool = False,
    out_name: Optional[str] = None,
) -> Dict:
    """
    Build/load corpus-filtered proxy, evaluate retrieval per source + merged.

    If rebuild_proxy=True, deletes cached jemhop/jsquad filtered jsonl first
    so a new retrieve() is measured (slow).
    """
    proxy_dir = os.path.join(work_dir, "proxy")
    ensure_dir(proxy_dir)
    if rebuild_proxy:
        for name in ("jemhop_dev_filtered.jsonl", "jsquad_valid_filtered.jsonl", "proxy_merged.jsonl"):
            p = os.path.join(proxy_dir, name)
            if os.path.isfile(p):
                os.remove(p)
                print("[proxy_retrieval] removed cache", p)

    rows = build_proxy_set(
        retrieve_fn,
        work_dir=work_dir,
        jemhop_max_keep=jemhop_max_keep,
        jsquad_max_keep=jsquad_max_keep,
        jsquad_max_scan=jsquad_max_scan,
        top_k_check=top_k_check,
    )
    parts = _by_source(rows)
    report: Dict = {"tag": tag, "by_source": {}, "merged": {}}

    for src, subset in sorted(parts.items()):
        metrics = evaluate_retrieval(
            subset, retrieve_fn, ks=tuple(ks), tag=f"{tag}:{src}"
        )
        report["by_source"][src] = metrics
        print(f"[proxy_retrieval] {src}: " + ", ".join(
            f"{k}={metrics[k]:.3f}" for k in metrics if k.startswith("recall@") or k == "mrr"
        ) + f" n={int(metrics['n'])}")

    report["merged"] = evaluate_retrieval(
        rows, retrieve_fn, ks=tuple(ks), tag=f"{tag}:merged"
    )
    m = report["merged"]
    print(
        "[proxy_retrieval] MERGED: "
        + ", ".join(f"{k}={m[k]:.3f}" for k in m if k.startswith("recall@") or k == "mrr")
        + f" n={int(m['n'])}"
    )
    print(
        "[proxy_retrieval] NOTE: use gold-in-ctx / R@k for retrieve gates; "
        "answer-model EM on proxy often disagrees with LB."
    )

    out_name = out_name or f"retrieval_report_{tag}.json"
    out_path = os.path.join(proxy_dir, out_name)
    write_json(out_path, report)
    print("[proxy_retrieval] wrote", out_path)
    return report


def compare_reports(before_path: str, after_path: str, *, key: str = "recall@10") -> None:
    before = json.load(open(before_path, encoding="utf-8"))
    after = json.load(open(after_path, encoding="utf-8"))
    print(f"[compare] key={key}")
    for src in sorted(set(before.get("by_source", ())) | set(after.get("by_source", ()))):
        b = before.get("by_source", {}).get(src, {}).get(key)
        a = after.get("by_source", {}).get(src, {}).get(key)
        if b is None or a is None:
            print(f"  {src}: missing")
            continue
        print(f"  {src}: {b:.3f} -> {a:.3f}  delta={a - b:+.3f}")
    bm = before.get("merged", {}).get(key)
    am = after.get("merged", {}).get(key)
    if bm is not None and am is not None:
        print(f"  MERGED: {bm:.3f} -> {am:.3f}  delta={am - bm:+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="CLI stub — prefer calling from notebook with retrieve()")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--proxy_merged", default="")
    ap.add_argument("--tag", default="offline")
    args = ap.parse_args()
    if not args.proxy_merged:
        raise SystemExit("Pass --proxy_merged PATH and use evaluate_retrieval offline, or import from notebook.")
    rows = load_jsonl(args.proxy_merged)
    # offline without retrieve: just print source counts
    parts = _by_source(rows)
    print({k: len(v) for k, v in parts.items()})


if __name__ == "__main__":
    main()
