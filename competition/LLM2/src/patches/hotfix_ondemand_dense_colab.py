"""
Colab hotfix paste: after uploading the new multi_query_retrieve.py, re-wire retrieve.

Run this in the SAME runtime where baseline Step5 already ran.
"""
import sys
import importlib
from pathlib import Path

for p in [
    "/content/LLM2/scripts",
    "/content/drive/MyDrive/LLM2/scripts",
    "/home/ubuntu/LLM2/scripts",
]:
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

import multi_query_retrieve
importlib.reload(multi_query_retrieve)
from multi_query_retrieve import expand_queries_heuristic, wire_into_baseline

MULTI_QUERY_MAX = int(globals().get("MULTI_QUERY_MAX", 3))
expand_fn = lambda q: expand_queries_heuristic(q, max_queries=MULTI_QUERY_MAX)

retrieve = wire_into_baseline(
    SEARCHERS=SEARCHERS,
    RETRIEVERS=RETRIEVERS,
    fuse=fuse,
    get_chunks=get_chunks,
    reranker=reranker,
    RERANK_CANDIDATES=RERANK_CANDIDATES,
    CONTEXT_TOP_K=CONTEXT_TOP_K,
    RRF_K=RRF_K,
    FUSED_TOP_K=FUSED_TOP_K,
    expand_fn=expand_fn,
    questions=[q["question"] for q in TARGET_QUESTIONS],
    DENSE_RESULTS=DENSE_RESULTS,
    DENSE_NAMES=DENSE_NAMES,
    search_dense_index=search_dense_index,
)

# proxy-style unseen question smoke test
_test_q = "『ジョーズ』と『Mr.ノーバディ』はどちらもユニバーサル・ピクチャーズが配給に関わった映画ですか？"
_ctx = retrieve(_test_q)
print("hotfix OK: n_ctx=", len(_ctx), "cache_has_test=", _test_q in DENSE_RESULTS.get("ruri", {}))
