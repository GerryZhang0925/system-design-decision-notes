# [step5.2 multi-query optional] E4
USE_MULTI_QUERY = True   # E4: enable after E1 score 0.28239
MULTI_QUERY_MAX = 3

if USE_MULTI_QUERY:
    import sys
    from pathlib import Path
    # Colab に scripts/ を置いたパスへ合わせる
    for p in [
        "/content/LLM2/scripts",
        "/content/drive/MyDrive/LLM2/scripts",
        str(Path(WORK_DIR).parent / "LLM2" / "scripts"),
        "/home/ubuntu/LLM2/scripts",
    ]:
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    # 更新した multi_query_retrieve.py を確実に読み込む
    import importlib
    import multi_query_retrieve
    importlib.reload(multi_query_retrieve)
    from multi_query_retrieve import expand_queries_heuristic, wire_into_baseline

    expand_fn = lambda q: expand_queries_heuristic(q, max_queries=MULTI_QUERY_MAX)

    # 重要: dense は元質問だけ事前計算済み。拡張クエリをキャッシュに追加してから差し込む。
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
    # smoke test（拡張クエリでも KeyError にならないこと）
    _q0 = TARGET_QUESTIONS[0]["question"]
    _ctx = retrieve(_q0)
    print("[multi-query] enabled, max_queries=", MULTI_QUERY_MAX,
          "expand=", expand_fn(_q0), "n_ctx=", len(_ctx))
else:
    print("[multi-query] disabled (baseline retrieve)")
