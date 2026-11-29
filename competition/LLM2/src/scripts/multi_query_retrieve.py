"""
E4 helper: multi-query retrieval on top of rag_baseline.ipynb.

IMPORTANT
---------
Baseline dense searchers are dict.__getitem__ over *precomputed* query
embeddings (DENSE_RESULTS). Any query not in that cache (expanded queries,
proxy-eval questions, 2-hop follow-ups) must be searched on demand via
search_dense_index and merged into the cache.

For LLM query expansion you MUST use Qwen/Qwen3.5-0.8B only (competition rule).
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


ExpandFn = Callable[[str], List[str]]
SearcherMap = Dict[str, Callable[[str], List[Tuple[int, float]]]]


def expand_queries_heuristic(question: str, max_queries: int = 3) -> List[str]:
    """Cheap expansions without an LLM (useful before generator is loaded)."""
    q = question.strip()
    alts = [q]
    stripped = q
    for suf in ("ですか", "ますか", "しょうか", "でしょうか", "か", "？", "?"):
        if stripped.endswith(suf):
            stripped = stripped[: -len(suf)].rstrip("、。 ")
            break
    stripped = stripped.strip()
    if stripped and stripped not in alts:
        alts.append(stripped)
    for particle in ("の", "は", "が", "を", "に", "と"):
        if particle in stripped:
            left = stripped.split(particle, 1)[0].strip()
            if 2 <= len(left) <= 40 and left not in alts:
                alts.append(left)
                break
    return alts[:max_queries]


def expand_queries_llm(
    question: str,
    generate_text: Callable[[str], str],
    *,
    max_queries: int = 3,
) -> List[str]:
    """Ask Qwen3.5-0.8B for alternate search queries. Keep original first."""
    prompt = (
        "次の質問に答えるために日本語Wikipediaを検索します。"
        f"元の質問を含めず、検索クエリを最大{max_queries - 1}個、1行に1つだけ書いてください。"
        "固有名詞や別表現、答えに必要な関連エンティティを優先してください。\n\n"
        f"質問: {question}\nクエリ:"
    )
    raw = generate_text(prompt)
    alts = [question]
    for line in (raw or "").splitlines():
        line = line.strip(" -\t")
        if not line or line == question:
            continue
        if line not in alts:
            alts.append(line)
        if len(alts) >= max_queries:
            break
    return alts


def collect_expanded_queries(
    questions: Iterable[str],
    expand_fn: ExpandFn,
) -> List[str]:
    """Unique expanded queries, original order preserved."""
    out: List[str] = []
    seen = set()
    for q in questions:
        for alt in expand_fn(q) or [q]:
            if alt not in seen:
                seen.add(alt)
                out.append(alt)
    return out


def prefetch_dense_for_queries(
    *,
    dense_names: Sequence[str],
    dense_results: Dict[str, dict],
    queries: Sequence[str],
    search_dense_index_fn: Callable[[str, List[str]], dict],
) -> Dict[str, int]:
    """
    Ensure every query exists in dense_results[name] by calling the baseline
    search_dense_index(name, missing_queries) for gaps only.
    Returns {name: n_added}.
    """
    added = {}
    for name in dense_names:
        cache = dense_results[name]
        missing = [q for q in queries if q not in cache]
        added[name] = len(missing)
        if not missing:
            continue
        print(f"[multi-query] dense prefetch {name}: {len(missing)} new queries")
        extra = search_dense_index_fn(name, list(missing))
        cache.update(extra)
    return added


def make_searchers_with_ondemand_dense(
    searchers: SearcherMap,
    *,
    retriever_names: Sequence[str],
    dense_results: Optional[Dict[str, dict]] = None,
    dense_names: Optional[Sequence[str]] = None,
    search_dense_index_fn: Optional[Callable[[str, List[str]], dict]] = None,
) -> SearcherMap:
    """
    Wrap searchers so dense cache misses trigger on-demand search_dense_index
    and update DENSE_RESULTS. BM25 and other non-dense callables are unchanged
    except for clearer errors.
    """
    dense_names = list(dense_names or [])
    dense_set = set(dense_names)
    dense_results = dense_results or {}

    def wrap(name: str, fn: Callable):
        def _call(query: str):
            # Fast path: dense cache hit
            if name in dense_set and query in dense_results.get(name, {}):
                return dense_results[name][query]
            try:
                return fn(query)
            except KeyError:
                if name not in dense_set or search_dense_index_fn is None:
                    raise KeyError(
                        "Cache miss for retriever %r query=%r and on-demand dense "
                        "search is unavailable. Pass search_dense_index to "
                        "wire_into_baseline." % (name, query)
                    )
                # On-demand: embed+search this single query (or a small batch later)
                extra = search_dense_index_fn(name, [query])
                dense_results.setdefault(name, {}).update(extra)
                if query not in dense_results[name]:
                    raise RuntimeError(
                        "search_dense_index(%r, ...) did not return query=%r" % (name, query)
                    )
                return dense_results[name][query]

        return _call

    # Rebuild map for active retrievers; keep extras too
    out = {name: wrap(name, searchers[name]) for name in retriever_names if name in searchers}
    for name, fn in searchers.items():
        if name not in out:
            out[name] = wrap(name, fn)
    return out


def _rrf_fuse(
    ranked_lists: Sequence[Sequence[int]],
    *,
    k: int = 60,
    top_n: int = 100,
) -> List[int]:
    scores: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))][:top_n]


def retrieve_multi_query(
    question: str,
    *,
    expand_fn: ExpandFn,
    searchers: SearcherMap,
    retriever_names: Sequence[str],
    fuse_single_query,  # baseline fuse(results_dict) -> List[chunk_id]
    get_chunks,
    reranker=None,
    rerank_candidates: int = 50,
    context_top_k: int = 10,
    rrf_k: int = 60,
    fused_top_k: int = 100,
    # optional: batch-prefetch expansions for *this* question before searching
    dense_results: Optional[Dict[str, dict]] = None,
    dense_names: Optional[Sequence[str]] = None,
    search_dense_index_fn: Optional[Callable[[str, List[str]], dict]] = None,
) -> List[dict]:
    """
    Expand query → run baseline fuse per query → RRF across queries → optional rerank.
    Compatible with baseline retrieve() output schema.
    """
    queries = expand_fn(question) or [question]

    # Batch prefetch expansions for this question (faster than 1-by-1 on miss)
    if dense_results is not None and dense_names and search_dense_index_fn is not None:
        prefetch_dense_for_queries(
            dense_names=dense_names,
            dense_results=dense_results,
            queries=queries,
            search_dense_index_fn=search_dense_index_fn,
        )

    per_query_ranked: List[List[int]] = []
    for q in queries:
        results = {}
        for name in retriever_names:
            hits = searchers[name](q)
            if hits is None:
                raise RuntimeError("searcher %r returned None for query=%r" % (name, q))
            results[name] = hits
        ranked = fuse_single_query(results)
        per_query_ranked.append(list(ranked)[:fused_top_k])

    if len(per_query_ranked) == 1:
        fused = per_query_ranked[0][:fused_top_k]
    else:
        fused = _rrf_fuse(per_query_ranked, k=rrf_k, top_n=fused_top_k)

    candidate_ids = fused[:rerank_candidates] if reranker is not None else fused[:context_top_k]
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(question, [c["title"] + "\n" + c["text"] for c in contexts])
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        contexts = [contexts[i] for i in order[:context_top_k]]
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]


def wire_into_baseline(
    *,
    SEARCHERS,
    RETRIEVERS,
    fuse,
    get_chunks,
    reranker,
    RERANK_CANDIDATES,
    CONTEXT_TOP_K,
    RRF_K,
    FUSED_TOP_K,
    expand_fn: Optional[ExpandFn] = None,
    # optional prefetch args (competition questions)
    questions: Optional[Sequence[str]] = None,
    DENSE_RESULTS: Optional[Dict[str, dict]] = None,
    DENSE_NAMES: Optional[Sequence[str]] = None,
    search_dense_index=None,
):
    """
    Return a retrieve() replacement using baseline globals.

    - Prefetches expansions for `questions` when provided (speed).
    - Always enables on-demand dense search for any later unseen query
      (proxy eval / new expansions / 2-hop). Requires search_dense_index +
      DENSE_RESULTS + DENSE_NAMES.
    """
    expand = expand_fn or expand_queries_heuristic
    dense_names = list(DENSE_NAMES or [])

    if (
        questions is not None
        and DENSE_RESULTS is not None
        and dense_names
        and search_dense_index is not None
    ):
        expanded = collect_expanded_queries(questions, expand)
        prefetch_dense_for_queries(
            dense_names=dense_names,
            dense_results=DENSE_RESULTS,
            queries=expanded,
            search_dense_index_fn=search_dense_index,
        )

    safe = make_searchers_with_ondemand_dense(
        SEARCHERS,
        retriever_names=RETRIEVERS,
        dense_results=DENSE_RESULTS,
        dense_names=dense_names,
        search_dense_index_fn=search_dense_index,
    )

    def retrieve(query: str):
        return retrieve_multi_query(
            query,
            expand_fn=expand,
            searchers=safe,
            retriever_names=RETRIEVERS,
            fuse_single_query=fuse,
            get_chunks=get_chunks,
            reranker=reranker,
            rerank_candidates=RERANK_CANDIDATES,
            context_top_k=CONTEXT_TOP_K,
            rrf_k=RRF_K,
            fused_top_k=FUSED_TOP_K,
            dense_results=DENSE_RESULTS,
            dense_names=dense_names,
            search_dense_index_fn=search_dense_index,
        )

    return retrieve
