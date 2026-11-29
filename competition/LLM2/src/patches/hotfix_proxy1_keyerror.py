# Paste in Colab AFTER Step5.2, INSTEAD of old proxy0/proxy1 if you cannot re-upload notebook yet.
# Fixes: prefetch used first-N JSQuAD, filter used random-N → KeyError on dense cache.

import sys, os, json, time, gc, random
from pathlib import Path

for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", "/home/ubuntu/LLM2/scripts"]:
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from proxy_eval import build_proxy_set, load_jsonl, load_jemhopqa, load_jsquad
from multi_query_retrieve import prefetch_dense_for_queries

PROXY_WORK = WORK_DIR
PROXY_LITE_CONTEXT_K = 50
PROXY_JEMHOP_MAX_KEEP = 80
PROXY_JSQUAD_MAX_KEEP = 100
PROXY_JSQUAD_MAX_SCAN = 300
PROXY_SEED = 42


def _ensure_dense_query(name, query):
    cache = DENSE_RESULTS.setdefault(name, {})
    if query in cache:
        return cache[query]
    extra = search_dense_index(name, [query])
    cache.update(extra)
    return cache[query]


def PROXY_RETRIEVE_FOR_BUILD(query):
    results = {}
    for name in RETRIEVERS:
        if name == "bm25":
            results[name] = SEARCHERS[name](query)
        else:
            results[name] = _ensure_dense_query(name, query)
    ranked = fuse(results)[:PROXY_LITE_CONTEXT_K]
    contexts = get_chunks(ranked)
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]


PROXY_RETRIEVE_FOR_EVAL = retrieve

# Align prefetch with filter's random scan
rng = random.Random(PROXY_SEED)
prefetch_qs = [e.question for e in load_jemhopqa("dev")]
js = list(load_jsquad("valid"))
rng.shuffle(js)
prefetch_qs += [e.question for e in js[:PROXY_JSQUAD_MAX_SCAN]]
prefetch_qs = list(dict.fromkeys(prefetch_qs))
print("prefetch", len(prefetch_qs))
prefetch_dense_for_queries(
    dense_names=DENSE_NAMES,
    dense_results=DENSE_RESULTS,
    queries=prefetch_qs,
    search_dense_index_fn=search_dense_index,
)

# If jsquad filter cache missing/partial, remove only that file so jemhop cache can stay
jsquad_cache = os.path.join(PROXY_WORK, "proxy", "jsquad_valid_filtered.jsonl")
# keep jemhop cache; rebuild jsquad
if os.path.isfile(jsquad_cache):
    # incomplete previous run may not exist; if KeyError happened mid-jsquad, file usually absent
    pass

proxy_rows = build_proxy_set(
    PROXY_RETRIEVE_FOR_BUILD,
    work_dir=PROXY_WORK,
    include_jemhop_dev=True,
    include_jsquad_valid=True,
    jemhop_max_keep=PROXY_JEMHOP_MAX_KEEP,
    jsquad_max_keep=PROXY_JSQUAD_MAX_KEEP,
    jsquad_max_scan=PROXY_JSQUAD_MAX_SCAN,
    top_k_check=PROXY_LITE_CONTEXT_K,
    seed=PROXY_SEED,
)
print("proxy size", len(proxy_rows), {r["source"] for r in proxy_rows})
