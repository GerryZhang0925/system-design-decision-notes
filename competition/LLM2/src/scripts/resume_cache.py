"""
Colab session resume helpers.

Saves expensive intermediates to Google Drive (WORK_DIR) so a disconnected
runtime can skip re-running dense search / full retrieval / finished generation.

Typical layout:
  {WORK_DIR}/cache/{cache_key}/
    meta.json
    dense_results.json.gz          # {retriever: {query: [[chunk_id, score], ...]}}
  {WORK_DIR}/{RUN_ID}/
    generation_inputs.json         # list[{q_id, question, contexts}]
    submission.json                # partial OK
    retrieval_config.json
    generation_config.json

Rules: caches are derived from allowed pipeline only; do not put gold labels here.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path: str, value: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json_gz(path: str, value: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)
    os.replace(tmp, path)


def read_json_gz(path: str) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def stable_hash(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def dense_cache_key(
    *,
    retrievers: Sequence[str],
    emb_indices: Dict[str, str],
    embed_configs: Dict[str, dict],
    retriever_top_k: Dict[str, int],
    hf_repo: str,
    hf_revision: str,
) -> str:
    """Fingerprint that must match for dense_results reuse."""
    dense_names = [n for n in retrievers if n != "bm25"]
    payload = {
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "dense_names": dense_names,
        "emb_indices": {k: emb_indices[k] for k in dense_names if k in emb_indices},
        "embed": {
            k: {
                "model": embed_configs[k].get("model"),
                "revision": embed_configs[k].get("revision"),
                "query_prefix": embed_configs[k].get("query_prefix"),
                "pooling": embed_configs[k].get("pooling"),
                "normalize": embed_configs[k].get("normalize"),
                "max_length": embed_configs[k].get("max_length"),
            }
            for k in dense_names
            if k in embed_configs
        },
        "top_k": {k: retriever_top_k.get(k) for k in dense_names},
    }
    return "dense_" + stable_hash(payload)


def retrieval_cache_key(
    *,
    run_id: str,
    retrievers: Sequence[str],
    fusion: str,
    rrf_k: int,
    fused_top_k: int,
    use_reranker: bool,
    reranker_name: str,
    rerank_candidates: int,
    context_top_k: int,
    use_multi_query: bool,
    multi_query_max: int,
    bm25_k1: float,
    bm25_b: float,
    dense_key: str,
) -> str:
    payload = {
        "run_id": run_id,
        "retrievers": list(retrievers),
        "fusion": fusion,
        "rrf_k": rrf_k,
        "fused_top_k": fused_top_k,
        "use_reranker": use_reranker,
        "reranker_name": reranker_name if use_reranker else None,
        "rerank_candidates": rerank_candidates,
        "context_top_k": context_top_k,
        "use_multi_query": use_multi_query,
        "multi_query_max": multi_query_max,
        "bm25_k1": bm25_k1,
        "bm25_b": bm25_b,
        "dense_key": dense_key,
    }
    return "retr_" + stable_hash(payload)


def cache_dir(work_dir: str, key: str) -> str:
    return ensure_dir(os.path.join(work_dir, "cache", key))


# ----- dense results -----

def dense_results_to_jsonable(dense_results: Dict[str, dict]) -> dict:
    """Convert {name: {query: [(cid, score), ...]}} to JSON-friendly lists."""
    out = {}
    for name, qmap in dense_results.items():
        out[name] = {
            q: [[int(cid), float(score)] for cid, score in pairs]
            for q, pairs in qmap.items()
        }
    return out


def dense_results_from_jsonable(obj: dict) -> Dict[str, dict]:
    out = {}
    for name, qmap in obj.items():
        out[name] = {
            q: [(int(cid), float(score)) for cid, score in pairs]
            for q, pairs in qmap.items()
        }
    return out


def save_dense_results(
    work_dir: str,
    key: str,
    dense_results: Dict[str, dict],
    *,
    extra_meta: Optional[dict] = None,
) -> str:
    d = cache_dir(work_dir, key)
    path = os.path.join(d, "dense_results.json.gz")
    write_json_gz(path, dense_results_to_jsonable(dense_results))
    meta = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "key": key,
        "n_queries": {k: len(v) for k, v in dense_results.items()},
    }
    if extra_meta:
        meta.update(extra_meta)
    write_json(os.path.join(d, "meta.json"), meta)
    print(f"[resume] saved dense cache -> {path}")
    return path


def load_dense_results(work_dir: str, key: str) -> Optional[Dict[str, dict]]:
    path = os.path.join(work_dir, "cache", key, "dense_results.json.gz")
    if not os.path.isfile(path):
        print(f"[resume] no dense cache at {path}")
        return None
    obj = read_json_gz(path)
    dense = dense_results_from_jsonable(obj)
    print(
        "[resume] loaded dense cache",
        {k: len(v) for k, v in dense.items()},
        "from",
        path,
    )
    return dense


def merge_dense_results(dst: Dict[str, dict], src: Dict[str, dict]) -> None:
    for name, qmap in src.items():
        dst.setdefault(name, {}).update(qmap)


# ----- generation_inputs -----

def generation_inputs_path(run_dir: str) -> str:
    return os.path.join(run_dir, "generation_inputs.json")


def save_generation_inputs(run_dir: str, generation_inputs: List[dict], *, key: str = "") -> str:
    path = generation_inputs_path(run_dir)
    write_json(path, generation_inputs)
    write_json(
        os.path.join(run_dir, "generation_inputs_meta.json"),
        {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n": len(generation_inputs),
            "retrieval_cache_key": key,
        },
    )
    print(f"[resume] saved generation_inputs n={len(generation_inputs)} -> {path}")
    return path


def load_generation_inputs(
    run_dir: str,
    *,
    expected_key: Optional[str] = None,
) -> Optional[List[dict]]:
    path = generation_inputs_path(run_dir)
    meta_path = os.path.join(run_dir, "generation_inputs_meta.json")
    if not os.path.isfile(path):
        print(f"[resume] no generation_inputs at {path}")
        return None
    if expected_key and os.path.isfile(meta_path):
        meta = read_json(meta_path)
        got = meta.get("retrieval_cache_key")
        if got and got != expected_key:
            print(
                f"[resume] generation_inputs key mismatch ({got} != {expected_key}); ignore cache"
            )
            return None
    items = read_json(path)
    print(f"[resume] loaded generation_inputs n={len(items)} from {path}")
    return items


# ----- submission resume -----

def load_partial_submission(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    try:
        data = read_json(path)
    except json.JSONDecodeError:
        print(f"[resume] broken submission.json, starting empty: {path}")
        return []
    if not isinstance(data, list):
        return []
    print(f"[resume] existing submission answers: {len(data)}")
    return data


def done_qids(submission: Sequence[dict]) -> set:
    return {row["q_id"] for row in submission if isinstance(row, dict) and "q_id" in row}
