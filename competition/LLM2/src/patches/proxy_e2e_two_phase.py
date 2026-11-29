# === Colab: proxy E2E in TWO PHASES (avoids RAM crash) ===
# Phase A: BEFORE step7 / vLLM  — build & save contexts only
# Phase B: AFTER step7.2        — generate only from the JSON (no BM25 reload)
#
# Paste Phase A or Phase B into a cell as needed.

# -------------------- shared paths --------------------
import os, json, gc

PROXY_WORK = globals().get("PROXY_WORK", globals().get("WORK_DIR"))
assert PROXY_WORK, "WORK_DIR / PROXY_WORK required"
RUN_ID = globals().get("RUN_ID", "e4_multiquery_heuristic")
E2E_PATH = os.path.join(PROXY_WORK, "proxy", f"proxy_e2e_inputs_{RUN_ID}.json")
PRED_PATH = os.path.join(PROXY_WORK, "proxy", f"proxy_preds_{RUN_ID}.jsonl")
os.makedirs(os.path.dirname(E2E_PATH), exist_ok=True)

PHASE = "A"  # <<< set "A" or "B"


def _free():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if "free_gpu" in globals():
        try:
            free_gpu()
        except Exception:
            pass


# -------------------- PHASE A --------------------
if PHASE == "A":
    # Requirements: proxy_rows, SEARCHERS/DENSE_RESULTS or retrieve_for_build, NO vLLM
    assert "proxy_rows" in globals() and proxy_rows, "Run proxy1 first"
    if "generator" in globals() and generator is not None:
        raise RuntimeError("Phase A must run BEFORE vLLM. Restart runtime and stop before step7.")

    CONTEXT_K = int(globals().get("CONTEXT_TOP_K", 8))

    def _ensure_dense(name, query):
        cache = DENSE_RESULTS.setdefault(name, {})
        if query not in cache:
            cache.update(search_dense_index(name, [query]))
        return cache[query]

    def retrieve_ctx(query):
        # lite: single-query, no reranker (RAM/GPU safe for building inputs)
        results = {}
        for name in RETRIEVERS:
            if name == "bm25":
                results[name] = SEARCHERS["bm25"](query)
            else:
                results[name] = _ensure_dense(name, query)
        ranked = fuse(results)[:CONTEXT_K]
        chunks = get_chunks(ranked)
        return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in chunks]

    e2e_inputs = []
    for i, row in enumerate(proxy_rows):
        e2e_inputs.append({
            "q_id": row["q_id"],
            "question": row["question"],
            "answers": row.get("answers"),
            "contexts": retrieve_ctx(row["question"]),
        })
        if (i + 1) % 10 == 0 or (i + 1) == len(proxy_rows):
            tmp = E2E_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(e2e_inputs, f, ensure_ascii=False)
            os.replace(tmp, E2E_PATH)
            print("[phaseA] saved", i + 1, "/", len(proxy_rows), "->", E2E_PATH)

    print("[phaseA] DONE. Next:")
    print("  1) Optionally restart runtime to free RAM")
    print("  2) Run setup → config → data → step7.1 → step7.2 only (skip heavy retrieval if possible)")
    print("  3) Set PHASE='B' and run this cell again")


# -------------------- PHASE B --------------------
elif PHASE == "B":
    assert "generator" in globals() and generator is not None, "Start step7.2 first"
    assert "answer_prompt" in globals() and "parse_answer" in globals() and "answer_schema" in globals()
    assert os.path.isfile(E2E_PATH), "Missing %s — run PHASE A first" % E2E_PATH

    with open(E2E_PATH, encoding="utf-8") as f:
        e2e_inputs = json.load(f)
    print("[phaseB] loaded", len(e2e_inputs), E2E_PATH)

    # Do NOT rebuild BM25 / reranker / encoders here.
    from proxy_eval import evaluate_e2e, save_jsonl, append_leaderboard, load_jsonl

    # resume partial preds if any
    preds = []
    done = set()
    if os.path.isfile(PRED_PATH):
        preds = load_jsonl(PRED_PATH)
        done = {p["q_id"] for p in preds}
        print("[phaseB] resume preds", len(preds))

    pending = [x for x in e2e_inputs if x["q_id"] not in done]
    B = int(globals().get("GEN_BATCH_SIZE", 8))
    # smaller batch reduces RAM spikes
    B = min(B, 4)

    for start in range(0, len(pending), B):
        batch = pending[start:start + B]
        prompts = [answer_prompt(item["question"], item["contexts"]) for item in batch]
        schemas = [answer_schema(item["contexts"]) for item in batch]
        outputs = generator.generate(prompts, schemas)
        for item, raw in zip(batch, outputs):
            answer, cid = parse_answer(raw)
            preds.append({"q_id": item["q_id"], "answer": answer, "chunk": cid})
        save_jsonl(PRED_PATH, preds)
        print("[phaseB] gen", len(preds), "/", len(e2e_inputs))
        _free()

    # build proxy_rows-like for metrics if needed
    proxy_like = [
        {"q_id": x["q_id"], "question": x["question"], "answers": x.get("answers") or []}
        for x in e2e_inputs
    ]
    e2e = evaluate_e2e(proxy_like, preds, get_chunks_fn=None)
    # chunk metric via contexts saved in inputs
    chunk_ok = both = soft = em = 0
    from proxy_eval import soft_answer_match, exact_match, answer_in_text
    by_id = {p["q_id"]: p for p in preds}
    ctx_by = {x["q_id"]: x for x in e2e_inputs}
    n = 0
    for x in e2e_inputs:
        n += 1
        pred = by_id[x["q_id"]]
        answers = x.get("answers") or []
        ok_em = exact_match(pred.get("answer"), answers)
        ok_soft = soft_answer_match(pred.get("answer"), answers)
        ok_chunk = False
        cid = pred.get("chunk")
        for c in x["contexts"]:
            if c["chunk_id"] == cid:
                blob = c.get("title", "") + "\n" + c.get("text", "")
                ok_chunk = any(answer_in_text(a, blob) for a in answers)
                break
        em += int(ok_em)
        soft += int(ok_soft)
        chunk_ok += int(ok_chunk)
        both += int(ok_soft and ok_chunk)
    e2e = {
        "n": float(n),
        "answer_em": em / max(n, 1),
        "answer_soft": soft / max(n, 1),
        "chunk_contains_answer": chunk_ok / max(n, 1),
        "both_soft_and_chunk": both / max(n, 1),
    }
    print(json.dumps(e2e, ensure_ascii=False, indent=2))
    lb_path = os.path.join(PROXY_WORK, "proxy", "proxy_leaderboard.jsonl")
    append_leaderboard(lb_path, {
        "time": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "kind": "e2e",
        "run_id": RUN_ID,
        "note": "two-phase: contexts before vLLM, generate-only after",
        "metrics": e2e,
    })
    print("[phaseB] DONE")

else:
    raise ValueError("PHASE must be 'A' or 'B'")
