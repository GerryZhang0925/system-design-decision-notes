# [proxy3] E2E on proxy — generator 起動後用（BM25再構築・リランクなし）
# Step7.2 はメモリ確保のため bm25=None / reranker=None にする。
# そのためここで retrieve() をそのまま呼ぶと BM25 が死んでいる。
if globals().get("SKIP_PROXY_EVAL"):
    print("[proxy3] skipped")
else:
    RUN_E2E = True  # generator 起動後に実行するセルなのでデフォルト True。まだなら False

    if not RUN_E2E:
        print("E2E skipped (set RUN_E2E=True after generator start)")
    else:
        assert "generator" in globals() and generator is not None, "先に [step7.2] で generator を起動"
        assert "answer_prompt" in globals() and "parse_answer" in globals() and "answer_schema" in globals()
        assert "proxy_rows" in globals() and proxy_rows, "先に proxy1 で proxy_rows を用意"

        # --- rebuild CPU BM25 if freed by step7.2 ---
        if "bm25" in RETRIEVERS and (globals().get("bm25") is None):
            print("[proxy3] rebuilding BM25 (freed before vLLM)...")
            bm25 = BM25(os.path.join(INDEX_ROOT, BM25_INDEX))
            SEARCHERS["bm25"] = lambda query, _bm25=bm25: _bm25.search(query)
            print("[proxy3] BM25 ready")

        def _ensure_dense(name, query):
            cache = DENSE_RESULTS.setdefault(name, {})
            if query not in cache:
                # encoder load may fight vLLM GPU — prefer cache hit from earlier proxy2
                print("[proxy3] dense miss, computing:", name, query[:40], "...")
                cache.update(search_dense_index(name, [query]))
            return cache[query]

        def retrieve_for_e2e(query: str):
            """vLLM 共存用: multi-queryなし・リランクなし（GPUは生成に譲る）"""
            results = {}
            for name in RETRIEVERS:
                if name == "bm25":
                    results[name] = SEARCHERS["bm25"](query)
                else:
                    results[name] = _ensure_dense(name, query)
            ranked = fuse(results)[: int(globals().get("CONTEXT_TOP_K", 8))]
            contexts = get_chunks(ranked)
            return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]

        # cache contexts on Drive so reconnect can skip retrieval
        e2e_inputs_path = os.path.join(PROXY_WORK, "proxy", f"proxy_e2e_inputs_{RUN_ID}.json")
        FORCE_REBUILD_E2E_INPUTS = False
        if (not FORCE_REBUILD_E2E_INPUTS) and os.path.isfile(e2e_inputs_path):
            e2e_inputs = json.load(open(e2e_inputs_path, encoding="utf-8"))
            print("[proxy3] loaded e2e inputs", len(e2e_inputs), e2e_inputs_path)
        else:
            e2e_inputs = []
            for i, row in enumerate(proxy_rows):
                e2e_inputs.append({
                    "q_id": row["q_id"],
                    "question": row["question"],
                    "answers": row["answers"],
                    "contexts": retrieve_for_e2e(row["question"]),
                })
                if (i + 1) % 10 == 0 or (i + 1) == len(proxy_rows):
                    write_json(e2e_inputs_path, e2e_inputs)
                    print("[proxy3] retrieve progress", i + 1, "/", len(proxy_rows))

        preds = []
        B = int(globals().get("GEN_BATCH_SIZE", 10))
        for start in range(0, len(e2e_inputs), B):
            batch = e2e_inputs[start:start + B]
            prompts = [answer_prompt(item["question"], item["contexts"]) for item in batch]
            schemas = [answer_schema(item["contexts"]) for item in batch]
            outputs = generator.generate(prompts, schemas)
            for item, raw in zip(batch, outputs):
                answer, cid = parse_answer(raw)
                preds.append({"q_id": item["q_id"], "answer": answer, "chunk": cid})
            print(f"[proxy_e2e] {len(preds)}/{len(e2e_inputs)}")

        e2e = evaluate_e2e(proxy_rows, preds, get_chunks_fn=get_chunks)
        print(json.dumps(e2e, ensure_ascii=False, indent=2))
        out_pred = os.path.join(PROXY_WORK, "proxy", f"proxy_preds_{RUN_ID}.jsonl")
        from proxy_eval import save_jsonl
        save_jsonl(out_pred, preds)
        lb_path = os.path.join(PROXY_WORK, "proxy", "proxy_leaderboard.jsonl")
        append_leaderboard(lb_path, {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kind": "e2e",
            "run_id": RUN_ID,
            "note": "retrieve_for_e2e: no multi-query, no reranker (vLLM coexistence)",
            "metrics": e2e,
        })
