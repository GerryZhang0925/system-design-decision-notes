# Reference — LLM2 final competition

## Score log (approximate)
- E1 hybrid+rerank: ~0.282
- E4 multi-query: ~0.289
- Phase1–3 / e7 base Qwen: ~0.303–0.304
- v3b `lora_full` SFT: **0.169** (rewrote 216/301) — discard
- Proxy retrieval R@10: correlates with LB better than answer-EM (Slack 0.54)
- Top LB ~0.54–0.84 (moving); path = title 2-hop + matching answer SFT

## Anti-patterns (from classmate Slack + experience)
- Comparison-only synthetic QA → can hurt
- Change retrieval shape without matching SFT contexts
- Submit CONTEXT_TOP_K / RRF_K micro-sweeps
- Run BM25 reload + vLLM + full retrieve together on Colab RAM
- Use competition questions for anything except blind inference
- `lora_full` mega-runs without sample-decode gate
- Extra dense embeds; prompt-rule stacking; trusting answer-proxy alone
- Resubmitting identical base regen

## Allowed model IDs (baseline)
- Encoders: `cl-nagoya/ruri-v3-310m`, `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`
- Rerankers: `cl-nagoya/ruri-v3-reranker-310m`, `BAAI/bge-reranker-v2-m3`, `Qwen/Qwen3-Reranker-0.6B`
- LLM: `Qwen/Qwen3.5-0.8B` (+ fine-tunes of it)
