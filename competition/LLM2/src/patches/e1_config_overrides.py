"""E1 recommended overrides for rag_baseline.ipynb.

Paste these values into [step1.1 config] and [step7.1 generation-config],
or confirm they already match the patched notebook defaults.
"""

# --- [step1.1 config] ---
RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]
RUN_ID = "e1_hybrid_ruri_rerank"
USE_RERANKER = True
RERANKER_NAME = "ruri"
FUSION = "rrf"
RRF_K = 60
FUSED_TOP_K = 100
RERANK_CANDIDATES = 50
CONTEXT_TOP_K = 10
BM25_TOP_K = 100
RURI_TOP_K = 100
BGE_TOP_K = 100
QWEN_TOP_K = 100

# Disk/time fallback (E1b):
# RETRIEVERS = ["bm25", "ruri", "bge"]

# --- [step7.1 generation-config] ---
GENERATOR_OVERRIDES = {
    "max_new_tokens": 256,  # short answers; keep headroom but avoid long ramble
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.05,
    "enable_thinking": False,
    "use_structured_outputs": True,
}

ANSWER_PROMPT_TEMPLATE = (
    "次の資料だけを根拠に質問に答えてください。"
    "回答は資料中に書かれている短い語句・固有名・日付・数値などに限定し、"
    "説明文や前置きは付けないでください。"
    "答えが資料から確定できない場合は answer を「資料からは特定できません」、"
    "chunk_id を null にしてください。\n"
    "JSONだけを返してください。キーは answer と chunk_id の2つです。"
    "chunk_id は、回答文字列が含まれる（または最も直接的に根拠となる）資料の"
    "chunk_id（整数）を1つだけ選んでください。\n"
    '形式: {{"answer":"回答文字列","chunk_id":整数}}\n\n'
    "資料:\n{context_text}\n\n質問: {question}"
)
