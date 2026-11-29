# Colab 実行チェックリスト

## Score climb（現在の主経路）

Phase notebooks を使う（`PHASE_NOTEBOOKS.md` / `SCORE_CLIMB_COLAB.md`）。

| Run | Score |
|---|---|
| Phase3 `e7_twohop_sft` + base Qwen | **~0.303**（凍結用） |
| v3b SFT | **0.169** — 破棄 |
| Phase4 `e8_title_twohop_sft` | 次の提出候補（decode gate 通過後のみ） |

Upload 最新 `scripts/` + `phase4_score_climb.ipynb`。Fresh runtime。同一 base030 の再提出はしない。

## 事前準備

1. Hugging Face で [`bumbuboon/llm-course-final-2026`](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) の利用条件に同意
2. Read トークンを作成し、Colab シークレットに `HF_READ_TOKEN` を追加（ノートブックアクセス ON）
3. ランタイム: **T4 GPU** + バージョン **2026.07**
4. Phase notebook と `scripts/` を Colab / Drive に置く（`rag_baseline.ipynb` は参照用）

## 提出ログ

| Run | 設定 | Score |
|---|---|---|
| E1 `e1_hybrid_ruri_rerank` | bm25+ruri+bge+qwen + Ruri rerank + temp0.2 | **0.28239** |
| E4 `e4_multiquery_heuristic` | E1 + multi-query + CONTEXT_TOP_K=8 + RERANK_CANDIDATES=75 | **0.28904** |
| Phase3 `e7_twohop_sft` | 2-hop + base Qwen | **~0.303** |
| v3b | broken SFT | **0.169** |

## E4 — 次に実行（マルチクエリ）

notebook デフォルトは更新済み:

- `RUN_ID = "e4_multiquery_heuristic"`
- `USE_MULTI_QUERY = True`（`[step5.2]`）
- `CONTEXT_TOP_K = 8`
- `RERANK_CANDIDATES = 75`
- 検索は E1 と同じ hybrid + Ruri rerank

### 実行順

1. 更新済み `rag_baseline.ipynb` と `scripts/multi_query_retrieve.py` を Colab に反映
2. `[step0.1]` が未実施なら実行 → **セッション再起動**
3. `[step1.1 config]` から順に実行
4. `[step5.2]` で `[multi-query] enabled` と出ることを確認（import 失敗なら `sys.path` を修正）
5. 提出: `LLM講座最終コンペ_work/e4_multiquery_heuristic/submission.json`

### scripts の置き場所（どれか）

- `/content/drive/MyDrive/LLM2/scripts/`
- `/content/LLM2/scripts/`

## E4 のあと

1. 代理評価（`scripts/proxy_eval.py`）で Recall@10
2. E2: `CONTEXT_TOP_K` / `RERANK_CANDIDATES` / `RERANKER_NAME=bge` を1つずつ
3. 頭打ちなら E5（2-hop）または E6（リランカー FT）

## Phase 0 — 代理評価（今すぐ・提出しない）

ルール上OK（許可データの評価・HP調整。コンペ問題は使わない）。

1. `rag_baseline.ipynb` を Step5（`retrieve()`）まで実行  
2. 同じランタイムで **`proxy_eval_harness.ipynb`** を実行  
3. 成果物:
   - `.../proxy/jemhop_dev_filtered.jsonl`
   - `.../proxy/jsquad_valid_filtered.jsonl`
   - `.../proxy/proxy_leaderboard.jsonl` ← 内部LB

E2Eまで見る場合は generator 起動後に harness の `RUN_E2E=True`。
