# LLM講座2 2026 最終課題コンペ

最高点狙いの作業用リポジトリ。

## Start here

1. **[STRATEGY_TO_WIN.md](STRATEGY_TO_WIN.md)** — 提出50回制約下の1位奪取戦略（最重要）
2. **[COMPETITION_PLAN.md](COMPETITION_PLAN.md)** — 全体フェーズ
3. **[COLAB_RUNBOOK.md](COLAB_RUNBOOK.md)** — Colab 手順
4. **[COLAB_RESUME.md](COLAB_RESUME.md)** — セッション切断からの再開
5. **[AWS_DISCONNECT.md](AWS_DISCONNECT.md)** — AWS/SSH切断でもジョブを継続
6. **[rag_baseline.ipynb](rag_baseline.ipynb)** — 提出用パイプライン
7. **[sft_qwen_rag.ipynb](sft_qwen_rag.ipynb)** — Qwen3.5-0.8B LoRA SFT（本命）

## Supporting code

| Path | Purpose |
|---|---|
| `proxy_eval_harness.ipynb` | Colab用代理評価ノート（提出しない内部LB） |
| `scripts/proxy_eval.py` | JEMHopQA / JSQuAD のコーパスフィルタ＆メトリクス |
| `scripts/multi_query_retrieve.py` | マルチクエリ検索 |
| `patches/e1_config_overrides.py` | E1 設定の参照コピー |
| `STRATEGY_TO_WIN.md` | 提出50回制約下の1位戦略 |

## Current status

- Plan written
- E1 (hybrid retrieval + Ruri reranker + stable generation) applied to the notebook
- **Next:** run the notebook on Colab (T4 / 2026.07) and submit `submission.json`
