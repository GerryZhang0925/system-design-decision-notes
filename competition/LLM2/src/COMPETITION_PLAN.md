# LLM講座2 2026 最終課題コンペ — 最高点狙い計画

最終更新: 2026-11-12

> **提出上限50 / 首位0.70598** を踏まえた勝ち筋は [`STRATEGY_TO_WIN.md`](STRATEGY_TO_WIN.md) を正とする。  
> HPスイープのLB提出は禁止。マイルストーン提出のみ。

## 1. 競技の要点

| 項目 | 内容 |
|---|---|
| タスク | 日本語 Wikipedia チャンク（約100万件 / 49,043記事）から根拠を検索し、短答301問に答える |
| 提出 | `submission.json`: `q_id` / `answer` / `chunk` |
| ベースライン | Ruri 単体・リランカーなし → `Qwen/Qwen3.5-0.8B`（vLLM・JSONスキーマ制約） |
| 環境 | Google Colab（T4 GPU、ランタイム 2026.07） |
| データ | `bumbuboon/llm-course-final-2026` |

**重要:** 問題は「複数の記事を参照して答えられる」設問。単一ホップ top-10 だけでは上位に届きにくい。

### 動かせるレバー / 動かせない制約

**可**

- 検索パラメータ・ハイブリッド・マルチクエリ・エージェンティックサーチ・リランカー
- 指定エンコーダ / リランカー / LLM の追加学習
- 推論パラメータ・プロンプト
- 許可リスト内データセットでの学習・代理評価
- Qwen3.5-0.8B による合成データ

**不可**

- チャンク改変、外部 API、リスト外の深層学習モデル
- 問題の閲覧・解析を学習 / HP調整 / モデル選択に使うこと
- 生成側でモデル・プロンプト・推論パラメータ以外の改変
- 提出 JSON 形式の改変（標準コードの出力を使う）

許可モデル: `ruri-v3-310m` / `bge-m3` / `Qwen3-Embedding-0.6B` / 対応リランカー3種 / `Qwen3.5-0.8B` のみ。

---

## 2. スコア仮説

採点スクリプトは非公開だが、提出が `answer` + `chunk` のため、少なくとも次を同時最適化する。

1. **回答文字列の正しさ**（正規化 exact / soft match 想定）
2. **根拠 chunk_id の正しさ**（または answer とセットで要求）

実務上の最適化順:

`金チャンクの Recall@K` → `リランク後 Precision@K` → `短答抽出の忠実性`

問題をチューニングに使えないため、**配布コーパスに揃えた代理評価セット**で意思決定する。

---

## 3. フェーズ計画

### Phase 0 — 基盤 & 代理評価（着手中）

- [x] リポジトリ内資料の整理と本計画書の作成
- [x] 代理評価スクリプト `scripts/proxy_eval.py` 作成
- [x] Colab 手順 `COLAB_RUNBOOK.md` 作成
- [ ] Colab: T4 + 2026.07、`HF_READ_TOKEN`、Drive 作業フォルダ（**ユーザー作業**）
- [x] 代理評価ハーネス作成（`proxy_eval_harness.ipynb` + `scripts/proxy_eval.py`）
- [ ] 代理 QA 構築を **Colab で実行**（ユーザー）
  - JEMHopQA dev + JSQuAD valid、機械的コーパスフィルタ
- [ ] E1 / 次構成の代理メトリクスを `proxy_leaderboard.jsonl` に記録
- [ ] `questions.json` は提出実行以外で中身を分析しない

### Phase 1 — 高ROIな設定改善（コード側は適用済み → Colab 実行待ち）

| ID | 実験 | 第一候補 | 状態 |
|---|---|---|---|
| E1 | ハイブリッド + リランク | `RETRIEVERS=["bm25","ruri","bge","qwen"]`, `USE_RERANKER=True`, `RERANKER_NAME="ruri"` | notebook に適用済み |
| E2 | 候補数スイープ | `RERANK_CANDIDATES` 50–100、`CONTEXT_TOP_K` 5/8/10/12、`RRF_K` 20–60 | 未 |
| E3 | 生成安定化 | `temperature` 0.2、短答強制プロンプト | notebook に適用済み（E1同梱） |

各実験は `RUN_ID` を分け、`retrieval_config.json` / `generation_config.json` を残す。

### Phase 2 — マルチホップ検索（上位必須）

| ID | 実験 | 内容 |
|---|---|---|
| E4 | マルチクエリ | 0.8B で 2–4 クエリ生成 → 各検索 → RRF → リランク |
| E5 | 2-hop agentic | Retrieve₁ → エンティティ抽出 → Retrieve₂ → 統合 → 最終回答 |
| E5b | 棄却時リトライ | abstain / 根拠不一致ならクエリ書き換え再検索 1 回 |

検索側コードは変更可。生成側はプロンプト・推論パラメータ中心。

### Phase 3 — 追加学習（頭打ち後）

優先順（T4 時間あたりの期待 ROI）:

1. **リランカー FT**（E6）— 再インデックス不要
2. **LLM SFT**（E7）— RAG JSON `{answer, chunk_id}` + unanswerable
3. **エンコーダ FT + 全チャンク再埋め込み**（E8）— 最も重いので最後

学習データ: コーパスフィルタ済み JEMHopQA / JSQuAD / JaQuAD 中心。`auto-wiki-qa` は小サブセットのみ。cl-nagoya の ruri 系はライセンス確認後。

### Phase 4 — 提出・表彰

- こまめに提出（修了判定は全提出の最高点）
- 優秀賞用にアブレーション表を残す
- Slack で代理評価レシピ等を共有（コントリビューション賞）

---

## 4. 実験キュー（優先順）

```
E1  bm25+ruri+bge+qwen + Ruri rerank + 安定化プロンプト/低温度  ✅ 0.28239
E4  マルチクエリ RRF（ヒューリスティック）                      ← 次に提出
E2  CONTEXT_TOP_K / RERANK_CANDIDATES / RRF_K / reranker=bge
E5  2-hop agentic retrieve
E6  リランカー fine-tune 差し込み
E7  LLM SFT（必要なら）
E8  エンコーダ FT + 再インデックス（最後）
```

E3（プロンプト）は E1 に同梱済み。追加アブレーションは E4 後でよい。

---

## 5. 最終システム像

```
BM25 + 複数 dense
  → マルチクエリ / 2-hop 拡張
  → （可能なら FT）リランカー
  → 5–10 contexts
  → （prompt 強化 or FT）Qwen3.5-0.8B + JSON制約 + 低温度
```

意思決定はすべて **コーパス整合の代理マルチホップ QA** 上で行う。

---

## 6. 実行ログ

| 日付 | 内容 | 結果 |
|---|---|---|
| 2026-11-11 | 計画書作成 | 完了 |
| 2026-11-11 | `rag_baseline.ipynb` に E1 設定（hybrid+rerank）と低温度プロンプトを適用 | 完了 |
| 2026-11-11 | `scripts/proxy_eval.py` / `scripts/multi_query_retrieve.py` / `COLAB_RUNBOOK.md` 追加 | 完了 |
| 2026-11-11 | notebook に E4 マルチクエリ任意セルを追加（デフォルト OFF） | 完了 |
| 2026-11-12 | **E1 提出** `e1_hybrid_ruri_rerank` | **score = 0.28239** |
| next | E4 マルチクエリ ON（ヒューリスティック）→ 提出。並行で代理評価 + E2 スイープ | 進行中 |

---

## 7. 関連ファイル

| ファイル | 役割 |
|---|---|
| `rag_baseline.ipynb` | 運営配布ベースライン（提出生成の本体） |
| `patches/e1_config_overrides.py` | E1 推奨設定（ノートブックへ貼り付け） |
| `scripts/proxy_eval.py` | 代理評価データ構築・メトリクス（Colab 想定） |
| `COLAB_RUNBOOK.md` | Colab での手順チェックリスト |
| `最終課題コンペ_説明資料.pdf` | 公式説明 |
| `使用可能データセット一覧.pdf` | 学習可能データ一覧 |
