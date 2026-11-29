# Colab 切断からの再開手順

セッションが落ちても、**Drive に残した中間結果**から続きを実行できます。

## 何が保存されるか

| 成果物 | パス | 効果 |
|---|---|---|
| dense 検索 | `{WORK_DIR}/cache/dense_*/dense_results.json.gz` | Step4 の再計算をスキップ（不足分だけ追加） |
| 検索+リランク | `{WORK_DIR}/{RUN_ID}/generation_inputs.json` | Step6 をスキップ |
| 生成の途中 | `{WORK_DIR}/{RUN_ID}/submission.json` | Step8 は未回答分だけ生成 |
| 代理評価 | `{WORK_DIR}/proxy/*.jsonl` | フィルタ済み代理セットを再利用 |

`WORK_DIR` 例: `/content/drive/MyDrive/LLM講座最終コンペ_work`

## 再接続後の最短手順

1. 新しいランタイムで **T4 / 2026.07** を選ぶ  
2. Drive をマウント（notebook の storage セル）  
3. **同じ** `RUN_ID`・同じ検索設定で `[step1.1 config]` を実行  
4. Step0 が必要なら install → **セッション再起動** → Step1 から  
5. いつも通り上から実行  
   - dense: `cache hit` と出れば再計算ほぼなし  
   - retrieval: `検索キャッシュを再利用` なら Step6 完了扱い  
   - generation: `done=N pending=M` なら続きから  

## 強制やり直し

該当セル内のフラグ:

- `FORCE_REBUILD_DENSE = True`
- `FORCE_REBUILD_RETRIEVAL = True`
- `RESUME_GENERATION = False`（submission を最初から）

設定を変えた（retriever / rerank / multi-query など）場合はキャッシュキーが変わるので、自動的に別キャッシュになります。

## まだ再実行が必要なもの（避けられない）

切断のたびに GPU 上のモデルは消えます。

- vLLM / リランカー / エンコーダの **ロード**
- インデックスの **ローカル再取得**（HF snapshot。Drive にコピーする運用も可）
- Sudachi / BM25 オブジェクトの再構築（インデックスファイル自体はディスクにあれば速い）

つまり「数時間の dense+retrieval+生成」は短縮できますが、「環境セットアップ数十分」は残ります。

## 追加の安定化 Tips

1. Colab Pro や短いアイドルで落ちにくい環境を使う  
2. 長いセルの前に Drive 書き込みがあることを確認（本 notebook は 10問ごとに `generation_inputs` を保存）  
3. `scripts/` も Drive に置き、再接続後パスを合わせる  
4. 代理評価は提出と独立。`proxy/` が残っていれば再フィルタ不要  

## 実装

- `scripts/resume_cache.py`
- `rag_baseline.ipynb` の Step4 / Step6 / Step8 に組み込み済み
