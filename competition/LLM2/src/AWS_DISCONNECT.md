# AWS 接続切れでもジョブを止めない

ブラウザや SSH / Cursor が切れても、**マシン上のプロセスは tmux の中なら生き続けます。**  
切れやすいのは「接続」であって、正しく起動した Jupyter / 学習ジョブではありません。

## すぐにやること（推奨セット）

### 1. SSH keepalive（切れにくくする）

インスタンス上で:

```bash
cd ~/LLM2
bash scripts/setup_ssh_keepalive.sh
```

ノートPC側の接続例:

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=120 \
    -L 8888:127.0.0.1:8888 ubuntu@YOUR_AWS_HOST
```

### 2. Jupyter を tmux で起動（切断耐性）

```bash
cd ~/LLM2
bash scripts/start_jupyter_tmux.sh
# ログから token URL を確認
grep -a http ~/LLM2/logs/jupyter_8888.log | tail -5
```

あとはトンネル先 `http://127.0.0.1:8888` を開く。

| 操作 | コマンド |
|---|---|
| 状態確認 | `tmux ls` |
| 再接続 | `tmux attach -t jupyter_rag` |
| 離脱（止めない） | `Ctrl-b` → `d` |
| ログ | `tail -f ~/LLM2/logs/jupyter_8888.log` |

**重要:** いま動いている Jupyter が tmux 外なら、一度止めて上のスクリプトで起動し直す。

### 3. 長いセルは Drive/ローカルに保存済みキャッシュと併用

既に入れてある再開キャッシュ（`scripts/resume_cache.py`）:

- dense → `WORK_DIR/cache/...`
- retrieval → `{RUN_ID}/generation_inputs.json`
- generation → `{RUN_ID}/submission.json` の続きから

接続が切れても **カーネルが生きていれば** そのまま進む。  
カーネルまで死んだら、同じ `RUN_ID` で notebook を上から再実行すればキャッシュで再開。

## 長時間バッチを完全ヘッドレスで回す

ノートを開かず実行する例:

```bash
cd ~/LLM2
./scripts/run_in_tmux.sh rag_exec \
  'jupyter nbconvert --to notebook --execute rag_baseline.ipynb \
   --ExecutePreprocessor.timeout=-1 \
   --output rag_baseline_executed.ipynb'
```

（セルに対話入力や Colab 専用 UI がある場合は、その部分をスクリプト化する必要あり）

## 切り分け

| 症状 | 意味 | 対策 |
|---|---|---|
| ブラウザだけ切れる / 再接続で変数が残る | Jupyter は生存 | tmux Jupyter + keepalive |
| 再接続するとカーネル死・変数消失 | プロセスごと落ちた | Jupyter を tmux で起動し直す + resume cache |
| SSH 自体が数時間つながる | ネットワーク/VPN/セキュリティ | ServerAlive + 会社VPN見直し；ジョブは必ず tmux |
| インスタンスが止まる | AWS stop/spot/idle | インスタンス設定確認（自動停止の有無） |

## Cursor から触っている場合

Cursor のリモート接続が切れても、**tmux 内の Jupyter は継続**します。  
戻ったら `tmux attach` か、SSH トンネルを張り直してブラウザで notebook を開けば続きが見えます。
