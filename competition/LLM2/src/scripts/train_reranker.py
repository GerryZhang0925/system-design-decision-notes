"""
Mild reranker fine-tune for cl-nagoya/ruri-v3-reranker-310m (allowlisted).

Positives: (question, chunk) where chunk text contains a gold answer string.
Hard negatives: top retrieved chunks that do NOT contain any gold answer.
Avoid synthetic-only sets (classmate: synth reranker FT did not help).

Example:
  python train_reranker.py \\
    --pairs_jsonl /content/drive/.../sft/v4_rerank/pairs.jsonl \\
    --out_dir /content/drive/.../sft/v4_rerank_model \\
    --max_steps 400
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL = "cl-nagoya/ruri-v3-reranker-310m"
DEFAULT_REVISION = "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"


def save_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def answer_in_text(answer: str, text: str) -> bool:
    a = (answer or "").strip()
    if not a:
        return False
    return a in (text or "")


def build_rerank_pairs_from_sft_raw(
    train_raw_jsonl: str,
    *,
    out_jsonl: str,
    max_neg_per_pos: int = 3,
    seed: int = 42,
) -> str:
    """
    Build binary pairs from answer-SFT raw rows (contexts already from prod retrieve).

    Each answerable row → 1 positive (gold-containing chunk) + up to N negatives
    from the same context list that miss all gold answers.
    """
    rows = load_jsonl(train_raw_jsonl)
    rng = random.Random(seed)
    pairs: List[dict] = []
    for r in rows:
        if r.get("kind") != "answerable":
            continue
        q = r.get("question") or ""
        ctxs = r.get("contexts") or []
        answers = []
        tgt = r.get("target") or {}
        if isinstance(tgt, dict) and tgt.get("answer"):
            answers = [str(tgt["answer"])]
        # also accept matched from meta-less rows
        pos_ctx = []
        neg_ctx = []
        for c in ctxs:
            blob = f'{c.get("title") or ""}\n{c.get("text") or ""}'
            if any(answer_in_text(a, blob) for a in answers):
                pos_ctx.append(c)
            else:
                neg_ctx.append(c)
        if not pos_ctx:
            continue
        pc = pos_ctx[0]
        pairs.append(
            {
                "question": q,
                "passage": f'{pc.get("title") or ""}\n{pc.get("text") or ""}',
                "label": 1,
            }
        )
        rng.shuffle(neg_ctx)
        for c in neg_ctx[:max_neg_per_pos]:
            pairs.append(
                {
                    "question": q,
                    "passage": f'{c.get("title") or ""}\n{c.get("text") or ""}',
                    "label": 0,
                }
            )
    rng.shuffle(pairs)
    save_jsonl(out_jsonl, pairs)
    print(f"[rerank_data] wrote {out_jsonl} n={len(pairs)}")
    return out_jsonl


class RerankPairDataset(Dataset):
    def __init__(self, rows: Sequence[dict], tokenizer, max_length: int = 512):
        self.rows = list(rows)
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.rows[idx]
        enc = self.tok(
            r["question"],
            r["passage"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(r["label"]), dtype=torch.long)
        return item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_jsonl", default="")
    ap.add_argument("--from_sft_raw", default="", help="Optional: build pairs from train_raw.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pairs_path = args.pairs_jsonl
    if args.from_sft_raw:
        pairs_path = os.path.join(args.out_dir, "pairs.jsonl")
        build_rerank_pairs_from_sft_raw(args.from_sft_raw, out_jsonl=pairs_path, seed=args.seed)
    if not pairs_path or not os.path.isfile(pairs_path):
        raise SystemExit("need --pairs_jsonl or --from_sft_raw")

    rows = load_jsonl(pairs_path)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_val = max(32, len(rows) // 20)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    tok = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=args.revision,
        num_labels=1,
        trust_remote_code=True,
    )

    train_ds = RerankPairDataset(train_rows, tok, max_length=args.max_length)
    val_ds = RerankPairDataset(val_rows, tok, max_length=args.max_length)

    kwargs = dict(
        output_dir=args.out_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
    )
    try:
        targs = TrainingArguments(eval_strategy="steps", **kwargs)
    except TypeError:
        targs = TrainingArguments(evaluation_strategy="steps", **kwargs)

    try:
        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tok,
        )
    except TypeError:
        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=tok,
        )
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)
    print("saved reranker to", args.out_dir)


if __name__ == "__main__":
    main()
