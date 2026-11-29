"""
LoRA SFT for Qwen/Qwen3.5-0.8B on RAG JSON answers.

Allowed: fine-tune the competition LLM only.
Run on Google Colab (T4).

Example:
  python train_sft_lora.py \
    --train_chat /content/drive/MyDrive/LLM講座最終コンペ_work/sft/train_chat.jsonl \
    --val_chat   /content/drive/MyDrive/LLM講座最終コンペ_work/sft/val_chat.jsonl \
    --out_dir    /content/drive/MyDrive/LLM講座最終コンペ_work/sft/qwen35_lora
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def load_chat_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _apply_chat_template(tokenizer, user: str) -> str:
    """Compatible with older/newer transformers chat templates."""
    if not getattr(tokenizer, "chat_template", None):
        return user + "\n"
    messages = [{"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            return user + "\n"


def format_example(
    tokenizer, messages: List[dict], max_length: int = 2048
) -> Dict[str, Any]:
    """
    Train on assistant tokens only.
    messages: [user, assistant]
    """
    user, assistant = messages[0]["content"], messages[1]["content"]
    prompt = _apply_chat_template(tokenizer, user)
    full = prompt + assistant
    tok_full = tokenizer(
        full, truncation=True, max_length=max_length, add_special_tokens=False
    )
    tok_prompt = tokenizer(
        prompt, truncation=True, max_length=max_length, add_special_tokens=False
    )
    input_ids = tok_full["input_ids"]
    labels = list(input_ids)
    plen = min(len(tok_prompt["input_ids"]), len(labels))
    labels[:plen] = [-100] * plen
    # Ensure at least one supervised token
    if all(x == -100 for x in labels) and input_ids:
        labels[-1] = input_ids[-1]
    return {
        "input_ids": input_ids,
        "attention_mask": tok_full["attention_mask"],
        "labels": labels,
    }


@dataclass
class Collator:
    tokenizer: Any
    collator: Any

    def __call__(self, features):
        return self.collator(features)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_chat", required=True)
    ap.add_argument("--val_chat", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument(
        "--num_train_epochs",
        type=float,
        default=0.0,
        help="If >0, train for this many epochs instead of --max_steps (Slack: ~2 epochs).",
    )
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument(
        "--max_length",
        type=int,
        default=1536,
        help="Max sequence length (T4-safe default 1536; was 4096 and OOMed)",
    )
    ap.add_argument(
        "--lora_attn_only",
        action="store_true",
        default=True,
        help="LoRA on q/k/v/o only (default; lower VRAM)",
    )
    ap.add_argument(
        "--lora_full",
        action="store_true",
        help="Also LoRA MLP gate/up/down (more VRAM)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint under --out_dir if present",
    )
    ap.add_argument(
        "--init_adapter",
        default="",
        help="Continue training from an existing LoRA adapter dir (lower-LR 2nd pass)",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"[train] cuda free={free/1e9:.2f}G / total={total/1e9:.2f}G")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Prefer dtype= on newer transformers; avoid device_map with Trainer (extra mem)
    load_kwargs = dict(
        revision=BASE_REVISION,
        trust_remote_code=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, dtype=torch.float16, **load_kwargs
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.float16, **load_kwargs
        )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if args.init_adapter:
        print(f"[train] continue from adapter: {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        model.print_trainable_parameters()
    else:
        if args.lora_full:
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        else:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        print(f"[train] max_length={args.max_length} target_modules={target_modules}")
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target_modules,
        )
        try:
            model = get_peft_model(model, lora)
        except ValueError as e:
            print("[train] default target_modules failed:", e)
            print("[train] falling back to target_modules='all-linear'")
            lora = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules="all-linear",
            )
            model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    print(f"[train] max_length={args.max_length}")

    train_rows = load_chat_jsonl(args.train_chat)
    val_rows = load_chat_jsonl(args.val_chat)
    print(f"[train] tokenizing train={len(train_rows)} val={len(val_rows)} (no step logs yet)")
    train_feats = []
    for i, r in enumerate(train_rows):
        train_feats.append(
            format_example(tokenizer, r["messages"], max_length=args.max_length)
        )
        if (i + 1) % 200 == 0 or (i + 1) == len(train_rows):
            print(f"[train] tokenize train {i+1}/{len(train_rows)}", flush=True)
    val_feats = [
        format_example(tokenizer, r["messages"], max_length=args.max_length)
        for r in val_rows
    ]
    print("[train] tokenization done; starting Trainer", flush=True)
    train_ds = Dataset.from_list(train_feats)
    val_ds = Dataset.from_list(val_feats)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, return_tensors="pt"
    )

    # transformers version compatibility: eval_strategy vs evaluation_strategy
    ta_kwargs = dict(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        fp16=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
    )
    if args.num_train_epochs and args.num_train_epochs > 0:
        ta_kwargs["num_train_epochs"] = float(args.num_train_epochs)
        print(f"[train] using num_train_epochs={args.num_train_epochs} (ignoring max_steps)")
    else:
        ta_kwargs["max_steps"] = int(args.max_steps)
    try:
        targs = TrainingArguments(eval_strategy="steps", **ta_kwargs)
    except TypeError:
        targs = TrainingArguments(evaluation_strategy="steps", **ta_kwargs)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    # Resume if requested and a checkpoint-* folder exists under out_dir
    resume_arg = None
    if args.resume:
        # True => HuggingFace Trainer picks the latest checkpoint-* automatically
        ckpts = [
            d
            for d in os.listdir(args.out_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(args.out_dir, d))
        ]
        if ckpts:
            resume_arg = True
            print("[train] resume_from_checkpoint=True ; found:", sorted(ckpts))
        else:
            print("[train] --resume set but no checkpoint-* found; training from scratch")

    trainer.train(resume_from_checkpoint=resume_arg)
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    # Save a small card for HF upload / inference wiring
    with open(os.path.join(args.out_dir, "SFT_README.md"), "w", encoding="utf-8") as f:
        f.write(
            "# Qwen3.5-0.8B LoRA SFT (LLM講座2 2026 final)\n\n"
            f"- Base: `{BASE_MODEL}` revision `{BASE_REVISION}`\n"
            "- Task: RAG short-answer JSON {answer, chunk_id}\n"
            "- Data: allowed datasets only (JEMHopQA / JSQuAD), mechanically filtered\n"
            "- Do not use competition questions for training\n"
        )
    print("saved", args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
