"""
Sample-decode gate: compare base Qwen vs LoRA/merged on the same prompts.

Reject candidates that show v3b failure mode (longer spans / entity swaps)
before burning an LB submit.

Example:
  python sample_decode_gate.py \\
    --chat /path/to/val_chat.jsonl \\
    --adapter_dir /path/to/v4_qwen35_lora \\
    --n 40
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def load_chat(path: str, n: int) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def _apply_chat(tokenizer, user: str) -> str:
    if not getattr(tokenizer, "chat_template", None):
        return user + "\n"
    messages = [{"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _generate(model, tokenizer, user: str, max_new_tokens: int = 128) -> str:
    prompt = _apply_chat(tokenizer, user)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def _parse_answer(raw: str) -> Tuple[Optional[str], Optional[Any]]:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj.get("answer"), obj.get("chunk_id")
    except Exception:
        pass
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        try:
            return json.loads('"' + m.group(1) + '"'), None
        except Exception:
            return m.group(1), None
    return raw[:80] if raw else None, None


def _load_base(tokenizer):
    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            revision=BASE_REVISION,
            dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            revision=BASE_REVISION,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model


def run_gate(
    *,
    chat_path: str,
    adapter_dir: Optional[str] = None,
    merged_dir: Optional[str] = None,
    n: int = 40,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    rows = load_chat(chat_path, n)
    if not rows:
        raise SystemExit(f"no rows in {chat_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[decode_gate] loading base...")
    base = _load_base(tokenizer)

    print("[decode_gate] loading candidate...")
    if merged_dir:
        try:
            cand = AutoModelForCausalLM.from_pretrained(
                merged_dir, dtype=torch.float16, device_map="auto", trust_remote_code=True
            )
        except TypeError:
            cand = AutoModelForCausalLM.from_pretrained(
                merged_dir, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
            )
    elif adapter_dir:
        cand = PeftModel.from_pretrained(base, adapter_dir)
    else:
        raise ValueError("pass adapter_dir or merged_dir")
    cand.eval()

    longer = 0
    changed = 0
    base_lens = []
    cand_lens = []
    samples = []

    for i, row in enumerate(rows):
        msgs = row.get("messages") or []
        user = msgs[0]["content"] if msgs else row.get("prompt") or ""
        gold = ""
        if len(msgs) > 1:
            gold = msgs[1].get("content") or ""
        if isinstance(cand, PeftModel):
            with cand.disable_adapter():
                b_raw = _generate(cand, tokenizer, user, max_new_tokens)
            c_raw = _generate(cand, tokenizer, user, max_new_tokens)
        else:
            b_raw = _generate(base, tokenizer, user, max_new_tokens)
            c_raw = _generate(cand, tokenizer, user, max_new_tokens)

        b_ans, _ = _parse_answer(b_raw)
        c_ans, _ = _parse_answer(c_raw)
        b_s = (b_ans or "") if isinstance(b_ans, str) else str(b_ans or "")
        c_s = (c_ans or "") if isinstance(c_ans, str) else str(c_ans or "")
        base_lens.append(len(b_s))
        cand_lens.append(len(c_s))
        if c_s != b_s:
            changed += 1
        if len(c_s) > len(b_s) + 8:
            longer += 1
        if i < 8:
            samples.append({"gold": gold[:120], "base": b_s[:120], "cand": c_s[:120]})
            print(f"--- [{i}]")
            print("gold:", gold[:120])
            print("base:", b_s[:120])
            print("cand:", c_s[:120])

    n_eff = max(len(rows), 1)
    mean_b = sum(base_lens) / n_eff
    mean_c = sum(cand_lens) / n_eff
    report = {
        "n": len(rows),
        "changed_frac": changed / n_eff,
        "longer_frac": longer / n_eff,
        "mean_len_base": mean_b,
        "mean_len_cand": mean_c,
        "reject_hint": bool(longer / n_eff > 0.35 or mean_c > mean_b * 1.4),
        "samples": samples,
    }
    print("[decode_gate]", {k: report[k] for k in report if k != "samples"})
    if report["reject_hint"]:
        print(
            "[decode_gate] REJECT HINT: candidate answers look longer/rewritten "
            "(v3b failure mode). Do NOT submit; retrain milder."
        )
    else:
        print("[decode_gate] OK-ish vs length collapse heuristic; still check samples manually.")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", required=True)
    ap.add_argument("--adapter_dir", default="")
    ap.add_argument("--merged_dir", default="")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    args = ap.parse_args()
    run_gate(
        chat_path=args.chat,
        adapter_dir=args.adapter_dir or None,
        merged_dir=args.merged_dir or None,
        n=args.n,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
