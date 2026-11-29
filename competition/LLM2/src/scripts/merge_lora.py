"""Merge LoRA adapter into base Qwen3.5-0.8B for vLLM inference."""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def _restore_base_config(out_dir: str) -> None:
    """
    Peft/transformers save can rewrite config as text-only (Qwen3_5TextConfig),
    which breaks vLLM Qwen3_5ForCausalLM (needs vision_config). Restore the
    full Hub config while keeping merged weights.
    """
    path = hf_hub_download(
        repo_id=BASE_MODEL,
        filename="config.json",
        revision=BASE_REVISION,
    )
    dst = os.path.join(out_dir, "config.json")
    shutil.copy2(path, dst)
    with open(dst, encoding="utf-8") as f:
        cfg = json.load(f)
    print(
        "[merge] restored base config.json ;"
        f" architectures={cfg.get('architectures')} ;"
        f" has vision_config={('vision_config' in cfg)}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    _restore_base_config(args.out_dir)

    needed = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    missing = [n for n in needed if not os.path.isfile(os.path.join(args.out_dir, n))]
    weights = [
        n
        for n in os.listdir(args.out_dir)
        if n.endswith(".safetensors") or n.startswith("pytorch_model")
    ]
    print("merged model saved to", args.out_dir)
    print("weight files:", weights)
    if missing:
        raise SystemExit(f"merge incomplete, missing: {missing}")
    if not weights:
        raise SystemExit("merge incomplete: no weight files written")


if __name__ == "__main__":
    main()
