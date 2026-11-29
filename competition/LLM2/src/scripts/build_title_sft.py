"""
Build SFT data so Qwen predicts the next Wikipedia article title (2-hop).

Uses JEMHopQA train `derivations` titles (allowed dataset). Competition questions unused.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List

from proxy_eval import download, ensure_dir, save_jsonl, write_json
from twohop_retrieve import TITLE_PROMPT_TMPL

JEMHOP_TRAIN_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json"
)


def _titles_from_derivations(derivations) -> List[str]:
    titles = []
    seen = set()
    if not isinstance(derivations, list):
        return titles
    for row in derivations:
        if isinstance(row, (list, tuple)) and row:
            t = str(row[0]).strip()
            if t and t not in seen:
                seen.add(t)
                titles.append(t)
    return titles


def build_title_sft(
    *,
    out_dir: str,
    raw_dir: str = "/content/proxy_data/jemhopqa",
    max_examples: int = 1200,
    seed: int = 42,
) -> Dict[str, str]:
    ensure_dir(out_dir)
    local = download(JEMHOP_TRAIN_URL, os.path.join(raw_dir, "train_ver1.2.json"))
    with open(local, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        q = item.get("question")
        titles = _titles_from_derivations(item.get("derivations"))
        if not q or len(titles) < 2:
            continue
        # Supervise predicting the *second* article given question + first title as materials
        hop1_title = titles[0]
        target = titles[1]
        user = TITLE_PROMPT_TMPL.format(
            question=q, titles=f"- {hop1_title}"
        )
        rows.append(
            {
                "id": str(item.get("qid") or f"title_{len(rows)}"),
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": target},
                ],
                "meta": {"hop1": hop1_title, "target": target, "source": "JEMHopQA"},
            }
        )
        # Also supervise later hops when derivations list longer titles (multi-hop heavy)
        for i in range(1, len(titles) - 1):
            prior = "\n".join(f"- {t}" for t in titles[: i + 1])
            user2 = TITLE_PROMPT_TMPL.format(question=q, titles=prior)
            rows.append(
                {
                    "id": str(item.get("qid") or f"title_{len(rows)}") + f"_h{i+1}",
                    "messages": [
                        {"role": "user", "content": user2},
                        {"role": "assistant", "content": titles[i + 1]},
                    ],
                    "meta": {
                        "hop1": titles[i],
                        "target": titles[i + 1],
                        "source": "JEMHopQA",
                        "hop_index": i + 1,
                    },
                }
            )

    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:max_examples]
    n_val = max(20, len(rows) // 10)
    val, train = rows[:n_val], rows[n_val:]
    paths = {
        "train_chat": os.path.join(out_dir, "title_train_chat.jsonl"),
        "val_chat": os.path.join(out_dir, "title_val_chat.jsonl"),
        "meta": os.path.join(out_dir, "title_meta.json"),
    }
    save_jsonl(paths["train_chat"], train)
    save_jsonl(paths["val_chat"], val)
    write_json(
        paths["meta"],
        {"n_train": len(train), "n_val": len(val), "source": "JEMHopQA.derivations"},
    )
    print("[title_sft]", paths["meta"], "train", len(train), "val", len(val))
    return paths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_examples", type=int, default=1200)
    args = ap.parse_args()
    build_title_sft(out_dir=args.out_dir, max_examples=args.max_examples)
