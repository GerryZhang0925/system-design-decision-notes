"""
Phase 0: corpus-aligned proxy evaluation for the LLM course final RAG competition.

RULE COMPLIANCE
---------------
Allowed by 使用可能データセット一覧.pdf:
  - Listed datasets may be used for evaluation / HP tuning / checkpoint selection
    (not only training).
  - Mechanical filtering is allowed (e.g. keep rows whose answer string appears
    in top-K retrieved chunks from the *distributed* corpus).
  - All processing must run on Google Colab.

Forbidden:
  - Using competition questions.json for tuning / analysis / training.
  - Human content-based selection or label editing.
  - Loading these datasets into the submission inference prompts.

Run in Colab AFTER rag_baseline.ipynb defines retrieve(query).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


RetrieveFn = Callable[[str], List[dict]]

JEMHOP_DEV_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/dev_ver1.2.json"
)
JEMHOP_TRAIN_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json"
)
JSQUAD_VALID_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/valid-v1.3.json"
)
JSQUAD_TRAIN_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"
)
NIILC_DEV_URL = (
    "https://raw.githubusercontent.com/mynlp/niilc-qa/master/data/NIILC-ECQA2015_dev.xml"
)
NIILC_TEST_URL = (
    "https://raw.githubusercontent.com/mynlp/niilc-qa/master/data/NIILC-ECQA2015_test.xml"
)
JAQUAD_TRAIN_BASE = (
    "https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/main/data/train"
)
JAQUAD_TRAIN_SHARDS = 30  # jaquad_train_0000.json .. 0029.json


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", "", text)
    return re.sub(r"[、。．，,.!！?？「」『』（）()\[\]【】・]", "", text)


def answer_in_text(answer: str, text: str) -> bool:
    if not answer:
        return False
    return _normalize(answer) in _normalize(text)


def context_contains_answer(contexts: Sequence[dict], answer: str) -> List[int]:
    hits = []
    for c in contexts:
        blob = (c.get("title") or "") + "\n" + (c.get("text") or "")
        if answer_in_text(answer, blob):
            hits.append(int(c["chunk_id"]))
    return hits


@dataclass
class ProxyExample:
    q_id: str
    question: str
    answers: List[str]
    source: str
    meta: Optional[dict] = None


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def download(url: str, local: str) -> str:
    ensure_dir(os.path.dirname(local) or ".")
    if os.path.isfile(local) and os.path.getsize(local) > 0:
        return local
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, local)
    return local


def save_jsonl(path: str, rows: Iterable[dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[dict]:
    rows = []
    # utf-8-sig + replace: Drive/partial writes can corrupt a few bytes
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[load_jsonl] skip bad line {i} in {path}")
    return rows


def write_json(path: str, value) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Loaders (official URLs only)
# ---------------------------------------------------------------------------

def load_jemhopqa(
    split: str = "dev",
    raw_dir: str = "/content/proxy_data/jemhopqa",
) -> List[ProxyExample]:
    url = JEMHOP_DEV_URL if split == "dev" else JEMHOP_TRAIN_URL
    fname = "dev_ver1.2.json" if split == "dev" else "train_ver1.2.json"
    local = download(url, os.path.join(raw_dir, fname))
    with open(local, encoding="utf-8") as f:
        data = json.load(f)
    examples = []
    for item in data:
        ans = item.get("answer")
        if not item.get("question") or ans is None:
            continue
        answers = [ans] if isinstance(ans, str) else [str(x) for x in ans]
        examples.append(
            ProxyExample(
                q_id=str(item.get("qid") or f"jemhop_{split}_{len(examples)}"),
                question=item["question"],
                answers=answers,
                source="JEMHopQA",
                meta={"type": item.get("type"), "split": split},
            )
        )
    print(f"[jemhop] {split}: {len(examples)}")
    return examples


def load_jsquad(
    split: str = "valid",
    raw_dir: str = "/content/proxy_data/jsquad",
    max_raw: Optional[int] = None,
) -> List[ProxyExample]:
    url = JSQUAD_VALID_URL if split == "valid" else JSQUAD_TRAIN_URL
    fname = "valid-v1.3.json" if split == "valid" else "train-v1.3.json"
    local = download(url, os.path.join(raw_dir, fname))
    with open(local, encoding="utf-8") as f:
        data = json.load(f)
    examples = []
    for article in data.get("data", []):
        for para in article.get("paragraphs", []):
            for qa in para.get("qas", []):
                if qa.get("is_impossible"):
                    continue
                answers = []
                for a in qa.get("answers", []):
                    if isinstance(a, dict) and a.get("text"):
                        answers.append(a["text"])
                # unique preserve order
                answers = list(dict.fromkeys(answers))
                if not answers:
                    continue
                examples.append(
                    ProxyExample(
                        q_id=str(qa.get("id") or f"jsquad_{len(examples)}"),
                        question=qa["question"],
                        answers=answers,
                        source="JSQuAD",
                        meta={"split": split},
                    )
                )
                if max_raw is not None and len(examples) >= max_raw:
                    print(f"[jsquad] {split}: capped raw={len(examples)}")
                    return examples
    print(f"[jsquad] {split}: {len(examples)}")
    return examples


def _parse_niilc_xml(path: str, *, split: str) -> List[ProxyExample]:
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    examples: List[ProxyExample] = []
    for q in root.findall("question"):
        qid = q.get("id") or f"niilc_{split}_{len(examples)}"
        text_el = q.find("text")
        if text_el is None or not (text_el.text or "").strip():
            continue
        answers = []
        ans_root = q.find("answers")
        if ans_root is not None:
            for a in ans_root.findall("answer"):
                t = (a.text or "").strip()
                if t and t != "-":
                    answers.append(t)
        answers = list(dict.fromkeys(answers))
        if not answers:
            continue
        examples.append(
            ProxyExample(
                q_id=str(qid),
                question=text_el.text.strip(),
                answers=answers,
                source="NIILC",
                meta={"split": split},
            )
        )
    return examples


def load_niilc(
    split: str = "all",
    raw_dir: str = "/content/proxy_data/niilc",
) -> List[ProxyExample]:
    """Load NIILC from official GitHub XML (dev 800 / test 200).

    split: 'dev' | 'test' | 'all' (train-style pool = both; NIILC has no train file).
    """
    wanted = []
    if split in ("dev", "all"):
        wanted.append(("dev", NIILC_DEV_URL, "NIILC-ECQA2015_dev.xml"))
    if split in ("test", "all"):
        wanted.append(("test", NIILC_TEST_URL, "NIILC-ECQA2015_test.xml"))
    if not wanted:
        raise ValueError(f"unknown NIILC split: {split}")
    examples: List[ProxyExample] = []
    for sp, url, fname in wanted:
        local = download(url, os.path.join(raw_dir, fname))
        examples.extend(_parse_niilc_xml(local, split=sp))
    print(f"[niilc] {split}: {len(examples)}")
    return examples


def load_jaquad(
    split: str = "train",
    raw_dir: str = "/content/proxy_data/jaquad",
    max_raw: Optional[int] = None,
) -> List[ProxyExample]:
    """Load JaQuAD from official GitHub JSON shards (not HF mirrors)."""
    if split != "train":
        # Dev exists under data/dev/; phase5 SFT uses train only.
        raise ValueError("load_jaquad currently supports split='train' only")
    examples: List[ProxyExample] = []
    for i in range(JAQUAD_TRAIN_SHARDS):
        fname = f"jaquad_train_{i:04d}.json"
        url = f"{JAQUAD_TRAIN_BASE}/{fname}"
        local = download(url, os.path.join(raw_dir, "train", fname))
        with open(local, encoding="utf-8") as f:
            data = json.load(f)
        for article in data.get("data", []):
            for para in article.get("paragraphs", []):
                for qa in para.get("qas", []):
                    answers = []
                    for a in qa.get("answers", []):
                        if isinstance(a, dict) and a.get("text"):
                            answers.append(a["text"])
                        elif isinstance(a, str) and a.strip():
                            answers.append(a)
                    answers = list(dict.fromkeys(answers))
                    if not answers or not qa.get("question"):
                        continue
                    examples.append(
                        ProxyExample(
                            q_id=str(qa.get("id") or f"jaquad_{len(examples)}"),
                            question=qa["question"],
                            answers=answers,
                            source="JaQuAD",
                            meta={"split": split},
                        )
                    )
                    if max_raw is not None and len(examples) >= max_raw:
                        print(f"[jaquad] {split}: capped raw={len(examples)}")
                        return examples
    print(f"[jaquad] {split}: {len(examples)}")
    return examples


# ---------------------------------------------------------------------------
# Corpus alignment filter (organizer-recommended, mechanical)
# ---------------------------------------------------------------------------

def filter_by_retrieval_hit(
    examples: Sequence[ProxyExample],
    retrieve_fn: RetrieveFn,
    *,
    top_k_check: int = 50,
    max_keep: Optional[int] = 200,
    max_scan: Optional[int] = None,
    seed: int = 42,
    progress_every: int = 10,
) -> List[dict]:
    """
    Keep examples where at least one gold answer string appears in the
    retrieved top_k_check chunks from the distributed corpus pipeline.
    """
    rng = random.Random(seed)
    order = list(examples)
    rng.shuffle(order)
    if max_scan is not None:
        order = order[:max_scan]

    kept: List[dict] = []
    t0 = time.time()
    for scanned, ex in enumerate(order, 1):
        contexts = retrieve_fn(ex.question)[:top_k_check]
        hit_ids: List[int] = []
        matched_answer = None
        for ans in ex.answers:
            ids = context_contains_answer(contexts, ans)
            if ids:
                hit_ids = ids
                matched_answer = ans
                break
        if hit_ids:
            kept.append(
                {
                    "q_id": ex.q_id,
                    "question": ex.question,
                    "answers": ex.answers,
                    "matched_answer": matched_answer,
                    "hit_chunk_ids": hit_ids,
                    "source": ex.source,
                    "meta": ex.meta or {},
                }
            )
        if scanned % progress_every == 0:
            print(
                f"[proxy_filter] scanned={scanned}/{len(order)} kept={len(kept)} "
                f"({time.time() - t0:.0f}s)"
            )
        if max_keep is not None and len(kept) >= max_keep:
            break
    print(f"[proxy_filter] done scanned={scanned} kept={len(kept)} ({time.time() - t0:.0f}s)")
    return kept


def build_proxy_set(
    retrieve_fn: RetrieveFn,
    *,
    work_dir: str,
    include_jemhop_dev: bool = True,
    include_jsquad_valid: bool = True,
    jemhop_max_keep: int = 120,
    jsquad_max_keep: int = 200,
    jsquad_max_scan: int = 800,
    top_k_check: int = 50,
    seed: int = 42,
) -> List[dict]:
    """Build and cache a mixed corpus-aligned proxy set under work_dir/proxy/."""
    proxy_dir = os.path.join(work_dir, "proxy")
    ensure_dir(proxy_dir)
    parts = []

    if include_jemhop_dev:
        out = os.path.join(proxy_dir, "jemhop_dev_filtered.jsonl")
        if os.path.isfile(out):
            rows = load_jsonl(out)
            print(f"[cache] load {out} n={len(rows)}")
        else:
            rows = filter_by_retrieval_hit(
                load_jemhopqa("dev"),
                retrieve_fn,
                top_k_check=top_k_check,
                max_keep=jemhop_max_keep,
                seed=seed,
            )
            save_jsonl(out, rows)
        parts.extend(rows)

    if include_jsquad_valid:
        out = os.path.join(proxy_dir, "jsquad_valid_filtered.jsonl")
        if os.path.isfile(out):
            rows = load_jsonl(out)
            print(f"[cache] load {out} n={len(rows)}")
        else:
            rows = filter_by_retrieval_hit(
                load_jsquad("valid"),
                retrieve_fn,
                top_k_check=top_k_check,
                max_keep=jsquad_max_keep,
                max_scan=jsquad_max_scan,
                seed=seed,
            )
            save_jsonl(out, rows)
        parts.extend(rows)

    merged_path = os.path.join(proxy_dir, "proxy_merged.jsonl")
    save_jsonl(merged_path, parts)
    meta = {
        "n": len(parts),
        "by_source": {},
        "top_k_check": top_k_check,
        "rule_note": (
            "Built from allowed datasets only; competition questions unused; "
            "mechanical retrieval-hit filter only."
        ),
    }
    for r in parts:
        meta["by_source"][r["source"]] = meta["by_source"].get(r["source"], 0) + 1
    write_json(os.path.join(proxy_dir, "proxy_meta.json"), meta)
    print("[proxy] merged", meta)
    return parts


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _first_hit_rank(contexts: Sequence[dict], answers: Sequence[str]) -> Optional[int]:
    for rank, c in enumerate(contexts, 1):
        blob = (c.get("title") or "") + "\n" + (c.get("text") or "")
        if any(answer_in_text(a, blob) for a in answers):
            return rank
    return None


def evaluate_retrieval(
    proxy_rows: Sequence[dict],
    retrieve_fn: RetrieveFn,
    ks: Tuple[int, ...] = (5, 8, 10, 50),
    tag: str = "run",
) -> Dict[str, float]:
    hits = {k: 0 for k in ks}
    mrr_sum = 0.0
    n = 0
    t0 = time.time()
    for row in proxy_rows:
        contexts = retrieve_fn(row["question"])
        rank = _first_hit_rank(contexts, row["answers"])
        n += 1
        if rank is not None:
            mrr_sum += 1.0 / rank
            for k in ks:
                if rank <= k:
                    hits[k] += 1
        if n % 20 == 0:
            print(f"[eval_retrieval:{tag}] {n}/{len(proxy_rows)}")
    out = {f"recall@{k}": hits[k] / max(n, 1) for k in ks}
    out["mrr"] = mrr_sum / max(n, 1)
    out["n"] = float(n)
    out["seconds"] = time.time() - t0
    out["tag"] = tag
    return out


def exact_match(pred: Optional[str], golds: Sequence[str]) -> bool:
    if pred is None:
        return False
    pn = _normalize(pred)
    return any(pn == _normalize(g) for g in golds)


def soft_answer_match(pred: Optional[str], golds: Sequence[str]) -> bool:
    """Containment either way after normalize (short-answer friendly)."""
    if pred is None:
        return False
    pn = _normalize(pred)
    if not pn:
        return False
    for g in golds:
        gn = _normalize(g)
        if not gn:
            continue
        if pn == gn or gn in pn or pn in gn:
            return True
    return False


def evaluate_e2e(
    proxy_rows: Sequence[dict],
    predictions: Sequence[dict],
    *,
    get_chunks_fn: Optional[Callable[[List[int]], List[dict]]] = None,
) -> Dict[str, float]:
    """
    predictions: submission-like rows {q_id, answer, chunk}.
    If get_chunks_fn is given, chunk quality = predicted chunk text contains gold answer.
    Else falls back to hit_chunk_ids collected at filter time.
    """
    by_id = {p["q_id"]: p for p in predictions}
    em = soft = chunk_ok = both = 0
    n = 0
    for row in proxy_rows:
        pred = by_id.get(row["q_id"])
        if pred is None:
            continue
        n += 1
        ans = pred.get("answer")
        ok_em = exact_match(ans, row["answers"])
        ok_soft = soft_answer_match(ans, row["answers"])
        ok_chunk = False
        cid = pred.get("chunk")
        if get_chunks_fn is not None and isinstance(cid, int):
            chunks = get_chunks_fn([cid])
            if chunks:
                blob = chunks[0].get("title", "") + "\n" + chunks[0].get("text", "")
                ok_chunk = any(answer_in_text(a, blob) for a in row["answers"])
        elif cid in set(row.get("hit_chunk_ids") or []):
            ok_chunk = True
        em += int(ok_em)
        soft += int(ok_soft)
        chunk_ok += int(ok_chunk)
        both += int(ok_soft and ok_chunk)
    return {
        "n": float(n),
        "answer_em": em / max(n, 1),
        "answer_soft": soft / max(n, 1),
        "chunk_contains_answer": chunk_ok / max(n, 1),
        "both_soft_and_chunk": both / max(n, 1),
    }


def append_leaderboard(path: str, row: dict) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    rows = load_jsonl(path) if os.path.isfile(path) else []
    rows.append(row)
    save_jsonl(path, rows)
    print(f"[proxy_lb] wrote {path} (n={len(rows)})")


# backward-compatible aliases
def build_jemhop_proxy(retrieve_fn, **kwargs):
    work_dir = kwargs.pop(
        "out_path", "/content/drive/MyDrive/LLM講座最終コンペ_work/proxy/jemhop_dev_filtered.jsonl"
    )
    # if caller passed out_path as file, use its dirname/parent
    if work_dir.endswith(".jsonl"):
        proxy_file = work_dir
        work_dir = os.path.dirname(os.path.dirname(proxy_file))
    rows = filter_by_retrieval_hit(
        load_jemhopqa("dev"),
        retrieve_fn,
        top_k_check=kwargs.get("top_k_check", 50),
        max_keep=kwargs.get("max_keep", 120),
    )
    out = os.path.join(work_dir, "proxy", "jemhop_dev_filtered.jsonl")
    save_jsonl(out, rows)
    return rows
