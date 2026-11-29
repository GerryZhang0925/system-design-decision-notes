"""
2-hop retrieval: ask Qwen for the next Wikipedia article title, then re-retrieve.

Search-only use of the title (competition Q&A: allowed). Merge hop-2 chunks into
hop-1 under a fixed slot budget — do not blindly evict all hop-1 evidence.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Sequence

RetrieveFn = Callable[[str], List[dict]]
GenerateFn = Callable[[str], str]  # prompt -> raw text


TITLE_PROMPT_TMPL = (
    "次の質問に答えるために、すでに集めた資料に加えて次に調べるべき"
    "日本語 Wikipedia の記事名を1つだけ書いてください。"
    "記事名だけを出力し、説明は不要です。"
    "追加の記事が不要なら NONE と書いてください。\n\n"
    "質問: {question}\n\n"
    "資料タイトル:\n{titles}\n"
)


def _titles_from_hop1(hop1_contexts: Sequence[dict], *, max_titles: int = 12) -> List[str]:
    """Prefer chunk titles; also surface article-like names mentioned in body text."""
    titles: List[str] = []
    seen = set()

    def _add(t: str) -> None:
        t = (t or "").strip()
        if not t:
            return
        key = _title_norm(t)
        if not key or key in seen:
            return
        seen.add(key)
        titles.append(t)

    for c in hop1_contexts:
        _add(c.get("title") or "")
    # Body hints: lines / 「」 quotes that look like short article names (mechanical only)
    for c in hop1_contexts:
        text = c.get("text") or ""
        for m in re.findall(r"「([^」]{2,40})」", text):
            if "。" not in m and "、" not in m:
                _add(m)
        if len(titles) >= max_titles:
            break
    return titles[:max_titles]


def title_prompt(question: str, hop1_contexts: Sequence[dict]) -> str:
    titles = _titles_from_hop1(hop1_contexts)
    return TITLE_PROMPT_TMPL.format(
        question=question, titles="\n".join(f"- {t}" for t in titles) if titles else "(なし)"
    )


def parse_article_title(raw: str) -> Optional[str]:
    if not raw:
        return None
    text = raw.strip()
    # strip common wrappers
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    # try JSON {"title": "..."} / {"article": "..."}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            for k in ("title", "article", "記事名", "next_title"):
                if obj.get(k):
                    text = str(obj[k]).strip()
                    break
    except Exception:
        pass
    # first line only
    text = text.splitlines()[0].strip().strip("「」\"'")
    if not text or text.upper() == "NONE" or text in ("なし", "不要"):
        return None
    # reject long sentences
    if len(text) > 80 or "。" in text:
        return None
    return text


def _title_norm(t: str) -> str:
    return re.sub(r"\s+", "", (t or "").strip().lower())


def prefer_title_matches(chunks: Sequence[dict], article_title: str) -> List[dict]:
    key = _title_norm(article_title)
    matched, rest = [], []
    for c in chunks:
        if key and key in _title_norm(c.get("title") or ""):
            matched.append(c)
        else:
            rest.append(c)
    return matched + rest


def merge_hop_contexts(
    hop1: Sequence[dict],
    hop2: Sequence[dict],
    *,
    total_k: int = 10,
    hop2_slots: int = 3,
    hop2_first: bool = False,
) -> List[dict]:
    """Keep up to hop2_slots from hop2 (dedicated), fill the rest from hop1.

    hop2_first=True puts link-derived chunks at the front (Slack 0.7 recipe).
    """
    hop2_slots = max(0, min(hop2_slots, total_k))
    hop1_slots = total_k - hop2_slots
    seen = set()
    out: List[dict] = []

    def _add(c: dict) -> None:
        cid = c.get("chunk_id")
        if cid in seen:
            return
        seen.add(cid)
        out.append(
            {
                "chunk_id": c["chunk_id"],
                "title": c.get("title", ""),
                "text": c.get("text", ""),
            }
        )

    if hop2_first:
        for c in hop2[:hop2_slots]:
            _add(c)
        for c in hop1:
            if len(out) >= total_k:
                break
            _add(c)
    else:
        for c in hop1[:hop1_slots]:
            _add(c)
        for c in hop2[:hop2_slots]:
            _add(c)
        # if hop2 short, backfill hop1
        if len(out) < total_k:
            for c in hop1[hop1_slots:]:
                if len(out) >= total_k:
                    break
                _add(c)
    return out[:total_k]


def hop2_search_query(question: str, article: str, *, mode: str = "name") -> str:
    """Build hop2 retriever query.

    mode:
      - \"name\": article title only (legacy / e10)
      - \"question_name\": question + name (chunsu / e11)
    """
    article = (article or "").strip()
    if mode == "question_name":
        q = (question or "").strip()
        return f"{q} {article}".strip() if q else article
    return article


def retrieve_twohop(
    question: str,
    *,
    hop1_retrieve: RetrieveFn,
    generate_title: GenerateFn,
    hop2_retrieve: Optional[RetrieveFn] = None,
    total_k: int = 10,
    hop2_slots: int = 3,
    hop2_first: bool = False,
    hop2_query_mode: str = "name",
) -> Dict:
    """
    Returns dict with hop1, article_title, hop2, hop2_query, contexts (merged).
    hop2_retrieve defaults to hop1_retrieve (e.g. same BM25+Ruri pipeline).
    """
    hop2_retrieve = hop2_retrieve or hop1_retrieve
    hop1 = hop1_retrieve(question)
    prompt = title_prompt(question, hop1)
    raw = generate_title(prompt)
    article = parse_article_title(raw)
    hop2: List[dict] = []
    hop2_q = ""
    if article:
        hop2_q = hop2_search_query(question, article, mode=hop2_query_mode)
        raw_hop2 = hop2_retrieve(hop2_q)
        hop2 = prefer_title_matches(raw_hop2, article)
    contexts = merge_hop_contexts(
        hop1, hop2, total_k=total_k, hop2_slots=hop2_slots, hop2_first=hop2_first
    )
    return {
        "question": question,
        "hop1": hop1,
        "article_title": article,
        "title_raw": raw,
        "hop2": hop2,
        "hop2_query": hop2_q,
        "hop2_query_mode": hop2_query_mode,
        "contexts": contexts,
    }
