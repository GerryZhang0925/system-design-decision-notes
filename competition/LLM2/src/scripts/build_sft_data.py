"""
Build RAG SFT data for Qwen/Qwen3.5-0.8B (competition-allowed).

Incremental checkpoints are written under out_dir/checkpoints/ so Colab
disconnects can resume Phase A without starting over.

RULES
- Only allowed datasets (JEMHopQA / JSQuAD / ...).
- Mechanical corpus filter via retrieve(); no human selection.
- Do NOT use competition questions.json.
- Run on Google Colab.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Set

from proxy_eval import (
    ProxyExample,
    context_contains_answer,
    ensure_dir,
    load_jaquad,
    load_jemhopqa,
    load_jsquad,
    load_jsonl,
    load_niilc,
    save_jsonl,
    write_json,
)

RetrieveFn = Callable[[str], List[dict]]

ABSTAIN_ANSWER = "資料からは特定できません"


def answer_prompt_sft(question: str, contexts: Sequence[dict]) -> str:
    """Keep in sync with rag_baseline answer_prompt (short-answer version)."""
    context_text = "\n\n".join(
        "[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts
    )
    return (
        "次の資料だけを根拠に質問に答えてください。"
        "回答は資料中に書かれている短い語句・固有名・日付・数値などに限定し、"
        "説明文や前置きは付けないでください。"
        "答えが資料から確定できない場合は answer を「資料からは特定できません」、"
        "chunk_id を null にしてください。\n"
        "JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "chunk_id は、回答文字列が含まれる（または最も直接的に根拠となる）資料の"
        "chunk_id（整数）を1つだけ選んでください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def _gold_chunk_id(contexts: Sequence[dict], answers: Sequence[str]) -> Optional[int]:
    for ans in answers:
        hits = context_contains_answer(contexts, ans)
        if hits:
            return hits[0]
    return None


def _matched_answer(contexts: Sequence[dict], answers: Sequence[str]) -> Optional[str]:
    for ans in answers:
        if context_contains_answer(contexts, ans):
            return ans
    return None


def make_example(
    *,
    q_id: str,
    question: str,
    contexts: List[dict],
    answer: str,
    chunk_id: Optional[int],
    source: str,
    kind: str,
    qa_type: Optional[str] = None,
) -> dict:
    target = {"answer": answer, "chunk_id": chunk_id}
    row = {
        "id": q_id,
        "source": source,
        "kind": kind,
        "question": question,
        "contexts": contexts,
        "prompt": answer_prompt_sft(question, contexts),
        "target": target,
        "target_text": json.dumps(target, ensure_ascii=False),
    }
    if qa_type:
        row["qa_type"] = qa_type
    return row


_YES_NO = {"yes", "no", "はい", "いいえ"}


def _is_yes_no_answers(answers: Sequence[str]) -> bool:
    if not answers:
        return False
    return all((a or "").strip().lower() in _YES_NO for a in answers)


def prioritize_jemhop_examples(
    examples: Sequence[ProxyExample],
    *,
    yes_no_scan_cap: int = 180,
) -> List[ProxyExample]:
    """Scan compositional first; hard-cap YES/NO / comparison in the scan pool."""
    comp, other, yn = [], [], []
    for e in examples:
        t = (e.meta or {}).get("type")
        if t == "compositional":
            comp.append(e)
        elif t == "comparison" or _is_yes_no_answers(e.answers):
            yn.append(e)
        else:
            other.append(e)
    capped = yn[: max(0, int(yes_no_scan_cap))]
    print(
        f"[sft_data] jemhop prioritize compositional={len(comp)} other={len(other)} "
        f"yes_no_scan={len(capped)}/{len(yn)}"
    )
    return list(comp) + list(other) + list(capped)


def filter_niilc_examples(
    examples: Sequence[ProxyExample],
    *,
    max_answer_len: int = 40,
) -> List[ProxyExample]:
    """Drop long definition-style answers; keep shortest gold only."""
    out: List[ProxyExample] = []
    dropped = 0
    for e in examples:
        shorts = [a for a in e.answers if a and len(a) < max_answer_len]
        if not shorts:
            dropped += 1
            continue
        best = min(shorts, key=len)
        out.append(
            ProxyExample(
                q_id=e.q_id,
                question=e.question,
                answers=[best],
                source=e.source,
                meta=e.meta,
            )
        )
    print(
        f"[sft_data] niilc filter max_answer_len<{max_answer_len}: "
        f"keep={len(out)} drop={dropped}"
    )
    return out


def _row_answer_text(r: dict) -> str:
    return str((r.get("target") or {}).get("answer") or "")


def _row_is_yes_no(r: dict) -> bool:
    return r.get("qa_type") == "comparison" or _is_yes_no_answers([_row_answer_text(r)])


def cap_yes_no_rows(rows: List[dict], *, max_frac: float = 0.12, seed: int = 42) -> List[dict]:
    """Post-filter: limit YES/NO share among answerable rows."""
    ans = [r for r in rows if r.get("kind") == "answerable"]
    rest = [r for r in rows if r.get("kind") != "answerable"]
    yn, non = [], []
    for r in ans:
        (yn if _row_is_yes_no(r) else non).append(r)
    cap = max(0, int(len(ans) * max_frac))
    if len(yn) <= cap:
        return rows
    rng = random.Random(seed)
    rng.shuffle(yn)
    kept_yn = yn[:cap]
    out = rest + non + kept_yn
    rng.shuffle(out)
    print(f"[sft_data] yes_no cap frac={max_frac}: {len(yn)} -> {len(kept_yn)} (n_ans={len(ans)})")
    return out


def upsample_jemhop_compositional(
    rows: List[dict],
    *,
    copies: int,
    seed: int = 42,
) -> List[dict]:
    """Upsample JEMHop compositional (or non-YES/NO) only — avoid comparison overdose."""
    if copies <= 1:
        return list(rows)
    matched_ids = set()
    matched: List[dict] = []
    for r in rows:
        if r.get("source") != "JEMHopQA" or _row_is_yes_no(r):
            continue
        if r.get("qa_type") in ("compositional", None) or r.get("qa_type") != "comparison":
            matched.append(r)
            matched_ids.add(id(r))
    if not matched:
        for r in rows:
            if r.get("source") == "JEMHopQA" and not _row_is_yes_no(r):
                matched.append(r)
                matched_ids.add(id(r))
    others = [r for r in rows if id(r) not in matched_ids]
    boosted: List[dict] = []
    for r in matched:
        for i in range(copies):
            if i == 0:
                boosted.append(r)
            else:
                rr = dict(r)
                rr["id"] = f"{r.get('id', 'x')}__cup{i}"
                boosted.append(rr)
    out = others + boosted
    rng = random.Random(seed)
    rng.shuffle(out)
    print(
        f"[sft_data] upsample jemhop compositional-ish copies={copies} "
        f"matched={len(matched)} -> total={len(out)}"
    )
    return out


def _append_jsonl(path: str, row: dict) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_progress(path: str) -> dict:
    if not os.path.isfile(path):
        return {"scanned_ids": [], "n_pos": 0, "n_abstain": 0, "done": False}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_progress(path: str, progress: dict) -> None:
    write_json(path, progress)


def examples_from_qa(
    examples: Sequence[ProxyExample],
    retrieve_fn: RetrieveFn,
    *,
    stage_name: str,
    checkpoint_dir: str,
    context_top_k: int = 8,
    max_keep_pos: int = 2000,
    max_scan: Optional[int] = None,
    seed: int = 42,
    also_abstain_from_misses: bool = True,
    max_abstain: int = 500,
    save_every: int = 10,
) -> List[dict]:
    """
    Build examples with resume support.
    Checkpoints:
      {checkpoint_dir}/{stage_name}_rows.jsonl
      {checkpoint_dir}/{stage_name}_progress.json
    """
    ensure_dir(checkpoint_dir)
    rows_path = os.path.join(checkpoint_dir, f"{stage_name}_rows.jsonl")
    prog_path = os.path.join(checkpoint_dir, f"{stage_name}_progress.json")

    progress = _load_progress(prog_path)
    scanned: Set[str] = set(progress.get("scanned_ids") or [])
    existing: List[dict] = []
    if os.path.isfile(rows_path):
        try:
            existing = load_jsonl(rows_path)
        except UnicodeDecodeError as e:
            print(f"[sft_data:{stage_name}] corrupt rows file ({e}); resetting {rows_path}")
            os.remove(rows_path)
            if os.path.isfile(prog_path):
                os.remove(prog_path)
            progress = {"scanned_ids": [], "n_pos": 0, "n_abstain": 0, "done": False}
            scanned = set()
            existing = []
    pos = [r for r in existing if r.get("kind") == "answerable"]
    abstain = [r for r in existing if str(r.get("kind", "")).startswith("abstain")]

    if progress.get("done") and existing:
        print(f"[sft_data:{stage_name}] resume complete cache n={len(existing)}")
        return existing

    rng = random.Random(seed)
    order = list(examples)
    rng.shuffle(order)
    if max_scan is not None:
        order = order[:max_scan]

    t0 = time.time()
    newly = 0
    for i, ex in enumerate(order, 1):
        if ex.q_id in scanned:
            continue
        if len(pos) >= max_keep_pos:
            break

        contexts = retrieve_fn(ex.question)[:context_top_k]
        gold_cid = _gold_chunk_id(contexts, ex.answers)
        matched = _matched_answer(contexts, ex.answers)
        row = None
        qa_type = (ex.meta or {}).get("type") if ex.meta else None
        if gold_cid is not None and matched is not None:
            row = make_example(
                q_id=f"{ex.q_id}__pos",
                question=ex.question,
                contexts=contexts,
                answer=matched,
                chunk_id=gold_cid,
                source=ex.source,
                kind="answerable",
                qa_type=qa_type,
            )
            pos.append(row)
        elif also_abstain_from_misses and len(abstain) < max_abstain:
            row = make_example(
                q_id=f"{ex.q_id}__abs",
                question=ex.question,
                contexts=contexts,
                answer=ABSTAIN_ANSWER,
                chunk_id=None,
                source=ex.source,
                kind="abstain_miss",
                qa_type=qa_type,
            )
            abstain.append(row)

        scanned.add(ex.q_id)
        if row is not None:
            _append_jsonl(rows_path, row)
            newly += 1

        if len(scanned) % save_every == 0 or newly > 0 and newly % save_every == 0:
            progress = {
                "scanned_ids": sorted(scanned),
                "n_pos": len(pos),
                "n_abstain": len(abstain),
                "n_scanned": len(scanned),
                "done": False,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            _save_progress(prog_path, progress)
            # also flush dense-friendly marker
            print(
                f"[sft_data:{stage_name}] scanned={len(scanned)}/{len(order)} "
                f"pos={len(pos)} abstain={len(abstain)} newly={newly} ({time.time()-t0:.0f}s) [saved]"
            )

    rows = pos + abstain
    progress = {
        "scanned_ids": sorted(scanned),
        "n_pos": len(pos),
        "n_abstain": len(abstain),
        "n_scanned": len(scanned),
        "done": True,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_progress(prog_path, progress)
    # Rewrite a clean UTF-8 rows file (Drive appends can corrupt bytes)
    save_jsonl(rows_path, rows)
    print(f"[sft_data:{stage_name}] done pos={len(pos)} abstain={len(abstain)} total={len(rows)}")
    # Prefer in-memory rows — avoid re-reading a possibly corrupt Drive file
    return rows


def add_synthetic_abstain_by_shuffle(
    positives: Sequence[dict],
    *,
    n: int = 300,
    seed: int = 0,
) -> List[dict]:
    rng = random.Random(seed)
    if len(positives) < 2 or n <= 0:
        return []
    out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        a, b = rng.sample(list(positives), 2)
        ans = a["target"]["answer"]
        ctx = b["contexts"]
        if context_contains_answer(ctx, ans):
            continue
        out.append(
            make_example(
                q_id=a["id"] + f"__shuf{len(out)}",
                question=a["question"],
                contexts=ctx,
                answer=ABSTAIN_ANSWER,
                chunk_id=None,
                source=a["source"],
                kind="abstain_shuffle",
            )
        )
    print(f"[sft_data] shuffle abstain={len(out)}")
    return out


def to_chat_records(rows: Sequence[dict]) -> List[dict]:
    chats = []
    for r in rows:
        chats.append(
            {
                "id": r["id"],
                "source": r["source"],
                "kind": r["kind"],
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["target_text"]},
                ],
            }
        )
    return chats


def upsample_by_source(
    rows: List[dict],
    *,
    source: str,
    copies: int,
    seed: int = 42,
) -> List[dict]:
    """
    Duplicate rows from `source` to raise multi-hop share (Slack 0.54).
    copies=1 → no change; copies=2 → each matching row appears twice; etc.
    """
    if copies <= 1:
        return list(rows)
    matched = [r for r in rows if r.get("source") == source]
    others = [r for r in rows if r.get("source") != source]
    boosted: List[dict] = []
    for r in matched:
        for i in range(copies):
            if i == 0:
                boosted.append(r)
            else:
                rr = dict(r)
                rr["id"] = f"{r.get('id', 'x')}__up{i}"
                boosted.append(rr)
    out = others + boosted
    rng = random.Random(seed)
    rng.shuffle(out)
    print(
        f"[sft_data] upsample source={source} copies={copies} "
        f"matched={len(matched)} -> total={len(out)}"
    )
    return out


def finalize_splits(rows: List[dict], out_dir: str, *, context_top_k: int, seed: int = 42) -> Dict[str, str]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    n = len(rows)
    n_val = max(100, int(n * 0.05)) if n >= 200 else max(1, n // 10)
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    paths = {
        "train_raw": os.path.join(out_dir, "train_raw.jsonl"),
        "val_raw": os.path.join(out_dir, "val_raw.jsonl"),
        "train_chat": os.path.join(out_dir, "train_chat.jsonl"),
        "val_chat": os.path.join(out_dir, "val_chat.jsonl"),
        "meta": os.path.join(out_dir, "meta.json"),
    }
    save_jsonl(paths["train_raw"], train_rows)
    save_jsonl(paths["val_raw"], val_rows)
    save_jsonl(paths["train_chat"], to_chat_records(train_rows))
    save_jsonl(paths["val_chat"], to_chat_records(val_rows))
    meta = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "by_kind_train": {},
        "by_source_train": {},
        "context_top_k": context_top_k,
        "rule_note": (
            "Built from allowed datasets only; competition questions unused; "
            "mechanical retrieval filter + shuffle abstain only."
        ),
    }
    for r in train_rows:
        meta["by_kind_train"][r["kind"]] = meta["by_kind_train"].get(r["kind"], 0) + 1
        meta["by_source_train"][r["source"]] = meta["by_source_train"].get(r["source"], 0) + 1
    write_json(paths["meta"], meta)
    print("[sft_data] finalized", meta)
    return paths


def build_sft_dataset(
    retrieve_fn: RetrieveFn,
    *,
    out_dir: str,
    context_top_k: int = 8,
    jemhop_train_max_keep: int = 800,
    jemhop_train_max_scan: int = 1059,
    jsquad_train_max_keep: int = 2500,
    jsquad_train_max_scan: int = 4000,
    use_jsquad: bool = True,
    use_niilc: bool = False,
    use_jaquad: bool = False,
    use_synth_twohop: bool = False,
    synth_twohop_max_keep: int = 600,
    synth_twohop_max_scan: int = 1200,
    synth_twohop_max_pairs: int = 800,
    niilc_max_keep: int = 700,
    niilc_max_scan: int = 1000,
    jaquad_train_max_keep: int = 1500,
    jaquad_train_max_scan: int = 8000,
    shuffle_abstain_n: int = 400,
    include_abstain: bool = True,
    jemhop_upsample: int = 1,
    jemhop_prefer_compositional: bool = True,
    jemhop_yes_no_scan_cap: int = 180,
    jemhop_yes_no_max_frac: float = 0.12,
    niilc_max_answer_len: int = 40,
    seed: int = 42,
    save_every: int = 10,
    force_rebuild: bool = False,
) -> Dict[str, str]:
    ensure_dir(out_dir)
    ckpt = os.path.join(out_dir, "checkpoints")
    ensure_dir(ckpt)

    # If final chat files already exist and required stages done, skip rebuild
    final_train = os.path.join(out_dir, "train_chat.jsonl")
    jemhop_prog = _load_progress(os.path.join(ckpt, "jemhop_train_progress.json"))
    required_done = [jemhop_prog.get("done")]
    if use_jsquad:
        required_done.append(
            _load_progress(os.path.join(ckpt, "jsquad_train_progress.json")).get("done")
        )
    if use_niilc:
        required_done.append(
            _load_progress(os.path.join(ckpt, "niilc_train_progress.json")).get("done")
        )
    if use_jaquad:
        required_done.append(
            _load_progress(os.path.join(ckpt, "jaquad_train_progress.json")).get("done")
        )
    if use_synth_twohop:
        required_done.append(
            _load_progress(os.path.join(ckpt, "synth_twohop_progress.json")).get("done")
        )
    if (
        not force_rebuild
        and os.path.isfile(final_train)
        and all(required_done)
        and os.path.isfile(os.path.join(out_dir, "meta.json"))
    ):
        print("[sft_data] final dataset already present; skip rebuild")
        return {
            "train_raw": os.path.join(out_dir, "train_raw.jsonl"),
            "val_raw": os.path.join(out_dir, "val_raw.jsonl"),
            "train_chat": os.path.join(out_dir, "train_chat.jsonl"),
            "val_chat": os.path.join(out_dir, "val_chat.jsonl"),
            "meta": os.path.join(out_dir, "meta.json"),
        }

    print("[sft_data] JEMHopQA train (checkpointed)...")
    jemhop_ex = load_jemhopqa("train")
    if jemhop_prefer_compositional:
        jemhop_ex = prioritize_jemhop_examples(
            jemhop_ex, yes_no_scan_cap=jemhop_yes_no_scan_cap
        )
    rows = examples_from_qa(
        jemhop_ex,
        retrieve_fn,
        stage_name="jemhop_train",
        checkpoint_dir=ckpt,
        context_top_k=context_top_k,
        max_keep_pos=jemhop_train_max_keep,
        max_scan=jemhop_train_max_scan,
        seed=seed,
        also_abstain_from_misses=include_abstain,
        max_abstain=200 if include_abstain else 0,
        save_every=save_every,
    )

    if use_niilc:
        print("[sft_data] NIILC (dev+test pool, checkpointed)...")
        niilc_ex = filter_niilc_examples(
            load_niilc("all"), max_answer_len=niilc_max_answer_len
        )
        rows += examples_from_qa(
            niilc_ex,
            retrieve_fn,
            stage_name="niilc_train",
            checkpoint_dir=ckpt,
            context_top_k=context_top_k,
            max_keep_pos=niilc_max_keep,
            max_scan=niilc_max_scan,
            seed=seed + 11,
            also_abstain_from_misses=include_abstain,
            max_abstain=100 if include_abstain else 0,
            save_every=save_every,
        )

    if use_jaquad:
        print("[sft_data] JaQuAD train (checkpointed)...")
        rows += examples_from_qa(
            load_jaquad("train", max_raw=jaquad_train_max_scan),
            retrieve_fn,
            stage_name="jaquad_train",
            checkpoint_dir=ckpt,
            context_top_k=context_top_k,
            max_keep_pos=jaquad_train_max_keep,
            max_scan=jaquad_train_max_scan,
            seed=seed + 12,
            also_abstain_from_misses=include_abstain,
            max_abstain=200 if include_abstain else 0,
            save_every=save_every,
        )

    if use_jsquad:
        print("[sft_data] JSQuAD train (checkpointed)...")
        rows += examples_from_qa(
            load_jsquad("train", max_raw=jsquad_train_max_scan),
            retrieve_fn,
            stage_name="jsquad_train",
            checkpoint_dir=ckpt,
            context_top_k=context_top_k,
            max_keep_pos=jsquad_train_max_keep,
            max_scan=jsquad_train_max_scan,
            seed=seed + 1,
            also_abstain_from_misses=include_abstain,
            max_abstain=400 if include_abstain else 0,
            save_every=save_every,
        )
    else:
        print("[sft_data] use_jsquad=False → skip JSQuAD")

    if use_synth_twohop:
        print("[sft_data] SynthTwoHop (checkpointed)...")
        from build_synth_twohop import load_synth_twohop

        rows += examples_from_qa(
            load_synth_twohop(max_pairs=synth_twohop_max_pairs, seed=seed + 21),
            retrieve_fn,
            stage_name="synth_twohop",
            checkpoint_dir=ckpt,
            context_top_k=context_top_k,
            max_keep_pos=synth_twohop_max_keep,
            max_scan=synth_twohop_max_scan,
            seed=seed + 22,
            also_abstain_from_misses=False,
            max_abstain=0,
            save_every=save_every,
        )

    if include_abstain and shuffle_abstain_n > 0:
        shuffle_path = os.path.join(ckpt, "shuffle_abstain.jsonl")
        if os.path.isfile(shuffle_path):
            shuf = load_jsonl(shuffle_path)
            print(f"[sft_data] loaded shuffle abstain cache n={len(shuf)}")
        else:
            positives = [r for r in rows if r["kind"] == "answerable"]
            shuf = add_synthetic_abstain_by_shuffle(
                positives, n=shuffle_abstain_n, seed=seed + 2
            )
            save_jsonl(shuffle_path, shuf)
        rows = rows + shuf
    else:
        # Phase-2 policy: answerable only (drop any abstain rows from checkpoints)
        rows = [r for r in rows if r.get("kind") == "answerable"]
        print(f"[sft_data] include_abstain=False → answerable only n={len(rows)}")

    # Cap YES/NO pollution, then raise compositional multi-hop share
    if jemhop_yes_no_max_frac is not None and jemhop_yes_no_max_frac < 1.0:
        rows = cap_yes_no_rows(
            rows, max_frac=float(jemhop_yes_no_max_frac), seed=seed + 4
        )
    if jemhop_upsample and jemhop_upsample > 1:
        if jemhop_prefer_compositional:
            rows = upsample_jemhop_compositional(
                rows, copies=int(jemhop_upsample), seed=seed + 3
            )
        else:
            rows = upsample_by_source(
                rows, source="JEMHopQA", copies=int(jemhop_upsample), seed=seed + 3
            )

    return finalize_splits(rows, out_dir, context_top_k=context_top_k, seed=seed)
