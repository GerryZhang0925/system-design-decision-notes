# TyDi QA (Japanese) & auto-wiki-qa — how to use them fully

Date: 2026-11-29  
Stats JSON: [`tydi_autowiki_stats.json`](tydi_autowiki_stats.json)  
Related: [`DATASET_CHARACTERISTICS.md`](DATASET_CHARACTERISTICS.md)

**Rules reminder:** TyDi = **Primary Task + Japanese only** (Gold Passage / secondary excludes JA). auto-wiki-qa = allowlisted machine data; process on **Colab** for training. Full TyDi download is multi-GB mixed languages — **stream + filter**.

---

## 1. TyDi QA (Japanese, primary_task)

### What it is
- Open-domain QA over Wikipedia; answer is a **minimal span** (byte offsets) or **YES/NO**, else unanswerable.
- HF: `google-research-datasets/tydiqa`, config `primary_task`.
- Train ~167k **all languages**; Japanese ≈ **8–10%** of stream (~15k JA rows rough).

### Local sample findings (stream ≤80k rows → 7728 JA)

| Metric | Value |
|--------|------:|
| JA with extractable answer (kept) | 2654 in sample |
| **Unanswerable / null among JA seen** | **~66%** (`null_seen/ja_seen`) |
| q length median | **17** (short, NIILC-like) |
| answer length median | **5** |
| answers ≤15 chars | **88%** |
| answers ≥40 chars | 2.9% |
| **YES/NO among answerable** | **~22%** (YES ≫ NO) |

Examples: 出身地・人物・番組司会など短答。一部は `懲役2年・執行猶予5年` のようにやや長い最小スパン。

### How to make full use (TyDi)

```mermaid
flowchart LR
  A[Stream primary_task] --> B[language == japanese]
  B --> C{minimal span or YES/NO?}
  C -->|null ~66%| D[Drop for answerable SFT<br/>or tiny abstain set]
  C -->|span| E[Keep if len<=20]
  C -->|YES/NO| F[Cap e.g. <=10% of mix]
  E --> G[Corpus retrieve filter]
  F --> G
  G --> H[Add to SFT as ODQA short-answer]
```

1. **Ingest on Colab (once):** stream `primary_task`, keep `language==japanese`, write `tydi_ja.jsonl` to Drive (do not store full multilingual dump).
2. **Answerable-only for main SFT:** drop null / `NONE` yes_no (~2/3 of JA).
3. **Length filter:** keep answers with `1 ≤ len ≤ 20` (or ≤15) to match competition short answers.
4. **YES/NO cap:** same lesson as JEMHop comparison — don’t let TyDi YES dominate.
5. **Always run our `retrieve()` gold-in-context filter** — TyDi wiki snapshot ≠ distributed chunks.
6. **Role:** extra **human** short ODQA volume (Raita used TyDi). Not a substitute for JEMHop multi-hop titles.
7. **Do not use** `secondary_task` / gold-passage for Japanese.

**Expected yield (order-of-magnitude):** ~15k JA → after null drop ~5k → after length/YES cap + retrieve filter maybe **1–3k** train rows. Worth it as a **supplement**, costly if you re-crawl with slow 2-hop each time → prefer **hop1-only filter** or cache contexts.

---

## 2. cl-nagoya/auto-wiki-qa

### What it is
- **Machine-generated** QA from Japanese Wikipedia (Swallow-based); **2,377,503** rows.
- Fields: `query`, `answer`, `text`, `title`, `url`, `passage_id`.
- Newest wiki snapshot among allowlist; **only full synth set** in the PDF list.

### Local sample findings (first 5k stream)

| Metric | Value |
|--------|------:|
| Total dataset | **2.38M** |
| q / a length median | short; **a median 5** |
| answers ≥40 chars | **2.3%** only |
| passage `text` len median | **170** |
| Risk | Template-y queries, article bias, retrieve mismatch |

Surprisingly **short-answer shaped** (good for our JSON SFT), but still **synthetic** — quality variance is the issue, not length.

### How to make full use (auto-wiki-qa)

```mermaid
flowchart TB
  A[2.38M rows] --> B[Never full train]
  B --> C[Stratified subsample 20k–100k]
  C --> D[Mechanical filters]
  D --> D1[answer len 1–15]
  D --> D2[query ends with か/？]
  D --> D3[answer string in provided text]
  D --> D4[hash title % 256 for diversity]
  D1 --> E[Our retrieve gold-in-context]
  D2 --> E
  D3 --> E
  D4 --> E
  E --> F[Keep 1k–3k hardest/cleanest]
  F --> G[Mix <=30–40% of SFT<br/>rest human]
```

1. **Never** download-and-train all 2.4M on Colab.
2. **Subsample with diversity:** e.g. take rows where `hash(title) % 256 < K`, or reservoir per title.
3. **Cheap self-check before retrieve:** `answer in text` (passage already in row) — drops obvious bad gens.
4. **Then** corpus `retrieve()` filter (same as human data).
5. **Role:** volume booster **after** human mix is solid (chunsu: synth helped a lot; KHIN: synth rerank hurt). Prefer for **answer SFT**, not reranker FT.
6. **Cap share:** e.g. ≤30–40% of final chat rows so JaQuAD/JEMHop/NIILC/TyDi still dominate style.
7. **Optional advanced (if time):** generate paraphrase of `query` with Qwen SFT’d on human questions (Hoshina) — only after base filters.

---

## 3. Where they fit vs current mix

| Source | Human? | Multi-hop signal | Short-answer fit | Colab cost | Priority now |
|--------|--------|------------------|------------------|------------|--------------|
| JEMHop compositional | yes | **strong** | excellent | low | **keep / upsample** |
| JaQuAD / JSQuAD | yes | weak | excellent | medium | keep |
| NIILC filtered | yes | weak | excellent | low | keep short only |
| **TyDi JA** | yes | weak | excellent | **high ingest** | **add after e10** if time |
| **auto-wiki-qa** | **no** | weak | good if filtered | high if naïve | **small filtered slice** |
| JEMHop YES/NO / TyDi YES | yes | n/a | poor for LB | — | **cap hard** |

---

## 4. Practical “full use” recipe (one Colab job)

**Goal:** enrich next answer SFT without blowing GPU days.

1. Finish / submit **e10** (hardened 2-hop) first — don’t mix data experiment mid-run.  
2. Colab script (Drive out):
   - Stream TyDi → `tydi_ja_answerable.jsonl` (len≤20, YES/NO capped).  
   - Stream auto-wiki → `autowiki_cand.jsonl` (answer in text, len≤15, diverse titles, 50k pool).  
3. Run **same `retrieve()` as prod** filter (hop1-only for speed OK if you only need membership; for SFT contexts prefer full prod retrieve when possible).  
4. Merge: human core + ≤2k TyDi + ≤2k auto-wiki + JEMHop compositional upsample.  
5. Train one adapter → decode gate → **one** submit.

---

## 5. Bottom line

- **TyDi:** valuable **human** short ODQA; must **JA + primary + drop ~66% null + cap YES/NO**; stream to Drive.  
- **auto-wiki-qa:** valuable as **filtered volume**, not as raw dump; short answers help, synth noise remains — always `answer in text` + retrieve filter + share cap.  
- Neither replaces **JEMHop multi-hop / title**; both are **extractive ODQA amplifiers** for the answer model.
