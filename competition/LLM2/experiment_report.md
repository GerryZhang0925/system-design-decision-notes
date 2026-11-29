# LLM講座2 2026 Final RAG — Baseline, Strategy, and Our Experiments

Last updated: 2026-11-29

This note summarizes:

1. Structure of the **sample / baseline notebook**
2. **Strategy** that actually moves LB score (from Slack top reports + our runs)
3. **Our experiment ladder**: differences, pipeline structure, and findings
4. **Allowed-dataset investigation** (local stats) and **how we use / plan to use them**

PlantUML source (phase6 detail): [`phase6_e10_pipeline.puml`](phase6_e10_pipeline.puml)  
Detail digs: [`data_analysis/DATASET_CHARACTERISTICS.md`](data_analysis/DATASET_CHARACTERISTICS.md), [`data_analysis/TYDI_AND_AUTOWIKI.md`](data_analysis/TYDI_AND_AUTOWIKI.md)

---

## 0. Big picture (UML component view)

```mermaid
flowchart TB
  subgraph Sample["Sample notebook (rag_baseline)"]
    S_R[Single-shot retrieve<br/>BM25 / ruri / bge / qwen]
    S_G[Hub Qwen3.5-0.8B<br/>answer_prompt]
    S_R --> S_G
  end

  subgraph Ours["Our phase stack e8–e11"]
    O_R[Hop1 hybrid BM25+ruri<br/>→ RRF → ruri rerank]
    O_T[Title model LoRA<br/>next article name]
    O_H2[Hop2: q+name query]
    O_M[Merge mild ≤8 chunks]
    O_A[Answer LoRA<br/>filtered + synth]
    O_R --> O_T --> O_H2 --> O_M --> O_A
  end

  Sample -.->|add 2-hop + SFT<br/>keep allowlist models| Ours
```

---

## 1. Original sample notebook structure

Primary reference: `rag_baseline.ipynb` (organizer starter; later extended in-repo as E1/E4).

### 1.1 Notebook lifecycle (UML activity)

```mermaid
flowchart TD
  A([Start Colab]) --> B[Step0: install vLLM / Sudachi]
  B --> C{{Restart session}}
  C --> D[Step1: config + Drive + indexes]
  D --> E[Step2: load questions + chunk_offsets]
  E --> F[Step3–4: BM25 + dense + reranker objects]
  F --> G[Step5: define retrieve]
  G --> H[Step6: generation_inputs on Drive]
  H --> I[Step7: answer_prompt + vLLM Generator]
  I --> J[Step8: batch generate JSON]
  J --> K([submission.json])
```

### 1.2 Sample retrieval + generation (UML activity)

```mermaid
flowchart LR
  Q[Query] --> RET

  subgraph RET["retrieve — single hop"]
    direction TB
    B[BM25 optional]
    D[Dense: ruri/bge/qwen optional]
    B --> F{≥2 retrievers?}
    D --> F
    F -->|yes| RRF[RRF]
    F -->|no| PASS[Keep order]
    RRF --> RR{USE_RERANKER?}
    PASS --> RR
    RR -->|yes| RK[Reranker]
    RR -->|no| TOP[Top CONTEXT_TOP_K]
    RK --> TOP
  end

  TOP --> P[answer_prompt]
  P --> G[Qwen3.5-0.8B Hub]
  G --> A["Answer {answer, chunk_id}"]
```

### 1.3 Sample defaults (table)

| Piece | Sample behavior |
|-------|-----------------|
| Retrievers | Configurable: BM25, ruri, bge, qwen |
| Fusion | Equal-weight **RRF** if ≥2 retrievers |
| Reranker | Optional |
| Multi-hop / title LLM | **None** |
| Answer SFT | **None** (Hub weights) |
| Output | JSON `{answer, chunk_id}` |

Early in-repo: hybrid + rerank ≈ **0.28**; multi-query E4 ≈ **0.29**.

### 1.4 Hard constraints

- Colab-only processing of allowed datasets  
- No competition questions for train/tune  
- No chunk edits; allowlisted models only  
- Limited LB submits  

---

## 2. Strategy to get a good score

### 2.1 Strategy stack (UML — what to build)

```mermaid
flowchart TB
  subgraph Must["Must-have layers"]
    L1[L1 Hybrid search<br/>BM25 ∥ dense → RRF → rerank]
    L2[L2 Article-name 2-hop<br/>title LLM + dedicated slots]
    L3[L3 Answer SFT<br/>train retrieve ≡ prod + same prompt]
    L1 --> L2 --> L3
  end

  subgraph Data["Data quality (from local dig)"]
    D1[JEMHop compositional upsample]
    D2[YES/NO / comparison cap]
    D3[NIILC drop long defs]
    D4[Optional TyDi JA / filtered auto-wiki]
  end

  subgraph Avoid["Usually avoid"]
    X1[Reranker FT as main lever]
    X2[Prompt-rule stacking after SFT]
    X3[hop2_first + large hop2 slots]
    X4[Blind jemhop_upsample / full auto-wiki]
    X5[RL / heavy DPO-GRPO]
  end

  L3 --> Data
  L3 -.-> Avoid
```

**e11 last-shot** (`phase7_e11_qname_hop2_sft.ipynb`) already packs: q+name hop2 + cond re-rerank + mild merge + SFT filters + SynthTwoHop. TyDi / auto-wiki remain **optional next** if another submit exists.

### 2.2 Score bands

| Band | Meaning |
|------|---------|
| ~0.06 | Raw sample |
| ~0.28–0.32 | Hybrid + short decode / weak SFT |
| ~0.40–0.48 | Strong answer SFT **or** working 2-hop + rebuild SFT |
| ~0.55–0.70 | 2-hop harden + synth multi-hop loop |
| ~0.75–0.81+ | Strong hybrid + title hop + aligned SFT |
| ~0.90+ | Top board |

### 2.3 Submit discipline (UML state)

```mermaid
stateDiagram-v2
  [*] --> Build: one pipeline delta
  Build --> DecodeGate: train / merge candidate
  DecodeGate --> Reject: fail / v3b-like
  DecodeGate --> OneSubmit: pass
  Reject --> Build: fix, do not submit
  OneSubmit --> CompareLB: upload once
  CompareLB --> KeepBest: flat or down
  CompareLB --> Promote: clear gain
  KeepBest --> Build: next single delta
  Promote --> Build: next single delta
```

---

## 3. Our experiments — differences, structure, findings

### 3.1 Experiment timeline (UML)

```mermaid
flowchart LR
  E1["E1 ~0.28<br/>hybrid+rerank"] --> E4["E4 ~0.29<br/>multi-query"]
  E4 --> P3["e7 ~0.30<br/>early twohop"]
  P3 --> V3B["v3b 0.169<br/>BAD — discard"]
  P3 --> E8["e8 0.316<br/>title+2hop+SFT v4"]
  E8 --> E9["e9 0.322<br/>SFT v5 data mix"]
  E9 --> E10["e10 0.236 FAIL<br/>hop2_first+slots4+SFT v6"]
  E10 -->|rollback| E9
  E9 --> E11["e11 last-shot<br/>q+name + filters + synth"]
  E11 -.-> E12["e12 only if e11↑ + spare submits"]
```

### 3.2 Sample vs ours (UML class / component)

```mermaid
classDiagram
  direction LR

  class SamplePipeline {
    +retrievers: any allowlist combo
    +retrieve(): single hop
    +generator: Hub Qwen
    +no title model
    +no answer LoRA
  }

  class OurPipeline {
    +retrievers: BM25 + ruri only
    +retrieve(): two-hop wrap
    +titleModel: v4_title_merged
    +answerModel: v5 best / v7 e11
    +merge: hop2_first=False, slots=3, k=8
    +hop2Query: question + name
  }

  class TitleModel {
    +base: Qwen3.5-0.8B
    +data: JEMHop derivations
    +out: next article name | NONE
  }

  class AnswerModel {
    +base: Qwen3.5-0.8B
    +data: filtered allowed QA + synth
    +out: short JSON answer
  }

  SamplePipeline <|-- OurPipeline : extends
  OurPipeline *-- TitleModel
  OurPipeline *-- AnswerModel
```

### 3.3 Phase6 / e10 runtime pipeline (UML activity) — corrected

```mermaid
flowchart TB
  Q[Query] --> H1

  subgraph H1["Hop1"]
    B1[BM25] --> RRF1[RRF]
    D1[ruri] --> RRF1
    RRF1 --> RR1[ruri reranker]
    RR1 --> C1["contexts1 ≤8 chunks"]
  end

  C1 --> TP
  Q --> TP
  TP["title_prompt\nQuery + titles + body hints"]
  TP --> TM[Title model]
  TM --> N{name or NONE}

  N -->|NONE| C2E[contexts2 empty]
  N -->|name| H2

  subgraph H2["Hop2 query = article name"]
    B2[BM25] --> RRF2[RRF]
    D2[ruri] --> RRF2
    RRF2 --> RR2[reranker]
    RR2 --> C2["contexts2 ≤8 chunks"]
  end

  C1 --> M
  C2 --> M
  C2E --> M
  M["Merge: hop2 ≤4 first\n+ hop1 fill → 8 chunks"]
  M --> AP[answer_prompt]
  AP --> AM[Answer model v6]
  AM --> ANS[Answer JSON]
```

### 3.4 Sequence view (one question)

```mermaid
sequenceDiagram
  participant U as Question
  participant H1 as Hop1 hybrid
  participant T as Title model
  participant H2 as Hop2 hybrid
  participant M as Merge
  participant A as Answer model

  U->>H1: question
  H1-->>T: contexts1 (≤8 chunks)
  U->>T: question + titles
  T-->>H2: article_name (or NONE)
  alt name predicted
    H2-->>M: contexts2 (≤8 chunks)
  else NONE
    H2-->>M: empty
  end
  H1-->>M: contexts1
  M-->>A: final 8 chunks + question
  A-->>U: {answer, chunk_id}
```

### 3.5 Findings (linked to structure)

```mermaid
flowchart LR
  F1["e8: 162/301 answers changed<br/>LB +0.01 only"] --> C1["SFT rewrites style<br/>gold often not top enough"]
  F2["e9 data mix → 0.322"] --> C2["Retrieval/2-hop is bottleneck<br/>not another dataset swap"]
  F3["v3b → 0.169"] --> C3["Decode-gate + no lora_full"]
  F4["Top Slack 0.58–0.81"] --> C4["Name 2-hop + aligned SFT<br/>± question+name re-rerank"]
```

| Finding | Evidence | Implication |
|---------|----------|-------------|
| SFT alone insufficient | e8 162 diffs, tiny LB | Push gold via 2-hop / top rank |
| Data-mix plateau | e9 +0.006 | Don’t repeat mix-only submits |
| Bad SFT destroys score | v3b 0.169 | Always decode-gate |
| Crawl can dominate wall time | ~11–122 s/query | Cap keeps; avoid weight reload |
| **Aggressive hop2_first hurts** | **e10 0.236** vs e9 0.322 | Revert hop2_first/slots4; fix hop2 query |

### 3.6 Go / no-go after e10 — **RESOLVED**

**e10 LB = 0.23588 → keep e9 (0.322).** Old synth-only phase7/8 cancelled. Active notebook = **e11 last-shot pack**.

```mermaid
flowchart TD
  E10["e10 = 0.236 FAIL"] --> KEEP[Keep e9 0.322]
  KEEP --> E11["e11 last-shot notebook:\nq+name hop2 + cond re-rerank\nhop2_first=False slots=3\nSFT filters + SynthTwoHop\nrebuild on that retrieve"]
  E11 --> OK{LB > 0.322?}
  OK -->|yes + spare| NEXT[Optional: TyDi/auto-wiki slice\nor continue low LR]
  OK -->|no| BACK[Stay on e9]
```

Likely e10 failure modes (multi-delta — cannot isolate):
1. `hop2_first=True` + `slots=4` demoted hop1 gold
2. Hop2 query = **name only** → weak hop2 hits
3. Answer SFT v6 trained on that bad pack

---

## 4. Dataset investigation & usage plan

Local analysis (2026-11-29). Raw: [`data_analysis/dataset_stats.json`](data_analysis/dataset_stats.json), [`data_analysis/tydi_autowiki_stats.json`](data_analysis/tydi_autowiki_stats.json).  
Loaders: official URLs via `scripts/proxy_eval.py` — **no competition questions**.

### 4.1 Snapshot (human allowlist)

| Dataset | n | q med | a med | ≤5-char answers | Key risk |
|---------|--:|------:|------:|----------------:|----------|
| **JEMHopQA train** | 1059 | 30 | **4** | **72%** | comparison YES/NO ~33% |
| JEMHopQA train types | — | — | — | — | comparison **667** / compositional **392** |
| **NIILC** | 993 | **16** | **4** | 67% | long defs; 17% multi-answer |
| **JaQuAD** (8k cap) | 8000 | 29 | 5 | 57% | mostly single-hop extractive |
| **JSQuAD** valid | 4442 | 25 | 5 | 55% | 28% multi-span alts |

JEMHop **derivations**: ~100% have ≥2 article titles → ideal for **title 2-hop SFT**. Multi-hop supervision among human sets ≈ **JEMHop only**.

### 4.2 What “data understanding” means for us

```mermaid
flowchart TB
  subgraph Fit["Fits 0.8B short JSON + 2-hop"]
    J1[JEMHop compositional]
    J2[JEMHop titles/derivations]
    A1[JaQuAD short extractive]
    N1[NIILC short factoids filtered]
  end
  subgraph Risk["Noise for our setup"]
    R1[JEMHop comparison YES/NO]
    R2[NIILC long definitions]
    R3[Blind jemhop_upsample]
    R4[Raw auto-wiki dump]
  end
```

1. All human sets are **short-answer heavy** (median 3–5) → matches competition JSON.  
2. **Human ≠ clean:** NIILC essays + JEMHop YES/NO dominate if upsampled blindly.  
3. e8→e9 (drop JSQuAD, add NIILC+JaQuAD) changed flavor but **did not fix YES/NO upsample** and **did not add 2-hop density** → helps explain **+0.006 only**.  
4. Retrieval / hop2 quality still dominates over another naïve mix swap.

### 4.3 Mechanical filters (implemented for e11 SFT)

Wired in `scripts/build_sft_data.py` and `phase7_e11_qname_hop2_sft.ipynb`:

| Rule | Why | e11 setting |
|------|-----|-------------|
| JEMHop: scan **compositional first** | Multi-hop signal | `jemhop_prefer_compositional=True` |
| Cap YES/NO / comparison | Slack: YES/NO overdose hurts | `jemhop_yes_no_max_frac=0.12`, scan cap 180 |
| Upsample compositional (not blind) | Raise 2-hop share safely | `jemhop_upsample=3` |
| NIILC: drop `answer_len ≥ 40`; keep shortest | Kill definition essays | `niilc_max_answer_len=40` |
| Modest **SynthTwoHop** | Extra multi-hop volume | `use_synth_twohop=True`, keep≤500 |
| No JSQuAD / no abstain this run | Differentiate + short-answer focus | `use_jsquad=False`, `include_abstain=False` |
| Always `retrieve()` gold-in-context | Wiki snapshot ≠ our chunks | unchanged |

### 4.4 TyDi (JA primary) — findings & plan

HF `tydiqa` / `primary_task` only; **Japanese**. ~167k all-lang train; JA ≈ 8–10%. Local stream sample (~7.7k JA):

| Metric | Value |
|--------|------:|
| Unanswerable among JA | **~66%** |
| Answerable a median | **5** (≤15 chars **88%**) |
| YES/NO among answerable | **~22%** (YES ≫ NO) |
| q median | **17** (NIILC-like short) |

**Full-use plan (not in e11 last-shot — Colab time / untested):**

```mermaid
flowchart LR
  A[Stream primary_task] --> B[language == japanese]
  B --> C{answerable?}
  C -->|null ~66%| D[Drop for main SFT]
  C -->|span| E[len 1–20]
  C -->|YES/NO| F[Hard cap ~10%]
  E --> G[Our retrieve filter]
  F --> G
  G --> H[Add ≤1–3k rows to SFT]
```

- Role: **human** short ODQA amplifier (Raita-style). Not a JEMHop/title substitute.  
- Expected yield after filters: order **1–3k** rows. Prefer Drive cache + hop1-only membership filter if 2-hop crawl too slow.

### 4.5 auto-wiki-qa — findings & plan

`cl-nagoya/auto-wiki-qa`: **2.38M** machine QA. Sample: a median **5**, ≥40 chars only **2.3%** — shape fits short JSON, quality is the risk.

**Full-use plan (optional after e11 if spare submit):**

```mermaid
flowchart TB
  A[2.38M] --> B[Never full train]
  B --> C[Diverse subsample 20k–100k]
  C --> D[answer in text + len≤15]
  D --> E[Our retrieve filter]
  E --> F[Keep 1k–3k]
  F --> G[≤30–40% of final SFT]
```

- Use for **answer SFT** only (synth reranker FT often hurts).  
- Cap share so human core still dominates style.

### 4.6 Priority matrix & when to spend a submit

| Source | Human? | Multi-hop | Short-ans fit | Priority |
|--------|--------|-----------|---------------|----------|
| JEMHop compositional | yes | **strong** | excellent | **core / upsample** |
| JaQuAD + filtered NIILC | yes | weak | excellent | **core** |
| SynthTwoHop | no | medium | good if filtered | **in e11** |
| TyDi JA filtered | yes | weak | excellent | **next if spare** |
| auto-wiki filtered | no | weak | good | **next if spare** |
| JEMHop/TyDi YES/NO | yes | n/a | poor for LB | **cap hard** |

```mermaid
flowchart TD
  NOW[e11 last-shot] --> R[Fix hop2 + cond re-rerank]
  NOW --> F[Apply human filters + synth]
  R --> SUB[One LB submit]
  F --> SUB
  SUB --> WIN{> e9 0.322?}
  WIN -->|yes + budget| TY[Add TyDi JA ≤2k + auto-wiki ≤2k\nrebuild SFT once]
  WIN -->|no| HOLD[Keep e9; do not stack data]
```

---

## 5. One-page comparison

| | Sample | Winning pattern | Us (best = e9; e11 pending) |
|--|--------|-----------------|-----------------------------|
| Search | Flexible hybrid | Hybrid + **name 2-hop** | BM25+ruri+rerank + title 2-hop |
| Encoder | Stock allowlist | Stock (+ multi-dense optional) | Stock ruri |
| Generation | Hub Qwen + prompt | **Answer SFT** ≡ retrieve | Answer LoRA **v5** / e11 **v7** |
| Multi-hop | No | Title LLM + slots | e9 mild; e10 hop2_first=FAIL; e11 q+name |
| Data | — | Filtered + synth multi-hop | Filters + synth in e11; TyDi/auto-wiki queued |
| LB | ~0.06–0.28 path | 0.55–0.81+ | **e9 0.322** / e10 0.236 discard |

---

## 6. References

- `rag_baseline.ipynb`  
- `phase5_niilc_jaquad_sft.ipynb` (e9), `phase7_e11_qname_hop2_sft.ipynb` (e11 last-shot)  
- `scripts/twohop_retrieve.py`, `build_title_sft.py`, `build_sft_data.py`, `notebook_util.py`  
- `SUBMIT_NOTEBOOKS.md`, `PHASE_NOTEBOOKS.md`  
- [`phase6_e10_pipeline.puml`](phase6_e10_pipeline.puml)  
- [`data_analysis/DATASET_CHARACTERISTICS.md`](data_analysis/DATASET_CHARACTERISTICS.md)  
- [`data_analysis/TYDI_AND_AUTOWIKI.md`](data_analysis/TYDI_AND_AUTOWIKI.md)  
