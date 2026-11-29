# Allowed dataset characteristics (local analysis)

Date: 2026-11-29  
Raw stats: [`dataset_stats.json`](dataset_stats.json)  
Loaders: official GitHub URLs via `scripts/proxy_eval.py` (no competition questions).

---

## 1. Snapshot table

| Dataset | n | q len median | answer len median | multi-answer % | answers ≤5 chars % | notes |
|---------|--:|-------------:|------------------:|---------------:|-------------------:|-------|
| **JEMHopQA train** | 1059 | 30 | **4** | 0 | **72%** | multi-hop; many YES/NO |
| JEMHopQA dev | 120 | 28 | 3 | 0 | 78% | proxy-sized |
| **NIILC** (dev+test) | 993 | **16** | **4** | **17%** | 67% | open-domain; some long defs |
| **JaQuAD** (8k cap) | 8000 | 29 | 5 | 0 | 57% | extractive SQuAD-like |
| **JSQuAD** valid | 4442 | 25 | 5 | **28%** | 55% | extractive; alt spans |
| JSQuAD train (5k cap) | 5000 | 25 | 5 | 0* | 55% | *loader keeps first variants differently |

\* Train JSQuAD in our loader often collapses to one string per QA in the capped path; valid shows multi-span clearly.

---

## 2. Per-dataset reading

### JEMHopQA — best multi-hop signal, but YES/NO heavy
- Types (train): **comparison 667** / **compositional 392**
- Derivations: **100% have ≥2 article titles** (hist: 2→1009, 3→37, 4→13) → ideal for title 2-hop SFT
- Answer style: very short (median 4). Top answers: **YES 179, NO 174** (~33% of train is YES/NO)
- Comparison example: broadcast-count style → `あまちゃん`
- Compositional example: multi-fact → `794年`

**Implication:** Good for 2-hop / title model.  
`jemhop_upsample=2` **also upsamples YES/NO** — matches Slack “YES/NO 増やしすぎて悪化”. Prefer upsample **compositional only**, or down-weight comparison YES/NO.

### NIILC — shortest questions, noisier gold
- Shortest questions (median **16** chars) — close to “ultra short factoid”
- **17% multi-answer** (up to 20 answers); good for open-domain but ambiguous for single `chunk_id` JSON
- Mostly short answers, but **definition-style long strings** exist (50–80+ chars), e.g. 発泡酒 vs 麦酒, トラウマ, 三原色
- Common answers: country names (フランス, 日本, …)

**Implication:** Useful for short-answer habit, but need mechanical filters:
- drop answers with `len ≥ 40` (or ≥30)
- for multi-answer, keep **shortest** gold only (or skip if >3 answers)

### JaQuAD — clean extractive, diverse question skills
- Answer median 5; almost no multi-answer in our parse
- Question types (shard sample): Multiple sentence reasoning, syntactic/lexical variation, logical reasoning, world knowledge
- Common answers again geo/year style

**Implication:** Solid extractive backbone (what e9 used). Less multi-hop than JEMHop. Less YES/NO pollution than JEMHop comparison.

### JSQuAD — similar length to JaQuAD; valid has many alt answers
- Valid: **28% multi-answer** (span variants, e.g. `小笠原諸島` vs longer phrase)
- Median answer 5; ~0.5% very long (≥40)

**Implication:** Fine for extractive SFT; multi-gold is normal for EM-style metrics. We dropped it in e9/e10 to change mix — not because it is “bad”, but to differentiate from e8.

---

## 3. Cross-cutting insights (what “理解” means here)

```mermaid
flowchart TB
  subgraph Fit["Fits our 0.8B short JSON + 2-hop"]
    J1[JEMHop compositional]
    J2[JEMHop titles/derivations]
    A1[JaQuAD short extractive]
    N1[NIILC short factoids filtered]
  end
  subgraph Risk["Risk / noise for our setup"]
    R1[JEMHop comparison YES/NO ~33%]
    R2[NIILC long definitions]
    R3[NIILC many alternate answers]
    R4[Blind jemhop_upsample]
  end
```

1. **All human datasets are short-answer heavy** (median 3–5 chars) → matches competition style; good.  
2. **“Human ≠ clean”:** NIILC long definitions + multi-gold; JEMHop YES/NO dominance.  
3. **Multi-hop supervision ≈ JEMHop only** among these (derivations). JaQuAD/JSQuAD/NIILC are mostly single-hop extractive / ODQA.  
4. Our e8→e9 swap (drop JSQuAD, add NIILC+JaQuAD) changed flavor but **did not remove YES/NO upsample issue** and **did not add real 2-hop density** beyond JEMHop. That helps explain **+0.006 only**.

---

## 4. Recommended mechanical filters (next SFT, if any)

| Rule | Why |
|------|-----|
| JEMHop: upsample **compositional** only (or cap YES/NO ≤10–15%) | Avoid comparison overdose |
| NIILC: drop `max(answer_len) ≥ 40` | Kill definition essays |
| NIILC: if `n_answers > 3`, skip or keep shortest only | Single chunk_id training |
| Keep JaQuAD / filtered NIILC / JEMHop compositional as core | Balance extractive + multi-hop |
| Proxy: track **compositional / 2-hop** EM separately from YES/NO | Align with LB-relevant slice |

---

## 5. Honesty vs Raita’s “データ特性理解”

| | Raita-style | This analysis |
|--|-------------|---------------|
| Stats + samples by dataset | — | **Done (local)** |
| Type-wise proxy splits + per-change tracking | Strong | **Not yet wired into eval** |
| Iterative “failed method was bad data” loops | Strong | **Pending** |

We now have a **first real dataset read**. Next value is applying the filters above in one SFT rebuild—not more abstract analysis.

### Follow-up digs
- TyDi (JA primary) + auto-wiki-qa: [`TYDI_AND_AUTOWIKI.md`](TYDI_AND_AUTOWIKI.md)
