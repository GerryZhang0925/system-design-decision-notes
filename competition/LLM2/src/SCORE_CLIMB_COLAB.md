# Score Climb past 0.30 (Colab)

## Active: Phase 5 (`phase5_niilc_jaquad_sft.ipynb`, `RUN_ID=e9_niilc_jaquad_sft`)

e8 scored **0.31561** (162/301 answers changed vs base030). Next lever = **answer SFT data**, not title retrain.

Upload `scripts/` + **`phase5_niilc_jaquad_sft.ipynb`**. Fresh runtime. Need Drive `sft/v4_title_merged` from phase4.

| Step | What | LB |
|------|------|----|
| 0.1 → Restart → Run All from 1.1 | Full notebook path | 0 |
| Freeze e8 | `submission_e8_0315.json` | 0 |
| Reuse title + 2-hop | copy `v4_title_merged` → `/content/qwen35_title_merged_v4` | 0 |
| Reuse e8 `generation_inputs` | skip 301 retrieve if present | 0 |
| Answer SFT v5 | NIILC+JaQuAD+JEMHop, **no JSQuAD**, lr=2e-5, attn-only ~2ep | 0 |
| Decode gate | stop on fail | 0 |
| Merge + gen | `qwen35_merged_v5` | **1** if gate OK; success ≥0.40 |

## Phase 4 (done — e8 0.315)

End-to-end notebook: **`phase4_score_climb.ipynb`** (`RUN_ID=e8_title_twohop_sft`).

| Step | Notebook cell | LB submits |
|------|----------------|------------|
| 0 | Freeze `e7_twohop_sft/submission.json` → `submission_base030.json` | 0 |
| 1–5 | Same BM25+ruri+rerank pipeline as Phase3 | 0 |
| Title SFT | JEMHopQA derivations → `v4_title_lora` → merge (attn-only, 2 epochs) | 0 |
| 2-hop wrap | Title merge used for “next article name” | 0 |
| Retrieval proxy | Stratified JEMHop/JSQuAD R@k (`proxy_retrieval_report`) | 0 |
| Answer SFT v4 | Same retrieve; no abstain; `jemhop_upsample=2`; 2 epochs; **no `lora_full`** | 0 |
| Decode gate | `sample_decode_gate.py` vs base — stop if REJECT HINT | 0 |
| Merge + gen | Only if `DECODE_GATE_OK` | **1** if better than base030 |
| Optional | `train_reranker.py` if still flat — then rebuild retrieve+SFT | 0–1 later |

## Rollback

```bash
python scripts/freeze_baseline.py \
  --run_dir /content/drive/MyDrive/LLM講座最終コンペ_work/e7_twohop_sft
```

If v4 fails LB: regenerate with Hub `Qwen/Qwen3.5-0.8B` on the **e7** `generation_inputs` (already proven identical to ~0.30). Do **not** resubmit an identical file.

## Anti-patterns (do not)

- `lora_full` + 800 steps without decode gate (v3b → 0.169)
- Extra dense embed (BGE)
- Prompt rule stacking
- Trusting answer-EM proxy alone
- Resubmitting `submission_base030.json` unchanged
