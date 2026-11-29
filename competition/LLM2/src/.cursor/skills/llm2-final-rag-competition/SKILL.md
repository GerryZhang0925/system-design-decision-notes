---
name: llm2-final-rag-competition
description: >-
  Guides the LLM講座2 2026 final RAG competition (Japanese Wikipedia QA,
  submission.json with answer+chunk, Colab T4, allowed models/datasets only).
  Use when working in ~/LLM2, improving RAG score, SFT/proxy eval, Colab resume,
  or competition rules/strategy for this final assignment.
---

# LLM講座2 2026 最終課題コンペ

## Hard rules
- Colab execution; no external APIs; no chunk edits; no competition `questions.json` for train/tune/analysis.
- DL models only from the allowlist (encoders/rerankers/`Qwen/Qwen3.5-0.8B` + their fine-tunes).
- Generation side: change prompt + inference params (and fine-tuned Qwen3.5-0.8B); keep submission JSON schema from baseline.
- Search code may change; keep `retrieve` → `generation_inputs` interface.
- Allowed datasets only for train/eval/HP (JEMHopQA, JSQuAD, …); mechanical corpus filter OK.
- Submission budget is limited (~50); do not burn submits on tiny HP sweeps.

## Current strategy (priority)
1. Use **phase notebooks** (cold start → `submission.json`); do not chain Colab kernels.
2. **Best LB: e9 = 0.322.** Failed: **e10 = 0.236** (hop2_first+slots4+SFT v6), **v3b = 0.169** — do not reuse.
3. **Do not run phase7/phase8** (they gated on e10≥0.40).
4. **Last-shot notebook:** **`phase7_e11_qname_hop2_sft.ipynb`** (`e11_qname_hop2_sft`) — q+name hop2 + cond re-rerank + mild merge + SFT filters (compositional/YES-NO/NIILC) + SynthTwoHop + `run_logged`. Bar: LB > 0.322. Sync full `scripts/`.

## Key files
- `phase0`…`phase4_score_climb.ipynb` / **`phase5_niilc_jaquad_sft.ipynb`**
- `SCORE_CLIMB_COLAB.md`, `STRATEGY_TO_WIN.md`, `COLAB_RESUME.md`, `COLAB_RUNBOOK.md`
- `scripts/`: `build_sft_data.py` (`use_niilc`/`use_jaquad`), `proxy_eval.py` (`load_niilc`/`load_jaquad`), `scaffold_phase_notebooks.py` (`phase5`)

## Colab ops
- Put small artifacts on Drive (`generation_inputs`, `submission`, `sft/`, `proxy/`). Full `rag_data` needs >>5GB; often keep on `/content`.
- Step1.3 re-downloads if data is under `/content`; optional Drive `LOCAL_DATA` only if space allows.
- After Step7.2, `bm25`/`reranker` are freed — do not heavy-retrieve beside vLLM (RAM crash). Use two-phase proxy E2E.
- Phase A SFT: checkpoints under `sft/checkpoints/`. Phase B: `qwen35_lora/checkpoint-*` + `--resume`.

## After SFT
1. Merge LoRA → `sft/qwen35_merged`
2. Point `GENERATOR["model"]` to merged path
3. Reuse `generation_inputs` if retrieval unchanged; set `RESUME_GENERATION=False` for full regen
4. One submit for LB calibration

## More detail
- See [reference.md](reference.md) for score log and anti-patterns.
---

# (end)
