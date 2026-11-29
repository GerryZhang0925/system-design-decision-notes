---
name: ml-llm-competition
description: >-
  Playbook for ML and LLM competitions (leaderboard discipline, CV/proxy eval,
  ablation logging, RAG/LLM fine-tune priorities, submission budget). Use when
  the user works on Kaggle/Colab contests, LLM leaderboards, RAG bakeoffs, or
  asks how to climb scores efficiently under limited submits.
---

# ML / LLM competition playbook

## Submission discipline
- Treat submits as scarce. Change one major factor per submit.
- Keep an internal metric that correlates with LB (proxy/CV). Never tune only on LB.
- Log every run: config hash, data version, metric, submit score.

## Diagnosis order
1. Measure error modes (retrieval vs ranking vs generation vs format).
2. Fix the dominant bottleneck first.
3. Re-measure proxy before the next submit.

## LLM / RAG contests
- Prefer train/inference format parity (same prompt, schema, context layout).
- Synthetic data: quality > quantity; narrow templates can hurt general QA.
- Retrieval changes and SFT context construction must stay aligned.
- On Colab: checkpoint to durable storage; separate heavy retrieve from vLLM when RAM-bound.

## Classic ML contests
- Strong baseline → leakage check → CV reliability → feature/model ablations.
- Ensemble late; don’t ensemble noise.

## Deliverables hygiene
- Reproducible seeds, pinned deps when required, clear README of what was submitted.
