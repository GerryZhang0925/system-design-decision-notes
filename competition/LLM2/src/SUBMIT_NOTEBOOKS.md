# One notebook = one LB submit

Upload latest **`scripts/`** (all of it) + the phase notebook. **Fresh runtime** each time.

| Order | Notebook | RUN_ID | When to run | Success bar |
|------:|----------|--------|-------------|------------:|
| done | `phase5_niilc_jaquad_sft.ipynb` | `e9_niilc_jaquad_sft` | done | **0.322 best floor** |
| fail | `phase6_e10_twohop_rebuild_sft.ipynb` | `e10_twohop_rebuild_sft` | discard | 0.236 |
| **LAST** | **`phase7_e11_qname_hop2_sft.ipynb`** | `e11_qname_hop2_sft` | **next / maybe final** | **> 0.322** |

## e11 last-shot pack (all in one notebook)

**Retrieve**
- Hop2 query = `question + name`
- Conditional re-rerank if title ≠ NONE
- `hop2_first=False`, `HOP2_SLOTS=3`
- Title model reuse (`v4_title_merged`); body title hints
- Force rebuild `generation_inputs`

**Answer SFT**
- JEMHop compositional-first + YES/NO ≤12%
- NIILC answers length <40
- JaQuAD + NIILC + JEMHop + modest SynthTwoHop
- No JSQuAD / no abstain; compositional upsample ×3
- Train ≡ prod retrieve; decode gate; merge; full regen

**Ops**
- Train / decode / merge stream via `run_logged`
- `importlib.reload` for `twohop_retrieve` / `build_sft_data`

**Not in this run (too risky for untested last shot):** TyDi / auto-wiki ingest.

## How to run
1. Sync Drive `scripts/` + notebook
2. Fresh runtime → `[step0.1]` → **Restart**
3. **Run All** from `[step1.1]`
4. Need `sft/v4_title_merged`
5. Upload `WORK_DIR/e11_qname_hop2_sft/submission.json` **once** only if decode gate passed
