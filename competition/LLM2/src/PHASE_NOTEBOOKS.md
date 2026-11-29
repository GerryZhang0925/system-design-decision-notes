# Phase notebooks (Score Climb)

Each notebook is **standalone**: Runtime restart → Run All → `submission.json`.  
Do **not** attach variables from another notebook session. Drive files only.

| Phase | File | RUN_ID | Output |
|------:|------|--------|--------|
| 5 | `phase5_niilc_jaquad_sft.ipynb` | `e9_niilc_jaquad_sft` | **best 0.322** |
| 6 | `phase6_e10_twohop_rebuild_sft.ipynb` | `e10_twohop_rebuild_sft` | **FAIL 0.236** |
| **7** | **`phase7_e11_qname_hop2_sft.ipynb`** | `e11_qname_hop2_sft` | **last-shot pack** |

Details: [`SUBMIT_NOTEBOOKS.md`](SUBMIT_NOTEBOOKS.md)

```bash
python scripts/scaffold_phase_notebooks.py phase7
```

Upload **entire** `scripts/` + the notebook before Colab Run All.
