#!/usr/bin/env python3
"""Clone rag_baseline.ipynb into phase1/2/3 end-to-end notebooks with frozen configs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "rag_baseline.ipynb"

# Paste at top of any cell that launches train/merge/decode via subprocess.
# Colab ipykernel OutStream is not a real FD — child stdout vanishes with call/check_call.
RUN_LOGGED_IMPORT = '''try:
    from notebook_util import run_logged
except ImportError:
    import os, subprocess, sys as _sys
    def run_logged(cmd, check=True, env=None, cwd=None):
        cmd = list(cmd)
        if cmd and cmd[0] == _sys.executable and (len(cmd) < 2 or cmd[1] != "-u"):
            cmd = [_sys.executable, "-u", *cmd[1:]]
        e = os.environ.copy()
        e["PYTHONUNBUFFERED"] = "1"
        if env:
            e.update(env)
        print("[run_logged]", " ".join(cmd), flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=e, cwd=cwd)
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
        print(f"[run_logged] exit={rc}", flush=True)
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        return rc
'''


def _src(lines: list[str]) -> list[str]:
    return [ln if ln.endswith("\n") else ln + "\n" for ln in lines]


def _cell(ctype: str, lines: list[str], **meta) -> dict:
    c = {"cell_type": ctype, "metadata": meta, "source": _src(lines)}
    if ctype == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c


def _join(cell: dict) -> str:
    return "".join(cell.get("source") or [])


def _set_source(cell: dict, text: str) -> None:
    cell["source"] = _src(text.split("\n"))


def load_base() -> dict:
    return json.loads(BASE.read_text(encoding="utf-8"))


def find_cell(nb: dict, prefix: str) -> int:
    for i, c in enumerate(nb["cells"]):
        if _join(c).lstrip().startswith(prefix):
            return i
    raise KeyError(prefix)


def patch_config(text: str, *, run_id: str, phase: str) -> str:
    text = text.replace(
        'RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]  # E1: ハイブリッド検索',
        'RETRIEVERS = ["bm25", "ruri"]  # Phase: BM25 + Ruri only',
    )
    text = text.replace(
        'RUN_ID = "e4_multiquery_heuristic"',
        f'RUN_ID = "{run_id}"',
    )
    text = text.replace(
        "RERANK_CANDIDATES = 75  # E4: slightly wider pool before rerank            # リランクにかける件数（統合結果の上位から）",
        "RERANK_CANDIDATES = 50  # Phase default",
    )
    text = text.replace(
        "CONTEXT_TOP_K = 8   # E4: fewer distractors for 0.8B                # 生成モデルに渡すチャンク数",
        "CONTEXT_TOP_K = 10  # Phase default",
    )
    banner = (
        f"# [step1.1 config] PHASE={phase} — edit ONLY this cell's knobs\n"
        f"PHASE = {phase!r}\n"
        "SKIP_PROXY_EVAL = True  # keep phase notebooks lean; use phase0 for proxy\n"
        "USE_MULTI_QUERY = False  # locked off for phase1–3 base retrieve\n"
    )
    if text.startswith("# [step1.1 config]"):
        text = banner + "\n".join(text.split("\n")[1:])
    return text


def patch_gen_config(text: str, *, model: str, revision: str | None) -> str:
    # deterministic-ish extraction settings
    text = text.replace('"temperature": 0.2,', '"temperature": 0.1,')
    text = text.replace('"presence_penalty": 0.0,', '"presence_penalty": 0.0,  # keep low')
    text = text.replace(
        '"model": "Qwen/Qwen3.5-0.8B",',
        f'"model": {model!r},',
    )
    if revision is None:
        text = text.replace(
            '"revision": "2fc06364715b967f1860aea9cf38778875588b17",',
            '"revision": None,  # local merged path',
        )
    # presence already 0; also bump comment
    if "PHASE generator lock" not in text:
        text = text.replace(
            "# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ\n",
            "# [step7.1 generation-config] PHASE generator lock\n",
        )
    return text


def patch_multiquery(text: str) -> str:
    return text.replace("USE_MULTI_QUERY = True", "USE_MULTI_QUERY = False")


ONDEMAND_DENSE_PIPELINE = '''# [step5.1 pipeline]

SEARCHERS = {}
if "bm25" in RETRIEVERS:
    SEARCHERS["bm25"] = lambda query: bm25.search(query)


def _ensure_dense_query(name: str, query: str):
    """DENSE_RESULTS miss → embed+search one query (needed for proxy / 2-hop titles)."""
    cache = DENSE_RESULTS.setdefault(name, {})
    if query in cache:
        return cache[query]
    extra = search_dense_index(name, [query])
    cache.update(extra)
    if query not in cache:
        raise RuntimeError("search_dense_index did not return query: %r" % query)
    return cache[query]


for name in DENSE_NAMES:
    SEARCHERS[name] = (lambda n: (lambda q: _ensure_dense_query(n, q)))(name)


def rrf(results, k=RRF_K):
    # results: {検索名: [(chunk_id, スコア), ...]}。順位だけを使う
    scores = {}
    for ranked in results.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


# 統合方法の一覧。FUSION で名前を指定する。戻り値は chunk_id のリスト（関連が高い順）
FUSIONS = {
    "rrf": rrf,
}


def fuse(results):
    if len(results) == 1:   # 検索が1つなら統合しない
        ranked = [cid for cid, _ in next(iter(results.values()))]
    else:
        ranked = FUSIONS[FUSION](results)
    return ranked[:FUSED_TOP_K]


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused[:CONTEXT_TOP_K]
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(query, [c["title"] + "\\n" + c["text"] for c in contexts])
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        contexts = [contexts[i] for i in order[:CONTEXT_TOP_K]]
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]
'''


def patch_step51_ondemand(nb: dict) -> None:
    """Replace cache-only dense SEARCHERS with on-demand embed (proxy / 2-hop safe)."""
    i = find_cell(nb, "# [step5.1 pipeline]")
    _set_source(nb["cells"][i], ONDEMAND_DENSE_PIPELINE)


def patch_step8(text: str) -> str:
    text = text.replace(
        "RESUME_GENERATION = True  # False にすると最初から生成し直す",
        "RESUME_GENERATION = False  # Phase first submit: always regenerate",
    )
    # ensure sys.path for resume_cache
    if "sys.path.insert" not in text:
        text = (
            "# [step8.1 generation]\n"
            "import sys\n"
            "from pathlib import Path\n"
            "for _p in [\n"
            '    "/content/LLM2/scripts",\n'
            '    "/content/drive/MyDrive/LLM2/scripts",\n'
            '    str(Path.cwd() / "scripts"),\n'
            "]:\n"
            "    if Path(_p).is_dir() and _p not in sys.path:\n"
            "        sys.path.insert(0, _p)\n"
            + text
        )
    return text


def patch_generator_vllm(text: str) -> str:
    """Local model: omit revision=None; trust_remote_code; Colab fileno patch already present."""
    old = (
        '        self.llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"],\n'
        '                       max_model_len=spec["max_model_len"], gpu_memory_utilization=spec["gpu_memory_utilization"],\n'
        '                       enforce_eager=spec["enforce_eager"], seed=SEED, **extra)\n'
    )
    new = (
        "        llm_kwargs = dict(model=spec[\"model\"], dtype=spec[\"dtype\"],\n"
        "                          max_model_len=spec[\"max_model_len\"],\n"
        "                          gpu_memory_utilization=spec[\"gpu_memory_utilization\"],\n"
        "                          enforce_eager=spec[\"enforce_eager\"], seed=SEED,\n"
        "                          trust_remote_code=True, **extra)\n"
        "        if spec.get(\"revision\"):\n"
        "            llm_kwargs[\"revision\"] = spec[\"revision\"]\n"
        "        self.llm = LLM(**llm_kwargs)\n"
    )
    if old in text:
        text = text.replace(old, new)
    return text


BOOTSTRAP = '''# [phase bootstrap] scripts on path + run_log helper
import sys, os, gc
from pathlib import Path
for _p in [
    "/content/LLM2/scripts",
    "/content/drive/MyDrive/LLM2/scripts",
    str(Path.cwd() / "scripts"),
    "/home/ubuntu/LLM2/scripts",
]:
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)
print("scripts path ok", [p for p in sys.path if p.endswith("scripts")][:3])

def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
'''


PHASE1_CHECKLIST = '''# [phase1 submit checklist]
from run_log import append_run_log
sub = os.path.join(RUN_DIR, "submission.json")
print("=" * 60)
print("PHASE1 DONE")
print("submission:", sub, "exists=", os.path.isfile(sub))
print("RETRIEVERS:", RETRIEVERS)
print("GENERATOR:", GENERATOR["model"])
print("Upload THIS file once to the LB. Runtime restart before Phase2 notebook.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="1", run_id=RUN_ID, retrievers=RETRIEVERS,
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=GENERATOR["model"], notes="phase1 notebook complete; fill lb_score after submit",
)
'''


PHASE2_SFT = '''# [phase2 SFT] build (no abstain) → train → merge → point GENERATOR at merged
import os, shutil, subprocess, sys
from pathlib import Path

SFT_DIR = os.path.join(WORK_DIR, "sft", "v2_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v2_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v2_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v2"
os.makedirs(SFT_DIR, exist_ok=True)

from build_sft_data import build_sft_dataset

def _retrieve_for_sft(q):
    return retrieve(q)

print("[phase2] building SFT data with THIS notebook retrieve() ...")
paths = build_sft_dataset(
    _retrieve_for_sft,
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=900,
    jsquad_train_max_keep=2000,
)
print(paths)

script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
cmd = [
    sys.executable, str(script_train),
    "--train_chat", paths["train_chat"],
    "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR,
    "--max_steps", "800",
    "--max_length", "1536",
    "--batch_size", "1",
    "--grad_accum", "8",
    "--lr", "5e-5",
    "--lora_r", "16",
    "--lora_full",
    "--resume",
]
print("[phase2] train:", " ".join(cmd))
subprocess.check_call(cmd)

script_merge = script_train.parent / "merge_lora.py"
subprocess.check_call([
    sys.executable, str(script_merge),
    "--adapter_dir", ADAPTER_DIR,
    "--out_dir", MERGED_DRIVE,
])

# local copy for vLLM
if os.path.isdir(MERGED_LOCAL):
    shutil.rmtree(MERGED_LOCAL)
shutil.copytree(MERGED_DRIVE, MERGED_LOCAL)
GENERATOR["model"] = MERGED_LOCAL
GENERATOR["revision"] = None
print("[phase2] GENERATOR ->", GENERATOR["model"])
'''


PHASE2_CHECKLIST = '''# [phase2 submit checklist]
from run_log import append_run_log
sub = os.path.join(RUN_DIR, "submission.json")
print("=" * 60)
print("PHASE2 DONE")
print("submission:", sub)
print("model:", GENERATOR["model"])
print("Upload ONCE. Do not reuse Phase1 kernel.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="2", run_id=RUN_ID, retrievers=RETRIEVERS,
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=str(GENERATOR.get("model")), notes="phase2 SFT v2 complete",
)
'''


PHASE3_TWOHOP = '''# [phase3] wrap retrieve() with article-name 2-hop using base/title-capable generate
import os, json
from twohop_retrieve import retrieve_twohop

HOP2_SLOTS = 3
TOTAL_K = CONTEXT_TOP_K
_base_retrieve = retrieve

# Lightweight title generator via transformers if vLLM not up yet; after generator exists, prefer it.
_title_backend = {"mode": "hf"}

def _generate_title_hf(prompt: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen3.5-0.8B"
    rev = "2fc06364715b967f1860aea9cf38778875588b17"
    if "_title_tok" not in globals():
        global _title_tok, _title_model
        _title_tok = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=True)
        _title_model = AutoModelForCausalLM.from_pretrained(
            mid, revision=rev, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
        _title_model.eval()
    messages = [{"role": "user", "content": prompt}]
    try:
        text = _title_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = _title_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _title_tok(text, return_tensors="pt").to(_title_model.device)
    with torch.no_grad():
        out = _title_model.generate(**inputs, max_new_tokens=32, do_sample=False)
    gen = _title_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


def retrieve(question):
    # After VLLMGenerator exists, use it for titles if available
    def gen(prompt: str) -> str:
        if "generator" in globals() and generator is not None and hasattr(generator, "llm"):
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=32, temperature=0.0, seed=SEED)
            outs = generator.llm.chat(
                [[{"role": "user", "content": prompt}]],
                sp,
                use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            return outs[0].outputs[0].text
        return _generate_title_hf(prompt)

    pack = retrieve_twohop(
        question,
        hop1_retrieve=_base_retrieve,
        generate_title=gen,
        total_k=TOTAL_K,
        hop2_slots=HOP2_SLOTS,
    )
    return pack["contexts"]

print("[phase3] retrieve() wrapped with 2-hop; HOP2_SLOTS=", HOP2_SLOTS)
'''


PHASE3_TITLE_SFT = '''# [phase3 optional] title-head SFT data (JEMHopQA derivations) — train small LoRA then merge if desired
# Default: skip heavy title train if SKIP_TITLE_SFT=True; 2-hop still works with base Qwen.
SKIP_TITLE_SFT = True
if not SKIP_TITLE_SFT:
    from build_title_sft import build_title_sft
    import subprocess, sys
    from pathlib import Path
    TITLE_DIR = os.path.join(WORK_DIR, "sft", "v3_title")
    paths = build_title_sft(out_dir=TITLE_DIR, max_examples=800)
    script_train = next(
        Path(p) / "train_sft_lora.py"
        for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
        if (Path(p) / "train_sft_lora.py").is_file()
    )
    adapter = os.path.join(WORK_DIR, "sft", "v3_title_lora")
    subprocess.check_call([
        sys.executable, str(script_train),
        "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
        "--out_dir", adapter, "--max_steps", "400", "--max_length", "512",
        "--lr", "5e-5", "--lora_full", "--resume",
    ])
    print("[phase3] title adapter at", adapter)
else:
    print("[phase3] SKIP_TITLE_SFT=True (use base Qwen for article names)")
'''


PHASE3_ANSWER_SFT = '''# [phase3] rebuild ANSWER SFT on 2-hop retrieve(), then merge for generator
import os, shutil, subprocess, sys
from pathlib import Path
from build_sft_data import build_sft_dataset

SFT_DIR = os.path.join(WORK_DIR, "sft", "v3_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v3_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v3_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v3"

paths = build_sft_dataset(
    retrieve,  # 2-hop wrapped
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=900,
    jsquad_train_max_keep=2000,
)
script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
subprocess.check_call([
    sys.executable, str(script_train),
    "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR, "--max_steps", "800", "--max_length", "1536",
    "--lr", "5e-5", "--lora_full", "--resume",
])
subprocess.check_call([
    sys.executable, str(script_train.parent / "merge_lora.py"),
    "--adapter_dir", ADAPTER_DIR, "--out_dir", MERGED_DRIVE,
])
if os.path.isdir(MERGED_LOCAL):
    shutil.rmtree(MERGED_LOCAL)
shutil.copytree(MERGED_DRIVE, MERGED_LOCAL)
GENERATOR["model"] = MERGED_LOCAL
GENERATOR["revision"] = None
print("[phase3] GENERATOR ->", GENERATOR["model"])
'''


PHASE3_CHECKLIST = '''# [phase3 submit checklist]
from run_log import append_run_log
sub = os.path.join(RUN_DIR, "submission.json")
print("=" * 60)
print("PHASE3 DONE — 2-hop + rebuilt SFT")
print("submission:", sub)
print("Upload ONCE.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="3", run_id=RUN_ID, retrievers=list(RETRIEVERS)+["twohop"],
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=str(GENERATOR.get("model")), notes="phase3 twohop sft complete",
)
'''


def apply_common(nb: dict, *, phase: str, run_id: str, model: str, revision) -> None:
    # banner replace cells 0-1
    nb["cells"][0] = _cell(
        "markdown",
        [
            f"# PHASE {phase}: end-to-end Colab notebook",
            "",
            "**Cold start → `submission.json`.** Do not attach another notebook's kernel.",
            "Runtime → Restart session, then Run All from the top.",
            "",
            f"- Locked `RUN_ID`: `{run_id}`",
            "- Retrievers: `bm25` + `ruri` + Ruri rerank",
            "- Old `rag_baseline.ipynb` / `sft_qwen_rag.ipynb` are reference only",
        ],
    )
    nb["cells"][1] = _cell(
        "markdown",
        [
            "## Anti-mistake rules",
            "1. Fresh runtime before this notebook",
            "2. Only durable handoff = Drive files",
            "3. Do not write into `e4_multiquery_heuristic` or old `qwen35_lora`",
            "4. First generation pass uses `RESUME_GENERATION=False`",
        ],
    )

    i_cfg = find_cell(nb, "# [step1.1 config]")
    _set_source(nb["cells"][i_cfg], patch_config(_join(nb["cells"][i_cfg]), run_id=run_id, phase=phase))

    # insert bootstrap after config
    nb["cells"].insert(i_cfg + 1, _cell("code", BOOTSTRAP.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    _set_source(nb["cells"][i_mq], patch_multiquery(_join(nb["cells"][i_mq])))

    i_g = find_cell(nb, "# [step7.1 generation-config]")
    _set_source(
        nb["cells"][i_g],
        patch_gen_config(_join(nb["cells"][i_g]), model=model, revision=revision),
    )

    i_v = find_cell(nb, "# [step7.2 generator]")
    _set_source(nb["cells"][i_v], patch_generator_vllm(_join(nb["cells"][i_v])))

    i_s = find_cell(nb, "# [step8.1 generation]")
    _set_source(nb["cells"][i_s], patch_step8(_join(nb["cells"][i_s])))


def write_nb(nb: dict, path: Path) -> None:
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, "cells=", len(nb["cells"]))


def make_phase1() -> None:
    nb = load_base()
    apply_common(
        nb,
        phase="1",
        run_id="e5_bm25_ruri_det",
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    nb["cells"].append(_cell("code", PHASE1_CHECKLIST.split("\n")))
    write_nb(nb, ROOT / "phase1_bm25_ruri_det.ipynb")


def make_phase2() -> None:
    nb = load_base()
    apply_common(
        nb,
        phase="2",
        run_id="e6_sft_v2",
        model="Qwen/Qwen3.5-0.8B",  # overwritten after SFT
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    # Insert SFT block before generator (step7.2)
    i_v = find_cell(nb, "# [step7.2 generator]")
    nb["cells"].insert(
        i_v,
        _cell(
            "markdown",
            [
                "## Phase 2 — SFT (no abstain) on this notebook's retrieve()",
                "Runs before vLLM load. Uses `include_abstain=False`.",
            ],
        ),
    )
    nb["cells"].insert(i_v + 1, _cell("code", PHASE2_SFT.split("\n")))
    # free GPU after SFT before vLLM: prepend to generator cell
    i_v2 = find_cell(nb, "# [step7.2 generator]")
    gen = _join(nb["cells"][i_v2])
    gen = (
        "# free GPU after training before vLLM\n"
        "free_gpu()\n"
        "import os\n"
        'os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")\n'
        + gen
    )
    _set_source(nb["cells"][i_v2], gen)
    nb["cells"].append(_cell("code", PHASE2_CHECKLIST.split("\n")))
    write_nb(nb, ROOT / "phase2_sft_v2.ipynb")


def make_phase3() -> None:
    nb = load_base()
    apply_common(
        nb,
        phase="3",
        run_id="e7_twohop_sft",
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    # After step5 pipeline / multi-query: wrap retrieve
    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(
        i_mq + 1,
        _cell("markdown", ["## Phase 3 — wrap `retrieve()` with article-name 2-hop"]),
    )
    nb["cells"].insert(i_mq + 2, _cell("code", PHASE3_TWOHOP.split("\n")))
    nb["cells"].insert(i_mq + 3, _cell("code", PHASE3_TITLE_SFT.split("\n")))

    i_v = find_cell(nb, "# [step7.2 generator]")
    nb["cells"].insert(
        i_v,
        _cell(
            "markdown",
            ["## Phase 3 — rebuild answer SFT on 2-hop contexts, then merge"],
        ),
    )
    nb["cells"].insert(i_v + 1, _cell("code", PHASE3_ANSWER_SFT.split("\n")))
    i_v2 = find_cell(nb, "# [step7.2 generator]")
    gen = _join(nb["cells"][i_v2])
    gen = (
        "free_gpu()\n"
        "import os\n"
        'os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")\n'
        + gen
    )
    _set_source(nb["cells"][i_v2], gen)
    nb["cells"].append(_cell("code", PHASE3_CHECKLIST.split("\n")))
    write_nb(nb, ROOT / "phase3_twohop_sft.ipynb")


PHASE4_FREEZE = '''# [phase4] Phase0 — freeze known-good ~0.30 submission (rollback; 0 LB submits)
from freeze_baseline import freeze_baseline_submission
BASELINE_RUN = os.path.join(WORK_DIR, "e7_twohop_sft")
try:
    freeze_baseline_submission(BASELINE_RUN, dest_name="submission_base030.json")
except FileNotFoundError as e:
    print("[phase4] freeze skipped:", e)
    print("Copy your ~0.30 submission.json into e7_twohop_sft/ first if missing.")
'''


PHASE4_TITLE = '''# [phase4] Title-head SFT from JEMHopQA derivations → merge → use for 2-hop titles
import os, shutil, subprocess, sys
from pathlib import Path
from build_title_sft import build_title_sft
''' + RUN_LOGGED_IMPORT + '''

SKIP_TITLE_SFT = False  # Score climb: invest in title-head (Slack 0.54)
TITLE_DIR = os.path.join(WORK_DIR, "sft", "v4_title")
TITLE_ADAPTER = os.path.join(WORK_DIR, "sft", "v4_title_lora")
TITLE_MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v4_title_merged")
TITLE_MERGED_LOCAL = "/content/qwen35_title_merged_v4"

if not SKIP_TITLE_SFT:
    paths = build_title_sft(out_dir=TITLE_DIR, max_examples=1200)
    script_train = next(
        Path(p) / "train_sft_lora.py"
        for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
        if (Path(p) / "train_sft_lora.py").is_file()
    )
    # peft pin (torchao conflicts); attn-only; ~2 epochs as max_steps (n/grad_accum*2)
    n_train = sum(1 for _ in open(paths["train_chat"], encoding="utf-8") if _.strip())
    steps_2ep = max(100, (n_train + 7) // 8 * 2)
    print("[phase4] title train script=", script_train, "n_train=", n_train, "max_steps=", steps_2ep)
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
    cmd = [
        sys.executable, "-u", str(script_train),
        "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
        "--out_dir", TITLE_ADAPTER,
        "--max_steps", str(steps_2ep), "--max_length", "512",
        "--batch_size", "1", "--grad_accum", "8",
        "--lr", "5e-5", "--lora_r", "16",
    ]
    print("[phase4] running:", " ".join(cmd))
    run_logged(cmd)
    run_logged([
        sys.executable, "-u", str(script_train.parent / "merge_lora.py"),
        "--adapter_dir", TITLE_ADAPTER, "--out_dir", TITLE_MERGED_DRIVE,
    ])
    if os.path.isdir(TITLE_MERGED_LOCAL):
        shutil.rmtree(TITLE_MERGED_LOCAL)
    shutil.copytree(TITLE_MERGED_DRIVE, TITLE_MERGED_LOCAL)
    print("[phase4] title merged ->", TITLE_MERGED_LOCAL)
else:
    print("[phase4] SKIP_TITLE_SFT=True")
'''


PHASE4_TWOHOP = '''# [phase4] wrap retrieve() with title-capable 2-hop (prefer v4 title merge)
import os
from twohop_retrieve import retrieve_twohop

HOP2_SLOTS = 3
TOTAL_K = CONTEXT_TOP_K  # prefer 8 if OOM / distractors; default from config
_base_retrieve = retrieve
_title_merged = "/content/qwen35_title_merged_v4"
_title_backend = {"model": None, "tok": None}


def _generate_title_hf(prompt: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = _title_merged if os.path.isdir(_title_merged) else "Qwen/Qwen3.5-0.8B"
    rev = None if os.path.isdir(_title_merged) else "2fc06364715b967f1860aea9cf38778875588b17"
    if _title_backend["model"] is None:
        kw = dict(trust_remote_code=True)
        if rev:
            kw["revision"] = rev
        _title_backend["tok"] = AutoTokenizer.from_pretrained(mid, **kw)
        try:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, dtype=torch.float16, device_map="auto", **kw
            )
        except TypeError:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, torch_dtype=torch.float16, device_map="auto", **kw
            )
        _title_backend["model"].eval()
        print("[phase4] title generator model:", mid)
    tok, model = _title_backend["tok"], _title_backend["model"]
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def retrieve(question):
    def gen(prompt: str) -> str:
        if "generator" in globals() and generator is not None and hasattr(generator, "llm"):
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=32, temperature=0.0, seed=SEED)
            outs = generator.llm.chat(
                [[{"role": "user", "content": prompt}]],
                sp, use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            return outs[0].outputs[0].text
        return _generate_title_hf(prompt)

    pack = retrieve_twohop(
        question,
        hop1_retrieve=_base_retrieve,
        generate_title=gen,
        total_k=TOTAL_K,
        hop2_slots=HOP2_SLOTS,
    )
    return pack["contexts"]

print("[phase4] retrieve() wrapped; HOP2_SLOTS=", HOP2_SLOTS, "TOTAL_K=", TOTAL_K)
free_gpu()
'''


PHASE4_PROXY = '''# [phase4] Stratified retrieval proxy (primary gate; answer-EM is weak)
from proxy_retrieval_report import stratified_retrieval_report
# Rebuild cache so metrics reflect THIS notebook's retrieve() (title 2-hop)
PROXY_TAG = "e8_title_twohop"
ret_report = stratified_retrieval_report(
    retrieve,
    work_dir=WORK_DIR,
    tag=PROXY_TAG,
    rebuild_proxy=True,
    jemhop_max_keep=120,
    jsquad_max_keep=200,
)
print("[phase4] compare later vs e7 report if you saved one under proxy/")
'''


PHASE4_ANSWER_SFT = '''# [phase4] Answer SFT v4 on frozen title-2hop retrieve — no abstain, multi-hop upsample, 2 epochs attn-only
import os, shutil, subprocess, sys, json
from pathlib import Path
from build_sft_data import build_sft_dataset
''' + RUN_LOGGED_IMPORT + '''

SFT_DIR = os.path.join(WORK_DIR, "sft", "v4_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v4_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v4_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v4"

# free title model VRAM before answer SFT
_title_backend = globals().get("_title_backend") or {}
if isinstance(_title_backend, dict):
    _title_backend["model"] = None
    _title_backend["tok"] = None
free_gpu()

paths = build_sft_dataset(
    retrieve,
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=1000,
    jsquad_train_max_keep=1500,
    jemhop_upsample=2,
    force_rebuild=True,
)
print(paths)
meta = json.load(open(paths["meta"], encoding="utf-8"))
print("[phase4] by_source_train", meta.get("by_source_train"))

script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
# NO --lora_full (v3b lesson); ~2 epochs as max_steps
n_train = sum(1 for _ in open(paths["train_chat"], encoding="utf-8") if _.strip())
steps_2ep = max(200, (n_train + 7) // 8 * 2)
print("[phase4] answer n_train=", n_train, "max_steps=", steps_2ep)
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
cmd = [
    sys.executable, "-u", str(script_train),
    "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR,
    "--max_steps", str(steps_2ep), "--max_length", "1536",
    "--batch_size", "1", "--grad_accum", "8",
    "--lr", "3e-5", "--lora_r", "16",
]
print("[phase4] running:", " ".join(cmd))
run_logged(cmd)
print("[phase4] answer adapter trained at", ADAPTER_DIR)
'''


PHASE4_DECODE_GATE = '''# [phase4] Sample-decode gate vs base (reject v3b-style long rewrites before merge/submit)
import subprocess, sys
from pathlib import Path
''' + RUN_LOGGED_IMPORT + '''
script = next(
    Path(p) / "sample_decode_gate.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "sample_decode_gate.py").is_file()
)
free_gpu()
rc = run_logged([
    sys.executable, str(script),
    "--chat", os.path.join(WORK_DIR, "sft", "v4_answer", "val_chat.jsonl"),
    "--adapter_dir", os.path.join(WORK_DIR, "sft", "v4_qwen35_lora"),
    "--n", "40",
], check=False)
print("[phase4] decode_gate exit", rc)
print("If REJECT HINT printed, STOP — do not merge/submit. Else continue.")
DECODE_GATE_OK = True  # set False manually if samples look bad
'''


PHASE4_MERGE = '''# [phase4] Merge answer LoRA only if decode gate OK → point GENERATOR
import os, shutil, subprocess, sys
from pathlib import Path
''' + RUN_LOGGED_IMPORT + '''

if not globals().get("DECODE_GATE_OK", False):
    raise SystemExit("DECODE_GATE_OK is False — refusing merge/submit")

ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v4_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v4_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v4"
script_merge = next(
    Path(p) / "merge_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "merge_lora.py").is_file()
)
free_gpu()
run_logged([
    sys.executable, str(script_merge),
    "--adapter_dir", ADAPTER_DIR, "--out_dir", MERGED_DRIVE,
])
if os.path.isdir(MERGED_LOCAL):
    shutil.rmtree(MERGED_LOCAL)
shutil.copytree(MERGED_DRIVE, MERGED_LOCAL)
GENERATOR["model"] = MERGED_LOCAL
GENERATOR["revision"] = None
print("[phase4] GENERATOR ->", GENERATOR["model"])
'''


PHASE4_OPTIONAL_RERANK = '''# [phase4 OPTIONAL] Mild reranker FT — run ONLY if answer-SFT LB still flat (~0.30)
# Requires train_raw from v4_answer. After FT, rebuild retrieve+answer SFT again (0.54 rule).
RUN_OPTIONAL_RERANK_FT = False
if RUN_OPTIONAL_RERANK_FT:
    import subprocess, sys
    from pathlib import Path
    out = os.path.join(WORK_DIR, "sft", "v4_rerank_model")
    raw = os.path.join(WORK_DIR, "sft", "v4_answer", "train_raw.jsonl")
    script = next(
        Path(p) / "train_reranker.py"
        for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
        if (Path(p) / "train_reranker.py").is_file()
    )
    free_gpu()
    subprocess.check_call([
        sys.executable, str(script),
        "--from_sft_raw", raw, "--out_dir", out,
        "--max_steps", "400", "--batch_size", "4", "--lr", "2e-5",
    ])
    print("[phase4] reranker FT saved to", out)
    print("Wire this path into step4.2 Reranker load, new RUN_ID, rebuild generation_inputs + answer SFT.")
else:
    print("[phase4] optional rerank FT skipped (RUN_OPTIONAL_RERANK_FT=False)")
'''


PHASE4_CHECKLIST = '''# [phase4 submit checklist] — ONE LB submit only after decode gate + retrieval proxy look good
from run_log import append_run_log
sub = os.path.join(RUN_DIR, "submission.json")
print("=" * 60)
print("PHASE4 SCORE CLIMB")
print("submission:", sub)
print("model:", GENERATOR.get("model"))
print("Do NOT upload if identical to submission_base030.json")
print("Upload ONCE if decode gate passed and answers differ from base.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="4", run_id=RUN_ID, retrievers=list(RETRIEVERS)+["twohop","title_sft"],
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=str(GENERATOR.get("model")),
    notes="phase4 title2hop + answer SFT v4 (no abstain, jemhop upsample, 2ep attn-only)",
)
'''


def make_phase4() -> None:
    """Score climb past 0.30: title SFT + 2-hop + answer SFT v4 + decode gate."""
    nb = load_base()
    apply_common(
        nb,
        phase="4",
        run_id="e8_title_twohop_sft",
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    patch_step51_ondemand(nb)
    # Prefer slightly fewer contexts for 0.8B (Slack 0.54)
    i_cfg = find_cell(nb, "# [step1.1 config]")
    cfg = _join(nb["cells"][i_cfg])
    cfg = cfg.replace("CONTEXT_TOP_K = 10  # Phase default", "CONTEXT_TOP_K = 8  # Phase4: fewer distractors for 0.8B")
    _set_source(nb["cells"][i_cfg], cfg)

    # After bootstrap: freeze baseline
    i_boot = find_cell(nb, "# [phase bootstrap]")
    nb["cells"].insert(i_boot + 1, _cell("markdown", ["## Phase 4.0 — Freeze ~0.30 rollback"]))
    nb["cells"].insert(i_boot + 2, _cell("code", PHASE4_FREEZE.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(
        i_mq + 1,
        _cell("markdown", ["## Phase 4 — title-head SFT + article-name 2-hop"]),
    )
    nb["cells"].insert(i_mq + 2, _cell("code", PHASE4_TITLE.split("\n")))
    nb["cells"].insert(i_mq + 3, _cell("code", PHASE4_TWOHOP.split("\n")))
    nb["cells"].insert(i_mq + 4, _cell("code", PHASE4_PROXY.split("\n")))

    i_v = find_cell(nb, "# [step7.2 generator]")
    nb["cells"].insert(
        i_v,
        _cell(
            "markdown",
            [
                "## Phase 4 — answer SFT v4 (no abstain, multi-hop upsample, 2 epochs, attn-only)",
                "Decode gate before merge. Skip `[phase3]`-style `lora_full` 800-step runs.",
            ],
        ),
    )
    nb["cells"].insert(i_v + 1, _cell("code", PHASE4_ANSWER_SFT.split("\n")))
    nb["cells"].insert(i_v + 2, _cell("code", PHASE4_DECODE_GATE.split("\n")))
    nb["cells"].insert(i_v + 3, _cell("code", PHASE4_MERGE.split("\n")))
    nb["cells"].insert(i_v + 4, _cell("code", PHASE4_OPTIONAL_RERANK.split("\n")))

    i_v2 = find_cell(nb, "# [step7.2 generator]")
    gen = _join(nb["cells"][i_v2])
    gen = (
        "free_gpu()\n"
        "import os\n"
        'os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")\n'
        + gen
    )
    _set_source(nb["cells"][i_v2], gen)
    nb["cells"].append(_cell("code", PHASE4_CHECKLIST.split("\n")))
    write_nb(nb, ROOT / "phase4_score_climb.ipynb")


PHASE5_BANNER_EXTRA = [
    "",
    "**Goal:** rebuild answer SFT with NIILC + JaQuAD + JEMHop (drop JSQuAD).",
    "e8 changed 162/301 answers but LB only +0.01 → data mix is the lever.",
    "",
    "**How to run (avoid mistakes):**",
    "1. Fresh runtime",
    "2. Run `[step0.1 setup-install]` once",
    "3. **Runtime → Restart session**",
    "4. **Run All** from `[step1.1 config]` to the end (do not skip cells)",
    "",
    "Reuses e8 title-merge + 2-hop. Does **not** retrain title. One LB submit after decode gate.",
]


PHASE5_FREEZE = '''# [phase5] Freeze e8 (~0.315) as rollback; also keep base030 if present
from freeze_baseline import freeze_baseline_submission
import shutil

E8_RUN = os.path.join(WORK_DIR, "e8_title_twohop_sft")
try:
    freeze_baseline_submission(E8_RUN, dest_name="submission_e8_0315.json")
except FileNotFoundError as e:
    print("[phase5] e8 freeze skipped:", e)

# Prefer copying e8 generation_inputs into this RUN_DIR later (same retrieve)
print("[phase5] rollback files under", E8_RUN)
'''


PHASE5_TITLE_REUSE = '''# [phase5] REUSE e8 title merge — do NOT retrain title (saves hours)
import os, shutil

SKIP_TITLE_SFT = True  # locked: reuse Drive title merge from phase4
TITLE_MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v4_title_merged")
TITLE_MERGED_LOCAL = "/content/qwen35_title_merged_v4"

if not os.path.isdir(TITLE_MERGED_DRIVE):
    raise SystemExit(
        f"Missing title merge at {TITLE_MERGED_DRIVE}. "
        "Run phase4 title cells once, or copy v4_title_merged onto Drive."
    )
if os.path.isdir(TITLE_MERGED_LOCAL):
    shutil.rmtree(TITLE_MERGED_LOCAL)
shutil.copytree(TITLE_MERGED_DRIVE, TITLE_MERGED_LOCAL)
print("[phase5] title reused ->", TITLE_MERGED_LOCAL)
print("[phase5] SKIP_TITLE_SFT=", SKIP_TITLE_SFT)
'''


PHASE5_TWOHOP = '''# [phase5] wrap retrieve() with title-capable 2-hop (same as e8)
import os
from twohop_retrieve import retrieve_twohop

HOP2_SLOTS = 3
TOTAL_K = CONTEXT_TOP_K
_base_retrieve = retrieve
_title_merged = "/content/qwen35_title_merged_v4"
_title_backend = {"model": None, "tok": None}


def _generate_title_hf(prompt: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = _title_merged if os.path.isdir(_title_merged) else "Qwen/Qwen3.5-0.8B"
    rev = None if os.path.isdir(_title_merged) else "2fc06364715b967f1860aea9cf38778875588b17"
    if _title_backend["model"] is None:
        kw = dict(trust_remote_code=True)
        if rev:
            kw["revision"] = rev
        _title_backend["tok"] = AutoTokenizer.from_pretrained(mid, **kw)
        try:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, dtype=torch.float16, device_map="auto", **kw
            )
        except TypeError:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, torch_dtype=torch.float16, device_map="auto", **kw
            )
        _title_backend["model"].eval()
        print("[phase5] title generator model:", mid)
    tok, model = _title_backend["tok"], _title_backend["model"]
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def retrieve(question):
    def gen(prompt: str) -> str:
        if "generator" in globals() and generator is not None and hasattr(generator, "llm"):
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=32, temperature=0.0, seed=SEED)
            outs = generator.llm.chat(
                [[{"role": "user", "content": prompt}]],
                sp, use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            return outs[0].outputs[0].text
        return _generate_title_hf(prompt)

    pack = retrieve_twohop(
        question,
        hop1_retrieve=_base_retrieve,
        generate_title=gen,
        total_k=TOTAL_K,
        hop2_slots=HOP2_SLOTS,
    )
    return pack["contexts"]

print("[phase5] retrieve() wrapped; HOP2_SLOTS=", HOP2_SLOTS, "TOTAL_K=", TOTAL_K)
free_gpu()
'''


PHASE5_REUSE_RETRIEVAL = '''# [phase5] Prefer copy e8 generation_inputs (same retrieve) to skip 301 re-retrieve
import os, shutil

REUSE_E8_GENERATION_INPUTS = True
E8_GI = os.path.join(WORK_DIR, "e8_title_twohop_sft", "generation_inputs.json")
if REUSE_E8_GENERATION_INPUTS and os.path.isfile(E8_GI):
    os.makedirs(RUN_DIR, exist_ok=True)
    dst = os.path.join(RUN_DIR, "generation_inputs.json")
    if not os.path.isfile(dst):
        shutil.copy2(E8_GI, dst)
        print("[phase5] copied e8 generation_inputs ->", dst)
    else:
        print("[phase5] RUN_DIR already has generation_inputs; keep it")
    # Drop stale meta so step6.1 can adopt under the new RUN_ID cache key
    meta = os.path.join(RUN_DIR, "generation_inputs_meta.json")
    if os.path.isfile(meta):
        os.remove(meta)
        print("[phase5] cleared generation_inputs_meta (will rewrite in step6)")
else:
    print("[phase5] will rebuild generation_inputs in step6 (e8 cache missing or disabled)")
'''


PHASE5_ANSWER_SFT = '''# [phase5] Answer SFT v5 — NIILC + JaQuAD + JEMHop (NO JSQuAD), no abstain, jemhop upsample, 2ep attn-only
import os, shutil, subprocess, sys, json
from pathlib import Path
from build_sft_data import build_sft_dataset
''' + RUN_LOGGED_IMPORT + '''

SFT_DIR = os.path.join(WORK_DIR, "sft", "v5_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v5_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v5_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v5"

# free title model VRAM before answer SFT
_title_backend = globals().get("_title_backend") or {}
if isinstance(_title_backend, dict):
    _title_backend["model"] = None
    _title_backend["tok"] = None
free_gpu()

paths = build_sft_dataset(
    retrieve,
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=1000,
    jemhop_upsample=2,
    use_jsquad=False,          # intentional: change mix vs e8/v4
    use_niilc=True,
    use_jaquad=True,
    niilc_max_keep=700,
    jaquad_train_max_keep=1500,
    jaquad_train_max_scan=8000,
    force_rebuild=True,
)
print(paths)
meta = json.load(open(paths["meta"], encoding="utf-8"))
print("[phase5] by_source_train", meta.get("by_source_train"))

script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
n_train = sum(1 for _ in open(paths["train_chat"], encoding="utf-8") if _.strip())
steps_2ep = max(200, (n_train + 7) // 8 * 2)
print("[phase5] answer n_train=", n_train, "max_steps=", steps_2ep)
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
cmd = [
    sys.executable, "-u", str(script_train),
    "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR,
    "--max_steps", str(steps_2ep), "--max_length", "1536",
    "--batch_size", "1", "--grad_accum", "8",
    "--lr", "2e-5", "--lora_r", "16",
]
print("[phase5] running:", " ".join(cmd))
run_logged(cmd)
print("[phase5] answer adapter trained at", ADAPTER_DIR)
'''


PHASE5_DECODE_GATE = '''# [phase5] Sample-decode gate vs base — STOP on reject before merge
import subprocess, sys
from pathlib import Path
''' + RUN_LOGGED_IMPORT + '''
script = next(
    Path(p) / "sample_decode_gate.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "sample_decode_gate.py").is_file()
)
free_gpu()
rc = run_logged([
    sys.executable, str(script),
    "--chat", os.path.join(WORK_DIR, "sft", "v5_answer", "val_chat.jsonl"),
    "--adapter_dir", os.path.join(WORK_DIR, "sft", "v5_qwen35_lora"),
    "--n", "40",
], check=False)
print("[phase5] decode_gate exit", rc)
# Auto-pass unless script returns non-zero; set False manually if samples look like v3b
DECODE_GATE_OK = (rc == 0)
if not DECODE_GATE_OK:
    raise SystemExit("DECODE GATE FAILED — do not merge/submit. Inspect samples, then retrain.")
print("[phase5] DECODE_GATE_OK=True — continue to merge")
'''


PHASE5_MERGE = '''# [phase5] Merge answer LoRA → point GENERATOR at v5
import os, shutil, subprocess, sys
from pathlib import Path
''' + RUN_LOGGED_IMPORT + '''

if not globals().get("DECODE_GATE_OK", False):
    raise SystemExit("DECODE_GATE_OK is False — refusing merge/submit")

ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v5_qwen35_lora")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v5_qwen35_merged")
MERGED_LOCAL = "/content/qwen35_merged_v5"
script_merge = next(
    Path(p) / "merge_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "merge_lora.py").is_file()
)
free_gpu()
run_logged([
    sys.executable, str(script_merge),
    "--adapter_dir", ADAPTER_DIR, "--out_dir", MERGED_DRIVE,
])
if os.path.isdir(MERGED_LOCAL):
    shutil.rmtree(MERGED_LOCAL)
shutil.copytree(MERGED_DRIVE, MERGED_LOCAL)
GENERATOR["model"] = MERGED_LOCAL
GENERATOR["revision"] = None
print("[phase5] GENERATOR ->", GENERATOR["model"])
'''


PHASE5_CHECKLIST = '''# [phase5 submit checklist] — ONE LB submit only if better than e8
from run_log import append_run_log
import json, os

sub = os.path.join(RUN_DIR, "submission.json")
e8 = os.path.join(WORK_DIR, "e8_title_twohop_sft", "submission.json")
print("=" * 60)
print("PHASE5 NIILC+JaQuAD+JEMHop SFT")
print("submission:", sub)
print("model:", GENERATOR.get("model"))
if os.path.isfile(sub) and os.path.isfile(e8):
    a = {r["q_id"]: r for r in json.load(open(sub, encoding="utf-8"))}
    b = {r["q_id"]: r for r in json.load(open(e8, encoding="utf-8"))}
    chg = sum(1 for q in a if a[q].get("answer") != b.get(q, {}).get("answer"))
    print(f"changed vs e8: {chg}/{len(a)}")
print("Upload ONCE if decode gate passed and answers differ from e8.")
print("Success bar: LB >= 0.40. Keep e8 if flat.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="5", run_id=RUN_ID,
    retrievers=list(RETRIEVERS)+["twohop","title_reuse"],
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=str(GENERATOR.get("model")),
    notes="phase5 answer SFT v5 NIILC+JaQuAD+JEMHop no JSQuAD 2ep attn-only lr2e-5",
)
'''


def make_phase5() -> None:
    """Answer-SFT rebuild: NIILC+JaQuAD+JEMHop on frozen e8 title-2hop retrieve."""
    nb = load_base()
    apply_common(
        nb,
        phase="5",
        run_id="e9_niilc_jaquad_sft",
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    patch_step51_ondemand(nb)

    # Banner: clear Run All instructions
    banner = _join(nb["cells"][0]).rstrip() + "\n" + "\n".join(PHASE5_BANNER_EXTRA)
    _set_source(nb["cells"][0], banner)

    i_cfg = find_cell(nb, "# [step1.1 config]")
    cfg = _join(nb["cells"][i_cfg])
    cfg = cfg.replace(
        "CONTEXT_TOP_K = 10  # Phase default",
        "CONTEXT_TOP_K = 8  # Phase5: match e8 retrieve",
    )
    # Force first full gen after merge (new model)
    if "RESUME_GENERATION" in cfg:
        cfg = cfg.replace("RESUME_GENERATION = True", "RESUME_GENERATION = False")
    _set_source(nb["cells"][i_cfg], cfg)

    i_boot = find_cell(nb, "# [phase bootstrap]")
    nb["cells"].insert(i_boot + 1, _cell("markdown", ["## Phase 5.0 — Freeze e8 rollback"]))
    nb["cells"].insert(i_boot + 2, _cell("code", PHASE5_FREEZE.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(
        i_mq + 1,
        _cell(
            "markdown",
            [
                "## Phase 5 — reuse e8 title merge + 2-hop (no title retrain)",
                "Then optionally seed `generation_inputs` from e8 so step6 can skip 301 retrieve.",
            ],
        ),
    )
    nb["cells"].insert(i_mq + 2, _cell("code", PHASE5_TITLE_REUSE.split("\n")))
    nb["cells"].insert(i_mq + 3, _cell("code", PHASE5_TWOHOP.split("\n")))
    nb["cells"].insert(i_mq + 4, _cell("code", PHASE5_REUSE_RETRIEVAL.split("\n")))

    i_v = find_cell(nb, "# [step7.2 generator]")
    nb["cells"].insert(
        i_v,
        _cell(
            "markdown",
            [
                "## Phase 5 — answer SFT v5 (NIILC + JaQuAD + JEMHop, no JSQuAD)",
                "attn-only, lr=2e-5, ~2 epochs. Decode gate must pass before merge.",
                "Optional proxy / rerank cells above stay skipped (`SKIP_PROXY_EVAL=True`).",
            ],
        ),
    )
    nb["cells"].insert(i_v + 1, _cell("code", PHASE5_ANSWER_SFT.split("\n")))
    nb["cells"].insert(i_v + 2, _cell("code", PHASE5_DECODE_GATE.split("\n")))
    nb["cells"].insert(i_v + 3, _cell("code", PHASE5_MERGE.split("\n")))

    # step6.1: adopt e8 generation_inputs even if RUN_ID cache key differs
    i_r = find_cell(nb, "# [step6.1 retrieval]")
    r6 = _join(nb["cells"][i_r])
    needle = (
        "generation_inputs = None if FORCE_REBUILD_RETRIEVAL else load_generation_inputs(\n"
        "    RUN_DIR, expected_key=RETRIEVAL_CACHE_KEY\n"
        ")\n"
        "if generation_inputs is None:"
    )
    repl = (
        "generation_inputs = None if FORCE_REBUILD_RETRIEVAL else load_generation_inputs(\n"
        "    RUN_DIR, expected_key=RETRIEVAL_CACHE_KEY\n"
        ")\n"
        "if generation_inputs is None and globals().get(\"REUSE_E8_GENERATION_INPUTS\"):\n"
        "    generation_inputs = load_generation_inputs(RUN_DIR, expected_key=None)\n"
        "    if generation_inputs is not None:\n"
        "        save_generation_inputs(RUN_DIR, generation_inputs, key=RETRIEVAL_CACHE_KEY)\n"
        "        print(\"[phase5] adopted e8 generation_inputs under new cache key\")\n"
        "if generation_inputs is None:"
    )
    if needle not in r6:
        raise RuntimeError("phase5: could not patch step6.1 for e8 generation_inputs reuse")
    _set_source(nb["cells"][i_r], r6.replace(needle, repl, 1))

    i_v2 = find_cell(nb, "# [step7.2 generator]")
    gen = _join(nb["cells"][i_v2])
    gen = (
        "free_gpu()\n"
        "import os\n"
        'os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")\n'
        + gen
    )
    _set_source(nb["cells"][i_v2], gen)
    nb["cells"].append(_cell("code", PHASE5_CHECKLIST.split("\n")))
    write_nb(nb, ROOT / "phase5_niilc_jaquad_sft.ipynb")


def _phase_twohop_cell(
    *,
    tag: str,
    hop2_slots: int,
    hop2_first: bool,
    hop2_query_mode: str = "name",
    conditional_rerank: bool = False,
) -> str:
    return f'''# [{tag}] wrap retrieve() with title 2-hop (dedicated hop2 slots; title model loaded once)
import os, sys, importlib
from pathlib import Path
for _p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd() / "scripts")]:
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)
import twohop_retrieve
importlib.reload(twohop_retrieve)
from twohop_retrieve import retrieve_twohop

HOP2_SLOTS = {hop2_slots}
HOP2_FIRST = {hop2_first}
HOP2_QUERY_MODE = {hop2_query_mode!r}  # "name" | "question_name"
CONDITIONAL_RERANK = {conditional_rerank}  # re-rerank merged pack only if hop2 fired
TOTAL_K = CONTEXT_TOP_K
_base_retrieve = retrieve
_title_merged = "/content/qwen35_title_merged_v4"
_title_backend = {{"model": None, "tok": None}}


def _generate_title_hf(prompt: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = _title_merged if os.path.isdir(_title_merged) else "Qwen/Qwen3.5-0.8B"
    rev = None if os.path.isdir(_title_merged) else "2fc06364715b967f1860aea9cf38778875588b17"
    if _title_backend["model"] is None:
        kw = dict(trust_remote_code=True)
        if rev:
            kw["revision"] = rev
        _title_backend["tok"] = AutoTokenizer.from_pretrained(mid, **kw)
        try:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, dtype=torch.float16, device_map="auto", **kw
            )
        except TypeError:
            _title_backend["model"] = AutoModelForCausalLM.from_pretrained(
                mid, torch_dtype=torch.float16, device_map="auto", **kw
            )
        _title_backend["model"].eval()
        print("[{tag}] title generator model:", mid)
    tok, model = _title_backend["tok"], _title_backend["model"]
    messages = [{{"role": "user", "content": prompt}}]
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def retrieve(question):
    def gen(prompt: str) -> str:
        if "generator" in globals() and generator is not None and hasattr(generator, "llm"):
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=32, temperature=0.0, seed=SEED)
            outs = generator.llm.chat(
                [[{{"role": "user", "content": prompt}}]],
                sp, use_tqdm=False,
                chat_template_kwargs={{"enable_thinking": False}},
            )
            return outs[0].outputs[0].text
        return _generate_title_hf(prompt)

    pack = retrieve_twohop(
        question,
        hop1_retrieve=_base_retrieve,
        generate_title=gen,
        total_k=TOTAL_K,
        hop2_slots=HOP2_SLOTS,
        hop2_first=HOP2_FIRST,
        hop2_query_mode=HOP2_QUERY_MODE,
    )
    contexts = pack["contexts"]
    # chunsu-style: only re-rerank the merged pack when a title was predicted
    if (
        CONDITIONAL_RERANK
        and pack.get("article_title")
        and "reranker" in globals()
        and reranker is not None
        and contexts
    ):
        scores = reranker.score(
            question, [c["title"] + "\\n" + c["text"] for c in contexts]
        )
        order = sorted(range(len(contexts)), key=lambda i: scores[i], reverse=True)
        contexts = [contexts[i] for i in order]
    return contexts

print(
    "[{tag}] retrieve wrapped HOP2_SLOTS=", HOP2_SLOTS,
    "HOP2_FIRST=", HOP2_FIRST,
    "HOP2_QUERY_MODE=", HOP2_QUERY_MODE,
    "CONDITIONAL_RERANK=", CONDITIONAL_RERANK,
    "TOTAL_K=", TOTAL_K,
)
'''


def _phase_title_reuse(tag: str) -> str:
    return f'''# [{tag}] REUSE title merge from phase4 (do not retrain title)
import os, shutil
TITLE_MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "v4_title_merged")
TITLE_MERGED_LOCAL = "/content/qwen35_title_merged_v4"
if not os.path.isdir(TITLE_MERGED_DRIVE):
    raise SystemExit(f"Missing {{TITLE_MERGED_DRIVE}} — run phase4 title once or copy to Drive")
if os.path.isdir(TITLE_MERGED_LOCAL):
    shutil.rmtree(TITLE_MERGED_LOCAL)
shutil.copytree(TITLE_MERGED_DRIVE, TITLE_MERGED_LOCAL)
print("[{tag}] title reused ->", TITLE_MERGED_LOCAL)
'''


def _phase_decode_merge_gen(
    *,
    tag: str,
    sft_name: str,
    adapter_name: str,
    merged_name: str,
    local_merged: str,
    freeze_run: str,
) -> tuple:
    decode = f'''# [{tag}] Sample-decode gate — STOP on fail
import subprocess, sys
from pathlib import Path
{RUN_LOGGED_IMPORT}
script = next(
    Path(p) / "sample_decode_gate.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "sample_decode_gate.py").is_file()
)
free_gpu()
rc = run_logged([
    sys.executable, str(script),
    "--chat", os.path.join(WORK_DIR, "sft", "{sft_name}", "val_chat.jsonl"),
    "--adapter_dir", os.path.join(WORK_DIR, "sft", "{adapter_name}"),
    "--n", "40",
], check=False)
print("[{tag}] decode_gate exit", rc)
DECODE_GATE_OK = (rc == 0)
if not DECODE_GATE_OK:
    raise SystemExit("DECODE GATE FAILED — do not merge/submit")
print("[{tag}] DECODE_GATE_OK=True")
'''
    merge = f'''# [{tag}] Merge LoRA → GENERATOR
import os, shutil, subprocess, sys
from pathlib import Path
{RUN_LOGGED_IMPORT}
if not globals().get("DECODE_GATE_OK", False):
    raise SystemExit("DECODE_GATE_OK is False")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "{adapter_name}")
MERGED_DRIVE = os.path.join(WORK_DIR, "sft", "{merged_name}")
MERGED_LOCAL = "{local_merged}"
script_merge = next(
    Path(p) / "merge_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "merge_lora.py").is_file()
)
free_gpu()
run_logged([sys.executable, str(script_merge), "--adapter_dir", ADAPTER_DIR, "--out_dir", MERGED_DRIVE])
if os.path.isdir(MERGED_LOCAL):
    shutil.rmtree(MERGED_LOCAL)
shutil.copytree(MERGED_DRIVE, MERGED_LOCAL)
GENERATOR["model"] = MERGED_LOCAL
GENERATOR["revision"] = None
print("[{tag}] GENERATOR ->", GENERATOR["model"])
'''
    check = f'''# [{tag}] submit checklist — ONE LB submit for this notebook only
from run_log import append_run_log
import json, os
sub = os.path.join(RUN_DIR, "submission.json")
prev = os.path.join(WORK_DIR, "{freeze_run}", "submission.json")
print("=" * 60)
print("{tag.upper()} SUBMISSION")
print("submission:", sub)
print("model:", GENERATOR.get("model"))
if os.path.isfile(sub) and os.path.isfile(prev):
    a = {{r["q_id"]: r for r in json.load(open(sub, encoding="utf-8"))}}
    b = {{r["q_id"]: r for r in json.load(open(prev, encoding="utf-8"))}}
    chg = sum(1 for q in a if a[q].get("answer") != b.get(q, {{}}).get("answer"))
    print(f"changed vs {freeze_run}: {{chg}}/{{len(a)}}")
print("Upload ONCE if decode gate passed.")
print("If flat vs e9 (0.322), keep e9 — do not burn another submit.")
print("=" * 60)
append_run_log(
    WORK_DIR, phase="{tag[-1] if tag[-1].isdigit() else tag}", run_id=RUN_ID,
    retrievers=list(RETRIEVERS)+["twohop","title_reuse","qname","cond_rerank"],
    reranker=RERANKER_NAME if USE_RERANKER else "",
    model=str(GENERATOR.get("model")),
    notes="{tag} last-shot e11 pack",
)
'''
    return decode, merge, check


def _patch_force_rebuild_retrieval(nb: dict) -> None:
    i_r = find_cell(nb, "# [step6.1 retrieval]")
    r6 = _join(nb["cells"][i_r])
    r6 = r6.replace(
        "FORCE_REBUILD_RETRIEVAL = False  # True で検索結果キャッシュを無視",
        "FORCE_REBUILD_RETRIEVAL = True  # this submit: new retrieve must rebuild",
        1,
    )
    _set_source(nb["cells"][i_r], r6)


def _patch_reuse_prev_gi(nb: dict, prev_run: str, tag: str) -> None:
    i_r = find_cell(nb, "# [step6.1 retrieval]")
    r6 = _join(nb["cells"][i_r])
    needle = (
        "generation_inputs = None if FORCE_REBUILD_RETRIEVAL else load_generation_inputs(\n"
        "    RUN_DIR, expected_key=RETRIEVAL_CACHE_KEY\n"
        ")\n"
        "if generation_inputs is None:"
    )
    repl = (
        "generation_inputs = None if FORCE_REBUILD_RETRIEVAL else load_generation_inputs(\n"
        "    RUN_DIR, expected_key=RETRIEVAL_CACHE_KEY\n"
        ")\n"
        f"if generation_inputs is None and globals().get(\"REUSE_PREV_GENERATION_INPUTS\"):\n"
        f"    generation_inputs = load_generation_inputs(RUN_DIR, expected_key=None)\n"
        f"    if generation_inputs is not None:\n"
        f"        save_generation_inputs(RUN_DIR, generation_inputs, key=RETRIEVAL_CACHE_KEY)\n"
        f"        print(\"[{tag}] adopted prev generation_inputs under new cache key\")\n"
        "if generation_inputs is None:"
    )
    if needle not in r6:
        raise RuntimeError(f"{tag}: could not patch step6.1")
    _set_source(nb["cells"][i_r], r6.replace(needle, repl, 1))


def _insert_sft_before_vllm(nb: dict, md_lines, *code_srcs: str) -> None:
    i_v = find_cell(nb, "# [step7.2 generator]")
    nb["cells"].insert(i_v, _cell("markdown", md_lines))
    for j, src in enumerate(code_srcs):
        nb["cells"].insert(i_v + 1 + j, _cell("code", src.split("\n")))
    i_v2 = find_cell(nb, "# [step7.2 generator]")
    gen = _join(nb["cells"][i_v2])
    gen = (
        "free_gpu()\nimport os\n"
        'os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")\n'
        + gen
    )
    _set_source(nb["cells"][i_v2], gen)


def make_phase6() -> None:
    """e10: harden 2-hop (hop2_first + slots=4) + rebuild answer SFT. ONE submit."""
    tag = "phase6"
    run_id = "e10_twohop_rebuild_sft"
    nb = load_base()
    apply_common(
        nb, phase="6", run_id=run_id,
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    patch_step51_ondemand(nb)
    banner = [
        "# PHASE 6: ONE SUBMIT — e10 two-hop rebuild + answer SFT",
        "",
        "**Cold start → submission.json.** Runtime restart after step0.1, then Run All from step1.1.",
        "",
        "- Delta vs e9: **stronger 2-hop** (body title hints, hop2_first, HOP2_SLOTS=4) + **rebuild SFT on that retrieve**",
        "- Do NOT change prompt rules / reranker / multi-query in this notebook",
        "- Success bar: LB **≥ 0.40** (keep e9=0.322 if flat)",
        "- Requires Drive `sft/v4_title_merged`",
    ]
    _set_source(nb["cells"][0], "\n".join(banner))
    i_cfg = find_cell(nb, "# [step1.1 config]")
    cfg = _join(nb["cells"][i_cfg]).replace(
        "CONTEXT_TOP_K = 10  # Phase default",
        "CONTEXT_TOP_K = 8  # dedicated hop2 + hop1",
    )
    _set_source(nb["cells"][i_cfg], cfg)

    freeze = '''# [phase6] Freeze e9 rollback
from freeze_baseline import freeze_baseline_submission
try:
    freeze_baseline_submission(os.path.join(WORK_DIR, "e9_niilc_jaquad_sft"), dest_name="submission_e9_0322.json")
except FileNotFoundError as e:
    print("[phase6] freeze skipped:", e)
'''
    i_boot = find_cell(nb, "# [phase bootstrap]")
    nb["cells"].insert(i_boot + 1, _cell("markdown", ["## Phase6 — freeze e9"]))
    nb["cells"].insert(i_boot + 2, _cell("code", freeze.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(i_mq + 1, _cell("markdown", ["## Phase6 — title reuse + hardened 2-hop"]))
    nb["cells"].insert(i_mq + 2, _cell("code", _phase_title_reuse(tag).split("\n")))
    nb["cells"].insert(
        i_mq + 3,
        _cell("code", _phase_twohop_cell(tag=tag, hop2_slots=4, hop2_first=True).split("\n")),
    )
    # Always rebuild 301 retrieve for this submit
    seed = '''# [phase6] do NOT reuse e9 generation_inputs — retrieve changed
REUSE_PREV_GENERATION_INPUTS = False
FORCE_REBUILD_RETRIEVAL = True
print("[phase6] will rebuild generation_inputs (2-hop hardened)")
'''
    nb["cells"].insert(i_mq + 4, _cell("code", seed.split("\n")))
    _patch_force_rebuild_retrieval(nb)

    answer = '''# [phase6] Answer SFT v6 on NEW twohop retrieve — same human mix as e9, rebuild required
import os, shutil, subprocess, sys, json
from pathlib import Path
from build_sft_data import build_sft_dataset
''' + RUN_LOGGED_IMPORT + '''

SFT_DIR = os.path.join(WORK_DIR, "sft", "v6_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v6_qwen35_lora")
_title_backend = globals().get("_title_backend") or {}
if isinstance(_title_backend, dict):
    _title_backend["model"] = None
    _title_backend["tok"] = None
free_gpu()

paths = build_sft_dataset(
    retrieve,
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=1000,
    jemhop_upsample=2,
    use_jsquad=False,
    use_niilc=True,
    use_jaquad=True,
    use_synth_twohop=False,
    niilc_max_keep=600,
    jaquad_train_max_keep=1000,
    jaquad_train_max_scan=4000,
    force_rebuild=True,
)
print(paths)
print("[phase6] by_source", json.load(open(paths["meta"], encoding="utf-8")).get("by_source_train"))
script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
n_train = sum(1 for _ in open(paths["train_chat"], encoding="utf-8") if _.strip())
steps_2ep = max(200, (n_train + 7) // 8 * 2)
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
cmd = [
    sys.executable, "-u", str(script_train),
    "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR,
    "--max_steps", str(steps_2ep), "--max_length", "1536",
    "--batch_size", "1", "--grad_accum", "8",
    "--lr", "2e-5", "--lora_r", "16",
]
print("[phase6] running:", " ".join(cmd))
run_logged(cmd)
print("[phase6] adapter:", ADAPTER_DIR)
'''
    decode, merge, check = _phase_decode_merge_gen(
        tag=tag, sft_name="v6_answer", adapter_name="v6_qwen35_lora",
        merged_name="v6_qwen35_merged", local_merged="/content/qwen35_merged_v6",
        freeze_run="e9_niilc_jaquad_sft",
    )
    _insert_sft_before_vllm(
        nb,
        [
            "## Phase6 — answer SFT v6 (rebuild on hardened twohop)",
            "JaQuAD keep capped at 1000 for Colab time. Decode gate before merge.",
        ],
        answer,
        decode,
        merge,
    )
    nb["cells"].append(_cell("code", check.split("\n")))
    write_nb(nb, ROOT / "phase6_e10_twohop_rebuild_sft.ipynb")


def make_phase7() -> None:
    """e11: after e10 FAIL (0.236) — question+name hop2 + cond re-rerank; mild merge; rebuild SFT.

    Subprocess train/decode/merge use run_logged (Colab-visible streaming logs).
    """
    tag = "phase7"
    run_id = "e11_qname_hop2_sft"
    nb = load_base()
    apply_common(
        nb, phase="7", run_id=run_id,
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    patch_step51_ondemand(nb)
    _set_source(
        nb["cells"][0],
        "\n".join(
            [
                "# PHASE 7: ONE SUBMIT — e11 last-shot pack",
                "",
                "**Best floor: e9 = 0.322. e10 = 0.236 FAIL — do not reuse.**",
                "If this is your **last submit**, upload this notebook's `submission.json` only after decode gate.",
                "Restart after step0.1, then Run All from step1.1.",
                "",
                "### Retrieve (vs e9/e10)",
                "- Hop2 query = **question + name**",
                "- **Conditional re-rerank** of merged pack if title ≠ NONE",
                "- `hop2_first=False`, `HOP2_SLOTS=3` (revert e10)",
                "- Body title hints in title prompt (twohop_retrieve)",
                "",
                "### Answer SFT (train ≡ this retrieve)",
                "- JEMHop compositional-first + YES/NO cap; NIILC max answer len <40",
                "- JaQuAD + NIILC + JEMHop; **+ modest SynthTwoHop**",
                "- No JSQuAD / no abstain; upsample compositional",
                "- Train/decode/merge via **`run_logged`**",
                "",
                "- Success bar: LB **> 0.322** (else keep e9)",
            ]
        ),
    )
    i_cfg = find_cell(nb, "# [step1.1 config]")
    cfg = _join(nb["cells"][i_cfg]).replace(
        "CONTEXT_TOP_K = 10  # Phase default",
        "CONTEXT_TOP_K = 8  # match e9",
    )
    _set_source(nb["cells"][i_cfg], cfg)

    freeze = '''# [phase7] Freeze e9 best (e10 failed — optional archive only)
from freeze_baseline import freeze_baseline_submission
try:
    freeze_baseline_submission(os.path.join(WORK_DIR, "e9_niilc_jaquad_sft"), dest_name="submission_e9.json")
except FileNotFoundError as e:
    print("[phase7] freeze e9 skipped:", e)
try:
    freeze_baseline_submission(os.path.join(WORK_DIR, "e10_twohop_rebuild_sft"), dest_name="submission_e10_fail.json")
except FileNotFoundError as e:
    print("[phase7] freeze e10 skipped:", e)
'''
    i_boot = find_cell(nb, "# [phase bootstrap]")
    nb["cells"].insert(i_boot + 1, _cell("markdown", ["## Phase7 — freeze e9 (best)"]))
    nb["cells"].insert(i_boot + 2, _cell("code", freeze.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(i_mq + 1, _cell("markdown", ["## Phase7 — e11 2-hop (q+name, mild merge, cond re-rerank)"]))
    nb["cells"].insert(i_mq + 2, _cell("code", _phase_title_reuse(tag).split("\n")))
    nb["cells"].insert(
        i_mq + 3,
        _cell(
            "code",
            _phase_twohop_cell(
                tag=tag,
                hop2_slots=3,
                hop2_first=False,
                hop2_query_mode="question_name",
                conditional_rerank=True,
            ).split("\n"),
        ),
    )
    seed = '''# [phase7] NEW retrieve vs e9/e10 — must rebuild generation_inputs
REUSE_PREV_GENERATION_INPUTS = False
FORCE_REBUILD_RETRIEVAL = True
print("[phase7] will rebuild generation_inputs (q+name hop2 + cond re-rerank)")
'''
    nb["cells"].insert(i_mq + 4, _cell("code", seed.split("\n")))
    _patch_force_rebuild_retrieval(nb)

    answer = '''# [phase7] Answer SFT v7 — LAST-SHOT pack on e11 retrieve
# Filters: compositional-first JEMHop, YES/NO cap, NIILC short answers, + SynthTwoHop
import os, subprocess, sys, json, importlib
from pathlib import Path
for _p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]:
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)
import build_sft_data
importlib.reload(build_sft_data)
from build_sft_data import build_sft_dataset
''' + RUN_LOGGED_IMPORT + '''

SFT_DIR = os.path.join(WORK_DIR, "sft", "v7_answer")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v7_qwen35_lora")
_title_backend = globals().get("_title_backend") or {}
if isinstance(_title_backend, dict):
    _title_backend["model"] = None
    _title_backend["tok"] = None
free_gpu()

paths = build_sft_dataset(
    retrieve,
    out_dir=SFT_DIR,
    context_top_k=CONTEXT_TOP_K,
    include_abstain=False,
    shuffle_abstain_n=0,
    jemhop_train_max_keep=1000,
    jemhop_upsample=3,                 # compositional upsample (not blind YES/NO)
    jemhop_prefer_compositional=True,
    jemhop_yes_no_scan_cap=180,
    jemhop_yes_no_max_frac=0.12,
    use_jsquad=False,
    use_niilc=True,
    use_jaquad=True,
    use_synth_twohop=True,             # last-shot: modest multi-hop synth
    synth_twohop_max_pairs=800,
    synth_twohop_max_keep=500,
    synth_twohop_max_scan=1000,
    niilc_max_keep=700,
    niilc_max_answer_len=40,
    jaquad_train_max_keep=1500,
    jaquad_train_max_scan=8000,
    force_rebuild=True,
)
print(paths)
meta = json.load(open(paths["meta"], encoding="utf-8"))
print("[phase7] by_source", meta.get("by_source_train"))
print("[phase7] by_kind", meta.get("by_kind_train"))
script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
n_train = sum(1 for _ in open(paths["train_chat"], encoding="utf-8") if _.strip())
steps_2ep = max(200, (n_train + 7) // 8 * 2)
print("[phase7] n_train=", n_train, "max_steps=", steps_2ep)
run_logged([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
run_logged([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
cmd = [
    sys.executable, "-u", str(script_train),
    "--train_chat", paths["train_chat"], "--val_chat", paths["val_chat"],
    "--out_dir", ADAPTER_DIR,
    "--max_steps", str(steps_2ep), "--max_length", "1536",
    "--batch_size", "1", "--grad_accum", "8",
    "--lr", "2e-5", "--lora_r", "16",
]
print("[phase7] running:", " ".join(cmd))
run_logged(cmd)
print("[phase7] adapter:", ADAPTER_DIR)
'''
    decode, merge, check = _phase_decode_merge_gen(
        tag=tag, sft_name="v7_answer", adapter_name="v7_qwen35_lora",
        merged_name="v7_qwen35_merged", local_merged="/content/qwen35_merged_v7",
        freeze_run="e9_niilc_jaquad_sft",
    )
    _insert_sft_before_vllm(
        nb,
        [
            "## Phase7 — answer SFT v7 (LAST-SHOT: filters + synth on e11 retrieve)",
            "Train/decode/merge via `run_logged`. **Stop if decode gate fails — keep e9.**",
        ],
        answer,
        decode,
        merge,
    )
    nb["cells"].append(_cell("code", check.split("\n")))
    out = ROOT / "phase7_e11_qname_hop2_sft.ipynb"
    write_nb(nb, out)
    # keep old filename as a pointer markdown-free copy for anyone still opening it
    write_nb(nb, ROOT / "phase7_e11_synth_twohop_sft.ipynb")
    print("also mirrored to phase7_e11_synth_twohop_sft.ipynb (superseded content)")


def make_phase8() -> None:
    """e12: continue LoRA from v7 at lower LR. ONE submit. Run only if e11 helped."""
    tag = "phase8"
    run_id = "e12_continue_lora"
    nb = load_base()
    apply_common(
        nb, phase="8", run_id=run_id,
        model="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    )
    patch_step51_ondemand(nb)
    _set_source(
        nb["cells"][0],
        "\n".join(
            [
                "# PHASE 8: ONE SUBMIT — e12 continue LoRA @ lower LR",
                "",
                "**Run only after e11.** Restart after step0.1, then Run All from step1.1.",
                "",
                "- Delta: **continue** from `v7_qwen35_lora` with lr=5e-6 (~extra epoch), same data+retrieve",
                "- Reuses e11 generation_inputs",
                "- Success bar: LB **≥ 0.55** (Maeda-style 2nd pass)",
            ]
        ),
    )
    i_cfg = find_cell(nb, "# [step1.1 config]")
    cfg = _join(nb["cells"][i_cfg]).replace(
        "CONTEXT_TOP_K = 10  # Phase default",
        "CONTEXT_TOP_K = 8  # match e10/e11",
    )
    _set_source(nb["cells"][i_cfg], cfg)

    freeze = '''# [phase8] Freeze e11
from freeze_baseline import freeze_baseline_submission
try:
    freeze_baseline_submission(os.path.join(WORK_DIR, "e11_synth_twohop_sft"), dest_name="submission_e11.json")
except FileNotFoundError as e:
    print("[phase8] freeze skipped:", e)
'''
    i_boot = find_cell(nb, "# [phase bootstrap]")
    nb["cells"].insert(i_boot + 1, _cell("markdown", ["## Phase8 — freeze e11"]))
    nb["cells"].insert(i_boot + 2, _cell("code", freeze.split("\n")))

    i_mq = find_cell(nb, "# [step5.2 multi-query")
    nb["cells"].insert(i_mq + 1, _cell("markdown", ["## Phase8 — same retrieve as e11"]))
    nb["cells"].insert(i_mq + 2, _cell("code", _phase_title_reuse(tag).split("\n")))
    nb["cells"].insert(
        i_mq + 3,
        _cell("code", _phase_twohop_cell(tag=tag, hop2_slots=4, hop2_first=True).split("\n")),
    )
    seed = '''# [phase8] reuse e11 generation_inputs
import os, shutil
REUSE_PREV_GENERATION_INPUTS = True
PREV_GI = os.path.join(WORK_DIR, "e11_synth_twohop_sft", "generation_inputs.json")
if not os.path.isfile(PREV_GI):
    PREV_GI = os.path.join(WORK_DIR, "e10_twohop_rebuild_sft", "generation_inputs.json")
os.makedirs(RUN_DIR, exist_ok=True)
if os.path.isfile(PREV_GI):
    dst = os.path.join(RUN_DIR, "generation_inputs.json")
    if not os.path.isfile(dst):
        shutil.copy2(PREV_GI, dst)
    meta = os.path.join(RUN_DIR, "generation_inputs_meta.json")
    if os.path.isfile(meta):
        os.remove(meta)
    print("[phase8] seeded GI from", PREV_GI)
FORCE_REBUILD_RETRIEVAL = False
'''
    nb["cells"].insert(i_mq + 4, _cell("code", seed.split("\n")))
    _patch_reuse_prev_gi(nb, "e11_synth_twohop_sft", tag)
    i_r = find_cell(nb, "# [step6.1 retrieval]")
    r6 = _join(nb["cells"][i_r]).replace(
        "FORCE_REBUILD_RETRIEVAL = False  # True で検索結果キャッシュを無視",
        "FORCE_REBUILD_RETRIEVAL = bool(globals().get('FORCE_REBUILD_RETRIEVAL', False))",
        1,
    )
    _set_source(nb["cells"][i_r], r6)

    answer = '''# [phase8] Continue LoRA from v7 @ lower LR (same v7 chat data; no data rebuild)
import os, subprocess, sys, shutil
from pathlib import Path
''' + RUN_LOGGED_IMPORT + '''

SFT_DIR = os.path.join(WORK_DIR, "sft", "v7_answer")
INIT_ADAPTER = os.path.join(WORK_DIR, "sft", "v7_qwen35_lora")
ADAPTER_DIR = os.path.join(WORK_DIR, "sft", "v8_qwen35_lora")
train_chat = os.path.join(SFT_DIR, "train_chat.jsonl")
val_chat = os.path.join(SFT_DIR, "val_chat.jsonl")
if not os.path.isfile(train_chat):
    raise SystemExit("missing v7_answer train_chat — run phase7 first")
if not os.path.isdir(INIT_ADAPTER):
    raise SystemExit("missing v7_qwen35_lora — run phase7 first")

_title_backend = globals().get("_title_backend") or {}
if isinstance(_title_backend, dict):
    _title_backend["model"] = None
    _title_backend["tok"] = None
free_gpu()

script_train = next(
    Path(p) / "train_sft_lora.py"
    for p in ["/content/LLM2/scripts", "/content/drive/MyDrive/LLM2/scripts", str(Path.cwd()/"scripts")]
    if (Path(p) / "train_sft_lora.py").is_file()
)
n_train = sum(1 for _ in open(train_chat, encoding="utf-8") if _.strip())
# ~1 extra epoch
steps = max(100, (n_train + 7) // 8)
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "peft==0.19.1"])
if os.path.isdir(ADAPTER_DIR):
    print("[phase8] warning: v8 adapter dir exists; training will write into it")
cmd = [
    sys.executable, "-u", str(script_train),
    "--train_chat", train_chat, "--val_chat", val_chat,
    "--out_dir", ADAPTER_DIR,
    "--init_adapter", INIT_ADAPTER,
    "--max_steps", str(steps), "--max_length", "1536",
    "--batch_size", "1", "--grad_accum", "8",
    "--lr", "5e-6", "--lora_r", "16",
]
print("[phase8] running:", " ".join(cmd))
run_logged(cmd)
print("[phase8] adapter:", ADAPTER_DIR)
'''
    decode, merge, check = _phase_decode_merge_gen(
        tag=tag, sft_name="v7_answer", adapter_name="v8_qwen35_lora",
        merged_name="v8_qwen35_merged", local_merged="/content/qwen35_merged_v8",
        freeze_run="e11_synth_twohop_sft",
    )
    _insert_sft_before_vllm(
        nb,
        ["## Phase8 — continue LoRA v8 (lr=5e-6)", "Uses v7 chat jsonl + init_adapter=v7."],
        answer,
        decode,
        merge,
    )
    nb["cells"].append(_cell("code", check.split("\n")))
    write_nb(nb, ROOT / "phase8_e12_continue_lora.ipynb")


def main() -> None:
    import sys
    only = [a for a in sys.argv[1:] if a.startswith("phase")]
    if not only:
        make_phase1()
        make_phase2()
        make_phase3()
        make_phase4()
        make_phase5()
        make_phase6()
        make_phase7()
        make_phase8()
        return
    for a in only:
        if a == "phase1":
            make_phase1()
        elif a == "phase2":
            make_phase2()
        elif a == "phase3":
            make_phase3()
        elif a == "phase4":
            make_phase4()
        elif a == "phase5":
            make_phase5()
        elif a == "phase6":
            make_phase6()
        elif a == "phase7":
            make_phase7()
        elif a == "phase8":
            make_phase8()
        else:
            raise SystemExit(f"unknown target {a}")


if __name__ == "__main__":
    main()
