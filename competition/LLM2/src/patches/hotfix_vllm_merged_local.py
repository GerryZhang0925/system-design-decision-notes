"""
Colab paste: load merged Qwen LoRA with vLLM after Runtime Restart.

Do NOT import torch / call free_gpu() before LLM(...) — CUDA-already-initialized
breaks vLLM spawn on Colab.
"""

# --- paste below into a fresh Colab cell AFTER Runtime > Restart session ---
CODE = r'''
import json, os, time, re, gc
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
RUN_ID = "e4_multiquery_heuristic"  # <-- match your run
RUN_DIR = os.path.join(WORK_DIR, RUN_ID)
MERGED = os.path.join(WORK_DIR, "sft", "qwen35_merged")
os.makedirs(RUN_DIR, exist_ok=True)

assert os.path.isdir(MERGED), MERGED
files = sorted(os.listdir(MERGED))
print("merged files:", files)
assert any(f.endswith(".safetensors") or f.startswith("pytorch_model") for f in files), files
assert "config.json" in files

def write_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

SEED = 42
GEN_BATCH_SIZE = 10
GENERATOR = {
    "model": MERGED,
    "revision": None,
    "max_new_tokens": 256,
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.05,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",
    "enforce_eager": True,
    "enable_thinking": False,
    "use_structured_outputs": True,
    "text_only": True,
}
write_json(os.path.join(RUN_DIR, "generation_config.json"), {
    "generator": GENERATOR, "seed": SEED, "batch_size": GEN_BATCH_SIZE,
})

def answer_schema(contexts):
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]},
        },
        "required": ["answer", "chunk_id"],
        "additionalProperties": False,
    }

def parse_answer(raw):
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid

class VLLMGenerator:
    def __init__(self, spec):
        self.spec = spec
        import contextlib, importlib
        try:
            m = importlib.import_module("vllm.utils.system_utils")
            if hasattr(m, "suppress_stdout"):
                m.suppress_stdout = contextlib.nullcontext
        except ImportError:
            pass
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if spec["text_only"] else {}
        llm_kwargs = dict(
            model=spec["model"],
            dtype=spec["dtype"],
            max_model_len=spec["max_model_len"],
            gpu_memory_utilization=spec["gpu_memory_utilization"],
            enforce_eager=spec["enforce_eager"],
            seed=SEED,
            trust_remote_code=True,
            **extra,
        )
        # local path: do not pass revision=None (can break some vLLM versions)
        if spec.get("revision"):
            llm_kwargs["revision"] = spec["revision"]
        self.llm = LLM(**llm_kwargs)
        self.sampling = dict(max_tokens=spec["max_new_tokens"], seed=SEED, **{k: spec[k] for k in (
            "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")})
        self.SamplingParams, self.StructuredOutputsParams = SamplingParams, StructuredOutputsParams

    def generate(self, prompts, schemas):
        params = [self.SamplingParams(
            **self.sampling,
            structured_outputs=self.StructuredOutputsParams(json=s) if self.spec["use_structured_outputs"] else None)
            for s in schemas]
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        outs = self.llm.chat(conversations, params, use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": self.spec["enable_thinking"]})
        return [o.outputs[0].text for o in outs]

t0 = time.time()
generator = VLLMGenerator(GENERATOR)
print("[generator] %s (%.0f s)" % (GENERATOR["model"], time.time() - t0))
'''
