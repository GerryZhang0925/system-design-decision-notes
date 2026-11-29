# Colab: Runtime > Restart session, then run THIS cell only (first).
# Fixes: Drive path + CUDA-already-initialized → vLLM Engine core init failed

import os, shutil, time

# before importing vllm / torch
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

SRC = "/content/drive/MyDrive/LLM講座最終コンペ_work/sft/qwen35_merged"
DST = "/content/qwen35_merged"

assert os.path.isdir(SRC), SRC
if os.path.isdir(DST):
    shutil.rmtree(DST)
print("copying merged model Drive -> /content ...")
t0 = time.time()
shutil.copytree(SRC, DST)
print("copied in %.0fs" % (time.time() - t0), os.listdir(DST))

SEED = 42
from vllm import LLM

llm = LLM(
    model=DST,
    trust_remote_code=True,
    dtype="float16",
    max_model_len=8192,
    gpu_memory_utilization=0.5,
    enforce_eager=True,
    seed=SEED,
    limit_mm_per_prompt={"image": 0, "video": 0},
)
print("OK", DST)

# Keep `llm` for step8, or wrap into generator:
GENERATOR = {
    "model": DST,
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
