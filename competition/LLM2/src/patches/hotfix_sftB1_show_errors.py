# [sftB1] run trainer — prints real errors (do NOT hide stderr)
import sys, os, subprocess
from pathlib import Path

for p in ["/content/drive/MyDrive/LLM2/scripts", "/content/LLM2/scripts", "/home/ubuntu/LLM2/scripts"]:
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
SFT_DIR = os.path.join(WORK_DIR, "sft")
OUT_DIR = os.path.join(SFT_DIR, "qwen35_lora")
train_chat = os.path.join(SFT_DIR, "train_chat.jsonl")
val_chat = os.path.join(SFT_DIR, "val_chat.jsonl")
assert os.path.isfile(train_chat), train_chat

script = next(
    Path(p) / "train_sft_lora.py"
    for p in [
        "/content/drive/MyDrive/LLM2/scripts",
        "/content/LLM2/scripts",
        "/home/ubuntu/LLM2/scripts",
    ]
    if (Path(p) / "train_sft_lora.py").is_file()
)
print("script =", script)

# Show deps briefly
subprocess.run([sys.executable, "-c", "import transformers, peft, datasets, torch; print('transformers', transformers.__version__); print('peft', peft.__version__); print('cuda', torch.cuda.is_available())"], check=False)

cmd = [
    sys.executable,
    str(script),
    "--train_chat", train_chat,
    "--val_chat", val_chat,
    "--out_dir", OUT_DIR,
    "--max_steps", "600",
    "--batch_size", "1",
    "--grad_accum", "8",
    "--lr", "1e-4",
    "--lora_r", "16",
    "--resume",
]
print("CMD:", " ".join(cmd))
# Inherit stdout/stderr so Colab shows the real traceback
ret = subprocess.run(cmd)
print("exit code =", ret.returncode)
if ret.returncode != 0:
    raise RuntimeError(
        "Training failed. Scroll UP for the Python Traceback from train_sft_lora.py "
        "(ModuleNotFoundError / OOM / etc.)."
    )
print("saved", OUT_DIR)
