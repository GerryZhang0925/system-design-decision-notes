#!/bin/bash
# peft>=0.19 raises if torchao is installed but <0.16
# Standard LoRA SFT does not need torchao — uninstall it.
pip uninstall -y torchao
pip install -q "peft>=0.19.0"
# Do NOT downgrade peft to 0.17 with transformers 5.x (HybridCache ImportError)
