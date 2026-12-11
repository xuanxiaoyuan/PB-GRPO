#!/usr/bin/env bash
set -euo pipefail

# One-click Cold-Start SFT + LoRA Merge script for AutoDL (1 x A800 80GB)
# Run from the PB-GRPO project root: bash scripts/run_sft_autodl.sh

# 1. Copy LLaMA-Factory dataset_info.json into the exported SFT folder
cp scripts/dataset_info.json outputs/sft_hmc_qwen4max/dataset_info.json

# 2. Optional: use HF-Mirror in mainland China if downloading Qwen/Qwen3-4B from HuggingFace
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 3. Train Qwen3-4B LoRA (2 epochs, mask_history=true, cutoff_len=32768)
llamafactory-cli train scripts/sft_qwen3_4b_lora.yaml

# 4. Merge LoRA weights into standalone BF16 checkpoint for vLLM & verl RL
llamafactory-cli export \
  --model_name_or_path Qwen/Qwen3-4B \
  --adapter_name_or_path checkpoints/qwen3_4b_sft_lora \
  --template qwen3 \
  --finetuning_type lora \
  --export_dir checkpoints/qwen3_4b_sft_merged \
  --export_size 5 \
  --export_device cpu \
  --export_legacy_format false

echo "Done! Merged SFT model saved to: checkpoints/qwen3_4b_sft_merged"
