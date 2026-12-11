#!/bin/bash
# Read-only probe of the mprl_yzy box. Safe to run: nothing is modified.
echo "=== GPU 概览 ==="
nvidia-smi --query-gpu=index,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
echo "=== GPU 上的进程 ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "=== 我自己的进程 ==="
ps -u mprl_yzy -o pid,etime,pcpu,rss,cmd --sort=-pcpu 2>/dev/null | head -8
echo "=== 当前登录用户 ==="
who 2>/dev/null | head -6
echo "=== torch ==="
python3 -c 'import torch; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| avail", torch.cuda.is_available(), "| count", torch.cuda.device_count())' 2>&1 | tail -3
echo "=== 关键包 ==="
pip3 list 2>/dev/null | grep -iE "^(torch|transformers|vllm|accelerate|trl|peft|datasets|deepspeed|flash|xformers|vllm)" | head -12
echo "=== 工作目录 ==="
ls -la /Harddisk/disk2/yzy 2>&1 | head -12
echo "--- test/ ---"
ls -la /Harddisk/disk2/yzy/test 2>&1 | head -12
echo "=== 磁盘 ==="
df -h /Harddisk/disk2 | tail -1
echo "=== CUDA 工具链 / conda ==="
ls -d /usr/local/cuda* 2>/dev/null
nvcc --version 2>&1 | tail -2
ls -d "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda 2>/dev/null
command -v python python3 pip pip3
