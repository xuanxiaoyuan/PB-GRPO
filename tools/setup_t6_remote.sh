#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp
python -m venv --system-site-packages /root/autodl-tmp/t6-eval-venv
/root/autodl-tmp/t6-eval-venv/bin/pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple vllm mne scipy openai pyyaml
/root/autodl-tmp/t6-eval-venv/bin/pip install --no-deps -e /root/autodl-tmp/EEGAgentBenchmark
echo 'T6 environment ready'
