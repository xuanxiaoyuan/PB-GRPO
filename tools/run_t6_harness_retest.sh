#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
PROJECT=$ROOT/PB-GRPO
VENV=$ROOT/t6-eval-venv
export EEG_AGENT_BENCHMARK_REPO=$ROOT/EEGAgentBenchmark
export PATH=$VENV/bin:/root/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$PROJECT"
server_pid=''
cleanup() { if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT
echo 'Starting SFT model server'
"$VENV/bin/vllm" serve "$PROJECT/checkpoints/qwen3_4b_sft_merged" --served-model-name qwen3-4b-sft --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 4 > "$ROOT/t6_sft_harness_server.log" 2>&1 &
server_pid=$!
ready=0
for ((i=0; i<120; i++)); do
  if curl -fs http://127.0.0.1:8000/health > /dev/null; then ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then echo 'SFT server exited'; exit 1; fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then echo 'SFT server startup timed out'; exit 1; fi
echo 'Evaluating first T6 scenario with updated harness'
"$VENV/bin/python" eval_local_vllm.py --split t6_all --model qwen3-4b-sft --max-records 1 --workers 1 --output-dir "$PROJECT/outputs/t6_sft_harness_retest" --overwrite > "$ROOT/t6_sft_harness_eval.log" 2>&1
echo 'SFT harness retest finished'
