#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
PROJECT=$ROOT/PB-GRPO
VENV=$ROOT/t6-eval-venv
export EEG_AGENT_BENCHMARK_REPO=$ROOT/EEGAgentBenchmark
export PATH=$VENV/bin:/root/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$PROJECT"

echo 'Waiting for the first T6 recording and evaluation environment'
while [[ ! -f "$ROOT/data/sleep_edfx/processed/c3_sleep_sc_SC4001E0.edf" ]] || ! grep -q 'T6 environment ready' "$ROOT/t6_env_prepare.log"; do
  if ! grep -q 'T6 data ready' "$ROOT/t6_data_prepare.log" && ! kill -0 1947 2>/dev/null; then
    echo 'T6 data preparation stopped before completion'; exit 1
  fi
  if ! grep -q 'T6 environment ready' "$ROOT/t6_env_prepare.log" && ! kill -0 1948 2>/dev/null; then
    echo 'T6 environment installation stopped before completion'; exit 1
  fi
  sleep 30
done

server_pid=''
cleanup() { if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT

for kind in sft base; do
  if [[ "$kind" == base ]]; then model="$ROOT/models/Qwen3-4B"; else model="$PROJECT/checkpoints/qwen3_4b_sft_merged"; fi
  name="qwen3-4b-$kind"
  echo "Starting $name"
  "$VENV/bin/vllm" serve "$model" --served-model-name "$name" --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 4 > "$ROOT/t6_${kind}_vllm.log" 2>&1 &
  server_pid=$!
  ready=0
  for ((i=0; i<120; i++)); do
    if curl -fs http://127.0.0.1:8000/health > /dev/null; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then echo "$name server exited"; exit 1; fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then echo "$name server startup timed out"; exit 1; fi
  echo "Testing $name on one T6 scenario"
  "$VENV/bin/python" eval_local_vllm.py --split t6_all --model "$name" --max-records 1 --max-turns 100 --workers 1 --output-dir "$PROJECT/outputs/t6_compare_$kind" > "$ROOT/t6_${kind}_smoke.log" 2>&1
  echo 'Waiting for all T6 recordings before the full evaluation'
  while ! grep -q 'T6 data ready' "$ROOT/t6_data_prepare.log"; do
    if ! kill -0 1947 2>/dev/null; then echo 'T6 data preparation stopped before completion'; exit 1; fi
    sleep 30
  done
  echo "Evaluating $name on all T6 scenarios"
  "$VENV/bin/python" eval_local_vllm.py --split t6_all --model "$name" --max-turns 100 --workers 4 --output-dir "$PROJECT/outputs/t6_compare_$kind" > "$ROOT/t6_${kind}_eval.log" 2>&1
  cleanup
  server_pid=''
done
echo 'Both T6 evaluations finished'
