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
for kind in sft base; do
  if [[ "$kind" == sft ]]; then model="$PROJECT/checkpoints/qwen3_4b_sft_merged"; else model="$ROOT/models/Qwen3-4B"; fi
  name="qwen3-4b-$kind"
  echo "Starting $name"
  "$VENV/bin/vllm" serve "$model" --served-model-name "$name" --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 4 > "$ROOT/t6_${kind}_five_harness_server.log" 2>&1 &
  server_pid=$!
  ready=0
  for ((i=0; i<120; i++)); do
    if curl -fs http://127.0.0.1:8000/health > /dev/null; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then echo "$name server exited"; exit 1; fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then echo "$name server startup timed out"; exit 1; fi
  echo "Evaluating $name on first five T6 scenarios"
  "$VENV/bin/python" eval_local_vllm.py --split t6_all --model "$name" --max-records 5 --workers 4 --output-dir "$PROJECT/outputs/t6_${kind}_harness_retest" > "$ROOT/t6_${kind}_five_harness_eval.log" 2>&1
  cp "$PROJECT/outputs/t6_${kind}_harness_retest/eval_summary.json" "$PROJECT/outputs/t6_${kind}_harness_retest/eval_summary_first5.json"
  cleanup
  server_pid=''
done
echo 'Both first-five T6 evaluations finished'
echo 'Handing off to the full T6 evaluation queue'
exec bash "$ROOT/run_t6_full_harness.sh"
