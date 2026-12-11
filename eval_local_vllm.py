"""Evaluate a local vLLM-served model (Qwen3-4B Base / SFT / RL) under IncrementalDraftWrapper.

Default target is `hmc_val` (21 nights) so checkpoint selection never touches the locked T6 test set.

Example on AutoDL:
  # Terminal 1: start vLLM
  vllm serve checkpoints/qwen3_4b_sft_merged --served-model-name qwen3-4b-sft --max-model-len 32768 --port 8000

  # Terminal 2: evaluate on HMC-Val (21 nights)
  python eval_local_vllm.py --split hmc_val --model qwen3-4b-sft --workers 4
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import json
from pathlib import Path
import time
from typing import Any

import pb_grpo
from eeg_agent_bench.core.scenario import load_scenarios
from eeg_agent_bench.evaluators.hypnogram_metrics import (
    HypnogramArchitectureErrorEvaluator,
    HypnogramCohenKappaEvaluator,
    HypnogramMacroF1Evaluator,
    HypnogramTransitionAccuracyEvaluator,
)
from eeg_agent_bench.tools.loader import load_tool_registry
from eeg_agent_bench.types import Scenario

from pb_grpo.agents.qwen_bailian_agent import BailianQwenAgent, BailianQwenConfig
from pb_grpo.prompts.t6_incremental_sop import build_incremental_sop_messages
from pb_grpo.reward.pb_grpo_audit import compute_pb_grpo_returns_and_audit
from pb_grpo.synthesis.synthesize_sft import load_private_answer_keys
from pb_grpo.wrapper.incremental_draft import IncrementalDraftRunner


def _mean_metric(rows: list[dict[str, Any]], section: str, key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(float(r[section][key]) for r in rows) / len(rows), 4)


def main() -> int:
    ws_root = Path(__file__).resolve().parent
    bench_repo = pb_grpo.BENCHMARK_REPO

    parser = argparse.ArgumentParser(description="Evaluate local vLLM model under IncrementalDraftWrapper")
    parser.add_argument("--split", choices=["hmc_val", "t6_all"], default="hmc_val")
    parser.add_argument("--model", type=str, default="qwen3-4b-sft")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--context-window", type=int, default=32768, help="vLLM --max-model-len context window")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-turns", type=int, default=32, help="Base max turns (auto-scales up for >10h nights)")
    parser.add_argument("--no-adaptive-turns", action="store_true", help="Disable duration-based turn scaling")
    parser.add_argument("--max-consecutive-tool-errors", type=int, default=5)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if cached completed trajectory exists")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "hmc_val":
        scen_path = ws_root / "data/hmc/scenarios/hmc_val.jsonl"
        run_path = ws_root / "data/hmc/runtime/hmc_val.jsonl"
        key_path = ws_root / "data/hmc/answer_keys/hmc_val.jsonl"
        data_root = ws_root
    else:
        scen_path = bench_repo / "benchmark/scenarios/T6.jsonl"
        run_path = bench_repo / "benchmark/runtime/T6.jsonl"
        key_path = bench_repo / "benchmark/answer_keys/T6.jsonl"
        data_root = bench_repo.parent

    out_dir = args.output_dir or (ws_root / "outputs" / f"eval_{args.split}_{args.model.replace('/', '_')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)

    scenarios = load_scenarios(
        scen_path,
        answer_key_path=None,
        runtime_manifest_path=run_path,
        data_root=data_root,
    )
    for sc in scenarios:
        sc.gold_private = {}
    if args.max_records is not None:
        scenarios = scenarios[: args.max_records]

    gold_map = load_private_answer_keys(key_path)
    tool_registry = load_tool_registry(bench_repo / "configs/tools.yaml")

    # Reserve max_tokens + >=3500 token safety cushion below vLLM max_model_len
    prompt_budget = max(8192, min(25500, args.context_window - args.max_tokens - 3500))

    cfg = BailianQwenConfig(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
        thinking_budget=None,
    )
    agent = BailianQwenAgent(cfg)
    runner = IncrementalDraftRunner(
        tool_registry=tool_registry,
        max_turns=args.max_turns,
        max_tool_calls=max(1, args.max_turns - 2),
        max_protocol_retries=2,
        max_consecutive_tool_errors=args.max_consecutive_tool_errors,
        max_prompt_tokens=prompt_budget,
        adaptive_turn_budget=not args.no_adaptive_turns,
        require_full_coverage_before_finish=True,
        enable_sliding_fold=True,
        keep_recent_fine=1,
        fold_tail_epochs=0,
    )

    print(
        f"[vLLM Eval] split={args.split} (n={len(scenarios)}), model={args.model}, "
        f"url={args.base_url}, thinking={args.enable_thinking}, prompt_budget={prompt_budget}, "
        f"max_consec_err={args.max_consecutive_tool_errors}, workers={args.workers}",
        flush=True,
    )
    t0 = time.monotonic()

    def eval_one(sc: Scenario) -> dict[str, Any]:
        t_file = out_dir / "trajectories" / f"{sc.scenario_id}.json"
        if not args.overwrite and t_file.exists():
            cached = json.loads(t_file.read_text(encoding="utf-8"))
            if cached.get("scenario_id") == sc.scenario_id and "official_metrics" in cached:
                return cached

        tool_specs = tool_registry.list_for_scenario(sc)
        init_msgs = build_incremental_sop_messages(sc, tool_specs)
        bundle = runner.run(sc, agent, init_msgs, evaluators=None)
        ev_res = bundle["eval_result"]

        gold_labels = list(gold_map[sc.scenario_id]["epoch_labels_aasm"])
        draft_labels = list(bundle["final_draft_labels"])
        committed_epochs = sum(1 for x in draft_labels if x != "__UNCOMMITTED__")
        committed_cov = round(committed_epochs / max(len(gold_labels), 1), 4)

        # Accuracy strictly on the epochs the model actually committed (before W-padding)
        if committed_epochs > 0:
            committed_correct = sum(
                1 for d, g in zip(draft_labels, gold_labels) if d != "__UNCOMMITTED__" and d == g
            )
            committed_only_acc = round(committed_correct / committed_epochs, 4)
        else:
            committed_only_acc = 0.0

        sc_gold = copy.deepcopy(sc)
        sc_gold.gold_private = copy.deepcopy(gold_map[sc.scenario_id])
        pred = ev_res.prediction

        s_f1 = HypnogramMacroF1Evaluator().evaluate(sc_gold, pred)
        s_kappa = HypnogramCohenKappaEvaluator().evaluate(sc_gold, pred)
        s_trans = HypnogramTransitionAccuracyEvaluator().evaluate(sc_gold, pred)
        s_arch = HypnogramArchitectureErrorEvaluator().evaluate(sc_gold, pred)

        r_final, _, audit = compute_pb_grpo_returns_and_audit(
            turns=bundle["audit_turns"],
            gold_labels=gold_labels,
        )

        draft_metrics = {
            "macro_f1": round(float(s_f1.value), 4),
            "cohen_kappa": round(float(s_kappa.value), 4),
            "epoch_accuracy": round(float(s_f1.details.get("epoch_accuracy", 0.0)), 4),
            "committed_only_epoch_accuracy": committed_only_acc,
            "transition_accuracy": round(float(s_trans.value), 4),
            "architecture_mae": round(float(-s_arch.value), 4),
            "r_final": round(float(r_final), 4),
            "per_class_f1": {
                cls: round(float(info["f1"]), 4)
                for cls, info in (s_f1.details.get("per_class") or {}).items()
            },
        }

        # Prevent 0-commit failed runs from masquerading as an all-"W" dummy score (e.g. F1=0.0867)!
        if ev_res.status != "completed" and committed_epochs == 0:
            official_metrics = {
                "macro_f1": 0.0,
                "cohen_kappa": 0.0,
                "epoch_accuracy": 0.0,
                "committed_only_epoch_accuracy": 0.0,
                "transition_accuracy": 0.0,
                "architecture_mae": 1.0,
                "r_final": 0.0,
            }
        else:
            official_metrics = {
                k: v for k, v in draft_metrics.items() if k != "per_class_f1"
            }

        term_reason = str(ev_res.usage.get("termination_reason", "unknown"))
        clean_full_cov = (
            ev_res.status == "completed"
            and not ev_res.usage.get("format_failure", False)
            and committed_cov >= 0.9999
        )

        compact_audit_turns = [
            {k: v for k, v in t.items() if k != "observation_content"}
            for t in bundle["audit_turns"]
        ]

        rec = {
            "scenario_id": sc.scenario_id,
            "status": ev_res.status,
            "clean_full_coverage": clean_full_cov,
            "termination_reason": term_reason,
            "committed_epochs": committed_epochs,
            "n_epochs_total": len(gold_labels),
            "committed_coverage": committed_cov,
            "error": ev_res.error,
            "metrics": official_metrics,
            "official_metrics": official_metrics,
            "draft_metrics": draft_metrics,
            "audit": {k: v for k, v in audit.items() if k != "step_breakdown"},
            "usage": ev_res.usage,
            "prediction": pred,
            "audit_turns": compact_audit_turns,
        }
        t_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(eval_one, sc): sc for sc in scenarios}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            m = rec["official_metrics"]
            a = rec["audit"]
            u = rec["usage"]
            print(
                f"  [{idx}/{len(scenarios)}] {rec['scenario_id']} | "
                f"status={rec['status']} ({rec['termination_reason']}) cov={rec['committed_coverage']*100:.1f}% | "
                f"F1={m['macro_f1']:.4f} k={m['cohen_kappa']:.4f} EpAcc={m['epoch_accuracy']:.4f} "
                f"(CommitAcc={m['committed_only_epoch_accuracy']:.4f}) | "
                f"turns={u['turns']} prem={a['premature_commit_rate']:.3f} err={a['n_tool_errors']}",
                flush=True,
            )

    n = max(len(results), 1)
    completed_rows = [r for r in results if r["status"] == "completed"]
    clean_rows = [r for r in results if r["clean_full_coverage"]]
    nonempty_rows = [r for r in results if r["committed_epochs"] > 0]
    term_counts = dict(collections.Counter(r["termination_reason"] for r in results))

    summary = {
        "split": args.split,
        "model": args.model,
        "n_scenarios": len(results),
        "completion_stats": {
            "n_status_completed": len(completed_rows),
            "n_clean_full_coverage": len(clean_rows),
            "clean_full_coverage_rate": round(len(clean_rows) / n, 4),
            "n_failed": sum(1 for r in results if r["status"] != "completed"),
            "n_zero_commit_runs": sum(1 for r in results if r["committed_epochs"] == 0),
            "mean_committed_coverage": round(sum(r["committed_coverage"] for r in results) / n, 4),
            "termination_reasons": term_counts,
        },
        # Backward-compatible top-level averages (0-commit crashes scored 0.0 instead of dummy all-W 0.0867)
        "mean_macro_f1": _mean_metric(results, "official_metrics", "macro_f1"),
        "mean_cohen_kappa": _mean_metric(results, "official_metrics", "cohen_kappa"),
        "mean_epoch_accuracy": _mean_metric(results, "official_metrics", "epoch_accuracy"),
        "mean_committed_only_epoch_accuracy": _mean_metric(results, "official_metrics", "committed_only_epoch_accuracy"),
        "mean_transition_accuracy": _mean_metric(results, "official_metrics", "transition_accuracy"),
        "mean_architecture_mae": _mean_metric(results, "official_metrics", "architecture_mae"),
        "completed_only_metrics": {
            "count": len(completed_rows),
            "mean_macro_f1": _mean_metric(completed_rows, "official_metrics", "macro_f1"),
            "mean_cohen_kappa": _mean_metric(completed_rows, "official_metrics", "cohen_kappa"),
            "mean_epoch_accuracy": _mean_metric(completed_rows, "official_metrics", "epoch_accuracy"),
        },
        "nonempty_draft_metrics": {
            "count": len(nonempty_rows),
            "mean_macro_f1": _mean_metric(nonempty_rows, "draft_metrics", "macro_f1"),
            "mean_cohen_kappa": _mean_metric(nonempty_rows, "draft_metrics", "cohen_kappa"),
            "mean_committed_only_epoch_accuracy": _mean_metric(
                nonempty_rows, "draft_metrics", "committed_only_epoch_accuracy"
            ),
        },
        "mean_premature_commit_rate": round(sum(r["audit"]["premature_commit_rate"] for r in results) / n, 4),
        "mean_draft_churn_rate": round(sum(r["audit"]["draft_churn_rate"] for r in results) / n, 4),
        "total_tool_errors": sum(r["audit"]["n_tool_errors"] for r in results),
        "mean_turns": round(sum(r["usage"]["turns"] for r in results) / n, 2),
        "total_context_compaction_retries": sum(
            int(r["usage"].get("context_compaction_retries", 0)) for r in results
        ),
        "wall_time_sec": round(time.monotonic() - t0, 2),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
