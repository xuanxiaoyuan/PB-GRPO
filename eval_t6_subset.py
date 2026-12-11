"""Head-to-Head T6 Subset Evaluation: Original Source Code (Vanilla ReAct) vs IncrementalDraftWrapper.

Runs the EXACT same model (`qwen4-max`, `enable_thinking=True`, `temperature=0.0`) on the first
5 scenarios of `EEGAgentBench-T6` (`SC4001E0` .. `SC4021E0`) under BOTH:
  1. `vanilla_original`: Unmodified `EEGAgentBenchmark` `T6SleepTask` prompt + `run_scenario` loop
     + `OpenAICompatibleAdapter` + `ToolEnvironment` (stateless ReAct, single-shot final RLE).
  2. `draft_wrapper`: Our `IncrementalDraftWrapper` + clinical electrophysiology SOP prompt.
Also attaches cached historical `deepseek-v4.1-flash` scores on the same 5 scenarios for reference.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import pb_grpo
from eeg_agent_bench.agents.adapters.openai_compatible import OpenAICompatibleAdapter
from eeg_agent_bench.config import AgentConfig, RolloutConfig
from eeg_agent_bench.core.scenario import load_scenarios
from eeg_agent_bench.envs.tool_env import ToolEnvironment
from eeg_agent_bench.evaluators.hypnogram_metrics import (
    HypnogramArchitectureErrorEvaluator,
    HypnogramCohenKappaEvaluator,
    HypnogramMacroF1Evaluator,
    HypnogramTransitionAccuracyEvaluator,
)
from eeg_agent_bench.runners.run_scenario import run_scenario
from eeg_agent_bench.tasks.t6_sleep.prompt import T6SleepTask
from eeg_agent_bench.tools.loader import load_tool_registry
from eeg_agent_bench.types import Scenario, TrajectoryEventType

from pb_grpo.agents.qwen_bailian_agent import BailianQwenAgent, BailianQwenConfig
from pb_grpo.prompts.t6_incremental_sop import build_incremental_sop_messages
from pb_grpo.reward.pb_grpo_audit import compute_pb_grpo_returns_and_audit
from pb_grpo.wrapper.incremental_draft import IncrementalDraftRunner, _observation_has_tool_error

_LOCK = threading.Lock()


def _load_dotenv(ws_root: Path) -> None:
    env_file = ws_root / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def load_prior_baseline_scores(
    prior_runs_jsonl: Path,
    scenarios_by_id: dict[str, Scenario],
    gold_by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not prior_runs_jsonl.exists():
        return {}
    f1_ev = HypnogramMacroF1Evaluator()
    kappa_ev = HypnogramCohenKappaEvaluator()
    out: dict[str, dict[str, Any]] = {}
    for line in prior_runs_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("invalid") or row.get("status") != "completed":
            continue
        sid = row["scenario_id"]
        if sid not in scenarios_by_id or sid not in gold_by_id:
            continue
        sc_copy = copy.deepcopy(scenarios_by_id[sid])
        sc_copy.gold_private = copy.deepcopy(gold_by_id[sid])
        pred = row.get("prediction") or {}
        f1 = f1_ev.evaluate(sc_copy, pred).value
        kappa = kappa_ev.evaluate(sc_copy, pred).value
        usage = row.get("usage") or {}
        out[sid] = {
            "macro_f1": round(float(f1), 4),
            "cohen_kappa": round(float(kappa), 4),
            "turns": usage.get("turns"),
            "tool_calls": usage.get("tool_calls"),
            "format_failure": usage.get("format_failure", False),
            "total_tokens": usage.get("total_tokens"),
        }
    return out


def score_prediction_post_hoc(
    public_sc: Scenario,
    gold: dict[str, Any],
    prediction: dict[str, Any],
) -> dict[str, Any]:
    sc_gold = copy.deepcopy(public_sc)
    sc_gold.gold_private = copy.deepcopy(gold)
    s_f1 = HypnogramMacroF1Evaluator().evaluate(sc_gold, prediction)
    s_kappa = HypnogramCohenKappaEvaluator().evaluate(sc_gold, prediction)
    s_trans = HypnogramTransitionAccuracyEvaluator().evaluate(sc_gold, prediction)
    s_arch = HypnogramArchitectureErrorEvaluator().evaluate(sc_gold, prediction)
    return {
        "macro_f1": round(float(s_f1.value), 4),
        "cohen_kappa": round(float(s_kappa.value), 4),
        "transition_accuracy": round(float(s_trans.value), 4),
        "architecture_mae": round(float(-s_arch.value), 4),
        "epoch_accuracy": s_f1.details.get("epoch_accuracy", 0.0),
        "rle_coverage": s_f1.details.get("coverage", 0.0),
        "per_class_f1": {
            cls: info["f1"]
            for cls, info in (s_f1.details.get("per_class") or {}).items()
        },
    }


def run_vanilla_original_one(
    public_sc: Scenario,
    gold: dict[str, Any],
    tool_registry: Any,
    model: str,
    temperature: float,
    enable_thinking: bool,
    thinking_budget: int,
    max_turns: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Run 1 scenario using EEGAgentBenchmark's original T6SleepTask + run_scenario."""
    traj_file = out_dir / "vanilla_original" / f"{public_sc.scenario_id}.json"
    if traj_file.exists():
        cached = json.loads(traj_file.read_text(encoding="utf-8"))
        if cached.get("status") == "completed":
            return cached

    sc = copy.deepcopy(public_sc)
    sc.gold_private = {}  # Strict zero-leakage during rollout

    extra_body: dict[str, Any] = {"enable_thinking": enable_thinking}
    if enable_thinking and thinking_budget:
        extra_body["thinking_budget"] = thinking_budget

    agent_cfg = AgentConfig(
        name=f"{model}-vanilla-original",
        provider="openai_compatible",
        model=model,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env="DASHSCOPE_API_KEY",
        temperature=temperature,
        max_tokens=8192,  # Full 8192 allowance for single-shot RLE output, matching original yaml
        response_format="text",
        tool_protocol="text",
        request_timeout=180.0,
        max_retries=4,
        extra_body=extra_body,
    )
    adapter = OpenAICompatibleAdapter(agent_cfg)
    env = ToolEnvironment(tool_registry)
    task = T6SleepTask()
    tool_specs = tool_registry.list_for_scenario(sc)
    initial_messages = task.build_messages(sc, tool_specs)

    rollout_cfg = RolloutConfig(
        max_turns=max_turns,
        max_tool_calls=max_turns - 2,
        max_tool_calls_per_turn=3,
        max_protocol_retries=3,
    )

    eval_res, traj_entries = run_scenario(
        scenario=sc,
        agent=adapter,
        env=env,
        tool_registry=tool_registry,
        evaluators=[],  # score strictly post-hoc below
        initial_messages=initial_messages,
        rollout_config=rollout_cfg,
    )

    parsed_pred = task.parse_final_answer(eval_res.prediction)
    if eval_res.status != "completed" and not (parsed_pred.get("hypnogram_rle") or []):
        metrics = {
            "macro_f1": 0.0,
            "cohen_kappa": 0.0,
            "transition_accuracy": 0.0,
            "architecture_mae": 1.0,
            "epoch_accuracy": 0.0,
            "rle_coverage": 0.0,
            "per_class_f1": {},
        }
    else:
        metrics = score_prediction_post_hoc(sc, gold, parsed_pred)

    # Count tool errors (8000-token overflows, invalid channels, protocol errors) in original trace
    n_tool_errors = 0
    n_protocol_errors = 0
    for te in traj_entries:
        if te.event_type == TrajectoryEventType.TOOL_CALL and te.observation:
            if _observation_has_tool_error(
                str(te.observation.get("status", "ok")),
                te.observation.get("content"),
                te.observation.get("error"),
            ):
                n_tool_errors += 1
        elif te.event_type == TrajectoryEventType.ERROR:
            n_protocol_errors += 1

    rec = {
        "protocol": "vanilla_original",
        "scenario_id": sc.scenario_id,
        "n_epochs_total": sc.records[0].metadata.get("n_epochs_total"),
        "duration_hours": round(float(sc.records[0].metadata.get("duration_sec", 0)) / 3600.0, 2),
        "status": eval_res.status,
        "error": eval_res.error,
        "metrics": metrics,
        "usage": eval_res.usage,
        "n_tool_errors": n_tool_errors,
        "n_protocol_errors": n_protocol_errors,
        "prediction": parsed_pred,
    }
    with _LOCK:
        traj_file.parent.mkdir(parents=True, exist_ok=True)
        traj_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def run_draft_wrapper_one(
    public_sc: Scenario,
    gold: dict[str, Any],
    tool_registry: Any,
    model: str,
    temperature: float,
    enable_thinking: bool,
    thinking_budget: int,
    max_turns: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Run 1 scenario using our IncrementalDraftWrapper + upgraded SOP prompt."""
    traj_file = out_dir / "draft_wrapper" / f"{public_sc.scenario_id}.json"
    if traj_file.exists():
        cached = json.loads(traj_file.read_text(encoding="utf-8"))
        if cached.get("status") == "completed":
            return cached

    sc = copy.deepcopy(public_sc)
    sc.gold_private = {}

    cfg = BailianQwenConfig(
        model=model,
        temperature=temperature,
        max_tokens=4096,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget if enable_thinking else None,
    )
    agent = BailianQwenAgent(cfg)
    runner = IncrementalDraftRunner(
        tool_registry=tool_registry,
        max_turns=max_turns,
        max_tool_calls=max_turns - 2,
        max_protocol_retries=2,
        require_full_coverage_before_finish=True,
    )

    tool_specs = tool_registry.list_for_scenario(sc)
    init_msgs = build_incremental_sop_messages(sc, tool_specs)
    bundle = runner.run(sc, agent, init_msgs, evaluators=None)
    ev_res = bundle["eval_result"]

    committed_epochs = int(ev_res.usage.get("committed_epochs", 0))
    if ev_res.status != "completed" and committed_epochs == 0:
        metrics = {
            "macro_f1": 0.0,
            "cohen_kappa": 0.0,
            "transition_accuracy": 0.0,
            "architecture_mae": 1.0,
            "epoch_accuracy": 0.0,
            "rle_coverage": 0.0,
            "per_class_f1": {},
            "r_final": 0.0,
        }
        _, _, audit = compute_pb_grpo_returns_and_audit(
            turns=bundle["audit_turns"],
            gold_labels=list(gold["epoch_labels_aasm"]),
        )
    else:
        metrics = score_prediction_post_hoc(sc, gold, ev_res.prediction)
        r_final, _, audit = compute_pb_grpo_returns_and_audit(
            turns=bundle["audit_turns"],
            gold_labels=list(gold["epoch_labels_aasm"]),
        )
        metrics["r_final"] = round(float(r_final), 4)

    rec = {
        "protocol": "draft_wrapper",
        "scenario_id": sc.scenario_id,
        "n_epochs_total": sc.records[0].metadata.get("n_epochs_total"),
        "duration_hours": round(float(sc.records[0].metadata.get("duration_sec", 0)) / 3600.0, 2),
        "status": ev_res.status,
        "error": ev_res.error,
        "metrics": metrics,
        "usage": ev_res.usage,
        "n_tool_errors": audit["n_tool_errors"],
        "premature_commit_rate": audit["premature_commit_rate"],
        "draft_churn_rate": audit["draft_churn_rate"],
        "prediction": ev_res.prediction,
        "audit_turns": [
            {k: v for k, v in t.items() if k != "observation_content"}
            for t in bundle["audit_turns"]
        ],
    }
    with _LOCK:
        traj_file.parent.mkdir(parents=True, exist_ok=True)
        traj_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def main() -> int:
    ws_root = Path(__file__).resolve().parent
    _load_dotenv(ws_root)

    bench_repo = pb_grpo.BENCHMARK_REPO
    eeg_data_root = bench_repo.parent  # D:\learn\eegagent1

    parser = argparse.ArgumentParser(description="Head-to-Head T6 Subset: Original Code vs Draft Wrapper")
    parser.add_argument("--num-scenarios", type=int, default=5)
    parser.add_argument("--model", type=str, default="qwen4-max")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking-budget", type=int, default=1024)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-turns", type=int, default=52)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ws_root / "outputs/eval_t6_first5_ablation",
    )
    parser.add_argument(
        "--prior-runs",
        type=Path,
        default=eeg_data_root / "outputs/deepseek_flash_t456/T6/20261030_084904_3bebc068/runs.jsonl",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_public = load_scenarios(
        bench_repo / "benchmark/scenarios/T6.jsonl",
        answer_key_path=None,
        runtime_manifest_path=bench_repo / "benchmark/runtime/T6.jsonl",
        data_root=eeg_data_root,
    )
    for sc in all_public:
        sc.gold_private = {}
    subset = all_public[: args.num_scenarios]
    scenarios_by_id = {sc.scenario_id: sc for sc in subset}

    gold_by_id: dict[str, dict[str, Any]] = {}
    for line in (bench_repo / "benchmark/answer_keys/T6.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            gold_by_id[obj["scenario_id"]] = obj["gold"]

    prior_ds = load_prior_baseline_scores(args.prior_runs, scenarios_by_id, gold_by_id)
    tool_registry = load_tool_registry(bench_repo / "configs/tools.yaml")
    enable_thinking = not args.disable_thinking

    print(
        f"[T6 Head-to-Head] Running {len(subset)} scenarios x 2 protocols (10 jobs total) "
        f"with {args.model} (thinking={enable_thinking}, temp={args.temperature}, max_turns={args.max_turns}, workers={args.workers})...",
        flush=True,
    )

    t0 = time.monotonic()
    vanilla_results: dict[str, dict[str, Any]] = {}
    wrapper_results: dict[str, dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for sc in subset:
            f_v = pool.submit(
                run_vanilla_original_one,
                sc,
                gold_by_id[sc.scenario_id],
                tool_registry,
                args.model,
                args.temperature,
                enable_thinking,
                args.thinking_budget,
                args.max_turns,
                args.output_dir,
            )
            futs[f_v] = ("vanilla_original", sc.scenario_id)

            f_w = pool.submit(
                run_draft_wrapper_one,
                sc,
                gold_by_id[sc.scenario_id],
                tool_registry,
                args.model,
                args.temperature,
                enable_thinking,
                args.thinking_budget,
                args.max_turns,
                args.output_dir,
            )
            futs[f_w] = ("draft_wrapper", sc.scenario_id)

        done = 0
        total = len(futs)
        for fut in concurrent.futures.as_completed(futs):
            proto, sid = futs[fut]
            done += 1
            rec = fut.result()
            if proto == "vanilla_original":
                vanilla_results[sid] = rec
            else:
                wrapper_results[sid] = rec

            m = rec["metrics"]
            u = rec["usage"]
            print(
                f"  [{done}/{total}] {proto:16s} | {sid} ({rec['duration_hours']}h) | "
                f"F1={m['macro_f1']:.4f} kappa={m['cohen_kappa']:.4f} | "
                f"turns={u['turns']} tool_err={rec['n_tool_errors']} fmt_fail={u.get('format_failure')} "
                f"tok={u.get('total_tokens', 0)}",
                flush=True,
            )

    rows = []
    for sc in subset:
        sid = sc.scenario_id
        v = vanilla_results[sid]
        w = wrapper_results[sid]
        ds = prior_ds.get(sid) or {}
        rows.append({
            "scenario_id": sid,
            "duration_hours": w["duration_hours"],
            "n_epochs_total": w["n_epochs_total"],
            "old_deepseek_flash_f1": ds.get("macro_f1"),
            "qwen4max_vanilla_f1": v["metrics"]["macro_f1"],
            "qwen4max_draft_wrapper_f1": w["metrics"]["macro_f1"],
            "f1_gain_over_same_model_vanilla": round(w["metrics"]["macro_f1"] - v["metrics"]["macro_f1"], 4),
            "old_deepseek_flash_kappa": ds.get("cohen_kappa"),
            "qwen4max_vanilla_kappa": v["metrics"]["cohen_kappa"],
            "qwen4max_draft_wrapper_kappa": w["metrics"]["cohen_kappa"],
            "vanilla_turns": v["usage"]["turns"],
            "wrapper_turns": w["usage"]["turns"],
            "vanilla_tool_errors": v["n_tool_errors"],
            "wrapper_tool_errors": w["n_tool_errors"],
            "vanilla_format_failure": v["usage"].get("format_failure", False),
            "wrapper_format_failure": w["usage"].get("format_failure", False),
            "vanilla_rle_coverage": v["metrics"]["rle_coverage"],
            "wrapper_rle_coverage": w["metrics"]["rle_coverage"],
            "vanilla_per_class_f1": v["metrics"]["per_class_f1"],
            "wrapper_per_class_f1": w["metrics"]["per_class_f1"],
        })

    ds_f1s = [r["old_deepseek_flash_f1"] for r in rows if r["old_deepseek_flash_f1"] is not None]
    v_f1s = [r["qwen4max_vanilla_f1"] for r in rows]
    w_f1s = [r["qwen4max_draft_wrapper_f1"] for r in rows]
    v_kappas = [r["qwen4max_vanilla_kappa"] for r in rows]
    w_kappas = [r["qwen4max_draft_wrapper_kappa"] for r in rows]

    summary = {
        "model": args.model,
        "enable_thinking": enable_thinking,
        "temperature": args.temperature,
        "num_scenarios": len(rows),
        "means": {
            "old_deepseek_flash_vanilla_f1": round(sum(ds_f1s) / len(ds_f1s), 4) if ds_f1s else None,
            "qwen4max_vanilla_original_f1": round(sum(v_f1s) / len(v_f1s), 4),
            "qwen4max_draft_wrapper_f1": round(sum(w_f1s) / len(w_f1s), 4),
            "f1_gain_wrapper_vs_same_model_vanilla": round(
                sum(w_f1s) / len(w_f1s) - sum(v_f1s) / len(v_f1s), 4
            ),
            "qwen4max_vanilla_original_kappa": round(sum(v_kappas) / len(v_kappas), 4),
            "qwen4max_draft_wrapper_kappa": round(sum(w_kappas) / len(w_kappas), 4),
            "kappa_gain_wrapper_vs_same_model_vanilla": round(
                sum(w_kappas) / len(w_kappas) - sum(v_kappas) / len(v_kappas), 4
            ),
        },
        "error_and_truncation_audit": {
            "vanilla_total_tool_errors": sum(r["vanilla_tool_errors"] for r in rows),
            "wrapper_total_tool_errors": sum(r["wrapper_tool_errors"] for r in rows),
            "vanilla_format_failures": sum(int(r["vanilla_format_failure"]) for r in rows),
            "wrapper_format_failures": sum(int(r["wrapper_format_failure"]) for r in rows),
        },
        "tokens": {
            "vanilla_total_tokens": sum(int(vanilla_results[sc.scenario_id]["usage"].get("total_tokens", 0)) for sc in subset),
            "wrapper_total_tokens": sum(int(wrapper_results[sc.scenario_id]["usage"].get("total_tokens", 0)) for sc in subset),
        },
        "wall_time_sec": round(time.monotonic() - t0, 2),
        "per_scenario": rows,
    }

    (args.output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== Head-to-Head T6 First-5 Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
