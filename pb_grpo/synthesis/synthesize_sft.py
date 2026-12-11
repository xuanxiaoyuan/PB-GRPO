"""Zero-Leakage Multi-Rollout SFT Trajectory Synthesis Pipeline (V2: <32k Sliding Fold + Diverse Waves + RMB Budget Guard).

Key guarantees:
1. Physical Gold Isolation: during `runner.run(...)`, `scenario.gold_private` is `{}`.
   `answer_keys/hmc_train.jsonl` is ONLY loaded inside the post-hoc screener after the
   trajectory has completely terminated.
2. `<32k` Context Window Guarantee via Sliding Observation Folding:
   - Retains Turn 1 coarse full-night baseline table + all assistant reasoning/`draft_commit`
     turns + all small inspection/correlation tool outputs + the latest full 30-s fine table
     + 5-epoch boundary tails of older committed fine tables.
   - Keeps every turn's prompt strictly `< 28k tokens` (fitting `Qwen3-4B/8B` native `32k`
     context window!) and cuts API cost by ~73%.
3. Breadth-First Patient Coverage & Diverse Clinical Exploration Strategies:
   - Schedules Wave 1 across ALL 130 distinct patients first (`r01`), then Wave 2 (`r02`)
     with a rotated clinical strategy (`S0..S3`), then Wave 3 (`r03`), maximizing both
     inter-patient physiological diversity and tool-calling trajectory diversity.
4. Hard Real-Time RMB Budget Circuit-Breaker (`BudgetGuard`):
   - Tracks real-time token usage across worker threads and halts new rollouts cleanly
     before exceeding `budget_cny`.
5. Step-Wise `<32k` SFT Dataset Export (`sft_stepwise_32k.jsonl` & `_think.jsonl`):
   - Exports exact per-turn `(folded_context_X_t, assistant_y_t)` training examples
     (including lossless conversion of cached pilot trajectories) alongside full-trajectory
     and Vanilla-ReAct ablation files.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import json
import logging
from pathlib import Path
import statistics
import threading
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
from pb_grpo.prompts.t6_incremental_sop import (
    STRATEGY_KEYS,
    build_incremental_sop_messages,
    build_observation_only_retry_hint,
)
from pb_grpo.reward.pb_grpo_audit import compute_pb_grpo_returns_and_audit
from pb_grpo.wrapper.incremental_draft import (
    IncrementalDraftRunner,
    build_sliding_folded_messages,
    extract_json_and_thought,
)

logger = logging.getLogger(__name__)
_IO_LOCK = threading.Lock()


class BudgetGuard:
    """Thread-safe real-time RMB budget circuit-breaker for Bailian API calls.

    Calibrated conservatively against observed Bailian `qwen4-max` billing (~¥1.84/1M
    blended tokens with prefix cache): defaults to conservative `¥2.35 / 1M prompt tokens`
    + `¥9.40 / 1M completion tokens` + `¥1.00` per in-flight reservation so actual platform
    charges remain safely inside `budget_cny`.
    """

    def __init__(
        self,
        budget_cny: float | None,
        ledger_path: Path,
        input_cny_per_m: float = 2.35,
        output_cny_per_m: float = 9.40,
        est_cny_per_inflight_rollout: float = 1.05,
    ):
        self.budget_cny = budget_cny
        self.ledger_path = ledger_path
        self.input_cny_per_m = input_cny_per_m
        self.output_cny_per_m = output_cny_per_m
        self.est_cny_per_inflight = est_cny_per_inflight_rollout
        self._lock = threading.Lock()
        self.spent_cny = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.new_rollouts_billed = 0
        self.inflight = 0
        self.budget_halted = False

    def try_reserve(self) -> bool:
        if self.budget_cny is None:
            return True
        with self._lock:
            projected = self.spent_cny + (self.inflight + 1) * self.est_cny_per_inflight
            if projected > self.budget_cny:
                self.budget_halted = True
                return False
            self.inflight += 1
            return True

    def release_cached(self) -> None:
        if self.budget_cny is None:
            return
        with self._lock:
            self.inflight = max(0, self.inflight - 1)

    def commit_usage(self, prompt_tok: int, comp_tok: int) -> float:
        cost = (
            prompt_tok * self.input_cny_per_m + comp_tok * self.output_cny_per_m
        ) / 1_000_000.0
        with self._lock:
            if self.budget_cny is not None:
                self.inflight = max(0, self.inflight - 1)
            self.spent_cny += cost
            self.prompt_tokens += prompt_tok
            self.completion_tokens += comp_tok
            self.new_rollouts_billed += 1
            snapshot = {
                "budget_limit_cny": self.budget_cny,
                "estimated_spent_this_session_cny": round(self.spent_cny, 4),
                "inflight_rollouts": self.inflight,
                "new_rollouts_billed": self.new_rollouts_billed,
                "session_prompt_tokens": self.prompt_tokens,
                "session_completion_tokens": self.completion_tokens,
                "input_cny_per_million_assumed": self.input_cny_per_m,
                "output_cny_per_million_assumed": self.output_cny_per_m,
                "budget_halted": self.budget_halted,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            return self.spent_cny


def load_isolated_public_scenarios(
    scenarios_path: Path,
    runtime_path: Path,
    data_root: Path,
) -> list[Scenario]:
    scenarios = load_scenarios(
        scenarios_path,
        answer_key_path=None,
        runtime_manifest_path=runtime_path,
        data_root=data_root,
    )
    for sc in scenarios:
        sc.gold_private = {}
    return scenarios


def load_private_answer_keys(answer_keys_path: Path) -> dict[str, dict[str, Any]]:
    gold_by_id: dict[str, dict[str, Any]] = {}
    for line in answer_keys_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        gold_by_id[str(row["scenario_id"])] = dict(row["gold"])
    return gold_by_id


def post_hoc_score_and_filter(
    public_scenario: Scenario,
    rollout_bundle: dict[str, Any],
    private_gold: dict[str, Any],
    min_macro_f1: float = 0.52,
    min_cohen_kappa: float = 0.40,
    max_premature_rate: float = 0.05,
    min_turns: int = 5,
    max_turns_filter: int = 28,
) -> dict[str, Any]:
    eval_result = rollout_bundle["eval_result"]
    if eval_result.invalid or eval_result.status != "completed":
        return {
            "accepted": False,
            "reject_reasons": [f"rollout_not_completed:{eval_result.error or eval_result.status}"],
            "metrics": {},
            "audit": {},
            "pb_grpo_returns": [],
        }

    eval_scenario = copy.deepcopy(public_scenario)
    eval_scenario.gold_private = copy.deepcopy(private_gold)

    f1_ev = HypnogramMacroF1Evaluator()
    kappa_ev = HypnogramCohenKappaEvaluator()
    trans_ev = HypnogramTransitionAccuracyEvaluator()
    arch_ev = HypnogramArchitectureErrorEvaluator()

    prediction = eval_result.prediction
    s_f1 = f1_ev.evaluate(eval_scenario, prediction)
    s_kappa = kappa_ev.evaluate(eval_scenario, prediction)
    s_trans = trans_ev.evaluate(eval_scenario, prediction)
    s_arch = arch_ev.evaluate(eval_scenario, prediction)

    gold_labels = list(private_gold.get("epoch_labels_aasm") or [])
    r_final, returns, audit = compute_pb_grpo_returns_and_audit(
        turns=rollout_bundle["audit_turns"],
        gold_labels=gold_labels,
    )

    macro_f1 = float(s_f1.value)
    cohen_kappa = float(s_kappa.value)
    premature_rate = float(audit["premature_commit_rate"])
    committed_cov = float(audit["final_committed_coverage"])
    n_tool_errors = int(audit["n_tool_errors"])
    n_turns = int(audit["n_turns"])

    reject_reasons: list[str] = []
    if macro_f1 < min_macro_f1:
        reject_reasons.append(f"macro_f1={macro_f1:.4f}<{min_macro_f1}")
    if cohen_kappa < min_cohen_kappa:
        reject_reasons.append(f"cohen_kappa={cohen_kappa:.4f}<{min_cohen_kappa}")
    if premature_rate >= max_premature_rate:
        reject_reasons.append(f"premature_commit_rate={premature_rate:.4f}>={max_premature_rate}")
    if committed_cov < 0.9999:
        reject_reasons.append(f"committed_coverage={committed_cov:.4f}<1.0")
    if n_tool_errors > 0:
        reject_reasons.append(f"n_tool_errors={n_tool_errors}>0")
    if not (min_turns <= n_turns <= max_turns_filter):
        reject_reasons.append(f"n_turns={n_turns}_outside_[{min_turns},{max_turns_filter}]")

    metrics = {
        "macro_f1": round(macro_f1, 4),
        "cohen_kappa": round(cohen_kappa, 4),
        "epoch_accuracy": round(float(s_f1.details.get("epoch_accuracy", 0.0)), 4),
        "transition_accuracy": round(float(s_trans.value), 4),
        "architecture_mae": round(float(-s_arch.value), 4),
        "per_class_f1": {
            cls: info["f1"]
            for cls, info in (s_f1.details.get("per_class") or {}).items()
        },
        "r_final": round(float(r_final), 4),
    }

    return {
        "accepted": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "metrics": metrics,
        "audit": audit,
        "pb_grpo_returns": returns,
    }


def convert_to_vanilla_react_trace(
    sft_trace: list[dict[str, Any]],
    final_prediction: dict[str, Any],
) -> list[dict[str, Any]]:
    from eeg_agent_bench.tasks.t6_sleep.prompt import T6_SLEEP_SYSTEM_TEMPLATE

    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(sft_trace):
        role = msg["role"]
        content = str(msg.get("content") or "")
        if idx == 0 and role == "system":
            tool_idx = content.find("## Available Analysis Tools")
            if tool_idx < 0:
                tool_idx = content.find("## Tools")
            tool_overview = (
                content[tool_idx:].split("## Required Per-Turn Output Format")[0].strip()
                if tool_idx >= 0
                else ""
            )
            vanilla_sys = T6_SLEEP_SYSTEM_TEMPLATE.format(tool_overview=tool_overview)
            out.append({"role": "system", "content": vanilla_sys, "loss_mask": 0})
            continue

        if role == "user":
            if msg.get("raw_vanilla_content"):
                out.append({"role": "user", "content": str(msg["raw_vanilla_content"]), "loss_mask": 0})
                continue
            lines = [
                ln for ln in content.splitlines()
                if not ln.startswith("[Draft Progress]:") and not ln.startswith("[Draft Commit Warnings]:")
            ]
            out.append({"role": "user", "content": "\n".join(lines).strip(), "loss_mask": 0})
            continue

        if role == "assistant":
            parsed, thought = extract_json_and_thought(content)
            if isinstance(parsed, dict):
                act = parsed.get("action")
                if act == "final_answer":
                    new_obj = {
                        "action": "final_answer",
                        "hypnogram_rle": final_prediction.get("hypnogram_rle", []),
                        "architecture": final_prediction.get("architecture", {}),
                    }
                else:
                    new_obj = {
                        "action": "tool_call",
                        "tool_name": parsed.get("tool_name"),
                        "arguments": parsed.get("arguments", {}),
                    }
                prefix = (thought.strip() + "\n\n") if thought.strip() else ""
                new_content = prefix + "```json\n" + json.dumps(new_obj, ensure_ascii=False, indent=2) + "\n```"
                out.append({"role": "assistant", "content": new_content, "loss_mask": 1})
            else:
                out.append({"role": "assistant", "content": content, "loss_mask": 1})
    return out


def export_sft_datasets(
    output_dir: Path,
    keep_recent_fine: int = 1,
    fold_tail_epochs: int = 0,
) -> dict[str, Any]:
    """Export accepted trajectories into `<32k` Step-Wise SFT files + full trajectory files."""
    traj_dir = output_dir / "trajectories"
    if not traj_dir.exists():
        return {"accepted_trajectories": 0, "stepwise_32k_turns": 0}

    stepwise_clean_path = output_dir / "sft_stepwise_32k.jsonl"
    stepwise_think_path = output_dir / "sft_stepwise_32k_think.jsonl"
    wrapper_clean_path = output_dir / "sft_incremental_wrapper.jsonl"
    wrapper_think_path = output_dir / "sft_incremental_wrapper_think.jsonl"
    vanilla_path = output_dir / "sft_vanilla_react.jsonl"

    n_accepted = 0
    n_stepwise = 0
    max_step_chars = 0

    with (
        stepwise_clean_path.open("w", encoding="utf-8") as f_sc,
        stepwise_think_path.open("w", encoding="utf-8") as f_st,
        wrapper_clean_path.open("w", encoding="utf-8") as f_wc,
        wrapper_think_path.open("w", encoding="utf-8") as f_wt,
        vanilla_path.open("w", encoding="utf-8") as f_va,
    ):
        for p in sorted(traj_dir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if not rec.get("accepted"):
                continue
            n_accepted += 1
            rollout_id = rec["rollout_id"]
            scenario_id = rec["scenario_id"]
            strategy_id = rec.get("strategy_id", "S0_standard_55ep")
            metrics = rec["metrics"]
            sft_trace = rec["sft_trace"]
            prediction = rec["prediction"]
            returns = rec.get("pb_grpo_returns") or []

            # 1) Build <32k Step-Wise SFT samples by replaying exact sliding fold at each assistant turn!
            raw_prefix: list[dict[str, Any]] = []
            turn_counter = 0
            for m in sft_trace:
                if m["role"] != "assistant":
                    raw_prefix.append({"role": m["role"], "content": m["content"]})
                    continue

                turn_counter += 1
                folded_prompt = build_sliding_folded_messages(
                    raw_prefix,
                    keep_recent_fine=keep_recent_fine,
                    tail_epochs=fold_tail_epochs,
                )
                prompt_with_mask = [{**pm, "loss_mask": 0} for pm in folded_prompt]

                clean_target = {"role": "assistant", "content": m["content"], "loss_mask": 1}
                if m.get("reasoning_content"):
                    think_text = f"<think>\n{str(m['reasoning_content']).strip()}\n</think>\n\n{m['content']}"
                else:
                    think_text = m["content"]
                think_target = {"role": "assistant", "content": think_text, "loss_mask": 1}

                step_messages_clean = prompt_with_mask + [clean_target]
                step_messages_think = prompt_with_mask + [think_target]
                step_chars = sum(len(x["content"]) for x in step_messages_think)
                max_step_chars = max(max_step_chars, step_chars)

                turn_ret = returns[turn_counter - 1] if turn_counter - 1 < len(returns) else 0.0
                step_meta = {
                    "sample_id": f"{rollout_id}__t{turn_counter:02d}",
                    "rollout_id": rollout_id,
                    "scenario_id": scenario_id,
                    "strategy_id": strategy_id,
                    "turn": turn_counter,
                    "trajectory_macro_f1": metrics["macro_f1"],
                    "trajectory_epoch_accuracy": metrics.get("epoch_accuracy", 0.0),
                    "trajectory_cohen_kappa": metrics["cohen_kappa"],
                    "pb_grpo_turn_return": turn_ret,
                }
                f_sc.write(json.dumps({**step_meta, "messages": step_messages_clean}, ensure_ascii=False) + "\n")
                f_st.write(json.dumps({**step_meta, "messages": step_messages_think}, ensure_ascii=False) + "\n")
                n_stepwise += 1

                raw_prefix.append({"role": "assistant", "content": m["content"]})

            # 2) Also write full trajectory exports
            clean_msgs = []
            think_msgs = []
            for m in sft_trace:
                base_m = {
                    "role": m["role"],
                    "content": m["content"],
                    "loss_mask": m.get("loss_mask", 1 if m["role"] == "assistant" else 0),
                }
                clean_msgs.append(base_m)
                if m["role"] == "assistant" and m.get("reasoning_content"):
                    tc = f"<think>\n{str(m['reasoning_content']).strip()}\n</think>\n\n{m['content']}"
                    think_msgs.append({**base_m, "content": tc})
                else:
                    think_msgs.append(base_m)

            meta = {
                "rollout_id": rollout_id,
                "scenario_id": scenario_id,
                "strategy_id": strategy_id,
                "macro_f1": metrics["macro_f1"],
                "epoch_accuracy": metrics.get("epoch_accuracy", 0.0),
                "cohen_kappa": metrics["cohen_kappa"],
                "r_final": metrics["r_final"],
                "n_turns": rec["audit"]["n_turns"],
            }
            f_wc.write(json.dumps({**meta, "messages": clean_msgs}, ensure_ascii=False) + "\n")
            f_wt.write(json.dumps({**meta, "messages": think_msgs}, ensure_ascii=False) + "\n")
            vanilla_msgs = convert_to_vanilla_react_trace(sft_trace, prediction)
            f_va.write(json.dumps({**meta, "messages": vanilla_msgs}, ensure_ascii=False) + "\n")

    return {
        "accepted_trajectories": n_accepted,
        "sft_stepwise_32k_samples": n_stepwise,
        "max_stepwise_chars": max_step_chars,
        "approx_max_stepwise_tokens": int(max_step_chars / 2.85) if max_step_chars else 0,
    }


def _execute_single_rollout(
    scenario: Scenario,
    rollout_tag: str,
    strategy_id: str,
    agent: BailianQwenAgent,
    runner: IncrementalDraftRunner,
    tool_specs: list[dict[str, Any]],
    private_gold: dict[str, Any],
    output_dir: Path,
    budget_guard: BudgetGuard,
    min_macro_f1: float,
    min_cohen_kappa: float,
    max_premature_rate: float,
    min_turns: int,
    max_turns_filter: int,
    extra_hint: str | None = None,
) -> dict[str, Any] | None:
    """Run 1 zero-leakage trajectory (or load from disk cache) and score post-hoc."""
    rollout_id = f"{scenario.scenario_id}__{rollout_tag}"
    traj_path = output_dir / "trajectories" / f"{rollout_id}.json"

    if traj_path.exists():
        cached = json.loads(traj_path.read_text(encoding="utf-8"))
        if cached.get("status") == "completed":
            cached["_from_cache"] = True
            return cached

    if not budget_guard.try_reserve():
        return None

    try:
        assert not scenario.gold_private, "FATAL: gold_private must be empty during rollout!"
        initial_messages = build_incremental_sop_messages(
            scenario=scenario,
            tool_specs=tool_specs,
            extra_observation_hint=extra_hint,
            strategy_id=strategy_id,
        )
        bundle = runner.run(
            scenario=scenario,
            agent=agent,
            initial_messages=initial_messages,
            evaluators=None,
        )
    except Exception:
        budget_guard.release_cached()
        raise

    eval_res = bundle["eval_result"]
    p_tok = int(eval_res.usage.get("prompt_tokens") or 0)
    c_tok = int(eval_res.usage.get("completion_tokens") or 0)
    cum_cny = budget_guard.commit_usage(p_tok, c_tok)

    post = post_hoc_score_and_filter(
        public_scenario=scenario,
        rollout_bundle=bundle,
        private_gold=private_gold,
        min_macro_f1=min_macro_f1,
        min_cohen_kappa=min_cohen_kappa,
        max_premature_rate=max_premature_rate,
        min_turns=min_turns,
        max_turns_filter=max_turns_filter,
    )

    compact_audit_turns = [
        {k: v for k, v in t.items() if k != "observation_content"}
        for t in bundle["audit_turns"]
    ]

    record = {
        "rollout_id": rollout_id,
        "scenario_id": scenario.scenario_id,
        "rollout_tag": rollout_tag,
        "strategy_id": strategy_id,
        "is_retry": extra_hint is not None,
        "status": eval_res.status,
        "error": eval_res.error,
        "accepted": post["accepted"],
        "reject_reasons": post["reject_reasons"],
        "metrics": post["metrics"],
        "usage": eval_res.usage,
        "audit": post["audit"],
        "pb_grpo_returns": post["pb_grpo_returns"],
        "prediction": eval_res.prediction,
        "audit_turns": compact_audit_turns,
        "sft_trace": bundle["sft_trace"],
        "_from_cache": False,
        "_session_cum_cny": round(cum_cny, 2),
        "_raw_audit_turns_for_retry": bundle["audit_turns"],
    }

    save_payload = {
        k: v for k, v in record.items()
        if not k.startswith("_")
    }
    summary_row = {
        "rollout_id": rollout_id,
        "scenario_id": scenario.scenario_id,
        "rollout_tag": rollout_tag,
        "strategy_id": strategy_id,
        "is_retry": record["is_retry"],
        "status": record["status"],
        "accepted": record["accepted"],
        "reject_reasons": record["reject_reasons"],
        "metrics": record["metrics"],
        "usage": record["usage"],
        "premature_commit_rate": post["audit"].get("premature_commit_rate"),
        "draft_churn_rate": post["audit"].get("draft_churn_rate"),
        "n_tool_errors": post["audit"].get("n_tool_errors"),
    }

    with _IO_LOCK:
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        traj_path.write_text(
            json.dumps(save_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (output_dir / "all_rollouts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary_row, ensure_ascii=False) + "\n")

    return record


def build_dataset_audit_summary(
    output_dir: Path,
    agent_config: BailianQwenConfig,
    budget_guard: BudgetGuard,
    wall_time_sec: float,
    export_info: dict[str, Any],
) -> dict[str, Any]:
    """Compute comprehensive accuracy, F1, kappa, diversity, and token length stats across ALL trajectories on disk."""
    traj_dir = output_dir / "trajectories"
    all_recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(traj_dir.glob("*.json"))
    ] if traj_dir.exists() else []

    completed = [r for r in all_recs if r.get("status") == "completed" and r.get("metrics")]
    accepted = [r for r in completed if r.get("accepted")]

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": round(sum(vals) / len(vals), 4),
            "median": round(float(statistics.median(vals)), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    acc_f1 = [float(r["metrics"]["macro_f1"]) for r in accepted]
    acc_ep_acc = [float(r["metrics"].get("epoch_accuracy", 0.0)) for r in accepted]
    acc_kappa = [float(r["metrics"]["cohen_kappa"]) for r in accepted]
    acc_trans = [float(r["metrics"].get("transition_accuracy", 0.0)) for r in accepted]
    acc_mae = [float(r["metrics"].get("architecture_mae", 0.0)) for r in accepted]

    all_f1 = [float(r["metrics"]["macro_f1"]) for r in completed]
    all_ep_acc = [float(r["metrics"].get("epoch_accuracy", 0.0)) for r in completed]

    per_class_means: dict[str, float] = {}
    for cls in ("W", "N1", "N2", "N3", "REM"):
        c_vals = [float((r["metrics"].get("per_class_f1") or {}).get(cls, 0.0)) for r in accepted]
        per_class_means[cls] = round(sum(c_vals) / max(len(c_vals), 1), 4)

    distinct_patients_all = len({r["scenario_id"] for r in completed})
    distinct_patients_accepted = len({r["scenario_id"] for r in accepted})
    strategy_counts = dict(collections.Counter(r.get("strategy_id", "S0_standard_55ep") for r in accepted))

    tool_counts: collections.Counter[str] = collections.Counter()
    folded_max_seq_toks: list[int] = []
    for r in accepted:
        for t in r.get("audit_turns") or []:
            if t.get("action_type") == "tool_call" and t.get("tool_name"):
                tool_counts[str(t["tool_name"])] += 1
        u = r.get("usage") or {}
        if u.get("sliding_fold_enabled") and u.get("max_turn_seq_tokens"):
            folded_max_seq_toks.append(int(u["max_turn_seq_tokens"]))

    return {
        "model": agent_config.model,
        "enable_thinking": agent_config.enable_thinking,
        "temperature": agent_config.temperature,
        "sliding_observation_folding": True,
        "total_trajectories_on_disk": len(completed),
        "accepted_trajectories_total": len(accepted),
        "overall_acceptance_rate": round(len(accepted) / max(len(completed), 1), 4),
        "distinct_patients_evaluated": distinct_patients_all,
        "distinct_patients_in_accepted_sft": distinct_patients_accepted,
        "accepted_epoch_accuracy_stats": _stats(acc_ep_acc),
        "accepted_macro_f1_stats": _stats(acc_f1),
        "accepted_cohen_kappa_stats": _stats(acc_kappa),
        "accepted_transition_accuracy_stats": _stats(acc_trans),
        "accepted_architecture_mae_stats": _stats(acc_mae),
        "accepted_per_class_f1_mean": per_class_means,
        "all_completed_epoch_accuracy_mean": round(sum(all_ep_acc) / max(len(all_ep_acc), 1), 4),
        "all_completed_macro_f1_mean": round(sum(all_f1) / max(len(all_f1), 1), 4),
        "diversity_audit": {
            "accepted_by_strategy": strategy_counts,
            "tool_call_distribution_in_accepted": dict(tool_counts),
        },
        "context_length_32k_audit": {
            "folded_rollouts_measured": len(folded_max_seq_toks),
            "max_single_turn_seq_tokens_observed": max(folded_max_seq_toks) if folded_max_seq_toks else None,
            "mean_peak_turn_seq_tokens_observed": (
                int(sum(folded_max_seq_toks) / len(folded_max_seq_toks)) if folded_max_seq_toks else None
            ),
            "fits_qwen3_32k_native_window": (
                all(x <= 32768 for x in folded_max_seq_toks) if folded_max_seq_toks else True
            ),
        },
        "session_budget_audit": {
            "budget_limit_cny": budget_guard.budget_cny,
            "estimated_spent_this_session_cny": round(budget_guard.spent_cny, 2),
            "new_rollouts_billed_this_session": budget_guard.new_rollouts_billed,
            "session_prompt_tokens": budget_guard.prompt_tokens,
            "session_completion_tokens": budget_guard.completion_tokens,
            "budget_halted": budget_guard.budget_halted,
        },
        "wall_time_sec": round(wall_time_sec, 2),
        "exported_datasets": export_info,
    }


def synthesize_trajectories(
    scenarios_path: Path,
    runtime_path: Path,
    answer_keys_path: Path,
    data_root: Path,
    output_dir: Path,
    agent_config: BailianQwenConfig,
    rollouts_per_record: int = 2,
    max_records: int | None = None,
    start_record_idx: int = 0,
    target_accepted: int | None = None,
    budget_cny: float | None = 175.0,
    workers: int = 6,
    min_macro_f1: float = 0.52,
    min_cohen_kappa: float = 0.40,
    max_premature_rate: float = 0.05,
    min_turns: int = 5,
    max_turns: int = 28,
    enable_sliding_fold: bool = True,
    keep_recent_fine: int = 1,
    fold_tail_epochs: int = 0,
    enable_observation_retry: bool = False,
) -> dict[str, Any]:
    """Run breadth-first, multi-strategy rejection sampling across HMC-Train within `budget_cny`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    public_scenarios = load_isolated_public_scenarios(scenarios_path, runtime_path, data_root)
    if start_record_idx > 0:
        public_scenarios = public_scenarios[start_record_idx:]
    if max_records is not None:
        public_scenarios = public_scenarios[:max_records]
    private_gold_map = load_private_answer_keys(answer_keys_path)

    tool_registry = load_tool_registry(pb_grpo.BENCHMARK_REPO / "configs" / "tools.yaml")
    runner = IncrementalDraftRunner(
        tool_registry=tool_registry,
        max_turns=max_turns,
        max_tool_calls=max_turns - 2,
        max_protocol_retries=2,
        require_full_coverage_before_finish=True,
        enable_sliding_fold=enable_sliding_fold,
        keep_recent_fine=keep_recent_fine,
        fold_tail_epochs=fold_tail_epochs,
    )
    agent = BailianQwenAgent(agent_config)
    budget_guard = BudgetGuard(
        budget_cny=budget_cny,
        ledger_path=output_dir / "budget_ledger.json",
    )

    # Breadth-first schedule: Wave 1 covers ALL patients (r01), Wave 2 covers ALL patients (r02), ...
    # Each (patient_idx, wave_idx) gets a rotated diverse clinical strategy S0..S3!
    ordered_jobs: list[tuple[Scenario, int, str]] = []
    for wave_idx in range(1, rollouts_per_record + 1):
        for p_idx, sc in enumerate(public_scenarios):
            strat = STRATEGY_KEYS[(p_idx + wave_idx - 1) % len(STRATEGY_KEYS)]
            ordered_jobs.append((sc, wave_idx, strat))

    print(
        f"[Synthesis V2] Patients={len(public_scenarios)}, Waves={rollouts_per_record} ({len(ordered_jobs)} jobs), "
        f"model={agent_config.model} (thinking={agent_config.enable_thinking}, budget={agent_config.thinking_budget}, "
        f"fold={enable_sliding_fold}, budget_cny={budget_cny}), workers={workers}",
        flush=True,
    )

    t_global = time.monotonic()
    by_scenario: dict[str, list[dict[str, Any]]] = {sc.scenario_id: [] for sc in public_scenarios}
    accepted_so_far = 0

    def run_job(job: tuple[Scenario, int, str]) -> dict[str, Any] | None:
        sc, w_idx, strat = job
        if budget_guard.budget_halted:
            return None
        tool_specs = tool_registry.list_for_scenario(sc)
        return _execute_single_rollout(
            scenario=sc,
            rollout_tag=f"r{w_idx:02d}",
            strategy_id=strat,
            agent=agent,
            runner=runner,
            tool_specs=tool_specs,
            private_gold=private_gold_map[sc.scenario_id],
            output_dir=output_dir,
            budget_guard=budget_guard,
            min_macro_f1=min_macro_f1,
            min_cohen_kappa=min_cohen_kappa,
            max_premature_rate=max_premature_rate,
            min_turns=min_turns,
            max_turns_filter=max_turns,
        )

    # Submit jobs in bounded wave batches so breadth-first patient order is respected!
    batch_size = max(workers * 3, 12)
    done_jobs = 0
    total_jobs = len(ordered_jobs)

    for b_start in range(0, total_jobs, batch_size):
        if budget_guard.budget_halted:
            break
        if target_accepted is not None and accepted_so_far >= target_accepted:
            break

        batch = ordered_jobs[b_start : b_start + batch_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_job, jb): jb for jb in batch}
            for fut in concurrent.futures.as_completed(futs):
                sc, w_idx, strat = futs[fut]
                done_jobs += 1
                rec = fut.result()
                if rec is None:
                    continue
                by_scenario[sc.scenario_id].append(rec)
                if rec.get("accepted"):
                    accepted_so_far += 1

                m = rec.get("metrics") or {}
                u = rec.get("usage") or {}
                tag_src = "CACHE" if rec.get("_from_cache") else f"¥{budget_guard.spent_cny:.2f}"
                print(
                    f"  [{done_jobs}/{total_jobs}] {rec['rollout_id']} ({strat[:12]}) | "
                    f"acc={rec['accepted']} | EpAcc={m.get('epoch_accuracy', 0):.4f} "
                    f"F1={m.get('macro_f1', 0):.4f} k={m.get('cohen_kappa', 0):.4f} | "
                    f"turns={u.get('turns', 0)} peakTok={u.get('max_turn_seq_tokens', 'N/A')} "
                    f"totTok={u.get('total_tokens', 0)} [{tag_src}]",
                    flush=True,
                )

        if budget_guard.budget_halted:
            print(
                f"[BudgetGuard] Reached conservative session budget cap (¥{budget_guard.spent_cny:.2f} / ¥{budget_cny}); "
                "halting further API calls safely and exporting datasets.",
                flush=True,
            )
            break

    export_info = export_sft_datasets(
        output_dir=output_dir,
        keep_recent_fine=keep_recent_fine,
        fold_tail_epochs=fold_tail_epochs,
    )
    summary = build_dataset_audit_summary(
        output_dir=output_dir,
        agent_config=agent_config,
        budget_guard=budget_guard,
        wall_time_sec=time.monotonic() - t_global,
        export_info=export_info,
    )
    (output_dir / "synthesis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
