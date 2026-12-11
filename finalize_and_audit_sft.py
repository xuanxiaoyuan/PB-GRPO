"""Clean incomplete stubs, recompute exact epoch accuracy & audit stats, and export <32k SFT datasets."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import statistics
from typing import Any

import pb_grpo  # noqa: F401
from eeg_agent_bench.evaluators.hypnogram_parser import expand_rle_to_epochs
from pb_grpo.synthesis.synthesize_sft import export_sft_datasets, load_private_answer_keys
from pb_grpo.wrapper.incremental_draft import build_sliding_folded_messages


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(sum(vals) / len(vals), 4),
        "median": round(float(statistics.median(vals)), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def main() -> int:
    ws_root = Path(__file__).resolve().parent
    out_dir = ws_root / "outputs" / "sft_hmc_qwen4max"
    traj_dir = out_dir / "trajectories"
    gold_map = load_private_answer_keys(ws_root / "data/hmc/answer_keys/hmc_train.jsonl")

    removed_stubs = 0
    completed_recs: list[dict[str, Any]] = []

    for p in sorted(traj_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") != "completed" or not rec.get("metrics"):
            p.unlink()
            removed_stubs += 1
            continue

        # Ensure exact epoch_accuracy is always populated and verified against gold_map
        sid = rec["scenario_id"]
        gold_labels = gold_map[sid]["epoch_labels_aasm"]
        pred_labels = expand_rle_to_epochs(
            rec["prediction"].get("hypnogram_rle", []),
            len(gold_labels),
        ).epoch_labels
        exact_acc = round(
            sum(1 for a, b in zip(pred_labels, gold_labels) if a == b) / max(len(gold_labels), 1),
            4,
        )
        if rec["metrics"].get("epoch_accuracy") != exact_acc:
            rec["metrics"]["epoch_accuracy"] = exact_acc
            p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

        completed_recs.append(rec)

    # Deduplicate and clean all_rollouts.jsonl
    clean_summary_rows = []
    for rec in completed_recs:
        clean_summary_rows.append({
            "rollout_id": rec["rollout_id"],
            "scenario_id": rec["scenario_id"],
            "rollout_tag": rec["rollout_tag"],
            "strategy_id": rec.get("strategy_id", "S0_standard_55ep"),
            "status": rec["status"],
            "accepted": rec["accepted"],
            "reject_reasons": rec["reject_reasons"],
            "metrics": rec["metrics"],
            "usage": rec["usage"],
            "premature_commit_rate": rec["audit"].get("premature_commit_rate", 0.0),
            "draft_churn_rate": rec["audit"].get("draft_churn_rate", 0.0),
            "n_tool_errors": rec["audit"].get("n_tool_errors", 0),
        })
    (out_dir / "all_rollouts.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in clean_summary_rows) + "\n",
        encoding="utf-8",
    )

    # Re-export strict Gold SFT datasets (<32k guaranteed)
    export_info = export_sft_datasets(out_dir, keep_recent_fine=1, fold_tail_epochs=0)

    # Also build Extended High-Accuracy Tier:
    # (Strict accepted) OR (epoch_accuracy >= 0.65 AND cohen_kappa >= 0.45 AND macro_f1 >= 0.47 AND 0 tool errors AND <5% premature AND 100% cov)
    extended_recs = []
    for rec in completed_recs:
        m = rec["metrics"]
        aud = rec["audit"]
        is_ext = (
            rec["accepted"]
            or (
                m["epoch_accuracy"] >= 0.65
                and m["cohen_kappa"] >= 0.45
                and m["macro_f1"] >= 0.47
                and aud["n_tool_errors"] == 0
                and aud["premature_commit_rate"] < 0.05
                and aud["final_committed_coverage"] >= 0.9999
            )
        )
        if is_ext:
            extended_recs.append(rec)

    ext_path = out_dir / "sft_stepwise_32k_extended.jsonl"
    ext_think_path = out_dir / "sft_stepwise_32k_extended_think.jsonl"
    n_ext_steps = 0
    with ext_path.open("w", encoding="utf-8") as fe, ext_think_path.open("w", encoding="utf-8") as fet:
        for rec in extended_recs:
            raw_prefix: list[dict[str, Any]] = []
            t_cnt = 0
            returns = rec.get("pb_grpo_returns") or []
            for m in rec["sft_trace"]:
                if m["role"] != "assistant":
                    raw_prefix.append({"role": m["role"], "content": m["content"]})
                    continue
                t_cnt += 1
                folded_prompt = build_sliding_folded_messages(raw_prefix, keep_recent_fine=1, tail_epochs=0)
                p_masked = [{**pm, "loss_mask": 0} for pm in folded_prompt]
                c_tgt = {"role": "assistant", "content": m["content"], "loss_mask": 1}
                th_txt = (
                    f"<think>\n{str(m['reasoning_content']).strip()}\n</think>\n\n{m['content']}"
                    if m.get("reasoning_content")
                    else m["content"]
                )
                th_tgt = {"role": "assistant", "content": th_txt, "loss_mask": 1}
                meta = {
                    "sample_id": f"{rec['rollout_id']}__t{t_cnt:02d}",
                    "rollout_id": rec["rollout_id"],
                    "scenario_id": rec["scenario_id"],
                    "strategy_id": rec.get("strategy_id", "S0_standard_55ep"),
                    "turn": t_cnt,
                    "strict_tier": bool(rec["accepted"]),
                    "trajectory_macro_f1": rec["metrics"]["macro_f1"],
                    "trajectory_epoch_accuracy": rec["metrics"]["epoch_accuracy"],
                    "trajectory_cohen_kappa": rec["metrics"]["cohen_kappa"],
                    "pb_grpo_turn_return": returns[t_cnt - 1] if t_cnt - 1 < len(returns) else 0.0,
                }
                fe.write(json.dumps({**meta, "messages": p_masked + [c_tgt]}, ensure_ascii=False) + "\n")
                fet.write(json.dumps({**meta, "messages": p_masked + [th_tgt]}, ensure_ascii=False) + "\n")
                n_ext_steps += 1
                raw_prefix.append({"role": "assistant", "content": m["content"]})

    strict_recs = [r for r in completed_recs if r["accepted"]]

    # Pooled epoch-level accuracy across all scored 30s epochs in strict_recs
    total_epochs_strict = 0
    correct_epochs_strict = 0
    stage_gold_cnt: collections.Counter[str] = collections.Counter()
    stage_pred_cnt: collections.Counter[str] = collections.Counter()
    for rec in strict_recs:
        g = gold_map[rec["scenario_id"]]["epoch_labels_aasm"]
        pr = expand_rle_to_epochs(rec["prediction"]["hypnogram_rle"], len(g)).epoch_labels
        total_epochs_strict += len(g)
        correct_epochs_strict += sum(1 for a, b in zip(pr, g) if a == b)
        stage_gold_cnt.update(g)
        stage_pred_cnt.update(pr)

    # Verify character/token distribution on exported sft_stepwise_32k_think.jsonl
    step_char_lens = []
    est_bpe_lens = []
    for line in (out_dir / "sft_stepwise_32k_think.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        c_sum = 0
        tok_est = 0.0
        for msg in obj["messages"]:
            txt = msg["content"]
            c_sum += len(txt)
            # CSV tables tokenize ~1.55 chars/tok; prose/JSON tokenizes ~3.35 chars/tok
            if txt.startswith("[Tool Result: compute_windowed_features"):
                tok_est += len(txt) / 1.55
            else:
                tok_est += len(txt) / 3.35
        step_char_lens.append(c_sum)
        est_bpe_lens.append(int(tok_est))

    tools_used: collections.Counter[str] = collections.Counter()
    chs_used: collections.Counter[str] = collections.Counter()
    for rec in strict_recs:
        for t in rec["audit_turns"]:
            if t.get("action_type") == "tool_call" and t.get("tool_name"):
                tools_used[t["tool_name"]] += 1
                for ch in (t.get("arguments") or {}).get("channels") or []:
                    chs_used[ch] += 1

    report = {
        "removed_balance_exhausted_stubs": removed_stubs,
        "completed_whole_night_trajectories": len(completed_recs),
        "distinct_patients_evaluated": len({r["scenario_id"] for r in completed_recs}),
        "strict_gold_sft_tier": {
            "whole_night_trajectories": len(strict_recs),
            "distinct_patients": len({r["scenario_id"] for r in strict_recs}),
            "stepwise_32k_training_turns": export_info["sft_stepwise_32k_samples"],
            "total_30s_epochs_covered": total_epochs_strict,
            "pooled_corpus_epoch_accuracy": round(correct_epochs_strict / max(total_epochs_strict, 1), 4),
            "per_trajectory_epoch_accuracy": _stats([r["metrics"]["epoch_accuracy"] for r in strict_recs]),
            "per_trajectory_macro_f1": _stats([r["metrics"]["macro_f1"] for r in strict_recs]),
            "per_trajectory_cohen_kappa": _stats([r["metrics"]["cohen_kappa"] for r in strict_recs]),
            "per_trajectory_transition_accuracy": _stats([r["metrics"]["transition_accuracy"] for r in strict_recs]),
            "per_trajectory_architecture_mae": _stats([r["metrics"]["architecture_mae"] for r in strict_recs]),
            "per_class_f1_mean": {
                cls: round(
                    sum(r["metrics"]["per_class_f1"].get(cls, 0.0) for r in strict_recs) / max(len(strict_recs), 1),
                    4,
                )
                for cls in ("W", "N1", "N2", "N3", "REM")
            },
            "stage_distribution_pred_vs_gold": {
                cls: {
                    "pred_pct": round(stage_pred_cnt[cls] / max(total_epochs_strict, 1), 4),
                    "gold_pct": round(stage_gold_cnt[cls] / max(total_epochs_strict, 1), 4),
                }
                for cls in ("W", "N1", "N2", "N3", "REM")
            },
            "anti_hacking_audit": {
                "max_premature_commit_rate": round(max(r["audit"]["premature_commit_rate"] for r in strict_recs), 5),
                "mean_premature_commit_rate": round(
                    sum(r["audit"]["premature_commit_rate"] for r in strict_recs) / max(len(strict_recs), 1), 5
                ),
                "mean_draft_churn_rate": round(
                    sum(r["audit"]["draft_churn_rate"] for r in strict_recs) / max(len(strict_recs), 1), 5
                ),
                "total_tool_errors": sum(r["audit"]["n_tool_errors"] for r in strict_recs),
                "min_committed_coverage": min(r["audit"]["final_committed_coverage"] for r in strict_recs),
            },
        },
        "extended_high_accuracy_tier": {
            "whole_night_trajectories": len(extended_recs),
            "distinct_patients": len({r["scenario_id"] for r in extended_recs}),
            "stepwise_32k_training_turns": n_ext_steps,
            "mean_epoch_accuracy": round(
                sum(r["metrics"]["epoch_accuracy"] for r in extended_recs) / max(len(extended_recs), 1), 4
            ),
            "mean_macro_f1": round(
                sum(r["metrics"]["macro_f1"] for r in extended_recs) / max(len(extended_recs), 1), 4
            ),
            "mean_cohen_kappa": round(
                sum(r["metrics"]["cohen_kappa"] for r in extended_recs) / max(len(extended_recs), 1), 4
            ),
        },
        "diversity_and_32k_window_audit": {
            "strategies": dict(collections.Counter(r.get("strategy_id", "S0_standard_55ep") for r in strict_recs)),
            "tools_called": dict(tools_used),
            "channels_analyzed": dict(chs_used),
            "stepwise_max_chars": max(step_char_lens) if step_char_lens else 0,
            "stepwise_mean_est_tokens": int(sum(est_bpe_lens) / max(len(est_bpe_lens), 1)),
            "stepwise_max_est_tokens": max(est_bpe_lens) if est_bpe_lens else 0,
            "all_samples_under_32k_tokens": all(t < 32000 for t in est_bpe_lens),
        },
    }

    (out_dir / "final_sft_audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
