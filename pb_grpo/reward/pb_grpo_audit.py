"""PB-GRPO Observation-Backed Potential-Difference Process Reward & Behavioral Audit.

Implements Section 3.3 and Section 3.5 of `EEG_Sleep_AgenticRL_Plan.md` (V3):
- Observed-Before-Commit Gate: only epochs covered by successful prior signal-window
  tool calls (turns 1 .. t-1) count toward intermediate draft potential Phi(D~_t).
  Premature blind guesses on turn 1 receive Delta_Phi_1 = 0.
- Tool discipline & draft-churn damping costs c_t >= 0:
  * step_cost = 0.01 (0 on final_answer; +0.20 * uncommitted_ratio if incomplete)
  * err_cost  = 0.20 on invalid JSON / tool error / >8000-token rejection
  * red_cost  = 0.15 * max_iou when same tool + similar scale + overlapping channels & IoU > 0.6
  * churn_cost = 0.10 * turn_churn_ratio when epochs are rewritten >= 3 times
- Discounted lookahead return G_t = r_t + gamma * G_{t+1} (gamma = 0.80) so
  montage-check and coarse-scan turns receive credit for unlocking downstream gains.
- Macro + Micro hybrid advantage computation across G rollouts of the same record.
"""

from __future__ import annotations

import math
from typing import Any

import pb_grpo  # noqa: F401
from eeg_agent_bench.evaluators.hypnogram_metrics import (
    _cohen_kappa,
    _macro_f1,
    _per_class_prf,
)
from eeg_agent_bench.evaluators.hypnogram_parser import (
    AASM_LABELS,
    _canonicalise_stage,
)

SIGNAL_WINDOW_TOOLS = frozenset({
    "compute_noise_metrics",
    "compute_psd",
    "compute_band_power",
    "detect_transients",
    "compute_temporal_features",
    "compute_asymmetry",
    "compute_channel_correlation",
    "compute_windowed_features",
})


def draft_potential(draft_labels: list[str], gold_labels: list[str]) -> float:
    """Official deterministic potential Phi(D) = 0.60 * MacroF1 + 0.40 * max(0, kappa).

    Note: `"__UNCOMMITTED__"` is outside `AASM_LABELS`, so `_per_class_prf` and
    `_cohen_kappa` naturally count uncommitted cells as missed detections (FN)
    without granting any free `"W"` score!
    """
    if not gold_labels:
        return 0.0
    per_cls = _per_class_prf(draft_labels, gold_labels, AASM_LABELS)
    f1 = _macro_f1(per_cls)
    kappa, _, _ = _cohen_kappa(draft_labels, gold_labels, AASM_LABELS)
    return 0.60 * f1 + 0.40 * max(0.0, kappa)


def compute_pb_grpo_returns_and_audit(
    turns: list[dict[str, Any]],
    gold_labels: list[str],
    gamma: float = 0.80,
    step_cost: float = 0.01,
    err_cost: float = 0.20,
    red_cost: float = 0.15,
    churn_cost: float = 0.10,
    use_observed_gate: bool = True,
) -> tuple[float, list[float], dict[str, Any]]:
    """Compute (R_final, [G_1 .. G_T], audit_dict) for one multi-turn rollout.

    Each element of `turns` has the schema recorded by `IncrementalDraftRunner`:
      - draft_commit: list[{"start_epoch": int, "end_epoch": int, "stage": str}]
      - action_type: "tool_call" | "final_answer" | "invalid"
      - tool_name: str | None
      - tmin: float | None
      - tmax: float | None
      - channels: list[str] | None
      - has_tool_error: bool
    """
    n_total = len(gold_labels)
    raw_draft = ["__UNCOMMITTED__"] * n_total
    observed = [False] * n_total
    write_counts = [0] * n_total
    prev_phi = 0.0

    history_windows: list[tuple[str, int, int, set[str]]] = []
    step_rewards: list[float] = []
    step_breakdown: list[dict[str, float]] = []

    total_committed_writes = 0
    premature_writes = 0
    churn_writes = 0
    n_tool_errors = 0
    n_redundant_calls = 0

    for turn_idx, turn in enumerate(turns, start=1):
        # 1. Process draft_commit BEFORE unlocking current turn's tool window!
        turn_writes = 0
        turn_churn = 0
        for seg in turn.get("draft_commit") or []:
            if not isinstance(seg, dict):
                continue
            stage = _canonicalise_stage(seg.get("stage"))
            try:
                s_ep = int(seg.get("start_epoch", -1))
                e_ep = int(seg.get("end_epoch", -1))
            except (TypeError, ValueError):
                continue
            if stage is not None and 0 <= s_ep <= e_ep and n_total > 0:
                eff_s = min(s_ep, n_total - 1)
                eff_e = min(e_ep, n_total - 1)
                for idx in range(eff_s, eff_e + 1):
                    turn_writes += 1
                    total_committed_writes += 1
                    if not observed[idx]:
                        premature_writes += 1
                    if raw_draft[idx] != stage:
                        write_counts[idx] += 1
                        if write_counts[idx] >= 3:
                            turn_churn += 1
                            churn_writes += 1
                    raw_draft[idx] = stage

        if use_observed_gate:
            verified_draft = [
                raw_draft[i] if observed[i] else "__UNCOMMITTED__"
                for i in range(n_total)
            ]
        else:
            verified_draft = list(raw_draft)

        curr_phi = draft_potential(verified_draft, gold_labels)
        delta_phi = curr_phi - prev_phi
        prev_phi = curr_phi

        # 2. Process current turn's action & tool discipline cost, then unlock observed mask for t+1
        action_type = turn.get("action_type", "invalid")
        cost = churn_cost * (turn_churn / max(turn_writes, 1)) if turn_churn > 0 else 0.0

        if action_type == "final_answer":
            uncommitted_ratio = (
                sum(1 for x in raw_draft if x == "__UNCOMMITTED__") / max(n_total, 1)
            )
            cost += 0.20 * uncommitted_ratio
        elif action_type == "invalid" or turn.get("has_tool_error", False):
            n_tool_errors += 1
            cost += step_cost + err_cost
        else:
            tool_name = str(turn.get("tool_name") or "")
            cost += step_cost
            if tool_name in SIGNAL_WINDOW_TOOLS and n_total > 0:
                # Note: compute_noise_metrics has no tmin/tmax -> aggregates whole record [0, n_total*30]
                raw_tmin = turn.get("tmin")
                raw_tmax = turn.get("tmax")
                tmin = float(raw_tmin) if raw_tmin is not None else 0.0
                tmax = float(raw_tmax) if raw_tmax is not None else (n_total * 30.0)
                e_s = max(0, min(n_total - 1, int(tmin // 30)))
                e_e = max(e_s, min(n_total - 1, math.ceil(tmax / 30.0) - 1))
                span = e_e - e_s + 1
                chs = set(turn.get("channels") or ["__DEFAULT_EEG__"])

                max_iou = 0.0
                for h_tool, h_s, h_e, h_chs in history_windows:
                    h_span = h_e - h_s + 1
                    if (
                        h_tool == tool_name
                        and (0.5 <= span / max(h_span, 1) <= 2.0)
                        and bool(chs & h_chs)
                    ):
                        inter = max(0, min(e_e, h_e) - max(e_s, h_s) + 1)
                        union = max(span + h_span - inter, 1)
                        max_iou = max(max_iou, inter / union)
                history_windows.append((tool_name, e_s, e_e, chs))
                if max_iou > 0.6:
                    n_redundant_calls += 1
                    cost += red_cost * max_iou

                for idx in range(e_s, e_e + 1):
                    observed[idx] = True

        net_r = delta_phi - cost
        step_rewards.append(net_r)
        step_breakdown.append({
            "turn": turn_idx,
            "phi_verified": round(curr_phi, 6),
            "delta_phi": round(delta_phi, 6),
            "cost": round(cost, 6),
            "step_reward": round(net_r, 6),
        })

    # 3. Backward discounted lookahead returns G_t
    returns = [0.0] * len(step_rewards)
    running = 0.0
    for t in range(len(step_rewards) - 1, -1, -1):
        running = step_rewards[t] + gamma * running
        returns[t] = round(running, 6)

    for t, item in enumerate(step_breakdown):
        item["discounted_return"] = returns[t]

    final_pred = [x if x != "__UNCOMMITTED__" else "W" for x in raw_draft]
    r_final = draft_potential(final_pred, gold_labels)
    per_cls = _per_class_prf(final_pred, gold_labels, AASM_LABELS)
    final_f1 = _macro_f1(per_cls)
    final_kappa, _, _ = _cohen_kappa(final_pred, gold_labels, AASM_LABELS)

    committed_count = sum(1 for x in raw_draft if x != "__UNCOMMITTED__")
    audit: dict[str, Any] = {
        "premature_commit_rate": premature_writes / max(total_committed_writes, 1),
        "draft_churn_rate": churn_writes / max(n_total, 1),
        "final_observed_coverage": sum(observed) / max(n_total, 1),
        "final_committed_coverage": committed_count / max(n_total, 1),
        "total_committed_writes": total_committed_writes,
        "premature_writes": premature_writes,
        "churn_writes": churn_writes,
        "n_tool_errors": n_tool_errors,
        "n_redundant_calls": n_redundant_calls,
        "n_turns": len(turns),
        "final_macro_f1": final_f1,
        "final_cohen_kappa": final_kappa,
        "r_final": r_final,
        "step_breakdown": step_breakdown,
    }
    return r_final, returns, audit


def compute_group_pb_grpo_advantages(
    group_r_finals: list[float],
    group_turn_returns: list[list[float]],
    beta: float = 0.5,
    eps: float = 1e-6,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Compute (macro_advantages, micro_advantages, hybrid_advantages) for G rollouts."""
    g = len(group_r_finals)
    if g == 0:
        return [], [], []

    mu_final = sum(group_r_finals) / g
    var_final = sum((r - mu_final) ** 2 for r in group_r_finals) / g
    std_final = math.sqrt(var_final)
    macro_adv = [(r - mu_final) / (std_final + eps) for r in group_r_finals]

    flat_g = [val for seq in group_turn_returns for val in seq]
    if flat_g:
        mu_g = sum(flat_g) / len(flat_g)
        std_g = math.sqrt(sum((v - mu_g) ** 2 for v in flat_g) / len(flat_g))
    else:
        mu_g, std_g = 0.0, 1.0

    micro_adv: list[list[float]] = []
    hybrid_adv: list[list[float]] = []
    for i, seq in enumerate(group_turn_returns):
        m_seq = [(v - mu_g) / (std_g + eps) for v in seq]
        h_seq = [macro_adv[i] + beta * m for m in m_seq]
        micro_adv.append(m_seq)
        hybrid_adv.append(h_seq)

    return macro_adv, micro_adv, hybrid_adv
