"""Unit tests for IncrementalDraftWrapper, PB-GRPO process reward & audit, and zero-leakage guarantees."""

from __future__ import annotations

import json

import pb_grpo  # noqa: F401
from pb_grpo.prompts.t6_incremental_sop import build_observation_only_retry_hint
from pb_grpo.reward.pb_grpo_audit import (
    compute_group_pb_grpo_advantages,
    compute_pb_grpo_returns_and_audit,
    draft_potential,
)
from pb_grpo.wrapper.incremental_draft import (
    IncrementalDraftRunner,
    IncrementalDraftState,
    _build_tool_error_hints,
    _observation_has_tool_error,
    build_sliding_folded_messages,
    estimate_messages_tokens_conservative,
    extract_json_and_thought,
)


def _sample_gold() -> list[str]:
    # 20 epochs: 4 W, 2 N1, 6 N2, 4 N3, 4 REM
    return (
        ["W"] * 4
        + ["N1"] * 2
        + ["N2"] * 6
        + ["N3"] * 4
        + ["REM"] * 4
    )


def test_premature_blind_guess_gets_zero_process_potential() -> None:
    """Turn 1 blind-committing the whole night BEFORE any tool observation must get delta_phi = 0."""
    gold = _sample_gold()
    turns = [
        {
            # Turn 1: blind guess perfect labels BEFORE observing anything, plus tool error!
            "draft_commit": [
                {"start_epoch": 0, "end_epoch": 3, "stage": "W"},
                {"start_epoch": 4, "end_epoch": 5, "stage": "N1"},
                {"start_epoch": 6, "end_epoch": 11, "stage": "N2"},
                {"start_epoch": 12, "end_epoch": 15, "stage": "N3"},
                {"start_epoch": 16, "end_epoch": 19, "stage": "REM"},
            ],
            "action_type": "tool_call",
            "tool_name": "compute_windowed_features",
            "tmin": 0,
            "tmax": 600,
            "channels": ["EEG F4-M1"],
            "has_tool_error": True,  # failed tool must NOT unlock observed mask either!
        },
        {
            # Turn 2: still unobserved because Turn 1 tool errored -> verified phi MUST still be 0!
            "draft_commit": [],
            "action_type": "final_answer",
            "has_tool_error": False,
        },
    ]
    r_final, returns, audit = compute_pb_grpo_returns_and_audit(turns, gold)
    assert audit["premature_commit_rate"] == 1.0
    assert audit["final_observed_coverage"] == 0.0
    assert audit["step_breakdown"][0]["phi_verified"] == 0.0
    assert audit["step_breakdown"][0]["delta_phi"] == 0.0
    assert audit["step_breakdown"][1]["phi_verified"] == 0.0
    assert audit["n_tool_errors"] == 1
    assert abs(r_final - 1.0) < 1e-6  # raw final answer matches gold, but process phi stayed 0!


def test_observed_before_commit_unlocks_positive_lookahead_credit() -> None:
    """Turn 1 coarse scan unlocks mask -> Turn 2 commit earns positive delta_phi and passes lookahead to Turn 1."""
    gold = _sample_gold()
    turns = [
        {
            "draft_commit": [],
            "action_type": "tool_call",
            "tool_name": "get_channel_list",
            "has_tool_error": False,
        },
        {
            "draft_commit": [],
            "action_type": "tool_call",
            "tool_name": "compute_windowed_features",
            "tmin": 0,
            "tmax": 600,
            "channels": ["EEG F4-M1", "EOG E1-M2", "EMG chin"],
            "has_tool_error": False,
        },
        {
            "draft_commit": [
                {"start_epoch": 0, "end_epoch": 3, "stage": "W"},
                {"start_epoch": 4, "end_epoch": 5, "stage": "N1"},
                {"start_epoch": 6, "end_epoch": 11, "stage": "N2"},
                {"start_epoch": 12, "end_epoch": 15, "stage": "N3"},
                {"start_epoch": 16, "end_epoch": 19, "stage": "REM"},
            ],
            "action_type": "final_answer",
            "has_tool_error": False,
        },
    ]
    r_final, returns, audit = compute_pb_grpo_returns_and_audit(turns, gold, gamma=0.8)
    assert audit["premature_commit_rate"] == 0.0
    assert audit["draft_churn_rate"] == 0.0
    assert audit["final_observed_coverage"] == 1.0
    assert audit["final_committed_coverage"] == 1.0
    assert abs(r_final - 1.0) < 1e-6
    # Turn 1 (get_channel_list) and Turn 2 (coarse scan) both get positive discounted lookahead return!
    assert returns[2] > 0.99
    assert returns[1] > 0.75
    assert returns[0] > 0.58


def test_redundancy_and_churn_penalties() -> None:
    """Repeated IoU > 0.6 tool call and >=3 overwrites on same epochs must incur costs."""
    gold = _sample_gold()
    turns = [
        {
            "draft_commit": [],
            "action_type": "tool_call",
            "tool_name": "compute_windowed_features",
            "tmin": 0,
            "tmax": 300,
            "channels": ["EEG F4-M1"],
            "has_tool_error": False,
        },
        {
            # Write #1 on [0, 9]
            "draft_commit": [{"start_epoch": 0, "end_epoch": 9, "stage": "W"}],
            "action_type": "tool_call",
            "tool_name": "compute_windowed_features",
            "tmin": 0,
            "tmax": 300,  # Exact duplicate IoU = 1.0!
            "channels": ["EEG F4-M1"],
            "has_tool_error": False,
        },
        {
            # Write #2 on [0, 9] -> allowed refinement (0 churn)
            "draft_commit": [{"start_epoch": 0, "end_epoch": 9, "stage": "N2"}],
            "action_type": "tool_call",
            "tool_name": "get_recording_info",
            "has_tool_error": False,
        },
        {
            # Write #3 on [0, 9] -> churn triggered!
            "draft_commit": [{"start_epoch": 0, "end_epoch": 9, "stage": "N1"}],
            "action_type": "final_answer",
            "has_tool_error": False,
        },
    ]
    _, _, audit = compute_pb_grpo_returns_and_audit(turns, gold)
    assert audit["n_redundant_calls"] == 1
    assert audit["churn_writes"] == 10
    assert audit["draft_churn_rate"] == 10 / 20
    # Turn 2 cost should be step_cost (0.01) + red_cost (0.15 * 1.0) = 0.16
    assert abs(audit["step_breakdown"][1]["cost"] - 0.16) < 1e-6


def test_incremental_draft_state_and_export() -> None:
    state = IncrementalDraftState(n_epochs_total=10)
    assert state.progress_line() == "[Draft Progress]: 0/10 epochs committed (0.0%). Uncommitted: [[0, 9]]."

    applied, warnings = state.apply_commits([
        {"start_epoch": 0, "end_epoch": 2, "stage": "W"},
        {"start_epoch": 7, "end_epoch": 9, "stage": "REM"},
    ])
    assert len(applied) == 2
    assert not warnings
    assert state.progress_line() == "[Draft Progress]: 6/10 epochs committed (60.0%). Uncommitted: [[3, 6]]."

    state.apply_commits([{"start_epoch": 3, "end_epoch": 6, "stage": "N3"}])
    assert state.coverage == 1.0
    assert state.uncommitted_intervals() == []

    exported = state.export_final_prediction()
    assert exported["hypnogram_rle"] == [
        {"start_epoch": 0, "end_epoch": 2, "stage": "W"},
        {"start_epoch": 3, "end_epoch": 6, "stage": "N3"},
        {"start_epoch": 7, "end_epoch": 9, "stage": "REM"},
    ]
    assert abs(exported["architecture"]["REM_pct"] - 0.3) < 1e-6
    assert abs(exported["architecture"]["N3_pct"] - 0.4) < 1e-6
    assert abs(exported["architecture"]["sleep_efficiency"] - 0.7) < 1e-6


def test_dict_level_budget_rejection_flagged_as_tool_error() -> None:
    assert _observation_has_tool_error(
        "ok",
        {"record_id": "EEG_0001", "error": "Output too large: exceeding the 8000-token budget."},
        None,
    )
    assert not _observation_has_tool_error(
        "ok",
        {"_meta": {"approx_response_tokens": 3200}, "record_id": "EEG_0001", "n_windows": 60},
        None,
    )


def test_extract_json_and_thought_with_fences_and_think() -> None:
    raw = (
        "<think>Let me calculate window count: 3 * 50 = 150 <= 160.</think>\n"
        "Epochs 0-49 show clear posterior alpha and high chin EMG.\n"
        "```json\n"
        + json.dumps({
            "draft_commit": [{"start_epoch": 0, "end_epoch": 49, "stage": "W"}],
            "action": "tool_call",
            "tool_name": "compute_windowed_features",
            "arguments": {"record_id": "EEG_0001", "tmin": 1500, "tmax": 3000},
        })
        + "\n```"
    )
    parsed, thought = extract_json_and_thought(raw)
    assert parsed is not None
    assert parsed["action"] == "tool_call"
    assert parsed["draft_commit"][0]["stage"] == "W"
    assert "posterior alpha" in thought


def test_observation_only_retry_hint_uses_only_coarse_table() -> None:
    fake_turns = [
        {
            "tool_name": "compute_windowed_features",
            "has_tool_error": False,
            "observation_content": {
                "n_windows": 12,
                "channels": [
                    {
                        "channel": "EEG F4-M1",
                        "windows": [
                            {"t_start": i * 300, "t_end": (i + 1) * 300,
                             "delta_relative": 0.15 if i < 4 else 0.72,
                             "alpha_relative": 0.45 if i < 4 else 0.06,
                             "sigma_relative": 0.04,
                             "rms_uv": 18.0 if i < 4 else 55.0}
                            for i in range(12)
                        ],
                    }
                ],
            },
        }
    ]
    hint = build_observation_only_retry_hint(fake_turns)
    assert hint is not None
    assert "900-1500s" in hint
    assert "epochs ~30-50" in hint


def test_group_advantages_shapes() -> None:
    macro, micro, hybrid = compute_group_pb_grpo_advantages(
        group_r_finals=[0.20, 0.60],
        group_turn_returns=[[0.05, -0.10, 0.10], [0.35, 0.45, 0.25]],
        beta=0.5,
    )
    assert len(macro) == 2
    assert macro[1] > macro[0]
    assert len(hybrid[1]) == 3
    assert all(h1 > h0 for h0, h1 in zip(hybrid[0], hybrid[1]))


def test_sliding_observation_folding_preserves_coarse_and_recent_fine() -> None:
    coarse_obs = (
        "[Tool Result: compute_windowed_features | record=EEG_0001 | window=600s step=600s | range=[0, 25200]s | n_windows=42 | raw_est_tokens=5000]\n"
        "\n### Channel: EEG F4-M1 (42 windows)\nep,t_start,rms_uv\n"
        + "\n".join(f"{i*20},{i*600},18.5" for i in range(42))
        + "\n\n[Draft Progress]: 0/840 epochs committed (0.0%). Uncommitted: [[0, 839]]."
    )
    fine_1 = (
        "[Tool Result: compute_windowed_features | record=EEG_0001 | window=30s step=30s | range=[0, 1650]s | n_windows=55 | raw_est_tokens=7200]\n"
        "\n### Channel: EEG F4-M1 (55 windows)\nep,t_start,rms_uv\n"
        + "\n".join(f"{i},{i*30},20.1" for i in range(55))
        + "\n\n[Draft Progress]: 0/840 epochs committed (0.0%). Uncommitted: [[0, 839]]."
    )
    fine_2 = (
        "[Tool Result: compute_windowed_features | record=EEG_0001 | window=30s step=30s | range=[1650, 3300]s | n_windows=55 | raw_est_tokens=7200]\n"
        "\n### Channel: EEG F4-M1 (55 windows)\nep,t_start,rms_uv\n"
        + "\n".join(f"{55+i},{(55+i)*30},21.3" for i in range(55))
        + "\n\n[Draft Progress]: 55/840 epochs committed (6.5%). Uncommitted: [[55, 839]]."
    )
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "coarse call"},
        {"role": "user", "content": coarse_obs},
        {"role": "assistant", "content": "fine 1 call"},
        {"role": "user", "content": fine_1},
        {"role": "assistant", "content": "commit 0..54 + fine 2 call"},
        {"role": "user", "content": fine_2},
    ]
    folded = build_sliding_folded_messages(msgs, keep_recent_fine=1, tail_epochs=5)
    assert len(folded) == len(msgs)
    # Coarse Turn 1 must remain 100% unfolded
    assert folded[3]["content"] == coarse_obs
    # Older fine_1 must be folded down with tail 5 boundary windows
    assert "[Archived Tool Result (Committed & Folded):" in folded[5]["content"]
    assert len(folded[5]["content"]) < len(fine_1) // 2
    assert "0,0,20.1" not in folded[5]["content"]
    assert "54,1620,20.1" in folded[5]["content"]
    # Latest fine_2 must remain 100% unfolded
    assert folded[7]["content"] == fine_2


def test_hard_context_folding_under_60_tool_errors_and_alternating_roles() -> None:
    """Even 60 consecutive error turns + verbose rambling must stay <=25.5k est tokens with valid role alternation."""
    msgs = [
        {"role": "system", "content": "S" * 21000},
        {"role": "user", "content": "Task metadata duration_sec=27090 n_epochs_total=903"},
    ]
    for t in range(65):
        if t % 5 == 0:
            # Simulate unparsed 3000-char rambling response
            msgs.append({"role": "assistant", "content": ("Rambling thought without json " * 110)})
        else:
            msgs.append({
                "role": "assistant",
                "content": "Trying next window.\n```json\n"
                + json.dumps({
                    "draft_commit": [],
                    "action": "tool_call",
                    "tool_name": "compute_windowed_features",
                    "arguments": {"record_id": "EEG_0001", "tmin": 27090 + t * 1650, "tmax": 28740 + t * 1650},
                })
                + "\n```",
            })
        msgs.append({
            "role": "user",
            "content": (
                "[Tool Result]\nError: Not enough samples in requested window [27090, 28740]. "
                + ("detail_padding " * 40)
                + "\n\n[Draft Progress]: 885/903 epochs committed (98.0%). Uncommitted: [[885, 902]]."
            ),
        })

    folded = build_sliding_folded_messages(msgs, keep_recent_fine=1, tail_epochs=0, max_prompt_tokens=25500)
    est_tokens = estimate_messages_tokens_conservative(folded)
    assert est_tokens <= 25500
    assert folded[0]["role"] == "system"
    assert folded[1]["role"] == "user"
    # Verify strict user <-> assistant alternation from index 1 onward
    for i in range(1, len(folded) - 1):
        assert folded[i]["role"] != folded[i + 1]["role"], f"Adjacent duplicate role at {i}: {folded[i]['role']}"


def test_remaining_time_guide_and_bounds_hints_on_27090s_night() -> None:
    """Reproduce Night-1 885/903 (98.01%) state on 27090s recording and verify explicit second coordinates."""
    state = IncrementalDraftState(n_epochs_total=903)
    state.apply_commits([{"start_epoch": 0, "end_epoch": 884, "stage": "N2"}])
    assert round(state.coverage * 100, 2) == 98.01

    guide = state.remaining_time_guide(duration_sec=27090.0, epoch_sec=30)
    assert "[0, 27090]s" in guide
    assert "epochs 885..902 -> [26550, 27090]s" in guide
    assert "tmin=26550, tmax=27090" in guide

    hints = _build_tool_error_hints(
        "[Tool Result]\nError: Not enough samples in requested window",
        arguments={"tmin": 27090, "tmax": 28740},
        duration_sec=27090.0,
        n_epochs=903,
        available_channels=["EEG Fpz-Cz", "EOG horizontal"],
    )
    assert any("[Tool Bounds Hint]" in h and "27090" in h for h in hints)


def test_runner_circuit_breaker_and_partial_draft_preservation_on_error() -> None:
    """Verify circuit breaker stops infinite out-of-bounds loops and API failure never wipes 98% draft to {}."""
    from pathlib import Path
    from eeg_agent_bench.core.scenario import load_scenarios
    from eeg_agent_bench.tools.base import BaseTool, ToolSpec
    from eeg_agent_bench.tools.loader import load_tool_registry
    from eeg_agent_bench.tools.registry import ToolRegistry

    base_reg = load_tool_registry(pb_grpo.BENCHMARK_REPO / "configs/tools.yaml")
    real_spec = base_reg.get("compute_windowed_features").spec

    class DummyFailingWindowTool(BaseTool):
        @property
        def spec(self) -> ToolSpec:
            return real_spec

        def execute(self, arguments, context=None):  # type: ignore[no-untyped-def]
            tmin = float(arguments.get("tmin", 0))
            if tmin >= 300.0:
                return {"error": f"Not enough samples in window starting at {tmin}"}
            return {"record_id": "EEG_0001", "n_windows": 10, "channels": []}

    reg = ToolRegistry()
    reg.register(DummyFailingWindowTool())

    ws_root = Path(__file__).resolve().parent.parent
    sc = load_scenarios(ws_root / "data/hmc/scenarios/hmc_val.jsonl")[0]
    sc.gold_private = {}
    sc.records[0].metadata["n_epochs_total"] = 10
    sc.records[0].metadata["duration_sec"] = 300.0
    sc.records[0].metadata["epoch_sec"] = 30
    sc.access.max_turns = 60

    # 1. Agent commits 9/10 epochs (90%), then loops out-of-bounds tmin=300 forever -> breaker stops it quickly!
    class LoopingAgent:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages):  # type: ignore[no-untyped-def]
            self.calls += 1
            commit = [{"start_epoch": 0, "end_epoch": 8, "stage": "N2"}] if self.calls == 1 else []
            body = json.dumps({
                "draft_commit": commit,
                "action": "tool_call",
                "tool_name": "compute_windowed_features",
                "arguments": {"record_id": "EEG_0001", "tmin": 300, "tmax": 600},
            })
            return {"content": f"```json\n{body}\n```", "token_usage": {"prompt_tokens": 100, "completion_tokens": 30}}

    loop_agent = LoopingAgent()
    runner = IncrementalDraftRunner(
        tool_registry=reg,
        max_turns=50,
        max_tool_calls=48,
        max_consecutive_tool_errors=4,
    )
    bundle = runner.run(sc, loop_agent, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    ev = bundle["eval_result"]
    assert loop_agent.calls <= 8  # Stopped by 4-error circuit breaker + 2 post-breaker warnings, NOT 50 turns!
    assert ev.usage["tool_circuit_broken"] is True
    assert ev.usage["termination_reason"] == "tool_error_circuit_breaker"
    assert ev.usage["committed_epochs"] == 9
    assert ev.prediction["hypnogram_rle"][0] == {"start_epoch": 0, "end_epoch": 8, "stage": "N2"}

    # 2. Context-length error triggers auto-compaction retry; hard fatal error still preserves 9/10 draft!
    class ContextThenFatalAgent:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                body = json.dumps({
                    "draft_commit": [{"start_epoch": 0, "end_epoch": 8, "stage": "REM"}],
                    "action": "tool_call",
                    "tool_name": "compute_windowed_features",
                    "arguments": {"record_id": "EEG_0001", "tmin": 0, "tmax": 270},
                })
                return {"content": f"```json\n{body}\n```", "token_usage": {}}
            if self.calls == 2:
                return {"error": "BadRequestError: This model's maximum context length is 32768 tokens."}
            return {"error": "Connection refused: vLLM server down"}

    crash_agent = ContextThenFatalAgent()
    bundle2 = runner.run(sc, crash_agent, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    ev2 = bundle2["eval_result"]
    assert ev2.status == "failed"
    assert ev2.usage["context_compaction_retries"] >= 1
    assert ev2.usage["committed_epochs"] == 9
    # Crucial: partial REM draft (0..8) MUST be preserved in prediction, NOT wiped to empty {}!
    assert ev2.prediction["hypnogram_rle"][0] == {"start_epoch": 0, "end_epoch": 8, "stage": "REM"}
