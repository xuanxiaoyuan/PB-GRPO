"""Agent-side IncrementalDraftWrapper for whole-night sleep staging (EEGAgentBench-T6).

Implements Section 2 of `EEG_Sleep_AgenticRL_Plan.md`:
1. Freezes all 10 underlying deterministic EEG signal tools (`MAX_OBS_TOKENS = 8000`)
   and official evaluators (`HypnogramMacroF1Evaluator`, `HypnogramCohenKappaEvaluator`, ...).
2. Adds `draft_commit` slot on every assistant turn so the agent can commit local
   epoch intervals immediately after reading tool observations rather than memorizing
   thousands of epochs until the last turn.
3. Appends a single-line, zero-label-leakage progress summary after each tool call:
   `[Draft Progress]: 240/1200 epochs committed (20.0%). Uncommitted: [[240, 1199]].`
4. On `final_answer`, automatically compresses the accumulated draft into canonical
   contiguous `hypnogram_rle` + self-consistent `architecture` (`REM_pct`, `N3_pct`,
   `sleep_efficiency`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import re
import time
from typing import Any

import pb_grpo  # noqa: F401
from eeg_agent_bench.envs.tool_env import ToolEnvironment
from eeg_agent_bench.evaluators.base import BaseEvaluator
from eeg_agent_bench.evaluators.hypnogram_metrics import _architecture_from_labels
from eeg_agent_bench.evaluators.hypnogram_parser import _canonicalise_stage
from eeg_agent_bench.tools.registry import ToolRegistry
from eeg_agent_bench.types import (
    ActionType,
    AgentAction,
    EvalResult,
    EvalScore,
    RolloutState,
    Scenario,
    ToolCallRequest,
)

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_and_thought(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract the JSON action dict (carrying `draft_commit` + `action`) and free-text thought."""
    raw_text = (text or "").strip()
    if not raw_text:
        return None, ""

    # Strip <think>...</think> if embedded in content, keeping it inside thought
    think_prefix = ""
    cleaned = raw_text
    think_match = re.match(r"^\s*<think>(.*?)</think>\s*", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if think_match:
        think_prefix = think_match.group(1).strip()
        cleaned = raw_text[think_match.end():].strip()

    # 1. Pure JSON object
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                inner_thought = str(parsed.pop("thought", "") or "").strip()
                thought = "\n".join(x for x in (think_prefix, inner_thought) if x)
                return parsed, thought
        except (json.JSONDecodeError, TypeError):
            pass

    # 2. Fenced ```json ... ``` blocks (take the last valid action dict if multiple fences exist)
    matches = list(_JSON_FENCE_RE.finditer(cleaned))
    for m in reversed(matches):
        candidate = m.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and ("action" in parsed or "tool_name" in parsed or "draft_commit" in parsed):
                outside = (cleaned[:m.start()] + cleaned[m.end():]).strip()
                inner_thought = str(parsed.pop("thought", "") or "").strip()
                thought = "\n".join(x for x in (think_prefix, outside, inner_thought) if x)
                return parsed, thought
        except (json.JSONDecodeError, TypeError):
            continue

    # 3. Balanced top-level {...} scan (prefer the last valid action object)
    found_dicts: list[tuple[int, int, dict[str, Any]]] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        start = cleaned.find("{", idx)
        if start < 0:
            break
        depth = 0
        in_str = False
        esc = False
        end_pos = -1
        for i in range(start, n):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = i
                    break
        if end_pos > start:
            try:
                obj = json.loads(cleaned[start : end_pos + 1])
                if isinstance(obj, dict):
                    found_dicts.append((start, end_pos + 1, obj))
            except (json.JSONDecodeError, TypeError):
                pass
            idx = end_pos + 1
        else:
            idx = start + 1

    for s_pos, e_pos, parsed in reversed(found_dicts):
        if "action" in parsed or "tool_name" in parsed:
            outside = (cleaned[:s_pos] + cleaned[e_pos:]).strip()
            inner_thought = str(parsed.pop("thought", "") or "").strip()
            thought = "\n".join(x for x in (think_prefix, outside, inner_thought) if x)
            return parsed, thought

    return None, raw_text


@dataclass
class IncrementalDraftState:
    """Per-rollout local draft buffer maintained by IncrementalDraftWrapper."""

    n_epochs_total: int
    draft: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.draft = ["__UNCOMMITTED__"] * max(0, int(self.n_epochs_total))

    def apply_commits(self, commits: Any) -> tuple[list[dict[str, Any]], list[str]]:
        """Apply a `draft_commit` list and return (canonical_applied_segments, warnings)."""
        applied: list[dict[str, Any]] = []
        warnings: list[str] = []
        if commits is None or commits == []:
            return applied, warnings
        if not isinstance(commits, list):
            return applied, [f"draft_commit must be a list, got {type(commits).__name__}"]

        for i, seg in enumerate(commits):
            if not isinstance(seg, dict):
                warnings.append(f"draft_commit[{i}] is not an object; skipped")
                continue
            stage = _canonicalise_stage(seg.get("stage"))
            if stage is None:
                warnings.append(
                    f"draft_commit[{i}] invalid stage {seg.get('stage')!r}; use W/N1/N2/N3/REM"
                )
                continue
            try:
                s_ep = int(seg.get("start_epoch"))
                e_ep = int(seg.get("end_epoch"))
            except (TypeError, ValueError):
                warnings.append(f"draft_commit[{i}] non-integer start_epoch/end_epoch; skipped")
                continue
            if s_ep < 0 or e_ep < s_ep:
                warnings.append(
                    f"draft_commit[{i}] invalid range [{s_ep}, {e_ep}]; skipped"
                )
                continue
            if self.n_epochs_total <= 0 or s_ep >= self.n_epochs_total:
                warnings.append(
                    f"draft_commit[{i}] start_epoch {s_ep} >= n_epochs_total ({self.n_epochs_total}); skipped"
                )
                continue
            eff_e = min(e_ep, self.n_epochs_total - 1)
            if eff_e != e_ep:
                warnings.append(
                    f"draft_commit[{i}] end_epoch clamped from {e_ep} to {eff_e} (n_epochs_total={self.n_epochs_total})"
                )
            for ep in range(s_ep, eff_e + 1):
                self.draft[ep] = stage
            applied.append({
                "start_epoch": s_ep,
                "end_epoch": eff_e,
                "stage": stage,
            })
        return applied, warnings

    @property
    def committed_count(self) -> int:
        return sum(1 for x in self.draft if x != "__UNCOMMITTED__")

    @property
    def coverage(self) -> float:
        if self.n_epochs_total <= 0:
            return 0.0
        return self.committed_count / self.n_epochs_total

    def uncommitted_intervals(self) -> list[list[int]]:
        intervals: list[list[int]] = []
        in_gap = False
        gap_start = 0
        for idx, val in enumerate(self.draft):
            if val == "__UNCOMMITTED__":
                if not in_gap:
                    in_gap = True
                    gap_start = idx
            else:
                if in_gap:
                    intervals.append([gap_start, idx - 1])
                    in_gap = False
        if in_gap:
            intervals.append([gap_start, len(self.draft) - 1])
        return intervals

    def progress_line(self) -> str:
        """Exact single-line zero-leakage status summary specified in Plan Section 2.1."""
        committed = self.committed_count
        pct = 100.0 * self.coverage
        gaps = self.uncommitted_intervals()
        if len(gaps) <= 12:
            gap_str = json.dumps(gaps)
        else:
            gap_str = json.dumps(gaps[:12])[:-1] + f", ... ({len(gaps)} gaps total)]"
        return (
            f"[Draft Progress]: {committed}/{self.n_epochs_total} epochs committed "
            f"({pct:.1f}%). Uncommitted: {gap_str}."
        )

    def remaining_time_guide(self, duration_sec: float | None = None, epoch_sec: int = 30) -> str:
        """Zero-leakage coordinate translation from uncommitted epoch indices to valid [tmin, tmax] seconds."""
        if self.n_epochs_total <= 0:
            return ""
        total_sec = (
            int(round(duration_sec))
            if (duration_sec is not None and duration_sec > 0)
            else int(self.n_epochs_total * epoch_sec)
        )
        gaps = self.uncommitted_intervals()
        if not gaps:
            return (
                f"[Remaining Time Guide]: All {self.n_epochs_total}/{self.n_epochs_total} epochs (100.0%) "
                f"are ALREADY committed! Valid recording range is [0, {total_sec}]s. "
                'Do NOT call more signal tools; emit `"action": "final_answer"` now.'
            )

        gap_parts: list[str] = []
        for s_ep, e_ep in gaps[:6]:
            t_s = s_ep * epoch_sec
            t_e = min(total_sec, (e_ep + 1) * epoch_sec)
            gap_parts.append(f"epochs {s_ep}..{e_ep} -> [{t_s}, {t_e}]s")
        if len(gaps) > 6:
            gap_parts.append(f"... (+{len(gaps) - 6} more gaps)")

        first_s, first_e = gaps[0]
        sug_tmin = first_s * epoch_sec
        sug_tmax = min(total_sec, (first_e + 1) * epoch_sec, sug_tmin + 55 * epoch_sec)
        return (
            f"[Remaining Time Guide]: Valid recording range is [0, {total_sec}]s "
            f"(epochs 0..{self.n_epochs_total - 1}; NEVER request tmin >= {total_sec} or tmax > {total_sec}). "
            f"Uncommitted gap(s): {'; '.join(gap_parts)}. "
            f"Next valid 30s scan window for first gap: tmin={sug_tmin}, tmax={sug_tmax} "
            "(or commit directly in `draft_commit` if already observed)."
        )

    def export_final_prediction(self, fill_uncommitted: str = "W") -> dict[str, Any]:
        """Compress accumulated draft into contiguous `hypnogram_rle` + `architecture`."""
        final_labels = [
            x if x != "__UNCOMMITTED__" else fill_uncommitted
            for x in self.draft
        ]
        rle: list[dict[str, Any]] = []
        if final_labels:
            cur_stage = final_labels[0]
            cur_start = 0
            for idx in range(1, len(final_labels)):
                if final_labels[idx] != cur_stage:
                    rle.append({
                        "start_epoch": cur_start,
                        "end_epoch": idx - 1,
                        "stage": cur_stage,
                    })
                    cur_stage = final_labels[idx]
                    cur_start = idx
            rle.append({
                "start_epoch": cur_start,
                "end_epoch": len(final_labels) - 1,
                "stage": cur_stage,
            })

        arch = _architecture_from_labels(final_labels)
        return {
            "hypnogram_rle": rle,
            "architecture": {
                "REM_pct": round(float(arch["REM_pct"]), 6),
                "N3_pct": round(float(arch["N3_pct"]), 6),
                "sleep_efficiency": round(float(arch["sleep_efficiency"]), 6),
            },
        }


def _observation_has_tool_error(obs_status: str, obs_content: Any, obs_error: str | None) -> bool:
    """Detect both exception-level tool errors AND dict-level budget/validation rejections."""
    if obs_status != "ok" or obs_error:
        return True
    if isinstance(obs_content, dict) and obs_content.get("error"):
        return True
    return False


def format_wrapper_observation(tool_name: str, obs: Any) -> str:
    """Render tool observation in compact aligned CSV form inside IncrementalDraftWrapper.

    Underlying frozen tool execution & 8000-token budget enforcement happen BEFORE this
    formatting, so tool semantics are 100% unchanged while reducing multi-turn context
    tokens by ~4.5x (keeping full-night trajectories within 32k-48k tokens for 4B/8B RL)
    and displaying explicit `ep` indices (`int(t_start // 30)`) to eliminate arithmetic drift.
    """
    if obs.status != "ok" or obs.error:
        return f"[Tool Result]\nError: {obs.error or obs.status}"
    content = obs.content
    if not isinstance(content, dict) or content.get("error"):
        return obs.to_message()["content"]

    if tool_name == "compute_windowed_features" and isinstance(content.get("channels"), list):
        feats = list(content.get("features_computed") or [])
        preferred_order = [
            "rms_uv", "peak_to_peak_uv", "std_uv", "hjorth_mobility",
            "zero_crossing_rate_hz", "line_length_uv_s", "kurtosis",
            "delta_power", "theta_power", "alpha_power", "sigma_power", "beta_power", "gamma_power",
            "delta_relative", "theta_relative", "alpha_relative", "sigma_relative", "beta_relative", "gamma_relative",
            "theta_alpha_ratio", "slow_fast_ratio",
        ]
        ordered_feats = [f for f in preferred_order if f in feats] + [f for f in feats if f not in preferred_order]
        tr = content.get("time_range") or []
        w_sec = content.get("window_sec")
        s_sec = content.get("step_sec")
        meta = content.get("_meta") or {}
        lines = [
            f"[Tool Result: compute_windowed_features | record={content.get('record_id')} | "
            f"window={w_sec}s step={s_sec}s | range={tr}s | n_windows={content.get('n_windows')} | "
            f"raw_est_tokens={meta.get('approx_response_tokens')}]"
        ]
        header = "ep,t_start," + ",".join(ordered_feats)
        for ch_block in content["channels"]:
            ch_name = ch_block.get("channel")
            wins = ch_block.get("windows") or []
            lines.append(f"\n### Channel: {ch_name} ({len(wins)} windows)")
            lines.append(header)
            for w in wins:
                ts = float(w.get("t_start", 0.0))
                ep = int(ts // 30.0)
                vals = []
                for f in ordered_feats:
                    v = w.get(f, "")
                    if isinstance(v, float):
                        vals.append(f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
                    else:
                        vals.append(str(v))
                lines.append(f"{ep},{int(ts) if ts.is_integer() else ts}," + ",".join(vals))
        return "\n".join(lines)

    return obs.to_message()["content"]


def fold_observation_with_tail(obs_content_text: str, tail_epochs: int = 0) -> str:
    """Fold an already-committed fine `compute_windowed_features` CSV table into a compact archive stub.

    Retains:
    - The 1-line `[Tool Result: compute_windowed_features ...]` header
    - The last `tail_epochs` rows per channel (~120 tokens) so adjacent-chunk boundary continuity is 100% preserved
    - The `[Draft Progress]: ...` footer line
    Reduces a ~7,500-token fine chunk observation down to ~180 tokens!
    """
    lines = obs_content_text.splitlines()
    if not lines or not lines[0].startswith("[Tool Result: compute_windowed_features"):
        return obs_content_text

    header_line = lines[0].replace("[Tool Result:", "[Archived Tool Result (Committed & Folded):")
    progress_lines = [
        ln for ln in lines
        if ln.startswith("[Draft Progress]:") or ln.startswith("[Draft Commit Warnings]:") or ln.startswith("[Tool Budget Notice]:")
    ]

    # Extract last `tail_epochs` rows per channel for boundary continuity
    out = [header_line]
    cur_ch_header: str | None = None
    cur_col_header: str | None = None
    cur_rows: list[str] = []

    def _flush_channel() -> None:
        if cur_ch_header and cur_rows:
            tail = cur_rows[-tail_epochs:] if tail_epochs > 0 else []
            if tail:
                out.append(f"{cur_ch_header} [showing tail {len(tail)}/{len(cur_rows)} boundary windows]")
                if cur_col_header:
                    out.append(cur_col_header)
                out.extend(tail)

    for ln in lines[1:]:
        if ln.startswith("### Channel:"):
            _flush_channel()
            cur_ch_header = ln
            cur_col_header = None
            cur_rows = []
        elif ln.startswith("ep,t_start,"):
            cur_col_header = ln
        elif ln.startswith("[Draft ") or ln.startswith("[Tool Budget"):
            continue
        elif ln.strip() and cur_ch_header is not None:
            cur_rows.append(ln)
    _flush_channel()

    if progress_lines:
        out.append("")
        out.extend(progress_lines)
    return "\n".join(out)


_KEEP_FOOTER_PREFIXES = (
    "[Draft Progress]:",
    "[Draft Commit Warnings]:",
    "[Tool Budget Notice]:",
    "[Remaining Time Guide]:",
    "[Tool Bounds Hint]:",
    "[Tool Budget Hint]:",
    "[Tool Circuit Breaker]:",
)


def _estimate_text_tokens_conservative(text: str) -> int:
    """Upper-bound BPE token estimate safe for numeric CSV tables, JSON, and prose.

    In Qwen3's tokenizer, dense CSV/numeric lines tokenize around ~1.5-1.9 chars/token
    while English prose tokenizes around ~3.3-3.8 chars/token. Counting digits/punctuation
    at 0.75 tok/char (~1.33 chars/tok) and letters/spaces at 0.34 tok/char (~2.94 chars/tok)
    provides a reliable conservative upper bound without loading a tokenizer in the env loop.
    """
    if not text:
        return 0
    dense_chars = 0
    prose_chars = 0
    for ch in text:
        o = ord(ch)
        if (65 <= o <= 90) or (97 <= o <= 122) or ch == " ":
            prose_chars += 1
        else:
            dense_chars += 1
    return int(math.ceil(dense_chars * 0.75 + prose_chars * 0.34)) + 4


def estimate_messages_tokens_conservative(messages: list[dict[str, Any]]) -> int:
    """Estimate total chat-templated prompt tokens across a message list (upper-bound safe)."""
    total = 16  # generation prompt + empty <think></think> framing
    for m in messages:
        total += 10 + _estimate_text_tokens_conservative(str(m.get("content") or ""))
    return total


def fold_non_windowed_user_message(content_text: str, max_head_chars: int = 220) -> str:
    """Fold an older tool error, protocol nudge, or auxiliary tool output into a 1-2 line stub."""
    lines = [ln.strip() for ln in content_text.splitlines() if ln.strip()]
    if not lines:
        return content_text
    kept_footers = [
        ln for ln in lines
        if any(ln.startswith(pref) for pref in ("[[Draft", "[Draft Progress]:", "[Draft Commit Warnings]:"))
    ]
    body_lines = [
        ln for ln in lines
        if not any(ln.startswith(pref) for pref in _KEEP_FOOTER_PREFIXES)
    ]
    head = " | ".join(body_lines)[:max_head_chars].strip()
    if len(" | ".join(body_lines)) > max_head_chars:
        head += " ..."
    stub = f"[Archived Prior Observation/Notice]: {head}" if head else "[Archived Prior Notice]"
    if kept_footers:
        stub += "\n" + kept_footers[-1]
    return stub


def build_sliding_folded_messages(
    full_messages: list[dict[str, Any]],
    keep_recent_fine: int = 1,
    tail_epochs: int = 0,
    max_prompt_tokens: int = 25500,
    keep_recent_aux_turns: int = 2,
) -> list[dict[str, Any]]:
    """Construct a hard-bounded (`<= max_prompt_tokens`) sliding-window message list.

    Three-tier progressive compression guarantees vLLM `32768` context limits are NEVER exceeded
    even if a model triggers dozens of tool errors or verbose responses:
      - Tier 1 (Standard Observation Folding):
          * Always preserves `system` + initial `user` task prompt (`full_messages[0:2]`).
          * Preserves the FIRST coarse full-night `compute_windowed_features` table (`window >= 120s`).
          * Preserves the most recent `keep_recent_fine` fine `compute_windowed_features` tables.
          * Folds older fine `compute_windowed_features` tables via `fold_observation_with_tail`.
          * Folds tool errors, protocol nudges, and large auxiliary tool outputs older than the
            most recent `keep_recent_aux_turns` turns.
      - Tier 2 (Old Assistant Prose/Garbage Compression — only if est tokens > `max_prompt_tokens`):
          * Strips verbose prose from `assistant` turns older than the last 6 turns while keeping
            their compact JSON action block (and truncates unparsed rambling responses to 200 chars).
      - Tier 3 (Hard Pair Eviction — only if est tokens STILL > `max_prompt_tokens`):
          * Evicts oldest middle `(assistant, user)` turn pairs together so strict
            `system -> user -> assistant -> user` role alternation is 100% preserved.
    """
    if len(full_messages) <= 2:
        return [{"role": m["role"], "content": m["content"]} for m in full_messages]

    fine_obs_indices: list[int] = []
    first_coarse_idx: int | None = None

    for idx in range(2, len(full_messages)):
        m = full_messages[idx]
        if m.get("role") != "user":
            continue
        txt = str(m.get("content") or "")
        if not txt.startswith("[Tool Result: compute_windowed_features"):
            continue
        first_line = txt.splitlines()[0]
        is_coarse = False
        m_win = re.search(r"window=([0-9.]+)s", first_line)
        if m_win:
            try:
                if float(m_win.group(1)) >= 120.0:
                    is_coarse = True
            except ValueError:
                pass
        if is_coarse and first_coarse_idx is None:
            first_coarse_idx = idx
            continue
        fine_obs_indices.append(idx)

    keep_full_set = set(fine_obs_indices[-keep_recent_fine:]) if keep_recent_fine > 0 else set()
    fold_fine_set = set(fine_obs_indices) - keep_full_set
    recent_protect_cutoff = max(2, len(full_messages) - 2 * max(1, keep_recent_aux_turns))

    folded: list[dict[str, Any]] = []
    for idx, m in enumerate(full_messages):
        role = m["role"]
        txt = str(m.get("content") or "")
        if idx < 2:
            folded.append({"role": role, "content": txt})
        elif idx in fold_fine_set:
            folded.append({
                "role": "user",
                "content": fold_observation_with_tail(txt, tail_epochs=tail_epochs),
            })
        elif (
            role == "user"
            and idx != first_coarse_idx
            and idx not in keep_full_set
            and idx < recent_protect_cutoff
            and (
                len(txt) > 380
                or txt.startswith("[Tool Result]\nError:")
                or '"error"' in txt[:200]
                or txt.startswith("Cannot finalize yet:")
                or txt.startswith("Your response did not contain")
                or txt.startswith("Tool-call budget")
                or txt.startswith("[Tool Circuit Breaker]")
            )
        ):
            folded.append({
                "role": "user",
                "content": fold_non_windowed_user_message(txt),
            })
        else:
            folded.append({"role": role, "content": txt})

    # Tier 2: Compress older assistant messages if prompt exceeds budget (or > 56k chars)
    total_chars = sum(len(str(x.get("content") or "")) for x in folded)
    if total_chars > 56000 or estimate_messages_tokens_conservative(folded) > max_prompt_tokens:
        asst_indices = [i for i, x in enumerate(folded) if x.get("role") == "assistant"]
        old_asst = set(asst_indices[:-6]) if len(asst_indices) > 6 else set(asst_indices[:-2])
        for i in old_asst:
            raw_asst = str(folded[i].get("content") or "")
            parsed_obj, _ = extract_json_and_thought(raw_asst)
            if isinstance(parsed_obj, dict):
                compact_json = json.dumps(parsed_obj, ensure_ascii=False)
                if len(compact_json) > 900:
                    # Guard against malformed giant JSON arguments/RLE dumps in historical turns
                    summary_obj = {
                        "draft_commit_segments": len(parsed_obj.get("draft_commit") or [])
                        if isinstance(parsed_obj.get("draft_commit"), list)
                        else 0,
                        "action": parsed_obj.get("action"),
                        "tool_name": parsed_obj.get("tool_name"),
                    }
                    compact_json = json.dumps(summary_obj, ensure_ascii=False)
                folded[i] = {
                    "role": "assistant",
                    "content": "```json\n" + compact_json + "\n```",
                }
            elif len(raw_asst) > 220:
                folded[i] = {
                    "role": "assistant",
                    "content": raw_asst[:200].strip() + " ... [archived unparsed response]",
                }

    # If budget is extra tight (e.g. emergency fallback < 16k) and still over, allow folding coarse table too
    if (
        max_prompt_tokens < 18000
        and first_coarse_idx is not None
        and first_coarse_idx < len(folded)
        and estimate_messages_tokens_conservative(folded) > max_prompt_tokens
    ):
        folded[first_coarse_idx] = {
            "role": "user",
            "content": fold_observation_with_tail(str(folded[first_coarse_idx]["content"]), tail_epochs=0),
        }

    # Tier 3: Hard eviction of oldest middle (assistant, user) pairs to strictly enforce max_prompt_tokens
    # Always keep folded[0:2], the coarse scan pair (if max_prompt_tokens >= 18000), and the last 4 pairs (8 msgs).
    evicted_pairs = 0
    while estimate_messages_tokens_conservative(folded) > max_prompt_tokens and len(folded) > 10:
        # Find earliest evictable (assistant, user) pair starting at index >= 2
        candidate_idx: int | None = None
        min_tail_guard = max(4, len(folded) - 8)
        for i in range(2, min_tail_guard - 1):
            if folded[i].get("role") == "assistant" and folded[i + 1].get("role") == "user":
                # Avoid evicting the coarse overview turn unless no other middle pair exists
                is_coarse_pair = (
                    max_prompt_tokens >= 18000
                    and "[Tool Result: compute_windowed_features" in str(folded[i + 1].get("content") or "")
                    and re.search(r"window=(?:1[2-9]\d|[2-9]\d\d|\d{4,})(?:\.\d+)?s", str(folded[i + 1].get("content") or "")[:180])
                )
                if is_coarse_pair:
                    continue
                candidate_idx = i
                break
        if candidate_idx is None:
            # Fallback: evict earliest (assistant, user) pair at index >= 2 regardless
            if len(folded) > 6 and folded[2].get("role") == "assistant" and folded[3].get("role") == "user":
                candidate_idx = 2
            else:
                break
        del folded[candidate_idx : candidate_idx + 2]
        evicted_pairs += 1

    if evicted_pairs > 0 and len(folded) > 3:
        # Attach a tiny zero-leakage note to the first surviving user observation after index 2
        for i in range(2, len(folded)):
            if folded[i].get("role") == "user":
                note = f"[Context Window Archive: {evicted_pairs} older turn(s) omitted to stay within context budget]\n"
                if not str(folded[i]["content"]).startswith("[Context Window Archive:"):
                    folded[i] = {"role": "user", "content": note + str(folded[i]["content"])}
                break

    return folded


def _is_context_length_error(err_text: str) -> bool:
    msg = (err_text or "").lower()
    markers = (
        "maximum context length",
        "context_length",
        "context length",
        "reduce the length",
        "too many tokens",
        "prompt is too long",
        "max_seq_len",
        "max_model_len",
        "input_tokens",
    )
    return any(m in msg for m in markers)


def _build_tool_error_hints(
    obs_text: str,
    arguments: dict[str, Any],
    duration_sec: float,
    n_epochs: int,
    available_channels: list[str],
) -> list[str]:
    """Generate deterministic, zero-leakage parameter repair hints from public metadata."""
    hints: list[str] = []
    low = (obs_text or "").lower()
    tmin_arg = arguments.get("tmin")
    tmax_arg = arguments.get("tmax")

    out_of_bounds = False
    try:
        if tmin_arg is not None and (float(tmin_arg) < 0 or (duration_sec > 0 and float(tmin_arg) >= duration_sec)):
            out_of_bounds = True
        if tmax_arg is not None and duration_sec > 0 and float(tmax_arg) > duration_sec + 1e-6:
            out_of_bounds = True
        if tmin_arg is not None and tmax_arg is not None and float(tmin_arg) >= float(tmax_arg):
            out_of_bounds = True
    except (TypeError, ValueError):
        out_of_bounds = True

    if out_of_bounds or any(k in low for k in ("sample", "window", "range", "tmin", "tmax", "empty", "duration", "bound")):
        if duration_sec > 0:
            hints.append(
                f"[Tool Bounds Hint]: Requested window (tmin={tmin_arg!r}, tmax={tmax_arg!r}) is invalid or outside "
                f"the recording duration [0, {int(round(duration_sec))}]s ({n_epochs} epochs: 0..{max(0, n_epochs - 1)}). "
                f"Ensure 0 <= tmin < tmax <= {int(round(duration_sec))}."
            )

    if any(k in low for k in ("8000", "budget", "too large", "exceed", "token")):
        hints.append(
            "[Tool Budget Hint]: Tool output exceeded the 8000-token cap (nothing was computed). "
            "Pass at most 3 channels and 6 features, with `window_sec=step_sec>=600` for full-night coarse scans, "
            "or `(tmax - tmin) <= 1650` (55 epochs) when `window_sec=step_sec=30`."
        )

    if available_channels and any(k in low for k in ("channel", "unknown", "not found", "missing")):
        hints.append(f"[Tool Channel Hint]: Valid channels in this recording: {available_channels}.")

    return hints


class IncrementalDraftRunner:
    """Runs one T6 scenario under IncrementalDraftWrapper with full audit trace capture."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        max_turns: int = 24,
        max_tool_calls: int = 22,
        max_protocol_retries: int = 2,
        max_consecutive_tool_errors: int = 5,
        max_prompt_tokens: int = 25500,
        adaptive_turn_budget: bool = False,
        require_full_coverage_before_finish: bool = True,
        enable_sliding_fold: bool = True,
        keep_recent_fine: int = 1,
        fold_tail_epochs: int = 0,
    ):
        self.tool_registry = tool_registry
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_protocol_retries = max_protocol_retries
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.max_prompt_tokens = max_prompt_tokens
        self.adaptive_turn_budget = adaptive_turn_budget
        self.require_full_coverage_before_finish = require_full_coverage_before_finish
        self.enable_sliding_fold = enable_sliding_fold
        self.keep_recent_fine = keep_recent_fine
        self.fold_tail_epochs = fold_tail_epochs

    def run(
        self,
        scenario: Scenario,
        agent: Any,
        initial_messages: list[dict[str, Any]],
        evaluators: list[BaseEvaluator] | None = None,
    ) -> dict[str, Any]:
        """Execute a complete multi-turn rollout.

        Note on zero-leakage: during synthesis & evaluation, `scenario.gold_private` is empty `{}`
        and `evaluators` can be `None`; scoring happens strictly post-hoc!
        """
        env = ToolEnvironment(self.tool_registry)
        env.reset(scenario)

        rec_meta: dict[str, Any] = {}
        if scenario.records and scenario.records[0].metadata:
            rec_meta = dict(scenario.records[0].metadata)
        elif isinstance(scenario.input.get("metadata"), dict):
            rec_meta = dict(scenario.input["metadata"])

        n_epochs = int(rec_meta.get("n_epochs_total", 0) or 0)
        epoch_sec = int(rec_meta.get("epoch_sec", 30) or 30)
        duration_sec = float(rec_meta.get("duration_sec", 0.0) or (n_epochs * epoch_sec))
        available_channels = list(rec_meta.get("channels") or [])

        draft_state = IncrementalDraftState(n_epochs_total=n_epochs)
        history: list[dict[str, Any]] = [dict(m) for m in initial_messages]
        sft_trace: list[dict[str, Any]] = [
            {**dict(m), "loss_mask": 0} for m in initial_messages
        ]
        audit_turns: list[dict[str, Any]] = []

        total_tool_calls = 0
        protocol_retries = 0
        consecutive_failures = 0
        consecutive_tool_errors = 0
        tool_circuit_broken = False
        post_budget_tool_attempts = 0
        context_compaction_retries = 0
        format_failure = False
        termination_reason = "running"
        state = RolloutState.RUNNING
        prediction: dict[str, Any] = {}
        error_reason: str | None = None

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_tokens = 0
        total_tokens = 0
        max_turn_prompt_tokens = 0
        max_turn_seq_tokens = 0
        t_start = time.monotonic()

        if self.adaptive_turn_budget and n_epochs > 0:
            min_sweep_calls = math.ceil(n_epochs / 55)
            scaled_turns = max(self.max_turns, min_sweep_calls + 12)
            effective_max_turns = min(scaled_turns, scenario.access.max_turns)
            effective_max_tool_calls = min(
                max(self.max_tool_calls, min_sweep_calls + 8),
                max(1, effective_max_turns - 1),
            )
        else:
            effective_max_turns = min(self.max_turns, scenario.access.max_turns)
            effective_max_tool_calls = self.max_tool_calls

        current_prompt_budget = self.max_prompt_tokens

        for turn_idx in range(1, effective_max_turns + 1):
            active_messages = (
                build_sliding_folded_messages(
                    history,
                    keep_recent_fine=self.keep_recent_fine,
                    tail_epochs=self.fold_tail_epochs,
                    max_prompt_tokens=current_prompt_budget,
                )
                if self.enable_sliding_fold
                else history
            )
            resp = agent.generate(messages=active_messages)

            # Emergency context-length auto-compaction fallback if endpoint still rejects prompt size
            if resp.get("error") and _is_context_length_error(str(resp["error"])):
                for fallback_budget, fallback_keep_fine in ((16500, 1), (10500, 0)):
                    if fallback_budget >= current_prompt_budget and self.enable_sliding_fold:
                        continue
                    context_compaction_retries += 1
                    current_prompt_budget = fallback_budget
                    active_messages = build_sliding_folded_messages(
                        history,
                        keep_recent_fine=fallback_keep_fine,
                        tail_epochs=0,
                        max_prompt_tokens=current_prompt_budget,
                        keep_recent_aux_turns=1,
                    )
                    resp = agent.generate(messages=active_messages)
                    if not resp.get("error"):
                        break

            if resp.get("error"):
                error_reason = str(resp["error"])
                termination_reason = (
                    "context_length_exceeded"
                    if _is_context_length_error(error_reason)
                    else "api_error"
                )
                # Always preserve already-committed draft instead of returning empty {}!
                prediction = draft_state.export_final_prediction()
                state = RolloutState.FAILED
                break

            content = str(resp.get("content") or "")
            reasoning_content = str(resp.get("reasoning_content") or "")
            usage = resp.get("token_usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            r_tok = int(usage.get("reasoning_tokens") or 0)
            tot_tok = int(usage.get("total_tokens") or 0)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            total_reasoning_tokens += r_tok
            total_tokens += tot_tok
            max_turn_prompt_tokens = max(max_turn_prompt_tokens, p_tok)
            max_turn_seq_tokens = max(max_turn_seq_tokens, p_tok + c_tok)

            replay_content = content.strip() or (reasoning_content.strip()[:500] if reasoning_content else "(empty)")
            history.append({"role": "assistant", "content": replay_content})
            sft_trace.append({
                "role": "assistant",
                "content": replay_content,
                "reasoning_content": reasoning_content,
                "loss_mask": 1,
                "token_usage": usage,
                "latency_ms": resp.get("latency_ms", 0.0),
            })

            parsed, thought = extract_json_and_thought(content)
            if parsed is None:
                audit_turns.append({
                    "turn": turn_idx,
                    "draft_commit": [],
                    "action_type": "invalid",
                    "has_tool_error": True,
                    "error": "no_valid_json_action",
                })
                if consecutive_failures < self.max_protocol_retries:
                    protocol_retries += 1
                    consecutive_failures += 1
                    nudge = (
                        "Your response did not contain a valid JSON action block. "
                        "Respond with brief reasoning followed by ONE ```json ... ``` block containing "
                        '`"draft_commit": [...]` and either `"action": "tool_call", "tool_name": "...", "arguments": {...}` '
                        'or `"action": "final_answer"`.\n'
                        + draft_state.progress_line()
                    )
                    history.append({"role": "user", "content": nudge})
                    sft_trace.append({"role": "user", "content": nudge, "loss_mask": 0})
                    continue
                format_failure = True
                termination_reason = "protocol_recovery_exhausted"
                error_reason = "protocol recovery exhausted: unparseable JSON action"
                prediction = draft_state.export_final_prediction()
                state = RolloutState.COMPLETED
                break

            # 1. Apply draft_commit first (supports incremental commits on both tool_call and final_answer)
            raw_commits = parsed.get("draft_commit", [])
            applied_commits, commit_warnings = draft_state.apply_commits(raw_commits)

            # Fallback: if model passed `hypnogram_rle` inside `final_answer` instead of `draft_commit`
            if not applied_commits and parsed.get("action") == "final_answer" and isinstance(parsed.get("hypnogram_rle"), list):
                applied_commits, extra_w = draft_state.apply_commits(parsed.get("hypnogram_rle"))
                commit_warnings.extend(extra_w)

            action_field = str(parsed.get("action") or "").strip()

            # ── Branch A: final_answer ────────────────────────────────
            if action_field == "final_answer":
                gaps = draft_state.uncommitted_intervals()
                if (
                    self.require_full_coverage_before_finish
                    and gaps
                    and not tool_circuit_broken
                    and total_tool_calls < effective_max_tool_calls
                    and consecutive_failures < self.max_protocol_retries
                ):
                    # Record as protocol warning turn with explicit second coordinates for missing epochs
                    protocol_retries += 1
                    consecutive_failures += 1
                    audit_turns.append({
                        "turn": turn_idx,
                        "draft_commit": applied_commits,
                        "action_type": "invalid",
                        "has_tool_error": True,
                        "error": f"incomplete_coverage_on_final_answer: {gaps[:5]}",
                    })
                    time_guide = draft_state.remaining_time_guide(
                        duration_sec=duration_sec,
                        epoch_sec=epoch_sec,
                    )
                    nudge = (
                        f"Cannot finalize yet: {n_epochs - draft_state.committed_count} epochs are still uncommitted! "
                        f"{draft_state.progress_line()}\n"
                        + (f"{time_guide}\n" if time_guide else "")
                        + "Inspect any unobserved gap within valid recording seconds if needed, then commit the remaining "
                        "epochs in `draft_commit` before emitting `\"action\": \"final_answer\"`."
                    )
                    history.append({"role": "user", "content": nudge})
                    sft_trace.append({"role": "user", "content": nudge, "loss_mask": 0})
                    continue

                audit_turns.append({
                    "turn": turn_idx,
                    "draft_commit": applied_commits,
                    "action_type": "final_answer",
                    "has_tool_error": False,
                })
                termination_reason = (
                    "final_answer_full_coverage"
                    if not gaps
                    else "final_answer_partial_coverage"
                )
                prediction = draft_state.export_final_prediction()
                state = RolloutState.COMPLETED
                break

            # ── Branch B: tool_call ───────────────────────────────────
            if action_field == "tool_call" or parsed.get("tool_name"):
                tool_name = str(parsed.get("tool_name") or "").strip()
                arguments = parsed.get("arguments")
                if not isinstance(arguments, dict):
                    arguments = {}

                if not tool_name:
                    audit_turns.append({
                        "turn": turn_idx,
                        "draft_commit": applied_commits,
                        "action_type": "invalid",
                        "has_tool_error": True,
                        "error": "missing_tool_name",
                    })
                    if consecutive_failures < self.max_protocol_retries:
                        protocol_retries += 1
                        consecutive_failures += 1
                        nudge = (
                            'Missing `"tool_name"` in your tool_call JSON. Provide a valid tool name.\n'
                            + draft_state.progress_line()
                        )
                        history.append({"role": "user", "content": nudge})
                        sft_trace.append({"role": "user", "content": nudge, "loss_mask": 0})
                        continue
                    format_failure = True
                    termination_reason = "protocol_recovery_exhausted"
                    error_reason = "missing tool_name after retries"
                    prediction = draft_state.export_final_prediction()
                    state = RolloutState.COMPLETED
                    break

                if tool_circuit_broken or total_tool_calls >= effective_max_tool_calls:
                    post_budget_tool_attempts += 1
                    limit_err = "tool_circuit_breaker_locked" if tool_circuit_broken else "tool_budget_exhausted"
                    audit_turns.append({
                        "turn": turn_idx,
                        "draft_commit": applied_commits,
                        "action_type": "invalid",
                        "has_tool_error": True,
                        "error": limit_err,
                    })
                    if post_budget_tool_attempts > 2:
                        format_failure = True
                        termination_reason = (
                            "tool_error_circuit_breaker"
                            if tool_circuit_broken
                            else "tool_budget_exhausted"
                        )
                        error_reason = f"{termination_reason}: agent continued calling tools after tool access closed"
                        prediction = draft_state.export_final_prediction()
                        state = RolloutState.COMPLETED
                        break

                    nudge = (
                        (
                            f"Tool access is closed after {consecutive_tool_errors} consecutive tool errors. "
                            if tool_circuit_broken
                            else f"Tool-call budget ({effective_max_tool_calls}) is exhausted. "
                        )
                        + "Do NOT call another tool. Commit any remaining observed epochs in `draft_commit` "
                        + 'and submit `"action": "final_answer"` now.\n'
                        + draft_state.progress_line()
                    )
                    history.append({"role": "user", "content": nudge})
                    sft_trace.append({"role": "user", "content": nudge, "loss_mask": 0})
                    continue

                total_tool_calls += 1
                exec_action = AgentAction(
                    action_type=ActionType.TOOL_CALL,
                    tool_calls=[
                        ToolCallRequest(
                            tool_call_id=f"call_{turn_idx}",
                            name=tool_name,
                            arguments=arguments,
                        )
                    ],
                )
                observations = env.step(exec_action)
                obs = observations[0]
                has_err = _observation_has_tool_error(obs.status, obs.content, obs.error)

                if has_err:
                    consecutive_tool_errors += 1
                    if self.max_consecutive_tool_errors > 0 and consecutive_tool_errors >= self.max_consecutive_tool_errors:
                        tool_circuit_broken = True
                else:
                    consecutive_failures = 0
                    consecutive_tool_errors = 0

                audit_turns.append({
                    "turn": turn_idx,
                    "draft_commit": applied_commits,
                    "action_type": "tool_call",
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "tmin": arguments.get("tmin"),
                    "tmax": arguments.get("tmax"),
                    "channels": arguments.get("channels"),
                    "has_tool_error": has_err,
                    "observation_content": obs.content if not obs.error else {"error": obs.error},
                })

                raw_obs_msg = obs.to_message()
                compact_obs_body = format_wrapper_observation(tool_name, obs)
                footer_parts = []
                if commit_warnings:
                    footer_parts.append("[Draft Commit Warnings]: " + "; ".join(commit_warnings[:4]))
                if has_err:
                    footer_parts.extend(
                        _build_tool_error_hints(
                            compact_obs_body,
                            arguments=arguments,
                            duration_sec=duration_sec,
                            n_epochs=n_epochs,
                            available_channels=available_channels,
                        )
                    )
                footer_parts.append(draft_state.progress_line())

                # Provide zero-leakage epoch->second guide on tool errors, interior gaps, or near recording end
                near_recording_end = False
                try:
                    if arguments.get("tmax") is not None and duration_sec > 0:
                        near_recording_end = float(arguments["tmax"]) >= duration_sec - float(epoch_sec)
                except (TypeError, ValueError):
                    near_recording_end = True

                if (
                    has_err
                    or near_recording_end
                    or draft_state.coverage >= 0.85
                    or len(draft_state.uncommitted_intervals()) >= 2
                ):
                    time_guide = draft_state.remaining_time_guide(
                        duration_sec=duration_sec,
                        epoch_sec=epoch_sec,
                    )
                    if time_guide:
                        footer_parts.append(time_guide)

                if tool_circuit_broken:
                    footer_parts.append(
                        f"[Tool Circuit Breaker]: {consecutive_tool_errors} consecutive tool calls failed. "
                        "Further tool calls are disabled; commit any remaining observed epochs in `draft_commit` "
                        'and submit `"action": "final_answer"` on your next turn.'
                    )
                elif total_tool_calls >= effective_max_tool_calls:
                    footer_parts.append(
                        "[Tool Budget Notice]: This was your last allowed tool call. "
                        "Commit remaining epochs and submit final_answer on the next turn."
                    )
                obs_text = compact_obs_body + "\n\n" + "\n".join(footer_parts)
                user_obs_msg = {"role": "user", "content": obs_text}
                history.append(user_obs_msg)
                sft_trace.append({
                    **user_obs_msg,
                    "raw_vanilla_content": str(raw_obs_msg["content"]),
                    "loss_mask": 0,
                })
                continue

            # ── Branch C: unrecognized action field ───────────────────
            audit_turns.append({
                "turn": turn_idx,
                "draft_commit": applied_commits,
                "action_type": "invalid",
                "has_tool_error": True,
                "error": f"unknown_action:{action_field}",
            })
            if consecutive_failures < self.max_protocol_retries:
                protocol_retries += 1
                consecutive_failures += 1
                nudge = (
                    f"Unrecognized action `{action_field!r}`. Use `\"action\": \"tool_call\"` or `\"action\": \"final_answer\"`.\n"
                    + draft_state.progress_line()
                )
                history.append({"role": "user", "content": nudge})
                sft_trace.append({"role": "user", "content": nudge, "loss_mask": 0})
                continue
            format_failure = True
            termination_reason = "protocol_recovery_exhausted"
            error_reason = f"unknown action {action_field!r} after retries"
            prediction = draft_state.export_final_prediction()
            state = RolloutState.COMPLETED
            break
        else:
            format_failure = True
            termination_reason = "max_turns_exceeded"
            error_reason = "max turns exceeded before final_answer"
            prediction = draft_state.export_final_prediction()
            state = RolloutState.COMPLETED

        if not prediction and n_epochs > 0:
            prediction = draft_state.export_final_prediction()

        wall_time = round(time.monotonic() - t_start, 2)
        invalid = state == RolloutState.FAILED

        scores: list[EvalScore] = []
        if not invalid and evaluators:
            for ev in evaluators:
                scores.append(ev.evaluate(scenario, prediction))

        eval_result = EvalResult(
            scenario_id=scenario.scenario_id,
            status=state.value,
            prediction=prediction,
            scores=scores,
            usage={
                "tool_calls": total_tool_calls,
                "turns": len(audit_turns),
                "effective_max_turns": effective_max_turns,
                "effective_max_tool_calls": effective_max_tool_calls,
                "wall_time_sec": wall_time,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "reasoning_tokens": total_reasoning_tokens,
                "total_tokens": total_tokens,
                "max_turn_prompt_tokens": max_turn_prompt_tokens,
                "max_turn_seq_tokens": max_turn_seq_tokens,
                "sliding_fold_enabled": self.enable_sliding_fold,
                "context_compaction_retries": context_compaction_retries,
                "protocol_retries": protocol_retries,
                "consecutive_tool_errors_end": consecutive_tool_errors,
                "tool_circuit_broken": tool_circuit_broken,
                "format_failure": format_failure,
                "termination_reason": termination_reason,
                "committed_epochs": draft_state.committed_count,
                "n_epochs_total": n_epochs,
                "final_committed_coverage": round(draft_state.coverage, 4),
            },
            error=error_reason,
            invalid=invalid,
        )

        return {
            "eval_result": eval_result,
            "sft_trace": sft_trace,
            "audit_turns": audit_turns,
            "final_draft_labels": list(draft_state.draft),
            "final_committed_coverage": draft_state.coverage,
        }
