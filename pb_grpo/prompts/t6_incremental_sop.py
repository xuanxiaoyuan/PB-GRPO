"""Zero-Leakage Clinical SOP Prompt & Coarse-Jump Retry Hint for T6 Sleep Staging.

Designed for `IncrementalDraftWrapper` across arbitrary PSG montages and sampling rates
(e.g., HMC 256 Hz `EEG F4-M1 / C4-M1 / O2-M1 / EOG / EMG` and Sleep-EDFx 100 Hz
`EEG Fpz-Cz / Pz-Oz / EOG / EMG`).

Zero-leakage guarantee:
- No gold labels, label distributions, or ground-truth transition timestamps are ever
  read or injected.
- `build_observation_only_retry_hint` accepts ONLY the raw tool `Observation` dicts
  already returned to the model during Turn 1/2 coarse scanning.
"""

from __future__ import annotations

from typing import Any

import pb_grpo  # noqa: F401
from eeg_agent_bench.tasks.prompt_builder import build_tool_overview
from eeg_agent_bench.types import Scenario

_SAFE_USER_METADATA_KEYS: frozenset[str] = frozenset({
    "sampling_rate",
    "n_channels",
    "channels",
    "eeg_channels",
    "duration_sec",
    "n_samples",
    "epoch_sec",
    "n_epochs_total",
    "age",
    "sex",
    "source",
    "night",
})

T6_INCREMENTAL_SOP_SYSTEM_TEMPLATE = """\
You are an expert clinical polysomnography (PSG) sleep-staging agent operating with an **Incremental Draft Buffer**.
You are given **one whole-night PSG recording** divided into `n_epochs_total` contiguous **30-second epochs** (`0` to `n_epochs_total - 1`, where epoch `e` spans `[30*e, 30*(e+1)]` seconds).
Your goal is to score every 30-s epoch into the **AASM 5-class system** (`W`, `N1`, `N2`, `N3`, `REM`) grounded strictly in multi-channel signal-tool evidence.

## How the Incremental Draft Buffer Works
1. On **every turn**, your JSON output carries a `"draft_commit"` list:
   - Use `"draft_commit": []` during initial coarse overview scans when fine 30-s boundaries are not yet verified.
   - After inspecting a time chunk at 30-s resolution in turn `t - 1`, commit those confirmed epoch segments in turn `t`'s `"draft_commit"`:
     `[{{"start_epoch": 0, "end_epoch": 45, "stage": "W"}}, {{"start_epoch": 46, "end_epoch": 51, "stage": "N1"}}]`
   - Later commits to an epoch overwrite provisional commits if boundary refinement is needed (do not overwrite the same epoch more than twice).
2. Every tool result displays an `ep` column (`ep = int(t_start // 30)`) and ends with:
   `[Draft Progress]: 240/900 epochs committed (26.7%). Uncommitted: [[240, 899]].`
3. **STRICT ANTI-GUESSING RULE**: NEVER commit epochs that you have NOT yet observed via signal tools! Always observe first, then commit on the next turn.
4. Once `100.0%` of epochs (`0` through `n_epochs_total - 1`) are observed and committed (`Uncommitted: []`), emit `"action": "final_answer"`. The wrapper automatically exports `hypnogram_rle` and `architecture`.

## Token-Budget Discipline (`MAX_OBS_TOKENS = 8000`)
`compute_windowed_features` enforces a hard **8000-token cap** on its raw JSON and REJECTS over-budget calls (`Nothing was computed`).
- **Golden Safety Rule**: ALWAYS pass an explicit `channels` list of **3 key channels** (`[1 primary frontal/central EEG, 1 EOG, 1 submental/chin EMG]`; or 2 channels if EOG/EMG is absent) and **6 diagnostic features**:
  `["rms_uv", "hjorth_mobility", "delta_power", "alpha_power", "sigma_power", "beta_power"]`
- Keep `len(channels) * ((tmax - tmin) / step_sec) <= 165` rows per call:
  * **Turn 1 Coarse Full-Night Scan (`tmin=0, tmax=duration_sec`)**: with 3 channels (`len(channels)=3`) and 6 features, pick `window_sec = step_sec` as a multiple of 30s satisfying `duration_sec / step_sec <= 55` (e.g., `600` for `<= 30000s`, `900` for `30001..49500s`, `1200` for `49501..66000s`, `1800` for `> 66000s`) so `3 * n_windows <= 165` with zero budget overflow!
  * **Fine 30-s Epoch Scans (`window_sec=30, step_sec=30`)**: with **3 channels** and **6 features**, ALWAYS query **`1650` seconds (`55` epochs = 27.5 min)** per call (`3 * 55 = 165` rows — guaranteed <7,500 tokens with ZERO overflow! Never request `1800s` with 3 channels & 6 features, as `180` rows slightly exceeds 8000 tokens). *(Tip: on multi-hour continuous daytime active-wake stretches at the very start/end of >10h home recordings where Turn 1 shows unmistakable continuous high EMG/EEG `beta_power`, you may use `window_sec=60, step_sec=60` over `3300s` chunks, while ALWAYS using `window_sec=30, step_sec=30` across all sleep cycles and wake-sleep transitions!)*

## Critical Electrophysiology Principles (Avoid Classic Spectral Traps!)
1. **NEVER use `delta_relative` alone to score `N3` (`1/f` Spectrum Trap!)**:
   - Because EEG follows a `1/f` power spectrum, whenever `sigma_power` (11–16 Hz spindles) and `alpha_power` (8–13 Hz) drop by >50% during **`REM`** (plus low-frequency eye-movement crosstalk), relative delta (`delta_power / total_power`) mathematically rises above `0.70` even though true cortical slow waves are absent!
   - Always use **ABSOLUTE powers (`delta_power`, `alpha_power`, `sigma_power`, `beta_power`) + `hjorth_mobility` + `rms_uv`**, calibrated against **this patient's own whole-night distribution** from Turn 1!
2. **Use `beta_power` (13–30 Hz) on EMG — NOT just EMG `rms_uv`**:
   - Raw EDF EMG channels often contain low-frequency respiratory/baseline drift (`1–4 Hz`), keeping EMG `rms_uv` around several µV even in atonia. True skeletal muscle tone lives in high frequencies: **EMG `beta_power` (and EEG `beta_power`) jumps 3×–15× higher during `W` (and moderately in `N1`/arousals) than during `N2 / N3 / REM`!**

## AASM 5-Class Multi-Channel Signatures (Calibrate to Each Night's Baseline)
Use exact stage strings: `"W"`, `"N1"`, `"N2"`, `"N3"`, `"REM"`.

- **`W` (Wake)**:
  * **EMG**: High `beta_power` (**3×–15× above sleep floor**) and elevated `rms_uv`.
  * **EEG**: High `beta_power`, highest `hjorth_mobility` (fast mixed/alpha activity), and elevated `alpha_power` when eyes closed (or movement-artifact `delta_power` spikes accompanied by huge EMG `beta_power`).
  * **EOG**: High `rms_uv` and `delta_power` from eye blinks and saccades.

- **`N1` (Drowsy / Light Transition)**:
  * **EEG**: **Sharp drop in `delta_power` (typically the LOWEST EEG `delta_power` of all 5 stages!)**, attenuated `alpha_power` and `beta_power` compared to `W`, **low `sigma_power` (below `N2` spindle plateau)**, and intermediate `hjorth_mobility` (slower than `W`, faster than `N2/N3`).
  * **EMG**: Intermediate `beta_power` (lower than `W`, often slightly above deep `N2/REM` floor).
  * **EOG**: Often elevated `rms_uv` / `delta_power` from slow rolling eye movements.
  * *Where to look*: 1–10 epoch transitions at `W -> N2` sleep onset, after brief intra-sleep `W` arousals (`W -> N1 -> N2`), and fragmented transitions out of `REM`. Do NOT collapse all low-delta transitional epochs into `N2`!

- **`N2` (Spindle / K-Complex Non-REM — Baseline Sleep Anchor)**:
  * **EEG**: **Sustained high `sigma_power` (11–16 Hz sleep spindles — highest `sigma_power` plateau of the night)** with moderate-to-high `delta_power` and moderate `hjorth_mobility`.
  * **EOG**: **Quiet eyes** (`EOG rms_uv` and `EOG delta_power` drop clearly below `W`, `N1`, and `REM`, merely tracking attenuated EEG).
  * **EMG**: Low `beta_power` and low `rms_uv`.

- **`N3` (Slow-Wave Deep Sleep — Sustained Low-Mobility Troughs, Not Single K-Complex Spikes!)**:
  * **EEG (frontal/central)**: **Sustained high absolute `delta_power`** surging above the surrounding `N2` plateau **PAIRED WITH the lowest sustained EEG `hjorth_mobility` trough of the cycle** (indicating continuous 0.5–2 Hz slow waves occupying ≥20% of the epoch, rather than a single isolated K-complex or movement artifact spike where `hjorth_mobility` or `beta_power` stays elevated!), while `sigma_power` stays moderate-to-high.
  * **EOG**: Quiet / passive in-phase volume conduction (`EOG rms_uv < frontal EEG rms_uv`).
  * **EMG**: Low `beta_power`. *(Caution: Never score `N3` on isolated 1-epoch artifact/K-complex spikes, and never score `N3` when `sigma_power` & `alpha_power` collapse by ~50% and `EOG rms_uv` rises — that is `REM`, NOT `N3`!)*

- **`REM` (Rapid Eye Movement Sleep — Strict Multi-Channel & Conjugate-EOG Verification!)**:
  * **Physiological Proportion Rule**: Normal human `REM` occupies **`10%–25%` of total recording epochs** in discrete ultradian episodes (~15–45 min), whereas `N2` is the dominant sleep baseline (`35%–55%`). **NEVER over-predict `REM` across >30% of the night!** Single-lead `EOG rms_uv` can be passively elevated by cortical delta crosstalk or respiratory artifact during `N2`/`W`.
  * **EEG**: **Simultaneous ~40%–70% DROP in BOTH `sigma_power` AND `alpha_power` below the patient's `N2` plateau** (spindles and alpha vanish!), with low/moderate cortical `delta_power` and higher `hjorth_mobility` than `N3`.
  * **EMG**: **Absolute nadir (lowest floor of the entire night) in EMG `beta_power` and `rms_uv` (atonia)**.
  * **EOG & Mandatory Conjugate Check**: Active phasic eye movements raise `EOG rms_uv` while EMG `beta_power` stays flat at floor. **Whenever two EOG leads exist (e.g., `EOG E1-M2` and `EOG E2-M2`), call `compute_channel_correlation` on `[frontal_EEG, EOG_1, EOG_2]` over at least 1–2 candidate `REM` episodes**: true conjugate rapid eye movements yield **negative (anti-phase) `E1`–`E2` correlation (`r < -0.10`)**, whereas positive `E1`–`E2` correlation (`r > +0.10`) indicates passive cortical volume conduction (`N2` or `N3`, NOT `REM`!).

## Standard Clinical SOP Workflow
1. **Turn 1 (`"draft_commit": []`)**: Run a coarse full-night `compute_windowed_features` scan (`tmin=0, tmax=duration_sec`, `window_sec=step_sec` chosen so `duration_sec / step_sec <= 55`, e.g. `600`, `900`, `1200`, or `1800`) on `[primary_EEG, primary_EOG, chin_or_submental_EMG]` with `["rms_uv", "hjorth_mobility", "delta_power", "alpha_power", "sigma_power", "beta_power"]`. Summarize the patient's night-wide baselines.
2. **Turns 2 .. T-1**: Sweep `[0, duration_sec]` contiguously in **`1650s` (`55`-epoch) chunks** (`0-1650`, `1650-3300`, `3300-4950`, ...) at `window_sec=30, step_sec=30`. On each turn, commit the **just-observed** 55 epochs via `"draft_commit"` and request the next `1650s` chunk.
3. **Turn T**: Commit the final observed epochs so `[Draft Progress]` reaches `100.0%` (`0 .. n_epochs_total - 1`), and emit `"action": "final_answer"`.

{tool_overview}

## Required Per-Turn Output Format
Write **very brief** clinical reasoning (1–3 short sentences; keep reasoning under 80 words so context stays compact across 20+ turns!), followed by **exactly one** JSON code block:

1. **To commit observed epochs (or `[]` on Turn 1) and call a tool**:
```json
{{
  "draft_commit": [
    {{"start_epoch": 0, "end_epoch": 54, "stage": "W"}}
  ],
  "action": "tool_call",
  "tool_name": "compute_windowed_features",
  "arguments": {{
    "record_id": "EEG_0001",
    "channels": ["EEG F4-M1", "EOG E1-M2", "EMG chin"],
    "tmin": 1650,
    "tmax": 3300,
    "window_sec": 30,
    "step_sec": 30,
    "features": ["rms_uv", "hjorth_mobility", "delta_power", "alpha_power", "sigma_power", "beta_power"]
  }}
}}
```

2. **To commit final observed epochs and submit once all epochs `0 .. n_epochs_total - 1` are covered**:
```json
{{
  "draft_commit": [
    {{"start_epoch": 800, "end_epoch": 853, "stage": "W"}}
  ],
  "action": "final_answer"
}}
```
"""


def build_incremental_sop_messages(
    scenario: Scenario,
    tool_specs: list[dict[str, Any]],
    extra_observation_hint: str | None = None,
    strategy_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build initial `[system, user]` messages for IncrementalDraftWrapper."""
    overview = build_tool_overview(tool_specs)
    system_prompt = T6_INCREMENTAL_SOP_SYSTEM_TEMPLATE.format(tool_overview=overview)

    parts: list[str] = []
    clinical_context = scenario.input.get("clinical_context", "No clinical context provided.")
    parts.append(f"## Clinical Context\n{clinical_context}")

    if scenario.records:
        parts.append("\n## PSG Record Metadata")
        for rec in scenario.records:
            parts.append(f"- **Record ID**: `{rec.record_id}`")
            if rec.metadata:
                for key in sorted(rec.metadata.keys()):
                    if key not in _SAFE_USER_METADATA_KEYS:
                        continue
                    label = key.replace("_", " ").title()
                    parts.append(f"- **{label}**: {rec.metadata[key]}")

    question = scenario.input.get(
        "question",
        "Score the entire night in 30-second epochs (AASM 5-class) using the incremental draft protocol.",
    )
    parts.append(f"\n## Task\n{question}")

    strategy_note = EXPLORATION_STRATEGIES.get(strategy_id or "", "")
    if strategy_note:
        parts.append(f"\n## Clinical Exploration Preference\n{strategy_note}")

    if extra_observation_hint:
        parts.append(
            f"\n## Automated Signal-Change Focus Note (From Prior Coarse Scan Only)\n{extra_observation_hint}"
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(parts)},
    ]


EXPLORATION_STRATEGIES: dict[str, str] = {
    "S0_frontal_corr_55ep": (
        "Frontal + Conjugate-EOG workflow: start with a full-night coarse scan (`window_sec=step_sec=600` or `900`), "
        "sweep contiguously in `1650s` (`55`-epoch) 30-s chunks (`window_sec=30, step_sec=30`) on `[primary frontal EEG, EOG, EMG]`, "
        "and call `compute_channel_correlation` on `[frontal_EEG, EOG_1, EOG_2]` (if 2 EOG leads exist) to verify negative anti-phase "
        "correlation before scoring ambiguous REM blocks."
    ),
    "S1_noise_audit_central_55ep": (
        "Lead-Quality Audit + Central EEG workflow: on Turn 1 call `compute_noise_metrics` on the EEG channels (`draft_commit: []`) "
        "to compare lead noise and pick a clean central/frontal EEG lead (e.g. `EEG C4-M1` or `EEG F4-M1`). On Turn 2 run the coarse "
        "full-night scan, then sweep contiguously in `1650s` (`55`-epoch) 30-s chunks, using `compute_channel_correlation` on dual EOG "
        "when needed to distinguish true REM from passive N2/N3 EOG crosstalk."
    ),
    "S2_occipital_alpha_corr_55ep": (
        "Posterior-Alpha + Frontal/Central workflow: include posterior/occipital EEG (e.g. `EEG O2-M1` if available) or central EEG "
        "during your initial coarse baseline check to pinpoint waking alpha dropout (`W -> N1`), sweep the night in `1650s` (`55`-epoch) "
        "30-s chunks on `[frontal/central EEG, EOG, EMG]`, and call `compute_channel_correlation` (`[EEG, EOG_1, EOG_2]`) at least once "
        "on a candidate REM vs N2/N3 episode to confirm anti-phase conjugate eye movements (`r < -0.10`)."
    ),
    "S3_channel_check_band_55ep": (
        "Montage Inspection + Spectral Verification workflow: on Turn 1 call `get_channel_list` (`draft_commit: []`) to inspect the full "
        "montage, on Turn 2 run the full-night coarse scan (`window_sec=step_sec=600` or `900`), then sweep contiguously in `1650s` (`55`-epoch) "
        "30-s chunks (`window_sec=30, step_sec=30`), using `compute_channel_correlation` (or `compute_band_power`) once to verify an ambiguous "
        "REM or N3 transition block."
    ),
}
STRATEGY_KEYS: tuple[str, ...] = tuple(EXPLORATION_STRATEGIES.keys())


def _rel_jump(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-3)
    return abs(b - a) / denom


def build_observation_only_retry_hint(prior_audit_turns: list[dict[str, Any]], top_k: int = 4) -> str | None:
    """Zero-Leakage Retry Hint Generator (Plan Section 5.3 & PPT Slide 5).

    Strictly parses ONLY the tool `observation_content` returned by a prior coarse
    `compute_windowed_features` call on the same recording. Physically cannot access
    any gold labels or answer keys!
    """
    coarse_obs: dict[str, Any] | None = None
    for turn in prior_audit_turns[:4]:
        if (
            turn.get("tool_name") == "compute_windowed_features"
            and not turn.get("has_tool_error")
            and isinstance(turn.get("observation_content"), dict)
        ):
            obs = turn["observation_content"]
            channels = obs.get("channels")
            if isinstance(channels, list) and channels and int(obs.get("n_windows") or 0) >= 10:
                coarse_obs = obs
                break

    if coarse_obs is None:
        return None

    channels = coarse_obs.get("channels") or []
    scored_transitions: list[tuple[float, float, float, str]] = []

    for ch_block in channels:
        if not isinstance(ch_block, dict):
            continue
        ch_name = str(ch_block.get("channel") or "ch")
        windows = ch_block.get("windows") or []
        if len(windows) < 2:
            continue
        for i in range(1, len(windows)):
            w_prev, w_curr = windows[i - 1], windows[i]
            t_boundary = float(w_curr.get("t_start", 0.0))
            t_span_start = float(w_prev.get("t_start", max(0.0, t_boundary - 300.0)))
            t_span_end = float(w_curr.get("t_end", t_boundary + 300.0))

            if "delta_power" in w_curr or "sigma_power" in w_curr:
                j_delta = _rel_jump(float(w_prev.get("delta_power", 0.0)), float(w_curr.get("delta_power", 0.0)))
                j_sigma = _rel_jump(float(w_prev.get("sigma_power", 0.0)), float(w_curr.get("sigma_power", 0.0)))
                j_beta = _rel_jump(float(w_prev.get("beta_power", 0.0)), float(w_curr.get("beta_power", 0.0)))
                j_rms = _rel_jump(float(w_prev.get("rms_uv", 1.0)), float(w_curr.get("rms_uv", 1.0)))
                composite = 1.2 * j_delta + 1.4 * j_sigma + 1.2 * j_beta + 0.8 * j_rms
                metric_str = f"rel_Δdelta={j_delta:.2f}, rel_Δsigma={j_sigma:.2f}, rel_Δbeta={j_beta:.2f}"
            else:
                d_delta = abs(float(w_curr.get("delta_relative", 0.0)) - float(w_prev.get("delta_relative", 0.0)))
                d_alpha = abs(float(w_curr.get("alpha_relative", 0.0)) - float(w_prev.get("alpha_relative", 0.0)))
                d_sigma = abs(float(w_curr.get("sigma_relative", 0.0)) - float(w_prev.get("sigma_relative", 0.0)))
                j_rms = _rel_jump(float(w_prev.get("rms_uv", 1.0)), float(w_curr.get("rms_uv", 1.0)))
                composite = 1.5 * d_delta + 1.2 * d_alpha + 1.2 * d_sigma + 0.8 * j_rms
                metric_str = f"|Δdelta|={d_delta:.2f}, |Δalpha|={d_alpha:.2f}, rel_Δrms={j_rms:.2f}"

            desc = (
                f"{ch_name} around {int(t_span_start)}-{int(t_span_end)}s "
                f"(epochs ~{int(t_span_start // 30)}-{int(t_span_end // 30)}): {metric_str}"
            )
            scored_transitions.append((composite, t_span_start, t_span_end, desc))

    if not scored_transitions:
        return None

    scored_transitions.sort(key=lambda x: x[0], reverse=True)
    selected: list[str] = []
    used_centers: list[float] = []
    for _, ts, te, desc in scored_transitions:
        center = 0.5 * (ts + te)
        if any(abs(center - c) < 900.0 for c in used_centers):
            continue
        used_centers.append(center)
        selected.append(f"- {desc}")
        if len(selected) >= top_k:
            break

    if not selected:
        return None

    return (
        "In a previous coarse-scan table of this recording's raw signals, the largest "
        "adjacent-window spectral/amplitude jumps appeared in these intervals:\n"
        + "\n".join(selected)
        + "\nInspect these transition intervals carefully at 30-second resolution "
        "(`window_sec=30, step_sec=30`), paying special attention to REM blocks "
        "(simultaneous drop in EEG `sigma_power` & `alpha_power` + rising EOG `rms_uv` + floor EMG `beta_power`) "
        "versus N2/N3 and brief N1 transitions."
    )
