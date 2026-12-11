"""PB-GRPO package for whole-night sleep staging (EEGAgentBench-T6).

Provides:
- HMC dataset downloader & zero-leakage scenario builder (`pb_grpo.data`)
- IncrementalDraftWrapper (`pb_grpo.wrapper`)
- Observation-Backed Potential-Difference Process Reward & behavioral audit (`pb_grpo.reward`)
- Upgraded clinical SOP prompts & zero-leakage coarse-jump retry (`pb_grpo.prompts`)
- Qwen4-Max Bailian agent adapter (`pb_grpo.agents`)
- Multi-rollout rejection-sampling SFT trajectory synthesis pipeline (`pb_grpo.synthesis`)
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

def _resolve_benchmark_repo() -> Path:
    env_p = os.environ.get("EEG_AGENT_BENCHMARK_REPO") or os.environ.get("EEGAGENT_BENCHMARK_REPO")
    if env_p:
        return Path(env_p)
    ws_root = Path(__file__).resolve().parent.parent
    for candidate in (
        ws_root.parent / "EEGAgentBenchmark",
        ws_root.parent / "eegagent1" / "EEGAgentBenchmark",
        Path("/root/autodl-tmp/EEGAgentBenchmark"),
        Path(r"D:\learn\eegagent1\EEGAgentBenchmark"),
    ):
        if candidate.exists():
            return candidate
    return Path(r"D:\learn\eegagent1\EEGAgentBenchmark")


BENCHMARK_REPO = _resolve_benchmark_repo()
if BENCHMARK_REPO.exists() and str(BENCHMARK_REPO) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_REPO))

__all__ = ["BENCHMARK_REPO"]
