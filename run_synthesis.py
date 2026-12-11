"""One-stop CLI entrypoint for HMC dataset preparation + Zero-Leakage <32k Folded SFT Synthesis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pb_grpo.agents.qwen_bailian_agent import BailianQwenConfig
from pb_grpo.data.prepare_hmc import prepare_hmc_dataset
from pb_grpo.synthesis.synthesize_sft import synthesize_trajectories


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


def main() -> int:
    ws_root = Path(__file__).resolve().parent
    _load_dotenv(ws_root)

    parser = argparse.ArgumentParser(description="PB-GRPO Step 1: <32k Folded SFT Trajectory Synthesis")
    parser.add_argument("--mode", choices=["smoke_fold", "pilot", "full"], default="full")
    parser.add_argument("--model", type=str, default="qwen4-max")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking-budget", type=int, default=640)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--rollouts-per-record", type=int, default=None)
    parser.add_argument("--start-record-idx", type=int, default=0)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--target-accepted", type=int, default=None)
    parser.add_argument("--budget-cny", type=float, default=175.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--no-fold", action="store_true")
    parser.add_argument("--keep-recent-fine", type=int, default=1)
    parser.add_argument("--fold-tail-epochs", type=int, default=0)
    parser.add_argument("--min-macro-f1", type=float, default=0.52)
    parser.add_argument("--min-cohen-kappa", type=float, default=0.40)
    parser.add_argument("--max-premature-rate", type=float, default=0.05)
    parser.add_argument("--max-turns", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, default=ws_root / "outputs/sft_hmc_qwen4max")
    args = parser.parse_args()

    if args.mode == "smoke_fold":
        start_idx = args.start_record_idx or 5  # SN006 (first uncached record!)
        max_records = args.max_records or 1
        rollouts_per_record = args.rollouts_per_record or 1
        split = "train"
    elif args.mode == "pilot":
        start_idx = args.start_record_idx
        max_records = args.max_records or 5
        rollouts_per_record = args.rollouts_per_record or 4
        split = "train"
    else:
        start_idx = args.start_record_idx
        max_records = args.max_records  # None = all 130 HMC-Train records
        rollouts_per_record = args.rollouts_per_record or 2
        split = "train"

    if not args.skip_download:
        prepare_hmc_dataset(
            workspace_root=ws_root,
            split=split,
            max_records=None if args.mode == "full" else (start_idx + (max_records or 5)),
            workers=args.download_workers,
        )

    cfg = BailianQwenConfig(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        enable_thinking=not args.disable_thinking,
        thinking_budget=None if args.disable_thinking else args.thinking_budget,
    )

    summary = synthesize_trajectories(
        scenarios_path=ws_root / "data/hmc/scenarios/hmc_train.jsonl",
        runtime_path=ws_root / "data/hmc/runtime/hmc_train.jsonl",
        answer_keys_path=ws_root / "data/hmc/answer_keys/hmc_train.jsonl",
        data_root=ws_root,
        output_dir=args.output_dir,
        agent_config=cfg,
        rollouts_per_record=rollouts_per_record,
        max_records=max_records,
        start_record_idx=start_idx,
        target_accepted=args.target_accepted,
        budget_cny=args.budget_cny,
        workers=args.workers,
        min_macro_f1=args.min_macro_f1,
        min_cohen_kappa=args.min_cohen_kappa,
        max_premature_rate=args.max_premature_rate,
        max_turns=args.max_turns,
        enable_sliding_fold=not args.no_fold,
        keep_recent_fine=args.keep_recent_fine,
        fold_tail_epochs=args.fold_tail_epochs,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
