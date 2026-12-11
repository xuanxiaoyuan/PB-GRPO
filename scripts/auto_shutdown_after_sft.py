#!/usr/bin/env python3
"""AutoDL GPU auto-shutdown watchdog for PB-GRPO SFT training.

Monitors the SFT wrapper process (`run_sft_autodl.sh`, covering both `llamafactory-cli train`
and `llamafactory-cli export` LoRA merge) as well as any `llamafactory-cli` process.
Once training + LoRA export completely finish, flushes disk buffers (`os.sync()`) and
invokes AutoDL's `/usr/bin/shutdown` after a 60-second grace window to stop GPU billing.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def find_llamafactory_pids() -> list[int]:
    pids: list[int] = []
    my_pid = os.getpid()
    proc = Path("/proc")
    if not proc.exists():
        return pids
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
        except OSError:
            continue
        if "llamafactory-cli" in cmd or "run_sft_autodl.sh" in cmd:
            pids.append(pid)
    return sorted(pids)


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    return Path(f"/proc/{pid}").exists()


def log_msg(log_path: Path, msg: str) -> None:
    line = f"[{now_str()}] {msg}\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-shutdown AutoDL container after SFT + merge finishes.")
    parser.add_argument("--watch-pid", type=int, default=None, help="Primary PID of run_sft_autodl.sh")
    parser.add_argument("--poll-sec", type=int, default=30, help="Polling interval in seconds")
    parser.add_argument("--grace-sec", type=int, default=60, help="Grace period before shutdown")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path("/root/autodl-tmp/PB-GRPO"),
        help="PB-GRPO project root on AutoDL",
    )
    args = parser.parse_args()

    log_path = args.project_dir / "outputs" / "auto_shutdown.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log_msg(
        log_path,
        f"Watchdog started (my_pid={os.getpid()}, watch_pid={args.watch_pid}, "
        f"poll={args.poll_sec}s, grace={args.grace_sec}s).",
    )

    last_heartbeat = 0.0
    while True:
        active_pids = find_llamafactory_pids()
        primary_up = pid_alive(args.watch_pid)

        if primary_up or active_pids:
            now_mono = time.monotonic()
            if now_mono - last_heartbeat >= 900:  # heartbeat every 15 min
                last_heartbeat = now_mono
                log_msg(
                    log_path,
                    f"SFT still active (watch_pid_alive={primary_up}, active_pids={active_pids}). Standing by.",
                )
            time.sleep(args.poll_sec)
            continue

        # Training & export appear finished; wait grace window and re-verify
        log_msg(
            log_path,
            f"All SFT / export processes exited. Waiting {args.grace_sec}s grace period and flushing disk...",
        )
        os.sync()
        time.sleep(args.grace_sec)

        recheck_pids = find_llamafactory_pids()
        if pid_alive(args.watch_pid) or recheck_pids:
            log_msg(log_path, f"Detected new active SFT process {recheck_pids} during grace window; resuming watch.")
            continue

        lora_dir = args.project_dir / "checkpoints" / "qwen3_4b_sft_lora"
        merged_dir = args.project_dir / "checkpoints" / "qwen3_4b_sft_merged"
        lora_items = sorted(p.name for p in lora_dir.iterdir()) if lora_dir.exists() else []
        merged_items = sorted(p.name for p in merged_dir.iterdir()) if merged_dir.exists() else []
        log_msg(log_path, f"Final LoRA dir files: {lora_items}")
        log_msg(log_path, f"Final Merged dir files: {merged_items}")
        log_msg(log_path, "Flushing filesystems and executing /usr/bin/shutdown now.")
        os.sync()

        subprocess.run(["/bin/bash", "/usr/bin/shutdown"], check=False)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
