"""Download and convert PhysioNet HMC Sleep Staging 1.1 into EEGAgentBench T6 scenarios.

Strict data-hygiene guarantees:
1. Scoring files (`SNxxx_sleepscoring.txt`) are stored exclusively under
   `data/hmc/private_scoring/` and gold labels are written ONLY to
   `data/hmc/answer_keys/hmc_{train,val}.jsonl`.
2. Signal EDF files live in `data/hmc/edf/SNxxx.edf`. Scenario files
   (`data/hmc/scenarios/hmc_{train,val}.jsonl`) and runtime mappings
   (`data/hmc/runtime/hmc_{train,val}.jsonl`) contain ZERO gold labels,
   ZERO label counts, and ZERO architecture ground truth.
3. Deterministic 130 Train / 21 Val split (seed=42) over the 151 HMC nights.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import random
import threading
import time
from pathlib import Path
from typing import Any

import requests

import pb_grpo  # noqa: F401 - ensures EEGAgentBenchmark is on sys.path
from eeg_agent_bench.tasks.t6_sleep.schema import T6_SLEEP_OUTPUT_SCHEMA
from eeg_agent_bench.tools.catalog import ALL_ANALYSIS_TOOLS

PHYSIONET_BASE = "https://physionet.org/files/hmc-sleep-staging/1.1"
AASM_LABELS = ("W", "N1", "N2", "N3", "REM")
EPOCH_SEC = 30
STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage N1": "N1",
    "Sleep stage N2": "N2",
    "Sleep stage N3": "N3",
    "Sleep stage R": "REM",
    "Sleep stage REM": "REM",
}

_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_hmc_index(hmc_root: Path) -> tuple[list[str], dict[str, str]]:
    """Fetch RECORDS and SHA256SUMS.txt from PhysioNet (cached locally)."""
    hmc_root.mkdir(parents=True, exist_ok=True)
    records_path = hmc_root / "RECORDS"
    sha_path = hmc_root / "SHA256SUMS.txt"

    session = requests.Session()
    if not records_path.exists():
        resp = session.get(f"{PHYSIONET_BASE}/RECORDS", timeout=30)
        resp.raise_for_status()
        records_path.write_text(resp.text, encoding="utf-8")

    if not sha_path.exists():
        resp = session.get(f"{PHYSIONET_BASE}/SHA256SUMS.txt", timeout=30)
        resp.raise_for_status()
        sha_path.write_text(resp.text, encoding="utf-8")

    record_ids: list[str] = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        # e.g. "recordings/SN001.edf" -> "SN001"
        stem = Path(line).stem
        record_ids.append(stem)
    record_ids = sorted(set(record_ids))

    sha_map: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sha_map[parts[1]] = parts[0]

    return record_ids, sha_map


def build_or_load_split(
    hmc_root: Path,
    record_ids: list[str],
    n_train: int = 130,
    seed: int = 42,
) -> dict[str, Any]:
    """Create or load the frozen 130 Train / 21 Val split manifest."""
    split_path = hmc_root / "split_manifest.json"
    if split_path.exists():
        return json.loads(split_path.read_text(encoding="utf-8"))

    ordered = sorted(record_ids)
    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)
    train_ids = sorted(shuffled[:n_train])
    val_ids = sorted(shuffled[n_train:])

    manifest = {
        "dataset": "HMC-Sleep-Staging-1.1",
        "seed": seed,
        "total_records": len(ordered),
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "train_record_ids": train_ids,
        "val_record_ids": val_ids,
    }
    split_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_file_resumable(
    rel_url_path: str,
    dest: Path,
    expected_sha256: str | None = None,
    chunk_mb: int = 16,
    max_attempts: int = 15,
) -> str:
    """Download a single file from PhysioNet with HTTP Range resume & SHA256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None or _sha256_file(dest) == expected_sha256:
            return "cached"
        _log(f"[WARN] SHA256 mismatch on existing {dest.name}, re-downloading...")
        dest.unlink()

    url = f"{PHYSIONET_BASE}/{rel_url_path}"
    part = dest.with_name(dest.name + ".part")
    chunk_bytes = chunk_mb * 1024 * 1024

    for attempt in range(max_attempts):
        try:
            session = requests.Session()
            session.trust_env = (attempt % 3 != 2)

            head = session.head(url, timeout=20, allow_redirects=True)
            head.raise_for_status()
            total_size = int(head.headers.get("Content-Length", "0"))

            offset = part.stat().st_size if part.exists() else 0
            if total_size > 0 and offset > total_size:
                part.unlink()
                offset = 0

            while total_size == 0 or offset < total_size:
                headers = {}
                if total_size > 0:
                    end_byte = min(offset + chunk_bytes, total_size) - 1
                    headers["Range"] = f"bytes={offset}-{end_byte}"
                with session.get(url, headers=headers, stream=True, timeout=(15, 45)) as resp:
                    resp.raise_for_status()
                    is_partial = resp.status_code == 206 and offset > 0
                    mode = "ab" if is_partial else "wb"
                    if not is_partial:
                        offset = 0
                    with part.open(mode) as out:
                        for buf in resp.iter_content(256 * 1024):
                            if buf:
                                out.write(buf)
                                offset += len(buf)
                if total_size == 0:
                    break

            if expected_sha256 is not None:
                actual_sha = _sha256_file(part)
                if actual_sha != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA256 mismatch for {dest.name}: {actual_sha} != {expected_sha256}"
                    )
            part.replace(dest)
            return "downloaded"
        except Exception as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(f"Failed downloading {rel_url_path}: {exc}") from exc
            time.sleep(min(2 ** min(attempt, 4), 15))
    return "failed"


def parse_hmc_scoring_txt(txt_path: Path) -> list[str]:
    """Parse an HMC `SNxxx_sleepscoring.txt` file into contiguous 30s AASM labels."""
    content = txt_path.read_text(encoding="utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(content), skipinitialspace=True)
    epoch_map: dict[int, str] = {}

    for row in reader:
        ann = (row.get("Annotation") or "").strip()
        if ann not in STAGE_MAP:
            continue
        dur = float(row.get("Duration") or 0.0)
        onset = float(row.get("Recording onset") or 0.0)
        n_ep = max(1, int(round(dur / EPOCH_SEC)))
        start_ep = int(round(onset / EPOCH_SEC))
        stage = STAGE_MAP[ann]
        for offset in range(n_ep):
            epoch_map[start_ep + offset] = stage

    if not epoch_map:
        raise ValueError(f"No valid AASM stage rows found in {txt_path}")

    max_ep = max(epoch_map.keys())
    # Fill any tiny internal missing epoch conservatively with 'W'
    return [epoch_map.get(i, "W") for i in range(max_ep + 1)]


def build_hmc_scenario_and_gold(
    rec_id: str,
    anon_index: int,
    edf_path: Path,
    scoring_path: Path,
    split_name: str,
    workspace_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build (public_scenario_dict, runtime_dict, answer_key_dict) for one HMC recording."""
    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    eeg_channels = [c for c in ch_names if c.upper().startswith("EEG")]
    if not eeg_channels:
        eeg_channels = [
            c for c in ch_names
            if not any(k in c.upper() for k in ("EOG", "EMG", "ECG", "EKG"))
        ]

    epoch_labels = parse_hmc_scoring_txt(scoring_path)
    max_edf_epochs = int(raw.n_times // int(round(sfreq * EPOCH_SEC)))
    if len(epoch_labels) > max_edf_epochs and max_edf_epochs > 0:
        epoch_labels = epoch_labels[:max_edf_epochs]

    n_epochs = len(epoch_labels)
    scored_duration_sec = float(n_epochs * EPOCH_SEC)
    scored_n_samples = int(round(scored_duration_sec * sfreq))
    raw_duration_sec = round(float(raw.n_times / sfreq), 2)

    anon_record_id = f"EEG_{anon_index:04d}"
    scenario_id = f"hmc_sleep_{rec_id.lower()}"

    metadata = {
        "sampling_rate": sfreq,
        "n_channels": len(ch_names),
        "channels": ch_names,
        "eeg_channels": eeg_channels,
        "n_samples": scored_n_samples,
        "raw_file_duration_sec": raw_duration_sec,
        "duration_sec": scored_duration_sec,
        "epoch_sec": EPOCH_SEC,
        "n_epochs_total": n_epochs,
        "source": "HMC",
    }

    duration_h = scored_duration_sec / 3600.0
    clinical_context = (
        f"Whole-night hospital polysomnography, recording duration ~{duration_h:.1f} hours "
        f"({int(scored_duration_sec)} s scored range [0, {int(scored_duration_sec)}] s), "
        f"{n_epochs} epochs of {EPOCH_SEC} s each (AASM 5-class scoring required)."
    )
    question = (
        f"Score this whole-night PSG in {EPOCH_SEC}-second epochs using AASM 5-class "
        f"labels (W / N1 / N2 / N3 / REM). Cover all {n_epochs} epochs "
        f"(epochs 0..{n_epochs - 1}, corresponding to [0, {int(scored_duration_sec)}] s) "
        f"and report REM_pct, N3_pct, and sleep_efficiency for the full recording."
    )

    scenario_dict = {
        "scenario_id": scenario_id,
        "task_id": "T6",
        "task_name": "sleep_staging",
        "dataset": "HMC-Sleep",
        "dataset_version": "1.1",
        "records": [
            {
                "record_id": anon_record_id,
                "role": "target",
                "metadata": metadata,
            }
        ],
        "subjects": [],
        "input": {
            "clinical_context": clinical_context,
            "question": question,
            "metadata": metadata,
        },
        "access": {
            "mode": "metadata_with_tools",
            "allowed_tools": list(ALL_ANALYSIS_TOOLS),
            "forward_only": False,
            "max_turns": 40,
        },
        "expected_output_schema": T6_SLEEP_OUTPUT_SCHEMA,
        "evaluator": {
            "primary": "macro_f1",
            "secondary": ["cohen_kappa"],
        },
        "release": {
            "split": split_name,
            "include_gold_in_release": False,
        },
    }

    rel_edf = edf_path.resolve().relative_to(workspace_root.resolve()).as_posix()
    runtime_dict = {
        "scenario_id": scenario_id,
        "records": [
            {
                "record_id": anon_record_id,
                "data_path": rel_edf,
            }
        ],
    }

    counts = {lbl: sum(1 for x in epoch_labels if x == lbl) for lbl in AASM_LABELS}
    rem_pct = counts["REM"] / n_epochs if n_epochs else 0.0
    n3_pct = counts["N3"] / n_epochs if n_epochs else 0.0
    sleep_eff = sum(counts[s] for s in ("N1", "N2", "N3", "REM")) / n_epochs if n_epochs else 0.0

    answer_key_dict = {
        "scenario_id": scenario_id,
        "gold": {
            "label": "sleep_session",
            "epoch_labels_aasm": epoch_labels,
            "epoch_label_counts_aasm": counts,
            "n_epochs_total": n_epochs,
            "architecture": {
                "REM_pct": float(rem_pct),
                "N3_pct": float(n3_pct),
                "sleep_efficiency": float(sleep_eff),
            },
            "aasm_labels": list(AASM_LABELS),
        },
    }

    return scenario_dict, runtime_dict, answer_key_dict


def prepare_hmc_dataset(
    workspace_root: Path,
    split: str = "train",
    max_records: int | None = None,
    workers: int = 6,
) -> dict[str, Any]:
    """Download HMC scoring + EDF files and build JSONL scenario/runtime/answer_key files."""
    hmc_root = workspace_root / "data" / "hmc"
    scoring_dir = hmc_root / "private_scoring"
    edf_dir = hmc_root / "edf"
    scenarios_dir = hmc_root / "scenarios"
    runtime_dir = hmc_root / "runtime"
    answer_keys_dir = hmc_root / "answer_keys"

    for d in (scoring_dir, edf_dir, scenarios_dir, runtime_dir, answer_keys_dir):
        d.mkdir(parents=True, exist_ok=True)

    record_ids, sha_map = fetch_hmc_index(hmc_root)
    split_manifest = build_or_load_split(hmc_root, record_ids, n_train=130, seed=42)

    # 1. Always download all 151 tiny scoring txt files (~6 MB total) so splits are fully indexed.
    _log(f"[HMC] Ensuring all {len(record_ids)} private sleepscoring.txt files are downloaded...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(workers, 4))) as pool:
        futs = {
            pool.submit(
                download_file_resumable,
                f"recordings/{rid}_sleepscoring.txt",
                scoring_dir / f"{rid}_sleepscoring.txt",
                sha_map.get(f"recordings/{rid}_sleepscoring.txt"),
            ): rid
            for rid in record_ids
        }
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # 2. Determine target EDFs to download now
    target_splits: list[tuple[str, list[str]]] = []
    if split in ("train", "all"):
        ids = list(split_manifest["train_record_ids"])
        if max_records is not None:
            ids = ids[:max_records]
        target_splits.append(("train", ids))
    if split in ("val", "all"):
        ids = list(split_manifest["val_record_ids"])
        if max_records is not None and split == "val":
            ids = ids[:max_records]
        target_splits.append(("val", ids))

    all_target_ids = [rid for _, ids in target_splits for rid in ids]
    _log(f"[HMC] Downloading/verifying {len(all_target_ids)} EDF files with {workers} workers...")

    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                download_file_resumable,
                f"recordings/{rid}.edf",
                edf_dir / f"{rid}.edf",
                sha_map.get(f"recordings/{rid}.edf"),
            ): rid
            for rid in all_target_ids
        }
        for fut in concurrent.futures.as_completed(futs):
            rid = futs[fut]
            status = fut.result()
            done_count += 1
            _log(f"  [{done_count}/{len(all_target_ids)}] {rid}.edf -> {status}")

    # 3. Rebuild JSONL files for all downloaded EDFs in each split
    global_index_map = {rid: idx + 1 for idx, rid in enumerate(sorted(record_ids))}
    summary: dict[str, Any] = {}

    for sp_name in ("train", "val"):
        sp_ids = split_manifest[f"{sp_name}_record_ids"]
        avail_ids = [
            rid for rid in sp_ids
            if (edf_dir / f"{rid}.edf").exists() and (scoring_dir / f"{rid}_sleepscoring.txt").exists()
        ]
        if not avail_ids:
            continue

        scen_rows, run_rows, key_rows = [], [], []
        for rid in avail_ids:
            s_dict, r_dict, k_dict = build_hmc_scenario_and_gold(
                rec_id=rid,
                anon_index=global_index_map[rid],
                edf_path=edf_dir / f"{rid}.edf",
                scoring_path=scoring_dir / f"{rid}_sleepscoring.txt",
                split_name=sp_name,
                workspace_root=workspace_root,
            )
            scen_rows.append(s_dict)
            run_rows.append(r_dict)
            key_rows.append(k_dict)

        scen_file = scenarios_dir / f"hmc_{sp_name}.jsonl"
        run_file = runtime_dir / f"hmc_{sp_name}.jsonl"
        key_file = answer_keys_dir / f"hmc_{sp_name}.jsonl"

        scen_file.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in scen_rows) + "\n",
            encoding="utf-8",
        )
        run_file.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in run_rows) + "\n",
            encoding="utf-8",
        )
        key_file.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in key_rows) + "\n",
            encoding="utf-8",
        )
        summary[sp_name] = {
            "available_records": len(avail_ids),
            "total_split_records": len(sp_ids),
            "scenarios_path": str(scen_file),
            "runtime_path": str(run_file),
            "answer_keys_path": str(key_file),
        }
        _log(
            f"[HMC] Built hmc_{sp_name}.jsonl with {len(avail_ids)}/{len(sp_ids)} scenarios."
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and prepare HMC Sleep Staging 1.1")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--split", choices=["train", "val", "all"], default="train")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    summary = prepare_hmc_dataset(
        workspace_root=args.workspace_root,
        split=args.split,
        max_records=args.max_records,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
