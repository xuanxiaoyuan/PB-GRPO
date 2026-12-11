"""Download the T6 recordings listed in the benchmark manifest on AutoDL."""
import concurrent.futures
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path('/root/autodl-tmp')
MANIFEST = ROOT / 'EEGAgentBenchmark/benchmark/manifests/files.jsonl'
BASE = 'https://hf-mirror.com/datasets/whhhy123/EEGAgentBenchmark/resolve/7df779ac14573a61be9eb29c6ba2f84bc890c0d0/'
rows = [json.loads(line) for line in MANIFEST.read_text(encoding='utf-8').splitlines()]
rows = [row for row in rows if row.get('display_id') == 'T6']

def download(row):
    dest = ROOT / row['data_path']
    expected = row.get('size_bytes', 0)
    if dest.exists() and (not expected or dest.stat().st_size == expected):
        return row['scenario_id']
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(8):
        try:
            with requests.get(BASE + row['data_path'], timeout=(30, 180), stream=True) as response:
                response.raise_for_status()
                with part.open('wb') as out:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            out.write(block)
            if expected and part.stat().st_size != expected:
                raise ValueError(f'wrong size for {dest}')
            os.replace(part, dest)
            return row['scenario_id']
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))

print(f'Downloading {len(rows)} T6 recordings', flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for i, name in enumerate(pool.map(download, rows), 1):
        print(f'{i}/{len(rows)} {name}', flush=True)
print('T6 data ready', flush=True)
