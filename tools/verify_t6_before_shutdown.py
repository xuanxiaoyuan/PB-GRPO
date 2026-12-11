"""Verify both full T6 runs produced a result for every scenario."""
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

root = Path('/root/autodl-tmp')
project = root / 'PB-GRPO'
scenarios = root / 'EEGAgentBenchmark/benchmark/scenarios/T6.jsonl'
ids = {json.loads(line)['scenario_id'] for line in scenarios.read_text(encoding='utf-8').splitlines() if line.strip()}
if len(ids) != 197:
    raise RuntimeError(f'Expected 197 unique T6 scenarios, found {len(ids)}')
report = {'verified_at': datetime.now().isoformat(timespec='seconds'), 'expected': len(ids), 'models': {}}
for kind in ('sft', 'base'):
    out = project / 'outputs' / f't6_{kind}_harness_retest'
    summary = json.loads((out / 'eval_summary.json').read_text(encoding='utf-8'))
    if summary.get('n_scenarios') != len(ids) or summary.get('model') != f'qwen3-4b-{kind}':
        raise RuntimeError(f'{kind} summary is incomplete or references the wrong model')
    statuses = Counter()
    for sid in sorted(ids):
        record = json.loads((out / 'trajectories' / f'{sid}.json').read_text(encoding='utf-8'))
        if record.get('scenario_id') != sid or 'official_metrics' not in record:
            raise RuntimeError(f'{kind} invalid result for {sid}')
        statuses[record.get('termination_reason', 'unknown')] += 1
    report['models'][kind] = {'n_scenarios': summary['n_scenarios'], 'termination_reasons': dict(statuses)}
path = project / 'outputs' / 't6_full_before_shutdown.json'
with path.open('w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
    f.flush()
    os.fsync(f.fileno())
print(json.dumps(report, ensure_ascii=False), flush=True)
