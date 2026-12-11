import collections
import json
import statistics
from pathlib import Path

root = Path('outputs/t6_full_20261211/PB-GRPO/outputs')
groups = {}
for kind in ('base', 'sft'):
    records = [json.loads(p.read_text(encoding='utf8')) for p in (root / f't6_{kind}_harness_retest/trajectories').glob('*.json')]
    groups[kind] = {r['scenario_id']: r for r in records}
    print('\n', kind, 'n=', len(records))
    for term, rows in sorted(((key, [r for r in records if r['termination_reason'] == key]) for key in {r['termination_reason'] for r in records})):
        errs = collections.Counter(str(t.get('error', '')) for r in rows for t in r['audit_turns'] if t.get('has_tool_error'))
        print(term, 'n', len(rows), 'mean_cov', round(statistics.mean(r['committed_coverage'] for r in rows),3), 'mean_turns', round(statistics.mean(r['usage']['turns'] for r in rows),1), 'mean_tool_errors', round(statistics.mean(r['audit']['n_tool_errors'] for r in rows),1), 'circuit',sum(r['usage']['tool_circuit_broken'] for r in rows), 'top_errors', errs.most_common(5))
        print(' examples', [(r['scenario_id'],r['committed_coverage'],r['error'],r['usage']['turns'],r['usage']['effective_max_turns']) for r in rows[:3]])
    print('format_failure',sum(bool(r['usage']['format_failure']) for r in records),'context_retries',sum(r['usage']['context_compaction_retries'] for r in records))
    print('mean epochs full/partial', [(flag, round(statistics.mean(r['n_epochs_total'] for r in records if r['clean_full_coverage']==flag),1)) for flag in (True,False)])
    for flag in (True, False):
        group = [r for r in records if r['clean_full_coverage'] == flag]
        print('full=', flag, 'median epochs=', statistics.median(r['n_epochs_total'] for r in group),
              'near_turn_limit=', sum(r['usage']['turns'] >= r['usage']['effective_max_turns'] - 1 for r in group),
              'tool_limit=', sum(r['usage']['tool_calls'] >= r['usage']['effective_max_tool_calls'] for r in group),
              'circuit=', sum(r['usage']['tool_circuit_broken'] for r in group))
    error_types=collections.Counter((t.get('action_type'),t.get('tool_name'),str(t.get('error',''))[:100]) for r in records for t in r['audit_turns'] if t.get('has_tool_error'))
    print('error types',error_types.most_common(8))
cross=collections.Counter((groups['base'][sid]['clean_full_coverage'],groups['sft'][sid]['clean_full_coverage']) for sid in groups['base'].keys() & groups['sft'].keys())
print('\npaired full coverage base,sft',cross)
