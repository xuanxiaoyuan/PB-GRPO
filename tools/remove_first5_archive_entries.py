from pathlib import Path
import hashlib
import os
import tarfile

root = Path('outputs/t6_full_20261211')
archive = root / 't6_results_export_20261211.tar.gz'
temp = root / 't6_results_export_20261211.cleaned.tar.gz'
def trial_file(name):
    return name.endswith('/eval_summary_first5.json') or Path(name).name in {
        't6_base_five_harness_eval.log', 't6_sft_five_harness_eval.log'
    }
with tarfile.open(archive, 'r:gz') as original, tarfile.open(temp, 'w:gz') as cleaned:
    for member in original:
        if trial_file(member.name):
            print('Removed archived trial file:', member.name)
            continue
        source = original.extractfile(member) if member.isfile() else None
        cleaned.addfile(member, source)
with tarfile.open(temp, 'r:gz') as checked:
    assert not any(trial_file(member.name) for member in checked)
    assert sum(member.name.endswith('.json') and '/trajectories/' in member.name for member in checked) == 394
os.replace(temp, archive)
for name in ('t6_base_five_harness_eval.log', 't6_sft_five_harness_eval.log'):
    path = root / name
    if path.exists():
        path.unlink()
print('Updated archive SHA-256:', hashlib.sha256(archive.read_bytes()).hexdigest())
