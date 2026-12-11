import os
import paramiko

class VerifyKey(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        if key.fingerprint != 'SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0':
            raise ValueError('SSH host key changed')

c = paramiko.SSHClient()
c.set_missing_host_key_policy(VerifyKey())
c.connect('connect.westc.seetacloud.com', port=32307, username='root', password=os.environ['AUTODL_TASK_PASSWORD'], timeout=30, allow_agent=False, look_for_keys=False)
backup = 'mkdir -p /root/autodl-tmp/harness_backup_20261210_1715 && cp /root/autodl-tmp/PB-GRPO/pb_grpo/__init__.py /root/autodl-tmp/harness_backup_20261210_1715/init.py && cp /root/autodl-tmp/PB-GRPO/pb_grpo/wrapper/incremental_draft.py /root/autodl-tmp/harness_backup_20261210_1715/incremental_draft.py && cp /root/autodl-tmp/PB-GRPO/eval_local_vllm.py /root/autodl-tmp/harness_backup_20261210_1715/eval_local_vllm.py'
_, out, err = c.exec_command(backup, timeout=30)
if out.channel.recv_exit_status():
    raise RuntimeError(err.read().decode())
sftp = c.open_sftp()
for local, remote in [
    ('pb_grpo/__init__.py', '/root/autodl-tmp/PB-GRPO/pb_grpo/__init__.py'),
    ('pb_grpo/wrapper/incremental_draft.py', '/root/autodl-tmp/PB-GRPO/pb_grpo/wrapper/incremental_draft.py'),
    ('eval_local_vllm.py', '/root/autodl-tmp/PB-GRPO/eval_local_vllm.py'),
    ('tools/prepare_t6_remote.py', '/root/autodl-tmp/prepare_t6_remote_v2.py'),
    ('tools/run_t6_harness_retest.sh', '/root/autodl-tmp/run_t6_harness_retest.sh'),
]:
    sftp.put(local, remote, confirm=True)
    print('Uploaded', remote, flush=True)
sftp.close()
check = '/root/autodl-tmp/t6-eval-venv/bin/python -m py_compile /root/autodl-tmp/PB-GRPO/pb_grpo/__init__.py /root/autodl-tmp/PB-GRPO/pb_grpo/wrapper/incremental_draft.py /root/autodl-tmp/PB-GRPO/eval_local_vllm.py'
_, out, err = c.exec_command(check, timeout=30)
if out.channel.recv_exit_status():
    raise RuntimeError(err.read().decode())
cmd = 'nohup /root/miniconda3/bin/python -u /root/autodl-tmp/prepare_t6_remote_v2.py > /root/autodl-tmp/t6_data_prepare_v2.log 2>&1 < /dev/null & echo data_pid=$!; nohup bash /root/autodl-tmp/run_t6_harness_retest.sh > /root/autodl-tmp/t6_harness_retest.log 2>&1 < /dev/null & echo retest_pid=$!'
_, out, err = c.exec_command(cmd, timeout=30)
print(out.read().decode(), err.read().decode(), flush=True)
c.close()
