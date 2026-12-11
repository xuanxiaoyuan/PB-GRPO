"""Upload T6 setup files and start preparation on the designated AutoDL instance."""
import os
import shlex
import paramiko

class VerifyKey(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        if key.fingerprint != 'SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0':
            raise ValueError('SSH host key changed')

c = paramiko.SSHClient()
c.set_missing_host_key_policy(VerifyKey())
c.connect('connect.westc.seetacloud.com', port=32307, username='root', password=os.environ['AUTODL_TASK_PASSWORD'], timeout=30, allow_agent=False, look_for_keys=False)
sftp = c.open_sftp()
for local, remote in [
    ('tools/t6_benchmark_bundle.tar.gz', '/root/autodl-tmp/t6_benchmark_bundle.tar.gz'),
    ('tools/prepare_t6_remote.py', '/root/autodl-tmp/prepare_t6_remote.py'),
    ('tools/setup_t6_remote.sh', '/root/autodl-tmp/setup_t6_remote.sh'),
    ('pb_grpo/__init__.py', '/root/autodl-tmp/PB-GRPO/pb_grpo/__init__.py'),
]:
    sftp.put(local, remote, confirm=True)
    print('Uploaded', remote, flush=True)
sftp.close()
_, out, err = c.exec_command('tar -xzf /root/autodl-tmp/t6_benchmark_bundle.tar.gz -C /root/autodl-tmp', timeout=30)
if out.channel.recv_exit_status():
    raise RuntimeError(err.read().decode())
cmd = "nohup /root/miniconda3/bin/python -u /root/autodl-tmp/prepare_t6_remote.py > /root/autodl-tmp/t6_data_prepare.log 2>&1 < /dev/null & echo data_pid=$!; nohup bash /root/autodl-tmp/setup_t6_remote.sh > /root/autodl-tmp/t6_env_prepare.log 2>&1 < /dev/null & echo env_pid=$!"
_, out, err = c.exec_command(cmd, timeout=30)
print(out.read().decode(), err.read().decode(), flush=True)
c.close()
