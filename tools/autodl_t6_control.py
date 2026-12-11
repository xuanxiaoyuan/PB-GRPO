"""Run a command on the AutoDL instance used for the T6 evaluation."""
import os
import sys
import paramiko

class VerifyKey(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        if key.fingerprint != 'SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0':
            raise ValueError('SSH host key changed')

c = paramiko.SSHClient()
c.set_missing_host_key_policy(VerifyKey())
c.connect('connect.westc.seetacloud.com', port=32307, username='root', password=os.environ['AUTODL_TASK_PASSWORD'], timeout=30, allow_agent=False, look_for_keys=False)
_, out, err = c.exec_command(sys.argv[1], timeout=120)
print(out.read().decode(errors='replace'), end='')
print(err.read().decode(errors='replace'), end='', file=sys.stderr)
status = out.channel.recv_exit_status()
c.close()
sys.exit(status)
