import hashlib
import os
import posixpath
from pathlib import Path
import paramiko

HOST = 'connect.westc.seetacloud.com'
FINGERPRINT = 'SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0'
REMOTE = '/root/autodl-tmp/PB-GRPO/checkpoints'
LOCAL = Path('checkpoints')

class VerifyKey(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        if key.fingerprint != FINGERPRINT:
            raise ValueError('SSH host key does not match the previously observed key')

client = paramiko.SSHClient()
client.set_missing_host_key_policy(VerifyKey())
client.connect(HOST, port=50430, username='root', password=os.environ['AUTODL_TASK_PASSWORD'], timeout=30, allow_agent=False, look_for_keys=False)
sftp = client.open_sftp()

def transfer(remote, local):
    local.mkdir(parents=True, exist_ok=True)
    import stat
    for item in sorted(sftp.listdir_attr(remote), key=lambda x: (stat.S_ISDIR(x.st_mode), x.filename)):
        src = posixpath.join(remote, item.filename)
        dst = local / item.filename
        if stat.S_ISDIR(item.st_mode):
            transfer(src, dst)
        elif stat.S_ISREG(item.st_mode):
            temp = dst.with_name(dst.name + '.part')
            if dst.exists():
                print(f'Already verified in this transfer: {dst}', flush=True)
                continue
            offset = temp.stat().st_size if temp.exists() else 0
            if offset > item.st_size:
                raise RuntimeError(f'Partial file is too large: {temp}')
            print(f'Downloading {src} ({item.st_size} bytes, resume {offset})', flush=True)
            import shlex
            _, source, errors = client.exec_command('tail -c +' + str(offset + 1) + ' -- ' + shlex.quote(src), timeout=120)
            with temp.open('ab') as target:
                reported = offset
                while True:
                    chunk = source.channel.recv(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
                    offset += len(chunk)
                    if offset - reported >= 100 * 1024 * 1024:
                        print(f'Progress {src}: {offset}/{item.st_size} bytes', flush=True)
                        reported = offset
            if source.channel.recv_exit_status() != 0 or temp.stat().st_size != item.st_size:
                raise RuntimeError(f'Download failed: {src}: {errors.read().decode()}')
            h = hashlib.sha256()
            with temp.open('rb') as downloaded:
                for chunk in iter(lambda: downloaded.read(1024 * 1024), b''):
                    h.update(chunk)
            _, out, err = client.exec_command('sha256sum -- ' + shlex.quote(src))
            remote_hash = out.read().decode().split()[0]
            if h.hexdigest() != remote_hash:
                raise RuntimeError(f'Checksum mismatch: {src}')
            temp.rename(dst)
            print(f'Verified {dst}', flush=True)

transfer(REMOTE, LOCAL)
sftp.close()
client.close()
print('All checkpoint files downloaded and verified', flush=True)
