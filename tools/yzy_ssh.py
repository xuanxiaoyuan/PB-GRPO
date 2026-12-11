#!/usr/bin/env python3
"""Connect to the mprl_yzy GPU box and verify the workspace before use.

Usage:
    python tools/yzy_ssh.py                  # connect + print full environment report
    python tools/yzy_ssh.py --cmd "nvidia-smi"     # run one command
    python tools/yzy_ssh.py --cmd a --cmd b        # run several, in order
    python tools/yzy_ssh.py --gpu 1 --where        # report + GPU1 sandbox check

Password comes from --password, $YZY_PASSWORD, or an interactive prompt.
"""
import argparse
import getpass
import os
import sys
import textwrap

DEFAULT_HOST = "172.26.225.18"
DEFAULT_USER = "mprl_yzy"
DEFAULT_PASSWORD = ""
DEFAULT_REMOTE_DIR = "/Harddisk/disk2/yzy"


def build_parser():
    p = argparse.ArgumentParser(
        description="Connect to mprl_yzy and verify GPU/disk/conda setup.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            examples:
              python tools/yzy_ssh.py
              python tools/yzy_ssh.py --cmd "nvidia-smi -L"
              python tools/yzy_ssh.py --gpu 1 --cmd "python -c 'import torch;print(torch.cuda.device_count())'"
            """
        ),
    )
    p.add_argument("--host", default=os.environ.get("YZY_HOST", DEFAULT_HOST))
    p.add_argument("--port", type=int, default=int(os.environ.get("YZY_PORT", "22")))
    p.add_argument("--user", default=os.environ.get("YZY_USER", DEFAULT_USER))
    p.add_argument("--password", default=os.environ.get("YZY_PASSWORD", DEFAULT_PASSWORD))
    p.add_argument("--remote-dir", default=os.environ.get("YZY_DIR", DEFAULT_REMOTE_DIR))
    p.add_argument("--gpu", default=None, help="GPU index to pin (e.g. 1 for the second card)")
    p.add_argument("--cmd", action="append", default=[], help="command to run remotely; repeatable")
    p.add_argument("--script", default=None, help="local shell script to run remotely (sent base64, no quoting issues)")
    p.add_argument("--timeout", type=float, default=12.0, help="TCP connect timeout in seconds")
    p.add_argument("--where", action="store_true", help="include host identity/GPS location hints")
    p.add_argument("--wait", action="store_true", help="keep polling until the host answers, then continue")
    p.add_argument("--interval", type=float, default=30.0, help="seconds between polls with --wait")
    return p


def die(msg, code=2):
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def connect(args):
    try:
        import paramiko
    except ImportError:
        die("paramiko is missing: python -m pip install paramiko")

    client = paramiko.SSHClient()
    # Lab box, first contact: accept and remember the host key.
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=args.host,
            port=args.port,
            username=args.user,
            password=args.password,
            timeout=args.timeout,
            banner_timeout=args.timeout,
            auth_timeout=args.timeout,
            look_for_keys=False,
            allow_agent=False,
        )
    except paramiko.AuthenticationException:
        die(f"[auth failed] {args.user}@{args.host}: wrong username/password.", 3)
    except Exception as exc:  # noqa: BLE001 - report the real cause, do not mask it
        name = type(exc).__name__
        detail = str(exc) or "no detail"
        hint = ""
        if "timed out" in detail.lower() or name == "TimeoutError":
            hint = (
                "\n  The address answered nothing on port %d. %s is a private LAN address,\n"
                "  so it is only reachable from the lab network (or its VPN/jump host).\n"
                "  Check: are you on the lab network, or connected to the university VPN?"
                % (args.port, args.host)
            )
        elif name == "NoValidConnectionsError":
            hint = "\n  Host is reachable but refused the port - sshd may be down or on another port."
        die(f"[unreachable] {name}: {detail}{hint}", 4)
    return client


def run(client, command, label=None):
    if label:
        print(f"\n=== {label} ===")
    print(f"$ {command}")
    stdin, stdout, stderr = client.exec_command(command, timeout=120)
    out = stdout.read().decode("utf-8", "replace").rstrip()
    err = stderr.read().decode("utf-8", "replace").rstrip()
    status = stdout.channel.recv_exit_status()
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    return status


def report(client, args):
    d = args.remote_dir
    run(client, "hostname; whoami; uname -sr; uptime", "identity")
    run(
        client,
        "nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu "
        "--format=csv,noheader 2>&1 || echo 'nvidia-smi not available'",
        "gpus",
    )
    run(client, f"ls -ld {d} 2>&1; ls -lh {d} 2>&1 | head -30", "remote directory")
    run(client, f"df -h {d} 2>&1; echo; free -g 2>/dev/null | head -2; echo cpus: $(nproc)", "disk/memory")
    run(
        client,
        "command -v python3 && python3 -V; command -v conda && conda env list 2>/dev/null | head -15; "
        "command -v nvcc && nvcc --version | tail -2",
        "toolchain",
    )


def wait_for_port(args):
    """Poll the TCP port until the host is up, so a booting server is caught."""
    import datetime
    import socket
    import time

    attempt = 0
    while True:
        attempt += 1
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        sock = socket.socket()
        sock.settimeout(min(args.timeout, 4.0))
        try:
            sock.connect((args.host, args.port))
            print(f"[{stamp}] attempt {attempt}: {args.host}:{args.port} is UP")
            return
        except ConnectionRefusedError:
            print(f"[{stamp}] attempt {attempt}: host up but port {args.port} closed")
        except Exception as exc:  # noqa: BLE001
            print(f"[{stamp}] attempt {attempt}: no answer ({type(exc).__name__}), retrying in {args.interval:g}s")
        finally:
            sock.close()
        time.sleep(args.interval)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.password:
        args.password = getpass.getpass(f"password for {args.user}@{args.host}: ")

    if args.wait:
        wait_for_port(args)
    print(f"connecting to {args.user}@{args.host}:{args.port} ...")
    client = connect(args)
    print("connected.")
    code = 0
    try:
        if args.script:
            import base64

            with open(args.script, "rb") as fh:
                payload = base64.b64encode(fh.read()).decode("ascii")
            # base64 avoids every layer of shell quoting between Windows and bash.
            rc = run(client, f"echo {payload} | base64 -d | bash", label=args.script)
            code = code or rc
        if not args.cmd and not args.script:
            report(client, args)
        else:
            for c in args.cmd:
                rc = run(client, c)
                code = code or rc
        if args.gpu is not None:
            print(f"\n=== GPU {args.gpu} pinned ===")
            run(client, f"nvidia-smi -i {args.gpu} --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>&1")
            print(f'export CUDA_VISIBLE_DEVICES={args.gpu}')
    finally:
        client.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
