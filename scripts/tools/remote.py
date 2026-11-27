#!/usr/bin/env python3
"""Minimal SSH helper for the edge boards (run / put / get / sync).

Credentials are never stored: the password is read from $DYSOD_SSH_PASS if set, otherwise SSH
keys / agent are used. Requires paramiko (pip install paramiko).

  python scripts/tools/remote.py run  user@host "command"
  python scripts/tools/remote.py put  user@host local_path remote_path
  python scripts/tools/remote.py get  user@host remote_path local_path
  python scripts/tools/remote.py sync user@host [remote_dir=DySOD]   # push repo source (no .venv/artifacts/results)
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
from pathlib import Path

import paramiko

REPO = Path(__file__).resolve().parents[2]
# Top-level only: a nested name like src/data is source code and must be synced.
EXCLUDE_TOP = {".venv", "artifacts", "results", "data"}
EXCLUDE_ANY = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def connect(target: str) -> paramiko.SSHClient:
    user, host = target.split("@", 1)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    pw = os.environ.get("DYSOD_SSH_PASS")
    c.connect(
        host,
        username=user,
        password=pw,
        timeout=20,
        look_for_keys=pw is None,
        allow_agent=pw is None,
    )
    return c


def run(c: paramiko.SSHClient, cmd: str) -> int:
    _, out, err = c.exec_command(cmd, timeout=3600)
    for line in iter(out.readline, ""):
        sys.stdout.write(line)
    sys.stderr.write(err.read().decode(errors="replace"))
    return out.channel.recv_exit_status()


def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(ti.name).parts
    if parts and parts[0] in EXCLUDE_TOP:
        return None
    if any(p in EXCLUDE_ANY or p.endswith(".egg-info") for p in parts):
        return None
    return ti


def sync(c: paramiko.SSHClient, remote_dir: str) -> int:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(REPO.iterdir()):
            tf.add(p, arcname=p.name, filter=_filter)
    buf.seek(0)
    sftp = c.open_sftp()
    sftp.putfo(buf, f"{remote_dir}.sync.tgz")
    sftp.close()
    return run(
        c,
        f"mkdir -p {remote_dir} && tar -xzf {remote_dir}.sync.tgz -C {remote_dir} 2>/dev/null; rm {remote_dir}.sync.tgz; echo synced",
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    op, target, *rest = sys.argv[1:]
    c = connect(target)
    try:
        if op == "run":
            return run(c, rest[0])
        if op in ("put", "get"):
            sftp = c.open_sftp()
            if op == "put":
                sftp.put(rest[0], rest[1])
            else:
                Path(rest[1]).parent.mkdir(parents=True, exist_ok=True)
                sftp.get(rest[0], rest[1])
            sftp.close()
            return 0
        if op == "sync":
            return sync(c, rest[0] if rest else "DySOD")
        print(f"unknown op {op}")
        return 1
    finally:
        c.close()


if __name__ == "__main__":
    raise SystemExit(main())
