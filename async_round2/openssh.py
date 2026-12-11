"""OpenSSH transport for a laptop without rsync."""
from pathlib import Path
import re
import subprocess
from uuid import uuid4

from async_round2.exchange import batch_manifests, digest, policies, policy_path, publish_to, read_json


class OpenSSHExchange:
    def __init__(self, remote, *, port=None, identity=None):
        host, _, path = remote.partition(":")
        if not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*", host):
            raise ValueError("Expected an SSH host or user@host")
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+", path) or ".." in path.split("/"):
            raise ValueError("Expected an absolute exchange path without spaces or parent segments")
        self.host, self.path = host, path
        options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                   "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3"]
        if identity:
            options += ["-o", "IdentitiesOnly=yes", "-i", identity]
        self.ssh = ["ssh", *options]
        self.scp = ["scp", *options]
        if port is not None:
            self.ssh += ["-p", str(port)]
            self.scp += ["-P", str(port)]
        self.sent = set()

    def command(self, script):
        return subprocess.run([*self.ssh, self.host, script], check=True,
                              stdout=subprocess.PIPE, text=True).stdout.strip()

    def pull(self, root):
        remote = f"{self.path}/policies"
        known = policies(root)
        versions = self.command(f"ls -1 {remote}").splitlines()
        for name in sorted(versions):
            if not re.fullmatch(r"[0-9]{6}", name) or int(name) in known:
                continue
            with publish_to(policy_path(root, int(name))) as stage:
                subprocess.run([*self.scp, f"{self.host}:{remote}/{name}/policy.json",
                                f"{self.host}:{remote}/{name}/adapter.gguf", "."],
                               cwd=stage, check=True)
                manifest = read_json(stage / "policy.json")
                if digest(stage / "adapter.gguf") != manifest["adapter_sha256"]:
                    raise ValueError(f"Downloaded adapter checksum differs for version {name}")

    def push(self, root, worker):
        for batch, info in sorted(batch_manifests(root).items()):
            if not re.fullmatch(rf"w{worker}-[0-9]{{9}}", batch) or batch in self.sent:
                continue
            remote = f"{self.path}/batches/{batch}"
            stage = f"{self.path}/batches/.partial-{uuid4().hex}"
            existing = self.command(f"if test -f {remote}/batch.json; then sha256sum {remote}/batch.json; fi")
            local = Path(root) / "batches" / batch
            if existing:
                if existing.split()[0] != digest(local / "batch.json"):
                    raise ValueError(f"Remote batch identity collision for {batch}")
            else:
                self.command(f"mkdir {stage}")
                subprocess.run([*self.scp, "batch.json", "rollouts.jsonl",
                                f"{self.host}:{stage}/"], cwd=local, check=True)
                expected = info["rollout_sha256"]
                self.command(f"test \"$(sha256sum {stage}/rollouts.jsonl | cut -d ' ' -f 1)\" = {expected} && "
                             f"mv -T {stage} {remote}")
            self.sent.add(batch)
