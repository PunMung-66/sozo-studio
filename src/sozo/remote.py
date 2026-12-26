"""The training server (target): send files, start jobs, check progress, get results

Uses the ssh and rsync that come with Linux/WSL. Works the same way when the target is this computer (type: local).
Jobs keep running on the target even if Sozo Studio is closed or the network drops. Open it again and it picks them up.

Folders on the target
    <workdir>/OneTrainer, venv     installed once with `sozo server setup`
    <workdir>/store                images and adapters already sent, never sent twice
    <workdir>/jobs/<id>            each job
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from .config import SozoError, Workspace, write_json

WORKER = Path(__file__).parent / "worker/sozo_worker.py"
SETUP = Path(__file__).parent / "worker/setup_target.sh"


class Offline(SozoError):
    """The server cannot be reached right now (its jobs may still be running)."""


class Target:
    def __init__(self, ws: Workspace, name: str | None = None):
        self.name, self.cfg = ws.server(name)
        self.ssh = self.cfg.get("type", "ssh") == "ssh"
        if self.ssh:
            for key in ("host", "user"):
                if not self.cfg.get(key) or str(self.cfg[key]).startswith("-"):
                    raise SozoError(f"The server {self.name} has no valid {key} in servers.yaml")
        self._home: str | None = None

    # ------------------------------------------------ basics
    def _ssh(self) -> list[str]:
        opts = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "ControlMaster=auto",
                "-o", "ControlPath=/tmp/sozo-%C", "-o", "ControlPersist=60", "-p", str(self.cfg.get("port", 22))]
        if self.cfg.get("key"):
            opts += ["-i", str(Path(self.cfg["key"]).expanduser())]
        return opts

    @property
    def address(self) -> str:
        return f"{self.cfg['user']}@{self.cfg['host']}"

    def run(self, command: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
        argv = [*self._ssh(), self.address, "bash -c " + shlex.quote(command)] if self.ssh else ["bash", "-c", command]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, errors="replace")
        except subprocess.TimeoutExpired:
            raise Offline(f"The server {self.name} did not answer within {timeout} seconds") from None
        if self.ssh and r.returncode == 255:
            raise Offline(f"Cannot connect to {self.name} ({self.address}): {r.stderr.strip()[-200:]}")
        if check and r.returncode != 0:
            raise SozoError(f"A command failed on {self.name}: {(r.stderr or r.stdout).strip()[-400:]}")
        return r

    @property
    def home(self) -> str:
        """Full path of workdir on the target"""
        if self._home is None:
            wd = str(self.cfg.get("workdir", "~/sozo-worker"))
            path = '"$HOME"/' + shlex.quote(wd[2:]) if wd.startswith("~/") else shlex.quote(wd)
            self._home = self.run(f"mkdir -p {path}/store/adapters {path}/jobs && cd {path} && pwd").stdout.strip()
        return self._home

    def _rsync(self, args: list[str], timeout: int = 7200) -> None:
        base = ["rsync", "-a", "--partial"] + (["-e", shlex.join(self._ssh())] if self.ssh else [])
        try:
            r = subprocess.run(base + args, capture_output=True, text=True, timeout=timeout, errors="replace")
        except subprocess.TimeoutExpired:
            raise Offline(f"Copying files with {self.name} took too long") from None
        except FileNotFoundError:
            raise SozoError("rsync is not installed on this computer. Run `sudo apt install rsync openssh-client`.") from None
        if r.returncode in (12, 30, 35, 255):
            raise Offline(f"Could not copy files with {self.name}: {r.stderr.strip()[-200:]}")
        if r.returncode != 0:
            raise SozoError(f"rsync with {self.name} failed: {r.stderr.strip()[-300:]}")

    def _at(self, rel: str) -> str:
        path = f"{self.home}/{rel}"
        return f"{self.address}:{path}" if self.ssh else path

    # ------------------------------------------------ send jobs
    def push_objects(self, data: Path, rels: list[str]) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("\n".join(sorted(set(rels))) + "\n")
            f.flush()
            self._rsync([f"--files-from={f.name}", f"{data}/", self._at("store/")])

    def push_adapter(self, path: Path, sha: str) -> str:
        rel = f"adapters/{sha}.safetensors"
        self._rsync([str(path), self._at("store/" + rel)])
        return rel

    def erase_objects(self, rels) -> None:
        """Delete stored images that nothing uses any more. If one is needed again, it is simply sent again."""
        good = sorted(r for r in rels if re.fullmatch(r"objects/[0-9a-f]{2}/[0-9a-f]{32}\.png", r))
        for n in range(0, len(good), 200):
            self.run(f"cd {shlex.quote(self.home + '/store')} && rm -f -- {' '.join(good[n:n + 200])}")

    def start(self, job_id: str, payload: dict) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / "job.json", payload)
            (Path(tmp) / "sozo_worker.py").write_bytes(WORKER.read_bytes())
            self._rsync([f"{tmp}/", self._at(f"jobs/{job_id}/")])
        env = {"CUDA_VISIBLE_DEVICES": str(self.cfg.get("gpu", 0)), "PYTHONUNBUFFERED": "1", **self.cfg.get("env", {})}
        exports = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
        python = shlex.quote(str(self.cfg.get("python") or f"{self.home}/venv/bin/python"))
        inner = f"echo $$ > pid; {exports} {python} sozo_worker.py . > log.txt 2>&1; echo $? > exit_code"
        self.run(f"cd {shlex.quote(f'{self.home}/jobs/{job_id}')} && rm -f pid exit_code progress.json && "
                 f"(setsid nohup bash -c {shlex.quote(inner)} </dev/null >/dev/null 2>&1 &) && sleep 0.5 && test -f pid")

    def poll(self, job_id: str) -> dict:
        r = self.run(f"cd {shlex.quote(f'{self.home}/jobs/{job_id}')} 2>/dev/null || {{ echo '#missing'; exit 0; }}; "
                     "echo \"$(cat exit_code 2>/dev/null)\"; "
                     "p=$(cat pid 2>/dev/null); if [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null; then echo alive; else echo gone; fi; "
                     "tr -d '\\n' < progress.json 2>/dev/null; echo; tail -c 6000 log.txt 2>/dev/null")
        code, alive, progress, *log = r.stdout.split("\n", 3) + [""] * 3
        if code.startswith("#missing"):
            return {"state": "missing", "progress": {}, "log": ""}
        try:
            prog = json.loads(progress)
        except ValueError:
            prog = {}
        state = "done" if code == "0" else "failed" if code or alive != "alive" else "running"
        return {"state": state, "progress": prog, "log": log[0] if log else ""}

    def pull(self, job_id: str, sub: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        self._rsync([self._at(f"jobs/{job_id}/{sub}"), f"{local}/"])

    def stop(self, job_id: str) -> None:
        self.run(f"cd {shlex.quote(f'{self.home}/jobs/{job_id}')} && p=$(cat pid) && kill -TERM -- -$p", check=False)

    # ------------------------------------------------ setup and checks
    def check(self) -> list[tuple[bool, str]]:
        """[(passed, message)]"""
        out = [(True, f"Connected to {self.name}. Work folder: {self.home}")]
        r = self.run("nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader", check=False)
        gpus = r.stdout.strip().splitlines() if r.returncode == 0 else []
        out += [(True, "GPU " + g) for g in gpus] or [(False, "No NVIDIA GPU found (nvidia-smi does not work)")]
        free = self.run(f"df -BG --output=avail {shlex.quote(self.home)} | tail -1").stdout.strip().rstrip("G")
        out.append((int(free or 0) >= 40, f"Free space: {free} GB (should be at least 40 GB)"))
        ready = self.run(f"test -f {shlex.quote(self.home)}/OneTrainer/scripts/train.py && "
                         f"{shlex.quote(str(self.cfg.get('python') or self.home + '/venv/bin/python'))} -c "
                         "'import torch, diffusers, peft, lpips, skimage; print(torch.__version__, torch.cuda.is_available())'",
                         check=False, timeout=180)
        if ready.returncode != 0:
            out.append((False, "OneTrainer or a package it needs is not installed. Run `uv run sozo server setup`."))
        else:
            torch, cuda = ready.stdout.split()[-2:]
            out.append((cuda == "True", f"OneTrainer is installed (torch {torch}, GPU {'works' if cuda == 'True' else 'does not work'})"))
        return out

    def setup(self) -> int:
        """Install OneTrainer and show the output live."""
        home = shlex.quote(self.home)
        self._rsync([str(SETUP), self._at("setup_target.sh")])
        cmd = f"bash {home}/setup_target.sh {home}"
        return subprocess.call([*self._ssh(), self.address, cmd] if self.ssh else ["bash", "-c", cmd])
