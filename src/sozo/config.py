"""Where files are, and how all config files are read.

workspace = the folder that holds all data and results (dataset, runs, jobs)
    workspace/           your real data
    workspace-example/   the example data (copied from examples/demo), kept apart from the real data
A config file inside the workspace is used instead of the file with the same name in configs/ (the example does this)
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("SOZO_ROOT", Path(__file__).resolve().parents[2]))


class SozoError(Exception):
    """An error with a message the user can read and act on."""


def read_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise SozoError(f"File not found: {path}") from None
    except yaml.YAMLError as exc:
        raise SozoError(f"{path.name} is not valid YAML: {exc}") from None


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """Write the file so that it is never left half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_env() -> None:
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")     # do not send usage statistics out
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Workspace:
    root: Path
    is_example: bool = False

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def runs(self) -> Path: return self.root / "runs"
    @property
    def jobs(self) -> Path: return self.root / "jobs"
    @property
    def playground(self) -> Path: return self.root / "playground"
    @property
    def tests(self) -> Path: return self.root / "tests"

    def cfg(self, name: str) -> Path:
        own = self.root / name
        return own if own.exists() else ROOT / "configs" / name

    @property
    def studio(self) -> dict:
        base = read_yaml(ROOT / "configs/studio.yaml")
        own = self.root / "studio.yaml"
        return merge(base, read_yaml(own)) if own.exists() else base

    # ---- training profiles
    def profiles(self) -> list[str]:
        return sorted(p.stem for p in self.cfg("profiles").glob("*.yaml"))

    def profile_path(self, name: str) -> Path:
        if not name or "/" in name or name.startswith("."):
            raise SozoError(f"'{name}' is not a valid profile name")
        return self.cfg("profiles") / f"{name}.yaml"

    # ---- training servers
    def servers(self) -> dict:
        return read_yaml(self.cfg("servers.yaml"))

    def server(self, name: str | None = None) -> tuple[str, dict]:
        cfg = self.servers()
        name = name or cfg.get("target")
        if name not in cfg.get("servers", {}):
            raise SozoError(f"There is no server named '{name}' in servers.yaml (found: {', '.join(cfg.get('servers', {}))})")
        return name, cfg["servers"][name]


def workspace(example: bool = False) -> Workspace:
    override = os.environ.get("SOZO_WORKSPACE")
    if example:
        root = ROOT / "workspace-example"
        if not root.exists():
            shutil.copytree(ROOT / "examples/demo", root)
        return Workspace(root, True)
    root = Path(override).expanduser().resolve() if override else ROOT / "workspace"
    root.mkdir(parents=True, exist_ok=True)
    return Workspace(root)
