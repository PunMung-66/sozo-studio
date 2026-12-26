"""ตำแหน่งไฟล์และการอ่าน config ทั้งหมด

workspace = โฟลเดอร์ที่เก็บข้อมูลและผลทั้งหมด (dataset, runs, jobs)
    workspace/           ของจริง
    workspace-example/   ของตัวอย่าง (คัดลอกจาก examples/demo) แยกขาดจากของจริง
ไฟล์ config ที่มีอยู่ใน workspace จะใช้แทนไฟล์ชื่อเดียวกันใน configs/ (ตัวอย่างใช้วิธีนี้)
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("SOZO_ROOT", Path(__file__).resolve().parents[2]))


class SozoError(Exception):
    """ข้อผิดพลาดที่อธิบายให้ผู้ใช้อ่านได้ตรง ๆ"""


def read_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise SozoError(f"ไม่พบไฟล์ {path}") from None
    except yaml.YAMLError as exc:
        raise SozoError(f"ไฟล์ {path.name} เขียนผิดรูปแบบ YAML: {exc}") from None


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """เขียนแบบไม่มีทางได้ไฟล์ครึ่ง ๆ กลาง ๆ"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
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
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")     # ไม่ส่งสถิติการใช้งานออกไปข้างนอก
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

    def cfg(self, name: str) -> Path:
        own = self.root / name
        return own if own.exists() else ROOT / "configs" / name

    @property
    def studio(self) -> dict:
        base = read_yaml(ROOT / "configs/studio.yaml")
        own = self.root / "studio.yaml"
        return merge(base, read_yaml(own)) if own.exists() else base

    # ---- โปรไฟล์เทรน
    def profiles(self) -> list[str]:
        return sorted(p.stem for p in self.cfg("profiles").glob("*.yaml"))

    def profile_path(self, name: str) -> Path:
        if not name or "/" in name or name.startswith("."):
            raise SozoError(f"ชื่อโปรไฟล์ '{name}' ใช้ไม่ได้")
        return self.cfg("profiles") / f"{name}.yaml"

    # ---- เครื่องเทรน
    def servers(self) -> dict:
        return read_yaml(self.cfg("servers.yaml"))

    def server(self, name: str | None = None) -> tuple[str, dict]:
        cfg = self.servers()
        name = name or cfg.get("target")
        if name not in cfg.get("servers", {}):
            raise SozoError(f"ไม่มีเครื่องชื่อ '{name}' ใน servers.yaml (มี: {', '.join(cfg.get('servers', {}))})")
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
