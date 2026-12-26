import shutil
from pathlib import Path

import pytest
import yaml

from sozo.config import ROOT, Workspace

HERE = Path(__file__).parent


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    shutil.copytree(ROOT / "examples/demo", root)
    # Git on Windows does not keep the "can be run" mark on files, so use a copy and set the mark here
    python = tmp_path / "stub_python.sh"
    for name in ("stub_python.sh", "stub_worker.py"):
        shutil.copyfile(HERE / name, tmp_path / name)
    python.chmod(0o755)
    (root / "servers.yaml").write_text(yaml.safe_dump({"target": "stub", "servers": {"stub": {
        "type": "local", "workdir": str(tmp_path / "worker"), "python": str(python)}}}))
    (root / "studio.yaml").write_text(yaml.safe_dump({"qwen": {"backend": "fake"}, "generation": {"seeds": [1, 2]}}))
    return Workspace(root)
