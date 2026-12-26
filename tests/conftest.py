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
    (root / "servers.yaml").write_text(yaml.safe_dump({"target": "stub", "servers": {"stub": {
        "type": "local", "workdir": str(tmp_path / "worker"), "python": str(HERE / "stub_python.sh")}}}))
    (root / "studio.yaml").write_text(yaml.safe_dump({"qwen": {"backend": "fake"}, "generation": {"seeds": [1, 2]}}))
    return Workspace(root)
