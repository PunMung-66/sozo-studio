import json
import shutil
import sys
import time
from pathlib import Path

d = Path(sys.argv[1]).resolve()
job, store, out = json.loads((d / "job.json").read_text()), d.parent.parent / "store", d / "out"
out.mkdir(exist_ok=True)
if (store / "fail").exists():
    sys.exit("CUDA out of memory")
if (store / "slow").exists():
    time.sleep(30)
if job["kind"] == "train":
    for i in job["items"]:
        assert (store / i["image"]).exists() and (store / i["mask"]).exists()
    (out / "adapter.safetensors").write_text(json.dumps(job["config"]))
    (out / "loss.json").write_text("[[0, 1.0], [1, 0.5]]")
    (out / "info.json").write_text('{"seconds": 60, "steps": 2, "gpu": {"device": "stub"}}')
else:
    (out / "images").mkdir(exist_ok=True)
    for t in job["tasks"]:
        if t["adapter"]:
            assert (store / job["adapters"][t["adapter"]]["path"]).exists()
        shutil.copyfile(store / t["image"], out / "images" / f"{t['id']}.png")
