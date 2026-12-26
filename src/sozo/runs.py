"""บันทึกของแต่ละรอบเทรน

    runs/003-japandi-r16/
        run.json                 สรุป: โปรไฟล์, เวอร์ชัน dataset, เวลา, คะแนน
        profile.yaml             โปรไฟล์ตอนที่เทรน (สำเนา)
        adapter.safetensors      ผลเทรน (baseline ไม่มี)
        checkpoints/, loss.json, train.log
        test/, holdout/          images/, tasks.json, answers.json, scores.json
        report.html              รีพอร์ตไฟล์เดียว ส่งต่อได้
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .config import SozoError, Workspace, merge, read_json, write_json, write_text
from .dataset import Dataset, now, slugify, training_caption
from .vocab import Vocab

DEFAULTS = {
    "lora": {"rank": 16, "alpha": 16},
    "train": {"epochs": 40, "batch_size": 1, "learning_rate": 1e-4, "optimizer": "ADAMW", "scheduler": "CONSTANT",
              "warmup_steps": 50, "resolution": 1024, "random_flip": True, "save_every_epochs": 0},
    "mask": {"outside_weight": 0.1},
}


# ---------------------------------------------------- โปรไฟล์
def parse_profile(ws: Workspace, text: str) -> dict:
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise SozoError(f"โปรไฟล์เขียนผิดรูปแบบ YAML: {exc}") from None
    if not isinstance(raw, dict):
        raise SozoError("โปรไฟล์ต้องเป็นรายการ ชื่อ: ค่า")
    if extra := set(raw) - {"style", "note", "advanced", *DEFAULTS}:
        raise SozoError(f"โปรไฟล์มีหัวข้อที่ไม่รู้จัก: {', '.join(sorted(extra))}")
    styles = Vocab.load(ws).styles
    if raw.get("style") not in styles:
        raise SozoError(f"style ต้องเป็นหนึ่งใน {', '.join(styles)}")
    out = {"style": raw["style"], "note": raw.get("note") or "", "advanced": raw.get("advanced") or {}}
    for section, defaults in DEFAULTS.items():
        given = raw.get(section) or {}
        if extra := set(given) - set(defaults):
            raise SozoError(f"{section} มีค่าที่ไม่รู้จัก: {', '.join(sorted(extra))} (ค่าอื่นของ OneTrainer ใส่ใน advanced)")
        merged = {}
        for key, default in defaults.items():
            value = given.get(key, default)
            try:
                if isinstance(default, bool):
                    if not isinstance(value, bool):
                        raise ValueError
                    merged[key] = value
                elif isinstance(default, int):
                    merged[key] = int(value)
                else:
                    merged[key] = type(default)(value)
            except (TypeError, ValueError):
                raise SozoError(f"{section}.{key} = {value!r} ใช้ไม่ได้") from None
        out[section] = merged
    t = out["train"]
    for ok, text_ in ((out["lora"]["rank"] > 0, "lora.rank ต้องมากกว่า 0"), (t["epochs"] > 0, "epochs ต้องมากกว่า 0"),
                      (t["batch_size"] > 0, "batch_size ต้องมากกว่า 0"), (0 < t["learning_rate"] < 1, "learning_rate ต้องอยู่ระหว่าง 0 ถึง 1"),
                      (t["resolution"] % 64 == 0 and t["resolution"] > 0, "resolution ต้องหารด้วย 64 ลงตัว"),
                      (0 <= out["mask"]["outside_weight"] <= 1, "outside_weight ต้องอยู่ระหว่าง 0 ถึง 1")):
        if not ok:
            raise SozoError(text_)
    return out


def load_profile(ws: Workspace, name: str) -> dict:
    path = ws.profile_path(name)
    if not path.exists():
        raise SozoError(f"ไม่พบโปรไฟล์ '{name}' (มี: {', '.join(ws.profiles())})")
    return parse_profile(ws, path.read_text(encoding="utf-8"))


def onetrainer_config(profile: dict, model: str) -> dict:
    """แปลงโปรไฟล์ของเราเป็น config ของ OneTrainer ({JOB} ถูกแทนด้วย path จริงบน target)"""
    t, lora = profile["train"], profile["lora"]
    every = t["save_every_epochs"]
    cfg = {
        "base_model_name": model, "workspace_dir": "{JOB}/workspace", "cache_dir": "{JOB}/cache",
        "final_output_dir": "{JOB}/out", "run_name": "adapter", "output_model_format": "DIFFUSERS_LORA",
        "output_dtype": "FLOAT_16",
        "concepts": [{"name": "sozo", "path": "{JOB}/dataset", "seed": 42,
                      "image": {"enable_random_flip": t["random_flip"], "enable_crop_jitter": False}}],
        # ใช้ mask เฟอร์นิเจอร์ของเราทุกครั้ง (ค่าเริ่มต้นของ OneTrainer สุ่มแทนด้วย mask เต็มภาพ 10%)
        "masked_training": True, "unmasked_probability": 0.0, "unmasked_weight": profile["mask"]["outside_weight"],
        "aspect_ratio_bucketing": False, "resolution": str(t["resolution"]),
        "epochs": t["epochs"], "batch_size": t["batch_size"], "learning_rate": t["learning_rate"],
        "learning_rate_scheduler": t["scheduler"], "learning_rate_warmup_steps": t["warmup_steps"],
        "optimizer": {"optimizer": t["optimizer"]},
        "lora_rank": lora["rank"], "lora_alpha": float(lora["alpha"]), "layer_filter": "attentions",
        "backup_after_unit": "NEVER", "backup_before_save": False, "sample_after_unit": "NEVER", "samples": [],
        "save_every": every or 1, "save_every_unit": "EPOCH" if every else "NEVER", "tensorboard_mode": "OFF",
    }
    return merge(cfg, profile["advanced"])


# ---------------------------------------------------- รอบเทรน
class Runs:
    def __init__(self, ws: Workspace):
        self.ws, self.root = ws, ws.runs

    def dir(self, run_id: str) -> Path:
        return self.root / Path(run_id).name

    def all(self) -> list[dict]:
        return [r for p in sorted(self.root.glob("*/run.json")) if (r := read_json(p))]

    def get(self, run_id: str) -> dict:
        run = read_json(self.dir(run_id) / "run.json")
        if run is None:
            raise SozoError(f"ไม่พบรอบ '{run_id}'")
        return run

    def update(self, run_id: str, **changes) -> dict:
        run = {**self.get(run_id), **changes}
        write_json(self.dir(run_id) / "run.json", run)
        return run

    def _create(self, name: str, record: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        n = max([int(p.name.split("-")[0]) for p in self.root.glob("[0-9]*-*")], default=0)
        while True:
            n += 1
            run_id = f"{n:03d}-{slugify(name) or 'run'}"
            if not list(self.root.glob(f"{n:03d}-*")):
                (self.root / run_id).mkdir()
                break
        run = {"id": run_id, "created": now(), "status": "queued", "test": None, "holdout": None, **record}
        write_json(self.root / run_id / "run.json", run)
        return run

    def create_training(self, profile_text: str, profile_name: str, version: str, name: str = "", note: str = "") -> dict:
        profile = parse_profile(self.ws, profile_text)
        count = len(training_items(self.ws, version, profile["style"]))
        run = self._create(name or profile_name, {
            "kind": "train", "style": profile["style"], "profile_name": profile_name, "profile": profile,
            "dataset": version, "images": count, "note": note or profile["note"]})
        write_text(self.dir(run["id"]) / "profile.yaml", profile_text)
        return run

    def create_baseline(self, style: str) -> dict:
        if style not in Vocab.load(self.ws).styles:
            raise SozoError(f"ไม่มีสไตล์ {style}")
        return self._create(f"baseline-{style}", {"kind": "baseline", "style": style, "profile_name": None, "profile": None,
                                                  "dataset": None, "images": None, "note": "SDXL เปล่า ไม่มี adapter"})

    def adapter(self, run: dict, checkpoint: str | None = None) -> Path | None:
        if run["kind"] == "baseline":
            return None
        path = self.dir(run["id"]) / (f"checkpoints/{Path(checkpoint).name}.safetensors" if checkpoint else "adapter.safetensors")
        if not path.exists():
            raise SozoError(f"รอบ {run['id']} ยังไม่มีไฟล์ adapter")
        return path

    def adapter_choices(self) -> list[tuple[str, str]]:
        """[(ข้อความ, ค่า)] ค่า = run_id หรือ run_id@checkpoint"""
        out = [("SDXL เปล่า (ไม่มี adapter)", "none")]
        for r in reversed(self.all()):
            d = self.dir(r["id"])
            if (d / "adapter.safetensors").exists():
                out.append((r["id"], r["id"]))
                out += [(f"{r['id']} @ {c.stem}", f"{r['id']}@{c.stem}") for c in sorted((d / "checkpoints").glob("*.safetensors"))]
        return out

    # ------------------------------------------------ เทียบคะแนน
    def baseline_for(self, run: dict, which: str = "test") -> dict | None:
        """baseline ล่าสุดที่เทสด้วยเงื่อนไขเดียวกันเป๊ะ"""
        mine = run.get(which)
        if not mine:
            return None
        same = [r for r in self.all() if r["kind"] == "baseline" and r.get(which) and r[which]["fingerprint"] == mine["fingerprint"]]
        return same[-1] if same else None

    def best(self, style: str) -> dict | None:
        """รอบเทรนที่คะแนนสูงสุด เทียบเฉพาะรอบที่เทสด้วยเงื่อนไขเดียวกับรอบล่าสุด"""
        scored = [r for r in self.all() if r["style"] == style and r["kind"] == "train" and r.get("test")]
        if not scored:
            return None
        full = [r for r in scored if not r["test"].get("quick")] or scored
        latest = full[-1]["test"]["fingerprint"]
        return max((r for r in full if r["test"]["fingerprint"] == latest), key=lambda r: r["test"]["score"])


def training_items(ws: Workspace, version: str, style: str) -> list[dict]:
    items = [i for i in Dataset(ws).version(version)["items"] if i["style"] == style]
    if not items:
        raise SozoError(f"dataset {version} ไม่มีภาพสไตล์ {style}")
    return items


def training_payload(ws: Workspace, run: dict, server: dict) -> tuple[dict, list[str]]:
    items = training_items(ws, run["dataset"], run["style"])
    payload = {
        "kind": "train", "run": run["id"], "onetrainer_dir": server.get("onetrainer_dir", "OneTrainer"),
        "preset": "training_presets/SDXL/#sdxl 1.0 inpaint LoRA.json",
        "config": onetrainer_config(run["profile"], ws.studio["generation"]["model"]),
        "items": [{"id": i["id"], "image": i["image"], "mask": i["mask"], "caption": training_caption(i)} for i in items]}
    return payload, [i["image"] for i in items] + [i["mask"] for i in items]


def new_profile(ws: Workspace, name: str, text: str) -> Path:
    parse_profile(ws, text)
    clean = slugify(name)
    if not clean:
        raise SozoError("ตั้งชื่อโปรไฟล์ก่อน")
    path = ws.profile_path(clean)
    write_text(path, text)
    return path
