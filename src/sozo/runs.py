"""The record of each training run

    runs/003-japandi-r16/
        run.json                 summary: profile, dataset version, times, score
        profile.yaml             the profile used for this run (a copy)
        adapter.safetensors      the trained adapter (a baseline has none)
        checkpoints/, loss.json, train.log
        items.json               the images and captions it was trained on (kept even if the dataset version is deleted)
        tests/<set>/             images/, tasks.json, answers.json, metrics.json, scores.json, report.html (one file you can share)
        report.html              the report of a run that has no test yet
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import yaml

from .config import SozoError, Workspace, merge, read_json, write_json, write_text
from .dataset import Dataset, now, slugify, training_caption
from .vocab import Vocab

LOCK = threading.RLock()     # one test can be generated while another is scored, and both write to run.json
SHAPE = ("layer_filter", "layer_filter_regex", "peft_type", "lora_decompose", "lora_decompose_norm_epsilon")     # must not change when training further

DEFAULTS = {
    "lora": {"rank": 16, "alpha": 16},
    "train": {"epochs": 40, "batch_size": 1, "learning_rate": 1e-4, "optimizer": "ADAMW", "scheduler": "CONSTANT",
              "warmup_steps": 50, "resolution": 1024, "random_flip": True, "save_every_epochs": 0},
    "mask": {"outside_weight": 0.1},
}


# ---------------------------------------------------- profiles
def parse_profile(ws: Workspace, text: str) -> dict:
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise SozoError(f"The profile is not valid YAML: {exc}") from None
    if not isinstance(raw, dict):
        raise SozoError("The profile must be a list of name: value")
    if extra := set(raw) - {"style", "note", "advanced", *DEFAULTS}:
        raise SozoError(f"The profile has unknown sections: {', '.join(sorted(extra))}")
    styles = Vocab.load(ws).styles
    if raw.get("style") not in styles:
        raise SozoError(f"style must be one of {', '.join(styles)}")
    out = {"style": raw["style"], "note": raw.get("note") or "", "advanced": raw.get("advanced") or {}}
    for section, defaults in DEFAULTS.items():
        given = raw.get(section) or {}
        if extra := set(given) - set(defaults):
            raise SozoError(f"{section} has unknown settings: {', '.join(sorted(extra))} (put other OneTrainer settings in advanced)")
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
                raise SozoError(f"{section}.{key} = {value!r} is not valid") from None
        out[section] = merged
    t = out["train"]
    for ok, text_ in ((out["lora"]["rank"] > 0, "lora.rank must be more than 0"), (t["epochs"] > 0, "epochs must be more than 0"),
                      (t["batch_size"] > 0, "batch_size must be more than 0"), (0 < t["learning_rate"] < 1, "learning_rate must be between 0 and 1"),
                      (t["resolution"] % 64 == 0 and t["resolution"] > 0, "resolution must be a multiple of 64"),
                      (0 <= out["mask"]["outside_weight"] <= 1, "outside_weight must be from 0 to 1")):
        if not ok:
            raise SozoError(text_)
    return out


def load_profile(ws: Workspace, name: str) -> dict:
    path = ws.profile_path(name)
    if not path.exists():
        raise SozoError(f"Profile '{name}' not found (found: {', '.join(ws.profiles())})")
    return parse_profile(ws, path.read_text(encoding="utf-8"))


def onetrainer_config(profile: dict, model: str) -> dict:
    """Turn our profile into a OneTrainer config ({JOB} is replaced with the real path on the target)."""
    t, lora = profile["train"], profile["lora"]
    every = t["save_every_epochs"]
    cfg = {
        "base_model_name": model, "workspace_dir": "{JOB}/workspace", "cache_dir": "{JOB}/cache",
        "final_output_dir": "{JOB}/out", "run_name": "adapter", "output_model_format": "DIFFUSERS_LORA",
        "output_dtype": "FLOAT_16",
        "concepts": [{"name": "sozo", "path": "{JOB}/dataset", "seed": 42,
                      "image": {"enable_random_flip": t["random_flip"], "enable_crop_jitter": False}}],
        # always use our own furniture mask (by default OneTrainer swaps in a full-image mask 10% of the time)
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


# ---------------------------------------------------- runs
class Runs:
    def __init__(self, ws: Workspace):
        self.ws, self.root = ws, ws.runs

    def dir(self, run_id: str) -> Path:
        return self.root / Path(run_id).name

    @staticmethod
    def _fill(run: dict) -> dict:
        """Runs made before named test sets kept their scores in 'test' and 'holdout'."""
        if "tests" not in run:
            run["tests"] = {k: {"set": k, "name": k, "use": k, "folder": k, "ssim": None, "lpips": None, "rooms": None, **r}
                            for k in ("test", "holdout") if (r := run.pop(k, None))}
        return run

    def all(self) -> list[dict]:
        return [self._fill(r) for p in sorted(self.root.glob("*/run.json")) if (r := read_json(p))]

    def get(self, run_id: str) -> dict:
        run = read_json(self.dir(run_id) / "run.json")
        if run is None:
            raise SozoError(f"Run '{run_id}' not found")
        return self._fill(run)

    def update(self, run_id: str, **changes) -> dict:
        with LOCK:
            run = {**self.get(run_id), **changes}
            write_json(self.dir(run_id) / "run.json", run)
            return run

    def set_test(self, run_id: str, key: str, result: dict) -> None:
        with LOCK:
            self.update(run_id, tests={**self.get(run_id)["tests"], key: result})

    def rename_test(self, run_id: str, key: str, new: str) -> None:
        """Keep an old result under another name, so a new test does not replace it."""
        with LOCK:
            tests = self.get(run_id)["tests"]
            if result := tests.pop(key, None):
                self.update(run_id, tests={**tests, new: {**result, "folder": f"tests/{new}"}})

    def delete_test(self, run_id: str, key: str) -> None:
        with LOCK:
            tests = self.get(run_id)["tests"]
            if key not in tests:
                raise SozoError("This report is already deleted")
            folder = self.test_dir(run_id, key)
            del tests[key]
            self.update(run_id, tests=tests)
            shutil.rmtree(folder, ignore_errors=True)

    def is_empty(self, run: dict) -> bool:
        """Nothing worth keeping: no adapter and no test"""
        return not run["tests"] and not (self.dir(run["id"]) / "adapter.safetensors").exists()

    def delete_empty(self, run_id: str) -> None:
        if not self.is_empty(self.get(run_id)):
            raise SozoError(f"{run_id} has an adapter or a test, so its record stays")
        shutil.rmtree(self.dir(run_id))

    def _create(self, name: str, record: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        n = max([int(p.name.split("-")[0]) for p in self.root.glob("[0-9]*-*")], default=0)
        while True:
            n += 1
            run_id = f"{n:03d}-{slugify(name) or 'run'}"
            if not list(self.root.glob(f"{n:03d}-*")):
                (self.root / run_id).mkdir()
                break
        run = {"id": run_id, "created": now(), "status": "queued", "tests": {}, **record}
        write_json(self.root / run_id / "run.json", run)
        return run

    def create_training(self, profile_text: str, profile_name: str, version: str, name: str = "", note: str = "",
                        start_from: str = "") -> dict:
        profile = parse_profile(self.ws, profile_text)
        if start_from:
            profile = self.match_adapter(profile, start_from)
        items = training_items(self.ws, version, profile["style"])
        saved = self.ws.profile_path(profile_name) if profile_name in self.ws.profiles() else None
        edited = not saved or saved.read_text(encoding="utf-8").strip() != profile_text.strip()
        run = self._create(name or profile_name, {
            "kind": "train", "style": profile["style"], "profile_name": profile_name, "profile": profile,
            "profile_edited": edited, "start_from": start_from or None, "dataset": version, "images": len(items), "note": note or profile["note"]})
        write_text(self.dir(run["id"]) / "profile.yaml", profile_text)
        write_json(self.dir(run["id"]) / "items.json", [{k: i[k] for k in ("id", "image", "mask", "dhash", "furniture", "caption")} for i in items])
        return run

    def match_adapter(self, profile: dict, run_id: str) -> dict:
        """To train an old adapter further, the new one must have the same size and cover the same layers."""
        old = self.get(run_id)
        self.adapter(old)
        if not old["profile"]:
            raise SozoError(f"{run_id} has no adapter to start from")
        shape = {k: v for k, v in old["profile"]["advanced"].items() if k in SHAPE}
        return {**profile, "lora": old["profile"]["lora"],
                "advanced": {**{k: v for k, v in profile["advanced"].items() if k not in SHAPE}, **shape}}

    def baseline(self, style: str) -> dict:
        """The run for plain SDXL in this style (made the first time it is needed)"""
        return next((r for r in self.all() if r["kind"] == "baseline" and r["style"] == style), None) or self.create_baseline(style)

    def test_dir(self, run_id: str, key: str) -> Path:
        r = self.get(run_id)["tests"].get(key, {})
        return self.dir(run_id) / r.get("folder", f"tests/{Path(key).name}")

    def download(self, run: dict) -> Path:
        """The adapter with the run's name as its file name"""
        path = self.adapter(run)
        named = path.with_name(f"{run['id']}.safetensors")
        if not named.exists() or not named.samefile(path):
            named.unlink(missing_ok=True)
            try:
                named.hardlink_to(path)
            except OSError:
                shutil.copyfile(path, named)
        return named

    def create_baseline(self, style: str) -> dict:
        if style not in Vocab.load(self.ws).styles:
            raise SozoError(f"There is no style named {style}")
        return self._create(f"baseline-{style}", {"kind": "baseline", "style": style, "profile_name": None, "profile": None,
                                                  "dataset": None, "images": None, "note": "Plain SDXL, no adapter"})

    def adapter(self, run: dict, checkpoint: str | None = None) -> Path | None:
        if run["kind"] == "baseline":
            return None
        path = self.dir(run["id"]) / (f"checkpoints/{Path(checkpoint).name}.safetensors" if checkpoint else "adapter.safetensors")
        if not path.exists():
            raise SozoError(f"Run {run['id']} has no adapter file yet")
        return path

    def adapter_choices(self) -> list[tuple[str, str]]:
        """[(label, value)] where value = run_id or run_id@checkpoint"""
        out = [("Plain SDXL (no adapter)", "none")]
        for r in reversed(self.all()):
            d = self.dir(r["id"])
            if (d / "adapter.safetensors").exists():
                out.append((r["id"], r["id"]))
                out += [(f"{r['id']} @ {c.stem}", f"{r['id']}@{c.stem}") for c in sorted((d / "checkpoints").glob("*.safetensors"))]
        return out

    # ------------------------------------------------ compare scores
    def baseline_for(self, run: dict, result: dict) -> tuple[dict, str] | None:
        """(run, test key) of the newest plain SDXL test under exactly the same conditions"""
        if run["kind"] == "baseline":
            return None
        same = [(r, k) for r in self.all() if r["kind"] == "baseline" for k, t in r["tests"].items() if t["fingerprint"] == result["fingerprint"]]
        return same[-1] if same else None

    def best(self, style: str) -> tuple[dict, str] | None:
        """(run, test key) with the highest score, among tests under the same conditions as the newest one"""
        scored = [(r, k, t) for r in self.all() if r["style"] == style and r["kind"] == "train"
                  for k, t in r["tests"].items() if t["use"] == "test"]
        if not scored:
            return None
        full = [x for x in scored if not x[2]["quick"]] or scored
        latest = max(full, key=lambda x: x[2]["time"])[2]["fingerprint"]
        return max((x for x in full if x[2]["fingerprint"] == latest), key=lambda x: x[2]["score"])[:2]


def training_items(ws: Workspace, version: str, style: str) -> list[dict]:
    items = [i for i in Dataset(ws).version(version)["items"] if i["style"] == style]
    if not items:
        raise SozoError(f"Dataset {version} has no images in the style {style}")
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
        raise SozoError("Give the profile a name first")
    path = ws.profile_path(clean)
    if path.exists():
        raise SozoError(f"There is already a config file named {clean}. Choose another name.")
    write_text(path, text)
    return path
