"""Dataset: the list of images (items), from raw photo to ready for training, and the dataset versions

    data/raw/          original photos, never changed
    data/objects/      1024x1024 images and masks, stored by hash
    data/items/*.json  1 file = 1 image + 1 piece of furniture
    data/versions/     v001.json, v002.json, ... the items in each version (never changed after it is made)
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from PIL import Image

from .config import SozoError, Workspace, read_json, write_json
from .images import (SIMILAR, box_mask, crop_square, dhash, hash_distance, load_object, mask_box, open_photo,
                     save_object)
from .vocab import Vocab

STAGES = {"mask": "Needs a box", "caption": "Needs a caption", "review": "Needs review", "ready": "Ready to train"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def stage(item: dict) -> str:
    if not item.get("mask"):
        return "mask"
    if not item.get("caption"):
        return "caption"
    return "ready" if item.get("approved") else "review"


def training_caption(item: dict) -> str:
    """The text used in training. Same format as the test prompts: '<style>, <caption>'"""
    return f"{item['style']}, {item['caption']}"


class Dataset:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.items_dir = ws.data / "items"
        self.versions_dir = ws.data / "versions"

    # ------------------------------------------------ items
    def items(self) -> list[dict]:
        return [read_json(p) for p in sorted(self.items_dir.glob("*.json")) if p.stat().st_size]

    def get(self, item_id: str) -> dict:
        item = read_json(self.items_dir / f"{Path(item_id).name}.json")
        if item is None:
            raise SozoError(f"Image {item_id} not found")
        return item

    def save(self, item: dict) -> dict:
        item["updated"] = now()
        write_json(self.items_dir / f"{item['id']}.json", item)
        return item

    def _new_id(self, furniture: str) -> str:
        self.items_dir.mkdir(parents=True, exist_ok=True)
        slug = furniture.replace(" ", "-")
        n = max([int(p.stem.split("-")[0]) for p in self.items_dir.glob("[0-9]*.json")], default=0)
        while True:
            n += 1
            try:
                (self.items_dir / f"{n:04d}-{slug}.json").touch(exist_ok=False)
                return f"{n:04d}-{slug}"
            except FileExistsError:
                continue

    def import_photo(self, path: str | Path, style: str, furniture: str) -> dict:
        path = Path(path)
        im = open_photo(path)
        Vocab.load(self.ws).parts(furniture)
        size = self.ws.studio["dataset"]["size"]
        square = crop_square(im, size)
        item_id = self._new_id(furniture)
        raw = self.ws.data / "raw" / f"{item_id}{path.suffix.lower()}"
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, raw)
        return self.save({
            "id": item_id, "source": path.name, "raw": f"raw/{raw.name}", "raw_size": list(im.size),
            "style": style, "furniture": furniture, "crop": {"position": 0.5, "zoom": 1.0},
            "image": save_object(self.ws, square), "dhash": dhash(square), "mask": None, "box": None,
            "caption": "", "draft": "", "approved": False, "created": now()})

    def copy_for(self, item_id: str, furniture: str) -> dict:
        """Use the same image for another piece of furniture in it."""
        src = self.get(item_id)
        Vocab.load(self.ws).parts(furniture)
        return self.save({**src, "id": self._new_id(furniture), "furniture": furniture, "mask": None, "box": None,
                          "caption": "", "draft": "", "approved": False, "created": now()})

    def recrop(self, item_id: str, position: float, zoom: float) -> dict:
        item = self.get(item_id)
        square = crop_square(open_photo(self.ws.data / item["raw"]), self.ws.studio["dataset"]["size"], position, zoom)
        image = save_object(self.ws, square)
        if image != item["image"]:      # the image moved, so the old mask no longer fits
            item.update(image=image, dhash=dhash(square), mask=None, box=None, approved=False)
        item["crop"] = {"position": position, "zoom": zoom}
        return self.save(item)

    def set_box(self, item_id: str, box: list[int]) -> dict:
        item = self.get(item_id)
        size = load_object(self.ws, item["image"]).size
        item.update(mask=save_object(self.ws, box_mask(size, box)), box=list(box), approved=False)
        return self.save(item)

    def set_mask(self, item_id: str, mask: Image.Image) -> dict:
        item = self.get(item_id)
        size = load_object(self.ws, item["image"]).size
        mask = mask.convert("L").resize(size, Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
        if not (box := mask_box(mask)):
            raise SozoError("The mask is empty. Paint over the furniture first.")
        item.update(mask=save_object(self.ws, mask), box=box, approved=False)
        return self.save(item)

    def set_caption(self, item_id: str, caption: str, approve: bool = False, draft: bool = False) -> dict:
        item = self.get(item_id)
        text = ", ".join(" ".join(t.lower().split()) for t in caption.split(",") if t.strip())
        if approve and not (text and item["mask"]):
            raise SozoError("Add a box and a caption before you approve")
        item.update(caption=text, approved=approve)
        if draft:
            item["draft"] = text
        return self.save(item)

    def delete(self, item_id: str) -> None:
        """Move to data/trash. Nothing is deleted."""
        item = self.get(item_id)
        trash = self.ws.data / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        (self.items_dir / f"{item['id']}.json").replace(trash / f"{item['id']}-{int(time.time())}.json")

    # ------------------------------------------------ versions
    def versions(self) -> list[dict]:
        return [read_json(p) for p in sorted(self.versions_dir.glob("v*.json"))]

    def version(self, name: str) -> dict:
        v = read_json(self.versions_dir / f"{Path(name).name}.json")
        if v is None:
            raise SozoError(f"Dataset version {name} not found")
        return v

    def create_version(self, note: str = "") -> dict:
        ready = [i for i in self.items() if stage(i) == "ready"]
        if not ready:
            raise SozoError("No images are ready to train yet (each one needs a box and an approved caption)")
        old = self.versions()
        if old and self._key(old[-1]["items"]) == self._key(ready):
            raise SozoError(f"Nothing has changed since {old[-1]['name']}, so there is no need for a new version")
        name = f"v{max([int(v['name'][1:]) for v in old], default=0) + 1:03d}"
        v = {"name": name, "note": note, "created": now(), "items": ready}
        write_json(self.versions_dir / f"{name}.json", v)
        return v

    @staticmethod
    def _key(items: list[dict]) -> dict:
        return {i["id"]: (i["image"], i["mask"], training_caption(i)) for i in items}

    def restore(self, name: str) -> dict:
        """Bring back an old version to edit. The current items are saved in versions/backup-*.json first."""
        v = self.version(name)
        current = self.items()
        write_json(self.versions_dir / f"backup-{time.strftime('%Y%m%d-%H%M%S')}.json",
                   {"name": "backup", "created": now(), "items": current})
        keep = {i["id"] for i in v["items"]}
        for i in current:
            if i["id"] not in keep:
                self.delete(i["id"])
        for i in v["items"]:
            write_json(self.items_dir / f"{i['id']}.json", i)
        return v

    def diff(self, a: str, b: str) -> dict:
        x, y = self._key(self.version(a)["items"]), self._key(self.version(b)["items"])
        return {"added": sorted(set(y) - set(x)), "removed": sorted(set(x) - set(y)),
                "changed": sorted(k for k in set(x) & set(y) if x[k] != y[k])}

    # ------------------------------------------------ checks
    def similar_to(self, item: dict, rooms: dict) -> list[str]:
        """Test images that look the same as this training image."""
        return [name for name, r in rooms.items() if r.get("dhash") and hash_distance(item["dhash"], r["dhash"]) <= SIMILAR]


def count_by(items: list[dict], *keys: str) -> dict:
    out: dict = {}
    for i in items:
        k = tuple(i[x] for x in keys)
        out[k] = out.get(k, 0) + 1
    return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9ก-๙]+", "-", text.lower()).strip("-")[:40]     # names may also use Thai letters
