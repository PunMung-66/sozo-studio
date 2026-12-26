"""Dataset: รายการภาพ (item) ตั้งแต่ภาพดิบจนพร้อมเทรน และเวอร์ชันของ dataset

    data/raw/          ภาพต้นฉบับ ไม่ถูกแก้
    data/objects/      ภาพ 1024x1024 และ mask เก็บตามแฮช
    data/items/*.json  1 ไฟล์ = 1 ภาพ + 1 เฟอร์นิเจอร์
    data/versions/     v001.json, v002.json, ... รายการของแต่ละเวอร์ชัน (แก้ไม่ได้หลังสร้าง)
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

STAGES = {"mask": "รอวาดกรอบ", "caption": "รอ caption", "review": "รอตรวจ", "ready": "พร้อมเทรน"}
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
    """ข้อความที่ใช้เทรนจริง รูปแบบเดียวกับ prompt ตอนเทส: '<style>, <caption>'"""
    return f"{item['style']}, {item['caption']}"


class Dataset:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.items_dir = ws.data / "items"
        self.versions_dir = ws.data / "versions"

    # ------------------------------------------------ รายการ
    def items(self) -> list[dict]:
        return [read_json(p) for p in sorted(self.items_dir.glob("*.json")) if p.stat().st_size]

    def get(self, item_id: str) -> dict:
        item = read_json(self.items_dir / f"{Path(item_id).name}.json")
        if item is None:
            raise SozoError(f"ไม่พบภาพ {item_id}")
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
        """ใช้ภาพเดิมกับเฟอร์นิเจอร์อีกชิ้นในภาพ"""
        src = self.get(item_id)
        Vocab.load(self.ws).parts(furniture)
        return self.save({**src, "id": self._new_id(furniture), "furniture": furniture, "mask": None, "box": None,
                          "caption": "", "draft": "", "approved": False, "created": now()})

    def recrop(self, item_id: str, position: float, zoom: float) -> dict:
        item = self.get(item_id)
        square = crop_square(open_photo(self.ws.data / item["raw"]), self.ws.studio["dataset"]["size"], position, zoom)
        image = save_object(self.ws, square)
        if image != item["image"]:      # ภาพขยับแล้ว mask เดิมไม่ตรง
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
            raise SozoError("mask ว่าง ระบายบริเวณเฟอร์นิเจอร์ก่อน")
        item.update(mask=save_object(self.ws, mask), box=box, approved=False)
        return self.save(item)

    def set_caption(self, item_id: str, caption: str, approve: bool = False, draft: bool = False) -> dict:
        item = self.get(item_id)
        text = ", ".join(" ".join(t.lower().split()) for t in caption.split(",") if t.strip())
        if approve and not (text and item["mask"]):
            raise SozoError("ต้องมีทั้งกรอบเฟอร์นิเจอร์และ caption ก่อนถึงจะยืนยันได้")
        item.update(caption=text, approved=approve)
        if draft:
            item["draft"] = text
        return self.save(item)

    def delete(self, item_id: str) -> None:
        """ย้ายไป data/trash ไม่ได้ลบทิ้ง"""
        item = self.get(item_id)
        trash = self.ws.data / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        (self.items_dir / f"{item['id']}.json").replace(trash / f"{item['id']}-{int(time.time())}.json")

    # ------------------------------------------------ เวอร์ชัน
    def versions(self) -> list[dict]:
        return [read_json(p) for p in sorted(self.versions_dir.glob("v*.json"))]

    def version(self, name: str) -> dict:
        v = read_json(self.versions_dir / f"{Path(name).name}.json")
        if v is None:
            raise SozoError(f"ไม่พบ dataset เวอร์ชัน {name}")
        return v

    def create_version(self, note: str = "") -> dict:
        ready = [i for i in self.items() if stage(i) == "ready"]
        if not ready:
            raise SozoError("ยังไม่มีภาพที่พร้อมเทรน (ต้องมีกรอบ และ caption ที่กดยืนยันแล้ว)")
        old = self.versions()
        if old and self._key(old[-1]["items"]) == self._key(ready):
            raise SozoError(f"ข้อมูลเหมือน {old[-1]['name']} ทุกอย่าง ไม่ต้องสร้างเวอร์ชันใหม่")
        name = f"v{max([int(v['name'][1:]) for v in old], default=0) + 1:03d}"
        v = {"name": name, "note": note, "created": now(), "items": ready}
        write_json(self.versions_dir / f"{name}.json", v)
        return v

    @staticmethod
    def _key(items: list[dict]) -> dict:
        return {i["id"]: (i["image"], i["mask"], training_caption(i)) for i in items}

    def restore(self, name: str) -> dict:
        """เอาข้อมูลของเวอร์ชันเก่ากลับมาแก้ต่อ ของปัจจุบันถูกสำรองไว้ใน versions/backup-*.json"""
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
        return {"เพิ่ม": sorted(set(y) - set(x)), "หายไป": sorted(set(x) - set(y)),
                "แก้ไข": sorted(k for k in set(x) & set(y) if x[k] != y[k])}

    # ------------------------------------------------ ตรวจ
    def similar_to(self, item: dict, rooms: dict) -> list[str]:
        """ภาพเทสที่หน้าตาเหมือนภาพเทรนนี้"""
        return [name for name, r in rooms.items() if r.get("dhash") and hash_distance(item["dhash"], r["dhash"]) <= SIMILAR]


def count_by(items: list[dict], *keys: str) -> dict:
    out: dict = {}
    for i in items:
        k = tuple(i[x] for x in keys)
        out[k] = out.get(k, 0) + 1
    return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9ก-๙]+", "-", text.lower()).strip("-")[:40]
