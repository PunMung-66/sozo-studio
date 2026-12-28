"""Dataset: the images (items), their folders, and the dataset versions

    data/raw/              original photos, never changed
    data/objects/          1024x1024 images and masks, stored by hash and shared by everything that uses them
    data/items/*.json      1 file = 1 image + 1 piece of furniture. The file name is the image ID: 0001, or T0001 with letters in front
    data/folders.json      folder name -> type (train or test). An image is in one folder or in none.
    data/versions/         v001.json, v002.json, ... the images in each version (locked once a training run uses it)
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

STAGES = {"mask": "Needs a box", "caption": "Needs a caption", "review": "Needs review", "ready": "Approved"}
STATUSES = {"draft": "Draft", "ready": "Ready to train", "no": "Not for training"}
FOLDER_TYPES = {"train": "Training images", "test": "Test images"}
NO_FOLDER = "No folder yet"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CUT_ALERT = 0.30        # tell the user when the square crop cuts off more than this part of a photo
LETTERS = ("T", "H", "A", "S")     # offered first in the letter list; any other 1 to 3 letters work too
TOO_SMALL = 768         # shorter side in pixels: below this a photo is clearly blurry at 1024


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def stage(item: dict) -> str:
    if not item.get("mask"):
        return "mask"
    if not (item.get("caption") and item.get("furniture")):
        return "caption"
    return "ready" if item.get("approved") else "review"


def short_id(item: dict) -> str:
    """The ID without the furniture name that the first version of Studio put after it"""
    return item["id"].split("-")[0]


def split_id(text: str) -> tuple[str, int | None]:
    """'t1' -> ('T', 1), 'T' -> ('T', None), '12' -> ('', 12)"""
    m = re.fullmatch(r"([A-Z]{0,3})([0-9]{0,6})", "".join(text.split()).upper())
    if not m or (m[2] and not int(m[2])):
        raise SozoError("An ID is a number with up to 3 letters (A to Z) in front, for example 0012 or T0012")
    return m[1], int(m[2]) if m[2] else None


def training_caption(item: dict) -> str:
    """The text used in training. Same format as the test prompts: '<style>, <caption>'"""
    return f"{item['style']}, {item['caption']}"


def same_photo(a: dict, b: dict) -> bool:
    return a["image"] == b["image"] or hash_distance(a["dhash"], b["dhash"]) <= SIMILAR


class Dataset:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.items_dir = ws.data / "items"
        self.versions_dir = ws.data / "versions"
        self.folders_file = ws.data / "folders.json"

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

    def letters(self) -> list[str]:
        """The letters to choose from: the usual ones, then others already in use"""
        used = {re.match("[A-Z]*", p.stem)[0] for p in self.items_dir.glob("*.json")}
        return [*LETTERS, *sorted(used - {"", *LETTERS})]

    def _kept_ids(self) -> dict[str, set]:
        """{ID: {(image, furniture)}} of the images in versions, trainings and tests.
        A deleted image can still be in one of these, so its ID must not be given to another image."""
        out: dict = {}
        for v in self.versions():
            for i in v["items"]:
                out.setdefault(short_id(i), set()).add((i["image"], i["furniture"]))
            for name in v["left_out"]:
                out.setdefault(name.split("-")[0], set()).add(("left out", ""))
        for p in self.ws.runs.glob("*/items.json"):
            for i in read_json(p):
                out.setdefault(short_id(i), set()).add((i["image"], i["furniture"]))
        for p in self.ws.runs.glob("*/**/tasks.json"):
            for t in read_json(p):
                out.setdefault(str(t.get("prompt_id", "")).split("-")[0], set()).add((t["image"], t.get("meta", {}).get("furniture")))
        return out

    def _new_id(self, letter: str = "") -> str:
        """The lowest free number with this letter, so the number of a deleted image is used again.
        The empty file made here keeps the ID until the image is saved."""
        letter = split_id(letter)[0]
        self.items_dir.mkdir(parents=True, exist_ok=True)
        taken = {p.stem.split("-")[0] for p in self.items_dir.glob("*.json")} | set(self._kept_ids())
        n = 0
        while True:
            n += 1
            name = f"{letter}{n:04d}"
            if name in taken:
                continue
            try:
                (self.items_dir / f"{name}.json").touch(exist_ok=False)
            except FileExistsError:
                continue
            return name

    def change_id(self, item_id: str, text: str) -> dict:
        """Give an image another ID, for example T0012. Only letters ('T') means the next free number with them.
        Test sets and versions follow. Trainings and tests that are done keep the ID they had."""
        item = self.get(item_id)
        letter, number = split_id(text)
        if not letter and number is None:
            raise SozoError("Type the new ID first, for example T0012")
        name = f"{letter}{number:04d}" if number else ""
        if short_id(item) == name or (not name and re.match("[A-Z]*", item["id"])[0] == letter):
            return item
        if name:
            taken = any(p.stem.split("-")[0] == name for p in self.items_dir.glob("*.json"))
            if taken or self._kept_ids().get(name, set()) - {(item["image"], item["furniture"])}:
                why = "another image has it" if taken else "a version, a training or a test still uses it for another image"
                raise SozoError(f"You cannot use {name}, because {why}. Type only {letter} to get the next free number."
                                if letter else f"You cannot use {name}, because {why}.")
            try:
                (self.items_dir / f"{name}.json").touch(exist_ok=False)
            except FileExistsError:
                raise SozoError(f"You cannot use {name}, because another image has it.") from None
        else:
            name = self._new_id(letter)
        old = item["id"]
        # first_id keeps the test code the same, so new scores can still be compared with old ones
        new = self.save({**item, "id": name, "first_id": item.get("first_id", old)})
        for p in self.ws.tests.glob("*.json"):
            t = read_json(p)
            if any(i["image"] == old for i in t["images"]):
                write_json(p, {**t, "images": [{**i, "image": name} if i["image"] == old else i for i in t["images"]]})
        for v in self.versions():
            if old in v["left_out"] or any(i["id"] == old for i in v["items"]):
                self._write(v, items=[{**i, "id": name} if i["id"] == old else i for i in v["items"]],
                            left_out=sorted(name if i == old else i for i in v["left_out"]))
        (self.items_dir / f"{old}.json").unlink()
        return new

    def _raw_path(self, item_id: str, suffix: str) -> Path:
        """Where to keep the original photo. The name can be taken by an image that had this ID before."""
        folder, n = self.ws.data / "raw", 1
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{item_id}{suffix}"
        while path.exists():
            n += 1
            path = folder / f"{item_id}_{n}{suffix}"
        return path

    def import_photo(self, path: str | Path, style: str, furniture: str = "", batch: str = "", letter: str = "") -> dict:
        path = Path(path)
        im = open_photo(path)
        if furniture:
            Vocab.load(self.ws).parts(furniture)
        square = crop_square(im, self.ws.studio["dataset"]["size"])
        item_id = self._new_id(letter)
        raw = self._raw_path(item_id, path.suffix.lower())
        shutil.copyfile(path, raw)
        return self.save({
            "id": item_id, "source": path.name, "raw": f"raw/{raw.name}", "raw_size": list(im.size), "batch": batch or now(),
            "style": style, "furniture": furniture, "folder": None, "crop": {"position": 0.5, "zoom": 1.0},
            "image": save_object(self.ws, square), "dhash": dhash(square), "mask": None, "box": None,
            "caption": "", "draft": "", "approved": False, "created": now()})

    def copy_for(self, item_id: str, furniture: str) -> dict:
        """Use the same image for another piece of furniture in it. It stays in the same folder, so training and test never mix."""
        src = self.get(item_id)
        Vocab.load(self.ws).parts(furniture)
        src.pop("first_id", None)
        return self.save({**src, "id": self._new_id(re.match("[A-Z]*", src["id"])[0]), "furniture": furniture, "mask": None, "box": None,
                          "caption": "", "draft": "", "approved": False, "created": now()})

    def recrop(self, item_id: str, position: float, zoom: float) -> dict:
        item = self.get(item_id)
        square = crop_square(open_photo(self.ws.data / item["raw"]), self.ws.studio["dataset"]["size"], position, zoom)
        image = save_object(self.ws, square)
        if image != item["image"]:      # the image moved, so the old mask no longer fits
            item.update(image=image, dhash=dhash(square), mask=None, box=None, approved=False)
        item["crop"] = {"position": position, "zoom": zoom, "checked": True}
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
        box = mask_box(mask)       # None when everything was erased: the image needs a box again
        item.update(mask=save_object(self.ws, mask) if box else None, box=box, approved=False)
        return self.save(item)

    def set_caption(self, item_id: str, caption: str, approve: bool = False, draft: bool = False, furniture: str | None = None) -> dict:
        item = self.get(item_id)
        if furniture:
            Vocab.load(self.ws).parts(furniture)
            item["furniture"] = furniture
        text = ", ".join(" ".join(t.lower().split()) for t in caption.split(",") if t.strip())
        if approve and not (text and item["mask"] and item["furniture"]):
            raise SozoError("Choose the furniture, draw a box and write a caption before you approve")
        item.update(caption=text, approved=approve)
        if draft:
            item["draft"] = text
        return self.save(item)

    # ------------------------------------------------ size check
    def size_alerts(self) -> tuple[list[tuple[dict, str]], int]:
        """([(item, what to look at)], how many images were in the newest upload)"""
        items, size = self.items(), self.ws.studio["dataset"]["size"]
        batch = max((i.get("batch", "") for i in items), default="")
        newest = [i for i in items if batch and i.get("batch") == batch]
        out = []
        for i in newest:
            w, h = i["raw_size"]
            cut, short = 1 - min(w, h) / max(w, h), min(w, h)
            if load_object(self.ws, i["image"]).size != (size, size):
                out.append((i, f"was not saved as {size} × {size}. Delete it and add it again."))
            if cut > CUT_ALERT and not i["crop"].get("checked"):
                out.append((i, f"is {w} × {h}. {cut:.0%} is cut off to make it square. Check the part to keep below."))
            if short < TOO_SMALL:
                out.append((i, f"is {w} × {h}. This is too small, so it will look blurry at {size} × {size}. Use a bigger photo if you can."))
            elif short < size:
                out.append((i, f"is {w} × {h}. This is a little small, so it may look soft at {size} × {size}."))
            if twins := [t["id"] for t in items if t["id"] != i["id"] and t["raw"] != i["raw"] and same_photo(t, i)]:
                out.append((i, f"looks the same as {', '.join(twins[:3])}."))
        return out, len(newest)

    # ------------------------------------------------ folders
    def folders(self) -> dict[str, str]:
        """{name: 'train' or 'test'}"""
        return read_json(self.folders_file, {})

    def is_test(self, item: dict) -> bool:
        return self.folders().get(item.get("folder")) == "test"

    def create_folder(self, name: str, kind: str = "train") -> str:
        name, all_ = " ".join(name.split())[:40], self.folders()
        if not name:
            raise SozoError("Give the folder a name first")
        if name.lower() in {n.lower() for n in [*all_, NO_FOLDER, "All images"]}:
            raise SozoError(f"There is already a folder named {name}")
        write_json(self.folders_file, {**all_, name: "test" if kind == "test" else "train"})
        return name

    def rename_folder(self, old: str, new: str) -> str:
        kind = self._folder(old)
        if " ".join(new.split()) == old:
            return old
        name = self.create_folder(new, kind)
        for i in self.items():
            if i.get("folder") == old:
                self.save({**i, "folder": name})
        for v in self.versions():
            if old in v.get("folders", []):
                self._write(v, folders=[name if f == old else f for f in v["folders"]])
        write_json(self.folders_file, {(name if n == old else n): k for n, k in self.folders().items() if n != name})
        return name

    def delete_folder(self, name: str) -> None:
        """The images stay, with no folder."""
        self._folder(name)
        inside = [i for i in self.items() if i.get("folder") == name]
        self.move([i["id"] for i in inside], None)
        write_json(self.folders_file, {n: k for n, k in self.folders().items() if n != name})

    def _folder(self, name: str) -> str:
        if name not in self.folders():
            raise SozoError(f"There is no folder named {name}")
        return self.folders()[name]

    def move(self, ids: list[str], folder: str | None) -> list[str]:
        """Move images to a folder (None = no folder). Returns the unused versions that lost an image because of it.

        A photo in a test folder must not be anywhere else, so the test never uses a photo the model has seen in training.
        """
        kind = self._folder(folder) if folder else "train"
        items, folders = self.items(), self.folders()
        moving = [self.get(i) for i in ids]
        if not moving:
            raise SozoError("Pick some images first")
        names, sets = {i["id"] for i in moving}, self.in_test_sets()
        if kind != "test" and (used := sorted(i for i in names if i in sets)):
            raise SozoError(f"These images are in a test set: {', '.join(f'{i} ({sets[i][0][0]})' for i in used[:5])}. Take them out of it first.")
        clash = []
        for m in moving:
            for o in items:
                other = folders.get(o.get("folder"), "train")
                if o["id"] not in names and o.get("folder") != folder and "test" in (kind, other) and same_photo(m, o):
                    clash.append(f"{m['id']} is the same photo as {o['id']} ({o.get('folder') or NO_FOLDER})")
        if clash:
            raise SozoError("A test photo must not be in any other folder. " + "; ".join(clash[:5]) + ". Move them together, or delete one of them.")
        if kind == "test" and (seen := [m["id"] for m in moving if any(same_photo(m, t) for t in self.trained())]):
            raise SozoError(f"The model has already trained on these images, so they cannot be test images: {', '.join(seen[:8])}")
        vocab = Vocab.load(self.ws).furniture
        for m in moving:
            m["folder"] = folder
            if folder in vocab and not m["furniture"]:
                m["furniture"] = folder
            self.save(m)
        touched = []
        if kind == "test":
            for v in self.versions():
                keep = [i for i in v["items"] if i["id"] not in names]
                if len(keep) != len(v["items"]) and not self.used_by(v["name"]):
                    self._write(v, items=keep, status=v["status"] if keep else "draft")
                    touched.append(v["name"])
        return touched

    def in_test_sets(self) -> dict[str, list[tuple[str, str]]]:
        """{image id: [(test set name, use)]}"""
        out: dict = {}
        for p in sorted(self.ws.tests.glob("*.json")):
            t = read_json(p)
            for i in t["images"]:
                out.setdefault(i["image"], []).append((t["name"], t["use"]))
        return out

    def trained(self) -> list[dict]:
        """Every image a training run has used (also from versions that are deleted now)"""
        out = {}
        for p in self.ws.runs.glob("*/run.json"):
            run = read_json(p)
            if run["kind"] != "train":
                continue
            used = read_json(p.parent / "items.json")
            if used is None:        # runs made before items.json was kept
                used = (read_json(self.versions_dir / f"{run['dataset']}.json") or {"items": []})["items"]
            out.update({i["image"]: i for i in used})
        return list(out.values())

    # ------------------------------------------------ delete for good
    def references(self, skip_items: set = frozenset(), skip_version: str = "") -> set[str]:
        """Every stored image and mask that something still uses"""
        used = {x for i in self.items() if i["id"] not in skip_items for x in (i["image"], i["mask"])}
        used |= {x for v in self.versions() if v["name"] != skip_version for i in v["items"] for x in (i["image"], i["mask"])}
        for p in self.ws.runs.glob("*/**/tasks.json"):
            used |= {x for t in read_json(p) for x in (t["image"], t.get("mask"))}
        for p in self.ws.jobs.glob("*.json"):
            if p.stat().st_size and (j := read_json(p)).get("image"):
                used |= {j["image"], j["mask"]}
        for p in (self.ws.data / "trash").glob("*.json"):       # images removed by older versions of Studio
            used |= {(i := read_json(p))["image"], i["mask"]}
        return used - {None}

    def size_of(self, rels) -> int:
        return sum(p.stat().st_size for r in rels if (p := self.ws.data / r).exists())

    def _erase(self, rels) -> None:
        for r in rels:
            (self.ws.data / r).unlink(missing_ok=True)
            if r.startswith("objects/"):
                for t in (self.ws.data / "thumbs").glob(f"{Path(r).stem}-*.jpg"):
                    t.unlink(missing_ok=True)

    def _erasable_with_items(self, ids: list[str]) -> set[str]:
        gone = [self.get(i) for i in ids]
        names = {i["id"] for i in gone}
        raw = {i["raw"] for i in gone} - {i["raw"] for i in self.items() if i["id"] not in names}
        return raw | ({x for i in gone for x in (i["image"], i["mask"]) if x} - self.references(names))

    def images_size(self, ids: list[str]) -> int:
        return self.size_of(self._erasable_with_items(ids))

    def check_deletable(self, ids: list[str]) -> None:
        sets = self.in_test_sets()
        if used := [i for i in ids if i in sets]:
            raise SozoError(f"These images are in a test set: {', '.join(f'{i} ({sets[i][0][0]})' for i in used[:5])}. "
                            "First open the Test images tab, click the image and take it out of the set. Then you can delete it.")

    def shares_photo(self, ids: list[str]) -> list[str]:
        """Which of these use the same original photo as an image that stays"""
        kept = {i["raw"] for i in self.items() if i["id"] not in ids}
        return [i for i in ids if self.get(i)["raw"] in kept]

    def delete_images(self, ids: list[str]) -> int:
        """Delete images for good, with their original photos. Versions that use them keep their own cropped image. Returns bytes freed."""
        if not ids:
            raise SozoError("Pick some images first")
        self.check_deletable(ids)
        files = self._erasable_with_items(ids)
        size = self.size_of(files)
        for i in ids:
            (self.items_dir / f"{self.get(i)['id']}.json").unlink()
        for v in self.versions():       # the number is free now, and a new image with it must not be left out
            if set(v["left_out"]) & set(ids):
                self._write(v, left_out=[i for i in v["left_out"] if i not in ids])
        self._erase(files)
        return size

    # ------------------------------------------------ versions
    def versions(self) -> list[dict]:
        return [{"status": "ready", "folders": [], "left_out": [], **read_json(p)} for p in sorted(self.versions_dir.glob("v[0-9]*.json"))]

    def version(self, name: str) -> dict:
        v = next((v for v in self.versions() if v["name"] == name), None)
        if v is None:
            raise SozoError(f"Dataset version {name} not found. It may have been deleted.")
        return v

    def _write(self, v: dict, **changes) -> dict:
        v = {**v, **changes, "updated": now()}
        write_json(self.versions_dir / f"{v['name']}.json", v)
        return v

    def used_by(self, name: str) -> list[str]:
        """The training runs that use this version. A used version is locked."""
        return [r["id"] for p in sorted(self.ws.runs.glob("*/run.json")) if (r := read_json(p)).get("dataset") == name]

    def candidates(self, folders: list[str]) -> list[dict]:
        """Approved images in these training folders"""
        types = self.folders()
        return [i for i in self.items() if stage(i) == "ready" and (i.get("folder") or NO_FOLDER) in folders
                and types.get(i.get("folder")) != "test"]

    def create_version(self, note: str = "", folders: list[str] = (), left_out: list[str] = (), status: str = "draft") -> dict:
        gone = read_json(self.versions_dir / "deleted.json", [])
        n = max([int(x[1:]) for x in [*(v["name"] for v in self.versions()), *gone]], default=0) + 1
        v = {"name": f"v{n:03d}", "note": note, "created": now(), "status": "draft", "folders": [], "left_out": [], "items": []}
        return self.save_version(v, folders, left_out, status, note)

    def save_version(self, v: dict | str, folders: list[str], left_out: list[str], status: str, note: str) -> dict:
        """Take the images in these folders as they are now. A locked version can only change its status and note."""
        v = self.version(v) if isinstance(v, str) else v
        if status not in STATUSES:
            raise SozoError(f"The status must be one of {', '.join(STATUSES.values())}")
        if self.used_by(v["name"]):
            return self._write(v, status=status, note=note)
        items = [i for i in self.candidates(list(folders)) if i["id"] not in set(left_out)]
        if status == "ready":
            self.check_items(items)
        return self._write(v, items=items, folders=list(folders), left_out=sorted(set(left_out)), status=status, note=note)

    def save_details(self, name: str, status: str, note: str) -> dict:
        """Change only the status and note, and keep the images as they are."""
        v = self.version(name)
        if status == "ready":
            self.check_items(v["items"])
        return self._write(v, status=status, note=note)

    def check_items(self, items: list[dict]) -> None:
        if not items:
            raise SozoError("This version has no images. Choose folders with approved images (each one needs a box and an approved caption).")
        tests = [i for i in self.items() if self.is_test(i)]
        if same := [f"{i['id']} ~ {t['id']}" for i in items for t in tests if same_photo(i, t)]:
            raise SozoError("Some images are the same as test images, so the score would be too high: " + ", ".join(same[:6]))

    def copy_version(self, name: str) -> dict:
        v = self.version(name)
        new = self.create_version(f"Copy of {name}. {v['note']}".strip())
        return self._write(new, items=v["items"], folders=v["folders"], left_out=v["left_out"])

    def version_files(self, name: str) -> tuple[set[str], int]:
        """(image files that only this version uses, how many of its images that is)"""
        v, used = self.version(name), self.references(skip_version=name)
        files = {x for i in v["items"] for x in (i["image"], i["mask"])} - used - {None}
        return files, sum(bool({i["image"], i["mask"]} & files) for i in v["items"])

    def delete_version(self, name: str) -> tuple[set[str], int]:
        """Delete a version and the cropped images and masks only it uses. Original photos stay. Returns (files, bytes freed)."""
        self.version(name)
        for p in self.ws.jobs.glob("*-train.json"):
            if p.stat().st_size and (j := read_json(p))["status"] in ("queued", "running") and j["run"] in self.used_by(name):
                raise SozoError(f"{j['run']} is waiting or training on {name} right now. Wait for it to finish, or cancel it on the Train page.")
        files, _ = self.version_files(name)
        size, record = self.size_of(files), self.versions_dir / "deleted.json"
        write_json(record, sorted({*read_json(record, []), name}))
        (self.versions_dir / f"{name}.json").unlink()
        self._erase(files)
        return files, size


def count_by(items: list[dict], *keys: str) -> dict:
    out: dict = {}
    for i in items:
        k = tuple(i[x] for x in keys)
        out[k] = out.get(k, 0) + 1
    return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9ก-๙]+", "-", text.lower()).strip("-")[:40]     # names may also use Thai letters
