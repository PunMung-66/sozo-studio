"""Test sets: which test images to generate, and the questions Qwen answers about each one

    tests/<name>.json      {"name", "use": "test" or "holdout",
                            "images": [{"image": "0051", "caption": "...",
                                        "questions": [{"id": 1, "text": "...", "depends_on": []}, ...]}]}

Images come from test folders only. The test prompt is always the caption the image has on the Dataset page.
The caption saved here is the one the questions were made from, so Studio can tell when they no longer fit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import SozoError, Workspace, read_json, write_json
from .dataset import Dataset, now, slugify, stage
from .vocab import Vocab

USES = {"test": "Testing any time", "holdout": "Once, at the end"}


def make_questions(vocab: Vocab, item: dict) -> list[dict]:
    return vocab.questions(item["furniture"], vocab.parse(item["furniture"], item["caption"])[0])


def check_questions(questions) -> list[dict]:
    """Make sure every question has a text and depends only on questions above it."""
    if not isinstance(questions, list) or not questions:
        raise SozoError("There must be at least 1 question")
    out, seen = [], set()
    for n, q in enumerate(questions, 1):
        if not isinstance(q, dict):
            raise SozoError(f"Question {n} must look like {{\"id\": {n}, \"text\": \"...\", \"depends_on\": []}}")
        qid, text, parents = q.get("id"), q.get("text"), q.get("depends_on", [])
        if not isinstance(qid, int) or isinstance(qid, bool) or qid in seen:
            raise SozoError(f"Question {n} needs its own number in \"id\"")
        if not isinstance(text, str) or not text.strip():
            raise SozoError(f"Question {qid} has no text")
        if not isinstance(parents, list) or any(not isinstance(p, int) or p not in seen for p in parents):
            raise SozoError(f"Question {qid} can only depend on questions above it")
        seen.add(qid)
        out.append({"id": qid, "text": " ".join(text.split()), "type": q.get("type") or "other", "part": q.get("part"),
                    "value": q.get("value"), "depends_on": parents})
    return out


class TestSets:
    __test__ = False        # not a pytest class

    def __init__(self, ws: Workspace):
        self.ws, self.ds = ws, Dataset(ws)

    def _path(self, key: str) -> Path:
        return self.ws.tests / f"{Path(key).name}.json"

    def all(self) -> list[dict]:
        """In the order they were made. Each has a 'key', the name of its file."""
        found = [{"key": p.stem, **read_json(p)} for p in self.ws.tests.glob("*.json")]
        return sorted(found, key=lambda t: (t.get("created", ""), t["key"]))

    def get(self, key: str) -> dict:
        data = read_json(self._path(key)) if key else None
        if data is None:
            raise SozoError(f"Test set {key} not found")
        return {"key": key, **data}

    def _save(self, t: dict) -> dict:
        write_json(self._path(t["key"]), {k: v for k, v in t.items() if k != "key"})
        return t

    def create(self, name: str, use: str = "test") -> dict:
        name = " ".join(name.split())[:40]
        key = slugify(name)
        if not key:
            raise SozoError("Give the test set a name first")
        if use not in USES:
            raise SozoError(f"\"use\" must be one of {', '.join(USES)}")
        if self._path(key).exists():
            raise SozoError(f"There is already a test set named {name}")
        return self._save({"key": key, "name": name, "use": use, "created": now(), "images": []})

    def rename(self, key: str, name: str) -> dict:
        """Only the name people see changes. Old scores still belong to it."""
        t, name = self.get(key), " ".join(name.split())[:40]
        if not name:
            raise SozoError("Give the test set a name first")
        if any(o["name"].lower() == name.lower() and o["key"] != key for o in self.all()):
            raise SozoError(f"There is already a test set named {name}")
        return self._save({**t, "name": name})

    def copy(self, key: str, name: str) -> dict:
        t = self.get(key)
        return self._save({**self.create(name, t["use"]), "images": t["images"]})

    def delete(self, key: str) -> None:
        self.get(key)
        self._path(key).unlink()

    # ------------------------------------------------ images
    def _check_image(self, t: dict, item: dict) -> None:
        if not self.ds.is_test(item):
            raise SozoError(f"{item['id']} is not in a test folder. Make a folder of the type \"Test images\" and move it there first.")
        if stage(item) != "ready":
            raise SozoError(f"{item['id']} is not approved yet. It needs furniture, a box and a caption on the Clean dataset images tab.")
        other = [o["name"] for o in self.all() if o["use"] != t["use"] and any(i["image"] == item["id"] for i in o["images"])]
        if other:
            raise SozoError(f"{item['id']} is already in {other[0]}. An image cannot be in both a test and a holdout set.")

    def add(self, key: str, ids: list[str]) -> dict:
        t, vocab = self.get(key), Vocab.load(self.ws)
        if not ids:
            raise SozoError("Pick some images first")
        have = {i["image"] for i in t["images"]}
        for item in [self.ds.get(i) for i in ids if i not in have]:
            self._check_image(t, item)
            t["images"].append({"image": item["id"], "caption": item["caption"], "questions": make_questions(vocab, item)})
        return self._save(t)

    def remove(self, key: str, ids: list[str]) -> dict:
        t = self.get(key)
        return self._save({**t, "images": [i for i in t["images"] if i["image"] not in ids]})

    # ------------------------------------------------ questions
    def entry(self, key: str, image: str) -> dict:
        for i in self.get(key)["images"]:
            if i["image"] == image:
                return i
        raise SozoError(f"{image} is not in this test set")

    def set_questions(self, key: str, image: str, questions: list | None) -> dict:
        """questions = None makes them again from the caption"""
        t, item = self.get(key), self.ds.get(image)
        entry = self.entry(key, image)
        new = {"image": image, "caption": item["caption"],
               "questions": make_questions(Vocab.load(self.ws), item) if questions is None else check_questions(questions)}
        self._save({**t, "images": [new if i["image"] == entry["image"] else i for i in t["images"]]})
        return new

    def to_json(self, key: str) -> str:
        return json.dumps({k: v for k, v in self.get(key).items() if k not in ("key", "created")}, indent=2, ensure_ascii=False) + "\n"

    def load_json(self, key: str, text: str) -> dict:
        """Replace the images and questions of a set with a JSON file. Captions in the file are ignored; the Dataset page has the real ones."""
        try:
            data = json.loads(text)
            rows = data["images"]
            assert isinstance(rows, list) and all(isinstance(r, dict) and isinstance(r.get("image"), str) for r in rows)
        except (ValueError, KeyError, TypeError, AssertionError):
            raise SozoError('This is not a test set file. It must look like {"name": "...", "images": [{"image": "0051", "questions": [...]}]}') from None
        t, vocab, images = self.get(key), Vocab.load(self.ws), []
        for r in rows:
            item = self.ds.get(r["image"])
            self._check_image(t, item)
            if any(i["image"] == item["id"] for i in images):
                raise SozoError(f"{item['id']} is in the file twice")
            try:
                questions = check_questions(r["questions"]) if r.get("questions") else make_questions(vocab, item)
            except SozoError as exc:
                raise SozoError(f"{item['id']}: {exc}") from None
            images.append({"image": item["id"], "caption": item["caption"], "questions": questions})
        return self._save({**t, "images": images})

    # ------------------------------------------------ before a test
    def problems(self, key: str) -> tuple[list[str], list[str]]:
        """(problems to fix first, warnings)"""
        t = self.get(key)
        if not t["images"]:
            return [f"{t['name']} has no images yet. Add them on the Dataset page, Test images tab."], []
        items = {i["id"]: i for i in self.ds.items()}
        bad = [i["image"] for i in t["images"] if i["image"] not in items or stage(items[i["image"]]) != "ready"]
        old = [i["image"] for i in t["images"] if i["image"] in items and items[i["image"]]["caption"] != i["caption"]]
        return ([f"Images in {t['name']} that are not approved: {', '.join(bad[:6])}"] if bad else [],
                [f"The caption changed after the questions were made: {', '.join(old[:6])}. Check their questions."] if old else [])


# ---------------------------------------------------- what to generate
def plan(ws: Workspace, key: str, style: str, seeds: list[int], adapter: str | None) -> list[dict]:
    sets = TestSets(ws)
    if stops := sets.problems(key)[0]:
        raise SozoError(stops[0])
    tasks = []
    for entry in sets.get(key)["images"]:
        item = sets.ds.get(entry["image"])
        for seed in seeds:
            tasks.append({
                "id": f"{item['id']}_s{seed}", "first_id": f"{item.get('first_id', item['id'])}_s{seed}", "prompt_id": item["id"], "seed": seed, "adapter": adapter,
                "image": item["image"], "mask": item["mask"], "box": item["box"], "prompt": f"{style}, {item['caption']}",
                "meta": {"furniture": item["furniture"]}, "questions": entry["questions"]})
    return tasks


def fingerprint(ws: Workspace, tasks: list[dict]) -> str:
    """A code for the test conditions. Scores can only be compared between runs with the same code.
    A new image ID does not change it."""
    s = ws.studio
    gen = {k: v for k, v in s["generation"].items() if k != "seeds"}
    checker = {k: v for k, v in s["qwen"].items() if k != "host"}
    what = [gen, checker, [[t.get("first_id", t["id"]), *(t[k] for k in ("image", "mask", "prompt", "questions"))] for t in tasks]]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:10]


def parse_seeds(text: str | list, default: list[int]) -> list[int]:
    """'42, 123' -> [42, 123]"""
    if not text:
        return list(default)
    try:
        seeds = [int(x) for x in (text.replace(",", " ").split() if isinstance(text, str) else text)]
    except ValueError:
        raise SozoError("Seeds must be whole numbers with commas between them, for example 42, 123, 2024") from None
    if any(not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds) or len(seeds) > 10:
        raise SozoError("Use 1 to 10 different seeds, each 0 or higher")
    return seeds
