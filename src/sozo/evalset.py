"""The test set and holdout set: prompts, room images, questions, and the list of images to generate"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import SozoError, Workspace, read_json, write_json
from .images import crop_square, dhash, open_photo, save_object
from .vocab import Vocab

FILES = {"test": "test_set.json", "holdout": "holdout_set.json"}


def prompts(ws: Workspace, which: str, style: str | None = None) -> list[dict]:
    items = read_json(ws.cfg("eval") / FILES[which], [])
    return [i for i in items if style is None or i["style"] in ("all", style)]


# ---------------------------------------------------- room images used for testing
def rooms(ws: Workspace) -> dict:
    return read_json(ws.root / "rooms.json", {})


def room_names(ws: Workspace) -> dict[str, str]:
    """Room names the prompts need -> furniture"""
    out = {}
    for which in FILES:
        for p in prompts(ws, which):
            out[p["room"]] = p["furniture"]
    return dict(sorted(out.items()))


def missing_rooms(ws: Workspace, style: str | None = None, which: str = "test") -> list[str]:
    have = rooms(ws)
    return sorted({p["room"] for p in prompts(ws, which, style) if not have.get(p["room"], {}).get("box")})


def set_room(ws: Workspace, name: str, photo: str | Path) -> dict:
    if name not in room_names(ws):
        raise SozoError(f"No prompt uses the room {name}")
    square = crop_square(open_photo(photo), ws.studio["dataset"]["size"])
    data = rooms(ws)
    data[name] = {"image": save_object(ws, square), "dhash": dhash(square), "box": None, "source": Path(photo).name}
    write_json(ws.root / "rooms.json", data)
    return data[name]


def set_room_box(ws: Workspace, name: str, box: list[int]) -> None:
    data = rooms(ws)
    data[name]["box"] = list(box)
    write_json(ws.root / "rooms.json", data)


# ---------------------------------------------------- what to generate
def plan(ws: Workspace, which: str, style: str, seeds: list[int], adapter: str | None) -> list[dict]:
    if miss := missing_rooms(ws, style, which):
        raise SozoError("Some test room images are missing (Dataset page, Test images tab): " + ", ".join(miss))
    vocab, have, tasks = Vocab.load(ws), rooms(ws), []
    items = prompts(ws, which, style)
    if not items:
        raise SozoError(f"There are no prompts in {FILES[which]} for the style {style}")
    for p in items:
        room = have[p["room"]]
        for seed in seeds:
            tasks.append({
                "id": f"{p['prompt_id']}_s{seed}", "prompt_id": p["prompt_id"], "seed": seed, "adapter": adapter,
                "image": room["image"], "box": room["box"], "prompt": f"{style}, {p['prompt']}",
                "meta": {k: p.get(k) for k in ("style", "furniture", "length", "format", "case", "room")},
                "questions": vocab.questions(p["furniture"], p["attributes"])})
    return tasks


def fingerprint(ws: Workspace, tasks: list[dict]) -> str:
    """A code for the test conditions. Scores can only be compared between runs with the same code."""
    s = ws.studio
    gen = {k: v for k, v in s["generation"].items() if k != "seeds"}
    checker = {k: v for k, v in s["qwen"].items() if k != "host"}
    what = [gen, checker, [[t[k] for k in ("id", "image", "box", "prompt", "questions")] for t in tasks]]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:10]
