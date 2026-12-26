"""Score test images the DSG way: yes = 1; no, unclear or skipped = 0; every question counts the same.
How well the room outside the box was kept (SSIM, LPIPS) is measured on the training server and added here."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from PIL import Image

from .config import Workspace, read_json, write_json
from .images import crop_around
from .qwen import Qwen
from .vocab import Vocab

GROUPS = {"type": "Question type", "part": "Furniture part", "furniture": "Furniture", "style_group": "Style"}
TYPES = {"furniture": "item is there", "part": "part is there", "color": "color", "material": "material"}
METRICS = {"ssim": "Room kept (SSIM)", "lpips": "Room change (LPIPS)"}


def pct(yes: float, total: float) -> float:
    return round(100 * yes / total, 1) if total else 0.0


def check_images(ws: Workspace, folder: Path, progress=lambda done, total: None, cancelled=lambda: False) -> dict:
    """Ask Qwen about every image. Each image is saved as it is done, so it can stop and carry on later."""
    tasks, qwen = read_json(folder / "tasks.json"), Qwen(ws)
    checker = {k: v for k, v in qwen.cfg.items() if k != "host"}
    path = folder / "answers.json"
    saved = read_json(path, {})
    answers = saved.get("images", {}) if saved.get("checker") == checker else {}
    for n, t in enumerate(tasks, 1):
        if cancelled():
            break
        if t["id"] not in answers:
            with Image.open(folder / "images" / f"{t['id']}.png") as im:
                crop = crop_around(im.convert("RGB"), t["box"], qwen.cfg["crop_margin"], qwen.cfg["min_crop_size"])
            answers[t["id"]] = qwen.answer_all(crop, t["questions"])
            write_json(path, {"checker": checker, "images": answers})
        progress(n, len(tasks))
    return answers


def score(ws: Workspace, folder: Path, style: str) -> dict:
    tasks, answers, vocab = read_json(folder / "tasks.json"), read_json(folder / "answers.json")["images"], Vocab.load(ws)
    groups: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    images, by_prompt, yes_all, total, unclear = {}, defaultdict(list), 0, 0, 0
    measured = read_json(folder / "metrics.json", {})
    room = measured.get("images", {})
    for t in tasks:
        got = answers[t["id"]]
        yes = sum(a["answer"] is True for a in got)
        images[t["id"]] = {"score": pct(yes, len(got)), "prompt": t["prompt"], "prompt_id": t["prompt_id"], "seed": t["seed"],
                           **{m: room.get(t["id"], {}).get(m) for m in METRICS},
                           "wrong": [a["text"] for a in got if a["answer"] is not True and not a["skipped"]]}
        by_prompt[t["prompt_id"]].append(yes / len(got))
        yes_all, total = yes_all + yes, total + len(got)
        for a in got:
            unclear += a["answer"] is None
            keys = {"type": TYPES.get(a["type"], "other"),
                    "part": f"{t['meta']['furniture']} {a['part']}" if a["part"] else None,
                    "furniture": t["meta"]["furniture"],
                    "style_group": vocab.style_group(style, a)}
            for g, k in keys.items():
                if k:
                    groups[g][k][0] += a["answer"] is True
                    groups[g][k][1] += 1
    result = {"score": pct(yes_all, total),
              "best_of_seeds": round(100 * sum(max(v) for v in by_prompt.values()) / len(by_prompt), 1),
              **{m: round(sum(v) / len(v), 4) if (v := [i[m] for i in images.values() if i[m] is not None]) else None for m in METRICS},
              "metrics_error": measured.get("error", ""), "rooms": len(by_prompt), "images": len(tasks), "questions": total, "unclear": unclear,
              "groups": {g: {k: {"score": pct(*v), "n": v[1]} for k, v in sorted(d.items())} for g, d in groups.items()},
              "per_image": images}
    write_json(folder / "scores.json", result)
    return result


def weakest(scores: dict, limit: int = 5, min_n: int = 3) -> list[tuple[str, float, int]]:
    rows = [(k, v["score"], v["n"]) for g in ("part", "type") for k, v in scores["groups"].get(g, {}).items() if v["n"] >= min_n]
    return sorted((r for r in rows if r[1] < 100), key=lambda r: r[1])[:limit]
