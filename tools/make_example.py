"""Draw the room images and rebuild examples/demo/data from scratch (drawn by code, so they are free to share)

Usage: uv run python tools/make_example.py
"""

import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from sozo.config import ROOT, Workspace
from sozo.dataset import Dataset
from sozo.testsets import TestSets

DEMO = ROOT / "examples/demo"


def lamp(d, x, y, shade):
    d.polygon([(x - 45, y), (x + 45, y), (x + 65, y + 90), (x - 65, y + 90)], fill=shade)
    d.rectangle((x - 6, y + 90, x + 6, y + 170), fill="#8a6a3a")
    d.ellipse((x - 35, y + 160, x + 35, y + 180), fill="#8a6a3a")


def bedroom(d):
    d.rectangle((0, 0, 1024, 700), fill="#cfd6d2")
    d.rectangle((0, 700, 1024, 1024), fill="#a98b6b")
    d.rectangle((640, 120, 940, 470), fill="#eef6fb", outline="#ffffff", width=14)
    d.rounded_rectangle((60, 400, 580, 720), 30, fill="#d9c7a8")               # headboard
    d.rounded_rectangle((60, 620, 580, 860), 24, fill="#fbfbf8")               # bedding
    d.rounded_rectangle((110, 560, 300, 660), 24, fill="#ffffff", outline="#dddddd", width=3)
    d.rounded_rectangle((340, 560, 530, 660), 24, fill="#ffffff", outline="#dddddd", width=3)
    d.rectangle((60, 830, 580, 910), fill="#cdb993")
    d.rectangle((650, 680, 850, 900), fill="#4a2f1f")                          # nightstand
    for y in (700, 800):
        d.rectangle((665, y, 835, y + 80), outline="#2f1c11", width=4)
    lamp(d, 750, 500, "#e6d3b0")


def lounge(d):
    d.rectangle((0, 0, 1024, 640), fill="#e9e2d6")
    d.rectangle((0, 640, 1024, 1024), fill="#6f5b4a")
    d.rectangle((360, 130, 660, 330), fill="#3f6f77", outline="#c9a34a", width=10)
    d.rounded_rectangle((250, 480, 780, 700), 40, fill="#8d9196")              # sofa
    d.rounded_rectangle((220, 580, 810, 780), 30, fill="#7d8186")
    d.rounded_rectangle((300, 520, 420, 640), 18, fill="#7a4b2c")
    d.rounded_rectangle((610, 520, 730, 640), 18, fill="#7a4b2c")
    for x in (120, 910):
        d.rectangle((x - 70, 640, x + 70, 665), fill="#3a2a20")
        d.rectangle((x - 60, 665, x - 48, 800), fill="#3a2a20")
        d.rectangle((x + 48, 665, x + 60, 800), fill="#3a2a20")
        lamp(d, x, 460, "#ffffff")


def livingroom(d):
    d.rectangle((0, 0, 1024, 560), fill="#39474f")
    d.rectangle((0, 560, 1024, 1024), fill="#d8cdbb")
    d.rectangle((60, 90, 330, 520), fill="#f7e9b8", outline="#ffffff", width=12)
    d.rounded_rectangle((520, 380, 980, 640), 30, fill="#b9643c")
    d.ellipse((90, 560, 960, 1000), fill="#efe8dc")
    d.polygon([(250, 690), (780, 690), (860, 780), (170, 780)], fill="#9c6b3f") # coffee table
    d.rectangle((170, 780, 860, 810), fill="#7f5430")
    for x in (190, 815):
        d.rectangle((x, 810, x + 25, 950), fill="#5f3d22")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, photos = Path(tmp) / "demo", {}
        for draw in (bedroom, lounge, livingroom):
            im = Image.new("RGB", (1024, 1024))
            draw(ImageDraw.Draw(im))
            photos[draw.__name__] = Path(tmp) / f"{draw.__name__}.jpg"
            im.save(photos[draw.__name__], quality=92)
        root.mkdir()
        for name in ("vocab.yaml", "profiles"):
            src = DEMO / name
            (shutil.copytree if src.is_dir() else shutil.copyfile)(src, root / name)
        ws = Workspace(root)
        ds = Dataset(ws)
        first = {}                  # one photo can teach more than one piece of furniture
        ds.create_folder("bedroom")
        ds.create_folder("lounge")
        ds.create_folder("test photos", "test")
        for photo, furniture, box, caption in (
                ("bedroom", "bed", (55, 395, 585, 915), "bed, beige frame, beige fabric headboard, white fabric bedding"),
                ("bedroom", "nightstand", (645, 675, 855, 905), "nightstand, dark wood body"),
                ("bedroom", "lamp", (680, 495, 820, 685), "lamp, beige fabric shade"),
                ("lounge", "sofa", (215, 475, 815, 785), "sofa, gray fabric body, brown fabric pillows"),
                ("lounge", "lamp", None, ""),
                ("livingroom", "coffee table", (165, 685, 865, 955), "coffee table, brown top, dark wood legs"),
                ("livingroom", "sofa", (515, 375, 985, 645), "sofa, orange fabric body")):
            if photo in first:
                item = ds.copy_for(first[photo], furniture)
            else:
                item = ds.import_photo(photos[photo], "demo", furniture, batch="2025-01-01 00:00:00")
                first[photo] = item["id"]
            if box:
                ds.set_box(item["id"], list(box))
                ds.set_caption(item["id"], caption, approve=True)
        for folder, ids in (("bedroom", ["0001", "0002", "0003"]), ("lounge", ["0004", "0005"]), ("test photos", ["0006", "0007"])):
            ds.move(ids, folder)
        ds.create_version("First 4 images, drawn examples", ["bedroom", "lounge"], status="ready")
        sets = TestSets(ws)
        sets.add(sets.create("test demo")["key"], ["0006", "0007"])
        shutil.rmtree(DEMO)
        shutil.copytree(root, DEMO)


if __name__ == "__main__":
    main()
