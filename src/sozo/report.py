"""The report for each run: one HTML file you can open in a browser or send to someone"""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path

from PIL import Image

from .config import Workspace, read_json, write_text
from .runs import Runs
from .scoring import GROUPS, weakest

CSS = """
:root{--ink:#1f2421;--soft:#5d665f;--line:#dfe3de;--bg:#f7f8f5;--card:#fff;--accent:#c4501f;--bar:#3f7d6b}
@media(prefers-color-scheme:dark){:root{--ink:#eceeea;--soft:#a3ada5;--line:#363c38;--bg:#171a18;--card:#202422;--accent:#f0834f;--bar:#6fb8a2}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Noto Sans Thai","Leelawadee UI",system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:32px 20px 64px}h1{font-size:26px;margin:0}h2{font-size:18px;margin:36px 0 10px}
p{margin:4px 0;color:var(--soft)}.big{display:flex;flex-wrap:wrap;gap:36px;margin:22px 0}.big b{display:block;font-size:34px;line-height:1.2}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--line)}
.bar{display:inline-block;height:8px;border-radius:4px;background:var(--bar);vertical-align:middle}.warn{color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:18px}.shot{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.pair{display:grid;grid-template-columns:1fr 1fr}.pair img{width:100%;display:block}.shot div:last-child{padding:10px 12px;font-size:13px}
.scroll{overflow-x:auto}svg{width:100%;height:auto}
"""


def _img(path: Path, size: int = 300) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return f'<img alt="" src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def loss_svg(points: list) -> str:
    if len(points) < 2:
        return ""
    step = max(1, len(points) // 400)
    pts = points[::step]
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    span, last = (hi - lo) or 1, pts[-1][0] or 1
    line = " ".join(f"{50 + 740 * x / last:.1f},{10 + 150 * (hi - y) / span:.1f}" for x, y in pts)
    return (f'<svg viewBox="0 0 800 190" role="img" aria-label="loss"><g fill="var(--soft)" font-size="12">'
            f'<text x="0" y="16">{hi:.3f}</text><text x="0" y="162">{lo:.3f}</text><text x="50" y="184">step 0</text>'
            f'<text x="790" y="184" text-anchor="end">step {last}</text></g>'
            f'<polyline points="{line}" fill="none" stroke="var(--bar)" stroke-width="2"/></svg>')


def section(ws: Workspace, folder: Path, base_folder: Path | None) -> str:
    s = read_json(folder / "scores.json")
    base = read_json(base_folder / "scores.json") if base_folder else None
    out = []
    weak = weakest(s)
    if weak:
        out.append("<h2>Weakest points</h2><p>Collect more training images for these</p><table>" + "".join(
            f"<tr><td>{escape(k)}</td><td>{v}%</td><td>{n} questions</td></tr>" for k, v, n in weak) + "</table>")
    for g, title in GROUPS.items():
        rows = s["groups"].get(g)
        if not rows:
            continue
        head = "<th>baseline</th><th>difference</th>" if base else ""
        body = ""
        for k, v in rows.items():
            b = base["groups"].get(g, {}).get(k) if base else None
            extra = f"<td>{b['score']}%</td><td>{v['score'] - b['score']:+.1f}</td>" if b else ("<td></td><td></td>" if base else "")
            body += (f"<tr><td>{escape(k)}</td><td>{v['score']}% <span class=bar style='width:{v['score'] * 1.2:.0f}px'></span></td>"
                     f"{extra}<td>{v['n']}</td></tr>")
        out.append(f"<h2>By {title.lower()}</h2><div class=scroll><table><tr><th></th><th>score</th>{head}<th>questions</th></tr>{body}</table></div>")
    tasks = {t["id"]: t for t in read_json(folder / "tasks.json")}
    worst = sorted(s["per_image"].items(), key=lambda kv: kv[1]["score"])[:12]
    cards = ""
    for image_id, r in worst:
        wrong = "<br>".join(escape(q) for q in r["wrong"][:4])
        cards += (f"<div class=shot><div class=pair>{_img(ws.data / tasks[image_id]['image'])}{_img(folder / 'images' / f'{image_id}.png')}</div>"
                  f"<div><b>{r['score']}%</b> {escape(r['prompt'])}<br><span class=warn>{wrong}</span></div></div>")
    out.append(f"<h2>12 images with the lowest scores</h2><p>Left: the original room. Right: the generated image. Orange text shows the questions Qwen answered no to.</p><div class=grid>{cards}</div>")
    return "".join(out)


def write(ws: Workspace, run_id: str) -> Path:
    runs = Runs(ws)
    run, folder = runs.get(run_id), runs.dir(run_id)
    big, body = "", ""
    for which, title in (("test", "Test score"), ("holdout", "Holdout score")):
        r = run.get(which)
        if not r:
            continue
        base = runs.baseline_for(run, which) if run["kind"] == "train" else None
        diff = f"{r['score'] - base[which]['score']:+.1f} vs baseline" if base else "no baseline to compare yet" if run["kind"] == "train" else ""
        big += f"<div>{title}<b>{r['score']}%</b><span>{diff}{' (quick test)' if r['quick'] else ''}</span></div>"
        if r["fake"]:
            body += "<p class=warn>This score comes from a fake checker. It is only for trying the system.</p>"
        body += section(ws, folder / which, runs.dir(base["id"]) / which if base else None)
    if t := run.get("train"):
        big += f"<div>Training time<b>{t['seconds'] / 60:.0f} min</b><span>{escape(str(t['gpu'].get('device', '')))}</span></div>"
        body += "<h2>loss</h2>" + loss_svg(read_json(folder / "loss.json", []))
    if run["profile"]:
        rows = [("dataset", f"{run['dataset']} ({run['images']} images)"), ("profile", run["profile_name"])]
        rows += [(f"{s}.{k}", v) for s in ("lora", "train", "mask", "advanced") for k, v in run["profile"][s].items()]
        body += "<h2>Training settings</h2><table>" + "".join(f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>" for k, v in rows) + "</table>"
    html = (f"<!doctype html><html lang=th><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{escape(run['id'])}</title><style>{CSS}</style><main><h1>{escape(run['id'])}</h1>"
            f"<p>Style {escape(run['style'])} · {escape(run['created'])} · {escape(run['note'] or '')}</p><div class=big>{big}</div>{body}</main></html>")
    path = folder / "report.html"
    write_text(path, html)
    return path
